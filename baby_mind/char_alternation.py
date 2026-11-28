"""Character-level alternations and exclusivity (`baby_mind/char_alternation.py`, Phase 12 v3 stage 2).

Replaces the token-span opposition learner for the v3 pipeline. Nothing here depends on how a
sentence is segmented, and nobody marks sentences as negative.

1. Every heard sentence s (cleaned string) is indexed as  skeleton (prefix, suffix) + alternant s[i:j]
   for 0 <= j - i <= max_alt characters (the alternant may be EMPTY: "あか|いよ" vs "あか|くな|いよ").
   (A substitution-only representation was tried on 2026-11-26 and lost noun / verb negation; reverted.)
   host(i, j) = (s[i-1], s[j]): the characters touching the gap.
2. For two alternants a, b the learner counts
     con(a, b)      = skeletons on which BOTH were heard (said about the same thing in the same frame)
     expected(a, b) = sum over shared hosts h of  n_a(h) * n_b(h) / n(h)
                      (how often they would share a skeleton by chance if they were unrelated)
   ONE statistical criterion decides the relation (no word lists, no host rules, no ratio thresholds):
     exclusive : con is far BELOW chance: significant (Poisson P(X <= con | expected) < sig) AND large
                 ((con + 1) / (expected + 1) <= max_ratio); significance alone flags small deficits
                 such as よ / ね that are merely said together a little less often than chance
     variant   : con >= 2 and not clearly below chance ((con+1)/(expected+1) >= min_variant_ratio)
     unknown   : not enough evidence either way
3. Two sentences CONTRADICT when their character difference consists of regions that are all
   variants except exactly one exclusive region whose two sides differ by the learned negative
   marker (one side negates the other). Exclusive regions without the marker (colours, questions vs
   statements, tense) are reported as "incompatible", not as contradictions: "never said together"
   has many reasons and only one of them is negation.
4. Learned marker: the character n-gram that appears on exactly one side of the most PRODUCTIVE
   exclusive alternations (weight = number of different places where the opposition was heard,
   times how reliably the n-gram marks exclusivity). (Weighting by the number of alternation TYPES,
   substitution-only alternants and a minimum-evidence filter were tried on 2026-11-26 and made the
   marker worse on the morphology world; reverted.) An alternation never seen before that
   adds this marker (with at most `max_stem_change` other changed characters) is treated as exclusive,
   which lets a learned negation reach verbs that were never heard negated ("ころがる / ころがらない").
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


def clean_text(text: str) -> str:
    return re.sub(r"[\s、。！？!?,.・…「」『』（）()\[\]【】]+", "", text)


def split_sentences(text: str) -> list[str]:
    """Split written text at sentence marks (。？！?!); each piece is heard as its own sentence.

    Added 2026-11-26 after 37% of the parents' utterances turned out to be several sentences joined
    ("いいね。なにをかくの？"), which made them look like contradictions of their single parts.
    CHILDES lines are already cut at intonation marks, so both sources are now treated alike.
    """
    return [c for c in (clean_text(x) for x in re.split(r"[。？！?!]", text)) if c]


def _poisson_cdf(k: int, lam: float) -> float:
    """P(X <= k) for X ~ Poisson(lam), computed in log space (exp(-lam) underflows for lam ~ 800)."""
    if lam <= 0:
        return 1.0
    logs = [i * math.log(lam) - lam - math.lgamma(i + 1) for i in range(k + 1)]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


@dataclass
class AltConfig:
    max_alt: int = 6
    max_len: int = 40
    sig: float = 1e-3
    max_ratio: float = 0.1  # 'far below chance': observed together at most a tenth of the chance level
    min_variant_ratio: float = 0.5  # 'about as often as chance': not clearly avoided
    max_marker: int = 3
    max_stem_change: int = 3
    max_skels: int = 300
    min_testable_expected: float = 7.0  # Poisson: P(0 | 7) < 1e-3, i.e. a pair that COULD be judged exclusive
    max_split_len: int = 12  # regions longer than this are not split (cost bound)
    host_width: int = 1  # characters on each side of the gap that define 'the same place'
    para_agree_per_clash: float = 10.0  # a paraphrase may clash only by noise: >= 10 agreements per clash


class AlternationLearner:
    def __init__(self, config: AltConfig | None = None) -> None:
        self.cfg = config or AltConfig()
        self.skel_alts: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.skel_host: dict[tuple[str, str], tuple[str, str]] = {}
        self.host_n: Counter[tuple[str, str]] = Counter()
        self.host_alt_n: Counter[tuple[tuple[str, str], str]] = Counter()
        self.alt_hosts: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.alt_skels: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._para: dict[tuple[str, str], bool] = {}
        self.con: Counter[tuple[str, str]] = Counter()
        self.con_host: Counter[tuple[tuple[str, str], tuple[str, str]]] = Counter()  # (host, pair) co-attestations
        self.seen: set[str] = set()
        self.sentences: list[str] = []
        self.tri_index: dict[str, list[int]] = defaultdict(list)
        self.n_sent = 0
        self._cache: dict[tuple[str, str], str] = {}
        self._marker: tuple[int, str | None] | None = None
        self._rho: tuple[int, float] | None = None

    @staticmethod
    def _pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    # ------------------------------------------------------------------ learning
    def observe(self, text: str) -> None:
        parts = split_sentences(text)
        if len(parts) > 1:
            for part in parts:
                self.observe(part)
            return
        s = clean_text(text)
        if not s or len(s) > self.cfg.max_len or s in self.seen:
            self.n_sent += 1
            return
        self.seen.add(s)
        self.n_sent += 1
        sid = len(self.sentences)
        self.sentences.append(s)
        for g in {s[i:i + 3] for i in range(max(1, len(s) - 2))}:
            self.tri_index[g].append(sid)
        self._cache.clear()
        self._para.clear()
        self._marker = None
        n = len(s)
        for i in range(n + 1):
            for j in range(i, min(n, i + self.cfg.max_alt) + 1):
                if i == 0 and j == n:
                    continue
                key = (s[:i], s[j:])
                a = s[i:j]
                alts = self.skel_alts[key]
                if a in alts:
                    continue
                hw = self.cfg.host_width
                host = (s[max(0, i - hw):i] if i > 0 else "<s>", s[j:j + hw] if j < n else "</s>")
                if not alts:
                    self.host_n[host] += 1
                    self.skel_host[key] = host
                for b in alts:
                    self.con[self._pair(a, b)] += 1
                    self.con_host[(self.skel_host[key], self._pair(a, b))] += 1
                alts.add(a)
                self.host_alt_n[(host, a)] += 1
                self.alt_hosts[a].add(host)
                if len(self.alt_skels[a]) < self.cfg.max_skels:
                    self.alt_skels[a].append(key)

    # ------------------------------------------------------------------ relations
    def _raw_expected(self, a: str, b: str) -> float:
        hs = self.alt_hosts.get(a, set()) & self.alt_hosts.get(b, set())
        return sum(self.host_alt_n[(h, a)] * self.host_alt_n[(h, b)] / max(1, self.host_n[h]) for h in hs)

    def rehear_rate(self) -> float:
        """How often frames are re-heard at all in THIS input (calibration of the chance model).

        The raw chance model assumes every frame keeps being heard again. Synthetic drills repeat the
        same frames; natural speech rarely repeats a sentence exactly. rho = observed co-attestations /
        raw expected co-attestations over all comparable pairs (pairs sharing a host), so 'far below
        chance' is judged against how much repetition the input actually has.
        """
        if self._rho is not None and self._rho[0] == self.n_sent:
            return self._rho[1]
        by_host: dict[tuple[str, str], list[str]] = defaultdict(list)
        for (h, a), n in self.host_alt_n.items():
            if n >= 3:
                by_host[h].append(a)
        obs = exp = 0.0
        for h, alts in sorted(by_host.items()):
            alts = sorted(alts)[:40]
            for x in range(len(alts)):
                for y in range(x + 1, len(alts)):
                    a, b = alts[x], alts[y]
                    # observed and expected are counted on exactly the same (host, pair) universe
                    exp += self.host_alt_n[(h, a)] * self.host_alt_n[(h, b)] / max(1, self.host_n[h])
                    obs += self.con_host.get((h, self._pair(a, b)), 0)
        # add-one smoothing: a scarcity of co-attestation (the very thing being tested) must not drive
        # the chance level itself to zero (2026-11-26 independent review)
        rho = min(1.0, (obs + 1.0) / (exp + 1.0))
        self._rho = (self.n_sent, rho)
        return rho

    def expected(self, a: str, b: str) -> float:
        return self.rehear_rate() * self._raw_expected(a, b)

    def relation(self, a: str, b: str) -> str:
        if a == b:
            return "variant"
        key = self._pair(a, b)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        c = self.con.get(key, 0)
        e = self.expected(a, b)
        if e > 0 and _poisson_cdf(c, e) < self.cfg.sig and (c + 1.0) / (e + 1.0) <= self.cfg.max_ratio:
            rel = "exclusive"
        elif c >= 2 and (c + 1.0) / (e + 1.0) >= self.cfg.min_variant_ratio:
            rel = "variant"
        else:
            rel = "unknown"
        self._cache[key] = rel
        return rel

    # ------------------------------------------------------------------ marker
    def _ngrams(self, s: str) -> set[str]:
        return {s[i:i + k] for k in range(1, self.cfg.max_marker + 1) for i in range(len(s) - k + 1)}

    def negative_marker(self) -> str | None:
        """n-gram found on exactly one side of strongly supported exclusive alternations (weighted)."""
        if self._marker is not None and self._marker[0] == self.n_sent:
            return self._marker[1]
        weight: Counter[str] = Counter()
        pairs: Counter[str] = Counter()
        # candidate alternation pairs: those that share a host (only they can be compared)
        cand: set[tuple[str, str]] = set()
        by_host: dict[tuple[str, str], list[str]] = defaultdict(list)
        for (h, a), n in self.host_alt_n.items():
            if n >= 3:
                by_host[h].append(a)
        for h, alts in by_host.items():
            alts = sorted(alts)
            for x in range(len(alts)):
                for y in range(x + 1, len(alts)):
                    cand.add((alts[x], alts[y]))
        tried: Counter[str] = Counter()
        for a, b in sorted(cand):
            ga, gb = self._ngrams(a), self._ngrams(b)
            one_sided = (ga - gb) | (gb - ga)
            for g in one_sided:
                tried[g] += 1
            if self.relation(a, b) != "exclusive":
                continue
            # weight = productivity: in how many different places (hosts) this opposition was heard.
            # A grammatical opposition (affirmative / negative) recurs after every predicate; a content
            # opposition (くだもの / どうぶつ) recurs in only one or two places.
            prod = len(self.alt_hosts.get(a, set()) & self.alt_hosts.get(b, set()))
            for g in one_sided:
                weight[g] += prod
                pairs[g] += 1
        best = None
        for g, w in sorted(weight.items()):
            if pairs[g] < 2:
                continue
            precision = pairs[g] / max(1, tried[g])  # how reliably g on one side means "cannot both hold"
            key = (w * precision, len(g))
            if best is None or key > best[0]:
                best = (key, g)
        mk = best[1] if best else None
        self._marker = (self.n_sent, mk)
        return mk

    def _marker_flip(self, x: str, y: str) -> bool:
        mk = self.negative_marker()
        if not mk or (mk in x) == (mk in y):
            return False
        with_mk, without = (x, y) if mk in x else (y, x)
        if len(with_mk) <= len(without):
            return False  # the marker must ADD material (a negation is longer than its affirmative)
        rest_w, rest_o = with_mk.replace(mk, "", 1), without
        return min(len(rest_w), len(rest_o)) <= 1 and max(len(rest_w), len(rest_o)) <= self.cfg.max_stem_change

    # ------------------------------------------------------------------ judging
    def regions(self, a: str, b: str) -> list[tuple[str, str]]:
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        return [(a[i1:i2], b[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]

    def is_paraphrase(self, x: str, y: str) -> bool:
        """A variant pair is a paraphrase only if swapping it never turns something heard into a contradiction.

        If "いぬ|はうごくよ" and "りんご|はうごかないよ" were both heard, いぬ and りんご cannot be the same thing,
        even though they share many frames. よ / ね never produce such a clash, so they stay paraphrases.
        """
        key = self._pair(x, y)
        hit = self._para.get(key)
        if hit is not None:
            return hit
        by_pre: dict[str, list[str]] = defaultdict(list)
        for pre, suf in self.alt_skels.get(y, []):
            by_pre[pre].append(suf)
        clashes = 0
        for pre, suf in self.alt_skels.get(x, []):
            for suf2 in by_pre.get(pre, []):
                if suf2 == suf:
                    continue
                rels = [self.relation(r1, r2) for r1, r2 in self.regions(suf, suf2)]
                if rels.count("exclusive") == 1 and all(r in ("exclusive", "variant") for r in rels):
                    clashes += 1
        agreements = self.con.get(key, 0)  # same thing said with either form
        ok = clashes == 0 or agreements >= self.cfg.para_agree_per_clash * clashes
        self._para[key] = ok
        return ok

    def _rel_or_marker(self, x: str, y: str) -> str:
        if x == y:
            return "variant"
        r = self.relation(x, y)
        if r == "unknown" and self._marker_flip(x, y):
            r = "exclusive(marker)"
        if r == "variant" and not self.is_paraphrase(x, y):
            r = "different"  # interchangeable in form, but they name different things
        return r

    def _explain(self, x: str, y: str, depth: int = 2) -> list[tuple[str, str, str]]:
        """Explain one differing region, splitting it into adjacent sub-alternations when needed.

        "だね" -> "じゃないよ" is not heard as a unit, but it splits into "だ"->"じゃない" (exclusive)
        followed by "ね"->"よ" (variant). The split with no unknown part is preferred.
        """
        r = self._rel_or_marker(x, y)
        if r != "unknown" or depth == 0 or len(x) + len(y) > self.cfg.max_split_len:
            return [(x, y, r)]
        best = None
        for i in range(0, len(x) + 1):
            for j in range(0, len(y) + 1):
                if (i == 0 and j == 0) or (i == len(x) and j == len(y)):
                    continue
                left, right = (x[:i], y[:j]), (x[i:], y[j:])
                parts = []
                for px, py in (left, right):
                    if px == py:
                        continue
                    parts.extend(self._explain(px, py, depth - 1))
                n_unknown = sum(1 for *_, rr in parts if rr == "unknown")
                n_excl = sum(1 for *_, rr in parts if rr.startswith("exclusive"))
                score = (n_unknown, n_excl, len(parts))
                if best is None or score < best[0]:
                    best = (score, parts)
        if best is not None and best[0][0] == 0:
            return best[1]
        return [(x, y, r)]

    def compare(self, text_a: str, text_b: str) -> dict:
        a, b = clean_text(text_a), clean_text(text_b)
        regs = self.regions(a, b)
        if not regs:
            return {"verdict": "same", "regions": []}
        rels = []
        for x, y in regs:
            rels.extend(self._explain(x, y))
        mk = self.negative_marker()
        rels = [(x, y, ("polarity" if (r.startswith("exclusive") and mk and ((mk in x) != (mk in y))) else r))
                for x, y, r in rels]
        n_pol = sum(1 for _, _, r in rels if r == "polarity")
        n_ex = sum(1 for _, _, r in rels if r.startswith("exclusive"))
        n_other = sum(1 for _, _, r in rels if r in ("unknown", "different"))
        if n_other == 0 and n_pol == 1 and n_ex == 0:
            verdict = "contradiction"
        elif n_other == 0 and n_pol == 0 and n_ex == 1:
            verdict = "incompatible"
        elif n_other == 0 and n_pol == 0 and n_ex == 0:  # two negations do NOT cancel into a paraphrase
            verdict = "paraphrase"
        else:
            verdict = "different"
        return {"verdict": verdict, "regions": rels}

    def contradicts(self, text_a: str, text_b: str) -> bool:
        return self.compare(text_a, text_b)["verdict"] == "contradiction"

    # ------------------------------------------------------------------ memory search
    def candidates(self, text: str, k: int = 60) -> list[str]:
        """Heard sentences sharing the most character trigrams with `text` (a speed index only)."""
        s = clean_text(text)
        score: Counter[int] = Counter()
        for g in sorted({s[i:i + 3] for i in range(max(1, len(s) - 2))}):  # fixed order (ties in most_common)
            for sid in self.tri_index.get(g, [])[-400:]:
                score[sid] += 1
        return [self.sentences[sid] for sid, _ in score.most_common(k)]

    def find_contradictions(self, text: str, k: int = 60) -> list[str]:
        out = []
        for part in split_sentences(text) or [clean_text(text)]:
            out.extend(m for m in self.candidates(part, k) if self.contradicts(m, part))
        return out

    # ------------------------------------------------------------------ learned sentence endings
    def frequent_endings(self, k: int = 6) -> list[str]:
        """Strings most often heard alternating at the very end of sentences (learned, not listed)."""
        cnt: Counter[str] = Counter()
        for (h, a), n in self.host_alt_n.items():
            if h[1] == "</s>" and a:
                cnt[a] += n
        return [a for a, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
