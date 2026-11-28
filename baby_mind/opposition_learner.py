"""Text-only opposition (negation) learner (`baby_mind/opposition_learner.py`, 2026-11-26).

Replaces the discarded "negation signal" format (`conflict_signal`, and treating Channel-2
`neg_events` as sentence polarity). Nobody tells the learner which sentence is negative.
No word lists, no Japanese-specific rules, no length-based direction.

Idea (complementary distribution):
- Every utterance is seen as  skeleton(prefix, suffix) + alternant(span of 1..max_span tokens).
- CONSISTENT evidence  con(a, b): a and b were both attested on the SAME skeleton
  (e.g. "...あか|いよ" and "...あか|いね": paraphrase variants, or two subjects sharing a fact).
- COMPETITION evidence near(a, b): a and b were attested on skeletons that differ in exactly one
  token while sharing the gap-adjacent host tokens (they compete for the same host),
  e.g. "りんご は あか | いよ" vs "ばなな は あか | くないよ".
  Competition only counts on SELECTIVE hosts (hosts seen with at most `host_cap` distinct alternants).
  A host such as "は" precedes almost anything, so two predicates that merely both follow it are not
  evidence of opposition (2026-11-26 fix: otherwise "うごくよ" vs "まるいね" became "opposites").
- Alternants linked by consistent evidence form a variant cluster (union-find).
- Two clusters are OPPOSED when they compete for the same hosts repeatedly (>= k_near distinct
  skeleton pairs) but are (almost) never attested on the same skeleton. Speakers rarely say both
  "X は P いよ" and "X は P くないよ", so opposition is learned from what is NOT said together.
- 2026-11-26 fix: decisions use RATIOS, not "never". One disagreement in the input (e.g. one source
  says "りんごはあかいよ", another "りんごはあかくないよ") no longer erases 250 pieces of evidence, and a
  single co-occurrence no longer chains a negative form into an affirmative variant cluster.
- Contradiction between two utterances: their LCS alignment leaves exactly one differing span on each
  side, and those two spans belong to opposed clusters.
- Direction (which side is the negative one) is optional: it is decided only when >= 2 independent
  opposed cluster pairs share a common character n-gram on exactly one side (a shared overt marker).
  Otherwise the learner knows "these are opposites" but not which one means "not".

Innate assumptions added to the Phase 12 list: (1) utterances are token sequences with a gap of
1..max_span tokens, (2) a consistent interlocutor rarely asserts both members of a contradictory pair.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

_WILD = "\x00*"


@dataclass
class OppositionConfig:
    max_span: int = 2
    k_near: int = 2            # distinct competing skeleton pairs needed for opposition
    merge_min_con: int = 2     # variants: attested together on >= 2 skeletons ...
    merge_ratio: float = 0.05  # ... and together/competing ratio >= this (variants ~0.12-0.35)
    opp_ratio: float = 0.02    # opposites: together/competing ratio <= this (opposites ~0.00-0.004)
    bucket_cap: int = 400      # max skeletons scanned per wildcard bucket (recent first)
    min_skeleton: int = 2      # skeleton must keep at least this many tokens
    min_marker_pairs: int = 2  # opposed pairs that must share a marker n-gram to fix direction
    max_ngram: int = 4
    host_cap: int = 8          # a host taking more distinct alternants than this is too unselective to count


def _lcs(a: tuple[str, ...], b: tuple[str, ...]) -> list[tuple[int, int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = 1 + dp[i + 1][j + 1] if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append((i, j)); i += 1; j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def single_span_diff(a: Iterable[str], b: Iterable[str]) -> tuple[str, str] | None:
    """Return (span_a, span_b) if a and b differ in exactly one contiguous region on each side."""
    ta, tb = tuple(a), tuple(b)
    if ta == tb:
        return None
    m = _lcs(ta, tb)
    ia = [i for i in range(len(ta)) if i not in {x for x, _ in m}]
    ib = [j for j in range(len(tb)) if j not in {y for _, y in m}]
    if not ia or not ib:
        return None
    if ia != list(range(ia[0], ia[-1] + 1)) or ib != list(range(ib[0], ib[-1] + 1)):
        return None
    # both regions must sit between the same matched anchors
    left_a = sum(1 for x, _ in m if x < ia[0]); left_b = sum(1 for _, y in m if y < ib[0])
    if left_a != left_b:
        return None
    return "".join(ta[ia[0]: ia[-1] + 1]), "".join(tb[ib[0]: ib[-1] + 1])


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


@dataclass
class OppositionLearner:
    cfg: OppositionConfig = field(default_factory=OppositionConfig)

    def __post_init__(self) -> None:
        self.facts: dict[tuple, Counter[str]] = defaultdict(Counter)
        self.wild: dict[tuple, list[tuple]] = defaultdict(list)
        self.near: Counter[tuple[str, str]] = Counter()
        self.near_host: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.host_alts: dict[tuple, set[str]] = defaultdict(set)
        self.con: Counter[tuple[str, str]] = Counter()
        self._near_seen: set[int] = set()
        self._cache: tuple | None = None
        self.n_utt = 0

    # ------------------------------------------------------------------ observation
    @staticmethod
    def _pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def observe(self, tokens: Iterable[str]) -> None:
        t = tuple(tk for tk in tokens if tk)
        self.n_utt += 1
        self._cache = None
        n = len(t)
        for i in range(n):
            for j in range(i + 1, min(n, i + self.cfg.max_span) + 1):
                pre, suf = t[:i], t[j:]
                if len(pre) + len(suf) < self.cfg.min_skeleton:
                    continue
                a = "".join(t[i:j])
                F = (pre, suf)
                alts = self.facts[F]
                if a not in alts:
                    for b in alts:
                        self.con[self._pair(a, b)] += 1
                alts[a] += 1
                if alts[a] > 1:
                    continue  # skeleton+alternant already indexed
                host = (pre[-1] if pre else None, suf[0] if suf else None)
                self.host_alts[host].add(a)
                skel = pre + (None,) + suf
                gap = len(pre)
                for k in range(len(skel)):
                    if k == gap or k == gap - 1 or k == gap + 1:
                        continue  # hosts must be shared, so they are never the differing token
                    wkey = (len(pre), len(suf), host, skel[:k] + (_WILD,) + skel[k + 1:])
                    bucket = self.wild[wkey]
                    for F2 in bucket[-self.cfg.bucket_cap:]:
                        if F2 == F:
                            continue
                        for b in self.facts[F2]:
                            if b == a:
                                continue
                            key = hash((min(F, F2), max(F, F2), self._pair(a, b)))
                            if key in self._near_seen:
                                continue
                            self._near_seen.add(key)
                            self.near[self._pair(a, b)] += 1
                            self.near_host[self._pair(a, b)][host] += 1
                    bucket.append(F)

    # ------------------------------------------------------------------ clusters / opposition
    def _structure(self) -> tuple:
        if self._cache is not None:
            return self._cache
        uf = _UF()
        for (a, b), c in self.con.items():
            if c >= self.cfg.merge_min_con and c >= self.cfg.merge_ratio * self.near.get((a, b), 0):
                uf.union(a, b)
        c_near: Counter[tuple[str, str]] = Counter()
        c_con: Counter[tuple[str, str]] = Counter()
        for (a, b), hosts in self.near_host.items():
            ra, rb = uf.find(a), uf.find(b)
            if ra == rb:
                continue
            c = sum(v for h, v in hosts.items() if len(self.host_alts.get(h, ())) <= self.cfg.host_cap)
            if c:
                c_near[self._pair(ra, rb)] += c
        for (a, b), c in self.con.items():
            ra, rb = uf.find(a), uf.find(b)
            if ra != rb:
                c_con[self._pair(ra, rb)] += c
        opposed = {p for p, c in c_near.items()
                   if c >= self.cfg.k_near and c_con.get(p, 0) <= self.cfg.opp_ratio * c}
        members: dict[str, set[str]] = defaultdict(set)
        for x in list(uf.p):
            members[uf.find(x)].add(x)
        neg_roots, marker = self._direction(opposed, members)
        self._cache = (uf, opposed, members, neg_roots, marker)
        return self._cache

    def _ngrams(self, forms: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for f in forms:
            for n in range(1, self.cfg.max_ngram + 1):
                for i in range(len(f) - n + 1):
                    out.add(f[i: i + n])
        return out

    def _direction(self, opposed: set[tuple[str, str]], members: dict[str, set[str]]) -> tuple[set[str], str | None]:
        """Fix which side is 'negative' only if a shared marker n-gram appears on one side of >=2 pairs."""
        # n-gram present in ALL members of one cluster and in NO member of the opposed cluster
        def all_grams(root: str) -> set[str]:
            ms = members.get(root, {root})
            sets = [self._ngrams([m]) for m in ms]
            return set.intersection(*sets) if sets else set()

        votes: dict[str, set[tuple[str, str]]] = defaultdict(set)
        side: dict[tuple[str, tuple[str, str]], str] = {}
        for (x, y) in opposed:
            gx, gy = all_grams(x), all_grams(y)
            any_x = self._ngrams(members.get(x, {x})); any_y = self._ngrams(members.get(y, {y}))
            for g in gx - any_y:
                votes[g].add((x, y)); side[(g, (x, y))] = x
            for g in gy - any_x:
                votes[g].add((x, y)); side[(g, (x, y))] = y
        best = None
        for g, pairs in sorted(votes.items()):  # deterministic tie-break
            if len(pairs) < self.cfg.min_marker_pairs:
                continue
            key = (len(pairs), len(g))
            if best is None or key > best[0]:
                best = (key, g)
        if best is None:
            return set(), None
        g = best[1]
        return {side[(g, p)] for p in votes[g]}, g

    # ------------------------------------------------------------------ queries
    def cluster(self, form: str) -> str | None:
        uf = self._structure()[0]
        return uf.find(form) if form in uf.p else None

    def opposed_forms(self, a: str, b: str) -> bool:
        uf, opposed, *_ = self._structure()
        if a not in uf.p or b not in uf.p:
            return False
        return self._pair(uf.find(a), uf.find(b)) in opposed

    def contradicts(self, tokens_a: Iterable[str], tokens_b: Iterable[str]) -> tuple[str, str] | None:
        d = single_span_diff(tokens_a, tokens_b)
        if d is None:
            return None
        return d if self.opposed_forms(*d) else None

    def negative_marker(self) -> str | None:
        return self._structure()[4]

    def polarity(self, tokens: Iterable[str]) -> int:
        """-1 if the utterance contains a span from a cluster learned to be the negative side."""
        uf, _, _, neg_roots, _ = self._structure()
        if not neg_roots:
            return 1
        t = tuple(tokens)
        flips = 0
        for i in range(len(t)):
            for j in range(i + 1, min(len(t), i + self.cfg.max_span) + 1):
                f = "".join(t[i:j])
                if f in uf.p and uf.find(f) in neg_roots:
                    flips += 1
                    break
        return -1 if flips % 2 else 1

    def summary(self, top: int = 10) -> dict:
        uf, opposed, members, neg_roots, marker = self._structure()
        rows = sorted(
            ((sorted(members[x])[:6], sorted(members[y])[:6], self.near.get(self._pair(x, y), 0)) for x, y in sorted(opposed)),
            key=lambda r: (-(len(r[0]) + len(r[1])), r[0], r[1]),
        )
        return {
            "utterances": self.n_utt,
            "opposed_pairs": len(opposed),
            "negative_marker": marker,
            "negative_clusters": [sorted(members[r])[:8] for r in sorted(neg_roots)],
            "examples": rows[:top],
        }
