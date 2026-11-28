"""Concepts and knowledge from text alone (`baby_mind/text_concepts.py`, Phase 12 v3 stage 3).

No experience channel is needed. For every word the mind hears, the rest of the sentence (the word
replaced by "＿") is recorded as one piece of knowledge about that word ("frame").

- Words: strings that are SUBSTITUTABLE as a whole: in at least `min_subst` different sentence frames,
  another string was heard in exactly the same place ("すしか" in "＿はくだものなんだよ" alternates with
  "すいか"; a fragment such as "かはお" alternates with nothing). Uses the frames that the stage-2
  alternation learner already keeps. The stage-1 segmenter split rare words (heard ~8 times) into
  single characters, so concept words use this criterion instead (2026-11-26).
- A new statement about a word is judged against that word's frames with the character-level
  alternation learner (stage 2): same / paraphrase -> consistent, negated -> contradiction.
- Similar words: each word has a vector of character n-grams of its frames, weighted by how selective
  each n-gram is (n-grams that follow every word, such as "は" or "よ", get weights near 0: tf-idf style,
  a continuous weight, not a list). Unknown properties are inferred from the most similar words'
  frames, with lower confidence; if those neighbours disagree or say nothing, the answer is "unknown".
- Memory is organised by word, so a new sentence is compared only with what is known about the words
  it mentions (no scan over every past sentence).
Innate assumptions: a sentence says something about each word it contains; words that share many
selective contexts are similar things.

Claims (plan stage 3 "explicit knowledge", 2026-11-26): every sentence is also stored as claims
(word w, property word p, form), where the form is the sentence with w -> "＿" and p -> "〈〉". A new
statement about (w, p) is compared ONLY with forms stored for the same (w, p): with both words fixed,
the remaining difference is the way p is said (affirmative / negative / tense), so an exclusive
difference means the two claims cannot both hold, and no learned negation marker is needed. No
stored claim for any (w, p) of the statement -> unknown, unless similar words agree about p.
This replaces judging by whole-sentence paraphrase, which treated different predicates said of the
same things (およぐ / とばない) as paraphrases and produced know-it-all answers.

Stage 4 (nested sentences, 2026-11-26): words said together in one sentence are associated
(`cooc`). When neither direct frames nor similar words decide, a statement whose other words were
all said together with its topic word in some heard sentence is judged "consistent" with low
confidence ("ぽれというしろくてまるいおもちゃ" lets "ぽれはしろいよ" be accepted). No sentence-type
rules: "という" or modifiers are not treated specially.
"""

from __future__ import annotations

import math
import gzip
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from baby_mind.char_alternation import AlternationLearner, clean_text, split_sentences
from baby_mind.segmentation_bayes import BayesSegmenter

SLOT = "＿"


@dataclass
class ConceptConfig:
    min_word_count: int = 2
    min_word_len: int = 2
    max_word_len: int = 6
    min_subst: int = 2
    k_neighbors: int = 5
    agree_share: float = 0.7
    max_frames_per_word: int = 400
    max_compare: int = 25


class TextConceptMind:
    def __init__(self, config: ConceptConfig | None = None, segmenter: BayesSegmenter | None = None,
                 alternation: AlternationLearner | None = None) -> None:
        self.cfg = config or ConceptConfig()
        self.seg = segmenter  # optional: concept words come from substitutability, not from this segmenter
        self.alt = alternation or AlternationLearner()
        self.frames: dict[str, Counter[str]] = defaultdict(Counter)
        self.word_count: Counter[str] = Counter()
        self.gram_df: Counter[str] = Counter()  # in how many words' contexts each n-gram occurs
        self.word_grams: dict[str, Counter[str]] = defaultdict(Counter)
        self._vec_cache: dict[str, dict[str, float]] = {}
        self._cmp_cache: dict[tuple[str, str], str] = {}
        self.cooc: dict[str, Counter[str]] = defaultdict(Counter)
        self._last_evidence: str | None = None
        self.refuted: dict[str, set[str]] = defaultdict(set)  # word -> own claims (frames) that were contradicted
        self.claims: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)  # (w, p) -> forms heard
        self.prop_holders: dict[str, set[str]] = defaultdict(set)  # p -> words w with claims on p
        self.n_heard = 0
        self.subst: Counter[str] = Counter()
        self._subst_seen: set[tuple[tuple[str, str], str]] = set()
        self.sentences: list[str] = []

    # ------------------------------------------------------------------ hearing
    @staticmethod
    def frame_of(sentence: str, word: str) -> str:
        return sentence.replace(word, SLOT, 1)

    @staticmethod
    def grams(frame: str) -> set[str]:
        f = frame.replace(SLOT, "")
        return {f[i:i + n] for n in (2, 3) for i in range(len(f) - n + 1)}

    def _update_subst(self, s: str) -> None:
        """Count, per string, the frames in which some OTHER string was heard in the same place."""
        n = len(s)
        for i in range(n):
            for j in range(i + self.cfg.min_word_len, min(n, i + self.cfg.max_word_len) + 1):
                key = (s[:i], s[j:])
                alts = self.alt.skel_alts.get(key)
                if alts is None or len(alts) < 2:
                    continue
                for a in alts:
                    if len(a) >= self.cfg.min_word_len and (key, a) not in self._subst_seen:
                        self._subst_seen.add((key, a))
                        self.subst[a] += 1

    def is_word(self, w: str) -> bool:
        return self.subst.get(w, 0) >= self.cfg.min_subst

    def words_in(self, s: str) -> list[str]:
        """Non-overlapping substitutable strings, the most substitutable first (ties: the shorter one).

        "すしかは" is substitutable only because "すしか" is, so "すしか" (at least as substitutable,
        shorter) wins; overlapping fragments are then excluded by position.
        """
        n = len(s)
        spans = [(i, j, s[i:j]) for i in range(n) for j in range(i + self.cfg.min_word_len, min(n, i + self.cfg.max_word_len) + 1)
                 if self.is_word(s[i:j])]
        spans.sort(key=lambda t: (-self.subst[t[2]], t[1] - t[0], t[0]))
        taken = [False] * n
        out = []
        for i, j, w in spans:
            if any(taken[i:j]):
                continue
            for k in range(i, j):
                taken[k] = True
            out.append(w)
        return sorted(set(out))

    def hear(self, text: str) -> list[str]:
        parts = split_sentences(text)
        if len(parts) > 1:
            out: list[str] = []
            for part in parts:
                out.extend(self.hear(part))
            return out
        s = clean_text(text)
        self.n_heard += 1
        if not s:
            return []
        # everything learned so far may change: drop cached comparisons and vectors (version change)
        self._cmp_cache.clear()
        self._vec_cache.clear()
        self.alt.observe(s)
        if self.seg is not None:
            self.seg.observe_utterance(s)
        self._update_subst(s)
        self.sentences.append(s)
        toks = self.words_in(s)
        self._store_claims(s, toks)
        for a in set(toks):
            for b in set(toks):
                if a != b:
                    self.cooc[a][b] += 1
        for w in set(toks):
            if len(w) < self.cfg.min_word_len:
                continue
            self.word_count[w] += 1
            fr = self.frame_of(s, w)
            if fr == SLOT:
                continue
            if len(self.frames[w]) < self.cfg.max_frames_per_word or fr in self.frames[w]:
                self.frames[w][fr] += 1
            for g in self.grams(fr):
                if g not in self.word_grams[w]:
                    self.gram_df[g] += 1
                self.word_grams[w][g] += 1
            self._vec_cache.pop(w, None)
        return toks

    # ------------------------------------------------------------------ concepts
    def consolidate(self) -> None:
        """Re-read remembered sentences so that words discovered late also get their earlier frames."""
        self._cmp_cache.clear()
        self._vec_cache.clear()
        for s in self.sentences:
            self._update_subst(s)
        self.cooc = defaultdict(Counter)
        for s in self.sentences:
            ws = set(self.words_in(s))
            for a in ws:
                for b in ws:
                    if a != b:
                        self.cooc[a][b] += 1
        for s in self.sentences:
            for w in self.words_in(s):
                fr = self.frame_of(s, w)
                if fr != SLOT and fr not in self.frames[w] and len(self.frames[w]) < self.cfg.max_frames_per_word:
                    self.frames[w][fr] += 1
                    self.word_count[w] += 1
                    for g in self.grams(fr):
                        if g not in self.word_grams[w]:
                            self.gram_df[g] += 1
                        self.word_grams[w][g] += 1
                    self._vec_cache.pop(w, None)

    def concepts(self) -> list[str]:
        return [w for w, c in self.word_count.items() if c >= self.cfg.min_word_count and self.frames.get(w)]

    def vector(self, w: str) -> dict[str, float]:
        hit = self._vec_cache.get(w)
        if hit is not None:
            return hit
        n_words = max(1, len(self.word_grams))
        v = {g: (1 + math.log(c)) * math.log(n_words / (1 + self.gram_df[g])) for g, c in self.word_grams.get(w, {}).items()}
        v = {g: x for g, x in v.items() if x > 0}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        v = {g: x / norm for g, x in v.items()}
        self._vec_cache[w] = v
        return v

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.vector(a), self.vector(b)
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(x * vb.get(g, 0.0) for g, x in va.items())

    def neighbors(self, w: str, k: int | None = None, pool: list[str] | None = None) -> list[tuple[str, float]]:
        k = k or self.cfg.k_neighbors
        cands = pool if pool is not None else self.concepts()
        sims = [(c, self.similarity(w, c)) for c in cands if c != w]
        sims.sort(key=lambda t: (-t[1], t[0]))
        return [t for t in sims[:k] if t[1] > 0]

    # ------------------------------------------------------------------ judging
    def topic_words(self, text: str) -> list[str]:
        """Words of the statement, found exactly as when hearing (substitutable strings), that are concepts."""
        s = clean_text(text)
        return [w for w in self.words_in(s) if self.frames.get(w)]

    def _against(self, frames: Counter[str], probe_frame: str) -> str | None:
        """'consistent' / 'contradiction' / None by comparing a probe frame with stored frames.

        Only the `max_compare` stored frames sharing the most character bigrams with the probe are
        compared (a speed index; frames sharing nothing cannot be paraphrases or negations of it).
        """
        verdicts = Counter()
        pg = {probe_frame[i:i + 2] for i in range(len(probe_frame) - 1)}
        ranked = sorted(frames, key=lambda fr: (-len(pg & {fr[i:i + 2] for i in range(len(fr) - 1)}), fr))
        for fr in ranked[: self.cfg.max_compare]:
            key = (fr, probe_frame)
            v = self._cmp_cache.get(key)
            if v is None:
                v = self.alt.compare(fr, probe_frame)["verdict"]
                self._cmp_cache[key] = v
            verdicts[v] += 1
        self._last_evidence = None
        if verdicts["contradiction"]:
            self._last_evidence = next(fr for fr in ranked[: self.cfg.max_compare] if self._cmp_cache.get((fr, probe_frame)) == "contradiction")
            return "contradiction"
        if verdicts["same"] or verdicts["paraphrase"]:
            self._last_evidence = next(fr for fr in ranked[: self.cfg.max_compare] if self._cmp_cache.get((fr, probe_frame)) in ("same", "paraphrase"))
            return "consistent"
        return None

    # ------------------------------------------------------------------ claims
    @staticmethod
    def claim_form(sentence: str, w: str, p: str) -> str:
        return sentence.replace(w, "＿", 1).replace(p, "〈〉", 1)

    def _store_claims(self, s: str, toks: list[str]) -> None:
        ws = sorted(set(toks))
        for w in ws:
            for p in ws:
                if w == p or w in p or p in w:
                    continue
                self.claims[(w, p)][self.claim_form(s, w, p)] += 1
                self.prop_holders[p].add(w)

    def _claim_verdict(self, w: str, p: str, form: str) -> str | None:
        stored = self.claims.get((w, p))
        if not stored:
            return None
        same = opp = 0
        for f in stored:
            if f == form:
                same += 1
                continue
            key = (f, form)
            v = self._cmp_cache.get(key)
            if v is None:
                rels = [r for *_, r in self.alt.compare(f, form)["regions"]]
                n_opp = sum(1 for r in rels if r.startswith("exclusive") or r == "polarity")
                n_other = sum(1 for r in rels if r in ("unknown", "different"))
                v = "opposite" if n_opp == 1 and n_other == 0 else ("same" if n_opp == 0 and n_other == 0 else "other")
                self._cmp_cache[key] = v
            if v == "same":
                same += 1
            elif v == "opposite":
                opp += 1
        if same and not opp:
            return "consistent"
        if opp and not same:
            return "contradiction"
        if same and opp:
            return "contradiction" if opp > same else "consistent"
        return None

    def judge_claims(self, text: str) -> dict:
        """Judge by claims about (word, property) pairs; see the module docstring."""
        parts = split_sentences(text)
        if len(parts) > 1:
            js = [self.judge_claims(part) for part in parts]
            for j in js:
                if j["verdict"] == "contradiction":
                    return j
            return max(js, key=lambda j: j.get("confidence", 0.0))
        s = clean_text(text)
        words = sorted(set(self.words_in(s)))
        pairs = [(w, p) for w in words for p in words if w != p and w not in p and p not in w]
        # most informative pairs first: words heard in fewer sentences say more about WHAT is talked
        # about ("すしか", "おおき") than strings that follow almost everything ("いよ", "は…")
        pairs.sort(key=lambda wp: (self.word_count[wp[0]] * self.word_count[wp[1]], wp))
        if not pairs:
            return {"verdict": "unknown", "confidence": 0.0, "reason": "no word pair"}
        for w, p in pairs:
            if self.claim_form(s, w, p).replace("＿", w) in {f.replace("＿", w) for f in self.refuted.get(w, set())}:
                return {"verdict": "contradiction", "confidence": 0.9, "word": w, "property": p, "reason": "I said this and was corrected"}
        for w, p in pairs:
            v = self._claim_verdict(w, p, self.claim_form(s, w, p))
            if v is not None:
                return {"verdict": v, "confidence": 0.9, "word": w, "property": p, "reason": "heard about this word and property"}
        # inference: similar words that have claims on the same property
        best = None
        for w, p in pairs[:4]:  # inference only through the most informative pairs
            holders = self.prop_holders.get(p, set())
            if not holders:
                continue
            votes: Counter[str] = Counter()
            used = []
            for nb, sim in self.neighbors(w, pool=sorted(holders)):
                v = self._claim_verdict(nb, p, self.claim_form(s, w, p).replace("＿", "＿"))
                if v is not None:
                    votes[v] += sim
                    used.append((nb, round(sim, 3), v))
            tot = sum(votes.values())
            if tot > 0 and len(used) >= 2:
                v, val = votes.most_common(1)[0]
                if val / tot >= self.cfg.agree_share:
                    return {"verdict": v, "confidence": round(0.6 * val / tot, 3), "word": w, "property": p,
                            "reason": "inferred from similar words", "neighbors": used}
        return {"verdict": "unknown", "confidence": 0.0, "reason": "nothing heard about these words together"}

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        """Save the whole mind (all memories and statistics) as a gzip-compressed pickle."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return p

    @staticmethod
    def load(path: str | Path) -> "TextConceptMind":
        with gzip.open(Path(path), "rb") as f:
            return pickle.load(f)

    def judge(self, text: str) -> dict:
        """Judge a statement WITHOUT storing it: consistent / contradiction / unknown (+confidence).

        Direct evidence: every known word of the statement is checked against what was heard about it.
        Inference: the statement is taken to be about its RAREST known word (the most informative one,
        e.g. a newly learned name rather than a common predicate); similar words to it are consulted.
        """
        parts = split_sentences(text)
        if len(parts) > 1:  # several sentences: a contradiction in any of them counts
            js = [self.judge(part) for part in parts]
            for j in js:
                if j["verdict"] == "contradiction":
                    return j
            return max(js, key=lambda j: j.get("confidence", 0.0))
        s = clean_text(text)
        words = self.topic_words(s)
        if not words:
            return {"verdict": "unknown", "confidence": 0.0, "reason": "no known word"}
        for w in words:  # a claim of mine that was contradicted before is known to be false
            pf0 = self.frame_of(s, w)
            if pf0 in self.refuted.get(w, set()):
                return {"verdict": "contradiction", "confidence": 0.9, "word": w, "reason": "I said this and was corrected"}
        directs, evid = {}, {}
        for w in words:
            d = self._against(self.frames.get(w, Counter()), self.frame_of(s, w))
            if d is not None:
                directs[w] = d
                evid[w] = self._last_evidence
        if "contradiction" in directs.values():
            w = next(k for k, v in directs.items() if v == "contradiction")
            return {"verdict": "contradiction", "confidence": 0.9, "word": w, "reason": "heard about this word",
                    "evidence": evid[w].replace(SLOT, w) if evid.get(w) else None}
        w = min(words, key=lambda x: (self.word_count[x], -len(x), x))
        if w in directs:
            return {"verdict": "consistent", "confidence": 0.9, "word": w, "reason": "heard about this word",
                    "evidence": evid[w].replace(SLOT, w) if evid.get(w) else None}
        pf = self.frame_of(s, w)
        votes: Counter[str] = Counter()
        used = []
        nb_evid = {}
        for nb, sim in self.neighbors(w):
            v = self._against(self.frames.get(nb, Counter()), pf)
            if v is not None:
                votes[v] += sim
                used.append((nb, round(sim, 3), v))
                nb_evid.setdefault(v, self._last_evidence)
        tot = sum(votes.values())
        if tot > 0 and len(used) >= 2:
            best, val = votes.most_common(1)[0]
            if val / tot >= self.cfg.agree_share:
                ev = nb_evid.get(best)
                return {"verdict": best, "confidence": round(0.6 * val / tot, 3), "word": w,
                        "reason": "inferred from similar words", "neighbors": used,
                        "evidence": ev.replace(SLOT, w) if ev else None}
        others = [u for u in words if u != w]
        if others and all(self.cooc[w].get(u, 0) > 0 for u in others):
            return {"verdict": "consistent", "confidence": 0.3, "word": w, "reason": "said together in one sentence",
                    "neighbors": used}
        return {"verdict": "unknown", "confidence": 0.0, "word": w, "reason": "nothing heard; similar words do not agree",
                "neighbors": used}
