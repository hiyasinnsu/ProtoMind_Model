"""Whole-history Bayesian word segmentation (`baby_mind/segmentation_bayes.py`, Phase 12 v3 stage 1).

Replaces the windowed (last-320-sentences) voting/EM segmenter for the v3 pipeline.

Model (one formula, no hand rules about particles, scripts or connectors):
  P(w | v)  = (c(v, w) + beta  * P1(w)) / (c(v) + beta)          word bigram, Dirichlet smoothed
  P1(w)     = (c(w)    + alpha * P0(w)) / (N    + alpha)          word unigram
  P0(w)     = Poisson(len(w); lam) * prod_i Pc(w_i | w_{i-1})      spelling model of a NEW word
  Pc        = character bigram estimated from every character heard (interpolated with unigram)
  log P(segmentation) = sum_k log P(w_k | w_{k-1}) + log P(</s> | w_last) + sum_k hook(w_k)
`hook(w)` is the slot through which upper layers (constructions, concepts) add their evidence
(stage 3); with no hook the segmenter is purely the word model.

Learning keeps EVERY heard sentence and its current segmentation (no window):
  - a new sentence is segmented (Viterbi) under the current model and its counts are added;
  - after every sentence, `resample_per_step` past sentences drawn uniformly from the WHOLE history
    are re-segmented with their own counts removed (leave-one-out), so early mistakes get fixed;
  - alpha, beta and lam are re-estimated from the data (empirical Bayes on a grid, lam = mean word
    length) instead of being hand-set.
Innate bounds: max word length `max_len` (a capacity limit, like L_max in v2).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

_PUNCT = re.compile(r"[\s、。！？!?,.・…「」『』（）()\[\]【】～〜ー]+$|^[\s、。！？!?,.・…「」『』（）()\[\]【】～〜]+")
BOS, EOS = "<s>", "</s>"
GRID = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)


def clean_text(text: str) -> str:
    """Remove whitespace and punctuation marks (they are not part of the spoken string)."""
    return re.sub(r"[\s、。！？!?,.・…「」『』（）()\[\]【】]+", "", text)


@dataclass
class BayesSegConfig:
    max_len: int = 10
    resample_per_step: int = 10
    reestimate_every: int = 200
    seed: int = 20261126


class BayesSegmenter:
    def __init__(self, config: BayesSegConfig | None = None, hook: Callable[[str], float] | None = None) -> None:
        self.cfg = config or BayesSegConfig()
        self.hook = hook
        self.rng = random.Random(self.cfg.seed)
        self.uni: Counter[str] = Counter()
        self.bi: Counter[tuple[str, str]] = Counter()
        self.prev_tot: Counter[str] = Counter()
        self.N = 0
        self.cu: Counter[str] = Counter()
        self.cb: Counter[tuple[str, str]] = Counter()
        self.n_chars = 0
        self.n_starts = 0  # sentence starts: denominator of P(first character)
        self.alpha = 10.0
        self.beta = 10.0
        self.lam = 2.0
        self.sents: list[tuple[str, list[str]]] = []
        self._p0_cache: dict[str, float] = {}
        self.boundary = None  # optional fallback R1 expert with boundary_probs(s) -> [p_1 .. p_{n-1}]
        self._bcache: dict[str, tuple[list[float], list[float]]] = {}
        self.turn_count = 0

    # ------------------------------------------------------------------ probabilities
    def _log_p0(self, w: str) -> float:
        hit = self._p0_cache.get(w)
        if hit is not None:
            return hit
        V = max(1, len(self.cu))
        lp = 0.0
        prev = BOS
        for ch in w:
            pu = (self.cu[ch] + 1.0) / (self.n_chars + V + 1.0)
            tot_prev = self.cu[prev] if prev != BOS else self.n_starts
            pb = (self.cb[(prev, ch)] + 1.0 * pu) / (tot_prev + 1.0)
            lp += math.log(pb)
            prev = ch
        L = len(w)
        lp += L * math.log(self.lam) - self.lam - math.lgamma(L + 1)  # Poisson length prior
        self._p0_cache[w] = lp
        return lp

    def _p1(self, w: str) -> float:
        if w == EOS:
            return (self.uni[EOS] + self.alpha * 1e-3) / (self.N + self.alpha)
        return (self.uni[w] + self.alpha * math.exp(self._log_p0(w))) / (self.N + self.alpha)

    def _log_p2(self, w: str, v: str) -> float:
        return math.log((self.bi[(v, w)] + self.beta * self._p1(w)) / (self.prev_tot[v] + self.beta))

    # ------------------------------------------------------------------ counts
    def _add(self, toks: list[str], sign: int) -> None:
        prev = BOS
        for w in toks + [EOS]:
            self.uni[w] += sign
            self.bi[(prev, w)] += sign
            self.prev_tot[prev] += sign
            self.N += sign
            prev = w

    def _add_chars(self, s: str) -> None:
        self._p0_cache.clear()  # the spelling model changed: cached new-word probabilities are stale
        self.n_starts += 1
        prev = BOS
        for ch in s:
            self.cu[ch] += 1
            self.cb[(prev, ch)] += 1
            self.n_chars += 1
            prev = ch

    # ------------------------------------------------------------------ decoding
    def set_boundary_expert(self, expert) -> None:
        self.boundary = expert
        self._bcache.clear()

    def _bterms(self, s: str) -> tuple[list[float], list[float]]:
        """log p_j (boundary after position j) and prefix sums of log(1 - p_m) (no boundary)."""
        hit = self._bcache.get(s)
        if hit is not None:
            return hit
        n = len(s)
        logb = [0.0] * (n + 1)
        pre = [0.0] * (n + 1)
        if self.boundary is not None and n >= 2:
            ps = self.boundary.boundary_probs(s)
            for j, pj in enumerate(ps, start=1):
                pj = min(max(pj, 1e-6), 1 - 1e-6)
                logb[j] = math.log(pj)
                pre[j] = pre[j - 1] + math.log(1 - pj)
            for j in range(len(ps) + 1, n + 1):
                pre[j] = pre[j - 1]
        self._bcache[s] = (logb, pre)
        return logb, pre

    def _word_bterm(self, s: str, i: int, j: int, logb: list[float], pre: list[float]) -> float:
        """Boundary expert's log-probability for a word s[i:j]: no boundary inside, a boundary at j."""
        if self.boundary is None:
            return 0.0
        inside = pre[j - 1] - pre[i] if j - 1 > i else 0.0
        return inside + (logb[j] if j < len(s) else 0.0)

    def _viterbi(self, s: str) -> list[str]:
        n = len(s)
        if n == 0:
            return []
        L = self.cfg.max_len
        # best[j][k]: best log prob of s[:j] whose last word has length k
        best: list[dict[int, float]] = [dict() for _ in range(n + 1)]
        back: list[dict[int, int]] = [dict() for _ in range(n + 1)]
        best[0][0] = 0.0
        logb, pre = self._bterms(s)
        for j in range(1, n + 1):
            for k in range(1, min(L, j) + 1):
                w = s[j - k:j]
                i = j - k
                bonus = (self.hook(w) if self.hook is not None else 0.0) + self._word_bterm(s, i, j, logb, pre)
                cand_best, cand_k = -1e300, -1
                for kp, val in best[i].items():
                    v = BOS if kp == 0 else s[i - kp:i]
                    sc = val + self._log_p2(w, v)
                    if sc > cand_best:
                        cand_best, cand_k = sc, kp
                best[j][k] = cand_best + bonus
                back[j][k] = cand_k
        fin, kbest = -1e300, 1
        for k, val in best[n].items():
            sc = val + self._log_p2(EOS, s[n - k:n])
            if sc > fin:
                fin, kbest = sc, k
        toks: list[str] = []
        j, k = n, kbest
        while j > 0:
            toks.append(s[j - k:j])
            kp = back[j][k]
            j, k = j - k, kp
        toks.reverse()
        return toks

    def _sample(self, s: str) -> list[str]:
        """Forward-filtering backward-sampling: draw a segmentation in proportion to its probability.

        Used while LEARNING so that early choices are not frozen (a fixed best guess keeps whatever
        chunks it started with). `segment()` still returns the single most probable segmentation.
        """
        n = len(s)
        if n == 0:
            return []
        L = self.cfg.max_len
        fwd: list[dict[int, float]] = [dict() for _ in range(n + 1)]
        fwd[0][0] = 0.0
        logb, pre = self._bterms(s)
        for j in range(1, n + 1):
            for k in range(1, min(L, j) + 1):
                w = s[j - k:j]
                i = j - k
                bonus = (self.hook(w) if self.hook is not None else 0.0) + self._word_bterm(s, i, j, logb, pre)
                terms = [val + self._log_p2(w, BOS if kp == 0 else s[i - kp:i]) for kp, val in fwd[i].items()]
                m = max(terms)
                fwd[j][k] = m + math.log(sum(math.exp(t - m) for t in terms)) + bonus

        def draw(weights: list[tuple[int, float]]) -> int:
            m = max(lw for _, lw in weights)
            ps = [(k, math.exp(lw - m)) for k, lw in weights]
            r = self.rng.random() * sum(p for _, p in ps)
            for k, p in ps:
                r -= p
                if r <= 0:
                    return k
            return ps[-1][0]

        k = draw([(k, val + self._log_p2(EOS, s[n - k:n])) for k, val in fwd[n].items()])
        toks: list[str] = []
        j = n
        while j > 0:
            w = s[j - k:j]
            toks.append(w)
            i = j - k
            if i == 0:
                break
            k = draw([(kp, val + self._log_p2(w, s[i - kp:i])) for kp, val in fwd[i].items() if kp > 0])
            j = i
        toks.reverse()
        return toks

    def _log_prob_seg(self, toks: list[str]) -> float:
        lp, prev = 0.0, BOS
        for w in toks + [EOS]:
            lp += self._log_p2(w, prev)
            prev = w
        return lp

    # ------------------------------------------------------------------ learning
    def _reestimate(self) -> None:
        """Empirical Bayes: pick alpha, beta maximising leave-one-out likelihood of a sample."""
        if not self.sents:
            return
        tot_len = sum(len(w) for _, t in self.sents for w in t)
        tot_w = sum(len(t) for _, t in self.sents)
        self.lam = max(1.0, tot_len / max(1, tot_w))
        sample = self.rng.sample(self.sents, min(150, len(self.sents)))
        best = (-1e300, self.alpha, self.beta)
        old = (self.alpha, self.beta)
        for a in GRID:
            for b in GRID:
                self.alpha, self.beta = a, b
                self._p0_cache.clear()
                ll = 0.0
                for _, toks in sample:
                    self._add(toks, -1)
                    ll += self._log_prob_seg(toks)
                    self._add(toks, +1)
                if ll > best[0]:
                    best = (ll, a, b)
        self.alpha, self.beta = best[1], best[2] if best[0] > -1e300 else old
        self._p0_cache.clear()

    def _resample_one(self) -> None:
        idx = self.rng.randrange(len(self.sents))
        s, toks = self.sents[idx]
        self._add(toks, -1)
        new = self._sample(s)
        self._add(new, +1)
        self.sents[idx] = (s, new)

    def observe_utterance(self, text: str) -> list[str]:
        s = clean_text(text)
        self.turn_count += 1
        if not s:
            return []
        self._add_chars(s)
        if self.turn_count % 50 == 0:
            self._p0_cache.clear()
        toks = self._sample(s)
        self._add(toks, +1)
        self.sents.append((s, toks))
        for _ in range(self.cfg.resample_per_step):
            self._resample_one()
        if self.turn_count % self.cfg.reestimate_every == 0:
            self._reestimate()
        return self.segment(s)

    def consolidate(self, sweeps: int = 1) -> None:
        """Re-segment EVERY remembered sentence `sweeps` times (offline review of the whole history)."""
        for _ in range(sweeps):
            order = list(range(len(self.sents)))
            self.rng.shuffle(order)
            for idx in order:
                s, toks = self.sents[idx]
                self._add(toks, -1)
                new = self._sample(s)
                self._add(new, +1)
                self.sents[idx] = (s, new)
            self._p0_cache.clear()
            self._reestimate()

    def segment(self, text: str, *, allow_refresh: bool = True) -> list[str]:  # noqa: ARG002 (API compat)
        return self._viterbi(clean_text(text))

    # ------------------------------------------------------------------ inspection
    @property
    def words(self) -> set[str]:
        """Strings currently used as words in >= 3 sentence positions with >= 2 different neighbours."""
        left: dict[str, set[str]] = {}
        for (v, w), c in self.bi.items():
            if c > 0 and w != EOS:
                left.setdefault(w, set()).add(v)
        return {w for w, c in self.uni.items() if w != EOS and c >= 3 and len(left.get(w, ())) >= 2}

    def stats(self) -> dict:
        return {"sentences": len(self.sents), "types": sum(1 for w, c in self.uni.items() if c > 0 and w != EOS),
                "alpha": self.alpha, "beta": self.beta, "lam": round(self.lam, 3)}
