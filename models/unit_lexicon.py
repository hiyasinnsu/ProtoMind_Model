"""Units from the character LM's own cuts, made consistent by a smaller description (docs/designs/unified_protomind_plan.md
v2.1 §4.2, step 4: "記憶の少なさ").

The two-direction cuts of the character LM are decided token by token, so the same stem can be cut differently in different
sentences, and a frequent combination can stay in one piece. Here the cuts only propose candidate units; a unit inventory
is then kept only where it pays: every line is re-cut (Viterbi) into units from one shared inventory, units are recounted,
and a unit is dropped when it is used fewer than `min_count` times (it costs more to remember than it saves).
A unit used everywhere ("ない" after many stems) is cheap per use, so splitting off a shared part wins over remembering each
combination whole. Nothing here knows Japanese: no word list, no conjugation table, no character classes.

Characters never disappear: any single character can always be used as a unit (the character layer), at a high cost.
"""

from __future__ import annotations

import math
from collections import Counter


class UnitLexicon:
    def __init__(self, max_len: int = 8, min_count: int = 2, iters: int = 5, char_cost: float = 12.0) -> None:
        self.max_len, self.min_count, self.iters, self.char_cost = max_len, min_count, iters, char_cost
        self.logp: dict[str, float] = {}
        self.history: list[dict] = []

    @staticmethod
    def pieces(text: str, cuts: set[int]) -> list[str]:
        b = [0] + sorted(c for c in cuts if 0 < c < len(text)) + [len(text)]
        return [text[i:j] for i, j in zip(b, b[1:]) if j > i]

    def induce(self, lines: list[str], fine_cuts: list[set[int]], main_cuts: list[set[int]], span: int = 3,
               scores: list[list[float]] | None = None) -> None:
        """fine_cuts: an over-cutting rule (candidate edges); main_cuts: the main rule (starting counts).
        scores (optional, 2026-11-27, evaluation doc §4.3): per line, s[i] = how much the character LM says "cut before i"
        (nats); re-cutting then also pays for disagreeing with it (see segment)."""
        cand = Counter()
        for t, fc in zip(lines, fine_cuts):
            ps = self.pieces(t, fc)
            for i in range(len(ps)):
                u = ""
                for k in range(span):
                    if i + k >= len(ps):
                        break
                    u += ps[i + k]
                    if len(u) > self.max_len:
                        break
                    cand[u] += 1
        start = Counter()
        for t, mc in zip(lines, main_cuts):
            start.update(p for p in self.pieces(t, mc) if len(p) <= self.max_len)
        counts = Counter({u: start.get(u, 0) + 0.1 * n for u, n in cand.items()})
        for it in range(self.iters):
            self._set(counts)
            new = Counter()
            for k, t in enumerate(lines):
                new.update(self.segment(t, scores[k] if scores else None))
            counts = Counter({u: n for u, n in new.items() if n >= self.min_count or len(u) == 1})
            counts = self._prune(counts)
            tokens = sum(counts.values())
            corpus_bits = -sum(n * self.logp.get(u, -self.char_cost) for u, n in new.items()) / math.log(2)
            lex_bits = sum(len(u) for u in counts) * math.log2(max(2, len({c for u in counts for c in u})))
            self.history.append({"iter": it, "units": len(counts), "tokens": tokens,
                                 "corpus_bits": round(corpus_bits), "lexicon_bits": round(lex_bits)})
        self._set(counts)

    def _prune(self, counts: Counter) -> Counter:
        """Keep a unit only when remembering it saves more than it costs: uses x (cost of spelling it from the other units
        - cost as one unit) > cost of storing it (its length x the cost of one character). Longest units first."""
        self._set(counts)
        n_chars = max(2, len({c for u in counts for c in u}))
        store = math.log(n_chars)
        keep = Counter(counts)
        for u in sorted(counts, key=lambda x: (-len(x), x)):
            if len(u) == 1:
                continue
            own = -self.logp[u]
            lp = self.logp.pop(u)
            alt = self._cost(u)
            self.logp[u] = lp
            if counts[u] * (alt - own) < len(u) * store:
                del keep[u]
                self.logp.pop(u)
        return keep

    def _cost(self, text: str) -> float:
        n = len(text)
        best = [0.0] + [math.inf] * n
        for j in range(1, n + 1):
            for i in range(max(0, j - self.max_len), j):
                lp = self.logp.get(text[i:j])
                if lp is None:
                    if j - i != 1:
                        continue
                    lp = -self.char_cost
                best[j] = min(best[j], best[i] - lp)
        return best[n]

    def _set(self, counts: Counter) -> None:
        total = sum(counts.values())
        self.logp = {u: math.log(n / total) for u, n in counts.items() if n > 0}

    def segment(self, text: str, s: list[float] | None = None) -> list[str]:
        """Cheapest re-cut. With s: a unit also pays s[k] for every inside position k where s[k] > 0 (not cutting where
        the LM says cut), and -s[j] at its end j < n where s[j] < 0 (cutting where the LM says do not). Weight 1, fixed."""
        n = len(text)
        best = [0.0] + [math.inf] * n
        back = [0] * (n + 1)
        pos = [0.0] * (n + 1)
        if s is not None:
            for k in range(1, n + 1):
                pos[k] = pos[k - 1] + (max(0.0, s[k - 1]) if k - 1 >= 1 else 0.0)   # pos[k] = sum of max(0, s[m]) for 1 <= m < k
        for j in range(1, n + 1):
            end_pen = max(0.0, -s[j]) if (s is not None and j < n) else 0.0
            for i in range(max(0, j - self.max_len), j):
                u = text[i:j]
                lp = self.logp.get(u)
                if lp is None:
                    if j - i != 1:
                        continue
                    lp = -self.char_cost
                c = best[i] - lp
                if s is not None:
                    c += (pos[j] - pos[i + 1]) + end_pen
                if c < best[j]:
                    best[j], back[j] = c, i
        out, j = [], n
        while j > 0:
            out.append(text[back[j]:j])
            j = back[j]
        return out[::-1]

    def cuts(self, text: str, s: list[float] | None = None) -> set[int]:
        out, k = set(), 0
        for u in self.segment(text, s)[:-1]:
            k += len(u)
            out.add(k)
        return out
