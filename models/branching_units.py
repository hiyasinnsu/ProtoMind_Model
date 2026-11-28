"""Dynamic paradigm discovery & growing branching unit tree over a bidirectional CharLM
(docs/designs/unified_protomind_plan.md v2.1 §4.2, docs/evaluations/first_step_segmentation.md §4.5 v2).

Design constraints (docs/principles.md):
- Language-agnostic: ZERO hardcoded Japanese characters, endings, negation markers, punctuation, or char classes.
- No fixed frequency vocabulary: unknown character sequences fall back to the character layer and dynamically sprout
  new immutable unit IDs once seen attaching to productive paradigm branches.
- Preserves contextual ambiguity (top-K boundary hypotheses) rather than committing to one fixed cut everywhere.
"""

from __future__ import annotations

import heapq
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import torch

from models.char_lm import CharLM, CharVocab


def two_way_batch_entropies(
    texts: list[str],
    fwd_lm: CharLM,
    fwd_vocab: CharVocab,
    bwd_lm: CharLM,
    bwd_vocab: CharVocab,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute forward and backward character-level entropies matching two_way_cut_fns() in batches."""
    fwd_ids = [fwd_vocab.encode("\n" + t) for t in texts]
    bwd_ids = [bwd_vocab.encode("\n" + t[::-1]) for t in texts]
    hf_raw = fwd_lm.batch_entropies(fwd_ids, device, batch_size=batch_size)
    hb_raw = bwd_lm.batch_entropies(bwd_ids, device, batch_size=batch_size)
    hf_list: list[list[float]] = []
    hb_list: list[list[float]] = []
    for t, hf, hbr in zip(texts, hf_raw, hb_raw):
        n = len(t)
        hf_t = hf[1:]
        hb_r = hbr[1:]
        hb_t = [hb_r[n - 1 - k] for k in range(n)]
        hf_list.append(hf_t)
        hb_list.append(hb_t)
    return hf_list, hb_list


def _rises(hf: list[float], hb: list[float]) -> tuple[list[float], list[float]]:
    n = len(hf)
    f = [0.0] * n
    b = [0.0] * n
    for i in range(1, n):
        df = hf[i] - hf[i - 1]
        db = hb[i - 1] - hb[i]
        f[i] = 0.0 if math.isnan(df) else df
        b[i] = 0.0 if math.isnan(db) else db
    return f, b


class GrowingUnitTree:
    """Discovers cross-stem paradigmatic alternations via CharLM substitution and grows immutable unit branches."""

    def __init__(self, max_l: int = 6, max_r: int = 4, reservoir_k: int = 16, seed: int = 20261127,
                 b_gate: float = 0.3, smooth_pen: float = 0.2) -> None:
        self.max_l = max_l
        self.max_r = max_r
        self.reservoir_k = reservoir_k
        self.seed = seed
        self.b_gate = b_gate
        self.smooth_pen = smooth_pen
        self._rng = random.Random(seed)

        self.unit_to_id: dict[str, int] = {}
        self.id_to_unit: list[str] = []

        self.right_of: dict[str, Counter[str]] = defaultdict(Counter)
        self.left_of: dict[str, Counter[str]] = defaultdict(Counter)
        self.contexts_by_ending: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        self._ctx_seen: Counter[str] = Counter()

        self.paradigm_partners: dict[str, dict[str, float]] = defaultdict(dict)
        self.phi_right: dict[str, float] = {}
        self.phi_left: dict[str, float] = {}
        self.paradigm_clusters: list[list[str]] = []
        self.stats: dict = {}

    def sprout(self, unit: str) -> tuple[int, bool]:
        """Register `unit` with an immutable monotonic ID. Existing IDs never change."""
        if unit in self.unit_to_id:
            return self.unit_to_id[unit], False
        uid = len(self.id_to_unit)
        self.unit_to_id[unit] = uid
        self.id_to_unit.append(unit)
        return uid, True

    def observe_stream(
        self,
        texts: Iterable[str],
        fwd_lm: CharLM,
        fwd_vocab: CharVocab,
        bwd_lm: CharLM,
        bwd_vocab: CharVocab,
        device: torch.device,
        chunk_size: int = 512,
        batch_size: int = 64,
    ) -> int:
        """Scan texts incrementally, accumulating candidate (L, R) co-occurrences and real contexts."""
        buf: list[str] = []
        n_lines = 0
        for line in texts:
            if len(line) < 2:
                continue
            buf.append(line)
            if len(buf) >= chunk_size:
                self._observe_chunk(buf, fwd_lm, fwd_vocab, bwd_lm, bwd_vocab, device, batch_size)
                n_lines += len(buf)
                buf.clear()
        if buf:
            self._observe_chunk(buf, fwd_lm, fwd_vocab, bwd_lm, bwd_vocab, device, batch_size)
            n_lines += len(buf)
        return n_lines

    def _observe_chunk(
        self,
        texts: list[str],
        fwd_lm: CharLM,
        fwd_vocab: CharVocab,
        bwd_lm: CharLM,
        bwd_vocab: CharVocab,
        device: torch.device,
        batch_size: int,
    ) -> None:
        hf_list, hb_list = two_way_batch_entropies(texts, fwd_lm, fwd_vocab, bwd_lm, bwd_vocab, device, batch_size)
        for t, hf, hb in zip(texts, hf_list, hb_list):
            n = len(t)
            f, b = _rises(hf, hb)
            cuts = [0] + [i for i in range(1, n) if f[i] > 0.0 or b[i] > 0.0] + [n]
            for k in range(1, len(cuts) - 1):
                i = cuts[k]
                l_spans = []
                for step_l in (1, 2):
                    if k - step_l >= 0:
                        a = cuts[k - step_l]
                        if 1 <= i - a <= self.max_l:
                            l_spans.append((a, t[a:i]))
                r_spans = []
                for step_r in (1, 2):
                    if k + step_r < len(cuts):
                        c_end = cuts[k + step_r]
                        if 1 <= c_end - i <= self.max_r:
                            r_spans.append((c_end, t[i:c_end]))
                for a, l_str in l_spans:
                    ctx_l = t[max(0, a - 16):a]
                    for c_end, r_str in r_spans:
                        self.right_of[l_str][r_str] += 1
                        self.left_of[r_str][l_str] += 1
                        ctx_r = t[c_end:c_end + 16]
                        self._ctx_seen[r_str] += 1
                        seen = self._ctx_seen[r_str]
                        box = self.contexts_by_ending[r_str]
                        item = (ctx_l, l_str, r_str, ctx_r)
                        if len(box) < self.reservoir_k:
                            box.append(item)
                        else:
                            idx = self._rng.randrange(seen)
                            if idx < self.reservoir_k:
                                box[idx] = item

    def verify_paradigms(
        self,
        fwd_lm: CharLM,
        fwd_vocab: CharVocab,
        bwd_lm: CharLM,
        bwd_vocab: CharVocab,
        device: torch.device,
        min_stems: int = 5,
        min_shared_stems: int = 3,
        min_jaccard: float = 0.08,
        min_sub_gain: float = 0.25,
        mutual_top_k: int = 5,
        max_candidates: int = 200,
        max_pairs: int = 2000,
        batch_size: int = 64,
    ) -> dict:
        """Verify paradigmatic alternation via tight forward/backward CharLM substitution and mutual clustering."""
        rng = random.Random(self.seed)
        cands = sorted(
            (r for r, stems in self.left_of.items() if len(stems) >= min_stems and self.contexts_by_ending.get(r)),
            key=lambda r: (-len(self.left_of[r]), r),
        )[:max_candidates]
        stem_sets = {r: set(self.left_of[r]) for r in cands}

        pairs: list[tuple[float, int, str, str]] = []
        for idx_a, r1 in enumerate(cands):
            s1 = stem_sets[r1]
            for r2 in cands[idx_a + 1:]:
                s2 = stem_sets[r2]
                shared = len(s1 & s2)
                if shared < min_shared_stems:
                    continue
                jacc = shared / max(1, len(s1 | s2))
                if jacc >= min_jaccard:
                    pairs.append((jacc, shared, r1, r2))
        pairs.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
        pairs = pairs[:max_pairs]

        if not pairs:
            self.stats = {"candidates": len(cands), "pairs_tested": 0, "verified_pairs": 0,
                          "phi_right": 0, "phi_left": 0, "clusters": 0, "units": len(self.id_to_unit)}
            return self.stats

        involved_r = sorted({r1 for _, _, r1, _ in pairs} | {r2 for _, _, _, r2 in pairs})
        ctxs_of = {r: self.contexts_by_ending[r][:8] for r in involved_r}
        rand_pool = cands if len(cands) >= 2 else involved_r

        base_items: list[tuple[list[int], int, int]] = []
        base_slices: dict[str, tuple[int, int]] = {}
        for r1 in involved_r:
            start_idx = len(base_items)
            alts = [x for x in rand_pool if x != r1]
            for ctx_l, l_str, _, _ in ctxs_of[r1]:
                picks = rng.sample(alts, min(4, len(alts))) if alts else [r1]
                prefix = "\n" + ctx_l + l_str
                p_len = len(prefix)
                for rr in picks:
                    ids = fwd_vocab.encode(prefix + rr)
                    base_items.append((ids, p_len, len(ids)))
            base_slices[r1] = (start_idx, len(base_items))

        base_lps = fwd_lm.batch_span_logprobs(base_items, device, batch_size=batch_size)
        base_mean = {r1: sum(base_lps[a:b]) / max(1, b - a) for r1, (a, b) in base_slices.items()}

        sub_items: list[tuple[list[int], int, int]] = []
        sub_slices: list[tuple[str, str, int, int]] = []
        for _, _, r1, r2 in pairs:
            for src, dst in ((r1, r2), (r2, r1)):
                a = len(sub_items)
                for ctx_l, l_str, _, _ in ctxs_of[src]:
                    prefix = "\n" + ctx_l + l_str
                    ids = fwd_vocab.encode(prefix + dst)
                    sub_items.append((ids, len(prefix), len(ids)))
                sub_slices.append((src, dst, a, len(sub_items)))

        sub_lps = fwd_lm.batch_span_logprobs(sub_items, device, batch_size=batch_size)
        fwd_gains: dict[tuple[str, str], float] = {}
        fwd_pass_r: set[str] = set()
        for src, dst, a, b in sub_slices:
            gain = (sum(sub_lps[a:b]) / max(1, b - a)) - base_mean[src]
            fwd_gains[(src, dst)] = gain
            if gain >= min_sub_gain:
                fwd_pass_r.add(src)
                fwd_pass_r.add(dst)

        all_stems = sorted({l for r in cands for l in stem_sets[r]})
        bwd_gains: dict[str, float] = {}
        bwd_sub_items: list[tuple[list[int], int, int]] = []
        bwd_base_items: list[tuple[list[int], int, int]] = []
        bwd_slices: list[tuple[str, int, int, int, int]] = []
        for r in sorted(fwd_pass_r):
            r_stems = sorted(stem_sets[r])
            s_a, b_a = len(bwd_sub_items), len(bwd_base_items)
            for _, l_orig, _, ctx_r in ctxs_of[r]:
                prefix_rev = "\n" + ctx_r[::-1] + r[::-1]
                p_len = len(prefix_rev)
                same_alts = [x for x in r_stems if x != l_orig]
                if not same_alts:
                    continue
                for l_alt in rng.sample(same_alts, min(4, len(same_alts))):
                    ids = bwd_vocab.encode(prefix_rev + l_alt[::-1])
                    bwd_sub_items.append((ids, p_len, len(ids)))
                other_alts = [x for x in all_stems if x not in stem_sets[r]] or all_stems
                for l_rand in rng.sample(other_alts, min(4, len(other_alts))):
                    ids = bwd_vocab.encode(prefix_rev + l_rand[::-1])
                    bwd_base_items.append((ids, p_len, len(ids)))
            bwd_slices.append((r, s_a, len(bwd_sub_items), b_a, len(bwd_base_items)))

        bwd_sub_lps = bwd_lm.batch_span_logprobs(bwd_sub_items, device, batch_size=batch_size) if bwd_sub_items else []
        bwd_base_lps = bwd_lm.batch_span_logprobs(bwd_base_items, device, batch_size=batch_size) if bwd_base_items else []
        for r, sa, sb, ba, bb in bwd_slices:
            bwd_gains[r] = (sum(bwd_sub_lps[sa:sb]) / (sb - sa) - sum(bwd_base_lps[ba:bb]) / (bb - ba)) if (sb > sa and bb > ba) else float("-inf")

        self.paradigm_partners.clear()
        self.phi_right.clear()
        self.phi_left.clear()
        sym_score: dict[tuple[str, str], float] = {}
        verified_edges = 0
        for _, _, r1, r2 in pairs:
            if bwd_gains.get(r1, float("-inf")) < min_sub_gain or bwd_gains.get(r2, float("-inf")) < min_sub_gain:
                continue
            g12 = fwd_gains.get((r1, r2), float("-inf"))
            g21 = fwd_gains.get((r2, r1), float("-inf"))
            if g12 >= min_sub_gain and g21 >= min_sub_gain:
                self.paradigm_partners[r1][r2] = round(g12, 4)
                self.paradigm_partners[r2][r1] = round(g21, 4)
                sym_score[(r1, r2)] = g12 + g21
                sym_score[(r2, r1)] = g12 + g21
                verified_edges += 1

        # Mutual top-K nearest-partner graph prevents giant 1-cluster chaining across catch-all tokens
        top_nbrs: dict[str, set[str]] = {}
        for r, partners in self.paradigm_partners.items():
            ranked = sorted(partners, key=lambda p: (-sym_score[(r, p)], p))[:mutual_top_k]
            top_nbrs[r] = set(ranked)

        mutual_adj: dict[str, list[str]] = defaultdict(list)
        for r, nbrs in top_nbrs.items():
            for p in nbrs:
                if r in top_nbrs.get(p, ()):
                    mutual_adj[r].append(p)

        for r in sorted(self.paradigm_partners):
            n_m = len(mutual_adj[r])
            if n_m > 0:
                self.phi_right[r] = 0.35 * math.log1p(n_m) + 0.15 * math.log1p(len(self.left_of[r]))
                self.sprout(r)

        for l_str in sorted(self.right_of):
            n_verified = sum(1 for r in self.right_of[l_str] if r in self.phi_right)
            if n_verified >= 2:
                self.phi_left[l_str] = math.log1p(n_verified)
                self.sprout(l_str)

        visited: set[str] = set()
        clusters: list[list[str]] = []
        for r in sorted(self.phi_right):
            if r in visited:
                continue
            stack = [r]
            comp: list[str] = []
            visited.add(r)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in mutual_adj.get(cur, ()):
                    if nxt in self.phi_right and nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            comp.sort(key=lambda x: (-len(self.left_of[x]), x))
            clusters.append(comp)
        clusters.sort(key=lambda c: (-len(c), -sum(len(self.left_of[x]) for x in c), c[0]))
        self.paradigm_clusters = clusters

        self.stats = {
            "candidates": len(cands),
            "pairs_tested": len(pairs),
            "verified_pairs": verified_edges,
            "phi_right": len(self.phi_right),
            "phi_left": len(self.phi_left),
            "clusters": len(self.paradigm_clusters),
            "units": len(self.id_to_unit),
        }
        return self.stats

    def score_boundaries(self, text: str, hf: list[float], hb: list[float]) -> list[float]:
        """Score every internal gap i (1..n-1) in nats: two-way rise + gated paradigm bonuses - stem cohesion."""
        n = len(text)
        scores = [0.0] * n
        f, b = _rises(hf, hb)

        right_best = [0.0] * n
        for i in range(1, n):
            best = 0.0
            for kr in range(1, min(self.max_r, n - i) + 1):
                val = self.phi_right.get(text[i:i + kr])
                if val is not None and val > best:
                    best = val
            right_best[i] = best

        left_best = [0.0] * n
        for i in range(1, n):
            best = 0.0
            for kl in range(1, min(self.max_l, i) + 1):
                val = self.phi_left.get(text[i - kl:i])
                if val is not None and val > best:
                    best = val
            left_best[i] = best

        inner_pen = [0.0] * n
        for a in range(n):
            for kl in range(2, min(self.max_l, n - a) + 1):
                end_pos = a + kl
                l_val = self.phi_left.get(text[a:end_pos])
                if l_val is None:
                    continue
                if end_pos == n or right_best[end_pos] > 0.0:
                    pen = 0.5 * l_val
                    for i in range(a + 1, end_pos):
                        if pen > inner_pen[i]:
                            inner_pen[i] = pen

        # Smoothness inside contiguous low-entropy spans (<= max_l) before a verified ending
        if self.smooth_pen > 0.0:
            for b_end in range(2, n):
                if right_best[b_end] <= 0.0:
                    continue
                for back in range(1, min(self.max_l, b_end)):
                    i = b_end - back
                    if f[i] <= 0.0 and b[i] <= self.b_gate:
                        if self.smooth_pen > inner_pen[i]:
                            inner_pen[i] = self.smooth_pen
                    else:
                        break

        for i in range(1, n):
            s = f[i] + b[i]
            if b[i] > self.b_gate and right_best[i] > 0.0:
                s += right_best[i]
            if (f[i] > 0.0 or b[i] > self.b_gate) and left_best[i] > 0.0 and right_best[i] > 0.0:
                s += 0.35 * min(left_best[i], right_best[i])
            s -= inner_pen[i]
            scores[i] = s
        return scores

    def cuts(self, text: str, hf: list[float], hb: list[float]) -> set[int]:
        scores = self.score_boundaries(text, hf, hb)
        return {i for i in range(1, len(text)) if scores[i] > 0.0}

    @staticmethod
    def _pieces(text: str, cuts: set[int]) -> list[str]:
        b = [0] + sorted(c for c in cuts if 0 < c < len(text)) + [len(text)]
        return [text[i:j] for i, j in zip(b, b[1:]) if j > i]

    def segment_candidates(self, text: str, hf: list[float], hb: list[float], top_k: int = 3) -> list[tuple[float, list[str], set[int]]]:
        """Return exact top-K highest-scoring boundary hypotheses preserving contextual ambiguity."""
        n = len(text)
        if n <= 1:
            return [(0.0, [text] if text else [], set())]
        scores = self.score_boundaries(text, hf, hb)
        base_cuts = {i for i in range(1, n) if scores[i] > 0.0}
        base_score = sum(max(0.0, scores[i]) for i in range(1, n))

        costs = sorted((abs(scores[i]), i) for i in range(1, n))
        limit = min(len(costs), top_k)
        heap: list[tuple[float, int, tuple[int, ...]]] = [(0.0, 0, ())]
        out: list[tuple[float, list[str], set[int]]] = []
        while heap and len(out) < top_k:
            regret, start, flipped = heapq.heappop(heap)
            fset = set(flipped)
            cuts = (base_cuts - fset) | (fset - base_cuts)
            out.append((round(base_score - regret, 4), self._pieces(text, cuts), cuts))
            for j in range(start, limit):
                c_val, pos = costs[j]
                heapq.heappush(heap, (regret + c_val, j + 1, flipped + (pos,)))
        return out

    def observe_unseen_and_segment(self, text: str, hf: list[float], hb: list[float]) -> tuple[list[str], set[int], list[tuple[str, int]]]:
        """Segment `text` and dynamically sprout any unseen multi-char left piece preceding a verified right branch."""
        cuts = self.cuts(text, hf, hb)
        pieces = self._pieces(text, cuts)
        sprouted: list[tuple[str, int]] = []
        for idx in range(len(pieces) - 1):
            l_piece, r_piece = pieces[idx], pieces[idx + 1]
            if len(l_piece) >= 2 and r_piece in self.phi_right:
                self.right_of[l_piece][r_piece] += 1
                self.left_of[r_piece][l_piece] += 1
                uid, is_new = self.sprout(l_piece)
                if is_new:
                    sprouted.append((l_piece, uid))
        return pieces, cuts, sprouted

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_l": self.max_l,
            "max_r": self.max_r,
            "seed": self.seed,
            "b_gate": self.b_gate,
            "smooth_pen": self.smooth_pen,
            "id_to_unit": self.id_to_unit,
            "phi_right": self.phi_right,
            "phi_left": self.phi_left,
            "paradigm_partners": {k: dict(v) for k, v in self.paradigm_partners.items()},
            "paradigm_clusters": self.paradigm_clusters,
            "stats": self.stats,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> GrowingUnitTree:
        d = json.loads(path.read_text(encoding="utf-8"))
        tree = cls(max_l=d["max_l"], max_r=d["max_r"], seed=d["seed"],
                   b_gate=d.get("b_gate", 0.3), smooth_pen=d.get("smooth_pen", 0.2))
        tree.id_to_unit = list(d["id_to_unit"])
        tree.unit_to_id = {u: i for i, u in enumerate(tree.id_to_unit)}
        tree.phi_right = dict(d["phi_right"])
        tree.phi_left = dict(d["phi_left"])
        for k, v in d["paradigm_partners"].items():
            tree.paradigm_partners[k] = dict(v)
        tree.paradigm_clusters = list(d["paradigm_clusters"])
        tree.stats = dict(d.get("stats", {}))
        return tree
