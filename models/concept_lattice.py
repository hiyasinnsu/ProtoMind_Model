"""Concept memory by subdivision (moved from baby_mind/partition_lattice.py on 2026-11-26 so that it is part of
the one ProtoMind system; the original file is kept as the record of Phase 12 v2.1).

Accumulated 3-State & MDL Split/Merge Partition Lattice (`baby_mind/partition_lattice.py`).

Implements Design Doc v2.0 §3.3 strictly without domain-specific feature axes or word lists:
- Elements are opaque tokens/event IDs observed via Channel 1/2.
- 3-state evidence ledger per (concept_id, element): +1 (HAS), -1 (LACKS), 0 (UNKNOWN).
- NEVER splits on 0 (UNKNOWN); only splits a block when a concept has confirmed +1 and -1 inside the block,
  MDL gain ΔL = (mix(B) - mix(B1) - mix(B2)) - lambda_block > 0, and support >= tau_block_min.
- Equivalent-block Merge reduces redundant blocks (-lambda_block saving).
- Incremental dict storage with dirty-flag lazy compilation to `scipy.sparse.csr_matrix`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class LatticeConfig:
    k_ev: int = 2
    p_ev: float = 0.75
    w_mix: float = 2.0
    lambda_block: float = 1.0
    tau_block_min: int = 2
    schema_presence_min: float = 0.70
    schema_neg_max: float = 0.20


class PartitionLattice:
    """Self-organizing concept-property partition lattice with MDL split/merge and cached CSR matrix."""

    def __init__(self, config: LatticeConfig | None = None) -> None:
        self.cfg = config if config is not None else LatticeConfig()
        # (concept_id, elem) -> [n_pos, n_neg]
        self.evidence: dict[tuple[str, str], list[int]] = {}
        self.concepts: dict[str, int] = {}
        self.concept_order: list[str] = []
        self.elements: set[str] = set()
        self.pending_elements: set[str] = set()
        self.blocks: dict[int, set[str]] = {}
        self.block_owner: dict[int, str] = {}
        self.elem_to_block: dict[str, int] = {}
        self.next_block_id: int = 0
        self.latent_blocks: dict[int, tuple[str, str]] = {}
        self.resolved_latent_blocks: dict[int, set[str]] = {}
        self._dirty: bool = True
        self._csr_cache: csr_matrix | None = None
        self._block_id_order: list[int] = []

    def _ensure_concept(self, cid: str) -> int:
        if cid not in self.concepts:
            idx = len(self.concept_order)
            self.concepts[cid] = idx
            self.concept_order.append(cid)
            self._dirty = True
        return self.concepts[cid]

    def state(self, cid: str, elem: str) -> int:
        """Return accumulated 3-state verdict in {+1 (HAS), -1 (LACKS), 0 (UNKNOWN)}."""
        rec = self.evidence.get((cid, elem))
        if rec is None:
            return 0
        np_cnt, nn_cnt = rec
        tot = np_cnt + nn_cnt
        if tot <= 0:
            return 0
        if np_cnt >= self.cfg.k_ev and (np_cnt / tot) >= self.cfg.p_ev:
            return 1
        if nn_cnt >= self.cfg.k_ev and (nn_cnt / tot) >= self.cfg.p_ev:
            return -1
        return 0

    def _block_concept_state(self, elems: set[str], cid: str) -> int:
        """Majority confirmed state (+1, -1, or 0) of concept `cid` on block `elems`."""
        pos = sum(1 for e in elems if self.state(cid, e) == 1)
        neg = sum(1 for e in elems if self.state(cid, e) == -1)
        if pos > 0 and neg == 0:
            return 1
        if neg > 0 and pos == 0:
            return -1
        if pos > neg:
            return 1
        if neg > pos:
            return -1
        return 0

    def _mix_cost(self, elems: set[str]) -> float:
        if len(elems) <= 1:
            return 0.0
        total = 0.0
        for cid in self.concept_order:
            pos = 0
            neg = 0
            for e in elems:
                st = self.state(cid, e)
                if st == 1:
                    pos += 1
                elif st == -1:
                    neg += 1
            if pos > 0 and neg > 0:
                total += self.cfg.w_mix * min(pos, neg)
        return total

    def _block_support(self, elems: set[str]) -> int:
        sup = 0
        for cid in self.concept_order:
            if any(self.state(cid, e) != 0 for e in elems):
                sup += 1
        return sup

    def _confirmed_profile(self, elems: set[str]) -> dict[str, int]:
        prof: dict[str, int] = {}
        for cid in self.concept_order:
            st = self._block_concept_state(elems, cid)
            if st != 0:
                prof[cid] = st
        return prof

    def _allocate_element(self, cid: str, elem: str, *, allow_pending_defer: bool = True) -> None:
        if elem in self.elem_to_block:
            return
        st_self = self.state(cid, elem)
        # If concept already owns an exclusive active block not yet split by other concepts, share it
        owned_bids = [bid for bid, owner in self.block_owner.items() if owner == cid and bid in self.blocks]
        exclusive_owned = [
            bid for bid in owned_bids
            if not any(other != cid and any(self.state(other, x) != 0 for x in self.blocks[bid]) for other in self.concept_order)
        ]

        if exclusive_owned:
            tgt_bid = exclusive_owned[0]
            # Attach only if no -1 conflict on shared concepts inside tgt_bid
            if st_self != -1 and not any(self.state(cid, x) == -1 for x in self.blocks[tgt_bid]):
                self.blocks[tgt_bid].add(elem)
                self.elem_to_block[elem] = tgt_bid
                self.pending_elements.discard(elem)
                self._dirty = True
                return

        # Defer single-mention unconfirmed fresh elements once concept already participates in confirmed blocks
        c_has_confirmed_block = any(
            self._block_concept_state(elems, cid) != 0 for elems in self.blocks.values()
        )
        if allow_pending_defer and st_self == 0 and c_has_confirmed_block and not exclusive_owned:
            self.pending_elements.add(elem)
            return

        # Check if an existing block matches this element's confirmed profile cleanly with zero mix increase
        if st_self != 0:
            elem_prof = {c: self.state(c, elem) for c in self.concept_order if self.state(c, elem) != 0}
            for bid, b_elems in self.blocks.items():
                b_prof = self._confirmed_profile(b_elems)
                if b_prof and elem_prof == b_prof:
                    self.blocks[bid].add(elem)
                    self.elem_to_block[elem] = bid
                    self.pending_elements.discard(elem)
                    self._dirty = True
                    return

        # Create a fresh block for this element
        bid = self.next_block_id
        self.next_block_id += 1
        self.blocks[bid] = {elem}
        self.block_owner[bid] = cid
        self.elem_to_block[elem] = bid
        self.pending_elements.discard(elem)
        self._dirty = True

    def _split_and_merge(self) -> None:
        changed = True
        while changed:
            changed = False
            # 1. MDL split phase (never triggers on UNKNOWN = 0)
            for bid in sorted(list(self.blocks.keys())):
                elems = self.blocks.get(bid)
                if elems is None or len(elems) <= 1:
                    continue
                if self._block_support(elems) < self.cfg.tau_block_min:
                    continue
                mix_b = self._mix_cost(elems)
                if mix_b <= 0.0:
                    continue

                best_gain = 0.0
                best_split: tuple[set[str], set[str]] | None = None
                for cid in self.concept_order:
                    b_pos = {e for e in elems if self.state(cid, e) == 1}
                    b_neg = {e for e in elems if self.state(cid, e) == -1}
                    if not b_pos or not b_neg:
                        continue
                    b1 = b_pos
                    b2 = elems - b1
                    gain = (mix_b - self._mix_cost(b1) - self._mix_cost(b2)) - self.cfg.lambda_block
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (b1, b2)

                if best_split is not None and best_gain > 0.0:
                    b1, b2 = best_split
                    self.blocks[bid] = b1
                    new_bid = self.next_block_id
                    self.next_block_id += 1
                    self.blocks[new_bid] = b2
                    if bid in self.block_owner:
                        self.block_owner[new_bid] = self.block_owner[bid]
                    for e in b2:
                        self.elem_to_block[e] = new_bid
                    changed = True
                    self._dirty = True
                    break

            if changed:
                continue

            # 2. Equivalent-block Merge phase (-lambda_block MDL gain when profiles match & union mix == 0)
            merged = self.merge_equivalent_blocks()
            if merged > 0:
                changed = True

    def allocate_latent_difference(self, cid_a: str, cid_b: str) -> int:
        """Allocate an unresolved 3-state distinguishing variable between `cid_a` (+1) and `cid_b` (-1)."""
        self._ensure_concept(cid_a)
        self._ensure_concept(cid_b)
        for bid in sorted(self.blocks):
            elems = self.blocks[bid]
            st_a = self._block_concept_state(elems, cid_a)
            st_b = self._block_concept_state(elems, cid_b)
            if st_a != 0 and st_b != 0 and st_a == -st_b:
                return bid
        bid = self.next_block_id
        self.next_block_id += 1
        elem = f"__latent_diff_{bid}__"
        self.elements.add(elem)
        self.blocks[bid] = {elem}
        self.elem_to_block[elem] = bid
        self.evidence[(cid_a, elem)] = [self.cfg.k_ev, 0]
        self.evidence[(cid_b, elem)] = [0, self.cfg.k_ev]
        self.latent_blocks[bid] = (cid_a, cid_b)
        self._dirty = True
        return bid

    def unresolved_differences(self) -> list[dict]:
        """Return latent distinguishing variables whose concrete feature cause is still unknown."""
        return [
            {"block_id": bid, "concept_a": ca, "concept_b": cb}
            for bid, (ca, cb) in sorted(self.latent_blocks.items())
        ]

    def merge_equivalent_blocks(self) -> int:
        """Ground resolved latent variables onto concrete blocks & merge identical-profile blocks."""
        merges = 0
        for b_lat in sorted(list(self.latent_blocks.keys())):
            if b_lat not in self.blocks:
                self.latent_blocks.pop(b_lat, None)
                continue
            ca, cb = self.latent_blocks[b_lat]
            ground_bid: int | None = None
            for b_real in sorted(self.blocks.keys()):
                if b_real in self.latent_blocks:
                    continue
                elems_r = self.blocks[b_real]
                st_a = self._block_concept_state(elems_r, ca)
                st_b = self._block_concept_state(elems_r, cb)
                if st_a != 0 and st_b != 0 and st_a == -st_b:
                    ground_bid = b_real
                    break
            if ground_bid is not None:
                for el in list(self.blocks.pop(b_lat)):
                    self.elem_to_block.pop(el, None)
                    self.elements.discard(el)
                    for k in [k for k in self.evidence if k[1] == el]:
                        self.evidence.pop(k, None)
                self.block_owner.pop(b_lat, None)
                self.latent_blocks.pop(b_lat, None)
                self.resolved_latent_blocks[ground_bid] = set(self.blocks[ground_bid])
                merges += 1
                self._dirty = True

        bids = sorted(self.blocks.keys())
        removed: set[int] = set()
        profiles = {bid: self._confirmed_profile(self.blocks[bid]) for bid in bids}

        for i, bu in enumerate(bids):
            if bu in removed or bu in self.latent_blocks or not profiles[bu]:
                continue
            for bv in bids[i + 1 :]:
                if bv in removed or bv in self.latent_blocks or not profiles[bv]:
                    continue
                if profiles[bu] == profiles[bv]:
                    union = self.blocks[bu] | self.blocks[bv]
                    if self._mix_cost(union) == 0.0:
                        self.blocks[bu] = union
                        for e in self.blocks[bv]:
                            self.elem_to_block[e] = bu
                        del self.blocks[bv]
                        self.block_owner.pop(bv, None)
                        removed.add(bv)
                        merges += 1
                        self._dirty = True
        return merges

    def observe_concept_turn(
        self,
        cid: str,
        pos_events: Iterable[str],
        neg_events: Iterable[str],
    ) -> int:
        """Accumulate positive/negative evidence for concept `cid`, refine/merge blocks, return active block count."""
        self._ensure_concept(cid)
        pos_list = list(pos_events)
        neg_list = list(neg_events)

        for e in pos_list:
            self.elements.add(e)
            rec = self.evidence.setdefault((cid, e), [0, 0])
            rec[0] += 1
            self._dirty = True
        for e in neg_list:
            self.elements.add(e)
            rec = self.evidence.setdefault((cid, e), [0, 0])
            rec[1] += 1
            self._dirty = True

        for e in pos_list + neg_list:
            if e not in self.elem_to_block:
                self._allocate_element(cid, e)
            elif e in self.pending_elements and self.state(cid, e) != 0:
                self._allocate_element(cid, e, allow_pending_defer=False)

        # Promote any staged pending elements that just hit confirmation threshold
        for pe in list(self.pending_elements):
            if any(self.state(c, pe) != 0 for c in self.concept_order):
                self._allocate_element(cid, pe, allow_pending_defer=False)

        self._split_and_merge()
        return self.num_blocks()

    def num_blocks(self) -> int:
        return len(self.blocks)

    def compile_csr(self) -> csr_matrix:
        """Lazily compile cached scipy.sparse.csr_matrix of shape (n_concepts, n_blocks)."""
        if not self._dirty and self._csr_cache is not None:
            return self._csr_cache
        n_c = len(self.concept_order)
        bids = sorted(self.blocks.keys())
        self._block_id_order = bids
        n_b = len(bids)
        if n_c == 0 or n_b == 0:
            self._csr_cache = csr_matrix((n_c, n_b), dtype=np.float64)
            self._dirty = False
            return self._csr_cache

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for ci, cid in enumerate(self.concept_order):
            for bi, bid in enumerate(bids):
                st = self._block_concept_state(self.blocks[bid], cid)
                if st != 0:
                    rows.append(ci)
                    cols.append(bi)
                    vals.append(float(st))

        self._csr_cache = csr_matrix((vals, (rows, cols)), shape=(n_c, n_b), dtype=np.float64)
        self._dirty = False
        return self._csr_cache

    def concept_block_vector(self, cid: str) -> dict[int, int]:
        """Return confirmed block-polarity map {block_id: +1|-1} for concept `cid`."""
        return {bid: st for bid, elems in self.blocks.items() if (st := self._block_concept_state(elems, cid)) != 0}

    def elements_to_block_evidence(
        self,
        pos_events: Iterable[str],
        neg_events: Iterable[str],
    ) -> tuple[dict[int, float], dict[int, float]]:
        """Map positive/negative observations into block-space `(q_mu, q_w)`."""
        pos_c: dict[int, int] = defaultdict(int)
        neg_c: dict[int, int] = defaultdict(int)
        for e in pos_events:
            if e in self.elem_to_block:
                pos_c[self.elem_to_block[e]] += 1
        for e in neg_events:
            if e in self.elem_to_block:
                neg_c[self.elem_to_block[e]] += 1

        q_mu: dict[int, float] = {}
        q_w: dict[int, float] = {}
        for bid in set(pos_c) | set(neg_c):
            p = pos_c.get(bid, 0)
            n = neg_c.get(bid, 0)
            tot = p + n
            if tot <= 0:
                continue
            q_mu[bid] = (p - n) / tot
            q_w[bid] = 1.0 - math.exp(-0.7 * tot)
        return q_mu, q_w

    def batch_compatibility_scores(self, q_mu: dict[int, float], q_w: dict[int, float]) -> np.ndarray:
        """Compute exact CSR sparse matrix product of weighted query vector against all concepts."""
        mat = self.compile_csr()
        n_b = mat.shape[1]
        if mat.shape[0] == 0 or n_b == 0:
            return np.zeros(mat.shape[0], dtype=np.float64)
        q_vec = np.zeros(n_b, dtype=np.float64)
        for bi, bid in enumerate(self._block_id_order):
            if bid in q_mu:
                q_vec[bi] = q_mu[bid] * q_w.get(bid, 1.0)
        return np.asarray(mat.dot(q_vec), dtype=np.float64).ravel()

    def shared_schema(self, cids: Iterable[str]) -> list[int]:
        """Noise-tolerant common blocks across concepts (presence >= 0.70, opposite -1 < 0.20)."""
        cid_list = [c for c in cids if c in self.concepts]
        if not cid_list:
            return []
        shared: list[int] = []
        m = len(cid_list)
        for bid in sorted(self.blocks.keys()):
            elems = self.blocks[bid]
            pos = sum(1 for c in cid_list if self._block_concept_state(elems, c) == 1)
            neg = sum(1 for c in cid_list if self._block_concept_state(elems, c) == -1)
            if (pos / m) >= self.cfg.schema_presence_min and (neg / m) < self.cfg.schema_neg_max:
                shared.append(bid)
        return shared

    def cluster_concepts(self, n_clusters: int = 6) -> dict[str, int]:
        """Agglomerative cosine clustering over cardinality x IDF weighted CSR concept-block matrix rows."""
        mat = self.compile_csr()
        n_c, n_b = mat.shape
        if n_c == 0:
            return {}
        if n_c <= n_clusters:
            return {cid: i for i, cid in enumerate(self.concept_order)}

        dense = mat.toarray()
        if n_b > 0:
            pos_counts = np.sum(dense > 0, axis=0)
            card_w = np.array([float(len(self.blocks[bid])) for bid in self._block_id_order], dtype=np.float64)
            idf_w = np.log((n_c + 1.0) / (1.0 + pos_counts))
            col_w = card_w * idf_w
            weighted = np.where(dense > 0, dense * col_w[None, :], dense * (0.5 * col_w[None, :]))
        else:
            weighted = dense

        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = weighted / norms

        clusters: list[list[int]] = [[i] for i in range(n_c)]
        while len(clusters) > n_clusters:
            centroids = np.array([normed[cl].mean(axis=0) for cl in clusters])
            c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            c_norms[c_norms == 0] = 1.0
            c_normed = centroids / c_norms
            sim_mat = c_normed @ c_normed.T
            np.fill_diagonal(sim_mat, -2.0)
            i, j = divmod(int(np.argmax(sim_mat)), len(clusters))
            best_sim = float(sim_mat[i, j])
            if i > j:
                i, j = j, i
            clusters[i] = clusters[i] + clusters[j]
            clusters.pop(j)
            if best_sim < -1.5:
                break

        labels: dict[str, int] = {}
        for label_id, group in enumerate(clusters):
            for row_idx in group:
                labels[self.concept_order[row_idx]] = label_id
        return labels

    def export_state(self) -> dict:
        return {
            "concept_order": list(self.concept_order),
            "elements": sorted(self.elements),
            "pending_elements": sorted(self.pending_elements),
            "next_block_id": self.next_block_id,
            "blocks": {str(k): sorted(v) for k, v in self.blocks.items()},
            "block_owner": {str(k): v for k, v in self.block_owner.items()},
            "latent_blocks": {str(k): [ca, cb] for k, (ca, cb) in self.latent_blocks.items()},
            "evidence": {f"{c}|||{e}": list(cnts) for (c, e), cnts in self.evidence.items()},
        }

    @classmethod
    def from_state(cls, state: dict, config: LatticeConfig | None = None) -> PartitionLattice:
        lat = cls(config=config)
        for cid in state["concept_order"]:
            lat._ensure_concept(cid)
        lat.elements = set(state["elements"])
        lat.pending_elements = set(state["pending_elements"])
        lat.next_block_id = int(state["next_block_id"])
        for k, vals in state["blocks"].items():
            bid = int(k)
            s_vals = set(vals)
            lat.blocks[bid] = s_vals
            for e in s_vals:
                lat.elem_to_block[e] = bid
        for k, owner in state["block_owner"].items():
            lat.block_owner[int(k)] = owner
        for k, pair in state.get("latent_blocks", {}).items():
            lat.latent_blocks[int(k)] = (str(pair[0]), str(pair[1]))
        for key, cnts in state["evidence"].items():
            c, e = key.split("|||", 1)
            lat.evidence[(c, e)] = [int(cnts[0]), int(cnts[1])]
        lat._dirty = True
        return lat


# ==============================================================================
# Simple Baselines Required by Design Doc v2.0 §4.2
# ==============================================================================
class StaticCooccurrenceClusterer:
    """Baseline 1: fixed flat element bag (never splits blocks A->B->C; clusters raw difference counts)."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = defaultdict(int)
        self.concepts: list[str] = []
        self.elements: set[str] = set()

    def observe_concept_turn(self, cid: str, pos_events: Iterable[str], neg_events: Iterable[str]) -> int:
        if cid not in self.concepts:
            self.concepts.append(cid)
        for e in pos_events:
            self.elements.add(e)
            self.counts[(cid, e)] += 1
        for e in neg_events:
            self.elements.add(e)
            self.counts[(cid, e)] -= 1
        return 1  # Static single unsplit partition

    def num_blocks(self) -> int:
        return 1 if self.elements else 0

    def cluster_concepts(self, n_clusters: int = 6) -> dict[str, int]:
        elems = sorted(self.elements)
        if not self.concepts or not elems:
            return {c: 0 for c in self.concepts}
        mat = np.array([[float(self.counts.get((c, e), 0)) for e in elems] for c in self.concepts])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = mat / norms
        clusters: list[list[int]] = [[i] for i in range(len(self.concepts))]
        while len(clusters) > n_clusters:
            cents = np.array([normed[cl].mean(axis=0) for cl in clusters])
            cn = np.linalg.norm(cents, axis=1, keepdims=True)
            cn[cn == 0] = 1.0
            cents = cents / cn
            sim = cents @ cents.T
            np.fill_diagonal(sim, -2.0)
            i, j = divmod(int(np.argmax(sim)), len(clusters))
            if i > j:
                i, j = j, i
            clusters[i] = clusters[i] + clusters[j]
            clusters.pop(j)
        out: dict[str, int] = {}
        for lid, g in enumerate(clusters):
            for idx in g:
                out[self.concepts[idx]] = lid
        return out


class NaiveInstantSplitLattice:
    """Baseline 2: no UNKNOWN state, no MDL lambda, no Merge -> instant per-mention over-splitting."""

    def __init__(self) -> None:
        self.blocks: dict[int, set[str]] = {}
        self.elem_to_block: dict[str, int] = {}
        self.next_bid: int = 0
        self.obs: dict[tuple[str, str], int] = {}

    def observe_concept_turn(self, cid: str, pos_events: Iterable[str], neg_events: Iterable[str]) -> int:
        for e in pos_events:
            self.obs[(cid, e)] = 1
            if e not in self.elem_to_block:
                if not self.blocks:
                    self.blocks[0] = {e}
                    self.elem_to_block[e] = 0
                    self.next_bid = 1
                else:
                    # Naive: any unmentioned property on other blocks causes immediate split!
                    bid = self.next_bid
                    self.next_bid += 1
                    self.blocks[bid] = {e}
                    self.elem_to_block[e] = bid
        for e in neg_events:
            self.obs[(cid, e)] = -1
            if e in self.elem_to_block:
                bid = self.elem_to_block[e]
                if len(self.blocks[bid]) > 1:
                    self.blocks[bid].remove(e)
                    nb = self.next_bid
                    self.next_bid += 1
                    self.blocks[nb] = {e}
                    self.elem_to_block[e] = nb
        return len(self.blocks)

    def num_blocks(self) -> int:
        return len(self.blocks)
