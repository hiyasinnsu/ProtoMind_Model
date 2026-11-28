"""Phase 8 (Task 8-2): Explicit Version Space `V` Engine + Expected Information Gain (EIG).

Zero `rule_id` access: builds explicit multi-hypothesis sets `V` over:
- Unsupervised atomic rules (`proc_c_bank x proc_a_bank`)
- Phase 5 Depth-2 compound logic trees (`AND, AND_NOT, OR, XOR`)
- Phase 7 `IfBranch` control-flow rules (`EXISTS, FORALL, COUNT_GE2, NOT_EXISTS`)

Deduplicates near-duplicate cluster centroids via diverse probe boards while strictly
preserving functionally distinct hypotheses (`EXISTS vs COUNT_GE2 vs FORALL`, `OR vs XOR`,
correlated conditions), computes exact Shannon EIG per candidate experiment board, and
updates `V` from black-box observations (`CERTAIN`, `AMBIGUOUS`, `CONTRADICTORY`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from env_graph.algo_world import (
    ALL_BRANCH_QUANTS,
    GUARD_COUNT_GE2,
    GUARD_EXISTS,
    GUARD_FORALL,
    GUARD_NOT_EXISTS,
    GUARD_QUANT_NAMES,
)
from env_graph.compound_logic import OP_AND, OP_OR, OP_XOR, REL_SELF
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, MIN_ENTITIES, NUM_ATTRS, sample_random_graph
from models.abstraction_library import eval_tree_cond_expr_mask
from models.algo_planner import _eval_quants_from_masks, _weighted_cell_ce
from models.algo_program import AlgoProgram, BoardGuard, IfBranch, execute_algo_program
from models.chunk_memory import ProgramItem
from models.compound_cond import (
    blend_mask_and_action,
    encode_phi_q,
    eval_action_probs,
    eval_atomic_cond_mask_from_qf,
)
from models.graph_common import predict_graph_from_logits
from models.protomind_v2 import ProtoMindV2


@dataclass
class Hypothesis:
    """Single candidate hypothesis inside explicit Version Space `V`."""

    kind: Literal["atomic", "compound", "if_branch"]
    err: float
    mm: int
    c_bank_idx: int = -1
    a_bank_idx: int = -1
    z_c: torch.Tensor | None = None
    z_a: torch.Tensor | None = None
    cond_expr: dict | None = None
    if_prog: AlgoProgram | None = None
    desc: str = ""


def _build_diverse_probe_boards(seed: int = 8081) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 24 diverse probe boards covering random graphs, count=1, uniform-all, and sparse edge topologies."""
    rng = np.random.default_rng(seed)
    xs, es, ms = [], [], []
    # 12 random graphs
    for _ in range(12):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.20, 0.45))
        xs.append(g.nodes)
        es.append(g.edges)
        ms.append(g.node_mask)
    # 4 single-match boards (`kind==0..3` on exactly 1 node, none on others) -> separates EXISTS vs COUNT_GE2
    for k in range(4):
        g = sample_random_graph(rng, 6, 8, edge_prob_range=(0.20, 0.40))
        nds = g.nodes.copy()
        nds[:, 0] = (k + 1) % 4
        nds[0, 0] = k
        xs.append(nds)
        es.append(g.edges)
        ms.append(g.node_mask)
    # 4 uniform-all boards (`kind==0..3` on ALL active nodes, `state` mixed) -> separates FORALL vs EXISTS
    for k in range(4):
        g = sample_random_graph(rng, 6, 8, edge_prob_range=(0.20, 0.40))
        nds = g.nodes.copy()
        nds[g.node_mask, 0] = k
        xs.append(nds)
        es.append(g.edges)
        ms.append(g.node_mask)
    # 4 paired/overlap boards (`kind==k & state==s`, `kind==k & ~state==s`, etc.) -> separates OR vs XOR vs AND
    for k in range(4):
        g = sample_random_graph(rng, 6, 8, edge_prob_range=(0.25, 0.40))
        nds = g.nodes.copy()
        nds[0, 0] = k
        nds[0, 1] = k
        nds[1, 0] = k
        nds[1, 1] = (k + 1) % 4
        nds[2, 0] = (k + 1) % 4
        nds[2, 1] = k
        xs.append(nds)
        es.append(g.edges)
        ms.append(g.node_mask)
    return (
        torch.from_numpy(np.stack(xs)).long(),
        torch.from_numpy(np.stack(es)).long(),
        torch.from_numpy(np.stack(ms)).bool(),
    )


class VersionSpaceEngine:
    """Builds, deduplicates, scores (EIG), and updates explicit Version Space `V` (zero `rule_id`)."""

    def __init__(
        self,
        pm: ProtoMindV2,
        proc_c_bank: torch.Tensor,
        proc_a_bank: torch.Tensor,
    ) -> None:
        self.pm = pm
        self.wp = pm.world_predictor
        self.dev = next(pm.parameters()).device
        self.c_bank = proc_c_bank.detach().to(self.dev)
        self.a_bank = proc_a_bank.detach().to(self.dev)
        self.M_c = int(self.c_bank.shape[0])
        self.M_a = int(self.a_bank.shape[0])
        px, pe, pmask = _build_diverse_probe_boards()
        self.probe_x = px.to(self.dev)
        self.probe_e = pe.to(self.dev)
        self.probe_m = pmask.to(self.dev)

    @torch.no_grad()
    def rollout_hypotheses(
        self,
        hyps: list[Hypothesis],
        x: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Rollout `M = len(hyps)` hypotheses on `C` boards `(C, N, 4)` -> `(M, C, N, 4)` long."""
        if not hyps:
            return torch.empty((0, *x.shape), dtype=torch.long, device=self.dev)
        x = x.to(self.dev)
        edges = edges.to(self.dev)
        node_mask = node_mask.to(self.dev).bool()
        C, N, _ = x.shape
        out = torch.empty((len(hyps), C, N, NUM_ATTRS), dtype=torch.long, device=self.dev)

        # Group by type for fast batched GPU rollout
        ac_idxs = [i for i, h in enumerate(hyps) if h.kind in ("atomic", "compound")]
        br_idxs = [i for i, h in enumerate(hyps) if h.kind == "if_branch"]

        if ac_idxs:
            qf = encode_phi_q(self.wp, x, edges, node_mask)
            # Cache action_probs per unique `a_bank_idx` (usually just 1-2 unique actions!)
            act_cache: dict[int, torch.Tensor] = {}
            for i in ac_idxs:
                h = hyps[i]
                if h.a_bank_idx >= 0:
                    if h.a_bank_idx not in act_cache:
                        za = self.a_bank[h.a_bank_idx : h.a_bank_idx + 1].expand(C, -1)
                        act_cache[h.a_bank_idx] = eval_action_probs(self.wp, x, edges, node_mask, za)
                    pa = act_cache[h.a_bank_idx]
                else:
                    assert h.z_a is not None
                    pa = eval_action_probs(self.wp, x, edges, node_mask, h.z_a.to(self.dev).unsqueeze(0).expand(C, -1))

                if h.kind == "atomic":
                    assert h.z_c is not None
                    mc = eval_atomic_cond_mask_from_qf(
                        self.wp, qf, node_mask, h.z_c.to(self.dev).unsqueeze(0).expand(C, -1)
                    )
                else:
                    assert h.cond_expr is not None
                    mc = eval_tree_cond_expr_mask(self.wp, qf, edges, node_mask, h.cond_expr)
                lg = blend_mask_and_action(x, mc, pa)
                out[i] = predict_graph_from_logits(lg, node_mask)

        for i in br_idxs:
            prog = hyps[i].if_prog
            assert prog is not None
            yb, _, _ = execute_algo_program(self.pm, x, edges, node_mask, prog)
            out[i] = yb

        return out

    @torch.no_grad()
    def _deduplicate_hyps(self, hyps: list[Hypothesis], max_keep: int) -> list[Hypothesis]:
        """Collapse behaviorally identical hypotheses on diverse probe boards while keeping distinct functions."""
        if len(hyps) <= 1:
            return hyps
        # Sort by (mm, complexity, err) so cleaner hypotheses survive first
        def _comp(h: Hypothesis) -> int:
            if h.kind == "atomic":
                return 1
            if h.kind == "compound":
                return 2
            return 3

        ordered = sorted(hyps, key=lambda h: (h.mm, _comp(h), h.err))
        outs = self.rollout_hypotheses(ordered, self.probe_x, self.probe_e, self.probe_m)  # (M, P, N, 4)
        kept: list[Hypothesis] = []
        kept_outs: list[torch.Tensor] = []
        m_probe = self.probe_m.unsqueeze(-1)

        for i, h in enumerate(ordered):
            yi = outs[i]
            dup = False
            for prev_y in kept_outs:
                # Distinct if ANY probe board differs across active nodes
                diff_boards = ((yi != prev_y) & m_probe).any(dim=(-2, -1))
                if int(diff_boards.sum().item()) == 0:
                    dup = True
                    break
            if not dup:
                kept.append(h)
                kept_outs.append(yi)
                if len(kept) >= max_keep:
                    break
        return kept

    @torch.no_grad()
    def build_atomic_compound_vs(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        tau_contra: float = 0.25,
        max_hyps: int = 12,
    ) -> tuple[list[Hypothesis], str, float]:
        """Build explicit Version Space `V` of consistent atomic + Depth-2 compound hypotheses."""
        sx, sy, se, sm = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        K, N, _ = sx.shape
        qf = encode_phi_q(self.wp, sx, se, sm)
        cond_masks = eval_atomic_cond_mask_from_qf(
            self.wp, qf, sm, self.c_bank.unsqueeze(0).expand(K, -1, -1)
        )  # (K, M_c, N)

        x_oh = F.one_hot(sx.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        chg_cells = (sx != sy) & sm.unsqueeze(-1)  # (K, N, 4)
        valid_cells = sm.unsqueeze(-1).expand(K, N, NUM_ATTRS)

        act_probs: list[torch.Tensor] = []
        act_chg_mm: list[int] = []
        for a_i in range(self.M_a):
            pa = eval_action_probs(self.wp, sx, se, sm, self.a_bank[a_i : a_i + 1].expand(K, -1))
            act_probs.append(pa)
            pred_a = pa.argmax(dim=-1)
            act_chg_mm.append(int(((pred_a != sy) & chg_cells).sum().item()))

        # Take top actions whose predicted action values match all changed cells cleanly
        best_chg = min(act_chg_mm)
        cand_actions = [a_i for a_i, mm_c in enumerate(act_chg_mm) if mm_c <= best_chg + 1]
        cand_actions = sorted(cand_actions, key=lambda a_i: act_chg_mm[a_i])[:2]

        candidates: list[Hypothesis] = []
        min_overall_ce = 1e4

        # Pair indices i < j for Depth-2 compound rules
        pair_i, pair_j = torch.triu_indices(self.M_c, self.M_c, offset=1, device=self.dev)

        for a_i in cand_actions:
            pa = act_probs[a_i]  # (K, N, 4, 4)
            # 1) Atomic candidates: `(K, M_c, N, 4, 4)`
            cm_a = cond_masks.unsqueeze(-1).unsqueeze(-1)
            p_at = ((1.0 - cm_a) * x_oh.unsqueeze(1) + cm_a * pa.unsqueeze(1)).clamp(min=1e-7)
            pred_at = p_at.argmax(dim=-1)
            mm_at = ((pred_at != sy.unsqueeze(1)) & valid_cells.unsqueeze(1)).sum(dim=(0, 2, 3))
            ce_at = _weighted_cell_ce(
                torch.log(p_at),
                sy.unsqueeze(1).expand(K, self.M_c, N, NUM_ATTRS),
                sx.unsqueeze(1).expand(K, self.M_c, N, NUM_ATTRS),
                sm.unsqueeze(1).expand(K, self.M_c, N),
            ).mean(dim=0)
            min_overall_ce = min(min_overall_ce, float(ce_at.min().item()))

            for c_i in range(self.M_c):
                mm_v = int(mm_at[c_i].item())
                ce_v = float(ce_at[c_i].item())
                if mm_v <= 1 and ce_v < tau_contra:
                    candidates.append(
                        Hypothesis(
                            kind="atomic",
                            err=ce_v,
                            mm=mm_v,
                            c_bank_idx=c_i,
                            a_bank_idx=a_i,
                            z_c=self.c_bank[c_i].detach().cpu(),
                            z_a=self.a_bank[a_i].detach().cpu(),
                            desc=f"atomic(c={c_i}, a={a_i})",
                        )
                    )

            # 2) Depth-2 Compound candidates over `(i, j)` pairs (`AND, AND_NOT_L, AND_NOT_R, OR, XOR`)
            mi = cond_masks[:, pair_i, :]  # (K, P, N)
            mj = cond_masks[:, pair_j, :]
            m_ij = mi * mj
            specs = [
                ("and", OP_AND, 0, 0, m_ij),
                ("and_not", OP_AND, 0, 1, mi * (1.0 - mj)),
                ("and_not_rev", OP_AND, 1, 0, (1.0 - mi) * mj),
                ("or", OP_OR, 0, 0, mi + mj - m_ij),
                ("xor", OP_XOR, 0, 0, mi + mj - 2.0 * m_ij),
            ]
            pa_pred = pa.argmax(dim=-1)  # (K, N, 4)
            sy_exp = sy.unsqueeze(1)
            sx_exp = sx.unsqueeze(1)
            val_exp = valid_cells.unsqueeze(1)
            x_oh_exp = x_oh.unsqueeze(1)

            for op_name, op_id, n1, n2, m_op in specs:
                # Fast mismatch filter via greedy blend threshold `m_op > 0.5`
                m_hard = m_op > 0.5  # (K, P, N)
                pred_c = torch.where(m_hard.unsqueeze(-1), pa_pred.unsqueeze(1), sx_exp)
                mm_p = ((pred_c != sy_exp) & val_exp).sum(dim=(0, 2, 3))
                good = torch.nonzero(mm_p <= 1, as_tuple=False).reshape(-1)
                if len(good) == 0:
                    continue
                min_overall_ce = min(min_overall_ce, 0.05)
                # Compute exact soft CE ONLY for `mm <= 1` survivors (super cheap!)
                # Cap per operator at top 24 if huge
                good_sorted = good[torch.argsort(mm_p[good])[:24]]
                m_g = m_op[:, good_sorted, :, None, None]  # (K, G, N, 1, 1)
                p_g = ((1.0 - m_g) * x_oh_exp + m_g * pa.unsqueeze(1)).clamp(min=1e-7)
                ce_g = _weighted_cell_ce(
                    torch.log(p_g),
                    sy_exp.expand(K, len(good_sorted), N, NUM_ATTRS),
                    sx_exp.expand(K, len(good_sorted), N, NUM_ATTRS),
                    sm.unsqueeze(1).expand(K, len(good_sorted), N),
                ).mean(dim=0)

                for g_k, p_idx in enumerate(good_sorted.tolist()):
                    ce_v = float(ce_g[g_k].item())
                    mm_v = int(mm_p[p_idx].item())
                    if ce_v >= tau_contra:
                        continue
                    ci = int(pair_i[p_idx].item())
                    cj = int(pair_j[p_idx].item())
                    expr = {
                        "z_a": self.a_bank[a_i].detach().cpu(),
                        "lits": [
                            {"z_c": self.c_bank[ci].detach().cpu(), "neg": n1, "rel_mode": REL_SELF},
                            {"z_c": self.c_bank[cj].detach().cpu(), "neg": n2, "rel_mode": REL_SELF},
                        ],
                        "ops": [op_id],
                    }
                    candidates.append(
                        Hypothesis(
                            kind="compound",
                            err=ce_v,
                            mm=mm_v,
                            c_bank_idx=-1,
                            a_bank_idx=a_i,
                            z_a=self.a_bank[a_i].detach().cpu(),
                            cond_expr=expr,
                            desc=f"{op_name}(c{ci},c{cj})->a{a_i}",
                        )
                    )

        if not candidates:
            return [], "CONTRADICTORY", float(min_overall_ce)

        min_mm = min(h.mm for h in candidates)
        pool = [h for h in candidates if h.mm == min_mm]
        atomic_pool = [h for h in pool if h.kind == "atomic"]
        dedup_atomic = self._deduplicate_hyps(atomic_pool, max_keep=max_hyps) if atomic_pool else []

        # Occam / MDL prior: when K >= 5 independent observations already pin a UNIQUE exact atomic law,
        # do not hallucinate vacuous 2-literal compound refinements (`OR(c, rare)` / `AND(c, ~rare)`).
        if K >= 5 and len(dedup_atomic) == 1 and min_mm == 0 and dedup_atomic[0].err < 0.12:
            dedup = dedup_atomic
        else:
            dedup = self._deduplicate_hyps(pool, max_keep=max_hyps)
        best_err = min(h.err for h in dedup)
        status = "CERTAIN" if len(dedup) == 1 else "AMBIGUOUS"
        return dedup, status, best_err

    @torch.no_grad()
    def build_branch_vs(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        tau_contra: float = 0.25,
        max_hyps: int = 24,
    ) -> tuple[list[Hypothesis], str, float]:
        """Build explicit Version Space `V` of all consistent `IfBranch` hypotheses."""
        sx, sy, se, sm = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        K, N, _ = sx.shape
        qf = encode_phi_q(self.wp, sx, se, sm)
        cond_masks = eval_atomic_cond_mask_from_qf(
            self.wp, qf, sm, self.c_bank.unsqueeze(0).expand(K, -1, -1)
        )  # (K, M_c, N)
        g_bools, _ = _eval_quants_from_masks(cond_masks, sm)  # (K, M_c, 4)

        x_oh = F.one_hot(sx.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        m_cell_valid = sm.unsqueeze(-1).expand(K, N, NUM_ATTRS)
        R = self.M_c * self.M_a
        cell_mm = torch.empty((K, self.M_c, self.M_a), dtype=torch.int32, device=self.dev)
        board_ce = torch.empty((K, self.M_c, self.M_a), dtype=torch.float32, device=self.dev)

        cm_flat = cond_masks.unsqueeze(-1).unsqueeze(-1)  # (K, M_c, N, 1, 1)
        for a_i in range(self.M_a):
            pa = eval_action_probs(self.wp, sx, se, sm, self.a_bank[a_i : a_i + 1].expand(K, -1))
            p_out = ((1.0 - cm_flat) * x_oh.unsqueeze(1) + cm_flat * pa.unsqueeze(1)).clamp(min=1e-7)
            pred = p_out.argmax(dim=-1)
            cell_mm[:, :, a_i] = ((pred != sy.unsqueeze(1)) & m_cell_valid.unsqueeze(1)).sum(dim=(-2, -1)).to(torch.int32)
            board_ce[:, :, a_i] = _weighted_cell_ce(
                torch.log(p_out),
                sy.unsqueeze(1).expand(K, self.M_c, N, NUM_ATTRS),
                sx.unsqueeze(1).expand(K, self.M_c, N, NUM_ATTRS),
                sm.unsqueeze(1).expand(K, self.M_c, N),
            )

        mm_flat = cell_mm.view(K, R)
        ce_flat = board_ce.view(K, R)
        gb_flat = g_bools.view(K, self.M_c * 4).T  # (G, K)
        t_cnt = gb_flat.sum(dim=-1)
        valid_g = torch.nonzero((t_cnt >= 2) & (t_cnt <= K - 2), as_tuple=False).reshape(-1)

        if len(valid_g) == 0:
            return [], "CONTRADICTORY", 1e4

        candidates: list[Hypothesis] = []
        min_ce_seen = 1e4
        max_mm = 1 if K <= 4 else 2
        for g_idx in valid_g.tolist():
            gc = g_idx // 4
            gq = ALL_BRANCH_QUANTS[g_idx % 4]
            mt = gb_flat[g_idx]
            mf = ~mt
            mm_t = mm_flat[mt].sum(dim=0)
            ce_t = ce_flat[mt].sum(dim=0)
            mm_f = mm_flat[mf].sum(dim=0)
            ce_f = ce_flat[mf].sum(dim=0)

            sc_t = mm_t.float() * 100.0 + ce_t
            sc_f = mm_f.float() * 100.0 + ce_f
            top2_t = torch.topk(sc_t, k=min(2, R), largest=False).indices.tolist()
            top2_f = torch.topk(sc_f, k=min(2, R), largest=False).indices.tolist()
            min_mm_t, min_ce_t = int(mm_t[top2_t[0]].item()), float(ce_t[top2_t[0]].item())
            min_mm_f, min_ce_f = int(mm_f[top2_f[0]].item()), float(ce_f[top2_f[0]].item())

            t_cands = [r for r in top2_t if int(mm_t[r].item()) <= min_mm_t and float(ce_t[r].item()) <= min_ce_t + 0.05]
            f_cands = [r for r in top2_f if int(mm_f[r].item()) <= min_mm_f and float(ce_f[r].item()) <= min_ce_f + 0.05]

            for r_t in t_cands:
                for r_f in f_cands:
                    if r_t == r_f:
                        continue
                    tot_mm = int(mm_t[r_t].item()) + int(mm_f[r_f].item())
                    mean_ce = float((ce_t[r_t] + ce_f[r_f]).item()) / float(K)
                    min_ce_seen = min(min_ce_seen, mean_ce)
                    if tot_mm <= max_mm and mean_ce < tau_contra:
                        ct, at = r_t // self.M_a, r_t % self.M_a
                        ce_i, ae = r_f // self.M_a, r_f % self.M_a
                        prog = AlgoProgram(
                            root_kind="if_branch",
                            if_node=IfBranch(
                                guard=BoardGuard(quant=int(gq), z_c=self.c_bank[gc].detach().cpu()),
                                then_items=[ProgramItem(kind="leaf", z=torch.cat([self.c_bank[ct], self.a_bank[at]]).detach().cpu())],
                                else_items=[ProgramItem(kind="leaf", z=torch.cat([self.c_bank[ce_i], self.a_bank[ae]]).detach().cpu())],
                            ),
                        )
                        candidates.append(
                            Hypothesis(
                                kind="if_branch",
                                err=mean_ce,
                                mm=tot_mm,
                                c_bank_idx=gc,
                                if_prog=prog,
                                desc=f"if({GUARD_QUANT_NAMES[gq]}(c{gc}))",
                            )
                        )

        if not candidates:
            return [], "CONTRADICTORY", float(min_ce_seen)

        min_mm = min(h.mm for h in candidates)
        pool = [h for h in candidates if h.mm == min_mm]
        dedup = self._deduplicate_hyps(pool, max_keep=max_hyps)
        best_err = min(h.err for h in dedup)
        status = "CERTAIN" if len(dedup) == 1 else "AMBIGUOUS"
        return dedup, status, best_err

    @torch.no_grad()
    def compute_eig(
        self,
        hyps: list[Hypothesis],
        cand_x: torch.Tensor,
        cand_e: torch.Tensor,
        cand_m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Shannon Expected Information Gain `(C,)` in bits and rollout `(M, C, N, 4)`."""
        M = len(hyps)
        C = cand_x.shape[0]
        if M <= 1:
            outs = self.rollout_hypotheses(hyps, cand_x, cand_e, cand_m)
            return torch.zeros((C,), dtype=torch.float32, device=self.dev), outs

        outs = self.rollout_hypotheses(hyps, cand_x, cand_e, cand_m)  # (M, C, N, 4)
        eigs = torch.zeros((C,), dtype=torch.float32, device=self.dev)
        # Active mask per board -> mask padded rows to 0 and group identical output tensors
        m_act = cand_m.to(self.dev).bool()
        for c in range(C):
            yc = torch.where(m_act[c : c + 1, :, None], outs[:, c], 0)  # (M, N, 4)
            # Fast pairwise equality equivalence classes over M <= 16
            flat_yc = yc.reshape(M, -1)
            eq_mat = (flat_yc.unsqueeze(1) == flat_yc.unsqueeze(0)).all(dim=-1)  # (M, M)
            seen = torch.zeros((M,), dtype=torch.bool, device=self.dev)
            ent = 0.0
            for i in range(M):
                if seen[i]:
                    continue
                grp = eq_mat[i]
                seen |= grp
                p = float(grp.sum().item()) / float(M)
                if p > 0.0:
                    ent -= p * math.log2(p)
            eigs[c] = ent
        return eigs, outs

    @torch.no_grad()
    def update_vs(
        self,
        hyps: list[Hypothesis],
        x_obs: torch.Tensor,
        y_obs: torch.Tensor,
        e_obs: torch.Tensor,
        m_obs: torch.Tensor,
    ) -> tuple[list[Hypothesis], str]:
        """Filter hypotheses `hyps` using single observed `(x_obs -> y_obs)` probe."""
        if not hyps:
            return [], "CONTRADICTORY"
        x1 = x_obs.unsqueeze(0).to(self.dev) if x_obs.ndim == 2 else x_obs.to(self.dev)
        y1 = y_obs.unsqueeze(0).to(self.dev) if y_obs.ndim == 2 else y_obs.to(self.dev)
        e1 = e_obs.unsqueeze(0).to(self.dev) if e_obs.ndim == 2 else e_obs.to(self.dev)
        m1 = m_obs.unsqueeze(0).to(self.dev).bool() if m_obs.ndim == 1 else m_obs.to(self.dev).bool()

        outs = self.rollout_hypotheses(hyps, x1, e1, m1)  # (M, 1, N, 4)
        mms = ((outs[:, 0] != y1) & m1.unsqueeze(-1)).sum(dim=(-2, -1)).tolist()
        exact = [h for h, mm in zip(hyps, mms) if mm == 0]
        if exact:
            survivors = exact
        else:
            min_mm = min(mms)
            if min_mm <= 1:
                survivors = [h for h, mm in zip(hyps, mms) if mm == min_mm]
            else:
                return [], "CONTRADICTORY"
        status = "CERTAIN" if len(survivors) == 1 else "AMBIGUOUS"
        return survivors, status
