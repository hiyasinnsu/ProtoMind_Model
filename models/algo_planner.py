"""Phase 7 (Task 7-3): Neural `AlgoPlannerNet` + Zero-Label `AlgorithmicReasoner`.

Unifies:
1. `AlgoPlannerNet`: Shared `GraphPairDiffEncoder` predicting episode structure (`SEQ/IF/WHILE`),
   candidate `BoardGuard` quantifier & condition vector `z_c`, and step-wise goal-directed
   next action `z_next = [z_c, z_a]` + remaining distance `dist_pred`.
2. `AlgorithmicReasoner`: Strictly zero-`rule_id` solver wrapping frozen `ProtoMindV2`,
   unsupervised `proc_c_bank` / `proc_a_bank` (from `p5_cond_v2`), optional Phase 6
   `AutoMacro`s (`DynamicChunkMemory`) & `AutoPredicate`s, and `AlgoPlannerNet`:
   - `induce_if_branch`: O(1) `wp` batched evaluation of all `BoardGuard` partitions + branch verification
   - `induce_while_loop`: Fixed-point & explicit `BoardGuard` loop induction with cycle safety & 5..8 iter extrapolation
   - `plan_to_goal`: Macro-accelerated + neural best-first beam search for 6-8 step puzzles
   - Strict `CONTRADICTORY` rejection gate across all three modes.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.algo_world import (
    ALL_BRANCH_QUANTS,
    GUARD_COUNT_GE2,
    GUARD_EXISTS,
    GUARD_FORALL,
    GUARD_NOT_EXISTS,
    GUARD_NOT_FIXED_POINT,
    NUM_GUARD_QUANTS,
)
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.abstraction_library import SpontaneousAbstractionLibrary
from models.algo_program import (
    AlgoProgram,
    BoardGuard,
    IfBranch,
    WhileLoop,
    execute_algo_program,
)
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import (
    blend_mask_and_action,
    encode_phi_q,
    eval_action_probs,
    eval_atomic_cond_mask_from_qf,
)
from models.graph_common import GraphPairDiffEncoder, graph_exact_accuracy, predict_graph_from_logits
from models.multistep_wm import _contrast_minmax
from models.protomind_v2 import ProtoMindV2


class AlgoPlannerNet(nn.Module):
    """Lightweight neural proposer (~0.8M params) for algorithmic mode, guards, and goal-planning."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        edge_rank: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_half = d_model // 2
        self.pair_enc = GraphPairDiffEncoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
            edge_rank=edge_rank,
            dropout=0.0,
            use_edge_val=True,
            sum_agg=True,
        )
        ctx_dim = 5 * d_model
        self.ep_proj = nn.Sequential(
            nn.Linear(ctx_dim, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.mode_head = nn.Linear(d_model, 3)  # 0=SEQ, 1=IF_BRANCH, 2=WHILE_LOOP
        self.guard_quant_head = nn.Linear(d_model, NUM_GUARD_QUANTS)
        self.guard_zc_head = nn.Linear(d_model, self.d_half)

        self.plan_proj = nn.Sequential(
            nn.Linear(ctx_dim, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.plan_z_head = nn.Linear(d_model, d_model)
        self.plan_dist_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def _encode_ctx(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
        batch_size: int,
        k_sup: int,
    ) -> torch.Tensor:
        N = x1.shape[-2]
        x1_f = x1.reshape(batch_size * k_sup, N, NUM_ATTRS)
        x2_f = x2.reshape(batch_size * k_sup, N, NUM_ATTRS)
        e_f = edges.reshape(batch_size * k_sup, N, N)
        m_f = mask.reshape(batch_size * k_sup, N).bool()
        h, _ = self.pair_enc(x1_f, x2_f, e_f, m_f)
        chg = ((x1_f != x2_f).any(dim=-1) & m_f).float().unsqueeze(-1)
        unc = ((~((x1_f != x2_f).any(dim=-1))) & m_f).float().unsqueeze(-1)
        return _contrast_minmax(h, chg, unc, batch_size, k_sup, use_minmax=True)

    def encode_episode(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, K = sx.shape[0], sx.shape[1]
        ctx = self._encode_ctx(sx, sy, se, sm, B, K)
        ep_h = self.ep_proj(ctx)
        return {
            "ep_h": ep_h,
            "mode_logits": self.mode_head(ep_h),
            "guard_quant_logits": self.guard_quant_head(ep_h),
            "guard_zc_pred": self.guard_zc_head(ep_h),
        }

    def encode_plan_pair(
        self,
        x_cur: torch.Tensor,
        x_goal: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = x_cur.shape[0]
        ctx = self._encode_ctx(x_cur, x_goal, edges, mask, B, 1)
        ph = self.plan_proj(ctx)
        return {
            "plan_z_pred": self.plan_z_head(ph),
            "plan_dist_pred": F.softplus(self.plan_dist_head(ph).squeeze(-1)),
        }


def _weighted_cell_ce(
    log_probs: torch.Tensor,
    target_y: torch.Tensor,
    prev_x: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute weighted per-board CE emphasizing changed cells `5.0 : 1.0`, shape `(...)`."""
    m = node_mask.bool().unsqueeze(-1)  # (..., N, 1)
    tgt = target_y.long().clamp(0, ATTR_CARD - 1).unsqueeze(-1)
    nll = -log_probs.gather(-1, tgt).squeeze(-1)  # (..., N, 4)
    chg = (target_y != prev_x) & m
    w = torch.where(chg, torch.full_like(nll, 5.0), torch.where(m, torch.ones_like(nll), torch.zeros_like(nll)))
    return (nll * w).sum(dim=(-2, -1)) / w.sum(dim=(-2, -1)).clamp(min=1.0)


def _eval_quants_from_masks(cond_masks: torch.Tensor, node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate `[EXISTS, FORALL, COUNT_GE2, NOT_EXISTS]` over `(..., M_c, N)` -> `((..., M_c, 4) bool, float)`."""
    mb = node_mask.bool().unsqueeze(-2)  # (..., 1, N)
    hit = (cond_masks > 0.5) & mb
    cnt = hit.sum(dim=-1)
    has_act = mb.sum(dim=-1) > 0

    b_ex = (cnt >= 1) & has_act
    b_fa = (hit | (~mb)).all(dim=-1) & has_act
    b_g2 = (cnt >= 2) & has_act
    b_ne = (cnt == 0) & has_act
    bools = torch.stack([b_ex, b_fa, b_g2, b_ne], dim=-1)

    m_f = cond_masks * mb.float()
    p_ex = m_f.amax(dim=-1)
    m_fa = torch.where(mb, cond_masks, torch.ones_like(cond_masks))
    p_fa = m_fa.amin(dim=-1) * has_act.float()
    top2 = torch.topk(m_f, k=min(2, m_f.shape[-1]), dim=-1).values
    p_g2 = top2[..., -1] if top2.shape[-1] >= 2 else torch.zeros_like(p_ex)
    p_ne = 1.0 - p_ex
    probs = torch.stack([p_ex, p_fa, p_g2, p_ne], dim=-1)
    return bools, probs


class AlgorithmicReasoner:
    """Zero-`rule_id` solver for `IfBranch`, `WhileLoop`, 6-8 step `Plan`, and contradiction gating."""

    def __init__(
        self,
        pm: ProtoMindV2,
        proc_c_bank: torch.Tensor,
        proc_a_bank: torch.Tensor,
        planner_net: AlgoPlannerNet | None = None,
        chunk_mem: DynamicChunkMemory | None = None,
        lib: SpontaneousAbstractionLibrary | None = None,
    ) -> None:
        self.pm = pm
        self.wp = pm.world_predictor
        self.dev = next(pm.parameters()).device
        self.c_bank = proc_c_bank.detach().to(self.dev)  # (M_c, 64)
        self.a_bank = proc_a_bank.detach().to(self.dev)  # (M_a, 64)
        self.M_c = int(self.c_bank.shape[0])
        self.M_a = int(self.a_bank.shape[0])
        self.planner_net = planner_net.to(self.dev).eval() if planner_net is not None else None
        self.chunk_mem = chunk_mem
        self.lib = lib

        # Prebuild flat `(M_c * M_a, 128)` primitive rule bank for fast cosine ranking in planning
        c_exp = self.c_bank.unsqueeze(1).expand(self.M_c, self.M_a, -1)
        a_exp = self.a_bank.unsqueeze(0).expand(self.M_c, self.M_a, -1)
        self.prim_z_bank = torch.cat([c_exp, a_exp], dim=-1).reshape(self.M_c * self.M_a, -1)  # (R, 128)
        self.prim_z_norm = F.normalize(self.prim_z_bank, dim=-1)
        self.c_bank_norm = F.normalize(self.c_bank, dim=-1)

    @torch.no_grad()
    def _precompute_single_step_tables(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `cond_masks`, `action_probs`, `cell_mm`, `board_ce`, `step1_x` in O(M_a) `wp` calls."""
        B, K, N, _ = sx.shape
        BK = B * K
        sx_f = sx.reshape(BK, N, NUM_ATTRS)
        sy_f = sy.reshape(BK, N, NUM_ATTRS)
        se_f = se.reshape(BK, N, N)
        sm_f = sm.reshape(BK, N).bool()

        qf = encode_phi_q(self.wp, sx_f, se_f, sm_f)
        cond_masks = eval_atomic_cond_mask_from_qf(
            self.wp, qf, sm_f, self.c_bank.unsqueeze(0).expand(BK, -1, -1)
        ).view(B, K, self.M_c, N)

        x_oh = F.one_hot(sx_f.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()  # (BK, N, 4, 4)
        m_cell_valid = sm_f.unsqueeze(-1).expand(BK, N, NUM_ATTRS)  # (BK, N, 4)

        cell_mm = torch.empty((B, K, self.M_c, self.M_a), dtype=torch.int32, device=self.dev)
        board_ce = torch.empty((B, K, self.M_c, self.M_a), dtype=torch.float32, device=self.dev)
        action_probs = torch.empty((B, K, self.M_a, N, NUM_ATTRS, ATTR_CARD), dtype=torch.float32, device=self.dev)

        cm_flat = cond_masks.view(BK, self.M_c, N, 1, 1)  # (BK, M_c, N, 1, 1)
        for a_i in range(self.M_a):
            za = self.a_bank[a_i : a_i + 1].expand(BK, -1)
            pa = eval_action_probs(self.wp, sx_f, se_f, sm_f, za)  # (BK, N, 4, 4)
            action_probs[:, :, a_i] = pa.view(B, K, N, NUM_ATTRS, ATTR_CARD)

            p_out = ((1.0 - cm_flat) * x_oh.unsqueeze(1) + cm_flat * pa.unsqueeze(1)).clamp(min=1e-7)
            lp = torch.log(p_out)  # (BK, M_c, N, 4, 4)
            pred = p_out.argmax(dim=-1)  # (BK, M_c, N, 4)
            mm_bkc = ((pred != sy_f.unsqueeze(1)) & m_cell_valid.unsqueeze(1)).sum(dim=(-2, -1))
            ce_bkc = _weighted_cell_ce(
                lp,
                sy_f.unsqueeze(1).expand(BK, self.M_c, N, NUM_ATTRS),
                sx_f.unsqueeze(1).expand(BK, self.M_c, N, NUM_ATTRS),
                sm_f.unsqueeze(1).expand(BK, self.M_c, N),
            )
            cell_mm[:, :, :, a_i] = mm_bkc.view(B, K, self.M_c).to(torch.int32)
            board_ce[:, :, :, a_i] = ce_bkc.view(B, K, self.M_c)

        return cond_masks, action_probs, cell_mm, board_ce, qf.view(B, K, N, -1)

    @torch.no_grad()
    def induce_if_branch(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        tau_contra: float = 0.25,
        max_mm_per_board: int = 1,
    ) -> dict:
        """Induce verified `IfBranch` from support `(sx, sy)` and execute on `qx` (`(B, Q, N, 4)` or `(B, N, 4)`)."""
        sx, sy, se, sm = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        qx, qe, qm = qx.to(self.dev), qe.to(self.dev), qm.to(self.dev).bool()
        B, K = sx.shape[0], sx.shape[1]

        cond_masks, _, cell_mm, board_ce, _ = self._precompute_single_step_tables(sx, sy, se, sm)
        g_bools, _ = _eval_quants_from_masks(cond_masks, sm)  # (B, K, M_c, 4)

        # Optional neural guard prior ranking
        if self.planner_net is not None:
            p_ep = self.planner_net.encode_episode(sx, sy, se, sm)
            q_lp = F.log_softmax(p_ep["guard_quant_logits"], dim=-1)[:, :4]  # (B, 4)
            zc_sim = F.normalize(p_ep["guard_zc_pred"], dim=-1) @ self.c_bank_norm.T  # (B, M_c)
            guard_prior = zc_sim.unsqueeze(-1) + 0.15 * q_lp.unsqueeze(1)  # (B, M_c, 4)
        else:
            guard_prior = torch.zeros((B, self.M_c, 4), device=self.dev)

        R = self.M_c * self.M_a
        cell_mm_flat = cell_mm.view(B, K, R)
        board_ce_flat = board_ce.view(B, K, R)

        programs: list[AlgoProgram | None] = []
        best_errs: list[float] = []
        is_contra: list[bool] = []
        statuses: list[str] = []

        # Query tensor normalization (handle (B, Q, N, 4) or (B, N, 4))
        q_is_multi = qx.ndim == 4
        Q = qx.shape[1] if q_is_multi else 1
        pred_qy = torch.empty_like(qx)

        for b in range(B):
            gb_b = g_bools[b]  # (K, M_c, 4)
            mm_b = cell_mm_flat[b]  # (K, R)
            ce_b = board_ce_flat[b]  # (K, R)
            gp_b = guard_prior[b]  # (M_c, 4)

            # Flatten guard dims (M_c * 4)
            gb_flat = gb_b.view(K, self.M_c * 4).T  # (G, K)
            t_cnt = gb_flat.sum(dim=-1)
            valid_g = (t_cnt >= 2) & (t_cnt <= K - 2)
            if not bool(valid_g.any()):
                programs.append(None)
                best_errs.append(1e4)
                is_contra.append(True)
                statuses.append("CONTRADICTORY")
                pred_qy[b] = qx[b]
                continue

            best_key = (10**9, 1e9)
            best_spec = None
            valid_indices = torch.nonzero(valid_g, as_tuple=False).reshape(-1)

            # Evaluate all valid non-degenerate splitting guards vectorized per partition
            # Deduplicate partitions keeping best planner-ranked guard per unique partition
            seen_parts: dict[bytes, tuple[float, int, int, torch.Tensor]] = {}
            gb_np = gb_flat[valid_indices].cpu().numpy()
            for row_i, g_flat_idx in enumerate(valid_indices.tolist()):
                gc = g_flat_idx // 4
                gq = ALL_BRANCH_QUANTS[g_flat_idx % 4]
                key_bytes = gb_np[row_i].tobytes()
                sc = float(gp_b[gc, g_flat_idx % 4].item())
                prev = seen_parts.get(key_bytes)
                if prev is None or sc > prev[0]:
                    seen_parts[key_bytes] = (sc, gc, gq, gb_flat[g_flat_idx])

            for sc, gc, gq, mask_t in seen_parts.values():
                mask_f = ~mask_t
                # Sum mismatches & CE over True subset and False subset
                mm_t = mm_b[mask_t].sum(dim=0)  # (R,)
                ce_t = ce_b[mask_t].sum(dim=0)
                mm_f = mm_b[mask_f].sum(dim=0)
                ce_f = ce_b[mask_f].sum(dim=0)

                score_t = mm_t.float() * 100.0 + ce_t
                score_f = mm_f.float() * 100.0 + ce_f
                r_t = int(score_t.argmin().item())
                r_f = int(score_f.argmin().item())
                if r_t == r_f:
                    # Force distinct rules on the two branches by picking 2nd best on higher-CE branch
                    top2_f = torch.topk(score_f, k=min(2, R), largest=False).indices
                    top2_t = torch.topk(score_t, k=min(2, R), largest=False).indices
                    alt_f = int(top2_f[1].item()) if len(top2_f) > 1 else r_f
                    alt_t = int(top2_t[1].item()) if len(top2_t) > 1 else r_t
                    if float(score_f[alt_f] + score_t[r_t]) <= float(score_t[alt_t] + score_f[r_f]):
                        r_f = alt_f
                    else:
                        r_t = alt_t
                    if r_t == r_f:
                        continue

                tot_mm = int(mm_t[r_t].item()) + int(mm_f[r_f].item())
                mean_ce = float((ce_t[r_t] + ce_f[r_f]).item()) / float(K)
                cand_key = (tot_mm, mean_ce - 1e-3 * sc)
                if cand_key < best_key:
                    best_key = cand_key
                    best_spec = (gc, gq, r_t, r_f, tot_mm, mean_ce)

            if best_spec is None:
                programs.append(None)
                best_errs.append(1e4)
                is_contra.append(True)
                statuses.append("CONTRADICTORY")
                pred_qy[b] = qx[b]
                continue

            gc, gq, r_t, r_f, tot_mm, mean_ce = best_spec
            ct, at = r_t // self.M_a, r_t % self.M_a
            ce_i, ae = r_f // self.M_a, r_f % self.M_a
            contra = (tot_mm > K * max_mm_per_board) or (mean_ce >= float(tau_contra))
            best_errs.append(mean_ce)
            is_contra.append(contra)
            if contra:
                programs.append(None)
                statuses.append("CONTRADICTORY")
                pred_qy[b] = qx[b]
                continue

            prog = AlgoProgram(
                root_kind="if_branch",
                if_node=IfBranch(
                    guard=BoardGuard(quant=int(gq), z_c=self.c_bank[gc].detach().cpu()),
                    then_items=[ProgramItem(kind="leaf", z=torch.cat([self.c_bank[ct], self.a_bank[at]], dim=-1).detach().cpu())],
                    else_items=[ProgramItem(kind="leaf", z=torch.cat([self.c_bank[ce_i], self.a_bank[ae]], dim=-1).detach().cpu())],
                ),
            )
            programs.append(prog)
            statuses.append("OK")
            if q_is_multi:
                yb, _, _ = execute_algo_program(self.pm, qx[b], qe[b], qm[b], prog, chunk_mem=self.chunk_mem)
                pred_qy[b] = yb
            else:
                yb, _, _ = execute_algo_program(
                    self.pm, qx[b : b + 1], qe[b : b + 1], qm[b : b + 1], prog, chunk_mem=self.chunk_mem
                )
                pred_qy[b] = yb[0]

        return {
            "programs": programs,
            "pred_qy": pred_qy,
            "best_err": torch.tensor(best_errs, dtype=torch.float32),
            "is_contra": torch.tensor(is_contra, dtype=torch.bool),
            "status": statuses,
        }

    @torch.no_grad()
    def induce_while_loop(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        max_support_steps: int = 5,
        max_exec_iter: int = 10,
        top_cands: int = 64,
        tau_contra: float = 0.25,
    ) -> dict:
        """Induce verified `WhileLoop` (`GUARD_NOT_FIXED_POINT` or `BoardGuard`) and extrapolate on `qx`."""
        sx, sy, se, sm = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        qx, qe, qm = qx.to(self.dev), qe.to(self.dev), qm.to(self.dev).bool()
        B, K, N, _ = sx.shape
        R = self.M_c * self.M_a

        # Step 1 screening on all (M_c * M_a) bodies in O(M_a) wp calls
        cond_masks, action_probs, _, _, _ = self._precompute_single_step_tables(sx, sy, se, sm)
        # Rank candidates per episode by: non-harm to unchanged attributes across K supports + progress
        attr_changed = ((sx != sy) & sm.unsqueeze(-1)).any(dim=(1, 2))  # (B, 4) bool
        screen_scores = torch.full((B, R), -1e6, device=self.dev)
        x_oh = F.one_hot(sx.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        sx_greedy_base = sx
        h0 = ((sx != sy) & sm.unsqueeze(-1)).sum(dim=(1, 2, 3)).float()  # (B,)

        for a_i in range(self.M_a):
            pa = action_probs[:, :, a_i]  # (B, K, N, 4, 4)
            p_act = pa.argmax(dim=-1)  # (B, K, N, 4)
            cm = (cond_masks > 0.5).unsqueeze(-1)  # (B, K, M_c, N, 1)
            nxt = torch.where(cm, p_act.unsqueeze(2), sx_greedy_base.unsqueeze(2))  # (B, K, M_c, N, 4)
            diff_step1 = (nxt != sx.unsqueeze(2)) & sm.unsqueeze(2).unsqueeze(-1)  # (B, K, M_c, N, 4)
            any_act = diff_step1.any(dim=(1, 3, 4))  # (B, M_c)
            harm_unwanted = (diff_step1 & (~attr_changed[:, None, None, None, :])).sum(dim=(1, 3, 4)).float()
            h1 = ((nxt != sy.unsqueeze(2)) & sm.unsqueeze(2).unsqueeze(-1)).sum(dim=(1, 3, 4)).float()
            gain = (h0.unsqueeze(1) - h1) / h0.unsqueeze(1).clamp(min=1.0)
            sc = torch.where(any_act, 2.0 + gain - 3.0 * harm_unwanted, torch.full_like(gain, -1e5))
            screen_scores[:, a_i :: self.M_a] = sc

        C = min(top_cands, R)
        cand_indices = torch.topk(screen_scores, k=C, dim=-1).indices  # (B, C)

        programs: list[AlgoProgram | None] = []
        best_errs: list[float] = []
        is_contra: list[bool] = []
        statuses: list[str] = []

        q_is_multi = qx.ndim == 4
        pred_qy = torch.empty_like(qx)

        for b in range(B):
            cands_b = cand_indices[b].tolist()
            # Filter out hopeless negative-score candidates when non-harming ones exist
            pos_cands = [r for r in cands_b if float(screen_scores[b, r].item()) > -100.0]
            use_cands = pos_cands if pos_cands else cands_b[:16]
            Cn = len(use_cands)
            z_cands = self.prim_z_bank[use_cands]  # (Cn, 128)

            # Rollout all Cn candidate loop bodies for T = max_support_steps on K support boards
            sx_b = sx[b].unsqueeze(0).expand(Cn, K, N, NUM_ATTRS).reshape(Cn * K, N, NUM_ATTRS)
            se_b = se[b].unsqueeze(0).expand(Cn, K, N, N).reshape(Cn * K, N, N)
            sm_b = sm[b].unsqueeze(0).expand(Cn, K, N).reshape(Cn * K, N)
            sy_b = sy[b].unsqueeze(0).expand(Cn, K, N, NUM_ATTRS)

            trajs = [sx_b.view(Cn, K, N, NUM_ATTRS)]
            traj_ces: list[torch.Tensor] = [torch.zeros((Cn, K), device=self.dev)]
            cur = sx_b
            z_exp = z_cands.unsqueeze(1).expand(Cn, K, -1).reshape(Cn * K, -1)
            for _t in range(max_support_steps):
                lg = self.wp(cur, se_b, sm_b, z_exp).view(Cn * K, N, NUM_ATTRS, ATTR_CARD)
                nxt = predict_graph_from_logits(lg, sm_b)
                ce_t = _weighted_cell_ce(
                    F.log_softmax(lg, dim=-1),
                    sy_b.reshape(Cn * K, N, NUM_ATTRS),
                    cur,
                    sm_b,
                ).view(Cn, K)
                trajs.append(nxt.view(Cn, K, N, NUM_ATTRS))
                traj_ces.append(ce_t)
                cur = nxt

            traj_stack = torch.stack(trajs, dim=2)  # (Cn, K, T+1, N, 4)
            ce_stack = torch.stack(traj_ces, dim=2)  # (Cn, K, T+1)

            best_key = (10**9, 1e9)
            best_spec = None

            # 1) Check fixed-point stopping (`GUARD_NOT_FIXED_POINT`)
            eq_prev = (traj_stack[:, :, 1:] == traj_stack[:, :, :-1]).all(dim=(-2, -1))  # (Cn, K, T)
            for ci in range(Cn):
                fp_mm_tot = 0
                fp_ce_tot = 0.0
                fp_iters = []
                for k in range(K):
                    hits = torch.nonzero(eq_prev[ci, k], as_tuple=False).reshape(-1)
                    t_stop = int(hits[0].item()) if len(hits) > 0 else max_support_steps
                    fp_iters.append(t_stop)
                    pred_k = traj_stack[ci, k, t_stop]
                    mm_k = int(((pred_k != sy[b, k]) & sm[b, k].unsqueeze(-1)).sum().item())
                    fp_mm_tot += mm_k
                    if t_stop >= 1:
                        fp_ce_tot += float(ce_stack[ci, k, t_stop].item())
                if any(t == 0 for t in fp_iters):
                    continue
                mean_ce = fp_ce_tot / float(K)
                cand_key = (fp_mm_tot, mean_ce)
                if cand_key < best_key:
                    best_key = cand_key
                    best_spec = (use_cands[ci], 0, GUARD_NOT_FIXED_POINT, True, fp_mm_tot, mean_ce)

            # 2) Check explicit BoardGuard stopping if needed or even better exact fit
            if best_key[0] > 0:
                exact_steps = (
                    (traj_stack[:, :, 1:] == sy_b.unsqueeze(2)) | (~sm[b][None, :, None, :, None])
                ).all(dim=(-2, -1))  # (Cn, K, T)
                for ci in range(Cn):
                    has_hit_all = bool(exact_steps[ci].any(dim=-1).all().item())
                    if not has_hit_all:
                        continue
                    t_hits = [int(torch.nonzero(exact_steps[ci, k], as_tuple=False).reshape(-1)[0].item()) + 1 for k in range(K)]
                    # Collect states needed for guard verification across all K trajectories
                    max_t = max(t_hits)
                    flat_x = traj_stack[ci, :, : max_t + 1].reshape(K * (max_t + 1), N, NUM_ATTRS)
                    flat_e = se[b].unsqueeze(1).expand(K, max_t + 1, N, N).reshape(K * (max_t + 1), N, N)
                    flat_m = sm[b].unsqueeze(1).expand(K, max_t + 1, N).reshape(K * (max_t + 1), N)
                    qf_g = encode_phi_q(self.wp, flat_x, flat_e, flat_m)
                    cm_g = eval_atomic_cond_mask_from_qf(
                        self.wp, qf_g, flat_m, self.c_bank.unsqueeze(0).expand(K * (max_t + 1), -1, -1)
                    ).view(K, max_t + 1, self.M_c, N)
                    gb_g, _ = _eval_quants_from_masks(cm_g, sm[b].unsqueeze(1).expand(K, max_t + 1, N))  # (K, T+1, M_c, 4)

                    # Find guard True at 0..t_hits[k]-1 and False at t_hits[k] for all k
                    valid_guard = torch.ones((self.M_c, 4), dtype=torch.bool, device=self.dev)
                    for k in range(K):
                        tk = t_hits[k]
                        valid_guard &= gb_g[k, :tk].all(dim=0) & (~gb_g[k, tk])
                    if bool(valid_guard.any()):
                        g_pos = torch.nonzero(valid_guard, as_tuple=False)[0]
                        gc_idx = int(g_pos[0].item())
                        gq_idx = ALL_BRANCH_QUANTS[int(g_pos[1].item())]
                        mean_ce = float(sum(float(ce_stack[ci, k, t_hits[k]].item()) for k in range(K)) / float(K))
                        cand_key = (0, mean_ce)
                        if cand_key < best_key:
                            best_key = cand_key
                            best_spec = (use_cands[ci], gc_idx, gq_idx, False, 0, mean_ce)

            if best_spec is None:
                programs.append(None)
                best_errs.append(1e4)
                is_contra.append(True)
                statuses.append("CONTRADICTORY")
                pred_qy[b] = qx[b]
                continue

            r_body, gc_idx, gq_idx, stop_fp, tot_mm, mean_ce = best_spec
            contra = (tot_mm > K * 1) or (mean_ce >= float(tau_contra))
            best_errs.append(mean_ce)
            is_contra.append(contra)
            if contra:
                programs.append(None)
                statuses.append("CONTRADICTORY")
                pred_qy[b] = qx[b]
                continue

            cb, ab = r_body // self.M_a, r_body % self.M_a
            z_body = torch.cat([self.c_bank[cb], self.a_bank[ab]], dim=-1).detach().cpu()
            guard = (
                BoardGuard(quant=GUARD_NOT_FIXED_POINT)
                if gq_idx == GUARD_NOT_FIXED_POINT
                else BoardGuard(quant=int(gq_idx), z_c=self.c_bank[gc_idx].detach().cpu())
            )
            prog = AlgoProgram(
                root_kind="while_loop",
                while_node=WhileLoop(
                    guard=guard,
                    body_items=[ProgramItem(kind="leaf", z=z_body)],
                    max_iter=max_exec_iter,
                    stop_on_fixed_point=stop_fp,
                ),
            )
            programs.append(prog)
            statuses.append("OK")
            if q_is_multi:
                yb, _, _ = execute_algo_program(self.pm, qx[b], qe[b], qm[b], prog, max_iter=max_exec_iter)
                pred_qy[b] = yb
            else:
                yb, _, _ = execute_algo_program(
                    self.pm, qx[b : b + 1], qe[b : b + 1], qm[b : b + 1], prog, max_iter=max_exec_iter
                )
                pred_qy[b] = yb[0]

        return {
            "programs": programs,
            "pred_qy": pred_qy,
            "best_err": torch.tensor(best_errs, dtype=torch.float32),
            "is_contra": torch.tensor(is_contra, dtype=torch.bool),
            "status": statuses,
        }

    def _collect_auto_macros(self) -> list[list[torch.Tensor]]:
        """Collect discovered multi-step `auto_macro` / `taught` chunks from `chunk_mem` (zero `rule_id`)."""
        if self.chunk_mem is None:
            return []
        macros: list[list[torch.Tensor]] = []
        for slot in self.chunk_mem.slots:
            if slot.origin in ("auto_macro", "taught") and len(slot.program_items) >= 2:
                try:
                    leaves = self.chunk_mem.concretize(slot.slot_id, max_depth=4, max_steps=6)
                    if 2 <= len(leaves) <= 3:
                        macros.append([z.to(self.dev) for z in leaves])
                except ValueError:
                    continue
        return macros

    @torch.no_grad()
    def plan_to_goal(
        self,
        x_start: torch.Tensor,
        x_goal: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
        max_depth: int = 8,
        beam_width: int = 16,
        top_k_actions: int = 32,
        max_chunk_graphs: int = 512,
    ) -> dict:
        """Solve 6-8 step `(x_start -> x_goal)` puzzles via macro-accelerated + neural best-first beam."""
        x_start = x_start.to(self.dev)
        x_goal = x_goal.to(self.dev)
        edges = edges.to(self.dev)
        node_mask = node_mask.to(self.dev).bool()
        B, N, _ = x_start.shape
        macros = self._collect_auto_macros()

        solved = torch.zeros((B,), dtype=torch.bool, device=self.dev)
        statuses: list[str] = []
        programs: list[AlgoProgram | None] = []
        pred_final = x_start.clone()
        pred_steps: list[int] = []

        for b in range(B):
            xs_b = torch.where(node_mask[b].unsqueeze(-1), x_start[b], 0)
            xg_b = torch.where(node_mask[b].unsqueeze(-1), x_goal[b], 0)
            eb = edges[b]
            mb = node_mask[b]

            if torch.equal(xs_b, xg_b):
                solved[b] = True
                statuses.append("OK")
                programs.append(AlgoProgram(root_kind="seq", items=[]))
                pred_final[b] = xs_b
                pred_steps.append(0)
                continue

            # Priority queue / frontier layers keyed by total primitive steps spent g <= max_depth
            # Each frontier node: (score, g_steps, state_tensor, leaf_z_list)
            visited: set[bytes] = {xs_b.cpu().numpy().tobytes()}
            layers: dict[int, list[tuple[float, torch.Tensor, list[torch.Tensor]]]] = {0: [(0.0, xs_b, [])]}
            win_seq: list[torch.Tensor] | None = None
            win_state: torch.Tensor | None = None

            total_cells = float(mb.sum().item() * NUM_ATTRS)
            for g in range(max_depth):
                beam = layers.get(g, [])
                if not beam:
                    continue
                beam.sort(key=lambda item: item[0])
                beam = beam[:beam_width]
                Bn = len(beam)
                cur_states = torch.stack([item[1] for item in beam], dim=0)  # (Bn, N, 4)

                # Evaluate ALL M_c * M_a primitive transitions cleanly via decoupled Stage-1 (1 call) + Stage-2 (M_a calls)
                cur_e = eb.unsqueeze(0).expand(Bn, N, N)
                cur_m = mb.unsqueeze(0).expand(Bn, N)
                qf_b = encode_phi_q(self.wp, cur_states, cur_e, cur_m)
                cm_b = (
                    eval_atomic_cond_mask_from_qf(self.wp, qf_b, cur_m, self.c_bank.unsqueeze(0).expand(Bn, -1, -1))
                    > 0.5
                )  # (Bn, M_c, N) bool

                if self.planner_net is not None:
                    p_out = self.planner_net.encode_plan_pair(
                        cur_states,
                        xg_b.unsqueeze(0).expand(Bn, N, NUM_ATTRS),
                        cur_e,
                        cur_m,
                    )
                    cos_sim = (F.normalize(p_out["plan_z_pred"], dim=-1) @ self.prim_z_norm.T).view(
                        Bn, self.M_c, self.M_a
                    )  # (Bn, M_c, M_a)
                else:
                    cos_sim = torch.zeros((Bn, self.M_c, self.M_a), device=self.dev)

                next_candidates: list[tuple[int, torch.Tensor, list[torch.Tensor], float]] = []
                # Precompute attribute-wise Hamming improvement filter across all Bn * M_c * M_a
                h_cur = ((cur_states != xg_b.unsqueeze(0)) & mb.unsqueeze(0).unsqueeze(-1)).sum(dim=(-2, -1)).float()  # (Bn,)
                for a_i in range(self.M_a):
                    za = self.a_bank[a_i : a_i + 1].expand(Bn, -1)
                    pa = eval_action_probs(self.wp, cur_states, cur_e, cur_m, za).argmax(dim=-1)  # (Bn, N, 4)
                    # nxt_a: (Bn, M_c, N, 4)
                    nxt_a = torch.where(cm_b.unsqueeze(-1), pa.unsqueeze(1), cur_states.unsqueeze(1))
                    eq_goal_a = ((nxt_a == xg_b[None, None, :, :]) | (~mb[None, None, :, None])).all(dim=(-2, -1))
                    if bool(eq_goal_a.any()):
                        hit_pos = torch.nonzero(eq_goal_a, as_tuple=False)[0]
                        bi, ci = int(hit_pos[0].item()), int(hit_pos[1].item())
                        z_pick = self.prim_z_bank[ci * self.M_a + a_i]
                        win_seq = beam[bi][2] + [z_pick]
                        win_state = nxt_a[bi, ci]
                        break
                    # Quick vectorized heuristic filter: only keep transitions that differ from cur_states & keep top ones per state
                    chg_mask = (nxt_a != cur_states.unsqueeze(1)).any(dim=(-2, -1))  # (Bn, M_c)
                    h_nxt_a = ((nxt_a != xg_b[None, None, :, :]) & mb[None, None, :, None]).sum(dim=(-2, -1)).float()
                    # Heuristic priority = exact Hamming reduction + neural preference
                    quick_pri = (h_cur.unsqueeze(1) - h_nxt_a) + 0.35 * cos_sim[:, :, a_i]
                    for bi in range(Bn):
                        valid_cs = torch.nonzero(chg_mask[bi], as_tuple=False).reshape(-1)
                        if len(valid_cs) == 0:
                            continue
                        # Pick top few conditions for this (bi, a_i)
                        k_c = min(4, len(valid_cs))
                        top_c_idx = valid_cs[torch.topk(quick_pri[bi, valid_cs], k=k_c).indices]
                        for ci_t in top_c_idx.tolist():
                            z_pick = self.prim_z_bank[ci_t * self.M_a + a_i]
                            next_candidates.append(
                                (g + 1, nxt_a[bi, ci_t], beam[bi][2] + [z_pick], float(cos_sim[bi, ci_t, a_i].item()))
                            )
                if win_seq is not None:
                    break

                # Evaluate AutoMacros (2+ step jumps) when remaining horizon permits!
                if macros:
                    by_len: dict[int, list[list[torch.Tensor]]] = {}
                    for mac in macros:
                        if g + len(mac) <= max_depth:
                            by_len.setdefault(len(mac), []).append(mac)
                    for Lm, mac_list in by_len.items():
                        Mm = len(mac_list)
                        cur_m = cur_states.unsqueeze(1).expand(Bn, Mm, N, NUM_ATTRS).reshape(Bn * Mm, N, NUM_ATTRS)
                        em = eb.unsqueeze(0).expand(Bn * Mm, N, N)
                        mm_m = mb.unsqueeze(0).expand(Bn * Mm, N)
                        mac_t = torch.stack([torch.stack(mc, dim=0) for mc in mac_list], dim=0)  # (Mm, Lm, 128)
                        mac_exp = mac_t.unsqueeze(0).expand(Bn, Mm, Lm, -1).reshape(Bn * Mm, Lm, -1)
                        for s0 in range(0, Bn * Mm, max_chunk_graphs):
                            s1 = min(Bn * Mm, s0 + max_chunk_graphs)
                            cm_cur = cur_m[s0:s1]
                            for t_m in range(Lm):
                                lg_m = self.wp(cm_cur, em[s0:s1], mm_m[s0:s1], mac_exp[s0:s1, t_m]).view(
                                    s1 - s0, N, NUM_ATTRS, ATTR_CARD
                                )
                                cm_cur = predict_graph_from_logits(lg_m, mm_m[s0:s1])
                            for flat_i in range(s1 - s0):
                                idx_tot = s0 + flat_i
                                bi = idx_tot // Mm
                                mi = idx_tot % Mm
                                nxt_s = cm_cur[flat_i]
                                if torch.equal(nxt_s, xg_b):
                                    win_seq = beam[bi][2] + mac_list[mi]
                                    win_state = nxt_s
                                    break
                                next_candidates.append((g + Lm, nxt_s, beam[bi][2] + mac_list[mi], 0.5))
                            if win_seq is not None:
                                break
                        if win_seq is not None:
                            break
                if win_seq is not None:
                    break

                # Filter unseen next states and batch score with AlgoPlannerNet distance estimator
                fresh: list[tuple[int, torch.Tensor, list[torch.Tensor], float]] = []
                for g_nxt, st_nxt, path_nxt, neu_sc in next_candidates:
                    kb = st_nxt.cpu().numpy().tobytes()
                    if kb not in visited:
                        visited.add(kb)
                        fresh.append((g_nxt, st_nxt, path_nxt, neu_sc))
                if not fresh:
                    continue

                f_states = torch.stack([item[1] for item in fresh], dim=0)
                if self.planner_net is not None:
                    preds_d = []
                    for s0 in range(0, len(fresh), max_chunk_graphs):
                        s1 = min(len(fresh), s0 + max_chunk_graphs)
                        dn = self.planner_net.encode_plan_pair(
                            f_states[s0:s1],
                            xg_b.unsqueeze(0).expand(s1 - s0, N, NUM_ATTRS),
                            eb.unsqueeze(0).expand(s1 - s0, N, N),
                            mb.unsqueeze(0).expand(s1 - s0, N),
                        )["plan_dist_pred"]
                        preds_d.append(dn)
                    dist_est = torch.cat(preds_d, dim=0)
                else:
                    dist_est = torch.zeros((len(fresh),), device=self.dev)

                ham_frac = ((f_states != xg_b.unsqueeze(0)) & mb.unsqueeze(0).unsqueeze(-1)).sum(dim=(-2, -1)).float() / max(1.0, total_cells)
                for idx_f, (g_nxt, st_nxt, path_nxt, neu_sc) in enumerate(fresh):
                    f_val = float(g_nxt) + 0.55 * float(dist_est[idx_f].item()) + 2.0 * float(ham_frac[idx_f].item()) - 0.15 * neu_sc
                    layers.setdefault(g_nxt, []).append((f_val, st_nxt, path_nxt))

            if win_seq is not None and win_state is not None:
                solved[b] = True
                statuses.append("OK")
                programs.append(AlgoProgram(root_kind="seq", items=[ProgramItem(kind="leaf", z=z.detach().cpu()) for z in win_seq]))
                pred_final[b] = win_state
                pred_steps.append(len(win_seq))
            else:
                solved[b] = False
                statuses.append("CONTRADICTORY")
                programs.append(None)
                pred_steps.append(0)

        return {
            "solved": solved,
            "is_contra": ~solved,
            "status": statuses,
            "programs": programs,
            "pred_y": pred_final,
            "pred_steps": torch.tensor(pred_steps, dtype=torch.long),
        }
