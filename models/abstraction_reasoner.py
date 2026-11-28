"""Phase 6 (Task 6-3): Neural `AbstractionRetriever` + Macro / Predicate / Relay Abstracted Solvers.

Architecture:
- `AbstractionRetriever`: Permutation-invariant continuous signature matcher (zero fixed library-ID
  embeddings) scoring dynamic `AutoMacro`s and `AutoPredicate`s plus predicting causal attribute-relay
  probability, target attribute, and relay value from `(support_x, support_y)`.
- `AbstractedMultiStepSolver`: Macro-accelerated beam search (`max_macro_steps=3`) + parameterized
  `attr_relay` schema solver, with exact `world_predictor` call counting (`wp_calls`).
- `AbstractedCompoundSolver`: Integrates `AutoPredicate`s as Depth-1 literals for `fewshot K=3`
  and `op(P_i, L_3)` / `op(P_i, P_j)` Depth-3/4 trees via `eval_tree_cond_expr_mask`.
"""

from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.compound_logic import OP_AND, OP_OR, OP_XOR, REL_SELF
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.abstraction_library import (
    AutoPredicate,
    SpontaneousAbstractionLibrary,
    eval_tree_cond_expr_mask,
)
from models.chunk_memory import DynamicChunkMemory
from models.compound_cond import (
    CompoundLogicReasoner,
    _weighted_support_ce,
    blend_mask_and_action,
    encode_phi_q,
    eval_action_probs,
    eval_atomic_cond_mask_from_qf,
)


from models.graph_common import GraphPairDiffEncoder, graph_exact_accuracy, predict_graph_from_logits
from models.multistep_wm import MultiStepWorkingMemory, _contrast_minmax


class _WPCallCounter:
    """Counts exact `world_predictor.forward` graph evaluations inside an inference scope."""

    def __init__(self, wp: nn.Module) -> None:
        self.wp = wp
        self.calls = 0
        self.graphs = 0
        self._orig_forward = None

    def __enter__(self) -> "_WPCallCounter":
        orig = self.wp.forward
        self._orig_forward = orig

        def wrapped(*args, **kwargs):
            self.calls += 1
            if args and isinstance(args[0], torch.Tensor):
                self.graphs += int(args[0].shape[0])
            return orig(*args, **kwargs)

        self.wp.forward = wrapped  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._orig_forward is not None:
            self.wp.forward = self._orig_forward  # type: ignore[method-assign]


class AbstractionRetriever(nn.Module):
    """Zero-shot library-order-invariant episode-to-abstraction scorer & relay detector."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, edge_rank: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.pair_enc = GraphPairDiffEncoder(
            d_model=d_model, n_heads=n_heads, d_ff=2 * d_model, n_layers=n_layers, edge_rank=edge_rank
        )
        ctx_dim = 5 * d_model
        self.ep_proj = nn.Sequential(
            nn.Linear(ctx_dim, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        # Signature encoders for variable-size Sleep libraries (probe_delta max 64 + z_summary 128)
        self.mac_key = nn.Sequential(
            nn.Linear(64 + d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Predicate signature encoder (probe_feat max 128 + z_c 64)
        self.pred_key = nn.Sequential(
            nn.Linear(128 + d_model // 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.relay_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.relay_attr_head = nn.Linear(d_model, NUM_ATTRS)
        self.relay_val_head = nn.Linear(d_model, ATTR_CARD)

    def encode_episode(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, K, N, _ = sx.shape
        x_f = sx.reshape(B * K, N, NUM_ATTRS)
        y_f = sy.reshape(B * K, N, NUM_ATTRS)
        e_f = se.reshape(B * K, N, N)
        m_f = sm.reshape(B * K, N).bool()
        h, _ = self.pair_enc(x_f, y_f, e_f, m_f)
        chg = ((x_f != y_f).any(dim=-1) & m_f).float().unsqueeze(-1)
        unc = ((~((x_f != y_f).any(dim=-1))) & m_f).float().unsqueeze(-1)
        ctx = _contrast_minmax(h, chg, unc, B, K, use_minmax=True)
        q_ep = self.ep_proj(ctx)
        return {
            "q_ep": q_ep,
            "relay_logit": self.relay_head(q_ep).squeeze(-1),
            "relay_attr_logits": self.relay_attr_head(q_ep),
            "relay_val_logits": self.relay_val_head(q_ep),
        }

    @staticmethod
    def _pad_or_trim(v: torch.Tensor, target_dim: int) -> torch.Tensor:
        if v.shape[-1] == target_dim:
            return v
        if v.shape[-1] > target_dim:
            return v[..., :target_dim]
        pad = torch.zeros((*v.shape[:-1], target_dim - v.shape[-1]), dtype=v.dtype, device=v.device)
        return torch.cat([v, pad], dim=-1)

    def score_macros(self, q_ep: torch.Tensor, macro_deltas: torch.Tensor, macro_zs: torch.Tensor) -> torch.Tensor:
        """Score `(B, 128)` episodes against `(M, ...)` macro probe deltas + `z_summary` -> `(B, M)`."""
        if macro_deltas.shape[0] == 0:
            return torch.zeros((q_ep.shape[0], 0), device=q_ep.device)
        inp = torch.cat([self._pad_or_trim(macro_deltas, 64), macro_zs], dim=-1)
        k = self.mac_key(inp)
        return (q_ep @ k.T) / math.sqrt(self.d_model)

    def score_predicates(self, q_ep: torch.Tensor, pred_feats: torch.Tensor, pred_zs: torch.Tensor) -> torch.Tensor:
        """Score `(B, 128)` episodes against `(M, ...)` predicate probe masks + `z_c` -> `(B, M)`."""
        if pred_feats.shape[0] == 0:
            return torch.zeros((q_ep.shape[0], 0), device=q_ep.device)
        inp = torch.cat([self._pad_or_trim(pred_feats, 128), pred_zs], dim=-1)
        k = self.pred_key(inp)
        return (q_ep @ k.T) / math.sqrt(self.d_model)


class AbstractedMultiStepSolver:
    """Wraps frozen `MultiStepWorkingMemory` with discovered AutoMacros & Relay Schemas."""

    def __init__(
        self,
        wm: MultiStepWorkingMemory,
        retriever: AbstractionRetriever | None = None,
    ) -> None:
        self.wm = wm
        self.pm = wm.pm
        self.retriever = retriever

    @torch.no_grad()
    def _eval_leaves_seq(
        self,
        sx_i: torch.Tensor,
        sy_i: torch.Tensor,
        se_i: torch.Tensor,
        sm_i: torch.Tensor,
        leaves: list[torch.Tensor],
    ) -> tuple[torch.Tensor, float, float]:
        cur = sx_i.clone()
        last_lg: torch.Tensor | None = None
        prev = cur
        for zv in leaves:
            prev = cur
            zf = zv.to(cur.device).unsqueeze(0).expand(cur.shape[0], -1)
            last_lg, cur = self.wm.rollout_step(cur, se_i, sm_i, zf)
        acc = float(graph_exact_accuracy(cur.unsqueeze(0), sy_i.unsqueeze(0), sm_i.unsqueeze(0)).mean().item())
        if last_lg is None:
            return cur, 0.0, acc
        err = float(_weighted_support_ce(last_lg.unsqueeze(0), sy_i.unsqueeze(0), prev.unsqueeze(0), sm_i.unsqueeze(0))[0].item())
        return cur, err, acc

    @torch.no_grad()
    def _rollout_macro_batch(
        self,
        states: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
        macro_pool: list[list[torch.Tensor]],
        max_chunk_graphs: int = 512,
    ) -> torch.Tensor:
        """Apply all `macro_pool` entries across `states (S_n, K, N, 4)` -> `(S_n, M_n, K, N, 4)`."""
        S_n, K, N, _ = states.shape
        M_n = len(macro_pool)
        dev = states.device
        out = torch.empty((S_n, M_n, K, N, NUM_ATTRS), dtype=states.dtype, device=dev)

        # Group macros by sequence length so all same-length macros roll out in one batched pass
        by_len: dict[int, list[int]] = {}
        for mi, mac in enumerate(macro_pool):
            by_len.setdefault(len(mac), []).append(mi)

        for L_m, m_indices in by_len.items():
            Mg = len(m_indices)
            total_pairs = S_n * Mg
            pair_chunk = max(1, max_chunk_graphs // max(1, K))
            s_all = states.unsqueeze(1).expand(S_n, Mg, K, N, NUM_ATTRS).reshape(total_pairs, K, N, NUM_ATTRS)
            e_all = edges.unsqueeze(1).expand(S_n, Mg, K, N, N).reshape(total_pairs, K, N, N)
            m_all = mask.unsqueeze(1).expand(S_n, Mg, K, N).reshape(total_pairs, K, N)
            mac_t = torch.stack([torch.stack(macro_pool[mi], dim=0) for mi in m_indices], dim=0).to(dev)  # (Mg, L_m, D)
            mac_exp = mac_t.unsqueeze(0).expand(S_n, Mg, L_m, -1).reshape(total_pairs, L_m, -1)

            res_chunks: list[torch.Tensor] = []
            for p0 in range(0, total_pairs, pair_chunk):
                p1 = min(total_pairs, p0 + pair_chunk)
                cur = s_all[p0:p1]
                e_c = e_all[p0:p1]
                m_c = m_all[p0:p1]
                for st_i in range(L_m):
                    _, cur = self.wm.rollout_step(cur, e_c, m_c, mac_exp[p0:p1, st_i])
                res_chunks.append(cur)
            out[:, m_indices] = torch.cat(res_chunks, dim=0).view(S_n, Mg, K, N, NUM_ATTRS)
        return out

    @torch.no_grad()
    def _solve_one_step_chunked(
        self,
        cur_x: torch.Tensor,
        target_y: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = cur_x.shape[0]
        if B <= chunk_size:
            return self.wm.solve_one_step(cur_x, target_y, edges, mask)
        zs, errs, accs = [], [], []
        for s in range(0, B, chunk_size):
            zb, eb, ab = self.wm.solve_one_step(
                cur_x[s : s + chunk_size], target_y[s : s + chunk_size], edges[s : s + chunk_size], mask[s : s + chunk_size]
            )
            zs.append(zb)
            errs.append(eb)
            accs.append(ab)
        return torch.cat(zs, dim=0), torch.cat(errs, dim=0), torch.cat(accs, dim=0)

    @staticmethod
    def _zero_harm_score(cur_b: torch.Tensor, prev_b: torch.Tensor, sy_i: torch.Tensor, sm_i: torch.Tensor) -> float:
        m4 = sm_i.bool().unsqueeze(-1)
        rem = int(((cur_b != sy_i) & m4).sum().item())
        harm = int((((prev_b == sy_i) & m4) & (cur_b != sy_i)).sum().item())
        return -float(rem) - 2.0 * float(harm)

    @torch.no_grad()
    def solve(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        lib: SpontaneousAbstractionLibrary | None = None,
        chunk_mem: DynamicChunkMemory | None = None,
        max_macro_steps: int = 3,
        use_abstraction: bool = True,
        tau_contra: float = 0.35,
    ) -> dict[str, torch.Tensor | int | list]:
        B, K, N, _ = sx.shape
        dev = sx.device

        if not use_abstraction:
            with _WPCallCounter(self.pm.world_predictor) as ctr:
                res = self.wm.solve(
                    sx, sy, se, sm, qx, qe, qm,
                    max_steps=max_macro_steps, beam_width=10, tau_contra=tau_contra, use_proc_mem=True,
                )
            return {**res, "wp_calls": ctr.calls, "wp_graphs": ctr.graphs}

        # Extract ALL library macros from chunk_mem + relay schemas from lib (no [:8] truncation!)
        macro_pool: list[list[torch.Tensor]] = []
        macro_deltas: list[torch.Tensor] = []
        macro_zs: list[torch.Tensor] = []
        if chunk_mem is not None and lib is not None and lib.macro_sigs:
            for ms in lib.macro_sigs:
                sid = int(ms["slot_id"])
                leaves = [z.detach().clone() for z in chunk_mem.concretize(sid)]
                macro_pool.append(leaves)
                macro_deltas.append(ms["probe_delta"])
                macro_zs.append(ms["z_summary"])

        relay_attrs = [s.attr_idx for s in lib.schemas if s.kind == "attr_relay"] if lib is not None else []
        M_mac = len(macro_pool)

        with _WPCallCounter(self.pm.world_predictor) as ctr:
            # Score macros + relay attributes/values once per batch using AbstractionRetriever
            if self.retriever is not None:
                self.retriever.eval()
                ep_info = self.retriever.encode_episode(sx, sy, se, sm)
                if macro_deltas:
                    md_t = torch.stack(macro_deltas, dim=0).to(dev)
                    mz_t = torch.stack(macro_zs, dim=0).to(dev)
                    mac_scores = self.retriever.score_macros(ep_info["q_ep"], md_t, mz_t)
                else:
                    mac_scores = torch.zeros((B, 0), device=dev)
                relay_logits = ep_info["relay_logit"]
                val_orders = torch.argsort(ep_info["relay_val_logits"], dim=-1, descending=True).tolist()
                attr_order_batch = torch.argsort(ep_info["relay_attr_logits"], dim=-1, descending=True).tolist()
            else:
                mac_scores = torch.zeros((B, M_mac), device=dev)
                relay_logits = torch.zeros((B,), device=dev)
                val_orders = [[0, 1, 2, 3] for _ in range(B)]
                attr_order_batch = [relay_attrs for _ in range(B)]

            # Stage 0: Batched 1-step check across all episodes
            z0, err0, acc0 = self._solve_one_step_chunked(sx, sy, se, sm)
            best_progs: list[list[torch.Tensor]] = [[z0[i]] for i in range(B)]
            best_err = err0.clone()
            best_acc = acc0.clone()
            halted = (acc0 > 0.999) & (err0 < 0.05)

            def _maybe_update(ep_i: int, seq_l: list[torch.Tensor], err_v: float, acc_v: float) -> None:
                cur_sc = float(best_acc[ep_i].item()) * 1e4 - float(best_err[ep_i].item())
                if (acc_v * 1e4 - err_v) > cur_sc + 1e-6:
                    best_progs[ep_i] = seq_l
                    best_err[ep_i] = err_v
                    best_acc[ep_i] = acc_v

            # Stage 1: Batched Macro-First Beam Search (all M_mac macros, beam=6, depth=1..max_macro_steps)
            # Also preserves top-2 Depth-1 macro states per episode for Stage 3 (2-step wm.solve residual closing)
            d1_saved: dict[int, list[tuple[list[torch.Tensor], torch.Tensor]]] = {}
            if M_mac > 0:
                beams_st: dict[int, list[tuple[list[torch.Tensor], torch.Tensor]]] = {
                    i: [([], sx[i])] for i in range(B) if not bool(halted[i].item())
                }
                for step_m in range(max_macro_steps):
                    active_eps = [i for i in range(B) if not bool(halted[i].item()) and i in beams_st and beams_st[i]]
                    if not active_eps:
                        break

                    flat_states: list[torch.Tensor] = []
                    flat_e: list[torch.Tensor] = []
                    flat_m: list[torch.Tensor] = []
                    flat_owner: list[tuple[int, list[torch.Tensor], torch.Tensor]] = []
                    for ep_i in active_eps:
                        for seq_l, st_b in beams_st[ep_i]:
                            flat_states.append(st_b)
                            flat_e.append(se[ep_i])
                            flat_m.append(sm[ep_i])
                            flat_owner.append((ep_i, seq_l, st_b))

                    nxt_grid = self._rollout_macro_batch(
                        torch.stack(flat_states, dim=0),
                        torch.stack(flat_e, dim=0),
                        torch.stack(flat_m, dim=0),
                        macro_pool,
                    )  # (S_n, M_mac, K, N, 4)

                    # Exact check via tensorized mask across (S_n, M_mac)
                    ep_idx_t = torch.tensor([o[0] for o in flat_owner], dtype=torch.long, device=dev)
                    sy_ref = sy[ep_idx_t].unsqueeze(1)
                    sm_ref = sm[ep_idx_t].bool().unsqueeze(1).unsqueeze(-1)
                    exact_hit = (((nxt_grid == sy_ref) | (~sm_ref)).all(dim=(-3, -2, -1)))  # (S_n, M_mac)

                    # Group per episode
                    ep_rows: dict[int, list[int]] = {}
                    for r_i, (ep_i, _, _) in enumerate(flat_owner):
                        ep_rows.setdefault(ep_i, []).append(r_i)

                    next_beams: dict[int, list[tuple[list[torch.Tensor], torch.Tensor]]] = {}
                    close_ep: list[int] = []
                    close_seqs: list[list[torch.Tensor]] = []
                    close_boards: list[torch.Tensor] = []

                    for ep_i in active_eps:
                        r_list = ep_rows[ep_i]
                        # Check exact match first
                        hit_found = False
                        for r_i in r_list:
                            if bool(exact_hit[r_i].any().item()):
                                mi = int(exact_hit[r_i].nonzero(as_tuple=True)[0][0].item())
                                win_seq = flat_owner[r_i][1] + macro_pool[mi]
                                _maybe_update(ep_i, win_seq, 0.0, 1.0)
                                halted[ep_i] = True
                                hit_found = True
                                break
                        if hit_found or step_m + 1 >= max_macro_steps:
                            continue

                        # Collect non-noop distinct states ranked by zero-harm mismatch score (+small retriever tiebreak at step 0)
                        cands_ep: list[tuple[float, list[torch.Tensor], torch.Tensor]] = []
                        sm_i = sm[ep_i]
                        sy_i = sy[ep_i]
                        m4 = sm_i.bool().unsqueeze(-1)
                        sy_m = torch.where(m4, sy_i, torch.zeros_like(sy_i))
                        for r_i in r_list:
                            _, seq_l, prev_b = flat_owner[r_i]
                            prev_m = torch.where(m4, prev_b, torch.zeros_like(prev_b))
                            for mi in range(M_mac):
                                cur_m = nxt_grid[r_i, mi]
                                cur_masked = torch.where(m4, cur_m, torch.zeros_like(cur_m))
                                if torch.equal(cur_masked, prev_m):
                                    continue
                                sc = self._zero_harm_score(cur_masked, prev_m, sy_m, sm_i)
                                if step_m == 0:
                                    sc += 0.25 * float(torch.sigmoid(mac_scores[ep_i, mi]).item())
                                cands_ep.append((sc, seq_l + macro_pool[mi], cur_m))

                        cands_ep.sort(key=lambda x: -x[0])
                        kept: list[tuple[list[torch.Tensor], torch.Tensor]] = []
                        seen_b: set[bytes] = set()
                        max_k = 8 if step_m == 0 else 6
                        for _sc, seq_n, st_n in cands_ep:
                            kb = torch.where(m4, st_n, torch.zeros_like(st_n)).cpu().numpy().tobytes()
                            if kb not in seen_b:
                                seen_b.add(kb)
                                kept.append((seq_n, st_n))
                                if len(kept) >= max_k:
                                    break
                        if kept:
                            next_beams[ep_i] = kept[:6]
                            if step_m == 0:
                                d1_saved[ep_i] = kept[:8]
                            for seq_n, st_n in kept[:2]:
                                close_ep.append(ep_i)
                                close_seqs.append(seq_n)
                                close_boards.append(st_n)

                    # Batched 1-step residual closing on top-2 beams per unsolved episode (Depth 1 & Depth 2)
                    if close_boards:
                        ce_t = torch.tensor(close_ep, dtype=torch.long, device=dev)
                        zc, ec, ac = self._solve_one_step_chunked(
                            torch.stack(close_boards, dim=0), sy[ce_t], se[ce_t], sm[ce_t]
                        )
                        for idx_c, ep_i in enumerate(close_ep):
                            if bool(halted[ep_i].item()):
                                continue
                            ac_v = float(ac[idx_c].item())
                            ec_v = float(ec[idx_c].item())
                            cand_seq = close_seqs[idx_c] + [zc[idx_c]]
                            _maybe_update(ep_i, cand_seq, ec_v, ac_v)
                            if ac_v > 0.999 and ec_v < 0.08:
                                halted[ep_i] = True

                    beams_st = next_beams

            # Stage 2: Batched Parameterized Relay Schema (when schemas discovered & episodes remain unsolved)
            if relay_attrs and bool((~halted).any().item()):
                for attr_a in relay_attrs:
                    # Case A: different target attribute -> g1_oracle has sy[:, :, attr_a]
                    un_a = [
                        i for i in (~halted).nonzero(as_tuple=True)[0].tolist()
                        if attr_a in attr_order_batch[i]
                    ]
                    if not un_a:
                        continue
                    idx_a = torch.tensor(un_a, dtype=torch.long, device=dev)
                    g1_ora = sx[idx_a].clone()
                    g1_ora[:, :, :, attr_a] = sy[idx_a, :, :, attr_a]
                    diff_sx = (g1_ora != sx[idx_a]).any(dim=(-3, -2, -1))
                    diff_sy = (g1_ora != sy[idx_a]).any(dim=(-3, -2, -1))
                    keep_a = diff_sx & diff_sy
                    if bool(keep_a.any().item()):
                        ep_ka = idx_a[keep_a]
                        z1a, _e1a, a1a = self._solve_one_step_chunked(sx[ep_ka], g1_ora[keep_a], se[ep_ka], sm[ep_ka])
                        pass1 = a1a > 0.999
                        if bool(pass1.any().item()):
                            ep_p1 = ep_ka[pass1]
                            z1_p1 = z1a[pass1]
                            _, g1_hat = self.wm.rollout_step(sx[ep_p1], se[ep_p1], sm[ep_p1], z1_p1)
                            z2a, e2a, a2a = self._solve_one_step_chunked(g1_hat, sy[ep_p1], se[ep_p1], sm[ep_p1])
                            for j, ep_i in enumerate(ep_p1.tolist()):
                                if float(a2a[j].item()) > 0.999:
                                    _maybe_update(ep_i, [z1_p1[j], z2a[j]], float(e2a[j].item()), 1.0)
                                    halted[ep_i] = True

                    # Case B: same-attribute relay (top-3 predicted relay values)
                    un_b = [
                        i for i in (~halted).nonzero(as_tuple=True)[0].tolist()
                        if attr_a in attr_order_batch[i] and (self.retriever is None or float(relay_logits[i].item()) > -1.0)
                    ]
                    for rank_v in range(3):
                        un_b = [i for i in un_b if not bool(halted[i].item())]
                        if not un_b:
                            break
                        ep_b_list: list[int] = []
                        g1_b_list: list[torch.Tensor] = []
                        for ep_i in un_b:
                            v = int(val_orders[ep_i][rank_v])
                            diff_nodes = (sy[ep_i] != sx[ep_i]).any(dim=-1) & sm[ep_i].bool()
                            gc = sx[ep_i].clone()
                            gc[:, :, attr_a] = torch.where(diff_nodes, torch.full_like(sx[ep_i, :, :, attr_a], v), sx[ep_i, :, :, attr_a])
                            if not torch.equal(gc, sx[ep_i]):
                                ep_b_list.append(ep_i)
                                g1_b_list.append(gc)
                        if not ep_b_list:
                            continue
                        ep_bt = torch.tensor(ep_b_list, dtype=torch.long, device=dev)
                        z1b, _e1b, a1b = self._solve_one_step_chunked(sx[ep_bt], torch.stack(g1_b_list, dim=0), se[ep_bt], sm[ep_bt])
                        pass_b = a1b >= 0.80
                        if bool(pass_b.any().item()):
                            ep_pb = ep_bt[pass_b]
                            z1_pb = z1b[pass_b]
                            _, g1_hat_b = self.wm.rollout_step(sx[ep_pb], se[ep_pb], sm[ep_pb], z1_pb)
                            z2b, e2b, a2b = self._solve_one_step_chunked(g1_hat_b, sy[ep_pb], se[ep_pb], sm[ep_pb])
                            for j, ep_i in enumerate(ep_pb.tolist()):
                                if float(a2b[j].item()) > 0.999:
                                    _maybe_update(ep_i, [z1_pb[j], z2b[j]], float(e2b[j].item()), 1.0)
                                    halted[ep_i] = True

                # Relay 2-step `wm.solve` fallback ONLY for still-unsolved relay candidates (overwrite relays like s->t)
                un_rel2 = [
                    i for i in (~halted).nonzero(as_tuple=True)[0].tolist()
                    if self.retriever is None or float(relay_logits[i].item()) > 0.0
                ]
                if un_rel2:
                    idx_r2 = torch.tensor(un_rel2, dtype=torch.long, device=dev)
                    for ch0 in range(0, len(un_rel2), 64):
                        sub_ep = idx_r2[ch0 : ch0 + 64]
                        res_r2 = self.wm.solve(
                            sx[sub_ep], sy[sub_ep], se[sub_ep], sm[sub_ep], qx[sub_ep], qe[sub_ep], qm[sub_ep],
                            max_steps=2, beam_width=6, tau_contra=tau_contra, use_proc_mem=True,
                        )
                        for j, ep_i in enumerate(sub_ep.tolist()):
                            ar2 = float(res_r2["best_sup_acc"][j].item())  # type: ignore[index]
                            er2 = float(res_r2["best_err"][j].item())  # type: ignore[index]
                            ns_r2 = int(res_r2["pred_steps"][j].item())  # type: ignore[index]
                            seq_r2 = [res_r2["programs"][j, t].detach().clone() for t in range(ns_r2)]  # type: ignore[index]
                            _maybe_update(ep_i, seq_r2, er2, ar2)
                            if ar2 > 0.999:
                                halted[ep_i] = True

            # Stage 3 / 4 ordering: Stage 3 Round 1 (top-2 macros) -> Stage 4 ([rc1, M_i, rc2]) -> Stage 3 Round 2 (top-3..4 macros)
            def _run_stage3_round(round_slice: slice) -> None:
                s3_items: list[tuple[int, list[torch.Tensor], torch.Tensor]] = []
                for ep_i in (~halted).nonzero(as_tuple=True)[0].tolist():
                    for seq_m, st_m in d1_saved.get(ep_i, [])[round_slice]:
                        s3_items.append((ep_i, seq_m, st_m))
                if not s3_items:
                    return
                for ch0 in range(0, len(s3_items), 64):
                    chunk = s3_items[ch0 : ch0 + 64]
                    c_ep = torch.tensor([x[0] for x in chunk], dtype=torch.long, device=dev)
                    c_gm = torch.stack([x[2] for x in chunk], dim=0)
                    res2 = self.wm.solve(
                        c_gm, sy[c_ep], se[c_ep], sm[c_ep], qx[c_ep], qe[c_ep], qm[c_ep],
                        max_steps=2, beam_width=10, tau_contra=tau_contra, use_proc_mem=True,
                    )
                    for j, (ep_i, seq_m, _st_m) in enumerate(chunk):
                        if bool(halted[ep_i].item()):
                            continue
                        a2 = float(res2["best_sup_acc"][j].item())  # type: ignore[index]
                        ns2 = int(res2["pred_steps"][j].item())  # type: ignore[index]
                        if a2 > 0.999:
                            full_seq = seq_m + [res2["programs"][j, t].detach().clone() for t in range(ns2)]  # type: ignore[index]
                            _, e_ver, a_ver = self._eval_leaves_seq(sx[ep_i], sy[ep_i], se[ep_i], sm[ep_i], full_seq)
                            _maybe_update(ep_i, full_seq, e_ver, a_ver)
                            if a_ver > 0.999 and e_ver < 0.08:
                                halted[ep_i] = True

            _run_stage3_round(slice(0, 2))

            # Stage 4: Non-commutative [rc1, M_i, rc2] batched fallback using procedural zero-harm + mild-harm + close_tier
            s4_eps = (~halted).nonzero(as_tuple=True)[0].tolist()
            if s4_eps and M_mac > 0:
                idx4 = torch.tensor(s4_eps, dtype=torch.long, device=dev)
                bx4, by4, be4, bm4 = sx[idx4], sy[idx4], se[idx4], sm[idx4]
                U2 = bx4.shape[0]
                D_m = self.pm.d_model
                half_d = D_m // 2

                flat_u: list[torch.Tensor] = []
                flat_z: list[torch.Tensor] = []

                has_proc = hasattr(self.wm, "proc_c_bank") and int(self.wm.proc_c_bank.shape[0]) > 0
                if has_proc:
                    c_bank = self.wm.proc_c_bank.to(dev)
                    a_bank = self.wm.proc_a_bank.to(dev)
                    a_dom = self.wm.proc_a_dom.to(dev)
                    n_cb = int(c_bank.shape[0])
                    relay_set = set(relay_attrs)
                    for u_i in range(U2):
                        diff_a = set(((bx4[u_i] != by4[u_i]) & bm4[u_i].bool().unsqueeze(-1)).any(dim=(0, 1)).nonzero(as_tuple=True)[0].tolist()) | relay_set
                        a_ids = [ka for ka in range(len(a_bank)) if int(a_dom[ka].item()) in diff_a]
                        if not a_ids:
                            a_ids = list(range(len(a_bank)))
                        na_sel = len(a_ids)
                        z_grid = torch.cat(
                            [
                                c_bank.unsqueeze(1).expand(n_cb, na_sel, half_d),
                                a_bank[a_ids].unsqueeze(0).expand(n_cb, na_sel, half_d),
                            ],
                            dim=-1,
                        ).reshape(-1, D_m)
                        n_g = int(z_grid.shape[0])
                        flat_u.append(torch.full((n_g,), u_i, dtype=torch.long, device=dev))
                        flat_z.append(z_grid)
                else:
                    cz_nn, cv_nn = self.wm.propose_candidates(bx4, by4, be4, bm4)
                    v_u, v_m = cv_nn.nonzero(as_tuple=True)
                    if len(v_u) > 0:
                        flat_u.append(v_u)
                        flat_z.append(cz_nn[v_u, v_m])

                g1_states: list[torch.Tensor] = []
                g1_edges: list[torch.Tensor] = []
                g1_masks: list[torch.Tensor] = []
                g1_meta: list[tuple[int, torch.Tensor, int]] = []

                if flat_u:
                    u_all = torch.cat(flat_u, dim=0)
                    z_all = torch.cat(flat_z, dim=0)
                    tot_f = int(u_all.shape[0])
                    nh_chunks: list[torch.Tensor] = []
                    conf_chunks: list[torch.Tensor] = []
                    cr_chunks: list[torch.Tensor] = []
                    for c0 in range(0, tot_f, 256):
                        uc = u_all[c0 : c0 + 256]
                        zc = z_all[c0 : c0 + 256]
                        lg_v, nh_v = self.wm.rollout_step(bx4[uc], be4[uc], bm4[uc], zc)
                        cl_v = self.wm.critic(bx4[uc], nh_v, by4[uc], be4[uc], bm4[uc])
                        p_max = lg_v.softmax(dim=-1).max(dim=-1).values
                        m4_c = bm4[uc].bool().unsqueeze(-1).float()
                        conf_v = (p_max * m4_c).sum(dim=(-3, -2, -1)) / (m4_c.sum(dim=(-3, -2, -1)).clamp(min=1.0) * float(NUM_ATTRS))
                        nh_chunks.append(nh_v)
                        conf_chunks.append(conf_v)
                        cr_chunks.append(cl_v)
                    nh_all = torch.cat(nh_chunks, dim=0)
                    conf_all = torch.cat(conf_chunks, dim=0)
                    cr_all = torch.cat(cr_chunks, dim=0)

                    # Keep up to 48 distinct non-noop `(z_rc1, G_1)` per episode: union(top-24 zero-harm, top-12 mild-harm, top-12 critic)
                    for u_i, ep_i in enumerate(s4_eps):
                        u_idx = (u_all == u_i).nonzero(as_tuple=True)[0]
                        if len(u_idx) == 0:
                            continue
                        m4 = sm[ep_i].bool().unsqueeze(-1)
                        sx_m = torch.where(m4, sx[ep_i], torch.zeros_like(sx[ep_i]))
                        sy_m = torch.where(m4, sy[ep_i], torch.zeros_like(sy[ep_i]))
                        nh_u = nh_all[u_idx]
                        nh_um = torch.where(m4.unsqueeze(0), nh_u, torch.zeros_like(nh_u))
                        non_noop = (nh_um != sx_m.unsqueeze(0)).any(dim=(-3, -2, -1))
                        keep_rows = u_idx[non_noop]
                        if len(keep_rows) == 0:
                            continue
                        nh_km = nh_um[non_noop]
                        conf_k = conf_all[keep_rows]
                        cr_k = cr_all[keep_rows]
                        rem_v = ((nh_km != sy_m.unsqueeze(0)) & m4.unsqueeze(0)).sum(dim=(-3, -2, -1)).float()
                        harm_v = (((sx_m == sy_m) & m4).unsqueeze(0) & (nh_km != sy_m.unsqueeze(0))).sum(dim=(-3, -2, -1)).float()
                        zh_v = -rem_v - 2.0 * harm_v + 1e-3 * conf_k
                        mh_v = -rem_v - 0.5 * harm_v + 1e-3 * conf_k

                        seen_cand: set[bytes] = set()
                        kept_u = 0
                        for score_vec, limit_k in ((zh_v, 24), (mh_v, 12), (cr_k, 12)):
                            added_this = 0
                            for pos_r in torch.argsort(score_vec, descending=True).tolist():
                                idx_row = int(keep_rows[pos_r].item())
                                nxt_p = nh_all[idx_row]
                                kb = nh_km[pos_r].cpu().numpy().tobytes()
                                if kb in seen_cand:
                                    continue
                                seen_cand.add(kb)
                                g1_states.append(nxt_p)
                                g1_edges.append(se[ep_i])
                                g1_masks.append(sm[ep_i])
                                g1_meta.append((ep_i, z_all[idx_row], int(harm_v[pos_r].item())))
                                added_this += 1
                                kept_u += 1
                                if added_this >= limit_k or kept_u >= 48:
                                    break
                            if kept_u >= 48:
                                break

                if g1_states:
                    g3_grid = self._rollout_macro_batch(
                        torch.stack(g1_states, dim=0),
                        torch.stack(g1_edges, dim=0),
                        torch.stack(g1_masks, dim=0),
                        macro_pool,
                        max_chunk_graphs=1024,
                    )  # (S4, M_mac, K, N, 4)

                    ep_rows4: dict[int, list[int]] = {}
                    for r4, (ep_i, _z4, _h4) in enumerate(g1_meta):
                        ep_rows4.setdefault(ep_i, []).append(r4)

                    c3_ep: list[int] = []
                    c3_seqs: list[list[torch.Tensor]] = []
                    c3_boards: list[torch.Tensor] = []
                    c3_nda: list[int] = []
                    c3_sattr: list[int] = []
                    c3_rank_in_ep: list[int] = []
                    for ep_i in s4_eps:
                        m4 = sm[ep_i].bool().unsqueeze(-1)
                        sy_m = torch.where(m4, sy[ep_i], torch.zeros_like(sy[ep_i]))
                        cands3: list[tuple[tuple[int, int, int, int], list[torch.Tensor], torch.Tensor, int, int]] = []
                        hit3 = False
                        for r4 in ep_rows4.get(ep_i, []):
                            z_rc1 = g1_meta[r4][1]
                            harm_g1 = g1_meta[r4][2]
                            prev_m = torch.where(m4, g1_states[r4], torch.zeros_like(g1_states[r4]))
                            for mi in range(M_mac):
                                st3 = g3_grid[r4, mi]
                                st3_m = torch.where(m4, st3, torch.zeros_like(st3))
                                seq3 = [z_rc1] + macro_pool[mi]
                                if torch.equal(st3_m, sy_m):
                                    _maybe_update(ep_i, seq3, 0.0, 1.0)
                                    halted[ep_i] = True
                                    hit3 = True
                                    break
                                if not torch.equal(st3_m, prev_m):
                                    attr_diffs = ((st3_m != sy_m) & m4).sum(dim=(0, 1))
                                    n_da = int((attr_diffs > 0).sum().item())
                                    rem3 = int(attr_diffs.sum().item())
                                    dom_attr = int(attr_diffs.argmax().item()) if n_da > 0 else -1
                                    minor_diff = rem3 - int(attr_diffs[dom_attr].item()) if dom_attr >= 0 else rem3
                                    close_tier = 0 if n_da == 1 else (1 if (n_da == 2 and minor_diff <= 2) else 2)
                                    s_attr = dom_attr if close_tier <= 1 else -1
                                    cands3.append(((close_tier, n_da, harm_g1, rem3), seq3, st3, close_tier, s_attr))
                            if hit3:
                                break
                        if hit3:
                            continue
                        cands3.sort(key=lambda x: x[0])
                        seen3: set[bytes] = set()
                        cnt3 = 0
                        for _key3, seq3, st3, close_tier, s_attr in cands3:
                            kb = torch.where(m4, st3, torch.zeros_like(st3)).cpu().numpy().tobytes()
                            if kb not in seen3:
                                seen3.add(kb)
                                c3_ep.append(ep_i)
                                c3_seqs.append(seq3)
                                c3_boards.append(st3)
                                c3_nda.append(close_tier)
                                c3_sattr.append(s_attr)
                                c3_rank_in_ep.append(cnt3)
                                cnt3 += 1
                                if cnt3 >= 12:
                                    break

                    s4_c2_ep_boards: list[tuple[int, torch.Tensor]] = []
                    if c3_boards:
                        top4_idx = [j for j, r_ep in enumerate(c3_rank_in_ep) if r_ep < 4]
                        if top4_idx:
                            c3_t = torch.tensor([c3_ep[j] for j in top4_idx], dtype=torch.long, device=dev)
                            z_fin, e_fin, a_fin = self._solve_one_step_chunked(
                                torch.stack([c3_boards[j] for j in top4_idx], dim=0), sy[c3_t], se[c3_t], sm[c3_t]
                            )
                            for k_j, j in enumerate(top4_idx):
                                ep_i = c3_ep[j]
                                if bool(halted[ep_i].item()):
                                    continue
                                av = float(a_fin[k_j].item())
                                ev = float(e_fin[k_j].item())
                                cand_seq = c3_seqs[j] + [z_fin[k_j]]
                                _maybe_update(ep_i, cand_seq, ev, av)
                                if av > 0.999 and ev < 0.08:
                                    halted[ep_i] = True

                        # Exact procedural C_bank x A_bank[dom_attr] closing across up to 12 `close_tier <= 1` boards per episode
                        if has_proc:
                            c_bank = self.wm.proc_c_bank.to(dev)
                            a_bank = self.wm.proc_a_bank.to(dev)
                            a_dom = self.wm.proc_a_dom.to(dev)
                            n_cb = int(c_bank.shape[0])
                            s4_close_b: list[torch.Tensor] = []
                            s4_close_e: list[torch.Tensor] = []
                            s4_close_m: list[torch.Tensor] = []
                            s4_close_z: list[torch.Tensor] = []
                            s4_close_meta: list[tuple[int, list[torch.Tensor], int, torch.Tensor]] = []
                            per_ep_cnt: dict[int, int] = {}
                            for j, ep_i in enumerate(c3_ep):
                                if bool(halted[ep_i].item()) or c3_nda[j] > 1:
                                    continue
                                if per_ep_cnt.get(ep_i, 0) >= 12:
                                    continue
                                per_ep_cnt[ep_i] = per_ep_cnt.get(ep_i, 0) + 1
                                s_a = c3_sattr[j]
                                a_ids = [ka for ka in range(len(a_bank)) if int(a_dom[ka].item()) == s_a]
                                if not a_ids:
                                    a_ids = list(range(len(a_bank)))
                                z_c2 = torch.cat(
                                    [
                                        c_bank.unsqueeze(1).expand(n_cb, len(a_ids), half_d),
                                        a_bank[a_ids].unsqueeze(0).expand(n_cb, len(a_ids), half_d),
                                    ],
                                    dim=-1,
                                ).reshape(-1, D_m)
                                nc2 = int(z_c2.shape[0])
                                s4_close_b.append(c3_boards[j].unsqueeze(0).expand(nc2, K, N, NUM_ATTRS))
                                s4_close_e.append(se[ep_i].unsqueeze(0).expand(nc2, K, N, N))
                                s4_close_m.append(sm[ep_i].unsqueeze(0).expand(nc2, K, N))
                                s4_close_z.append(z_c2)
                                for k2 in range(nc2):
                                    s4_close_meta.append((ep_i, c3_seqs[j] + [z_c2[k2]], c3_nda[j], c3_boards[j]))

                            if s4_close_b:
                                cb_x = torch.cat(s4_close_b, dim=0)
                                cb_e = torch.cat(s4_close_e, dim=0)
                                cb_m = torch.cat(s4_close_m, dim=0)
                                cb_z = torch.cat(s4_close_z, dim=0)
                                cb_ep_t = torch.tensor([m[0] for m in s4_close_meta], dtype=torch.long, device=dev)
                                best_hit_c2: dict[int, tuple[int, float, list[torch.Tensor], torch.Tensor]] = {}
                                best_soft: dict[int, tuple[float, int, list[torch.Tensor]]] = {}
                                for c0 in range(0, int(cb_x.shape[0]), 256):
                                    c1 = min(int(cb_x.shape[0]), c0 + 256)
                                    lg_c2, nh_c2 = self.wm.rollout_step(cb_x[c0:c1], cb_e[c0:c1], cb_m[c0:c1], cb_z[c0:c1])
                                    sy_c2 = sy[cb_ep_t[c0:c1]]
                                    m4_c2 = cb_m[c0:c1].bool().unsqueeze(-1)
                                    hits_c2 = (((nh_c2 == sy_c2) | (~m4_c2)).all(dim=(-3, -2, -1)))
                                    for h_rel in hits_c2.nonzero(as_tuple=True)[0].tolist():
                                        ep_h, full_h, ct_h, brd_h = s4_close_meta[c0 + h_rel]
                                        err_ce = float(
                                            _weighted_support_ce(
                                                lg_c2[h_rel : h_rel + 1],
                                                sy_c2[h_rel : h_rel + 1],
                                                cb_x[c0 + h_rel : c0 + h_rel + 1],
                                                cb_m[c0 + h_rel : c0 + h_rel + 1],
                                            )[0].item()
                                        )
                                        prev_h = best_hit_c2.get(ep_h)
                                        if prev_h is None or (ct_h, err_ce) < (prev_h[0], prev_h[1]):
                                            best_hit_c2[ep_h] = (ct_h, err_ce, full_h, brd_h)
                                    # Also track near-exact procedural matches (>= 0.75 board acc) on unhalted episodes
                                    b_acc = (((nh_c2 == sy_c2) | (~m4_c2)).all(dim=(-2, -1))).float().mean(dim=-1)
                                    diff_c = ((nh_c2 != sy_c2) & m4_c2).sum(dim=(-3, -2, -1))
                                    for s_rel in (b_acc >= 0.75).nonzero(as_tuple=True)[0].tolist():
                                        ep_s, full_s, _ct_s, _brd_s = s4_close_meta[c0 + s_rel]
                                        if bool(halted[ep_s].item()) or ep_s in best_hit_c2:
                                            continue
                                        sa = float(b_acc[s_rel].item())
                                        dc = int(diff_c[s_rel].item())
                                        prev_s = best_soft.get(ep_s)
                                        if prev_s is None or (sa, -dc) > (prev_s[0], prev_s[1]):
                                            best_soft[ep_s] = (sa, -dc, full_s)
                                for ep_h, (_ct_h, err_ce, full_h, brd_h) in best_hit_c2.items():
                                    if not bool(halted[ep_h].item()):
                                        _maybe_update(ep_h, full_h, err_ce, 1.0)
                                        halted[ep_h] = True
                                        s4_c2_ep_boards.append((ep_h, brd_h))
                                for ep_s, (sa, neg_dc, full_s) in best_soft.items():
                                    if not bool(halted[ep_s].item()) and float(best_acc[ep_s].item()) < 0.999:
                                        _maybe_update(ep_s, full_s, 0.05 * float(-neg_dc), sa)

                # Safe System-2 Intermediate Re-induction on newly solved Stage 4 Step 0 (`rc1`) and Step 3 (`rc2`)
                s4_solved_eps = [ep_i for ep_i in s4_eps if bool(halted[ep_i].item()) and len(best_progs[ep_i]) >= 4]
                if s4_solved_eps:
                    s4_t = torch.tensor(s4_solved_eps, dtype=torch.long, device=dev)
                    z_s4_0 = torch.stack([best_progs[ep_i][0].to(dev) for ep_i in s4_solved_eps], dim=0)
                    _, g1_win = self.wm.rollout_step(sx[s4_t], se[s4_t], sm[s4_t], z_s4_0)
                    z_ref, _er, ar = self._solve_one_step_chunked(sx[s4_t], g1_win, se[s4_t], sm[s4_t])
                    for k_r, ep_i in enumerate(s4_solved_eps):
                        if float(ar[k_r].item()) > 0.999:
                            best_progs[ep_i][0] = z_ref[k_r]
                if has_proc and c3_boards and s4_c2_ep_boards:
                    ep3_l = [ep_h for ep_h, _ in s4_c2_ep_boards if len(best_progs[ep_h]) >= 4]
                    if ep3_l:
                        brd3_l = [b for ep_h, b in s4_c2_ep_boards if len(best_progs[ep_h]) >= 4]
                        ep3_t = torch.tensor(ep3_l, dtype=torch.long, device=dev)
                        z_ref3, e_ref3, a_ref3 = self._solve_one_step_chunked(
                            torch.stack(brd3_l, dim=0), sy[ep3_t], se[ep3_t], sm[ep3_t]
                        )
                        for k3, ep_h in enumerate(ep3_l):
                            if float(a_ref3[k3].item()) > 0.999 and float(e_ref3[k3].item()) < 0.05:
                                best_progs[ep_h][3] = z_ref3[k3]

            # Stage 3 Round 2 & 3 (top-3..8 macros) only for episodes still unsolved after Stage 4
            _run_stage3_round(slice(2, 4))
            _run_stage3_round(slice(4, 8))

            # Batched Query Rollout across all episodes
            cur_q = qx.clone()
            max_L = max((len(p) for p in best_progs), default=0)
            for t in range(max_L):
                run_idx = [i for i, p in enumerate(best_progs) if t < len(p)]
                if not run_idx:
                    break
                ri = torch.tensor(run_idx, dtype=torch.long, device=dev)
                z_t = torch.stack([best_progs[i][t].to(dev) for i in run_idx], dim=0)
                _, cur_nxt = self.wm.rollout_step(cur_q[ri], qe[ri], qm[ri], z_t)
                cur_q[ri] = cur_nxt

        return {
            "query_pred": cur_q,
            "best_err": best_err,
            "best_sup_acc": best_acc,
            "programs": best_progs,
            "wp_calls": ctr.calls,
            "wp_graphs": ctr.graphs,
        }


class AbstractedCompoundSolver:
    """Wraps Phase 5A `CompoundLogicReasoner` with promoted `AutoPredicate` literals for Depth-3/4 & K=3."""

    def __init__(
        self,
        reasoner: CompoundLogicReasoner,
        retriever: AbstractionRetriever | None = None,
    ) -> None:
        self.reasoner = reasoner
        self.pm = reasoner.pm
        self.retriever = retriever

    @torch.no_grad()
    def solve(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        lib: SpontaneousAbstractionLibrary | None = None,
        use_abstraction: bool = True,
        tau_contra: float = 0.125,
    ) -> dict[str, torch.Tensor | int | list]:
        if not use_abstraction or lib is None or not lib.predicates:
            with _WPCallCounter(self.pm.world_predictor) as ctr:
                res = self.reasoner.solve(
                    sx, sy, se, sm, qx, qe, qm,
                    max_lits=3, tau_contra=tau_contra, use_proc_mem=True,
                )
            return {**res, "wp_calls": ctr.calls}

        B, K, N, _ = sx.shape
        dev = sx.device
        wp = self.pm.world_predictor
        preds_lib = lib.predicates

        with _WPCallCounter(wp) as ctr:
            props = self.reasoner.propose(sx, sy, se, sm)
            if self.retriever is not None:
                self.retriever.eval()
                ep_info = self.retriever.encode_episode(sx, sy, se, sm)
                pf = torch.stack([p.probe_feat for p in preds_lib], dim=0).to(dev)
                pz = torch.stack([p.z_summary for p in preds_lib], dim=0).to(dev)
                p_scores = self.retriever.score_predicates(ep_info["q_ep"], pf, pz)
            else:
                p_scores = torch.zeros((B, len(preds_lib)), device=dev)

            q_out_list: list[torch.Tensor] = []
            errs_out: list[float] = []
            accs_out: list[float] = []
            exprs_out: list[dict] = []

            for i in range(B):
                sx_i, sy_i, se_i, sm_i = sx[i], sy[i], se[i], sm[i]
                q_f_sup = encode_phi_q(wp, sx_i, se_i, sm_i.bool())
                p_rank = p_scores[i]

                # 1. Top-3 candidate action vectors
                za_cands = [props["z_a_pred"][i]]
                if self.reasoner.proc_a_bank.shape[0] > 0:
                    for j in range(self.reasoner.proc_a_bank.shape[0]):
                        za_cands.append(self.reasoner.proc_a_bank[j])
                za_stack = torch.stack(za_cands, dim=0)
                C_a = za_stack.shape[0]
                p_act_all = eval_action_probs(
                    wp,
                    sx_i.unsqueeze(0).expand(C_a, K, N, NUM_ATTRS).reshape(C_a * K, N, NUM_ATTRS),
                    se_i.unsqueeze(0).expand(C_a, K, N, N).reshape(C_a * K, N, N),
                    sm_i.unsqueeze(0).expand(C_a, K, N).reshape(C_a * K, N),
                    za_stack.unsqueeze(1).expand(C_a, K, 64).reshape(C_a * K, 64),
                ).view(C_a, K, N, NUM_ATTRS, ATTR_CARD)
                chg_mask = (sx_i != sy_i).any(dim=-1) & sm_i
                log_p = torch.log(p_act_all.clamp(min=1e-7))
                nll = -log_p.gather(-1, sy_i.unsqueeze(0).unsqueeze(-1).long().clamp(0, ATTR_CARD - 1)).squeeze(-1).sum(dim=-1)
                denom = chg_mask.float().sum().clamp(min=1.0)
                a_ces = (nll * chg_mask.float().unsqueeze(0)).sum(dim=(1, 2)) / denom
                pred_act_all = torch.where(sm_i.bool().unsqueeze(0).unsqueeze(-1), p_act_all.argmax(dim=-1), torch.zeros_like(sx_i).unsqueeze(0))
                seen_act: set[bytes] = set()
                top_a_idx: list[int] = []
                for ai in torch.argsort(a_ces).tolist():
                    key = pred_act_all[ai].detach().cpu().numpy().tobytes()
                    if key not in seen_act:
                        seen_act.add(key)
                        top_a_idx.append(ai)
                        if len(top_a_idx) >= 3:
                            break

                # 2. Build bitpacked literal library: AutoPredicates (neg=0,1) + Base Atomic (proc_c_bank, neg=0,1)
                lit_dicts: list[dict] = []
                lit_masks_list: list[torch.Tensor] = []
                lit_is_auto: list[bool] = []
                lit_priors: list[float] = []

                for pid_idx, ap in enumerate(preds_lib):
                    m_base = (eval_tree_cond_expr_mask(wp, q_f_sup, se_i, sm_i.bool(), ap.expr) >= 0.5) & sm_i.bool()
                    pr_v = float(torch.sigmoid(p_rank[pid_idx]).item())
                    for nv in (0, 1):
                        m_v = (sm_i.bool() & (~m_base)) if nv else m_base
                        lit_dicts.append({"sub_expr": ap.expr, "neg": nv, "rel_mode": REL_SELF})
                        lit_masks_list.append(m_v.reshape(-1))
                        lit_is_auto.append(True)
                        lit_priors.append(1.5 + pr_v - 0.15 * nv)

                c_bank = self.reasoner.proc_c_bank
                if c_bank.shape[0] > 0:
                    m_atom = (eval_atomic_cond_mask_from_qf(wp, q_f_sup, sm_i.bool(), c_bank.unsqueeze(0).expand(K, -1, -1)) >= 0.5) & sm_i.bool().unsqueeze(1)
                    # Shape (K, C_b, N) -> (C_b, K*N)
                    m_atom_k = m_atom.permute(1, 0, 2).reshape(c_bank.shape[0], K * N)
                    for ci in range(c_bank.shape[0]):
                        mb = m_atom_k[ci]
                        for nv in (0, 1):
                            mv = ((~mb) & sm_i.bool().reshape(-1)) if nv else mb
                            lit_dicts.append({"z_c": c_bank[ci].detach().clone(), "neg": nv, "rel_mode": REL_SELF})
                            lit_masks_list.append(mv)
                            lit_is_auto.append(False)
                            lit_priors.append(0.3 - 0.1 * nv)

                # Deduplicate bitmasks by exact bytes keeping higher priority entry (so AutoPredicate keeps its slot)
                ord_l = sorted(range(len(lit_dicts)), key=lambda u: -lit_priors[u])
                seen_bytes: set[bytes] = set()
                mask_lits: list[torch.Tensor] = []
                dedup_dicts: list[dict] = []
                dedup_auto: list[bool] = []
                dedup_pri: list[float] = []
                for idx_l in ord_l:
                    ml = lit_masks_list[idx_l].bool()
                    bkey = ml.detach().cpu().numpy().tobytes()
                    if bkey not in seen_bytes:
                        seen_bytes.add(bkey)
                        mask_lits.append(ml)
                        dedup_dicts.append(lit_dicts[idx_l])
                        dedup_auto.append(lit_is_auto[idx_l])
                        dedup_pri.append(lit_priors[idx_l])

                M_b = torch.stack(mask_lits, dim=0).to(dev)  # (C_lit, K*N) bool
                C_lit = M_b.shape[0]
                pri_t = torch.tensor(dedup_pri, dtype=torch.float32, device=dev)
                is_auto_t = torch.tensor(dedup_auto, dtype=torch.bool, device=dev)
                sm_flat = sm_i.bool().reshape(-1)
                sy_eq_sx = (sy_i == sx_i).all(dim=-1).reshape(-1)
                tri_keep = torch.triu(torch.ones((C_lit, C_lit), dtype=torch.bool, device=dev), diagonal=1)

                best_expr: dict = {"z_a": za_stack[top_a_idx[0]].detach().clone(), "lits": [dedup_dicts[0]], "ops": []}
                best_acc, best_err = -1.0, 1e9

                for ai in top_a_idx:
                    p_act = p_act_all[ai]
                    z_a = za_stack[ai]
                    act_pred = pred_act_all[ai]
                    unchanged_tgt = (act_pred == sx_i).all(dim=-1).reshape(-1)
                    exact_tgt = (act_pred == sy_i).all(dim=-1).reshape(-1)
                    pos_mask = sm_flat & (~sy_eq_sx) & exact_tgt
                    neg_mask = sm_flat & sy_eq_sx & (~unchanged_tgt)

                    # Tier 1: Depth-1 over AutoPredicates + Atomic literals (exact mm1==0, fallback mm1<=1)
                    mm1 = (pos_mask.unsqueeze(0) & (~M_b)).sum(dim=-1) + (neg_mask.unsqueeze(0) & M_b).sum(dim=-1)
                    if bool((mm1 == 0).any().item()):
                        h1_mask = mm1 == 0
                    else:
                        h1_mask = mm1 <= 1
                    h1_idx = h1_mask.nonzero(as_tuple=True)[0].tolist()
                    if h1_idx:
                        h1_idx.sort(key=lambda u: (int(mm1[u].item()), -(float(pri_t[u].item()) + 0.5 * float(is_auto_t[u].item()))))
                        for idx1 in h1_idx[:4]:
                            expr_c = {"z_a": z_a.detach().clone(), "lits": [dedup_dicts[idx1]], "ops": []}
                            cm_s = eval_tree_cond_expr_mask(wp, q_f_sup, se_i, sm_i.bool(), expr_c)
                            lg_s = blend_mask_and_action(sx_i, cm_s, p_act)
                            acc_s = float(graph_exact_accuracy(predict_graph_from_logits(lg_s, sm_i), sy_i, sm_i).mean().item())
                            err_s = float(_weighted_support_ce(lg_s.unsqueeze(0), sy_i.unsqueeze(0), sx_i.unsqueeze(0), sm_i.unsqueeze(0))[0].item())
                            if (acc_s * 1e4 - err_s) > (best_acc * 1e4 - best_err):
                                best_acc, best_err, best_expr = acc_s, err_s, expr_c
                            if best_acc > 0.999 and best_err < 0.05:
                                break
                    if best_acc > 0.999 and best_err < 0.05:
                        break

                    # Tier 2: Depth-2 combinations over `{AutoPredicates ∪ Atomic}` (exact mm2==0, fallback mm2<=2)
                    d2_cands: list[tuple[int, float, dict]] = []
                    pos_3d = pos_mask.view(1, 1, -1)
                    neg_3d = neg_mask.view(1, 1, -1)
                    m_left = M_b.unsqueeze(1)
                    m_right = M_b.unsqueeze(0)
                    for op_id, comb in (
                        (OP_AND, m_left & m_right),
                        (OP_OR, m_left | m_right),
                        (OP_XOR, m_left ^ m_right),
                    ):
                        mm2 = ((~comb) & pos_3d).sum(dim=-1) + (comb & neg_3d).sum(dim=-1)
                        mm2 = mm2.masked_fill(~tri_keep, 999)
                        if bool((mm2 == 0).any().item()):
                            ok_m = mm2 == 0
                        else:
                            ok_m = mm2 <= 2
                        ii, jj = ok_m.nonzero(as_tuple=True)
                        if len(ii) == 0:
                            continue
                        sc = (
                            -10.0 * mm2[ii, jj].float()
                            + pri_t[ii]
                            + pri_t[jj]
                            + 0.5 * (is_auto_t[ii].float() + is_auto_t[jj].float())
                            - (0.05 if op_id == OP_XOR else 0.0)
                        )
                        for tk in torch.argsort(sc, descending=True)[:4].tolist():
                            i1, i2 = int(ii[tk].item()), int(jj[tk].item())
                            d2_cands.append((
                                int(mm2[i1, i2].item()),
                                float(sc[tk].item()),
                                {"z_a": z_a.detach().clone(), "lits": [dedup_dicts[i1], dedup_dicts[i2]], "ops": [op_id]},
                            ))
                    d2_cands.sort(key=lambda x: (x[0], -x[1]))
                    for _mm_v, _sc, expr_c in d2_cands[:8]:
                        cm_s = eval_tree_cond_expr_mask(wp, q_f_sup, se_i, sm_i.bool(), expr_c)
                        lg_s = blend_mask_and_action(sx_i, cm_s, p_act)
                        acc_s = float(graph_exact_accuracy(predict_graph_from_logits(lg_s, sm_i), sy_i, sm_i).mean().item())
                        err_s = float(_weighted_support_ce(lg_s.unsqueeze(0), sy_i.unsqueeze(0), sx_i.unsqueeze(0), sm_i.unsqueeze(0))[0].item())
                        if (acc_s * 1e4 - err_s) > (best_acc * 1e4 - best_err):
                            best_acc, best_err, best_expr = acc_s, err_s, expr_c
                        if best_acc > 0.999 and best_err < 0.05:
                            break
                    if best_acc > 0.999 and best_err < 0.05:
                        break

                # Fallback to frozen Phase 5A solver if AutoPredicate Tier 1..2 did not find exact support match
                if best_acc < 0.999:
                    fb = self.reasoner.solve(
                        sx_i.unsqueeze(0), sy_i.unsqueeze(0), se_i.unsqueeze(0), sm_i.unsqueeze(0),
                        qx[i : i + 1], qe[i : i + 1], qm[i : i + 1], max_lits=3, tau_contra=tau_contra, use_proc_mem=True,
                    )
                    fb_acc = float(fb["best_sup_acc"][0].item())
                    fb_err = float(fb["best_err"][0].item())
                    if (fb_acc * 1e4 - fb_err) > (best_acc * 1e4 - best_err):
                        best_acc, best_err = fb_acc, fb_err
                        best_expr = fb["best_exprs"][0]  # type: ignore[index]
                        q_out_list.append(fb["query_pred"][0])  # type: ignore[arg-type]
                        errs_out.append(best_err)
                        accs_out.append(best_acc)
                        exprs_out.append(best_expr)
                        continue

                # Execute best_expr on query board
                q_f_q = encode_phi_q(wp, qx[i : i + 1], qe[i : i + 1], qm[i : i + 1].bool())
                p_act_q = eval_action_probs(wp, qx[i : i + 1], qe[i : i + 1], qm[i : i + 1].bool(), best_expr["z_a"].to(dev).unsqueeze(0))
                cm_q = eval_tree_cond_expr_mask(wp, q_f_q, qe[i : i + 1], qm[i : i + 1].bool(), best_expr)
                lg_q = blend_mask_and_action(qx[i : i + 1], cm_q, p_act_q)
                q_out_list.append(predict_graph_from_logits(lg_q, qm[i : i + 1])[0])
                errs_out.append(best_err)
                accs_out.append(best_acc)
                exprs_out.append(best_expr)

        return {
            "query_pred": torch.stack(q_out_list, dim=0),
            "best_err": torch.tensor(errs_out, dtype=torch.float32, device=dev),
            "best_sup_acc": torch.tensor(accs_out, dtype=torch.float32, device=dev),
            "best_exprs": exprs_out,
            "wp_calls": ctr.calls,
        }
