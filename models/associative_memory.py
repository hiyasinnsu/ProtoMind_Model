"""Phase 9 (Task 9-2): n-Dimensional Associative Memory Space, O(N) Causal Spreading Activation, & System-2 Verifier.

Architecture:
- `MemoryCoordEncoder`: factorizes `(sx, sy, se, sm)` transitions via `GraphPairDiffEncoder` into
  3 normalized subspaces in `R^96 = R^32 (e_pre) (+) R^32 (e_delta) (+) R^32 (e_struct)`.
- `AssociativeMemorySpace`: stores executable `Hypothesis` entries populated PURELY from examples
  via `VersionSpaceEngine` (zero `rule_id`, zero exact name match), supports dynamic online OOD
  insertion without retraining, builds an unsupervised `O(N)` behavioral causal graph `W_chain`
  alongside `W_sim` and Hebbian `W_hebb`, runs bidirectional spreading activation, and verifies
  candidates with exact System-2 rollouts (rejecting absent/contradictory queries as `NO_MATCH`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.compound_logic import OP_AND, OP_OR, OP_SINGLE, OP_XOR, REL_SELF
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, MIN_ENTITIES, NUM_ATTRS, sample_random_graph
from models.abstraction_library import eval_tree_cond_expr_mask
from models.algo_planner import _weighted_cell_ce
from models.algo_program import eval_board_guard_neural
from models.compound_cond import blend_mask_and_action, encode_phi_q, eval_action_probs, eval_atomic_cond_mask_from_qf
from models.graph_common import GraphPairDiffEncoder, predict_graph_from_logits
from models.version_space import Hypothesis, VersionSpaceEngine


def _build_canonical_probes(seed: int = 9091, n_boards: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs, es, ms = [], [], []
    for _ in range(n_boards):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
        xs.append(g.nodes)
        es.append(g.edges)
        ms.append(g.node_mask)
    return (
        torch.from_numpy(np.stack(xs)).long(),
        torch.from_numpy(np.stack(es)).long(),
        torch.from_numpy(np.stack(ms)).bool(),
    )


class MemoryCoordEncoder(nn.Module):
    """Maps graph `(sx, sy, se, sm)` transitions to factorized `R^96` coordinates `[e_pre | e_delta | e_struct]`."""

    def __init__(self, d_model: int = 128, d_sub: int = 32, n_heads: int = 4, d_ff: int = 256, n_layers: int = 2) -> None:
        super().__init__()
        self.d_sub = d_sub
        self.d_coord = 3 * d_sub
        self.pair_enc = GraphPairDiffEncoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=n_layers,
            edge_rank=32,
            use_edge_val=True,
            sum_agg="deg_post",
        )
        self.proj_pre = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.proj_delta = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.proj_struct = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))

    def forward(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Accepts `(B, K, N, 4)` (or `(B, N, 4)`) -> normalized subspaces `(B, 32)` & `coord (B, 96)`."""
        has_k = sx.ndim == 4
        if has_k:
            B, K, N, C = sx.shape
            sxf, syf = sx.reshape(B * K, N, C), sy.reshape(B * K, N, C)
            sef, smf = se.reshape(B * K, N, N), sm.reshape(B * K, N)
            tok, summ = self.pair_enc(sxf, syf, sef, smf)
            chg = ((sxf != syf).any(dim=-1) & smf.bool()).float().unsqueeze(-1)
            h_chg = (tok * chg).sum(dim=1) / chg.sum(dim=1).clamp(min=1.0)
            ep_h = torch.cat([h_chg.view(B, K, -1).mean(dim=1), summ.view(B, K, -1).mean(dim=1)], dim=-1)
        else:
            tok, summ = self.pair_enc(sx, sy, se, sm)
            chg = ((sx != sy).any(dim=-1) & sm.bool()).float().unsqueeze(-1)
            h_chg = (tok * chg).sum(dim=1) / chg.sum(dim=1).clamp(min=1.0)
            ep_h = torch.cat([h_chg, summ], dim=-1)

        e_pre = F.normalize(self.proj_pre(ep_h), dim=-1)
        e_delta = F.normalize(self.proj_delta(ep_h), dim=-1)
        e_struct = F.normalize(self.proj_struct(ep_h), dim=-1)
        coord = torch.cat([e_pre, e_delta, e_struct], dim=-1) / math.sqrt(3.0)
        return {
            "ep_h": ep_h,
            "e_pre": e_pre,
            "e_delta": e_delta,
            "e_struct": e_struct,
            "coord": coord,
        }


@dataclass
class MemoryEntry:
    """Single episodic/procedural concept stored at its learned `R^96` coordinates."""

    mem_id: int
    kind: Literal["atomic", "compound", "if_branch"]
    name: str
    hypothesis: Hypothesis
    coord: torch.Tensor      # (96,) CPU
    e_pre: torch.Tensor      # (32,) CPU
    e_delta: torch.Tensor    # (32,) CPU
    e_struct: torch.Tensor   # (32,) CPU
    origin: Literal["base", "dynamic"] = "base"


class AssociativeMemorySpace:
    """Persistent n-dim coordinate memory with unsupervised causal graph & System-2 verifier."""

    def __init__(
        self,
        vs_engine: VersionSpaceEngine,
        coord_encoder: MemoryCoordEncoder,
        probe_seed: int = 9091,
    ) -> None:
        self.vs = vs_engine
        self.dev = vs_engine.dev
        self.enc = coord_encoder.to(self.dev).eval()
        px, pe, pm = _build_canonical_probes(seed=probe_seed, n_boards=16)
        self.probe_x = px.to(self.dev)
        self.probe_e = pe.to(self.dev)
        self.probe_m = pm.to(self.dev)

        self.entries: list[MemoryEntry] = []
        self._M_coord: torch.Tensor | None = None
        self._M_pre: torch.Tensor | None = None
        self._M_delta: torch.Tensor | None = None
        self._M_struct: torch.Tensor | None = None
        self.W_sim: torch.Tensor | None = None
        self.W_chain: torch.Tensor | None = None
        self._w_chain_raw: torch.Tensor | None = None
        self._w_fwd: torch.Tensor | None = None
        self._w_bwd: torch.Tensor | None = None
        self.W_hebb: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def find_by_name(self, name: str) -> int | None:
        """Exact string lookup helper (strictly unused during associative retrieval; exposed for zero-match tests)."""
        for e in self.entries:
            if e.name == name:
                return e.mem_id
        return None

    @torch.no_grad()
    def encode_examples(self, sx: torch.Tensor, sy: torch.Tensor, se: torch.Tensor, sm: torch.Tensor) -> dict[str, torch.Tensor]:
        if sx.ndim == 3:
            sx, sy, se, sm = sx.unsqueeze(0), sy.unsqueeze(0), se.unsqueeze(0), sm.unsqueeze(0)
        return self.enc(sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev))

    @torch.no_grad()
    def _hypothesis_to_coords(self, hyp: Hypothesis) -> dict[str, torch.Tensor]:
        py = self.vs.rollout_hypotheses([hyp], self.probe_x, self.probe_e, self.probe_m)[0]  # (P, N, 4)
        out = self.enc(
            self.probe_x.unsqueeze(0),
            py.unsqueeze(0),
            self.probe_e.unsqueeze(0),
            self.probe_m.unsqueeze(0),
        )
        return {k: v[0].detach().cpu() for k, v in out.items()}

    @torch.no_grad()
    def _fallback_ac_hyp(self, sx: torch.Tensor, sy: torch.Tensor, se: torch.Tensor, sm: torch.Tensor) -> Hypothesis:
        """Minimal-CE atomic/depth-2 compound fallback when `mm <= 1` filter is empty (zero `rule_id`)."""
        sx_d, sy_d, se_d, sm_d = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        K, N, _ = sx_d.shape
        qf = encode_phi_q(self.vs.wp, sx_d, se_d, sm_d)
        cm = eval_atomic_cond_mask_from_qf(self.vs.wp, qf, sm_d, self.vs.c_bank.unsqueeze(0).expand(K, -1, -1))
        chg_cells = (sx_d != sy_d) & sm_d.unsqueeze(-1)
        best_a, best_chg_mm = 0, 10**9
        act_probs = []
        for a_i in range(self.vs.M_a):
            pa = eval_action_probs(self.vs.wp, sx_d, se_d, sm_d, self.vs.a_bank[a_i : a_i + 1].expand(K, -1))
            act_probs.append(pa)
            c_mm = int(((pa.argmax(dim=-1) != sy_d) & chg_cells).sum().item())
            if c_mm < best_chg_mm:
                best_chg_mm = c_mm
                best_a = a_i
        pa = act_probs[best_a]
        best_ce, best_h = 1e9, None
        x_oh = F.one_hot(sx_d.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()

        # Check atomic c_bank first
        m_a = cm.unsqueeze(-1).unsqueeze(-1)
        p_a = ((1.0 - m_a) * x_oh.unsqueeze(1) + m_a * pa.unsqueeze(1)).clamp(min=1e-7)
        mm_a = ((p_a.argmax(dim=-1) != sy_d.unsqueeze(1)) & sm_d.unsqueeze(1).unsqueeze(-1)).sum(dim=(0, 2, 3))
        ce_a = _weighted_cell_ce(
            torch.log(p_a),
            sy_d.unsqueeze(1).expand(K, self.vs.M_c, N, NUM_ATTRS),
            sx_d.unsqueeze(1).expand(K, self.vs.M_c, N, NUM_ATTRS),
            sm_d.unsqueeze(1).expand(K, self.vs.M_c, N),
        ).mean(dim=0)
        ca_best = int(ce_a.argmin().item())
        best_atom_ce = float(ce_a[ca_best].item())
        occam_margin = 0.06
        best_comp_ce = best_atom_ce - occam_margin
        best_h = Hypothesis(
            kind="atomic", err=best_atom_ce, mm=int(mm_a[ca_best].item()), c_bank_idx=ca_best, a_bank_idx=best_a,
            z_c=self.vs.c_bank[ca_best].detach().cpu(), z_a=self.vs.a_bank[best_a].detach().cpu(),
            desc=f"fb_atom({ca_best},{best_a})",
        )

        idx_i, idx_j = torch.triu_indices(self.vs.M_c, self.vs.M_c, offset=1, device=self.dev)
        mi, mj = cm[:, idx_i, :], cm[:, idx_j, :]
        m_ij = mi * mj
        for op_id, n1, n2, mop in (
            (OP_AND, 0, 0, m_ij),
            (OP_AND, 0, 1, mi * (1.0 - mj)),
            (OP_AND, 1, 0, (1.0 - mi) * mj),
            (OP_OR, 0, 0, mi + mj - m_ij),
            (OP_XOR, 0, 0, mi + mj - 2.0 * m_ij),
        ):
            m_g = mop.unsqueeze(-1).unsqueeze(-1)
            p_g = ((1.0 - m_g) * x_oh.unsqueeze(1) + m_g * pa.unsqueeze(1)).clamp(min=1e-7)
            ce_p = _weighted_cell_ce(
                torch.log(p_g),
                sy_d.unsqueeze(1).expand_as(mop.unsqueeze(-1).expand(K, -1, N, NUM_ATTRS)),
                sx_d.unsqueeze(1).expand(K, mop.shape[1], N, NUM_ATTRS),
                sm_d.unsqueeze(1).expand(K, mop.shape[1], N),
            ).mean(dim=0)
            k_best = int(ce_p.argmin().item())
            ce_v = float(ce_p[k_best].item())
            if ce_v < best_comp_ce:
                best_comp_ce = ce_v
                ci, cj = int(idx_i[k_best].item()), int(idx_j[k_best].item())
                expr = {
                    "z_a": self.vs.a_bank[best_a].detach().cpu(),
                    "lits": [
                        {"z_c": self.vs.c_bank[ci].detach().cpu(), "neg": n1, "rel_mode": REL_SELF},
                        {"z_c": self.vs.c_bank[cj].detach().cpu(), "neg": n2, "rel_mode": REL_SELF},
                    ],
                    "ops": [op_id],
                }
                best_h = Hypothesis(kind="compound", err=ce_v, mm=2, a_bank_idx=best_a, z_a=expr["z_a"], cond_expr=expr, desc=f"fb_comp({ci},{cj})")
        assert best_h is not None
        return best_h

    @torch.no_grad()
    def _best_clean_atomic_if_any(self, sx: torch.Tensor, sy: torch.Tensor, se: torch.Tensor, sm: torch.Tensor) -> Hypothesis | None:
        """Check if a clean single atomic `(c_bank, a_bank)` rule fits `sx -> sy` (`mm <= 1, ce < 0.12`, Occam)."""
        sx_d, sy_d, se_d, sm_d = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        K, N, _ = sx_d.shape
        qf = encode_phi_q(self.vs.wp, sx_d, se_d, sm_d)
        cm = eval_atomic_cond_mask_from_qf(self.vs.wp, qf, sm_d, self.vs.c_bank.unsqueeze(0).expand(K, -1, -1))
        chg_cells = (sx_d != sy_d) & sm_d.unsqueeze(-1)
        best_a, best_chg_mm, best_pa = 0, 10**9, None
        for a_i in range(self.vs.M_a):
            pa = eval_action_probs(self.vs.wp, sx_d, se_d, sm_d, self.vs.a_bank[a_i : a_i + 1].expand(K, -1))
            c_mm = int(((pa.argmax(dim=-1) != sy_d) & chg_cells).sum().item())
            if c_mm < best_chg_mm:
                best_chg_mm, best_a, best_pa = c_mm, a_i, pa
        assert best_pa is not None
        x_oh = F.one_hot(sx_d.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        m_a = cm.unsqueeze(-1).unsqueeze(-1)
        p_a = ((1.0 - m_a) * x_oh.unsqueeze(1) + m_a * best_pa.unsqueeze(1)).clamp(min=1e-7)
        mm_a = ((p_a.argmax(dim=-1) != sy_d.unsqueeze(1)) & sm_d.unsqueeze(1).unsqueeze(-1)).sum(dim=(0, 2, 3))
        ce_a = _weighted_cell_ce(
            torch.log(p_a),
            sy_d.unsqueeze(1).expand(K, self.vs.M_c, N, NUM_ATTRS),
            sx_d.unsqueeze(1).expand(K, self.vs.M_c, N, NUM_ATTRS),
            sm_d.unsqueeze(1).expand(K, self.vs.M_c, N),
        ).mean(dim=0)
        ca = int((mm_a.float() * 100.0 + ce_a).argmin().item())
        if int(mm_a[ca].item()) <= 1 and float(ce_a[ca].item()) < 0.12:
            return Hypothesis(
                kind="atomic", err=float(ce_a[ca].item()), mm=int(mm_a[ca].item()), c_bank_idx=ca, a_bank_idx=best_a,
                z_c=self.vs.c_bank[ca].detach().cpu(), z_a=self.vs.a_bank[best_a].detach().cpu(),
                desc=f"atomic(c={ca}, a={best_a})",
            )
        return None

    @torch.no_grad()
    def insert_from_examples(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        mode: str = "ac",
        origin: Literal["base", "dynamic"] = "base",
        name: str | None = None,
    ) -> MemoryEntry:
        """Infer executable hypothesis purely from `(sx, sy)` via VS (zero `rule_id`) and store its `R^96` coord."""
        if mode == "branch":
            hyps, _, _ = self.vs.build_branch_vs(sx, sy, se, sm, tau_contra=2.0, max_hyps=6)
            hyp = hyps[0] if hyps else self._fallback_ac_hyp(sx, sy, se, sm)
        else:
            hyps, _, _ = self.vs.build_atomic_compound_vs(sx, sy, se, sm, tau_contra=2.0, max_hyps=6)
            if hyps:
                atoms = [h for h in hyps if h.kind == "atomic"]
                if atoms:
                    hyp = min(atoms, key=lambda h: (h.mm, h.err))
                else:
                    clean_at = self._best_clean_atomic_if_any(sx, sy, se, sm)
                    hyp = clean_at if clean_at is not None else hyps[0]
            else:
                hyp = self._fallback_ac_hyp(sx, sy, se, sm)
        probe_coords = self._hypothesis_to_coords(hyp)
        obs_coords = self.encode_examples(sx, sy, se, sm)
        ep = F.normalize(0.5 * probe_coords["e_pre"] + 0.5 * obs_coords["e_pre"][0].detach().cpu(), dim=-1)
        ed = F.normalize(0.5 * probe_coords["e_delta"] + 0.5 * obs_coords["e_delta"][0].detach().cpu(), dim=-1)
        es = F.normalize(0.5 * probe_coords["e_struct"] + 0.5 * obs_coords["e_struct"][0].detach().cpu(), dim=-1)
        coord = torch.cat([ep, ed, es], dim=-1) / math.sqrt(3.0)
        mid = len(self.entries)
        entry = MemoryEntry(
            mem_id=mid,
            kind=hyp.kind,
            name=name or f"mem_{mid:03d}",
            hypothesis=hyp,
            coord=coord,
            e_pre=ep,
            e_delta=ed,
            e_struct=es,
            origin=origin,
        )
        self.entries.append(entry)
        return entry

    @torch.no_grad()
    def rebuild_associative_graph(self, top_k_sim: int = 8) -> None:
        """Cache `R^96` matrix, normalized `W_sim`, and unsupervised `O(N)` causal chain graph `W_chain`."""
        N = len(self.entries)
        if N == 0:
            return
        self._M_coord = torch.stack([e.coord for e in self.entries]).to(self.dev)
        self._M_pre = torch.stack([e.e_pre for e in self.entries]).to(self.dev)
        self._M_delta = torch.stack([e.e_delta for e in self.entries]).to(self.dev)
        self._M_struct = torch.stack([e.e_struct for e in self.entries]).to(self.dev)

        # 1) Similarity adjacency W_sim (top-k non-self neighbors)
        sim = (self._M_coord @ self._M_coord.T).clamp(min=0.0)
        sim.fill_diagonal_(0.0)
        k = min(top_k_sim, max(1, N - 1))
        vals, idxs = torch.topk(sim, k=k, dim=-1)
        w_sim = torch.zeros_like(sim)
        w_sim.scatter_(1, idxs, vals)
        row_s = w_sim.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        self.W_sim = w_sim / row_s

        # 2) Unsupervised O(N) behavioral causal-chaining graph W_chain (`i -> j`)
        #    Evaluates whether applying atomic memory `i` turns ON condition `c_j` on canonical probes!
        qf_pre = encode_phi_q(self.vs.wp, self.probe_x, self.probe_e, self.probe_m)
        cm_pre = eval_atomic_cond_mask_from_qf(
            self.vs.wp, qf_pre, self.probe_m, self.vs.c_bank.unsqueeze(0).expand(self.probe_x.shape[0], -1, -1)
        ) > 0.5  # (P, M_c, N_ent)

        w_chain = torch.zeros((N, N), dtype=torch.float32, device=self.dev)
        atomic_j = [(j, e.hypothesis.c_bank_idx) for j, e in enumerate(self.entries) if e.kind == "atomic" and e.hypothesis.c_bank_idx >= 0]
        if atomic_j:
            j_ids = torch.tensor([j for j, _ in atomic_j], dtype=torch.long, device=self.dev)
            c_ids = torch.tensor([c for _, c in atomic_j], dtype=torch.long, device=self.dev)
            atom_i = [i for i, e in enumerate(self.entries) if e.kind == "atomic"]
            hyps_i = [self.entries[i].hypothesis for i in atom_i]
            # Batch rollout of all atomic memories on canonical probes -> (N_atom, P, N_ent, 4)
            outs_i = self.vs.rollout_hypotheses(hyps_i, self.probe_x, self.probe_e, self.probe_m)
            P, N_ent = self.probe_x.shape[0], self.probe_x.shape[1]
            m_flat = self.probe_m.unsqueeze(1).expand(P, len(c_ids), N_ent)  # (P, N_atom_j, N_ent)
            cm_pre_j = cm_pre[:, c_ids, :]  # (P, N_atom_j, N_ent)

            for k_idx, i_id in enumerate(atom_i):
                yi = outs_i[k_idx]  # (P, N_ent, 4)
                if int(((yi != self.probe_x) & self.probe_m.unsqueeze(-1)).sum().item()) == 0:
                    continue
                qf_post = encode_phi_q(self.vs.wp, yi, self.probe_e, self.probe_m)
                cm_post = eval_atomic_cond_mask_from_qf(
                    self.vs.wp, qf_post, self.probe_m, self.vs.c_bank.unsqueeze(0).expand(P, -1, -1)
                ) > 0.5
                cm_post_j = cm_post[:, c_ids, :]
                newly_on = ((cm_post_j & (~cm_pre_j)) & m_flat).float().sum(dim=(0, 2))
                denom = float(self.probe_m.sum().item())
                gains = (newly_on / max(1.0, denom)).clamp(min=0.0)
                w_chain[i_id, j_ids] = gains
                w_chain[i_id, i_id] = 0.0

        self._w_chain_raw = w_chain
        self._w_fwd = w_chain / w_chain.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        self._w_bwd = w_chain / w_chain.amax(dim=0, keepdim=True).clamp(min=1e-6)
        row_c = w_chain.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        self.W_chain = torch.where(w_chain.sum(dim=-1, keepdim=True) > 0, w_chain / row_c, w_chain)

        if self.W_hebb is None or self.W_hebb.shape[0] != N:
            old = self.W_hebb
            self.W_hebb = torch.zeros((N, N), dtype=torch.float32, device=self.dev)
            if old is not None:
                m_n = old.shape[0]
                self.W_hebb[:m_n, :m_n] = old

    def record_coactivation(self, i: int, j: int, eta: float = 0.2) -> None:
        if self.W_hebb is not None and i != j and 0 <= i < self.W_hebb.shape[0] and 0 <= j < self.W_hebb.shape[0]:
            self.W_hebb[i, j] = min(1.0, float(self.W_hebb[i, j].item()) + eta)

    @torch.no_grad()
    def distance_search(
        self,
        q_coord: torch.Tensor,
        top_k: int = 10,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weighted cosine distance search in `R^96` -> `(top_ids (K,), top_scores (K,))`."""
        assert self._M_coord is not None
        d_sub = self.enc.d_sub
        q = q_coord.to(self.dev).reshape(-1)
        q_p, q_d, q_s = q[:d_sub] * math.sqrt(3.0), q[d_sub : 2 * d_sub] * math.sqrt(3.0), q[2 * d_sub :] * math.sqrt(3.0)
        w1, w2, w3 = weights
        w_sum = max(1e-6, w1 + w2 + w3)
        sim = (
            w1 * (self._M_pre @ q_p)
            + w2 * (self._M_delta @ q_d)
            + w3 * (self._M_struct @ q_s)
        ) / w_sum
        k = min(top_k, len(self.entries))
        vals, idxs = torch.topk(sim, k=k)
        return idxs, vals

    @torch.no_grad()
    def spreading_activation(
        self,
        q_coord: torch.Tensor,
        steps: int = 2,
        alpha: float = 0.55,
        top_k_seed: int = 8,
    ) -> torch.Tensor:
        """Multi-hop spreading activation across `W_sim + W_chain + W_hebb` -> `(N,)` scores."""
        assert self.W_sim is not None and self.W_chain is not None and self.W_hebb is not None
        N = len(self.entries)
        idxs, vals = self.distance_search(q_coord, top_k=top_k_seed)
        a = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        a[idxs] = vals.clamp(min=0.0)
        w_assoc = 0.35 * self.W_sim + 0.55 * self.W_chain + 0.10 * self.W_hebb
        w_assoc = w_assoc / w_assoc.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        act = a.clone()
        for _ in range(steps):
            act = (1.0 - alpha) * a + alpha * (act @ w_assoc)
        return act

    @torch.no_grad()
    def _eval_hyps_support_error(
        self,
        hyps: list[Hypothesis],
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> tuple[list[int], list[float]]:
        """Compute exact discrete mismatches & soft weighted CE for candidate hypotheses on `(sx, sy)`."""
        sx_d, sy_d, se_d, sm_d = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        K, N, _ = sx_d.shape
        outs = self.vs.rollout_hypotheses(hyps, sx_d, se_d, sm_d)  # (M, K, N, 4)
        mms = ((outs != sy_d.unsqueeze(0)) & sm_d.unsqueeze(0).unsqueeze(-1)).sum(dim=(-3, -2, -1)).tolist()

        qf = encode_phi_q(self.vs.wp, sx_d, se_d, sm_d)
        x_oh = F.one_hot(sx_d.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        ces: list[float] = []
        for idx, h in enumerate(hyps):
            if h.kind in ("atomic", "compound"):
                z_a = h.z_a.to(self.dev) if h.z_a is not None else self.vs.a_bank[h.a_bank_idx]
                pa = eval_action_probs(self.vs.wp, sx_d, se_d, sm_d, z_a.unsqueeze(0).expand(K, -1))
                if h.kind == "atomic":
                    z_c = h.z_c.to(self.dev) if h.z_c is not None else self.vs.c_bank[h.c_bank_idx]
                    mc = eval_atomic_cond_mask_from_qf(self.vs.wp, qf, sm_d, z_c.unsqueeze(0).expand(K, 1, -1))[:, 0]
                else:
                    assert h.cond_expr is not None
                    mc = eval_tree_cond_expr_mask(self.vs.wp, qf, se_d, sm_d, h.cond_expr)
                lg = blend_mask_and_action(sx_d, mc, pa)
                ce = float(_weighted_cell_ce(lg, sy_d, sx_d, sm_d).mean().item())
            else:
                assert h.if_prog is not None and h.if_prog.if_node is not None
                ifn = h.if_prog.if_node
                gb, _ = eval_board_guard_neural(self.vs.wp, sx_d, se_d, sm_d, ifn.guard, q_f=qf)
                zt = ifn.then_items[0].z.to(self.dev)
                ze = ifn.else_items[0].z.to(self.dev)
                dh = zt.shape[-1] // 2
                pat = eval_action_probs(self.vs.wp, sx_d, se_d, sm_d, zt[dh:].unsqueeze(0).expand(K, -1))
                mct = eval_atomic_cond_mask_from_qf(self.vs.wp, qf, sm_d, zt[:dh].unsqueeze(0).expand(K, 1, -1))[:, 0]
                pae = eval_action_probs(self.vs.wp, sx_d, se_d, sm_d, ze[dh:].unsqueeze(0).expand(K, -1))
                mce = eval_atomic_cond_mask_from_qf(self.vs.wp, qf, sm_d, ze[:dh].unsqueeze(0).expand(K, 1, -1))[:, 0]
                lg_t = blend_mask_and_action(sx_d, mct, pat)
                lg_e = blend_mask_and_action(sx_d, mce, pae)
                lg_br = torch.where(gb[:, None, None, None], lg_t, lg_e)
                ce = float(_weighted_cell_ce(lg_br, sy_d, sx_d, sm_d).mean().item())
            ces.append(ce)
        return [int(m) for m in mms], ces

    @torch.no_grad()
    def retrieve_and_verify_single(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        top_k: int = 10,
        tau_verify: float = 0.22,
    ) -> dict:
        """Retrieve `top_k` candidates by `R^96` distance and verify against `(sx, sy)` via System-2."""
        q_enc = self.encode_examples(sx, sy, se, sm)
        idxs, _ = self.distance_search(q_enc["coord"][0], top_k=top_k, weights=(1.0, 1.0, 1.0))
        top_ids = [int(i) for i in idxs.tolist()]
        cand_hyps = [self.entries[i].hypothesis for i in top_ids]
        mms, ces = self._eval_hyps_support_error(cand_hyps, sx, sy, se, sm)

        best_k = min(range(len(top_ids)), key=lambda k: (mms[k], ces[k]))
        best_mm = mms[best_k]
        best_err = ces[best_k]
        best_id = top_ids[best_k]

        if best_mm > 1 or best_err >= tau_verify:
            return {
                "status": "NO_MATCH",
                "mem_id": -1,
                "top_k_ids": top_ids,
                "pred_qy": qx.to(self.dev).clone(),
                "best_err": best_err,
                "best_mm": best_mm,
            }

        pred_qy = self.vs.rollout_hypotheses([cand_hyps[best_k]], qx, qe, qm)[0]
        return {
            "status": "VERIFIED",
            "mem_id": best_id,
            "top_k_ids": top_ids,
            "pred_qy": pred_qy,
            "best_err": best_err,
            "best_mm": best_mm,
        }

    @torch.no_grad()
    def retrieve_and_verify_chain(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
        qx: torch.Tensor,
        qe: torch.Tensor,
        qm: torch.Tensor,
        use_spreading: bool = True,
        pair_budget: int = 64,
        tau_verify: float = 0.22,
    ) -> dict:
        """Retrieve 2-hop `(A, B)` pairs within `pair_budget` (via spreading activation ON vs 1-hop OFF) & verify."""
        assert self._M_pre is not None and self._M_delta is not None and self.W_chain is not None
        atomic_ids = [i for i, e in enumerate(self.entries) if e.kind == "atomic"]
        q_enc = self.encode_examples(sx, sy, se, sm)
        q_pre = q_enc["e_pre"][0]
        q_delta = q_enc["e_delta"][0]
        q_coord = q_enc["coord"][0]

        pairs: list[tuple[int, int]] = []
        pair_scores_map: dict[tuple[int, int], float] = {}
        if not use_spreading:
            # 1-hop k-NN baseline: top-8 atomic memories by global `q_coord` -> 8x8 = 64 ordered pairs
            idxs, vals = self.distance_search(q_coord, top_k=len(self.entries))
            id_to_sc = {int(idx): float(val) for idx, val in zip(idxs.tolist(), vals.tolist())}
            top_atom = [int(i) for i in idxs.tolist() if self.entries[i].kind == "atomic"][:8]
            for a_i in top_atom:
                for b_i in top_atom:
                    if a_i != b_i:
                        pairs.append((a_i, b_i))
                        pair_scores_map[(a_i, b_i)] = id_to_sc[a_i] + id_to_sc[b_i]
            pairs = pairs[:pair_budget]
        else:
            # Factorized subspace spreading + unsupervised condition union-IoU + bidirectional W_chain
            assert self._w_chain_raw is not None and self._w_fwd is not None and self._w_bwd is not None
            assert self._M_coord is not None
            sx_d, sy_d, se_d, sm_d = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
            K, N, _ = sx_d.shape
            atom_t = torch.tensor(atomic_ids, dtype=torch.long, device=self.dev)
            N_a = len(atomic_ids)
            c_idx_a = torch.tensor([self.entries[i].hypothesis.c_bank_idx for i in atomic_ids], dtype=torch.long, device=self.dev)
            a_idx_a = torch.tensor([self.entries[i].hypothesis.a_bank_idx for i in atomic_ids], dtype=torch.long, device=self.dev)
            M_c_a = self._M_coord[atom_t]
            M_d_a = self._M_delta[atom_t]
            W_raw_a = self._w_chain_raw[atom_t][:, atom_t]
            W_fwd_a = self._w_fwd[atom_t][:, atom_t]
            W_bwd_a = self._w_bwd[atom_t][:, atom_t]

            qf = encode_phi_q(self.vs.wp, sx_d, se_d, sm_d)
            cm_all = (eval_atomic_cond_mask_from_qf(self.vs.wp, qf, sm_d, self.vs.c_bank.unsqueeze(0).expand(sx_d.shape[0], -1, -1)) > 0.5) & sm_d.unsqueeze(1)
            Mc = self.vs.M_c
            cm_mc = cm_all.permute(1, 0, 2).reshape(Mc, -1)  # (Mc, K*N)
            chg_f = ((sx_d != sy_d).any(dim=-1) & sm_d).reshape(-1)
            union_ab = cm_mc.unsqueeze(1) | cm_mc.unsqueeze(0)  # (Mc, Mc, K*N)
            iou_mc = (union_ab & chg_f[None, None, :]).float().sum(-1) / (union_ab | chg_f[None, None, :]).float().sum(-1).clamp(min=1.0)
            iou_pair = iou_mc[c_idx_a][:, c_idx_a]

            act_preds = torch.stack(
                [
                    eval_action_probs(self.vs.wp, sx_d, se_d, sm_d, self.vs.a_bank[ai : ai + 1].expand(K, -1)).argmax(dim=-1)
                    for ai in range(self.vs.M_a)
                ],
                dim=0,
            )  # (M_a, K, N, 4)

            eye_a = torch.eye(N_a, dtype=torch.bool, device=self.dev)
            causal_mask = (W_raw_a > 0).float()
            s_A_loc = (self._M_pre[atom_t] @ q_pre).clamp(min=-1.0)
            s_B_loc = (M_d_a @ q_delta).clamp(min=-1.0)
            W_fwd_row = W_raw_a / W_raw_a.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            W_bwd_col = W_raw_a / W_raw_a.sum(dim=0, keepdim=True).clamp(min=1e-6)
            act_B_sp = s_A_loc.clamp(min=0.0) @ W_fwd_row
            act_A_sp = s_B_loc.clamp(min=0.0) @ W_bwd_col.T
            chg_attrs = [a for a in range(NUM_ATTRS) if bool(((sx_d[..., a] != sy_d[..., a]) & sm_d).any().item())]

            if len(chg_attrs) >= 2:
                pair_sc = torch.full((N_a, N_a), -1e9, device=self.dev)
                q_cs, q_ds, chg_as, am_as = [], [], [], []
                for a in chg_attrs:
                    sy_a = sx_d.clone()
                    sy_a[..., a] = sy_d[..., a]
                    qa = self.encode_examples(sx_d, sy_a, se_d, sm_d)
                    q_cs.append(qa["coord"][0])
                    q_ds.append(qa["e_delta"][0])
                    m_a_chg = (sx_d[..., a] != sy_d[..., a]) & sm_d
                    chg_as.append(m_a_chg.reshape(-1))
                    match_a = ((act_preds[..., a] == sy_d[..., a].unsqueeze(0)) & m_a_chg.unsqueeze(0)).float().sum(dim=(1, 2)) / m_a_chg.float().sum().clamp(min=1.0)
                    am_as.append(match_a[a_idx_a])
                for i1 in range(len(chg_attrs)):
                    ca1 = chg_as[i1]
                    iou_a1 = ((cm_mc & ca1[None, :]).float().sum(-1) / (cm_mc | ca1[None, :]).float().sum(-1).clamp(min=1.0))[c_idx_a]
                    for i2 in range(len(chg_attrs)):
                        if i1 == i2:
                            continue
                        sA = M_c_a @ q_cs[i1]
                        sB = M_d_a @ q_ds[i2]
                        sc = (
                            1.0 * sA[:, None]
                            + 1.0 * sB[None, :]
                            + 2.5 * am_as[i1][:, None]
                            + 2.5 * am_as[i2][None, :]
                            + 0.6 * act_A_sp[:, None]
                            + 0.6 * act_B_sp[None, :]
                            + 2.5 * iou_a1[:, None]
                            + 2.5 * iou_pair
                            + 1.5 * W_fwd_a
                            + 1.5 * W_bwd_a
                            + 3.0 * causal_mask
                        )
                        pair_sc = torch.maximum(pair_sc, sc)
                pair_sc = pair_sc.masked_fill(eye_a, -1e9)
            else:
                a0 = chg_attrs[0] if chg_attrs else 0
                m_chg = (sx_d[..., a0] != sy_d[..., a0]) & sm_d
                match_b = ((act_preds[..., a0] == sy_d[..., a0].unsqueeze(0)) & m_chg.unsqueeze(0)).float().sum(dim=(1, 2)) / m_chg.float().sum().clamp(min=1.0)
                am_B = match_b[a_idx_a]
                pair_sc = (
                    0.8 * s_A_loc[:, None]
                    + 1.0 * s_B_loc[None, :]
                    + 3.5 * am_B[None, :]
                    + 1.0 * act_A_sp[:, None]
                    + 1.0 * act_B_sp[None, :]
                    + 3.5 * iou_pair
                    + 1.5 * W_fwd_a
                    + 1.5 * W_bwd_a
                    + 3.0 * causal_mask
                ).masked_fill(eye_a, -1e9)

            flat_sc = pair_sc.reshape(-1)
            top_flat = torch.topk(flat_sc, k=min(pair_budget, N_a * (N_a - 1))).indices.tolist()
            pairs = []
            for f in top_flat:
                ap, bp = atomic_ids[f // N_a], atomic_ids[f % N_a]
                pairs.append((ap, bp))
                pair_scores_map[(ap, bp)] = float(flat_sc[f].item())

        if not pairs:
            return {"status": "NO_MATCH", "pair": (-1, -1), "pred_qy": qx.to(self.dev).clone(), "n_pairs_checked": 0, "best_err": 1e4}

        # Batched System-2 2-step rollout grouped by unique `a_i` (~10x faster); exact CE on top-3 `mm` only!
        sx_d, sy_d, se_d, sm_d = sx.to(self.dev), sy.to(self.dev), se.to(self.dev), sm.to(self.dev).bool()
        K, N, _ = sx_d.shape
        by_a: dict[int, list[int]] = {}
        for a_i, b_i in pairs:
            by_a.setdefault(a_i, []).append(b_i)
        uniq_A = sorted(by_a.keys())
        y_mids = self.vs.rollout_hypotheses([self.entries[a].hypothesis for a in uniq_A], sx_d, se_d, sm_d)  # (U_A, K, N, 4)

        mm_cands: list[tuple[int, float, int, int, torch.Tensor]] = []
        for idx_a, a_i in enumerate(uniq_A):
            y_mid = y_mids[idx_a]  # (K, N, 4)
            b_list = by_a[a_i]
            y_bs = self.vs.rollout_hypotheses([self.entries[b].hypothesis for b in b_list], y_mid, se_d, sm_d)  # (B_cnt, K, N, 4)
            mms_a = ((y_bs != sy_d.unsqueeze(0)) & sm_d.unsqueeze(0).unsqueeze(-1)).sum(dim=(-3, -2, -1)).tolist()
            for idx_b, b_i in enumerate(b_list):
                mm_cands.append((int(mms_a[idx_b]), -pair_scores_map.get((a_i, b_i), 0.0), a_i, b_i, y_mid))

        mm_cands.sort(key=lambda x: (x[0], x[1]))
        best_score = (10**9, 1e9, 1e9)
        best_pair = (-1, -1)
        for mm, neg_psc, a_i, b_i, y_mid in mm_cands[:6]:
            hb = self.entries[b_i].hypothesis
            qf_m = encode_phi_q(self.vs.wp, y_mid, se_d, sm_d)
            z_a = hb.z_a.to(self.dev) if hb.z_a is not None else self.vs.a_bank[hb.a_bank_idx]
            z_c = hb.z_c.to(self.dev) if hb.z_c is not None else self.vs.c_bank[hb.c_bank_idx]
            pa = eval_action_probs(self.vs.wp, y_mid, se_d, sm_d, z_a.unsqueeze(0).expand(K, -1))
            mc = eval_atomic_cond_mask_from_qf(self.vs.wp, qf_m, sm_d, z_c.unsqueeze(0).expand(K, 1, -1))[:, 0]
            ce = float(_weighted_cell_ce(blend_mask_and_action(y_mid, mc, pa), sy_d, y_mid, sm_d).mean().item())
            if (mm, ce, neg_psc) < best_score:
                best_score = (mm, ce, neg_psc)
                best_pair = (a_i, b_i)

        best_mm, best_err, _ = best_score
        if best_mm > max(4, K) or best_err >= max(tau_verify + 1.50, 2.0):
            return {
                "status": "NO_MATCH",
                "pair": (-1, -1),
                "pred_qy": qx.to(self.dev).clone(),
                "n_pairs_checked": len(pairs),
                "best_err": best_err,
            }

        a_best, b_best = best_pair
        self.record_coactivation(a_best, b_best)
        y_q_mid = self.vs.rollout_hypotheses([self.entries[a_best].hypothesis], qx, qe, qm)[0]
        pred_qy = self.vs.rollout_hypotheses([self.entries[b_best].hypothesis], y_q_mid, qe, qm)[0]
        return {
            "status": "VERIFIED",
            "pair": best_pair,
            "pred_qy": pred_qy,
            "n_pairs_checked": len(pairs),
            "best_err": best_err,
        }
