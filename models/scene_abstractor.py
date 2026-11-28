"""Phase 10 (Task 10-2): Permutation-equivariant SceneAbstractor + Top-Down Predictive Coding.

Maps raw continuous noisy cluttered observations `(obs_x, obs_y, rel_x, rel_y, obs_mask)` over
`M <= 16` slots into discrete `ConceptGraph`-compatible `(nodes, edges, mask)` + posterior
probabilities, and runs Top-Down Predictive-Coding System-2 refinement against frozen
`ProtoMindV2` / `VersionSpaceEngine` / `AssociativeMemorySpace`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.compound_logic import OP_AND, OP_OR, OP_XOR, REL_SELF
from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, MIN_ENTITIES, NUM_ATTRS, NUM_EDGE_TYPES
from env_graph.perception_world import D_OBJ, D_REL, M_MAX_SLOTS
from models.abstraction_library import eval_tree_cond_expr_mask
from models.algo_planner import _weighted_cell_ce
from models.associative_memory import AssociativeMemorySpace
from models.compound_cond import blend_mask_and_action, encode_phi_q, eval_action_probs, eval_atomic_cond_mask_from_qf
from models.version_space import Hypothesis, VersionSpaceEngine


class EdgeAwareRelBlock(nn.Module):
    """Strictly permutation-equivariant relational node+edge transformer block."""

    def __init__(
        self,
        d_model: int = 128,
        edge_dim: int = 32,
        n_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.edge_dim = edge_dim
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln_node = nn.LayerNorm(d_model)
        self.ln_edge = nn.LayerNorm(edge_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Linear(edge_dim, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_model + edge_dim, edge_dim * 2),
            nn.GELU(),
            nn.Linear(edge_dim * 2, edge_dim),
        )
        self.edge_out_ln = nn.LayerNorm(edge_dim)

    def forward(
        self,
        h: torch.Tensor,      # (B, M, d_model)
        e_h: torch.Tensor,    # (B, M, M, edge_dim)
        mask: torch.Tensor,   # (B, M) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = h.shape
        m_b = mask.bool()
        h_n = self.ln_node(h)
        e_n = self.ln_edge(e_h)

        q = self.q_proj(h_n).view(B, M, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, M, Dh)
        k = self.k_proj(h_n).view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h_n).view(B, M, self.n_heads, self.d_head).transpose(1, 2)

        attn_logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn_logits = attn_logits + self.edge_bias(e_n).permute(0, 3, 1, 2)
        key_valid = m_b[:, None, None, :]  # (B, 1, 1, M)
        attn_logits = attn_logits.masked_fill(~key_valid, -1e9)
        attn = torch.softmax(attn_logits, dim=-1)
        attn = attn * m_b[:, None, :, None].float()

        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, M, self.d_model)
        h = (h + self.out_proj(ctx)) * m_b.unsqueeze(-1).float()
        h = (h + self.ffn(self.ln_ffn(h))) * m_b.unsqueeze(-1).float()

        h_i = h.unsqueeze(2).expand(B, M, M, self.d_model)
        h_j = h.unsqueeze(1).expand(B, M, M, self.d_model)
        e_upd = self.edge_mlp(torch.cat([h_i, h_j, e_h], dim=-1))
        e_h = self.edge_out_ln(e_h + e_upd)

        m_pair = m_b.unsqueeze(2) & m_b.unsqueeze(1)
        eye = torch.eye(M, dtype=torch.bool, device=h.device).unsqueeze(0)
        e_valid = (m_pair & (~eye)).unsqueeze(-1).float()
        e_h = e_h * e_valid
        return h, e_h


class SceneAbstractor(nn.Module):
    """Permutation-equivariant continuous sensory -> symbolic ConceptGraph encoder."""

    def __init__(
        self,
        d_obj: int = D_OBJ,
        d_rel: int = D_REL,
        d_model: int = 128,
        edge_dim: int = 32,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
    ) -> None:
        super().__init__()
        self.d_obj = d_obj
        self.d_rel = d_rel
        self.d_model = d_model
        self.edge_dim = edge_dim

        # Per-slot LayerNorm + bias-centered input normalization for gain/bias robustness
        self.obj_ln = nn.LayerNorm(d_obj)
        self.obj_ctr_ln = nn.LayerNorm(d_obj)
        self.obj_in = nn.Sequential(
            nn.Linear(d_obj * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.rel_ln = nn.LayerNorm(d_rel)
        self.rel_in = nn.Sequential(
            nn.Linear(d_rel, edge_dim),
            nn.GELU(),
            nn.Linear(edge_dim, edge_dim),
            nn.LayerNorm(edge_dim),
        )
        self.blocks = nn.ModuleList(
            [EdgeAwareRelBlock(d_model=d_model, edge_dim=edge_dim, n_heads=n_heads, d_ff=d_ff) for _ in range(n_layers)]
        )

        self.node_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, NUM_ATTRS * ATTR_CARD),
        )
        self.edge_head = nn.Sequential(
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, edge_dim * 2),
            nn.GELU(),
            nn.Linear(edge_dim * 2, NUM_EDGE_TYPES),
        )
        self.sal_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Pair fusion block across (x, y) frames for salience & edge denoising
        self.pair_node_in = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.pair_edge_in = nn.Sequential(
            nn.Linear(edge_dim * 3, edge_dim),
            nn.GELU(),
            nn.Linear(edge_dim, edge_dim),
            nn.LayerNorm(edge_dim),
        )
        self.pair_block = EdgeAwareRelBlock(d_model=d_model, edge_dim=edge_dim, n_heads=n_heads, d_ff=d_ff)
        self.pair_nx_res = nn.Linear(d_model, NUM_ATTRS * ATTR_CARD)
        self.pair_ny_res = nn.Linear(d_model, NUM_ATTRS * ATTR_CARD)
        self.pair_edge_res = nn.Linear(edge_dim, NUM_EDGE_TYPES)
        self.pair_sal_res = nn.Linear(d_model, 1)

    def encode_scene(
        self,
        obs: torch.Tensor,   # (B, M, d_obj)
        rel: torch.Tensor,   # (B, M, M, d_rel)
        mask: torch.Tensor,  # (B, M) bool
    ) -> dict[str, torch.Tensor]:
        B, M, _ = obs.shape
        m_b = mask.bool()
        m_f = m_b.unsqueeze(-1).float()
        # Bias-canceling centering across active slots + per-slot norm invariance
        n_act = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        obs_mean = (obs * m_f).sum(dim=1, keepdim=True) / n_act
        obs_ctr = (obs - obs_mean) * m_f
        h = self.obj_in(torch.cat([self.obj_ln(obs), self.obj_ctr_ln(obs_ctr)], dim=-1)) * m_f

        m_pair = m_b.unsqueeze(2) & m_b.unsqueeze(1)
        eye = torch.eye(M, dtype=torch.bool, device=obs.device).unsqueeze(0)
        e_valid = (m_pair & (~eye)).unsqueeze(-1).float()
        e_h = self.rel_in(self.rel_ln(rel)) * e_valid

        for blk in self.blocks:
            h, e_h = blk(h, e_h, m_b)

        node_logits = self.node_head(h).view(B, M, NUM_ATTRS, ATTR_CARD)
        edge_logits = self.edge_head(e_h)
        sal_logits = self.sal_head(h).squeeze(-1)
        return {
            "node_logits": node_logits,
            "edge_logits": edge_logits,
            "sal_logits": sal_logits,
            "h": h,
            "e_h": e_h,
        }

    def forward_pair(
        self,
        obs_x: torch.Tensor,
        obs_y: torch.Tensor,
        rel_x: torch.Tensor,
        rel_y: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out_x = self.encode_scene(obs_x, rel_x, mask)
        out_y = self.encode_scene(obs_y, rel_y, mask)
        B, M, _ = obs_x.shape
        m_b = mask.bool()
        m_f = m_b.unsqueeze(-1).float()

        hp = self.pair_node_in(torch.cat([out_x["h"], out_y["h"], out_y["h"] - out_x["h"]], dim=-1)) * m_f
        ep = self.pair_edge_in(torch.cat([out_x["e_h"], out_y["e_h"], out_y["e_h"] - out_x["e_h"]], dim=-1))
        m_pair = m_b.unsqueeze(2) & m_b.unsqueeze(1)
        eye = torch.eye(M, dtype=torch.bool, device=obs_x.device).unsqueeze(0)
        ep = ep * (m_pair & (~eye)).unsqueeze(-1).float()
        hp, ep = self.pair_block(hp, ep, m_b)

        nx_p = out_x["node_logits"] + self.pair_nx_res(hp).view(B, M, NUM_ATTRS, ATTR_CARD)
        ny_p = out_y["node_logits"] + self.pair_ny_res(hp).view(B, M, NUM_ATTRS, ATTR_CARD)
        e_p = 0.5 * (out_x["edge_logits"] + out_y["edge_logits"]) + self.pair_edge_res(ep)
        sal_p = 0.5 * (out_x["sal_logits"] + out_y["sal_logits"]) + self.pair_sal_res(hp).squeeze(-1)

        return {
            "nx_s": out_x["node_logits"],
            "ny_s": out_y["node_logits"],
            "ex_s": out_x["edge_logits"],
            "ey_s": out_y["edge_logits"],
            "sal_x": out_x["sal_logits"],
            "sal_y": out_y["sal_logits"],
            "nx_p": nx_p,
            "ny_p": ny_p,
            "e_p": e_p,
            "sal_p": sal_p,
        }


def pack_salient_graph(
    node_logits: torch.Tensor,   # (M, 4, 4)
    edge_logits: torch.Tensor,   # (M, M, 5)
    sal_logits: torch.Tensor,    # (M,)
    obs_mask: torch.Tensor,      # (M,) bool
    max_entities: int = MAX_ENTITIES,
    min_entities: int = MIN_ENTITIES,
    sal_thresh: float = 0.5,
) -> dict[str, Any]:
    """Select salient causal slots and pack into `(max_entities, ...)` symbolic graph + posteriors."""
    dev = node_logits.device
    m_b = obs_mask.bool()
    valid_idxs = [int(i) for i in m_b.nonzero(as_tuple=False).squeeze(-1).tolist()]
    p_sal = torch.sigmoid(sal_logits)
    chosen = [i for i in valid_idxs if float(p_sal[i].item()) > sal_thresh]

    if len(chosen) < min_entities:
        ranked = sorted(valid_idxs, key=lambda i: float(p_sal[i].item()), reverse=True)
        chosen = ranked[: min(min_entities, len(ranked))]
    elif len(chosen) > max_entities:
        chosen = sorted(chosen, key=lambda i: float(p_sal[i].item()), reverse=True)[:max_entities]

    sel = sorted(chosen)
    n_sel = len(sel)

    nodes = torch.zeros((max_entities, NUM_ATTRS), dtype=torch.long, device=dev)
    edges = torch.zeros((max_entities, max_entities), dtype=torch.long, device=dev)
    mask = torch.zeros((max_entities,), dtype=torch.bool, device=dev)
    p_nodes = torch.zeros((max_entities, NUM_ATTRS, ATTR_CARD), dtype=torch.float32, device=dev)
    p_edges = torch.zeros((max_entities, max_entities, NUM_EDGE_TYPES), dtype=torch.float32, device=dev)

    if n_sel > 0:
        idx_t = torch.tensor(sel, dtype=torch.long, device=dev)
        p_sub_n = torch.softmax(node_logits[idx_t], dim=-1)
        p_sub_e = torch.softmax(edge_logits[idx_t][:, idx_t], dim=-1)
        nodes[:n_sel] = p_sub_n.argmax(dim=-1)
        e_map = p_sub_e.argmax(dim=-1)
        e_map.fill_diagonal_(0)
        edges[:n_sel, :n_sel] = e_map
        mask[:n_sel] = True
        p_nodes[:n_sel] = p_sub_n
        p_edges[:n_sel, :n_sel] = p_sub_e

    return {
        "nodes": nodes,
        "edges": edges,
        "mask": mask,
        "p_nodes": p_nodes,
        "p_edges": p_edges,
        "sel_indices": sel,
    }


def score_raw_prediction_exact(
    pred_qy: torch.Tensor,    # (N_packed, 4) or (>=n_sel, 4)
    sel_q: list[int],
    gt_y_full: torch.Tensor,  # (M_MAX, 4)
    gt_sal_mask: torch.Tensor,  # (M_MAX,) bool
) -> bool:
    """Strict zero-leakage check: exact slot set AND exact all-attribute match on every true node."""
    true_slots = sorted([int(i) for i in gt_sal_mask.bool().nonzero(as_tuple=False).squeeze(-1).tolist()])
    if list(sel_q) != true_slots:
        return False
    n = len(true_slots)
    idx_t = torch.tensor(true_slots, dtype=torch.long, device=gt_y_full.device)
    return bool(torch.equal(pred_qy[:n].cpu(), gt_y_full[idx_t].cpu()))


@torch.no_grad()
def _abstract_support_and_queries(
    abstractor: SceneAbstractor,
    sx_obs: torch.Tensor,
    sy_obs: torch.Tensor,
    se_x: torch.Tensor,
    se_y: torch.Tensor,
    sm_obs: torch.Tensor,
    qx_obs: torch.Tensor,
    qe_x: torch.Tensor,
    qm_obs: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    fp = abstractor.forward_pair(
        sx_obs.to(device), sy_obs.to(device), se_x.to(device), se_y.to(device), sm_obs.to(device)
    )
    fq = abstractor.encode_scene(qx_obs.to(device), qe_x.to(device), qm_obs.to(device))

    K = sx_obs.shape[0]
    Q = qx_obs.shape[0]
    sx_l, sy_l, se_l, sm_l, px_l, py_l = [], [], [], [], [], []
    for k in range(K):
        pk_x = pack_salient_graph(fp["nx_p"][k], fp["e_p"][k], fp["sal_p"][k], sm_obs[k].to(device))
        # Ensure exact slot correspondence across (x, y) pair using pk_x["sel_indices"]
        sel = pk_x["sel_indices"]
        n_sel = len(sel)
        idx_t = torch.tensor(sel, dtype=torch.long, device=device)
        p_sy_sub = torch.softmax(fp["ny_p"][k][idx_t], dim=-1)
        sy_k = torch.zeros_like(pk_x["nodes"])
        py_k = torch.zeros_like(pk_x["p_nodes"])
        sy_k[:n_sel] = p_sy_sub.argmax(dim=-1)
        py_k[:n_sel] = p_sy_sub

        sx_l.append(pk_x["nodes"])
        sy_l.append(sy_k)
        se_l.append(pk_x["edges"])
        sm_l.append(pk_x["mask"])
        px_l.append(pk_x["p_nodes"])
        py_l.append(py_k)

    qx_l, qe_l, qm_l, q_sels = [], [], [], []
    for q in range(Q):
        pk_q = pack_salient_graph(fq["node_logits"][q], fq["edge_logits"][q], fq["sal_logits"][q], qm_obs[q].to(device))
        qx_l.append(pk_q["nodes"])
        qe_l.append(pk_q["edges"])
        qm_l.append(pk_q["mask"])
        q_sels.append(pk_q["sel_indices"])

    return {
        "sx": torch.stack(sx_l),
        "sy": torch.stack(sy_l),
        "se": torch.stack(se_l),
        "sm": torch.stack(sm_l),
        "px": torch.stack(px_l),
        "py": torch.stack(py_l),
        "qx": torch.stack(qx_l),
        "qe": torch.stack(qe_l),
        "qm": torch.stack(qm_l),
        "q_sels": q_sels,
    }


def _pc_metrics(
    p_pred: torch.Tensor,   # (..., K, 8, 4, 4)
    sy_hat: torch.Tensor,   # (K, 8, 4)
    py_probs: torch.Tensor, # (K, 8, 4, 4)
    high_conf: torch.Tensor,  # (K, 8, 4) bool
    w_cell: torch.Tensor,   # (K, 8, 4) float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(mm_high, ce_high, L_pc)` across arbitrary leading candidate dims."""
    has_lead = p_pred.ndim == 5
    sy_b = sy_hat.unsqueeze(0) if has_lead else sy_hat
    py_b = py_probs.unsqueeze(0) if has_lead else py_probs
    hc_b = high_conf.unsqueeze(0) if has_lead else high_conf
    wc_b = w_cell.unsqueeze(0) if has_lead else w_cell

    mm_high = ((p_pred.argmax(dim=-1) != sy_b) & hc_b).sum(dim=(-3, -2, -1))
    nll_post = -torch.log((p_pred * py_b).sum(dim=-1).clamp(min=1e-7))
    w_sum = wc_b.sum(dim=(-3, -2, -1)).clamp(min=1e-6)
    l_pc = (nll_post * wc_b).sum(dim=(-3, -2, -1)) / w_sum

    sy_oh = F.one_hot(sy_b.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
    nll_map = -torch.log((p_pred * sy_oh).sum(dim=-1).clamp(min=1e-7))
    hc_f = hc_b.float()
    ce_high = (nll_map * hc_f).sum(dim=(-3, -2, -1)) / hc_f.sum(dim=(-3, -2, -1)).clamp(min=1.0)
    return mm_high, ce_high, l_pc


@torch.no_grad()
def _eval_hyp_high_conf(
    vs: VersionSpaceEngine,
    hyp: Hypothesis,
    sx: torch.Tensor,
    sy: torch.Tensor,
    se: torch.Tensor,
    sm: torch.Tensor,
    py_probs: torch.Tensor,
    high_conf: torch.Tensor,
    w_cell: torch.Tensor,
) -> tuple[int, float, float]:
    dev = vs.dev
    K, N, _ = sx.shape
    qf = encode_phi_q(vs.wp, sx, se, sm)
    z_a = hyp.z_a.to(dev) if hyp.z_a is not None else vs.a_bank[hyp.a_bank_idx]
    pa = eval_action_probs(vs.wp, sx, se, sm, z_a.unsqueeze(0).expand(K, -1))
    if hyp.kind == "atomic":
        z_c = hyp.z_c.to(dev) if hyp.z_c is not None else vs.c_bank[hyp.c_bank_idx]
        mc = eval_atomic_cond_mask_from_qf(vs.wp, qf, sm, z_c.unsqueeze(0).expand(K, 1, -1))[:, 0]
    else:
        assert hyp.cond_expr is not None
        mc = eval_tree_cond_expr_mask(vs.wp, qf, se, sm, hyp.cond_expr)
    x_oh = F.one_hot(sx.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
    p_h = ((1.0 - mc.unsqueeze(-1).unsqueeze(-1)) * x_oh + mc.unsqueeze(-1).unsqueeze(-1) * pa).clamp(min=1e-7)
    mm_h, ce_h, l_pc = _pc_metrics(p_h, sy, py_probs, high_conf, w_cell)
    return int(mm_h.item()), float(ce_h.item()), float(l_pc.item())


@torch.no_grad()
def induce_and_predict_raw_episode(
    abstractor: SceneAbstractor,
    vs: VersionSpaceEngine,
    sx_obs: torch.Tensor,
    sy_obs: torch.Tensor,
    se_x: torch.Tensor,
    se_y: torch.Tensor,
    sm_obs: torch.Tensor,
    qx_obs: torch.Tensor,
    qe_x: torch.Tensor,
    qm_obs: torch.Tensor,
    use_topdown: bool = True,
    tau_conf: float = 0.98,
    tau_contra: float = 0.25,
    temp: float = 1.8,
    tau_lpc: float = 0.36,
) -> dict[str, Any]:
    """Abstract noisy cluttered observations and solve rule induction via Top-Down vs Bottom-Up."""
    dev = vs.dev
    abs_d = _abstract_support_and_queries(
        abstractor, sx_obs, sy_obs, se_x, se_y, sm_obs, qx_obs, qe_x, qm_obs, dev
    )
    sx, sy, se, sm = abs_d["sx"], abs_d["sy"], abs_d["se"], abs_d["sm"]
    px, py = abs_d["px"], abs_d["py"]
    qx, qe, qm, q_sels = abs_d["qx"], abs_d["qe"], abs_d["qm"], abs_d["q_sels"]

    hyps, status_vs, _ = vs.build_atomic_compound_vs(sx, sy, se, sm, tau_contra=2.0, max_hyps=6)

    if not use_topdown:
        if not hyps or hyps[0].mm > 1 or hyps[0].err >= 0.25:
            return {"status": "CONTRADICTORY", "pred_qy": qx.clone(), "q_sels": q_sels, "abs": abs_d, "hyp": None}
        pred_qy = vs.rollout_hypotheses([hyps[0]], qx, qe, qm)[0]
        return {"status": "VERIFIED", "pred_qy": pred_qy, "q_sels": q_sels, "abs": abs_d, "hyp": hyps[0]}

    # Fast clean path when Bottom-Up already yields zero-mismatch clean solution
    if hyps and hyps[0].mm == 0 and hyps[0].err < 0.12:
        pred_qy = vs.rollout_hypotheses([hyps[0]], qx, qe, qm)[0]
        return {"status": "VERIFIED", "pred_qy": pred_qy, "q_sels": q_sels, "abs": abs_d, "hyp": hyps[0]}

    # Top-Down Predictive Coding over temperature-calibrated perceptual posteriors (px, py_cal)
    K, N, _ = sx.shape
    py_cal = F.softmax(torch.log(py.clamp(min=1e-7)) / temp, dim=-1)
    conf_x = px.max(dim=-1).values
    conf_y = py.max(dim=-1).values
    node_x_conf = conf_x.min(dim=-1, keepdim=True).values
    conf_cell = torch.minimum(node_x_conf, conf_y)
    sm_cell = sm.unsqueeze(-1).expand_as(conf_cell)
    high_conf = (conf_cell >= tau_conf) & sm_cell
    if int(high_conf.sum().item()) == 0:
        high_conf = sm_cell

    chg_hc = (sx != sy) & high_conf
    w_cell = torch.where(
        high_conf,
        torch.where(chg_hc, torch.full_like(conf_cell, 3.0), torch.ones_like(conf_cell)),
        torch.where(sm_cell, torch.full_like(conf_cell, 0.20), torch.zeros_like(conf_cell)),
    )

    qf = encode_phi_q(vs.wp, sx, se, sm)
    cm = eval_atomic_cond_mask_from_qf(vs.wp, qf, sm, vs.c_bank.unsqueeze(0).expand(K, -1, -1))
    act_probs = torch.stack(
        [eval_action_probs(vs.wp, sx, se, sm, vs.a_bank[ai : ai + 1].expand(K, -1)) for ai in range(vs.M_a)],
        dim=0,
    )  # (M_a, K, 8, 4, 4)

    # Vectorized atomic search across M_a x M_c
    x_oh = F.one_hot(sx.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
    cands: list[tuple[int, float, float, float, Hypothesis]] = []  # (mm_high, eff_lpc, raw_lpc, ce_high, hyp)

    # Pick top-5 actions ranked by high-confidence changed-cell fit + expected posterior NLL
    w_chg = chg_hc.float()
    if float(w_chg.sum().item()) < 1.0:
        w_chg = ((sx != sy) & sm_cell).float()
    act_scores = []
    for ai in range(vs.M_a):
        pa = act_probs[ai]
        nll_a = -torch.log((pa * py_cal).sum(dim=-1).clamp(min=1e-7))
        sc_a = float((nll_a * w_chg).sum().item() / w_chg.sum().clamp(min=1.0).item())
        act_scores.append((sc_a, ai))
    act_scores.sort(key=lambda x: x[0])
    top_actions = [ai for _, ai in act_scores[:5]]

    m_a_m = cm.permute(1, 0, 2).unsqueeze(-1).unsqueeze(-1)
    for ai in top_actions:
        pa = act_probs[ai]  # (K, 8, 4, 4)
        p_a = ((1.0 - m_a_m) * x_oh.unsqueeze(0) + m_a_m * pa.unsqueeze(0)).clamp(min=1e-7)
        mm_h, ce_h, l_pc = _pc_metrics(p_a, sy, py_cal, high_conf, w_cell)
        for ci in torch.topk((mm_h.float() * 100.0 + l_pc), k=min(3, vs.M_c), largest=False).indices.tolist():
            mm_v, ce_v, l_v = int(mm_h[ci].item()), float(ce_h[ci].item()), float(l_pc[ci].item())
            h_at = Hypothesis(
                kind="atomic", err=ce_v, mm=mm_v, c_bank_idx=ci, a_bank_idx=ai,
                z_c=vs.c_bank[ci].detach().cpu(), z_a=vs.a_bank[ai].detach().cpu(),
                desc=f"pc_atom(c={ci},a={ai})",
            )
            cands.append((mm_v, l_v, l_v, ce_v, h_at))

    # Full M_c vectorized Depth-2 compound scan (no atomic pruning, preserves AND_NOT & XOR!)
    idx_i_l, idx_j_l = torch.triu_indices(vs.M_c, vs.M_c, offset=1, device=dev)
    mi = cm[:, idx_i_l, :].permute(1, 0, 2)  # (P, K, 8)
    mj = cm[:, idx_j_l, :].permute(1, 0, 2)
    m_ij = mi * mj
    occam_margin = 0.06
    for ai in top_actions[:3]:
        pa = act_probs[ai]
        for op_id, n1, n2, mop in (
            (OP_AND, 0, 0, m_ij),
            (OP_AND, 0, 1, mi * (1.0 - mj)),
            (OP_AND, 1, 0, (1.0 - mi) * mj),
            (OP_OR, 0, 0, mi + mj - m_ij),
            (OP_XOR, 0, 0, mi + mj - 2.0 * m_ij),
        ):
            m_g = mop.unsqueeze(-1).unsqueeze(-1)
            p_g = ((1.0 - m_g) * x_oh.unsqueeze(0) + m_g * pa.unsqueeze(0)).clamp(min=1e-7)
            mm_h, ce_h, l_pc = _pc_metrics(p_g, sy, py_cal, high_conf, w_cell)
            pk = int((mm_h.float() * 100.0 + l_pc).argmin().item())
            ci = int(idx_i_l[pk].item())
            cj = int(idx_j_l[pk].item())
            mm_v, ce_v, l_v = int(mm_h[pk].item()), float(ce_h[pk].item()), float(l_pc[pk].item())
            expr = {
                "z_a": vs.a_bank[ai].detach().cpu(),
                "lits": [
                    {"z_c": vs.c_bank[ci].detach().cpu(), "neg": n1, "rel_mode": REL_SELF},
                    {"z_c": vs.c_bank[cj].detach().cpu(), "neg": n2, "rel_mode": REL_SELF},
                ],
                "ops": [op_id],
            }
            h_cp = Hypothesis(
                kind="compound", err=ce_v, mm=mm_v, a_bank_idx=ai, z_a=expr["z_a"], cond_expr=expr,
                desc=f"pc_comp({ci},{cj},op={op_id},a={ai})",
            )
            cands.append((mm_v, l_v + occam_margin, l_v, ce_v, h_cp))

    cands.sort(key=lambda x: (x[0], x[1]))
    top_hyps = [x for x in cands[:4]]

    # Uncertainty-aware input x flip check on low-confidence sx cells (fixes occluded condition attrs)
    low_x_pos = torch.nonzero((conf_x < tau_conf) & sm.unsqueeze(-1), as_tuple=False)
    best_tup = top_hyps[0]
    if low_x_pos.numel() > 0 and best_tup[0] > 0:
        confs = [float(conf_x[p[0], p[1], p[2]].item()) for p in low_x_pos]
        order = sorted(range(len(confs)), key=lambda i: confs[i])[:6]
        px_top2 = torch.topk(px, k=2, dim=-1).indices
        for _, _, _, _, h_cand in top_hyps:
            sx_try = sx.clone()
            cur_mm_t, _, cur_l_t = _eval_hyp_high_conf(vs, h_cand, sx_try, sy, se, sm, py_cal, high_conf, w_cell)
            flipped = False
            for idx_o in order:
                b_k, n_i, a_j = (int(v) for v in low_x_pos[idx_o].tolist())
                if float(px[b_k, n_i, a_j, int(px_top2[b_k, n_i, a_j, 1])].item()) < 0.12:
                    continue
                sx_alt = sx_try.clone()
                sx_alt[b_k, n_i, a_j] = px_top2[b_k, n_i, a_j, 1]
                mm_new, _, l_new = _eval_hyp_high_conf(vs, h_cand, sx_alt, sy, se, sm, py_cal, high_conf, w_cell)
                if (mm_new, l_new) < (cur_mm_t, cur_l_t):
                    sx_try = sx_alt
                    cur_mm_t, cur_l_t = mm_new, l_new
                    flipped = True
            if flipped:
                mm_f, ce_f, l_f = _eval_hyp_high_conf(vs, h_cand, sx_try, sy, se, sm, py_cal, high_conf, w_cell)
                eff_f = l_f + (occam_margin if h_cand.kind == "compound" else 0.0)
                if (mm_f, eff_f) < (best_tup[0], best_tup[1]):
                    best_tup = (mm_f, eff_f, l_f, ce_f, h_cand)

    best_mm_high, _, best_raw_lpc, best_ce_high, best_hyp = best_tup
    if best_mm_high > 1 or best_ce_high >= tau_contra or best_raw_lpc >= tau_lpc:
        return {"status": "CONTRADICTORY", "pred_qy": qx.clone(), "q_sels": q_sels, "abs": abs_d, "hyp": None}

    pred_qy = vs.rollout_hypotheses([best_hyp], qx, qe, qm)[0]
    return {"status": "VERIFIED", "pred_qy": pred_qy, "q_sels": q_sels, "abs": abs_d, "hyp": best_hyp}


@torch.no_grad()
def retrieve_raw_memory_single(
    abstractor: SceneAbstractor,
    mem: AssociativeMemorySpace,
    sx_obs: torch.Tensor,
    sy_obs: torch.Tensor,
    se_x: torch.Tensor,
    se_y: torch.Tensor,
    sm_obs: torch.Tensor,
    qx_obs: torch.Tensor,
    qe_x: torch.Tensor,
    qm_obs: torch.Tensor,
    top_k: int = 10,
    tau_verify: float = 0.16,
    tau_conf: float = 0.78,
) -> dict[str, Any]:
    """Abstract noisy cluttered observations -> R^96 search -> high-conf System-2 verification."""
    dev = mem.dev
    abs_d = _abstract_support_and_queries(
        abstractor, sx_obs, sy_obs, se_x, se_y, sm_obs, qx_obs, qe_x, qm_obs, dev
    )
    sx, sy, se, sm = abs_d["sx"], abs_d["sy"], abs_d["se"], abs_d["sm"]
    qx, qe, qm, q_sels = abs_d["qx"], abs_d["qe"], abs_d["qm"], abs_d["q_sels"]
    py = abs_d["py"]

    q_enc = mem.encode_examples(sx, sy, se, sm)
    idxs, _ = mem.distance_search(q_enc["coord"][0], top_k=top_k, weights=(1.0, 1.0, 1.0))
    top_ids = [int(i) for i in idxs.tolist()]
    cand_hyps = [mem.entries[i].hypothesis for i in top_ids]

    node_x_conf = abs_d["px"].max(dim=-1).values.min(dim=-1, keepdim=True).values
    conf_cell = torch.minimum(node_x_conf, py.max(dim=-1).values)
    sm_cell = sm.unsqueeze(-1).expand_as(conf_cell)
    high_conf = (conf_cell >= tau_conf) & sm_cell
    if int(high_conf.sum().item()) == 0:
        high_conf = sm_cell
    chg_hc = (sx != sy) & high_conf
    w_cell = torch.where(
        high_conf,
        torch.where(chg_hc, torch.full_like(conf_cell, 3.0), torch.ones_like(conf_cell)),
        torch.where(sm_cell, torch.full_like(conf_cell, 0.25), torch.zeros_like(conf_cell)),
    )

    best_score = (10**9, 1e9, 1e9, -1)
    for k_idx, h in enumerate(cand_hyps):
        if h.kind in ("atomic", "compound"):
            mm_h, ce_h, l_pc = _eval_hyp_high_conf(mem.vs, h, sx, sy, se, sm, py, high_conf, w_cell)
        else:
            mms, ces = mem._eval_hyps_support_error([h], sx, sy, se, sm)
            mm_h, ce_h, l_pc = mms[0], ces[0], ces[0]
        if (mm_h, ce_h, l_pc) < best_score[:3]:
            best_score = (mm_h, ce_h, l_pc, k_idx)

    best_mm, best_ce, _, best_k = best_score
    if best_mm > 1 or best_ce >= max(tau_verify + 0.10, 0.26):
        return {"status": "NO_MATCH", "mem_id": -1, "pred_qy": qx.clone(), "q_sels": q_sels, "abs": abs_d}

    pred_qy = mem.vs.rollout_hypotheses([cand_hyps[best_k]], qx, qe, qm)[0]
    return {"status": "VERIFIED", "mem_id": top_ids[best_k], "pred_qy": pred_qy, "q_sels": q_sels, "abs": abs_d}


@torch.no_grad()
def retrieve_raw_memory_chain(
    abstractor: SceneAbstractor,
    mem: AssociativeMemorySpace,
    sx_obs: torch.Tensor,
    sy_obs: torch.Tensor,
    se_x: torch.Tensor,
    se_y: torch.Tensor,
    sm_obs: torch.Tensor,
    qx_obs: torch.Tensor,
    qe_x: torch.Tensor,
    qm_obs: torch.Tensor,
    pair_budget: int = 64,
    tau_verify: float = 0.16,
) -> dict[str, Any]:
    """Abstract noisy cluttered observations -> Phase 9 2-hop spreading activation & System-2."""
    abs_d = _abstract_support_and_queries(
        abstractor, sx_obs, sy_obs, se_x, se_y, sm_obs, qx_obs, qe_x, qm_obs, mem.dev
    )
    res = mem.retrieve_and_verify_chain(
        abs_d["sx"], abs_d["sy"], abs_d["se"], abs_d["sm"],
        abs_d["qx"], abs_d["qe"], abs_d["qm"],
        use_spreading=True,
        pair_budget=pair_budget,
        tau_verify=tau_verify,
    )
    res["q_sels"] = abs_d["q_sels"]
    res["abs"] = abs_d
    return res
