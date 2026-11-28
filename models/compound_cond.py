"""Phase 5 Milestone 5A (Task 5-2): Differentiable Compound Condition Reasoner.

Reuses frozen Phase 2 `ProtoMindV2` (`GraphWorldPredictor` + `phi` + 1-step System-2) as the
1-step condition-perceiver & action simulator, adding:
- Frozen `g15` decoupled primitives (`encode_phi_q`, `eval_atomic_cond_mask_from_qf`,
  `apply_rel_prop_soft`, `combine_logic_masks_soft`, `eval_action_probs`, `blend_mask_and_action`).
- `CompoundCondProposer`: System-1 neural proposer emitting `z_a_pred`, 8 `(z_c, neg, rel)` literal
  proposals, and `op_logits (SINGLE, AND, OR, XOR)`.
- `CompoundLogicReasoner`: unsupervised procedural memory + bitpacked exact Depth 1..3 hierarchical
  verified search -> `is_contra` gate and serializable `CondExpr` dicts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.compound_logic import (
    NUM_OPS,
    NUM_REL_MODES,
    OP_AND,
    OP_OR,
    OP_SINGLE,
    OP_XOR,
    REL_SELF,
)
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.graph_common import (
    GraphPairDiffEncoder,
    embed_graph_edges,
    graph_exact_accuracy,
    predict_graph_from_logits,
)
from models.multistep_wm import _SlotCrossBlock, _contrast_minmax, _kmeans_farthest_point
from models.protomind_v2 import ProtoMindV2, _weighted_support_ce


def encode_phi_q(
    wp: nn.Module,
    x: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute frozen `wp.q_cond_map(wp.phi(x, edges, node_mask)[0])` -> `(B, N, D)`."""
    phi_x, _ = wp.phi(x, edges, node_mask)
    return wp.q_cond_map(phi_x)


def eval_atomic_cond_mask_from_qf(
    wp: nn.Module,
    q_f: torch.Tensor,
    node_mask: torch.Tensor,
    z_c: torch.Tensor,
) -> torch.Tensor:
    """Evaluate 64D atomic `z_c` (`(B, 64)` or `(B, M, 64)`) against cached `q_f` `(B, N, D)`."""
    d_model = q_f.shape[-1]
    mask_f = node_mask.bool().float()
    c_cond = wp.cond_net(z_c)
    w_c = wp.cond_w(c_cond)
    if z_c.ndim == 2:
        w = w_c.unsqueeze(1)  # (B, 1, D)
        dot = (q_f * w).sum(dim=-1, keepdim=True) * (d_model ** -0.5)
        raw = wp.cond_head(torch.cat([q_f, q_f * w, dot], dim=-1)).squeeze(-1)
        return torch.sigmoid(raw) * mask_f
    # Batched multi-prototype mode: (B, M, N)
    M = z_c.shape[1]
    q = q_f.unsqueeze(1).expand(-1, M, -1, -1)
    w = w_c.unsqueeze(2).expand(-1, -1, q_f.shape[1], -1)
    dot = (q * w).sum(dim=-1, keepdim=True) * (d_model ** -0.5)
    raw = wp.cond_head(torch.cat([q, q * w, dot], dim=-1)).squeeze(-1)
    return torch.sigmoid(raw) * mask_f.unsqueeze(1)


def _compute_all_rel_modes(
    m: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Stack all `11` 1-hop relation propagations along new dim `-2` -> `(..., 11, N)`."""
    mask_b = node_mask.bool()
    N = m.shape[-1]
    m_act = m * mask_b.float()
    eye = torch.eye(N, dtype=torch.bool, device=edges.device)
    m2 = mask_b.unsqueeze(-1) & mask_b.unsqueeze(-2) & (~eye)
    clean_e = torch.where(m2, edges, torch.zeros_like(edges))

    outs = [m_act]
    # 1..4: incoming edge u -> v where m[u]
    for e in range(1, 5):
        adj = ((clean_e == e).float()) * m_act.unsqueeze(-1)
        outs.append(adj.amax(dim=-2) * mask_b.float())
    # 5..8: outgoing edge v -> w where m[w]
    for e in range(1, 5):
        adj = ((clean_e == e).float()) * m_act.unsqueeze(-2)
        outs.append(adj.amax(dim=-1) * mask_b.float())
    # 9: any incoming edge
    adj_any = (clean_e > 0).float()
    outs.append((adj_any * m_act.unsqueeze(-1)).amax(dim=-2) * mask_b.float())
    # 10: any outgoing edge
    outs.append((adj_any * m_act.unsqueeze(-2)).amax(dim=-1) * mask_b.float())
    return torch.stack(outs, dim=-2)


def apply_rel_prop_soft(
    m: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    rel_mode_or_probs: int | torch.Tensor,
) -> torch.Tensor:
    """Differentiable 1-hop propagation for hard `int` or soft `(..., 11)` relation probabilities."""
    mask_b = node_mask.bool()
    m_act = m * mask_b.float()
    if isinstance(rel_mode_or_probs, int):
        if rel_mode_or_probs == REL_SELF:
            return m_act
        N = m.shape[-1]
        eye = torch.eye(N, dtype=torch.bool, device=edges.device)
        m2 = mask_b.unsqueeze(-1) & mask_b.unsqueeze(-2) & (~eye)
        clean_e = torch.where(m2, edges, torch.zeros_like(edges))
        if 1 <= rel_mode_or_probs <= 4:
            return (((clean_e == rel_mode_or_probs).float()) * m_act.unsqueeze(-1)).amax(dim=-2) * mask_b.float()
        if 5 <= rel_mode_or_probs <= 8:
            return (((clean_e == (rel_mode_or_probs - 4)).float()) * m_act.unsqueeze(-2)).amax(dim=-1) * mask_b.float()
        if rel_mode_or_probs == 9:
            return (((clean_e > 0).float()) * m_act.unsqueeze(-1)).amax(dim=-2) * mask_b.float()
        if rel_mode_or_probs == 10:
            return (((clean_e > 0).float()) * m_act.unsqueeze(-2)).amax(dim=-1) * mask_b.float()
        raise ValueError(f"Unknown rel_mode={rel_mode_or_probs}")

    stack = _compute_all_rel_modes(m_act, edges, mask_b)  # (..., 11, N)
    return (rel_mode_or_probs.unsqueeze(-1) * stack).sum(dim=-2) * mask_b.float()


def eval_literal_soft(
    wp: nn.Module,
    q_f: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    z_c: torch.Tensor,
    neg: int | torch.Tensor,
    rel_mode_or_probs: int | torch.Tensor,
) -> torch.Tensor:
    """Evaluate differentiable literal `(z_c, neg, rel_mode)` -> `(B, N)` in `[0, 1]`."""
    m = eval_atomic_cond_mask_from_qf(wp, q_f, node_mask, z_c)
    mr = apply_rel_prop_soft(m, edges, node_mask, rel_mode_or_probs)
    mask_f = node_mask.bool().float()
    if isinstance(neg, int):
        return ((1.0 - mr) if neg else mr) * mask_f
    neg_v = neg.unsqueeze(-1)
    return (neg_v * (1.0 - mr) + (1.0 - neg_v) * mr) * mask_f


def combine_logic_masks_soft(
    m1: torch.Tensor,
    m2: torch.Tensor,
    op_or_probs: int | torch.Tensor,
    node_mask: torch.Tensor,
) -> torch.Tensor:
    """Differentiable `SINGLE / AND / OR / XOR` mask combination on `[0, 1]^N`."""
    mask_f = node_mask.bool().float()
    if isinstance(op_or_probs, int):
        if op_or_probs == OP_SINGLE:
            return m1 * mask_f
        if op_or_probs == OP_AND:
            return (m1 * m2) * mask_f
        if op_or_probs == OP_OR:
            return (m1 + m2 - m1 * m2) * mask_f
        if op_or_probs == OP_XOR:
            return (m1 + m2 - 2.0 * m1 * m2) * mask_f
        raise ValueError(f"Unknown op={op_or_probs}")

    m_and = m1 * m2
    m_or = m1 + m2 - m_and
    m_xor = m1 + m2 - 2.0 * m_and
    stacked = torch.stack([m1, m_and, m_or, m_xor], dim=-2)  # (..., 4, N)
    return (op_or_probs.unsqueeze(-1) * stacked).sum(dim=-2) * mask_f


def eval_action_probs(
    wp: nn.Module,
    x: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    z_a: torch.Tensor,
) -> torch.Tensor:
    """Run decoupled frozen `wp` Stage-2 action head ONLY -> `p_act (B, N, 4, 4)`."""
    h0 = wp.embed(x, node_mask=node_mask)
    c_act = wp.act_net(z_a)
    e_feats = embed_graph_edges(edges)
    mask_f = node_mask.bool().unsqueeze(-1).float()
    z2 = h0
    for blk in wp.stage2_blocks:
        z2 = blk(z2, e_feats, cond=c_act, node_mask=node_mask)
    z2 = wp.stage2_out_norm(z2) * mask_f
    x_oh = F.one_hot(x.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
    act_logits = wp.out_head(z2).view(*x.shape[:2], NUM_ATTRS, ATTR_CARD) + wp.copy_bias * x_oh
    return F.softmax(act_logits, dim=-1)


def blend_mask_and_action(
    x: torch.Tensor,
    m_cond: torch.Tensor,
    p_act: torch.Tensor,
) -> torch.Tensor:
    """Decoupled probability-space blend matching `GraphWorldPredictor` -> log-probs `(B, N, 4, 4)`."""
    x_oh = F.one_hot(x.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
    cm = m_cond.unsqueeze(-1).unsqueeze(-1)
    p_out = ((1.0 - cm) * x_oh + cm * p_act).clamp(min=1e-7)
    return torch.log(p_out)


@torch.no_grad()
def eval_cond_expr_mask(
    wp: nn.Module,
    q_f: torch.Tensor,
    edges: torch.Tensor,
    node_mask: torch.Tensor,
    expr: dict,
) -> torch.Tensor:
    """Evaluate a serialized `CondExpr` dict `{lits: [(z_c, neg, rel_mode), ...], ops: [...]}` -> `(B, N)`."""
    B = q_f.shape[0]
    dev = q_f.device
    lits = expr["lits"]
    ops = expr["ops"]
    z0 = lits[0]["z_c"].to(dev).unsqueeze(0).expand(B, -1)
    cur = eval_literal_soft(wp, q_f, edges, node_mask, z0, int(lits[0]["neg"]), int(lits[0]["rel_mode"]))
    for idx, op in enumerate(ops):
        zk = lits[idx + 1]["z_c"].to(dev).unsqueeze(0).expand(B, -1)
        nxt = eval_literal_soft(wp, q_f, edges, node_mask, zk, int(lits[idx + 1]["neg"]), int(lits[idx + 1]["rel_mode"]))
        cur = combine_logic_masks_soft(cur, nxt, int(op), node_mask)
    return cur


def _score_action_ce(
    p_act: torch.Tensor,
    sy: torch.Tensor,
    sx: torch.Tensor,
    sm: torch.Tensor,
) -> torch.Tensor:
    """Mean cross-entropy of `p_act (..., K, N, 4, 4)` on changed cells `(sx != sy)`."""
    chg = (sx != sy) & sm.bool().unsqueeze(-1)
    target = sy.long().clamp(0, ATTR_CARD - 1)
    if chg.ndim == p_act.ndim - 1:
        pass
    # Expand sx/sy/chg across candidate dim 0 if needed
    while target.ndim < p_act.ndim - 1:
        target = target.unsqueeze(0)
        chg = chg.unsqueeze(0)
    log_p = torch.log(p_act.clamp(min=1e-7))
    nll = -log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    chg_f = chg.expand_as(nll).float()
    return (nll * chg_f).sum(dim=(-3, -2, -1)) / chg_f.sum(dim=(-3, -2, -1)).clamp(min=1.0)


class CompoundCondProposer(nn.Module):
    """System-1 neural proposer for action `z_a`, 8 atomic literal slots, and logic operator priors."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        edge_rank: int = 32,
        n_slots: int = 8,
        n_slot_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_half = d_model // 2
        self.n_slots = n_slots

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
        self.chg_emb = nn.Embedding(2, d_model)
        self.phi_proj = nn.Linear(d_model, d_model)
        self.tok_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.action_head = nn.Sequential(
            nn.Linear(6 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, self.d_half),
        )
        self.slot_init = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.slot_blocks = nn.ModuleList(
            [_SlotCrossBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff) for _ in range(n_slot_layers)]
        )
        self.norm_slots = nn.LayerNorm(d_model)
        self.lit_zc_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, self.d_half))
        self.lit_neg_head = nn.Linear(d_model, 1)
        self.lit_rel_head = nn.Linear(d_model, NUM_REL_MODES)
        self.op_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, NUM_OPS))
        self.compound_head = nn.Linear(d_model, 1)

    def forward(
        self,
        phi_sx: torch.Tensor,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, K, N, _ = sx.shape
        D = self.d_model
        xf = sx.reshape(B * K, N, NUM_ATTRS)
        yf = sy.reshape(B * K, N, NUM_ATTRS)
        ef = se.reshape(B * K, N, N)
        mf = sm.reshape(B * K, N).bool()

        h_nodes, summ = self.pair_enc(xf, yf, ef, mf)  # (B*K, N, D), (B*K, D)
        chg_node = ((xf != yf).any(dim=-1) & mf).float().unsqueeze(-1)
        unc_node = ((~(xf != yf).any(dim=-1)) & mf).float().unsqueeze(-1)
        a_ctx = _contrast_minmax(h_nodes, chg_node, unc_node, B, K, use_minmax=True)  # (B, 5D)
        s_ctx = summ.view(B, K, D).mean(dim=1)
        z_a_pred = self.action_head(torch.cat([a_ctx, s_ctx], dim=-1))

        chg_id = ((xf != yf).any(dim=-1) & mf).long()
        kv_tok = self.tok_fuse(torch.cat([self.phi_proj(phi_sx), h_nodes], dim=-1)) + self.chg_emb(chg_id)
        kv_tok = kv_tok.view(B, K * N, D)
        kv_mask = mf.view(B, K * N)

        slots = self.slot_init.expand(B, -1, -1)
        for blk in self.slot_blocks:
            slots = blk(slots, kv_tok, kv_mask)
        slots = self.norm_slots(slots)

        slot_mean = slots.mean(dim=1)
        return {
            "z_a_pred": z_a_pred,
            "lit_z_c": self.lit_zc_head(slots),               # (B, n_slots, 64)
            "lit_neg_logits": self.lit_neg_head(slots).squeeze(-1),  # (B, n_slots)
            "lit_rel_logits": self.lit_rel_head(slots),       # (B, n_slots, 11)
            "op_logits": self.op_head(slot_mean),             # (B, 4)
            "is_compound_logit": self.compound_head(slot_mean).squeeze(-1),
        }


class CompoundLogicReasoner(nn.Module):
    """Frozen `ProtoMindV2` + `CompoundCondProposer` + bitpacked Depth 1..3 verified logic search."""

    def __init__(
        self,
        pm: ProtoMindV2,
        n_slots: int = 8,
        n_slot_layers: int = 2,
    ) -> None:
        super().__init__()
        self.pm = pm
        for p in self.pm.parameters():
            p.requires_grad_(False)
        self.pm.eval()

        D = pm.d_model
        cfg = pm.cfg
        self.d_model = D
        self.d_half = D // 2
        self.proposer = CompoundCondProposer(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=2,
            edge_rank=cfg.edge_rank,
            n_slots=n_slots,
            n_slot_layers=n_slot_layers,
        )
        self.register_buffer("proc_c_bank", torch.zeros((0, self.d_half)))
        self.register_buffer("proc_a_bank", torch.zeros((0, self.d_half)))

    def train(self, mode: bool = True) -> "CompoundLogicReasoner":
        super().train(mode)
        self.pm.eval()
        return self

    @torch.no_grad()
    def build_procedural_memory(
        self,
        z_clean: torch.Tensor,
        n_c: int = 48,
        n_a: int = 24,
    ) -> None:
        """Build unsupervised `(proc_c_bank, proc_a_bank)` centroids from clean 1-step `pm` vectors."""
        dev = self.proc_c_bank.device
        z_dev = z_clean.to(dev)
        self.proc_c_bank = _kmeans_farthest_point(z_dev[:, : self.d_half], n_c, iters=30)
        self.proc_a_bank = _kmeans_farthest_point(z_dev[:, self.d_half :], n_a, iters=30)

    @torch.no_grad()
    def build_behavioral_memory(
        self,
        z_exemplars: torch.Tensor,
        err_exemplars: torch.Tensor,
        probe_x: torch.Tensor,
        probe_edges: torch.Tensor,
        probe_mask: torch.Tensor,
        min_count: int = 4,
        max_c: int = 24,
        max_a: int = 18,
        c_agree_thresh: float = 0.92,
    ) -> None:
        """Unsupervised behavioral medoid consolidation from verified `pm` exemplars (zero rule_id labels)."""
        dev = self.proc_c_bank.device
        wp = self.pm.world_predictor
        px = probe_x.to(dev)
        pe = probe_edges.to(dev)
        pmask = probe_mask.bool().to(dev)
        P, N, _ = px.shape

        # Sort exemplars by ascending support error so lowest-error medoids anchor clusters
        order = torch.argsort(err_exemplars)
        z_sorted = z_exemplars[order]
        e_sorted = err_exemplars[order].tolist()

        # 1. Condition behavioral medoids via greedy Hamming-agreement clustering on probe graphs
        qf = encode_phi_q(wp, px, pe, pmask)
        c_masks_list: list[torch.Tensor] = []
        for s in range(0, len(z_sorted), 256):
            zc_b = z_sorted[s : s + 256, : self.d_half].to(dev)
            mc = (eval_atomic_cond_mask_from_qf(wp, qf, pmask, zc_b.unsqueeze(0).expand(P, -1, -1)) >= 0.5).permute(1, 0, 2)
            c_masks_list.append((mc & pmask.unsqueeze(0)).reshape(len(zc_b), P * N))
        c_masks_all = torch.cat(c_masks_list, dim=0)  # (M, P*N) bool
        den_nodes = float(pmask.sum().item())

        c_clusters: list[tuple[int, torch.Tensor, torch.Tensor]] = []  # (count, medoid_mask, medoid_zc)
        for i in range(len(z_sorted)):
            m_i = c_masks_all[i]
            zc_i = z_sorted[i, : self.d_half]
            placed = False
            if c_clusters:
                med_stack = torch.stack([cl[1] for cl in c_clusters], dim=0)
                active_f = pmask.reshape(1, P * N)
                agree = (((med_stack == m_i.unsqueeze(0)) | (~active_f)).sum(dim=1).float() - (~active_f).sum().float()) / max(1.0, den_nodes)
                best_cl = int(agree.argmax().item())
                if float(agree[best_cl].item()) >= c_agree_thresh:
                    cnt, m_med, v_med = c_clusters[best_cl]
                    c_clusters[best_cl] = (cnt + 1, m_med, v_med)
                    placed = True
            if not placed:
                c_clusters.append((1, m_i, zc_i))

        c_clusters.sort(key=lambda x: -x[0])
        kept_c = [cl[2] for cl in c_clusters if cl[0] >= min_count][:max_c]
        if not kept_c:
            kept_c = [cl[2] for cl in c_clusters[:max_c]]

        # 2. Action behavioral medoids by exact action signature on first min(8, P) probe graphs
        Pa = min(8, P)
        a_groups: dict[bytes, tuple[int, float, torch.Tensor]] = {}
        for s in range(0, len(z_sorted), 256):
            za_b = z_sorted[s : s + 256, self.d_half :].to(dev)
            bc = len(za_b)
            pa = eval_action_probs(
                wp,
                px[:Pa].unsqueeze(0).expand(bc, Pa, N, NUM_ATTRS).reshape(bc * Pa, N, NUM_ATTRS),
                pe[:Pa].unsqueeze(0).expand(bc, Pa, N, N).reshape(bc * Pa, N, N),
                pmask[:Pa].unsqueeze(0).expand(bc, Pa, N).reshape(bc * Pa, N),
                za_b.unsqueeze(1).expand(bc, Pa, self.d_half).reshape(bc * Pa, self.d_half),
            ).argmax(dim=-1).view(bc, Pa, N, NUM_ATTRS)
            pa = torch.where(pmask[:Pa].unsqueeze(0).unsqueeze(-1), pa, torch.zeros_like(pa)).cpu().numpy()
            for i in range(bc):
                key = pa[i].tobytes()
                prev = a_groups.get(key)
                if prev is None:
                    a_groups[key] = (1, e_sorted[s + i], z_sorted[s + i, self.d_half :].clone())
                else:
                    cnt, be, bv = prev
                    if e_sorted[s + i] < be:
                        be, bv = e_sorted[s + i], z_sorted[s + i, self.d_half :].clone()
                    a_groups[key] = (cnt + 1, be, bv)

        a_sorted = sorted(a_groups.values(), key=lambda x: -x[0])
        kept_a = [x[2] for x in a_sorted if x[0] >= min_count][:max_a]
        if not kept_a:
            kept_a = [x[2] for x in a_sorted[:max_a]]

        self.proc_c_bank = torch.stack(kept_c, dim=0).to(dev)
        self.proc_a_bank = torch.stack(kept_a, dim=0).to(dev)

    def load_procedural_memory(self, c_bank: torch.Tensor, a_bank: torch.Tensor) -> None:
        dev = next(self.proposer.parameters()).device
        self.proc_c_bank = c_bank.to(dev)
        self.proc_a_bank = a_bank.to(dev)

    def propose(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, K, N, _ = sx.shape
        with torch.no_grad():
            phi_sx, _ = self.pm.world_predictor.phi(
                sx.reshape(B * K, N, NUM_ATTRS), se.reshape(B * K, N, N), sm.reshape(B * K, N).bool()
            )
        return self.proposer(phi_sx, sx, sy, se, sm)

    @torch.no_grad()
    def _solve_one_step_pm(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        se: torch.Tensor,
        sm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, N, _ = sx.shape
        T = self.pm.default_steps
        hyp = self.pm._induce_hypotheses(sx, sy, se, sm)
        errs, _, _, err_vec, _ = self.pm._verify_hypotheses(hyp, sx, sy, se, sm, detach_predictor=True)
        prev_min = errs.min(dim=1).values
        for _ in range(1, T):
            gate = torch.tanh(F.softplus(self.pm.err_gate_scale) * prev_min.unsqueeze(-1).unsqueeze(-1))
            hyp = hyp + gate * self.pm.hyp_refine(hyp + self.pm.err_fb_proj(err_vec).unsqueeze(1))
            errs, _, _, err_vec, _ = self.pm._verify_hypotheses(hyp, sx, sy, se, sm, detach_predictor=True)
            prev_min = errs.min(dim=1).values
        best_m = errs.argmin(dim=1)
        z_best = hyp[torch.arange(B, device=sx.device), best_m]

        z_exp = z_best.unsqueeze(1).expand(-1, K, -1).reshape(B * K, self.d_model)
        lg = self.pm.world_predictor(sx.reshape(B * K, N, NUM_ATTRS), se.reshape(B * K, N, N), sm.reshape(B * K, N).bool(), z_exp)
        lg = lg.view(B, K, N, NUM_ATTRS, ATTR_CARD)
        pred = predict_graph_from_logits(lg, sm)
        sup_err = _weighted_support_ce(lg, sy, sx, sm)
        sup_acc = graph_exact_accuracy(pred, sy, sm).mean(dim=1)
        return z_best, sup_err, sup_acc

    @torch.no_grad()
    def _verify_expr_support(
        self,
        q_f_sup: torch.Tensor,
        sx_i: torch.Tensor,
        sy_i: torch.Tensor,
        se_i: torch.Tensor,
        sm_i: torch.Tensor,
        p_act_sup: torch.Tensor,
        expr: dict,
    ) -> tuple[float, float]:
        cm = eval_cond_expr_mask(self.pm.world_predictor, q_f_sup, se_i, sm_i, expr)
        lg = blend_mask_and_action(sx_i, cm, p_act_sup)
        pred = predict_graph_from_logits(lg, sm_i)
        acc = float(graph_exact_accuracy(pred, sy_i, sm_i).mean().item())
        err = float(_weighted_support_ce(lg.unsqueeze(0), sy_i.unsqueeze(0), sx_i.unsqueeze(0), sm_i.unsqueeze(0))[0].item())
        return acc, err

    @torch.no_grad()
    def _solve_single_episode_compound(
        self,
        sx_i: torch.Tensor,
        sy_i: torch.Tensor,
        se_i: torch.Tensor,
        sm_i: torch.Tensor,
        prop_i: dict[str, torch.Tensor],
        z_pm_i: torch.Tensor,
        max_lits: int,
        tau_halt: float,
        use_proc_mem: bool,
    ) -> tuple[dict, float, float, int]:
        wp = self.pm.world_predictor
        dev = sx_i.device
        K, N, _ = sx_i.shape
        q_f_sup = encode_phi_q(wp, sx_i, se_i, sm_i.bool())  # (K, N, D)

        # 1. Rank & deduplicate candidate action vectors by exact predicted action output on `sx_i`
        za_cands = [prop_i["z_a_pred"], z_pm_i[self.d_half :]]
        if use_proc_mem and self.proc_a_bank.shape[0] > 0:
            for j in range(self.proc_a_bank.shape[0]):
                za_cands.append(self.proc_a_bank[j])
        za_stack = torch.stack(za_cands, dim=0)  # (C_a, 64)
        C_a = za_stack.shape[0]
        p_act_all = eval_action_probs(
            wp,
            sx_i.unsqueeze(0).expand(C_a, K, N, NUM_ATTRS).reshape(C_a * K, N, NUM_ATTRS),
            se_i.unsqueeze(0).expand(C_a, K, N, N).reshape(C_a * K, N, N),
            sm_i.unsqueeze(0).expand(C_a, K, N).reshape(C_a * K, N),
            za_stack.unsqueeze(1).expand(C_a, K, self.d_half).reshape(C_a * K, self.d_half),
        ).view(C_a, K, N, NUM_ATTRS, ATTR_CARD)
        a_ces = _score_action_ce(p_act_all, sy_i, sx_i, sm_i)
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

        # 2. Candidate atomic condition vectors: crisp `proc_c_bank` medoids ONLY (fallback to proposer if empty)
        if use_proc_mem and self.proc_c_bank.shape[0] > 0:
            zc_mat = self.proc_c_bank
        else:
            zc_mat = prop_i["lit_z_c"]
        m_atom_soft = eval_atomic_cond_mask_from_qf(
            wp, q_f_sup, sm_i.bool(), zc_mat.unsqueeze(0).expand(K, -1, -1)
        ).permute(1, 0, 2)  # (C_c, K, N)
        m_atom_bool = (m_atom_soft >= 0.5) & sm_i.bool().unsqueeze(0)

        # Neural proposer priors for clean tie-breaking (cosine + neg_logp + rel_logp + op_logp)
        op_logp = F.log_softmax(prop_i["op_logits"], dim=-1)  # (4,)
        neg_logp = torch.stack([F.logsigmoid(-prop_i["lit_neg_logits"]), F.logsigmoid(prop_i["lit_neg_logits"])], dim=-1)  # (S, 2)
        rel_logp = F.log_softmax(prop_i["lit_rel_logits"], dim=-1)  # (S, 11)
        cos_mat = torch.matmul(
            F.normalize(zc_mat, dim=-1),
            F.normalize(prop_i["lit_z_c"], dim=-1).T,
        )  # (C_c, S)

        best_acc = -1.0
        best_err = 1e6
        best_depth = 1
        best_expr: dict = {
            "z_a": za_stack[top_a_idx[0]].detach().clone(),
            "lits": [{"z_c": zc_mat[0].detach().clone(), "neg": 0, "rel_mode": REL_SELF}],
            "ops": [],
        }

        total_bits = K * N
        weights = (torch.ones(total_bits, dtype=torch.int64, device=dev) << torch.arange(total_bits, dtype=torch.int64, device=dev))
        sm_flat = sm_i.bool().reshape(-1)

        # Deduplicate base atomic masks ONCE on active support nodes `sm_i`
        seen_atom: dict[bytes, int] = {}
        uniq_atom_idx: list[int] = []
        for ci in range(m_atom_bool.shape[0]):
            key = (m_atom_bool[ci].reshape(-1) & sm_flat).detach().cpu().numpy().tobytes()
            if key not in seen_atom:
                seen_atom[key] = ci
                uniq_atom_idx.append(ci)

        # Precompute rel propagation + per-(ci, nv, rm) literal prior
        rel_expanded: list[tuple[int, torch.Tensor]] = []
        for ci in uniq_atom_idx:
            stack_rm = (_compute_all_rel_modes(m_atom_bool[ci].float(), se_i, sm_i.bool()) >= 0.5).reshape(K, NUM_REL_MODES, N)
            rel_expanded.append((ci, stack_rm))

        for ai in top_a_idx:
            z_a = za_stack[ai]
            p_act = p_act_all[ai]
            pred_a = p_act.argmax(dim=-1)
            pos = ((sx_i != sy_i) & sm_i.bool().unsqueeze(-1)).any(dim=-1)
            eq_x = ((pred_a == sx_i) | (~sm_i.bool().unsqueeze(-1))).all(dim=-1)
            neg = sm_i.bool() & (~pos) & (~eq_x)

            pn_flat = (pos | neg).reshape(-1)
            pos_flat = pos.reshape(-1)
            neg_flat = neg.reshape(-1)
            pos_u = int((pos_flat.long() * weights).sum().item())
            neg_u = int((neg_flat.long() * weights).sum().item())

            # Deduplicate expanded literals on pn_flat by parsimony cost (rel == 0 strictly cheaper, tie-break via lit_prior)
            best_by_mask: dict[int, tuple[float, int, int, int, float]] = {}
            for ci, stack_rm in rel_expanded:
                c_cos = cos_mat[ci]  # (S,)
                for rm in range(NUM_REL_MODES):
                    mr = stack_rm[:, rm, :].reshape(-1)
                    rel_lp = rel_logp[:, rm]
                    for nv in (0, 1):
                        lit_vec = ((~mr) & sm_flat) if nv else (mr & sm_flat)
                        u_pn = int(((lit_vec & pn_flat).long() * weights).sum().item())
                        lp = float((c_cos + 0.4 * neg_logp[:, nv] + 0.4 * rel_lp).max().item())
                        dedup_cost = (2.0 if rm > 0 else 0.0) + 0.01 * nv - 0.1 * lp
                        prev = best_by_mask.get(u_pn)
                        if prev is None or dedup_cost < prev[0]:
                            best_by_mask[u_pn] = (dedup_cost, ci, nv, rm, lp)

            c_u64 = torch.tensor(list(best_by_mask.keys()), dtype=torch.int64, device=dev)
            c_meta = list(best_by_mask.values())  # (dedup_cost, ci, nv, rm, lp)
            c_rel = torch.tensor([m[3] for m in c_meta], dtype=torch.long, device=dev)
            c_neg = torch.tensor([m[2] for m in c_meta], dtype=torch.float32, device=dev)
            c_prior = torch.tensor([m[4] for m in c_meta], dtype=torch.float32, device=dev)

            def _make_expr(entries: list[tuple[int, int, int]], ops_list: list[int]) -> dict:
                return {
                    "z_a": z_a.detach().clone(),
                    "lits": [{"z_c": zc_mat[ci].detach().clone(), "neg": int(nv), "rel_mode": int(rm)} for ci, nv, rm in entries],
                    "ops": list(ops_list),
                }

            def _try_cands(cands: list[tuple[float, int, dict]]) -> bool:
                nonlocal best_acc, best_err, best_depth, best_expr
                if not cands:
                    return False
                cands.sort(key=lambda x: -x[0])
                for _, dep, expr in cands[:4]:
                    acc, err = self._verify_expr_support(q_f_sup, sx_i, sy_i, se_i, sm_i, p_act, expr)
                    if (acc * 1e4 - err) > (best_acc * 1e4 - best_err):
                        best_acc, best_err, best_depth, best_expr = acc, err, dep, expr
                    if best_acc > 0.999 and best_err < tau_halt:
                        return True
                return False

            hit1 = ((c_u64 & pos_u) == pos_u) & ((c_u64 & neg_u) == 0)

            # Tier 1: Depth-1 rel == 0 (single / neg)
            h1_r0 = (hit1 & (c_rel == 0)).nonzero(as_tuple=True)[0]
            if len(h1_r0) > 0:
                t1_cands = [
                    (float(c_prior[idx1].item()) + 0.4 * float(op_logp[OP_SINGLE].item()) - 0.1 * float(c_neg[idx1].item()), 1, _make_expr([(c_meta[idx1][1], c_meta[idx1][2], 0)], []))
                    for idx1 in h1_r0.tolist()
                ]
                if _try_cands(t1_cands):
                    return best_expr, best_err, best_acc, best_depth

            # Helper to collect top-2 exact Depth-2 pairs per operator over a subset `sub_idx`
            def _collect_depth2(sub_idx: torch.Tensor, rel_penalty: float = 0.0) -> list[tuple[float, int, dict]]:
                if len(sub_idx) < 2:
                    return []
                u_sub = c_u64[sub_idx]
                pr_sub = c_prior[sub_idx]
                rp_sub = (c_rel[sub_idx] > 0).float()
                out_cands: list[tuple[float, int, dict]] = []

                def _emit_op(mat_ok: torch.Tensor, g1_base: torch.Tensor, g2_base: torch.Tensor, op_id: int, op_bias: float = 0.0) -> None:
                    ii, jj = mat_ok.nonzero(as_tuple=True)
                    keep = ii < jj
                    if not bool(keep.any()):
                        return
                    ii, jj = ii[keep], jj[keep]
                    g1, g2 = g1_base[ii], g2_base[jj]
                    if rel_penalty == 0.0:
                        sc = 0.4 * op_logp[op_id] + 0.5 * (c_prior[g1] + c_prior[g2]) - op_bias
                    else:
                        sc = 0.4 * op_logp[op_id] + 0.5 * (c_prior[g1] + c_prior[g2]) - rel_penalty * ((c_rel[g1] > 0).float() + (c_rel[g2] > 0).float()) - op_bias
                    top_k = torch.argsort(sc, descending=True)[:2]
                    for tk in top_k.tolist():
                        i1, i2 = int(g1[tk].item()), int(g2[tk].item())
                        m1, m2 = c_meta[i1], c_meta[i2]
                        out_cands.append((float(sc[tk].item()), 2, _make_expr([(m1[1], m1[2], m1[3]), (m2[1], m2[2], m2[3])], [op_id])))

                # AND
                m_pos = (u_sub & pos_u) == pos_u
                if bool(m_pos.any()):
                    sub_p = sub_idx[m_pos]
                    up = u_sub[m_pos]
                    ok_and = (torch.bitwise_and(up.unsqueeze(1), up.unsqueeze(0)) & neg_u) == 0
                    if bool(ok_and.any()):
                        _emit_op(ok_and, sub_p, sub_p, OP_AND)
                # OR
                m_neg = (u_sub & neg_u) == 0
                if bool(m_neg.any()):
                    sub_n = sub_idx[m_neg]
                    un = u_sub[m_neg]
                    ok_or = (torch.bitwise_or(un.unsqueeze(1), un.unsqueeze(0)) & pos_u) == pos_u
                    if bool(ok_or.any()):
                        _emit_op(ok_or, sub_n, sub_n, OP_OR)
                # XOR
                ok_xor = (torch.bitwise_xor(u_sub.unsqueeze(1), u_sub.unsqueeze(0)) & (pos_u | neg_u)) == pos_u
                if bool(ok_xor.any()):
                    _emit_op(ok_xor, sub_idx, sub_idx, OP_XOR, op_bias=0.08)
                return out_cands

            # Tier 2: Unified Depth-1 rel > 0 and Depth-2 rel == 0 (fair ranking without neg penalty!)
            t2_cands: list[tuple[float, int, dict]] = []
            h1_rel = (hit1 & (c_rel > 0)).nonzero(as_tuple=True)[0]
            for idx1 in h1_rel.tolist():
                m1 = c_meta[idx1]
                sc1 = -0.3 + float(c_prior[idx1].item()) + 0.4 * float(op_logp[OP_SINGLE].item())
                t2_cands.append((sc1, 1, _make_expr([(m1[1], m1[2], m1[3])], [])))
            idx_r0 = (c_rel == 0).nonzero(as_tuple=True)[0]
            t2_cands.extend(_collect_depth2(idx_r0, rel_penalty=0.0))
            if _try_cands(t2_cands):
                return best_expr, best_err, best_acc, best_depth

            # Tier 3: Depth-2 with rel > 0 across all deduplicated literals
            all_idx = torch.arange(len(c_u64), dtype=torch.long, device=dev)
            t3_cands = _collect_depth2(all_idx, rel_penalty=0.15)
            if _try_cands(t3_cands):
                return best_expr, best_err, best_acc, best_depth

            # Tier 4: Depth-3 zero-shot hierarchical search (only when max_lits >= 3 & unsolved at Depth 1..2)
            if max_lits >= 3 and len(c_u64) >= 3:
                top_n = min(44, len(c_u64))
                rank_lit = -2.0 * (c_rel > 0).float() + c_prior
                ord_lit = torch.argsort(rank_lit, descending=True)[:top_n]
                u_s = c_u64[ord_lit]
                tri = torch.triu(torch.ones((top_n, top_n), dtype=torch.bool, device=dev), diagonal=1)
                ri, rj = tri.nonzero(as_tuple=True)
                p_g1, p_g2 = ord_lit[ri], ord_lit[rj]
                p_sc = 0.5 * (c_prior[p_g1] + c_prior[p_g2]) - 0.15 * ((c_rel[p_g1] > 0).float() + (c_rel[p_g2] > 0).float())
                m_all_ops = (
                    (OP_AND, torch.bitwise_and(u_s[ri], u_s[rj])),
                    (OP_OR, torch.bitwise_or(u_s[ri], u_s[rj])),
                    (OP_XOR, torch.bitwise_xor(u_s[ri], u_s[rj])),
                )
                d3_cands: list[tuple[float, int, dict]] = []
                for op1, p_u in m_all_ops:
                    for op2, comb_fn in ((OP_AND, torch.bitwise_and), (OP_OR, torch.bitwise_or), (OP_XOR, torch.bitwise_xor)):
                        c3 = comb_fn(p_u.unsqueeze(1), c_u64.unsqueeze(0))
                        ok3 = ((c3 & pos_u) == pos_u) & ((c3 & neg_u) == 0)
                        if bool(ok3.any()):
                            pi, lk = ok3.nonzero(as_tuple=True)
                            sc = p_sc[pi] + 0.5 * c_prior[lk] - 0.15 * (c_rel[lk] > 0).float() - (0.08 if op1 == OP_XOR else 0.0) - (0.08 if op2 == OP_XOR else 0.0)
                            bk = int(sc.argmax().item())
                            i1, i2, i3 = int(p_g1[pi[bk]].item()), int(p_g2[pi[bk]].item()), int(lk[bk].item())
                            m1, m2, m3 = c_meta[i1], c_meta[i2], c_meta[i3]
                            d3_cands.append((float(sc[bk].item()), 3, _make_expr([(m1[1], m1[2], m1[3]), (m2[1], m2[2], m2[3]), (m3[1], m3[2], m3[3])], [op1, op2])))
                if _try_cands(d3_cands):
                    return best_expr, best_err, best_acc, best_depth

        # Unsolved fallback: verify best minimum-error single literal if best_acc < 0
        if best_acc < 0.0:
            best_acc, best_err = self._verify_expr_support(q_f_sup, sx_i, sy_i, se_i, sm_i, p_act_all[top_a_idx[0]], best_expr)
        return best_expr, best_err, best_acc, best_depth

    @torch.no_grad()
    def solve(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        query_x: torch.Tensor,
        query_edges: torch.Tensor,
        query_mask: torch.Tensor,
        max_lits: int = 3,
        tau_halt: float = 0.05,
        tau_contra: float = 0.25,
        use_proc_mem: bool = True,
    ) -> dict[str, torch.Tensor | list[dict]]:
        """Solve compound logic episodes `(single / neg / rel / AND / OR / NOR / NAND / XOR / depth3)`."""
        B, K, N, _ = support_x.shape
        dev = support_x.device
        wp = self.pm.world_predictor

        # Fast Depth-1 primitive check via frozen ProtoMindV2 (also preserves sharp probability mixture logits)
        o_pm = self.pm(
            support_x,
            support_y,
            support_edges,
            support_mask,
            query_x,
            query_edges,
            query_mask,
            use_memory=False,
        )
        best_m = o_pm["hyp_errs"].argmin(dim=1)
        z_pm = o_pm["hyp_slots"][torch.arange(B, device=dev), best_m]
        z_exp = z_pm.unsqueeze(1).expand(-1, K, -1).reshape(B * K, self.d_model)
        lg0 = wp(
            support_x.reshape(B * K, N, NUM_ATTRS),
            support_edges.reshape(B * K, N, N),
            support_mask.reshape(B * K, N).bool(),
            z_exp,
        ).view(B, K, N, NUM_ATTRS, ATTR_CARD)
        err0 = _weighted_support_ce(lg0, support_y, support_x, support_mask)
        acc0 = graph_exact_accuracy(predict_graph_from_logits(lg0, support_mask), support_y, support_mask).mean(dim=1)
        halted = ((acc0 > 0.999) & (err0 < tau_halt)) | ((acc0 >= 0.65) & (err0 < 0.045))

        best_err = err0.clone()
        best_acc = acc0.clone()
        pred_depth = torch.ones((B,), dtype=torch.long, device=dev)
        best_exprs: list[dict] = [
            {
                "z_a": z_pm[i, self.d_half :].detach().clone(),
                "lits": [{"z_c": z_pm[i, : self.d_half].detach().clone(), "neg": 0, "rel_mode": REL_SELF}],
                "ops": [],
            }
            for i in range(B)
        ]

        unsolved = (~halted).nonzero(as_tuple=True)[0].tolist()
        if unsolved:
            props = self.propose(support_x, support_y, support_edges, support_mask)
            for i in unsolved:
                prop_i = {k: v[i] for k, v in props.items()}
                expr, err_i, acc_i, dep_i = self._solve_single_episode_compound(
                    support_x[i],
                    support_y[i],
                    support_edges[i],
                    support_mask[i],
                    prop_i,
                    z_pm[i],
                    max_lits=max_lits,
                    tau_halt=tau_halt,
                    use_proc_mem=use_proc_mem,
                )
                if (acc_i * 1e4 - err_i) > (float(best_acc[i].item()) * 1e4 - float(best_err[i].item())):
                    best_acc[i] = acc_i
                    best_err[i] = err_i
                    pred_depth[i] = dep_i
                    best_exprs[i] = expr

        # Execute winning expressions on query boards, using g15 probability mixture on halted primitive rules
        q_f_q = encode_phi_q(wp, query_x, query_edges, query_mask.bool())
        z_a_q = torch.stack([e["z_a"].to(dev) for e in best_exprs], dim=0)
        p_act_q = eval_action_probs(wp, query_x, query_edges, query_mask.bool(), z_a_q)
        cm_q = torch.cat(
            [eval_cond_expr_mask(wp, q_f_q[i : i + 1], query_edges[i : i + 1], query_mask[i : i + 1].bool(), best_exprs[i]) for i in range(B)],
            dim=0,
        )
        query_logits = blend_mask_and_action(query_x, cm_q, p_act_q)
        query_logits = torch.where(halted.view(B, 1, 1, 1), o_pm["query_logits"], query_logits)
        query_pred = predict_graph_from_logits(query_logits, query_mask)
        is_contra = best_err >= tau_contra

        return {
            "query_pred": query_pred,
            "query_logits": query_logits,
            "best_err": best_err,
            "best_sup_acc": best_acc,
            "is_contra": is_contra,
            "pred_depth": pred_depth,
            "best_exprs": best_exprs,
        }
