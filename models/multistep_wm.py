"""Phase 4 Milestone 4A: Multi-step Working Memory (`MultiStepWorkingMemory`).

Reuses a frozen `ProtoMindV2` (`GraphWorldPredictor` + `phi` + 1-step induction/System-2)
as the 1-step simulator and condition-perceiver, adding:
- `MultiStepProposer`: per-attribute & global contrastive candidate step generator (`M_cand=10`).
- `ProgressCritic`: transition scorer evaluating `(cur_x -> next_x)` progress toward `target_y`.
- `MultiStepWorkingMemory`: beam scratchpad rolling out and verifying 1..L-step chains on supports
  before executing the winning verified program on `query_x`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.graph_common import (
    GraphPairDiffEncoder,
    graph_exact_accuracy,
    predict_graph_from_logits,
)
from models.protomind_v2 import ProtoMindV2, _weighted_support_ce


def _contrast_minmax(
    h: torch.Tensor,
    chg: torch.Tensor,
    unc: torch.Tensor,
    batch_size: int,
    k_sup: int,
    use_minmax: bool = True,
) -> torch.Tensor:
    """Contrastive mean (+ optional set-intersection minmax) pooling averaged over `K` supports."""
    bk, n_nodes, dim = h.shape
    pos = (h * chg).sum(dim=1) / chg.sum(dim=1).clamp(min=1.0)
    neg = (h * unc).sum(dim=1) / unc.sum(dim=1).clamp(min=1.0)
    ctx = torch.cat([pos, neg, pos - neg], dim=-1)  # (B*K, 3D)
    if use_minmax:
        big = 1e4
        h_all = h.view(batch_size, k_sup * n_nodes, dim)
        c_all = chg.view(batch_size, k_sup * n_nodes, 1) > 0.5
        u_all = unc.view(batch_size, k_sup * n_nodes, 1) > 0.5
        min_pos = h_all.masked_fill(~c_all, big).min(dim=1).values
        max_neg = h_all.masked_fill(~u_all, -big).max(dim=1).values
        min_pos = torch.where(c_all.any(dim=1), min_pos, torch.zeros_like(min_pos))
        max_neg = torch.where(u_all.any(dim=1), max_neg, torch.zeros_like(max_neg))
        mm = torch.cat([min_pos, max_neg], dim=-1).unsqueeze(1).expand(batch_size, k_sup, 2 * dim).reshape(bk, 2 * dim)
        ctx = torch.cat([ctx, mm], dim=-1)
    return ctx.view(batch_size, k_sup, -1).mean(dim=1)


def _kmeans_farthest_point(x: torch.Tensor, k: int, iters: int = 30) -> torch.Tensor:
    """Deterministic farthest-point cosine k-means returning raw-scale cluster centroids `(k_eff, D)`."""
    if x.shape[0] == 0:
        return x
    k_eff = min(k, int(x.shape[0]))
    xn = F.normalize(x, dim=-1)
    chosen = [xn[0]]
    min_d = 1.0 - (xn @ chosen[0])
    for _ in range(1, k_eff):
        nxt = int(min_d.argmax().item())
        chosen.append(xn[nxt])
        min_d = torch.minimum(min_d, 1.0 - (xn @ chosen[-1]))
    centroids = torch.stack(chosen, dim=0)
    for _ in range(iters):
        assign = (xn @ centroids.T).argmax(dim=1)
        new_c = []
        for idx_k in range(k_eff):
            mk = assign == idx_k
            new_c.append(F.normalize(x[mk].mean(dim=0), dim=-1) if bool(mk.any()) else centroids[idx_k])
        centroids = torch.stack(new_c, dim=0)
    assign = (xn @ centroids.T).argmax(dim=1)
    return torch.stack(
        [x[assign == idx_k].mean(dim=0) if bool((assign == idx_k).any()) else centroids[idx_k] for idx_k in range(k_eff)],
        dim=0,
    )


class _SlotCrossBlock(nn.Module):
    """Permutation-invariant slot cross-attention over entity transition tokens + inter-slot competition."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.norm_f = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, slots: torch.Tensor, kv_tok: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(slots)
        kv = self.norm_kv(kv_tok)
        slots = slots + self.cross_attn(q, kv, kv, key_padding_mask=~kv_mask, need_weights=False)[0]
        s_n = self.norm_s(slots)
        slots = slots + self.self_attn(s_n, s_n, s_n, need_weights=False)[0]
        slots = slots + self.ffn(self.norm_f(slots))
        return slots


class MultiStepProposer(nn.Module):
    """Propose `M_cand = NUM_ATTRS * k_attr + k_slot = 20` step hypotheses for `(cur_x -> target_y)`."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 3,
        edge_rank: int = 32,
        k_attr: int = 1,
        k_slot: int = 16,
        n_slot_layers: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_half = d_model // 2
        self.k_attr = k_attr
        self.k_slot = k_slot
        self.n_slot_layers = n_slot_layers
        self.n_attr = NUM_ATTRS * k_attr
        self.n_minmax = self.n_attr
        self.num_cands = self.n_attr + k_slot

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
        self.attr_cond_proj = nn.Sequential(
            nn.Linear(5 * d_model + NUM_ATTRS, d_model),
            nn.GELU(),
            nn.Linear(d_model, k_attr * self.d_half),
        )
        self.attr_act_proj = nn.Sequential(
            nn.Linear(3 * d_model + NUM_ATTRS, d_model),
            nn.GELU(),
            nn.Linear(d_model, k_attr * self.d_half),
        )
        self.node_kv_proj = nn.Sequential(
            nn.Linear(3 * d_model + NUM_ATTRS, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, k_slot, d_model) * 0.02)
        self.slot_blocks = nn.ModuleList([_SlotCrossBlock(d_model, n_heads, d_ff) for _ in range(n_slot_layers)])
        self.slot_cond_out = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, self.d_half))
        self.slot_act_out = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, self.d_half))

    def _minmax_branch(
        self,
        phi_s: torch.Tensor,
        h_d: torch.Tensor,
        chg: torch.Tensor,
        unc: torch.Tensor,
        tag: torch.Tensor,
        cond_proj: nn.Module,
        act_proj: nn.Module,
        batch_size: int,
        k_sup: int,
        n_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_ctx = _contrast_minmax(phi_s, chg, unc, batch_size, k_sup, use_minmax=True)
        a_ctx = _contrast_minmax(h_d, chg, unc, batch_size, k_sup, use_minmax=False)
        c_vec = cond_proj(torch.cat([c_ctx, tag], dim=-1)).view(batch_size, self.k_attr, self.d_half)
        a_vec = act_proj(torch.cat([a_ctx, tag], dim=-1)).view(batch_size, self.k_attr, self.d_half)
        hyp = torch.cat([c_vec, a_vec], dim=-1)
        has_pos = chg.view(batch_size, k_sup, n_nodes).sum(dim=(1, 2)) > 0.5
        valid = has_pos.unsqueeze(1).expand(batch_size, self.k_attr)
        return hyp, valid

    def forward(
        self,
        phi_s: torch.Tensor,
        phi_t: torch.Tensor,
        cur_x: torch.Tensor,
        target_y: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cand_z (B, M_cand, D), cand_valid (B, M_cand))`."""
        B, K, N, _ = cur_x.shape
        xf = cur_x.reshape(B * K, N, NUM_ATTRS)
        yf = target_y.reshape(B * K, N, NUM_ATTRS)
        ef = edges.reshape(B * K, N, N)
        mf = mask.reshape(B * K, N).bool()

        h_d, _ = self.pair_enc(xf, yf, ef, mf)  # (B*K, N, D)

        hyps: list[torch.Tensor] = []
        valids: list[torch.Tensor] = []
        eye_a = torch.eye(NUM_ATTRS, device=cur_x.device, dtype=phi_s.dtype)

        # Branch 1: per-attr (4 * k_attr)
        for a in range(NUM_ATTRS):
            diff_a = xf[..., a].long() != yf[..., a].long()
            chg_a = (diff_a & mf).unsqueeze(-1).float()
            unc_a = ((~diff_a) & mf).unsqueeze(-1).float()
            a_oh = eye_a[a].unsqueeze(0).expand(B, -1)
            hyp, val = self._minmax_branch(
                phi_s, h_d, chg_a, unc_a, a_oh, self.attr_cond_proj, self.attr_act_proj, B, K, N
            )
            hyps.append(hyp)
            valids.append(val)

        # Branch 2: Slot cross-attention over entity transition tokens (incl. target phi_t)
        diff_ind = (xf.long() != yf.long()).float()
        kv_tok = self.node_kv_proj(torch.cat([phi_s, phi_t, h_d, diff_ind], dim=-1)).view(B, K * N, self.d_model)
        kv_mask = mask.view(B, K * N).bool()
        kv_tok = kv_tok * kv_mask.unsqueeze(-1).to(kv_tok.dtype)
        slots = self.slot_queries.expand(B, self.k_slot, self.d_model)
        for blk in self.slot_blocks:
            slots = blk(slots, kv_tok, kv_mask)
        slot_h = torch.cat([self.slot_cond_out(slots), self.slot_act_out(slots)], dim=-1)
        slot_v = torch.ones((B, self.k_slot), dtype=torch.bool, device=cur_x.device)

        cand_z = torch.cat(hyps + [slot_h], dim=1)       # (B, M_cand, D)
        cand_valid = torch.cat(valids + [slot_v], dim=1) # (B, M_cand)
        return cand_z, cand_valid


class ProgressCritic(nn.Module):
    """Score candidate 1-step transition `(cur_x -> next_x)` toward `target_y`."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        edge_rank: int = 32,
    ) -> None:
        super().__init__()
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
        self.head = nn.Sequential(
            nn.Linear(d_model + 7, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        cur_x: torch.Tensor,
        next_x: torch.Tensor,
        target_y: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return scalar progress logits `(B,)` ranking candidate `next_x` closer to `target_y`."""
        B, K, N, _ = cur_x.shape
        xf = cur_x.reshape(B * K, N, NUM_ATTRS)
        nf = next_x.reshape(B * K, N, *next_x.shape[3:])
        yf = target_y.reshape(B * K, N, NUM_ATTRS)
        ef = edges.reshape(B * K, N, N)
        mf = mask.reshape(B * K, N).bool()

        _, summ = self.pair_enc(yf, nf, ef, mf)
        summ = summ.view(B, K, -1).mean(dim=1)  # (B, D)

        active_f = mf.view(B, K, N, 1).float()
        den_cells = (active_f.sum(dim=(1, 2, 3)) * float(NUM_ATTRS)).clamp(min=1.0)
        hamm_before = (((cur_x.long() != target_y.long()).float() * active_f).sum(dim=(1, 2, 3))) / den_cells
        if next_x.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            diff_after = (next_x.long() != target_y.long()).float()
            diff_step = (next_x.long() != cur_x.long()).float()
            n_hard_diff_after = diff_after
            is_noop = ((next_x.long() == cur_x.long()) | (~mask.bool().unsqueeze(-1))).all(dim=(-2, -1)).float().mean(dim=1)
        else:
            y_oh = F.one_hot(target_y.long().clamp(0, ATTR_CARD - 1), ATTR_CARD).float()
            x_oh = F.one_hot(cur_x.long().clamp(0, ATTR_CARD - 1), ATTR_CARD).float()
            diff_after = 0.5 * torch.abs(next_x - y_oh).sum(dim=-1)
            diff_step = 0.5 * torch.abs(next_x - x_oh).sum(dim=-1)
            n_hard_diff_after = diff_after
            is_noop = (1.0 - (diff_step * active_f).amax(dim=(-2, -1)).mean(dim=1)).clamp(0.0, 1.0)

        hamm_after = (diff_after * active_f).sum(dim=(1, 2, 3)) / den_cells
        hamm_drop = hamm_before - hamm_after
        nattr_before = (((cur_x.long() != target_y.long()).float() * active_f).sum(dim=(1, 2)) > 0.5).float().mean(dim=-1)
        nattr_after = ((n_hard_diff_after * active_f).sum(dim=(1, 2)) > 0.25).float().mean(dim=-1)
        step_chg_frac = (diff_step * active_f).sum(dim=(1, 2, 3)) / den_cells

        feats = torch.stack(
            [hamm_before, hamm_after, hamm_drop, nattr_before, nattr_after, step_chg_frac, is_noop],
            dim=-1,
        )
        return self.head(torch.cat([summ, feats], dim=-1)).squeeze(-1)


class MultiStepWorkingMemory(nn.Module):
    """Frozen `ProtoMindV2` + `MultiStepProposer` + `ProgressCritic` beam-search scratchpad."""

    def __init__(
        self,
        pm: ProtoMindV2,
        n_proposer_layers: int = 3,
        n_critic_layers: int = 2,
        k_attr: int = 1,
        k_slot: int = 16,
        n_slot_layers: int = 3,
    ) -> None:
        super().__init__()
        self.pm = pm
        for p in self.pm.parameters():
            p.requires_grad_(False)
        self.pm.eval()

        D = pm.d_model
        cfg = pm.cfg
        self.d_model = D
        self.proposer = MultiStepProposer(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=n_proposer_layers,
            edge_rank=cfg.edge_rank,
            k_attr=k_attr,
            k_slot=k_slot,
            n_slot_layers=n_slot_layers,
        )
        if len(self.proposer.pair_enc.blocks) == len(self.pm.pair_enc.blocks):
            try:
                self.proposer.pair_enc.load_state_dict(self.pm.pair_enc.state_dict())
            except RuntimeError:
                pass
        self.critic = ProgressCritic(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=n_critic_layers,
            edge_rank=cfg.edge_rank,
        )
        self.register_buffer("proc_c_bank", torch.zeros((0, D // 2)))
        self.register_buffer("proc_a_bank", torch.zeros((0, D // 2)))
        self.register_buffer("proc_a_dom", torch.zeros((0,), dtype=torch.long))

    @torch.no_grad()
    def build_procedural_memory(
        self,
        z_clean: torch.Tensor,
        probe_x: torch.Tensor,
        probe_edges: torch.Tensor,
        probe_mask: torch.Tensor,
        n_c: int = 48,
        n_a: int = 24,
    ) -> None:
        """Build unsupervised `(C_bank, A_bank)` procedural centroids and behavioral attribute tags."""
        dev = self.proc_c_bank.device
        half = self.d_model // 2
        z_dev = z_clean.to(dev)
        c_bank = _kmeans_farthest_point(z_dev[:, :half], n_c, iters=30)
        a_bank = _kmeans_farthest_point(z_dev[:, half:], n_a, iters=30)

        px = probe_x.to(dev)
        pe = probe_edges.to(dev)
        pm = probe_mask.to(dev)
        bp = px.shape[0]
        a_hist = torch.zeros((a_bank.shape[0], NUM_ATTRS), device=dev)
        c_stride = max(1, c_bank.shape[0] // 8)
        for k in range(a_bank.shape[0]):
            for ci in range(0, c_bank.shape[0], c_stride):
                zk = torch.cat([c_bank[ci : ci + 1].expand(bp, half), a_bank[k : k + 1].expand(bp, half)], dim=-1)
                _, pn = self.rollout_step(px, pe, pm, zk)
                a_hist[k] += ((pn != px) & pm.bool().unsqueeze(-1)).float().sum(dim=(0, 1))
        a_dom = a_hist.argmax(dim=-1)
        self.proc_c_bank = c_bank
        self.proc_a_bank = a_bank
        self.proc_a_dom = a_dom

    def load_procedural_memory(self, c_bank: torch.Tensor, a_bank: torch.Tensor, a_dom: torch.Tensor) -> None:
        """Load saved procedural memory banks onto module device."""
        dev = next(self.critic.parameters()).device
        self.proc_c_bank = c_bank.to(dev)
        self.proc_a_bank = a_bank.to(dev)
        self.proc_a_dom = a_dom.to(device=dev, dtype=torch.long)

    def train(self, mode: bool = True) -> "MultiStepWorkingMemory":
        super().train(mode)
        self.pm.eval()
        return self

    def propose_candidates(
        self,
        cur_x: torch.Tensor,
        target_y: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute frozen `phi(cur_x)` & `phi(target_y)` and return `(cand_z (B, M_cand, D), cand_valid (B, M_cand))`."""
        B, K, N, _ = cur_x.shape
        ef = edges.reshape(B * K, N, N)
        mf = mask.reshape(B * K, N).bool()
        with torch.no_grad():
            phi_s, _ = self.pm.world_predictor.phi(cur_x.reshape(B * K, N, NUM_ATTRS), ef, mf)
            phi_t, _ = self.pm.world_predictor.phi(target_y.reshape(B * K, N, NUM_ATTRS), ef, mf)
        return self.proposer(phi_s, phi_t, cur_x, target_y, edges, mask)

    @torch.no_grad()
    def _induce_masked_frozen(
        self,
        bx: torch.Tensor,
        by: torch.Tensor,
        be: torch.Tensor,
        bm: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Frozen `ProtoMindV2` contrastive induction with explicit don't-care masking, returning top-2 `(B, 2, D)`."""
        B, K, N, _ = bx.shape
        M = self.pm.num_hyps
        d_half = self.pm.d_model // 2
        xf = bx.reshape(B * K, N, NUM_ATTRS)
        yf = by.reshape(B * K, N, NUM_ATTRS)
        ef = be.reshape(B * K, N, N)
        mf = bm.reshape(B * K, N).bool()
        chg = (pos_mask.reshape(B * K, N) & mf).unsqueeze(-1).float()
        unc = (neg_mask.reshape(B * K, N) & mf).unsqueeze(-1).float()

        phi_s, _ = self.pm.world_predictor.phi(xf, ef, mf)
        h_d, _ = self.pm.pair_enc(xf, yf, ef, mf)

        def _contrast(h: torch.Tensor) -> torch.Tensor:
            pos = (h * chg).sum(dim=1) / chg.sum(dim=1).clamp(min=1.0)
            neg = (h * unc).sum(dim=1) / unc.sum(dim=1).clamp(min=1.0)
            return torch.cat([pos, neg, pos - neg], dim=-1)

        cond_ctx = _contrast(phi_s)
        if self.pm.induct_pool == "minmax":
            Dm = phi_s.shape[-1]
            big = 1e4
            ph = phi_s.view(B, K * N, Dm)
            c_all = chg.view(B, K * N, 1) > 0.5
            u_all = unc.view(B, K * N, 1) > 0.5
            min_pos = ph.masked_fill(~c_all, big).min(dim=1).values
            max_neg = ph.masked_fill(~u_all, -big).max(dim=1).values
            min_pos = torch.where(c_all.any(dim=1), min_pos, torch.zeros_like(min_pos))
            max_neg = torch.where(u_all.any(dim=1), max_neg, torch.zeros_like(max_neg))
            mm = torch.cat([min_pos, max_neg], dim=-1).unsqueeze(1).expand(B, K, 2 * Dm).reshape(B * K, 2 * Dm)
            cond_ctx = torch.cat([cond_ctx, mm], dim=-1)

        c_h = self.pm.cond_ctx_proj(cond_ctx).view(B, K, M, d_half).mean(dim=1)
        a_h = self.pm.act_ctx_proj(_contrast(h_d)).view(B, K, M, d_half).mean(dim=1)
        hyps = torch.cat([c_h, a_h], dim=-1)  # (B, M, D)

        eval_m = (pos_mask | neg_mask) & bm.bool()
        sx_e = bx.unsqueeze(1).expand(B, M, K, N, NUM_ATTRS).reshape(B * M * K, N, NUM_ATTRS)
        se_e = be.unsqueeze(1).expand(B, M, K, N, N).reshape(B * M * K, N, N)
        sm_e = bm.unsqueeze(1).expand(B, M, K, N).reshape(B * M * K, N)
        cz_e = hyps.unsqueeze(2).expand(B, M, K, self.pm.d_model).reshape(B * M * K, self.pm.d_model)
        lg = self.pm.world_predictor(sx_e, se_e, sm_e, cz_e).view(B, M, K, N, NUM_ATTRS, ATTR_CARD)
        tgt = by.unsqueeze(1).expand(B, M, K, N, NUM_ATTRS)
        ce = F.cross_entropy(lg.reshape(-1, ATTR_CARD), tgt.reshape(-1).long(), reduction="none").view(
            B, M, K, N, NUM_ATTRS
        )
        w = torch.where(pos_mask.unsqueeze(1), 2.0, 1.0) * eval_m.unsqueeze(1).float()
        err = (ce * w.unsqueeze(-1)).sum(dim=(-3, -2, -1)) / (w.sum(dim=(-2, -1)).clamp(min=1e-6) * float(NUM_ATTRS))
        k_ret = min(2, M)
        top_idx = err.topk(k_ret, dim=1, largest=False).indices
        return hyps.gather(1, top_idx.unsqueeze(-1).expand(B, k_ret, self.pm.d_model))

    @torch.no_grad()
    def _factored_subgoal_proposals(
        self,
        bx: torch.Tensor,
        by: torch.Tensor,
        be: torch.Tensor,
        bm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-attr (`0..3`) and don't-care masked `(attr,val)`/`(attr,delta)` (`4..59`) frozen proposals."""
        Na, K, N, _ = bx.shape
        D = self.d_model
        dev = bx.device
        m_val_slots = NUM_ATTRS * ATTR_CARD * 2       # 32
        m_delta_slots = NUM_ATTRS * (ATTR_CARD - 1) * 2  # 24
        m_sub = NUM_ATTRS + m_val_slots + m_delta_slots  # 60
        cz_sub = torch.zeros((Na, m_sub, D), device=dev)
        cv_sub = torch.zeros((Na, m_sub), dtype=torch.bool, device=dev)

        a_bi: list[int] = []
        a_sl: list[int] = []
        a_y: list[torch.Tensor] = []

        m_bi: list[int] = []
        m_sl: list[int] = []
        m_y: list[torch.Tensor] = []
        m_pos: list[torch.Tensor] = []
        m_neg: list[torch.Tensor] = []

        diff_all = (bx != by) & bm.unsqueeze(-1)
        n_diff_attr = diff_all.any(dim=(1, 2)).sum(dim=-1)

        for bi in range(Na):
            seen_masks: set[tuple[int, bytes]] = set()
            for a in range(NUM_ATTRS):
                da_mask = diff_all[bi, :, :, a]
                tot_a = int(da_mask.sum().item())
                if tot_a == 0:
                    continue
                neg_a = (~da_mask) & bm[bi].bool()
                if int(n_diff_attr[bi].item()) >= 2:
                    y_sub = bx[bi].clone()
                    y_sub[:, :, a] = by[bi, :, :, a]
                    a_bi.append(bi)
                    a_sl.append(a)
                    a_y.append(y_sub)
                    seen_masks.add((a, da_mask.detach().cpu().numpy().tobytes()))

                ya = by[bi, :, :, a]
                for v in range(ATTR_CARD):
                    mv = da_mask & (ya == v)
                    cnt = int(mv.sum().item())
                    if 0 < cnt < tot_a:
                        key = (a, mv.detach().cpu().numpy().tobytes())
                        if key not in seen_masks:
                            seen_masks.add(key)
                            y_sub = bx[bi].clone()
                            y_sub[:, :, a] = torch.where(mv, ya, bx[bi, :, :, a])
                            m_bi.append(bi)
                            m_sl.append(NUM_ATTRS + (a * ATTR_CARD + v) * 2)
                            m_y.append(y_sub)
                            m_pos.append(mv)
                            m_neg.append(neg_a)

                delta = (ya - bx[bi, :, :, a]) % ATTR_CARD
                for d_idx, d_val in enumerate(range(1, ATTR_CARD)):
                    md = da_mask & (delta == d_val)
                    cnt = int(md.sum().item())
                    if 0 < cnt < tot_a:
                        key = (a, md.detach().cpu().numpy().tobytes())
                        if key not in seen_masks:
                            seen_masks.add(key)
                            y_sub = bx[bi].clone()
                            y_sub[:, :, a] = torch.where(md, ya, bx[bi, :, :, a])
                            m_bi.append(bi)
                            m_sl.append(NUM_ATTRS + m_val_slots + (a * (ATTR_CARD - 1) + d_idx) * 2)
                            m_y.append(y_sub)
                            m_pos.append(md)
                            m_neg.append(neg_a)

        if a_bi:
            t_bi = torch.tensor(a_bi, dtype=torch.long, device=dev)
            t_sl = torch.tensor(a_sl, dtype=torch.long, device=dev)
            t_py = torch.stack(a_y, dim=0)
            z_out = []
            for s in range(0, len(t_bi), 128):
                sb = t_bi[s : s + 128]
                zp, _, _ = self.solve_one_step(bx[sb], t_py[s : s + 128], be[sb], bm[sb])
                z_out.append(zp)
            cz_sub[t_bi, t_sl] = torch.cat(z_out, dim=0)
            cv_sub[t_bi, t_sl] = True

        if m_bi:
            t_bi = torch.tensor(m_bi, dtype=torch.long, device=dev)
            t_sl = torch.tensor(m_sl, dtype=torch.long, device=dev)
            t_py = torch.stack(m_y, dim=0)
            t_pos = torch.stack(m_pos, dim=0)
            t_neg = torch.stack(m_neg, dim=0)
            z_out2 = []
            for s in range(0, len(t_bi), 128):
                sb = t_bi[s : s + 128]
                zp2 = self._induce_masked_frozen(
                    bx[sb], t_py[s : s + 128], be[sb], bm[sb], t_pos[s : s + 128], t_neg[s : s + 128]
                )
                z_out2.append(zp2)
            z_pairs = torch.cat(z_out2, dim=0)  # (P, k_ret, D)
            for off in range(z_pairs.shape[1]):
                cz_sub[t_bi, t_sl + off] = z_pairs[:, off]
                cv_sub[t_bi, t_sl + off] = True

        return cz_sub, cv_sub

    def rollout_step(
        self,
        cur_x: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply frozen `GraphWorldPredictor` on `(B, ..., N, ...)` boards for hypothesis `z (B, D)`."""
        if cur_x.ndim == 4:
            B, K, N, _ = cur_x.shape
            xf = cur_x.reshape(B * K, N, NUM_ATTRS)
            ef = edges.reshape(B * K, N, N)
            mf = mask.reshape(B * K, N).bool()
            zf = z.unsqueeze(1).expand(B, K, self.d_model).reshape(B * K, self.d_model)
            logits = self.pm.world_predictor(xf, ef, mf, zf).view(B, K, N, NUM_ATTRS, ATTR_CARD)
            next_hard = predict_graph_from_logits(logits, mask)
            return logits, next_hard
        logits = self.pm.world_predictor(cur_x, edges, mask.bool(), z)
        next_hard = predict_graph_from_logits(logits, mask)
        return logits, next_hard

    @torch.no_grad()
    def solve_one_step(
        self,
        cur_x: torch.Tensor,
        target_y: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
        n_think_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run frozen `pm` 1-step induction + System-2 -> `(z_win, sup_err, sup_exact_acc)`."""
        B, K, N, _ = cur_x.shape
        T = self.pm.default_steps if n_think_steps is None else int(n_think_steps)
        hyp_slots = self.pm._induce_hypotheses(cur_x, target_y, edges, mask)
        hyp_errs, _, _, err_vec, _ = self.pm._verify_hypotheses(
            hyp_slots, cur_x, target_y, edges, mask, detach_predictor=True
        )
        prev_min_err = hyp_errs.min(dim=1).values
        for _t in range(1, T):
            err_gate = torch.tanh(F.softplus(self.pm.err_gate_scale) * prev_min_err.unsqueeze(-1).unsqueeze(-1))
            hyp_slots = hyp_slots + err_gate * self.pm.hyp_refine(
                hyp_slots + self.pm.err_fb_proj(err_vec).unsqueeze(1)
            )
            hyp_errs, _, _, err_vec, _ = self.pm._verify_hypotheses(
                hyp_slots, cur_x, target_y, edges, mask, detach_predictor=True
            )
            prev_min_err = hyp_errs.min(dim=1).values

        best_m = hyp_errs.argmin(dim=1)
        z_best = hyp_slots[torch.arange(B, device=cur_x.device), best_m]
        logits, pred = self.rollout_step(cur_x, edges, mask, z_best)
        sup_err = _weighted_support_ce(logits, target_y, cur_x, mask)
        sup_acc = graph_exact_accuracy(pred, target_y, mask).mean(dim=1)
        return z_best, sup_err, sup_acc

    @torch.no_grad()
    def _procedural_memory_fallback_one(
        self,
        sx_i: torch.Tensor,
        sy_i: torch.Tensor,
        se_i: torch.Tensor,
        sm_i: torch.Tensor,
        max_steps: int,
        tau_halt: float,
        beam_mid: int = 3,
        beam_last: int = 16,
    ) -> tuple[torch.Tensor, int, float, float]:
        """System-2 procedural-memory fallback (`C_bank x A_bank`) for a single unsolved episode."""
        dev = sx_i.device
        D = self.d_model
        half = D // 2
        K, N, _ = sx_i.shape
        n_c = int(self.proc_c_bank.shape[0])

        best_prog = torch.zeros((max_steps, D), device=dev)
        best_len = 1
        best_acc = 0.0
        best_err = 1e6

        beams_x = [sx_i]
        beams_z = [torch.zeros((0, D), device=dev)]

        for t in range(max_steps - 1):
            k_keep = beam_last if (t == max_steps - 2) else beam_mid
            cand_entries: list[tuple[float, torch.Tensor, torch.Tensor]] = []

            for bx_j, bz_j in zip(beams_x, beams_z):
                diff_a = ((bx_j != sy_i) & sm_i.bool().unsqueeze(-1)).any(dim=(0, 1)).nonzero(as_tuple=True)[0].tolist()
                a_ids = [k for k in range(len(self.proc_a_bank)) if int(self.proc_a_dom[k].item()) in diff_a]
                if not a_ids:
                    a_ids = list(range(len(self.proc_a_bank)))
                n_a_sel = len(a_ids)
                z_grid = torch.cat(
                    [
                        self.proc_c_bank.unsqueeze(1).expand(n_c, n_a_sel, half),
                        self.proc_a_bank[a_ids].unsqueeze(0).expand(n_c, n_a_sel, half),
                    ],
                    dim=-1,
                ).reshape(-1, D)

                n_sub_a = 0
                if max_steps >= 3 and len(diff_a) >= 2:
                    cz_sub, cv_sub = self._factored_subgoal_proposals(
                        bx_j.unsqueeze(0), sy_i.unsqueeze(0), se_i.unsqueeze(0), sm_i.unsqueeze(0)
                    )
                    m_a = cv_sub[0, :NUM_ATTRS]
                    if bool(m_a.any()):
                        z_sub_a = cz_sub[0, :NUM_ATTRS][m_a]
                        n_sub_a = int(z_sub_a.shape[0])
                        z_grid = torch.cat([z_sub_a, z_grid], dim=0)

                m_tot = int(z_grid.shape[0])
                nh_l, cl_l = [], []
                for cs in range(0, m_tot, 128):
                    zc = z_grid[cs : cs + 128]
                    mc = int(zc.shape[0])
                    bx_c = bx_j.unsqueeze(0).expand(mc, K, N, NUM_ATTRS)
                    be_c = se_i.unsqueeze(0).expand(mc, K, N, N)
                    bm_c = sm_i.unsqueeze(0).expand(mc, K, N)
                    by_c = sy_i.unsqueeze(0).expand(mc, K, N, NUM_ATTRS)
                    _, nh_c = self.rollout_step(bx_c, be_c, bm_c, zc)
                    cl_c = self.critic(bx_c, nh_c, by_c, be_c, bm_c)
                    nh_l.append(nh_c)
                    cl_l.append(cl_c)
                nh = torch.cat(nh_l, dim=0)
                cl = torch.cat(cl_l, dim=0)
                if n_sub_a > 0:
                    cl[:n_sub_a] = cl[:n_sub_a] + 1.5
                chg = (nh != bx_j.unsqueeze(0)).any(dim=(-3, -2, -1))
                for ci in chg.nonzero(as_tuple=True)[0].tolist():
                    cand_entries.append((float(cl[ci].item()), nh[ci], torch.cat([bz_j, z_grid[ci : ci + 1]], dim=0)))

            if not cand_entries:
                break
            cand_entries.sort(key=lambda item: item[0], reverse=True)
            seen: set[bytes] = set()
            kx_list, kz_list = [], []
            for _sc, board, z_seq in cand_entries:
                key = board.detach().cpu().numpy().tobytes()
                if key in seen:
                    continue
                seen.add(key)
                kx_list.append(board)
                kz_list.append(z_seq)
                if len(kx_list) >= k_keep:
                    break
            if not kx_list:
                break

            fx = torch.stack(kx_list, dim=0)
            fz = torch.stack(kz_list, dim=0)
            nk = len(kx_list)
            z_fin, err_fin, acc_fin = self.solve_one_step(
                fx,
                sy_i.unsqueeze(0).expand(nk, K, N, NUM_ATTRS),
                se_i.unsqueeze(0).expand(nk, K, N, N),
                sm_i.unsqueeze(0).expand(nk, K, N),
            )
            rank = acc_fin * 1e4 - err_fin
            bi = int(rank.argmax().item())
            if float(rank[bi].item()) > (best_acc * 1e4 - best_err) + 1e-6:
                best_acc = float(acc_fin[bi].item())
                best_err = float(err_fin[bi].item())
                best_len = t + 2
                best_prog[: t + 1] = fz[bi]
                best_prog[t + 1] = z_fin[bi]
            if best_acc > 0.999 and best_err < tau_halt:
                break
            beams_x = kx_list
            beams_z = kz_list

        return best_prog, best_len, best_acc, best_err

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
        max_steps: int = 2,
        beam_width: int = 10,
        tau_halt: float = 0.08,
        tau_contra: float = 0.20,
        use_proc_mem: bool = True,
    ) -> dict[str, torch.Tensor | list[list[torch.Tensor]]]:
        """Multi-step verified beam-search on supports -> sequential execution on `query_x`."""
        B, K, N, _ = support_x.shape
        dev = support_x.device
        D = self.d_model

        z0, err0, acc0 = self.solve_one_step(support_x, support_y, support_edges, support_mask)
        best_acc = acc0.clone()
        best_err = err0.clone()
        best_progs = torch.zeros((B, max_steps, D), device=dev)
        best_progs[:, 0] = z0
        best_len = torch.ones((B,), dtype=torch.long, device=dev)
        halted = (acc0 > 0.999) & (err0 < tau_halt)

        # Active beams per episode stored in flat batch tensors keyed by episode index
        beams_x: list[torch.Tensor] = [support_x[i : i + 1] for i in range(B)]          # (n_b, K, N, 4)
        beams_z: list[torch.Tensor] = [torch.zeros((1, 0, D), device=dev) for _ in range(B)]

        for t in range(max_steps - 1):
            active_ids = (~halted).nonzero(as_tuple=True)[0].tolist()
            if not active_ids:
                break

            flat_x, flat_y, flat_e, flat_m = [], [], [], []
            owner: list[int] = []
            flat_prev_z: list[torch.Tensor] = []
            for idx_ep in active_ids:
                n_b = beams_x[idx_ep].shape[0]
                flat_x.append(beams_x[idx_ep])
                flat_y.append(support_y[idx_ep : idx_ep + 1].expand(n_b, K, N, NUM_ATTRS))
                flat_e.append(support_edges[idx_ep : idx_ep + 1].expand(n_b, K, N, N))
                flat_m.append(support_mask[idx_ep : idx_ep + 1].expand(n_b, K, N))
                flat_prev_z.append(beams_z[idx_ep])
                owner.extend([idx_ep] * n_b)

            bx = torch.cat(flat_x, dim=0)
            by = torch.cat(flat_y, dim=0)
            be = torch.cat(flat_e, dim=0)
            bm = torch.cat(flat_m, dim=0)
            N_b = bx.shape[0]

            cz_sub, cv_sub = self._factored_subgoal_proposals(bx, by, be, bm)
            cz_nn, cv_nn = self.propose_candidates(bx, by, be, bm)
            cand_z = torch.cat([cz_sub, cz_nn], dim=1)       # (N_b, M_c, D)
            cand_valid = torch.cat([cv_sub, cv_nn], dim=1)   # (N_b, M_c)
            M_c = cand_z.shape[1]
            n_sub = cz_sub.shape[1]

            # Evaluate rollout_step and critic strictly on valid candidates, chunked for bounded VRAM
            valid_idx = cand_valid.reshape(-1).nonzero(as_tuple=True)[0]
            next_hard = bx.unsqueeze(1).expand(N_b, M_c, K, N, NUM_ATTRS).reshape(N_b * M_c, K, N, NUM_ATTRS).clone()
            critic_logits_flat = torch.full((N_b * M_c,), -1e9, device=dev, dtype=cand_z.dtype)
            cz_flat = cand_z.reshape(N_b * M_c, D)
            for s in range(0, len(valid_idx), 256):
                vi_s = valid_idx[s : s + 256]
                b_ids = vi_s // M_c
                _, nh_v = self.rollout_step(bx[b_ids], be[b_ids], bm[b_ids], cz_flat[vi_s])
                cl_v = self.critic(bx[b_ids], nh_v, by[b_ids], be[b_ids], bm[b_ids])
                next_hard[vi_s] = nh_v
                critic_logits_flat[vi_s] = cl_v.to(critic_logits_flat.dtype)

            critic_logits = critic_logits_flat.view(N_b, M_c)
            critic_logits[:, :n_sub] = critic_logits[:, :n_sub] + 1.5
            next_hard = next_hard.view(N_b, M_c, K, N, NUM_ATTRS)
            changed = (next_hard != bx.unsqueeze(1)).any(dim=(-3, -2, -1))
            usable = cand_valid & changed
            scores = critic_logits.masked_fill(~usable, -1e9)

            # Group candidate beams back by episode, deduplicating identical support boards
            ep_starts: dict[int, tuple[int, int]] = {}
            pos = 0
            for idx_ep in active_ids:
                n_b = beams_x[idx_ep].shape[0]
                ep_starts[idx_ep] = (pos, pos + n_b)
                pos += n_b

            next_beams_x: list[torch.Tensor] = []
            next_beams_z: list[torch.Tensor] = []
            fin_owners: list[tuple[int, int]] = []
            for idx_ep in active_ids:
                s0, s1 = ep_starts[idx_ep]
                sc_ep = scores[s0:s1].reshape(-1)
                nh_ep = next_hard[s0:s1].reshape(-1, K, N, NUM_ATTRS)
                cz_ep = cand_z[s0:s1].reshape(-1, D)
                prev_ep = beams_z[idx_ep]  # (n_b, t, D)
                prev_rep = prev_ep.unsqueeze(1).expand(-1, M_c, -1, -1).reshape(prev_ep.shape[0] * M_c, t, D)

                order = torch.argsort(sc_ep, descending=True)
                seen: set[bytes] = set()
                kept_x, kept_z = [], []
                for idx_c in order.tolist():
                    if sc_ep[idx_c].item() < -1e8:
                        break
                    board = nh_ep[idx_c]
                    key = board.detach().cpu().numpy().tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    kept_x.append(board)
                    kept_z.append(torch.cat([prev_rep[idx_c], cz_ep[idx_c : idx_c + 1]], dim=0))
                    if len(kept_x) >= beam_width:
                        break
                if not kept_x:
                    # Fallback: pick top score even if duplicate
                    top_i = int(order[0].item())
                    kept_x.append(nh_ep[top_i])
                    kept_z.append(torch.cat([prev_rep[top_i], cz_ep[top_i : top_i + 1]], dim=0))

                kx_t = torch.stack(kept_x, dim=0)
                kz_t = torch.stack(kept_z, dim=0)
                beams_x[idx_ep] = kx_t
                beams_z[idx_ep] = kz_t
                n_kept = kx_t.shape[0]
                start_idx = sum(x.shape[0] for x in next_beams_x)
                fin_owners.append((idx_ep, start_idx, start_idx + n_kept))
                next_beams_x.append(kx_t)
                next_beams_z.append(kz_t)

            if not next_beams_x:
                break

            fx = torch.cat(next_beams_x, dim=0)
            fz = torch.cat(next_beams_z, dim=0)
            fy = torch.cat([support_y[ep : ep + 1].expand(beams_x[ep].shape[0], K, N, NUM_ATTRS) for ep in active_ids], dim=0)
            fe = torch.cat([support_edges[ep : ep + 1].expand(beams_x[ep].shape[0], K, N, N) for ep in active_ids], dim=0)
            fm = torch.cat([support_mask[ep : ep + 1].expand(beams_x[ep].shape[0], K, N) for ep in active_ids], dim=0)

            z_fin, err_fin, acc_fin = self.solve_one_step(fx, fy, fe, fm)
            for idx_ep, f0, f1 in fin_owners:
                ep_acc = acc_fin[f0:f1]
                ep_err = err_fin[f0:f1]
                # Lexicographic rank: exact support match count first, then lower support CE
                rank = ep_acc * 1e4 - ep_err
                b_local = int(rank.argmax().item())
                cur_best_rank = float(best_acc[idx_ep].item()) * 1e4 - float(best_err[idx_ep].item())
                if float(rank[b_local].item()) > cur_best_rank + 1e-6:
                    best_acc[idx_ep] = ep_acc[b_local]
                    best_err[idx_ep] = ep_err[b_local]
                    best_progs[idx_ep, : t + 1] = fz[f0 + b_local]
                    best_progs[idx_ep, t + 1] = z_fin[f0 + b_local]
                    best_len[idx_ep] = t + 2
                if float(best_acc[idx_ep].item()) > 0.999 and float(best_err[idx_ep].item()) < tau_halt:
                    halted[idx_ep] = True

        # System-2 fallback using unsupervised procedural memory ONLY on episodes unsolved after fast search
        if use_proc_mem and max_steps >= 2 and int(self.proc_c_bank.shape[0]) > 0:
            unsolved_ids = (best_acc < 0.999).nonzero(as_tuple=True)[0].tolist()
            for idx_ep in unsolved_ids:
                p_prog, p_len, p_acc, p_err = self._procedural_memory_fallback_one(
                    support_x[idx_ep],
                    support_y[idx_ep],
                    support_edges[idx_ep],
                    support_mask[idx_ep],
                    max_steps=max_steps,
                    tau_halt=tau_halt,
                )
                cur_rank = float(best_acc[idx_ep].item()) * 1e4 - float(best_err[idx_ep].item())
                if (p_acc * 1e4 - p_err) > cur_rank + 1e-6:
                    best_acc[idx_ep] = p_acc
                    best_err[idx_ep] = p_err
                    best_progs[idx_ep] = p_prog
                    best_len[idx_ep] = p_len

        # Safe Intermediate Step Re-induction using frozen ProtoMindV2 on winning multi-step programs
        cur_sup = support_x.clone()
        for s in range(max_steps - 1):
            m_re = (s + 1) < best_len
            if not bool(m_re.any()):
                break
            z_raw = best_progs[m_re, s]
            _, nxt_sup = self.rollout_step(cur_sup[m_re], support_edges[m_re], support_mask[m_re], z_raw)
            z_ref, _, acc_ref = self.solve_one_step(cur_sup[m_re], nxt_sup, support_edges[m_re], support_mask[m_re])
            z_use = torch.where((acc_ref > 0.999).unsqueeze(-1), z_ref, z_raw)
            best_progs[m_re, s] = z_use
            _, cur_sup_next = self.rollout_step(cur_sup[m_re], support_edges[m_re], support_mask[m_re], z_use)
            cur_sup[m_re] = cur_sup_next

        # Execute winning verified program sequentially on query_x
        cur_q = query_x.clone()
        last_q_logits = torch.zeros((B, N, NUM_ATTRS, ATTR_CARD), device=dev)
        mid_q = []
        for s in range(max_steps):
            run_mask = s < best_len
            if not bool(run_mask.any()):
                break
            q_lg, q_nxt = self.rollout_step(cur_q[run_mask], query_edges[run_mask], query_mask[run_mask], best_progs[run_mask, s])
            cur_q[run_mask] = q_nxt
            last_q_logits[run_mask] = q_lg
            mid_q.append(cur_q.clone())

        is_contra = (best_acc < 0.999) | (best_err >= tau_contra)
        return {
            "query_pred": cur_q,
            "query_logits": last_q_logits,
            "pred_steps": best_len,
            "is_contra": is_contra,
            "best_err": best_err,
            "best_sup_acc": best_acc,
            "programs": best_progs,
            "mid_boards": torch.stack(mid_q, dim=1) if mid_q else cur_q.unsqueeze(1),
        }
