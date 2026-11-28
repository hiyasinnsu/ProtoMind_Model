"""ProtoMindV2: Non-grid Entity-Relation World Model + Multi-Timescale Memory + Fast LoRA.

Components:
- Contrastive prototype induction: shared phi(G) + GraphPairDiffEncoder pooled over
  changed vs unchanged support nodes (replaces SlotWorkspace since Smoke Gate #5)
- GraphWorldPredictor (generative transition verifier & executor, wrapped with FastLoRALinear)
- GraphErrorEncoder (bounded System-2 fixed-point feedback: t=0 System-1 -> t=1..T-1 System-2)
- DynamicMemoryBank (verification-gated write blocking CONTRADICTORY poison, recency-aware
  belief revision, grounded mem_support_err check before read injection)
- FastLoRAAdapter (rank-8 surprise-gated continual adaptation on consistent Rule-OOD laws
  with 0.0% catastrophic forgetting on ID tasks)
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.graph_common import (
    GRAPH_EDGE_DIM,
    EdgeTypeReconHead,
    GraphEncoder,
    GraphPairDiffEncoder,
    NodeAttrEmbedder,
    compute_weighted_graph_jsd,
    embed_graph_edges,
    masked_mean_pool,
)
from models.relational import RelationalAttentionBlock

META_SOLVABLE = 0
META_AMBIGUOUS = 1
META_CONTRADICTORY = 2


class FastLoRALinear(nn.Module):
    """Rank-r LoRA wrapper around a frozen/base nn.Linear with explicit toggle."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / float(rank)
        self.enabled: bool = False
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.lora_A.requires_grad_(False)
        self.lora_B.requires_grad_(False)

    def reset_lora(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.lora_A, std=0.02)
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
            out = out + delta
        return out


def _replace_linear_with_lora(module: nn.Module, rank: int = 8, alpha: float = 16.0) -> None:
    """Recursively wrap `nn.Linear` submodules inside target attention/head blocks."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, FastLoRALinear(child, rank=rank, alpha=alpha))
        elif not isinstance(child, FastLoRALinear):
            _replace_linear_with_lora(child, rank=rank, alpha=alpha)


class GraphWorldPredictor(nn.Module):
    """Strictly decoupled 2-stage conditional graph transition simulator with FastLoRA."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 3,
        edge_rank: int = 32,
        dropout: float = 0.0,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        sum_agg: bool | str = False,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model ({d_model}) must be even for Condition/Action factorization")
        del n_layers  # fixed symmetric 2-block Stage 1 + 2-block Stage 2 decoupled architecture
        self.d_model = d_model
        d_half = d_model // 2

        self.embed = NodeAttrEmbedder(d_model)
        self.cond_net = nn.Sequential(
            nn.Linear(d_half, d_half),
            nn.GELU(),
            nn.Linear(d_half, d_half),
            nn.LayerNorm(d_half),
        )
        self.act_net = nn.Sequential(
            nn.Linear(d_half, d_half),
            nn.GELU(),
            nn.Linear(d_half, d_half),
            nn.LayerNorm(d_half),
        )

        # Stage 1 (Gate #5 redesign): shared node-relational feature phi(G).
        # The SAME phi encodes support inputs during induction (ProtoMindV2) and query/support
        # inputs here, so the induced condition prototype lives in the space it is matched in.
        self.phi = GraphEncoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=2,
            edge_rank=edge_rank,
            dropout=dropout,
            use_edge_val=True,
            # Gate #12 analysis variant "res_phi": reserved degree channel in phi ONLY (other encoders plain sum_agg)
            sum_agg={"res_phi": "res", "remb_phi": "remb"}.get(sum_agg, sum_agg),
        )
        self.cond_w = nn.Linear(d_half, d_model)
        self.q_cond_map = nn.Linear(d_model, d_model)
        self.cond_head = nn.Sequential(
            nn.Linear(2 * d_model + 1, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Stage 2: Action execution strictly independent of cond_mask and c_cond
        self.stage2_blocks = nn.ModuleList([
            RelationalAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                edge_dim=GRAPH_EDGE_DIM,
                edge_rank=edge_rank,
                cond_dim=d_half,
                dropout=dropout,
                use_edge_val=True,
            )
            for _ in range(2)
        ])
        self.stage2_out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, NUM_ATTRS * ATTR_CARD)
        self.copy_bias = nn.Parameter(torch.tensor(2.0))

        # Wrap Condition/Action relational projections & heads with FastLoRALinear
        for blk in [*self.phi.blocks, *self.stage2_blocks]:
            _replace_linear_with_lora(blk.to_qkv, rank=lora_rank, alpha=lora_alpha)
            _replace_linear_with_lora(blk.to_out, rank=lora_rank, alpha=lora_alpha)
            _replace_linear_with_lora(blk.ffn, rank=lora_rank, alpha=lora_alpha)
        _replace_linear_with_lora(self.cond_head, rank=lora_rank, alpha=lora_alpha)
        self.cond_w = FastLoRALinear(self.cond_w, rank=lora_rank, alpha=lora_alpha)
        self.q_cond_map = FastLoRALinear(self.q_cond_map, rank=lora_rank, alpha=lora_alpha)
        self.out_head = FastLoRALinear(self.out_head, rank=lora_rank, alpha=lora_alpha)
        self.cond_net[0] = FastLoRALinear(self.cond_net[0], rank=lora_rank, alpha=lora_alpha)
        self.cond_net[2] = FastLoRALinear(self.cond_net[2], rank=lora_rank, alpha=lora_alpha)
        self.act_net[0] = FastLoRALinear(self.act_net[0], rank=lora_rank, alpha=lora_alpha)
        self.act_net[2] = FastLoRALinear(self.act_net[2], rank=lora_rank, alpha=lora_alpha)

    def set_lora_enabled(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, FastLoRALinear):
                m.enabled = enabled

    def reset_lora(self) -> None:
        for m in self.modules():
            if isinstance(m, FastLoRALinear):
                m.reset_lora()

    def lora_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for m in self.modules():
            if isinstance(m, FastLoRALinear):
                params.extend([m.lora_A, m.lora_B])
        return params

    def forward(
        self,
        x: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
        cond: torch.Tensor,
        return_cond_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict next attribute log-probs via strictly decoupled Stage-1 cond_mask & Stage-2 p_act."""
        h0 = self.embed(x, node_mask=node_mask)
        d_half = self.d_model // 2
        c_cond = self.cond_net(cond[:, :d_half])
        c_act = self.act_net(cond[:, d_half:])
        e_feats = embed_graph_edges(edges)
        mask_f = node_mask.bool().unsqueeze(-1).float()

        # Stage 1: match shared phi(x) node features against the induced condition prototype
        phi_x, _ = self.phi(x, edges, node_mask)  # (B, N, D)
        q_f = self.q_cond_map(phi_x)
        w_c = self.cond_w(c_cond).unsqueeze(1)  # (B, 1, D)
        dot = (q_f * w_c).sum(dim=-1, keepdim=True) * (self.d_model ** -0.5)
        cond_mask = torch.sigmoid(self.cond_head(torch.cat([q_f, q_f * w_c, dot], dim=-1))) * mask_f  # (B, N, 1)

        # Stage 2: compute action probabilities from h0 + c_act ONLY (strictly decoupled)
        z2 = h0
        for blk in self.stage2_blocks:
            z2 = blk(z2, e_feats, cond=c_act, node_mask=node_mask)
        z2 = self.stage2_out_norm(z2) * mask_f
        x_oh = F.one_hot(x.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        act_logits = self.out_head(z2).view(*x.shape[:2], NUM_ATTRS, ATTR_CARD) + self.copy_bias * x_oh
        p_act = F.softmax(act_logits, dim=-1)

        # Strict probability-space decoupled blend
        cm = cond_mask.unsqueeze(-1)
        p_out = ((1.0 - cm) * x_oh + cm * p_act).clamp(min=1e-7)
        logits = torch.log(p_out)
        if return_cond_mask:
            return logits, cond_mask.squeeze(-1)
        return logits


class GraphErrorEncoder(nn.Module):
    """Encode verification mismatch `(x, pred_probs, y_gt, edges, node_mask)` -> `err_vec (B, D)`."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        edge_rank: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed = NodeAttrEmbedder(d_model)
        self.fuse = nn.Sequential(
            nn.Linear(3 * d_model + NUM_ATTRS, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.blocks = nn.ModuleList([
            RelationalAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                edge_dim=GRAPH_EDGE_DIM,
                edge_rank=edge_rank,
                cond_dim=None,
                dropout=dropout,
                use_edge_val=False,
            )
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        pred_probs: torch.Tensor,
        y: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        hx = self.embed.embed_discrete(x)
        hy = self.embed.embed_discrete(y)
        hp = self.embed.embed_probs(pred_probs)
        y_oh = F.one_hot(y.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        err_l1 = 0.5 * torch.abs(y_oh - pred_probs).sum(dim=-1)  # (B, N, 4)

        h = self.fuse(torch.cat([hx, hy - hp, hp - hx, err_l1], dim=-1))
        h = h * node_mask.bool().unsqueeze(-1).to(h.dtype)
        e_feats = embed_graph_edges(edges)
        for blk in self.blocks:
            h = blk(h, e_feats, cond=None, node_mask=node_mask)
        h = self.out_norm(h) * node_mask.bool().unsqueeze(-1).to(h.dtype)
        return masked_mean_pool(h, node_mask)


class DynamicMemoryBank(nn.Module):
    """Multi-episode slot memory with verification-gated write & recency-aware retrieval."""

    def __init__(self, d_model: int = 128, max_slots: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_slots = max_slots

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.q_proj.weight, std=0.01)
        nn.init.normal_(self.k_proj.weight, std=0.01)
        nn.init.zeros_(self.v_proj.weight)
        self.sim_scale = nn.Parameter(torch.tensor(8.0))
        # softplus(-2.25) ~= 0.10 per step (was 0.25 -> 0.83/step, which buried memories 3+ steps old)
        self.recency_decay = nn.Parameter(torch.tensor(-2.25))

        # Write gate reads [p_solv, p_ambig, p_contra, min_err, jsd]
        self.write_gate_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Read gate reads [p_solv, p_ambig, p_contra, min_err, jsd, mem_sup_err, mem_max_sim]
        self.read_gate_mlp = nn.Sequential(
            nn.Linear(7, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def init_state(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "keys": torch.zeros(batch_size, self.max_slots, self.d_model, device=device),
            "vals": torch.zeros(batch_size, self.max_slots, self.d_model, device=device),
            "strength": torch.zeros(batch_size, self.max_slots, device=device),
            "steps": torch.zeros(batch_size, self.max_slots, dtype=torch.long, device=device),
            "valid": torch.zeros(batch_size, self.max_slots, dtype=torch.bool, device=device),
        }

    def read(
        self,
        mem_state: dict[str, torch.Tensor],
        hyp_slots: torch.Tensor,
        curr_step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retrieve rule belief from memory matching current hypotheses `hyp_slots (B, M, D)`."""
        B = hyp_slots.shape[0]
        valid = mem_state["valid"]  # (B, S)
        has_mem = valid.any(dim=-1).float()  # (B,)

        q = F.normalize(hyp_slots + self.q_proj(hyp_slots), dim=-1)  # (B, M, D)
        k = F.normalize(mem_state["keys"] + self.k_proj(mem_state["keys"]), dim=-1)  # (B, S, D)
        scale = F.softplus(self.sim_scale) + 1.0
        sim_ms = torch.einsum("bmd,bsd->bms", q, k) * scale  # (B, M, S)
        slot_sim = sim_ms.max(dim=1).values  # (B, S)

        age = (curr_step - mem_state["steps"]).float().clamp(min=0.0)
        decay = F.softplus(self.recency_decay)
        strength_bonus = mem_state["strength"].clamp(min=1e-4).log()
        score = slot_sim - decay * age + strength_bonus

        # Mask empty slots safely (always unmask slot 0 if none valid, then multiply by has_mem)
        safe_valid = valid.clone()
        empty_rows = ~valid.any(dim=-1)
        safe_valid[empty_rows, 0] = True
        score = score.masked_fill(~safe_valid, -1e9)

        attn = F.softmax(score, dim=-1) * valid.float()
        vals_proj = mem_state["vals"] + self.v_proj(mem_state["vals"])
        mem_vec = torch.einsum("bs,bsd->bd", attn, vals_proj) * has_mem.unsqueeze(-1)
        raw_max_sim = torch.where(
            valid.any(dim=-1),
            slot_sim.masked_fill(~safe_valid, -1e9).max(dim=-1).values / scale,
            torch.zeros((B,), device=hyp_slots.device),
        )
        return mem_vec, raw_max_sim, has_mem

    def compute_write_gate(
        self,
        meta_probs: torch.Tensor,
        min_err: torch.Tensor,
        jsd: torch.Tensor,
        unprotected: bool = False,
        err_guard: float = 0.85,
    ) -> torch.Tensor:
        if unprotected:
            return torch.ones((meta_probs.shape[0],), device=meta_probs.device)
        feats = torch.cat([meta_probs, min_err.unsqueeze(-1), jsd.unsqueeze(-1)], dim=-1)
        w = torch.sigmoid(self.write_gate_mlp(feats)).squeeze(-1)
        # Hard safety guard at inference against CONTRADICTORY or high-error poison
        if not self.training:
            safe = (meta_probs[:, META_CONTRADICTORY] < 0.5) & (min_err < err_guard)
            w = w * safe.float()
        return w

    def write(
        self,
        mem_state: dict[str, torch.Tensor],
        key_vec: torch.Tensor,
        val_vec: torch.Tensor,
        curr_step: int,
        write_gate: torch.Tensor,
        min_strength_thresh: float = 0.20,
    ) -> dict[str, torch.Tensor]:
        """Write `(key_vec, val_vec)` into slot `curr_step % max_slots` (out-of-place safe)."""
        slot_idx = curr_step % self.max_slots
        keys = mem_state["keys"].clone()
        vals = mem_state["vals"].clone()
        strength = mem_state["strength"].clone()
        steps = mem_state["steps"].clone()
        valid = mem_state["valid"].clone()

        keys[:, slot_idx] = key_vec * write_gate.unsqueeze(-1)
        vals[:, slot_idx] = val_vec * write_gate.unsqueeze(-1)
        strength[:, slot_idx] = write_gate
        steps[:, slot_idx] = curr_step
        if self.training:
            valid[:, slot_idx] = True
        else:
            valid[:, slot_idx] = write_gate > min_strength_thresh

        return {
            "keys": keys,
            "vals": vals,
            "strength": strength,
            "steps": steps,
            "valid": valid,
        }


def _weighted_support_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    src_x: torch.Tensor,
    mask: torch.Tensor,
    change_weight: float = 2.0,
) -> torch.Tensor:
    """Per-sample scalar verification CE error over `(B, K, N, 4)` support pairs."""
    # logits: (B, K, N, 4, 6), target: (B, K, N, 4), mask: (B, K, N)
    ce = F.cross_entropy(logits.reshape(-1, ATTR_CARD), target.reshape(-1).long(), reduction="none")
    ce = ce.view_as(target)
    changed = (target.long() != src_x.long())
    w = torch.where(changed, change_weight, 1.0) * mask.bool().unsqueeze(-1).float()
    num = (ce * w).sum(dim=(-3, -2, -1))
    den = w.sum(dim=(-3, -2, -1)).clamp(min=1e-6)
    return num / den



def _robust_support_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    src_x: torch.Tensor,
    mask: torch.Tensor,
    lam: float,
    tau: float,
    change_weight: float = 2.0,
    budget: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate #17: verification CE with explicit per-node noise attribution.

    noise_v = P(hypothesis keeps node v unchanged) * sigmoid((err_v - lam) / tau): "the hypothesis says v should not
    change, yet v clearly differs from the prediction". Its error is replaced by the fixed cost `lam` (so declaring
    noise is never free and many deviations still add up). Returns (per-sample error, noise (..., N)).
    """
    ce = F.cross_entropy(logits.reshape(-1, ATTR_CARD), target.reshape(-1).long(), reduction="none").view_as(target)
    changed = (target.long() != src_x.long())
    m = mask.bool()
    w = torch.where(changed, change_weight, 1.0) * m.unsqueeze(-1).float()
    node_err = (ce * w).sum(dim=-1)                                                   # (..., N)
    logp = F.log_softmax(logits, dim=-1)
    p_stay = logp.gather(-1, src_x.long().clamp(0, ATTR_CARD - 1).unsqueeze(-1)).squeeze(-1).sum(dim=-1).exp()
    noise = p_stay * torch.sigmoid((node_err - lam) / tau) * m.float()
    if budget is not None:
        # Sparsity prior (noise is rare): at most `budget` nodes' worth of noise per support pair, so a wrong
        # hypothesis that misses several nodes cannot hide all of them as noise.
        tot = noise.sum(dim=-1, keepdim=True)
        noise = noise * torch.clamp(budget / tot.clamp(min=1e-6), max=1.0)
    robust = (1.0 - noise) * node_err + noise * lam
    num = robust.sum(dim=(-2, -1))
    den = w.sum(dim=(-3, -2, -1)).clamp(min=1e-6)
    return num / den, noise

class ProtoMindV2(nn.Module):
    """ProtoMind Phase 2: Pure-relational graph world model + System-2 + DynamicMemory + FastLoRA."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.d_model = D
        self.num_hyps = cfg.num_hyp_slots
        self.default_steps = cfg.n_think_steps

        self.pair_enc = GraphPairDiffEncoder(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.enc_layers,
            edge_rank=cfg.edge_rank,
            dropout=cfg.dropout,
            use_edge_val=True,
            sum_agg=getattr(cfg, "sum_agg", False),
        )
        # Contrastive prototype induction (Gate #5): replaces SlotWorkspace, which diluted the
        # 24 support-node tokens (probe: cond_acc 11.5% with SlotWorkspace vs 89.1% without).
        # Changed / unchanged node sets come from the observable (x != y) only (no rule labels).
        d_half = D // 2
        # Gate #9 (2026-11-20): "minmax" adds set-intersection pooling to the condition context:
        # feature-wise MIN over changed nodes (shared by ALL changed nodes) and MAX over unchanged nodes
        # (present in ANY unchanged node), each pooled jointly over all K supports. Default "mean" = Gate #7/#8.
        self.induct_pool = getattr(cfg, "induct_pool", "mean")
        # Gate #17 (opt-in, no parameters): explicit per-node noise attribution in verification + one re-induction
        self.noise_attr = bool(getattr(cfg, "noise_attr", False))
        self.noise_lambda = float(getattr(cfg, "noise_lambda", 2.0))
        self.noise_tau = float(getattr(cfg, "noise_tau", 0.5))
        self.noise_reinduce_at = str(getattr(cfg, "noise_reinduce_at", "first"))
        _nr = getattr(cfg, "noise_reinduce", True)
        self.noise_reinduce = _nr if _nr == "select" else bool(_nr)
        _nb = getattr(cfg, "noise_budget", None)
        self.noise_budget = None if _nb is None else float(_nb)
        self._last_noise = None
        # Gate #18 (opt-in): noise-mass features for the meta head (zero-init -> identical behaviour at start)
        self.meta_noise = nn.Linear(2, 3) if getattr(cfg, "noise_meta", False) else None
        if self.meta_noise is not None:
            nn.init.zeros_(self.meta_noise.weight)
            nn.init.zeros_(self.meta_noise.bias)
        cond_in = 5 * D if self.induct_pool == "minmax" else 3 * D
        self.cond_ctx_proj = nn.Sequential(
            nn.Linear(cond_in, D),
            nn.GELU(),
            nn.Linear(D, self.num_hyps * d_half),
        )
        self.act_ctx_proj = nn.Sequential(
            nn.Linear(3 * D, D),
            nn.GELU(),
            nn.Linear(D, self.num_hyps * d_half),
        )
        self.world_predictor = GraphWorldPredictor(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.pred_layers,
            edge_rank=cfg.edge_rank,
            dropout=cfg.dropout,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            sum_agg=getattr(cfg, "sum_agg", False),
        )
        self.err_enc = GraphErrorEncoder(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.err_layers,
            edge_rank=cfg.edge_rank,
            dropout=cfg.dropout,
        )

        # Bounded System-2 fixed-point feedback projections (Phase 1.5 design)
        self.err_fb_proj = nn.Linear(D, D)
        self.err_gate_scale = nn.Parameter(torch.tensor(0.0))
        self.hyp_refine = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.verify_tau = cfg.verify_tau

        # Grounded MetaHead: [z_win(D), err_vec(D), min_err, mean_err, err_gap, js_mean, js_max, err_drop, conflict]
        self.meta_head = nn.Sequential(
            nn.Linear(2 * D + 7, D),
            nn.GELU(),
            nn.Linear(D, 3),
        )

        # Persistent multi-episode DynamicMemoryBank + zero-init residual read projection
        self.memory_bank = DynamicMemoryBank(d_model=D, max_slots=cfg.max_mem_slots)
        self.mem_to_hyp = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        nn.init.zeros_(self.mem_to_hyp[-1].weight)
        nn.init.zeros_(self.mem_to_hyp[-1].bias)
        # Gate #14 (opt-in): self-supervised edge-type reconstruction on the world-model phi (created last so that
        # default configs keep identical parameter init order).
        self.edge_head = (EdgeTypeReconHead(D, node_recon=(getattr(cfg, "edge_aux", False) == "graph"))
                          if getattr(cfg, "edge_aux", False) else None)

    def edge_recon_loss(self, x: torch.Tensor, edges: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """Gate #14 auxiliary loss on the input graph only (no outputs / rule labels)."""
        phi, _ = self.world_predictor.phi(x, edges, node_mask)
        return self.edge_head(phi, edges, node_mask, nodes=x)

    def _induce_hypotheses(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        noise_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Induce `M` hypotheses `(B, M, D) = [cond_proto (D/2) | action_code (D/2)]`.

        Condition half: shared predictor `phi(x)` pooled over changed vs unchanged support nodes.
        Action half: `GraphPairDiffEncoder(x, y)` pooled over the same changed / unchanged split.
        """
        B, K, N, _ = support_x.shape
        M = self.num_hyps
        d_half = self.d_model // 2
        xf = support_x.reshape(B * K, N, NUM_ATTRS)
        yf = support_y.reshape(B * K, N, NUM_ATTRS)
        ef = support_edges.reshape(B * K, N, N)
        mf = support_mask.reshape(B * K, N).bool()

        node_chg = (xf.long() != yf.long()).any(dim=-1)
        chg = (node_chg & mf).unsqueeze(-1).float()
        unc = ((~node_chg) & mf).unsqueeze(-1).float()
        if noise_w is not None:  # Gate #17: changes attributed to noise are moved (softly) to the unchanged pool
            nw = noise_w.reshape(B * K, N, 1).to(chg.dtype)
            unc = unc + chg * nw
            chg = chg * (1.0 - nw)

        def _contrast(h: torch.Tensor) -> torch.Tensor:
            pos = (h * chg).sum(dim=1) / chg.sum(dim=1).clamp(min=1.0)
            neg = (h * unc).sum(dim=1) / unc.sum(dim=1).clamp(min=1.0)
            return torch.cat([pos, neg, pos - neg], dim=-1)  # (BK, 3D)

        phi_s, _ = self.world_predictor.phi(xf, ef, mf)
        h_d, _ = self.pair_enc(xf, yf, ef, mf)
        cond_ctx = _contrast(phi_s)
        if self.induct_pool == "minmax":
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
        c_h = self.cond_ctx_proj(cond_ctx).view(B, K, M, d_half).mean(dim=1)
        a_h = self.act_ctx_proj(_contrast(h_d)).view(B, K, M, d_half).mean(dim=1)
        return torch.cat([c_h, a_h], dim=-1)  # (B, M, D)

    def _verify_hypotheses(
        self,
        hyp_slots: torch.Tensor,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        detach_predictor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run WorldPredictor across `(M hypotheses x K support pairs)` -> errors & `err_vec`."""
        B, K, N, _ = support_x.shape
        M = hyp_slots.shape[1]

        sx = support_x.unsqueeze(1).expand(-1, M, -1, -1, -1).reshape(B * M * K, N, NUM_ATTRS)
        se = support_edges.unsqueeze(1).expand(-1, M, -1, -1, -1).reshape(B * M * K, N, N)
        sm = support_mask.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M * K, N)
        c_h = hyp_slots.unsqueeze(2).expand(-1, -1, K, -1).reshape(B * M * K, self.d_model)

        if detach_predictor:
            pred_logits = self.world_predictor(sx, se, sm, c_h).detach()
        else:
            pred_logits = self.world_predictor(sx, se, sm, c_h)

        # Per-(B, M, K) verification error so cross-pair conflict is explicitly observable
        logits_bmknac = pred_logits.view(B * M * K, 1, N, NUM_ATTRS, ATTR_CARD)
        sy_flat = support_y.unsqueeze(1).expand(-1, M, -1, -1, -1).reshape(B * M * K, 1, N, NUM_ATTRS)
        sx_flat = support_x.unsqueeze(1).expand(-1, M, -1, -1, -1).reshape(B * M * K, 1, N, NUM_ATTRS)
        sm_flat = support_mask.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M * K, 1, N)
        if self.noise_attr:
            pe, noise = _robust_support_ce(logits_bmknac, sy_flat, sx_flat, sm_flat, self.noise_lambda, self.noise_tau,
                                           budget=self.noise_budget)
            pair_errs = pe.view(B, M, K)
            noise = noise.view(B, M, K, N)
        else:
            pair_errs = _weighted_support_ce(logits_bmknac, sy_flat, sx_flat, sm_flat).view(B, M, K)
            noise = None

        hyp_errs = pair_errs.mean(dim=-1)  # (B, M)
        hyp_probs = F.softmax(-hyp_errs / self.verify_tau, dim=-1)  # (B, M)

        logits_bm = pred_logits.view(B, M, K, N, NUM_ATTRS, ATTR_CARD)
        probs_bm = F.softmax(logits_bm, dim=-1)
        win_probs = torch.einsum("bm,bmknac->bknac", hyp_probs, probs_bm)
        self._last_noise = None
        if noise is not None:
            # The SAME noise attribution makes the error encoder see those nodes as explained
            nz = torch.einsum("bm,bmkn->bkn", hyp_probs, noise)                       # (B, K, N)
            y_oh = F.one_hot(support_y.long().clamp(0, ATTR_CARD - 1), ATTR_CARD).to(win_probs.dtype)
            win_probs = (1.0 - nz[..., None, None]) * win_probs + nz[..., None, None] * y_oh
            self._last_noise = nz

        err_per_pair = self.err_enc(
            support_x.reshape(B * K, N, NUM_ATTRS),
            win_probs.reshape(B * K, N, NUM_ATTRS, ATTR_CARD),
            support_y.reshape(B * K, N, NUM_ATTRS),
            support_edges.reshape(B * K, N, N),
            support_mask.reshape(B * K, N),
        ).view(B, K, self.d_model)
        err_vec = err_per_pair.mean(dim=1)  # (B, D)
        return hyp_errs, hyp_probs, logits_bm, err_vec, pair_errs

    def forward(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        query_x: torch.Tensor,
        query_edges: torch.Tensor,
        query_mask: torch.Tensor,
        n_steps: int | None = None,
        use_memory: bool = False,
        mem_state: dict[str, torch.Tensor] | None = None,
        curr_step: int = 0,
    ) -> dict[str, torch.Tensor]:
        B, K, N, _ = support_x.shape
        M = self.num_hyps
        T = self.default_steps if n_steps is None else int(n_steps)

        step_errs: list[torch.Tensor] = []
        hyp_slots = self._induce_hypotheses(support_x, support_y, support_edges, support_mask)
        hyp_errs, hyp_probs, pred_sup_logits, err_vec, pair_errs = self._verify_hypotheses(
            hyp_slots, support_x, support_y, support_edges, support_mask, detach_predictor=False,
        )
        if self.noise_attr and self.noise_reinduce and self.noise_reinduce_at == "first" and self._last_noise is not None:
            # Gate #17: set aside changes attributed to noise and re-induce once ("this does not fit; think again")
            noise_w0 = self._last_noise.detach()
            hyp_new = self._induce_hypotheses(support_x, support_y, support_edges, support_mask, noise_w=noise_w0)
            if self.noise_reinduce == "select":
                # Gate #17c: keep the re-induced hypotheses only where they explain the supports better
                # (lower best verification error) than the original ones; clean episodes keep the original.
                new_out = self._verify_hypotheses(hyp_new, support_x, support_y, support_edges, support_mask,
                                                  detach_predictor=False)
                take = (new_out[0].min(dim=1).values < hyp_errs.min(dim=1).values)          # (B,)
                hyp_slots = torch.where(take[:, None, None], hyp_new, hyp_slots)
            else:
                hyp_slots = hyp_new
            hyp_errs, hyp_probs, pred_sup_logits, err_vec, pair_errs = self._verify_hypotheses(
                hyp_slots, support_x, support_y, support_edges, support_mask, detach_predictor=False,
            )
        min_err0 = hyp_errs.min(dim=1).values
        step_errs.append(min_err0)
        prev_min_err = min_err0

        for _t in range(1, T):
            # Zero-error fixed point: err_gate -> 0 when the best hypothesis already explains support
            err_gate = torch.tanh(F.softplus(self.err_gate_scale) * prev_min_err.unsqueeze(-1).unsqueeze(-1))
            hyp_slots = hyp_slots + err_gate * self.hyp_refine(
                hyp_slots + self.err_fb_proj(err_vec).unsqueeze(1)
            )
            hyp_errs, hyp_probs, pred_sup_logits, err_vec, pair_errs = self._verify_hypotheses(
                hyp_slots, support_x, support_y, support_edges, support_mask, detach_predictor=False,
            )
            prev_min_err = hyp_errs.min(dim=1).values
            step_errs.append(prev_min_err)

        if self.noise_attr and self.noise_reinduce and self.noise_reinduce_at == "last" and self._last_noise is not None:
            # Gate #17d: judge noise only AFTER the refinement loop (false "noise" on clean supports halves there:
            # g25c val 0.22-0.28 -> 0.11-0.12 per pair), re-induce once, keep it only if it explains the supports better.
            prev_noise = self._last_noise
            noise_wl = prev_noise.detach()
            hyp_new = self._induce_hypotheses(support_x, support_y, support_edges, support_mask, noise_w=noise_wl)
            new_out = self._verify_hypotheses(hyp_new, support_x, support_y, support_edges, support_mask,
                                              detach_predictor=False)
            take = (new_out[0].min(dim=1).values < hyp_errs.min(dim=1).values)
            if bool(take.any()):
                hyp_slots = torch.where(take[:, None, None], hyp_new, hyp_slots)
                hyp_errs, hyp_probs, pred_sup_logits, err_vec, pair_errs = self._verify_hypotheses(
                    hyp_slots, support_x, support_y, support_edges, support_mask, detach_predictor=False,
                )
            else:
                # Restore original noise attribution when re-induction is rejected across the whole batch
                self._last_noise = prev_noise
        pred_weights = F.softmax(-hyp_errs / self.cfg.verify_temp_pred, dim=-1)  # (B, M) sharp
        z_win = torch.einsum("bm,bmd->bd", pred_weights, hyp_slots)

        # Evaluate all M hypotheses on query_x to compute hypothesis JSD & sharp probability mixture
        qx_m = query_x.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M, N, NUM_ATTRS)
        qe_m = query_edges.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M, N, N)
        qm_m = query_mask.unsqueeze(1).expand(-1, M, -1).reshape(B * M, N)
        hyp_q_logits, hyp_q_cmasks = self.world_predictor(
            qx_m, qe_m, qm_m, hyp_slots.reshape(B * M, self.d_model), return_cond_mask=True
        )
        hyp_q_logits = hyp_q_logits.view(B, M, N, NUM_ATTRS, ATTR_CARD)
        hyp_q_cmasks = hyp_q_cmasks.view(B, M, N)
        winning_cond_mask = torch.einsum("bm,bmn->bn", pred_weights, hyp_q_cmasks)
        js_mean, js_max = compute_weighted_graph_jsd(hyp_q_logits, hyp_probs, query_mask)
        jsd = js_max

        min_err = hyp_errs.min(dim=1).values
        mean_err = hyp_errs.mean(dim=1)
        err_gap = hyp_errs.max(dim=1).values - min_err
        err_drop = min_err0 - min_err
        # Cross-pair conflict: single best rule mean err MINUS mean over pairs of per-pair best rule err
        conflict = (min_err - pair_errs.min(dim=1).values.mean(dim=-1)).clamp(min=0.0)
        meta_in = torch.cat([
            z_win,
            err_vec,
            min_err.unsqueeze(-1),
            mean_err.unsqueeze(-1),
            err_gap.unsqueeze(-1),
            js_mean.unsqueeze(-1),
            js_max.unsqueeze(-1),
            err_drop.unsqueeze(-1),
            conflict.unsqueeze(-1),
        ], dim=-1)
        meta_logits = self.meta_head(meta_in)
        if self.meta_noise is not None and self._last_noise is not None:
            # Gate #18: tell the meta head HOW MUCH was set aside as noise. Real noise is one node in one support pair;
            # making a contradiction look consistent needs many nodes / several pairs.
            nz = self._last_noise                                                # (B, K, N)
            feats = torch.stack([nz.sum(dim=(1, 2)), (nz.sum(dim=2) > 0.5).float().mean(dim=1)], dim=-1)
            meta_logits = meta_logits + self.meta_noise(feats)
        meta_probs = F.softmax(meta_logits, dim=-1)

        read_gate = torch.zeros((B,), device=query_x.device)
        mem_sup_err = torch.zeros((B,), device=query_x.device)
        mem_max_sim = torch.zeros((B,), device=query_x.device)
        z_final = z_win

        # Sharp probability-space mixture over verified hypotheses
        p_int = torch.einsum(
            "bm,bmnac->bnac", pred_weights, F.softmax(hyp_q_logits, dim=-1)
        ).clamp(min=1e-7)

        if use_memory and mem_state is not None:
            mem_vec, mem_max_sim, has_mem = self.memory_bank.read(mem_state, hyp_slots, curr_step)
            # Grounded consistency check: how well does retrieved memory explain current support?
            mem_cand = mem_vec + self.mem_to_hyp(mem_vec)
            sx_flat = support_x.reshape(B * K, N, NUM_ATTRS)
            se_flat = support_edges.reshape(B * K, N, N)
            sm_flat = support_mask.reshape(B * K, N)
            c_mem = mem_cand.unsqueeze(1).expand(-1, K, -1).reshape(B * K, self.d_model)
            pred_mem_sup = self.world_predictor(sx_flat, se_flat, sm_flat, c_mem).view(
                B, K, N, NUM_ATTRS, ATTR_CARD
            )
            mem_sup_err = _weighted_support_ce(pred_mem_sup, support_y, support_x, support_mask)

            rg_feats = torch.cat([
                meta_probs,
                min_err.unsqueeze(-1),
                jsd.unsqueeze(-1),
                mem_sup_err.unsqueeze(-1),
                mem_max_sim.unsqueeze(-1),
            ], dim=-1)
            read_gate = has_mem * torch.sigmoid(self.memory_bank.read_gate_mlp(rg_feats)).squeeze(-1)
            z_final = (1.0 - read_gate.unsqueeze(-1)) * z_win + read_gate.unsqueeze(-1) * mem_cand

            mem_q_logits = self.world_predictor(query_x, query_edges, query_mask, mem_cand)
            p_mem = F.softmax(mem_q_logits, dim=-1).clamp(min=1e-7)
            rg4 = read_gate.view(B, 1, 1, 1)
            p_final = ((1.0 - rg4) * p_int + rg4 * p_mem).clamp(min=1e-7)
            query_logits = torch.log(p_final)
        else:
            query_logits = torch.log(p_int)

        mem_extra: dict[str, torch.Tensor] = {}
        if use_memory and mem_state is not None:
            # Separate intrinsic / memory-path query log-probs (read-gate self-supervision target in Stage B)
            mem_extra = {"logp_int": torch.log(p_int), "logp_mem": torch.log(p_mem), "has_mem": has_mem}

        return {
            **mem_extra,
            "query_logits": query_logits,
            "cond_mask": winning_cond_mask,
            "hyp_q_logits": hyp_q_logits,
            "pred_sup_logits": pred_sup_logits,
            "meta_logits": meta_logits,
            "meta_probs": meta_probs,
            "verify_err": min_err,
            "hyp_errs": hyp_errs,
            "hyp_probs": hyp_probs,
            "pred_weights": pred_weights,
            "hyp_slots": hyp_slots,
            "z_win": z_win,
            "z_final": z_final,
            "err_vec": err_vec,
            "jsd": js_max,
            "js_mean": js_mean,
            "js_max": js_max,
            "step_verify_errs": torch.stack(step_errs, dim=1),
            "read_gate": read_gate,
            "mem_sup_err": mem_sup_err,
            "mem_max_sim": mem_max_sim,
            # Gate #17: per support node "noise-likeness" of the final verification (None if noise_attr is off)
            **({"support_noise_score": self._last_noise} if self._last_noise is not None else {}),
        }

    def forward_session(
        self,
        session_batch: dict[str, torch.Tensor],
        n_steps: int | None = None,
        use_memory: bool = True,
        unprotected_write: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        """Process a 5-episode session `(B, L, ...)` sequentially with persistent DynamicMemoryBank."""
        B, L = session_batch["support_x"].shape[:2]
        device = session_batch["support_x"].device
        mem_state = self.memory_bank.init_state(B, device) if use_memory else None
        outputs: list[dict[str, torch.Tensor]] = []

        for t in range(L):
            out_t = self.forward(
                support_x=session_batch["support_x"][:, t],
                support_y=session_batch["support_y"][:, t],
                support_edges=session_batch["support_edges"][:, t],
                support_mask=session_batch["support_mask"][:, t],
                query_x=session_batch["query_x"][:, t],
                query_edges=session_batch["query_edges"][:, t],
                query_mask=session_batch["query_mask"][:, t],
                n_steps=n_steps,
                use_memory=use_memory,
                mem_state=mem_state,
                curr_step=t,
            )
            if use_memory and mem_state is not None:
                w_gate = self.memory_bank.compute_write_gate(
                    meta_probs=out_t["meta_probs"],
                    min_err=out_t["verify_err"],
                    jsd=out_t["jsd"],
                    unprotected=unprotected_write,
                    err_guard=self.cfg.write_err_guard,
                )
                out_t["write_gate"] = w_gate
                # Write verified z_win (using un-corrupted or self-verified hypothesis slot average)
                mem_state = self.memory_bank.write(
                    mem_state=mem_state,
                    key_vec=out_t["z_win"],
                    val_vec=out_t["z_win"],
                    curr_step=t,
                    write_gate=w_gate,
                )
            else:
                out_t["write_gate"] = torch.zeros((B,), device=device)
            outputs.append(out_t)

        return outputs

    def adapt_on_surprise(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        surprise_thresh: float = 0.25,
        contra_thresh: float = 1.01,
        steps: int = 40,
        lr: float = 5e-3,
        min_rel_drop: float = 0.25,
        holdout_drop: float = 0.15,
        holdout_mode: str = "split",
    ) -> dict:
        """Surprise-triggered rank-8 FastLoRAAdapter continual learning with holdout validation.

        holdout_mode: "split" = single split (last third of the flattened support pairs held out; original).
        "episode_loo" = Gate #16: leave-one-EPISODE-out over all B episodes (fresh LoRA + z per fold); the holdout
        drop criterion is applied to the MEAN after/before ratio across folds (same holdout_drop threshold).
        """
        B, K, N, _ = support_x.shape

        # Base check without LoRA
        self.world_predictor.set_lora_enabled(False)
        with torch.no_grad():
            dummy_qx = support_x[:, 0]
            dummy_qe = support_edges[:, 0]
            dummy_qm = support_mask[:, 0]
            base_out = self.forward(
                support_x, support_y, support_edges, support_mask,
                dummy_qx, dummy_qe, dummy_qm, use_memory=False,
            )
            if self.noise_attr:
                M_h = base_out["pred_sup_logits"].shape[1]
                ps_logits = base_out["pred_sup_logits"].reshape(B * M_h, K, N, NUM_ATTRS, ATTR_CARD)
                sy_m = support_y.unsqueeze(1).expand(-1, M_h, -1, -1, -1).reshape(B * M_h, K, N, NUM_ATTRS)
                sx_m = support_x.unsqueeze(1).expand(-1, M_h, -1, -1, -1).reshape(B * M_h, K, N, NUM_ATTRS)
                sm_m = support_mask.unsqueeze(1).expand(-1, M_h, -1, -1).reshape(B * M_h, K, N)
                err_before = float(_weighted_support_ce(ps_logits, sy_m, sx_m, sm_m).view(B, M_h).min(dim=1).values.mean().item())
            else:
                err_before = float(base_out["verify_err"].mean().item())
            p_contra = float(base_out["meta_probs"][:, META_CONTRADICTORY].mean().item())
            z_init = base_out["z_win"].mean(dim=0, keepdim=True).detach().clone()

        if err_before <= surprise_thresh:
            return {
                "accepted": False,
                "reason": "no_surprise",
                "err_before": err_before,
                "err_after": err_before,
                "holdout_before": err_before,
                "holdout_after": err_before,
                "p_contra": p_contra,
                "lora_state": None,
                "z_adapt": None,
            }
        if p_contra >= contra_thresh:
            return {
                "accepted": False,
                "reason": "contradictory_rejected",
                "err_before": err_before,
                "err_after": err_before,
                "holdout_before": err_before,
                "holdout_after": err_before,
                "p_contra": p_contra,
                "lora_state": None,
                "z_adapt": None,
            }

        saved_grad = {n: p.requires_grad for n, p in self.named_parameters()}
        sx_flat = support_x.reshape(B * K, N, NUM_ATTRS)
        sy_flat = support_y.reshape(B * K, N, NUM_ATTRS)
        se_flat = support_edges.reshape(B * K, N, N)
        sm_flat = support_mask.reshape(B * K, N)
        total_pairs = B * K
        n_val = max(1, total_pairs // 3)
        n_tr = total_pairs - n_val

        try:
            for p in self.parameters():
                p.requires_grad_(False)

            self.world_predictor.reset_lora()
            self.world_predictor.set_lora_enabled(True)
            lora_params = self.world_predictor.lora_parameters()
            for p in lora_params:
                p.requires_grad_(True)
            z_adapt = z_init.clone().requires_grad_(True)

            if holdout_mode == "episode_loo" and B >= 2:
                half_steps = max(8, steps // 2)
                ratios, hb_list, ha_list = [], [], []
                for f in range(B):
                    tr_e = [e for e in range(B) if e != f]
                    tx, ty = support_x[tr_e].reshape(-1, N, NUM_ATTRS), support_y[tr_e].reshape(-1, N, NUM_ATTRS)
                    te_, tm = support_edges[tr_e].reshape(-1, N, N), support_mask[tr_e].reshape(-1, N)
                    vx, vy, ve, vm = support_x[f], support_y[f], support_edges[f], support_mask[f]
                    self.world_predictor.reset_lora()
                    z_f = z_init.clone().requires_grad_(True)
                    with torch.no_grad():
                        hb = float(_weighted_support_ce(self.world_predictor(vx, ve, vm, z_init.expand(K, -1)).unsqueeze(0),
                                                        vy.unsqueeze(0), vx.unsqueeze(0), vm.unsqueeze(0)).mean().item())
                    opt_f = torch.optim.Adam(lora_params + [z_f], lr=lr)
                    with torch.enable_grad():
                        for _ in range(half_steps):
                            opt_f.zero_grad(set_to_none=True)
                            lt = _weighted_support_ce(self.world_predictor(tx, te_, tm, z_f.expand(tx.shape[0], -1)).unsqueeze(0),
                                                      ty.unsqueeze(0), tx.unsqueeze(0), tm.unsqueeze(0)).mean()
                            lt.backward()
                            torch.nn.utils.clip_grad_norm_(lora_params + [z_f], 2.0)
                            opt_f.step()
                    with torch.no_grad():
                        ha = float(_weighted_support_ce(self.world_predictor(vx, ve, vm, z_f.expand(K, -1)).unsqueeze(0),
                                                        vy.unsqueeze(0), vx.unsqueeze(0), vm.unsqueeze(0)).mean().item())
                    hb_list.append(hb); ha_list.append(ha); ratios.append(ha / max(hb, 1e-9))
                holdout_before, holdout_after = sum(hb_list) / len(hb_list), sum(ha_list) / len(ha_list)
                self.world_predictor.reset_lora()
                z_adapt = z_init.clone().requires_grad_(True)
                if sum(ratios) / len(ratios) >= 1.0 - holdout_drop:
                    return {
                        "accepted": False,
                        "reason": "inconsistent_holdout",
                        "err_before": err_before,
                        "err_after": holdout_after,
                        "holdout_before": holdout_before,
                        "holdout_after": holdout_after,
                        "p_contra": p_contra,
                        "lora_state": None,
                        "z_adapt": None,
                    }
            else:
                # Stage 1: Holdout consistency test on first n_tr pairs -> evaluate n_val held-out pairs
                with torch.no_grad():
                    c_val_0 = z_init.expand(n_val, -1)
                    val_logits_0 = self.world_predictor(
                        sx_flat[n_tr:], se_flat[n_tr:], sm_flat[n_tr:], c_val_0
                    ).unsqueeze(0)
                    holdout_before = float(
                        _weighted_support_ce(
                            val_logits_0, sy_flat[n_tr:].unsqueeze(0), sx_flat[n_tr:].unsqueeze(0), sm_flat[n_tr:].unsqueeze(0)
                        ).mean().item()
                    )

                half_steps = max(8, steps // 2)
                opt_check = torch.optim.Adam(lora_params + [z_adapt], lr=lr)
                with torch.enable_grad():
                    for _ in range(half_steps):
                        opt_check.zero_grad(set_to_none=True)
                        c_tr = z_adapt.expand(n_tr, -1)
                        logits_tr = self.world_predictor(
                            sx_flat[:n_tr], se_flat[:n_tr], sm_flat[:n_tr], c_tr
                        ).unsqueeze(0)
                        loss_tr = _weighted_support_ce(
                            logits_tr, sy_flat[:n_tr].unsqueeze(0), sx_flat[:n_tr].unsqueeze(0), sm_flat[:n_tr].unsqueeze(0)
                        ).mean()
                        loss_tr.backward()
                        torch.nn.utils.clip_grad_norm_(lora_params + [z_adapt], 2.0)
                        opt_check.step()

                with torch.no_grad():
                    c_val_1 = z_adapt.expand(n_val, -1)
                    val_logits_1 = self.world_predictor(
                        sx_flat[n_tr:], se_flat[n_tr:], sm_flat[n_tr:], c_val_1
                    ).unsqueeze(0)
                    holdout_after = float(
                        _weighted_support_ce(
                            val_logits_1, sy_flat[n_tr:].unsqueeze(0), sx_flat[n_tr:].unsqueeze(0), sm_flat[n_tr:].unsqueeze(0)
                        ).mean().item()
                    )

                if holdout_after >= holdout_before * (1.0 - holdout_drop):
                    return {
                        "accepted": False,
                        "reason": "inconsistent_holdout",
                        "err_before": err_before,
                        "err_after": holdout_after,
                        "holdout_before": holdout_before,
                        "holdout_after": holdout_after,
                        "p_contra": p_contra,
                        "lora_state": None,
                        "z_adapt": None,
                    }

            # Stage 2: Consolidate across ALL support pairs
            opt_full = torch.optim.Adam(lora_params + [z_adapt], lr=lr)
            with torch.enable_grad():
                for _ in range(steps):
                    opt_full.zero_grad(set_to_none=True)
                    c_exp = z_adapt.expand(total_pairs, -1)
                    logits = self.world_predictor(sx_flat, se_flat, sm_flat, c_exp).view(
                        B, K, N, NUM_ATTRS, ATTR_CARD
                    )
                    loss = _weighted_support_ce(logits, support_y, support_x, support_mask).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params + [z_adapt], 2.0)
                    opt_full.step()

            with torch.no_grad():
                c_exp = z_adapt.expand(total_pairs, -1)
                logits_after = self.world_predictor(sx_flat, se_flat, sm_flat, c_exp).view(
                    B, K, N, NUM_ATTRS, ATTR_CARD
                )
                err_after = float(
                    _weighted_support_ce(logits_after, support_y, support_x, support_mask).mean().item()
                )

            accepted = err_after < err_before * (1.0 - min_rel_drop)
            lora_state = (
                {k: v.detach().clone() for k, v in self.world_predictor.state_dict().items() if "lora_" in k}
                if accepted
                else None
            )
            z_out = z_adapt.detach().clone() if accepted else None

            return {
                "accepted": accepted,
                "reason": "adapted" if accepted else "insufficient_drop",
                "err_before": err_before,
                "err_after": err_after,
                "holdout_before": holdout_before,
                "holdout_after": holdout_after,
                "p_contra": p_contra,
                "lora_state": lora_state,
                "z_adapt": z_out,
            }
        finally:
            self.world_predictor.set_lora_enabled(False)
            for n, p in self.named_parameters():
                p.requires_grad_(saved_grad[n])

    def predict_with_adapter(
        self,
        query_x: torch.Tensor,
        query_edges: torch.Tensor,
        query_mask: torch.Tensor,
        lora_state: dict[str, torch.Tensor],
        z_adapt: torch.Tensor,
    ) -> torch.Tensor:
        """Predict query logits using an accepted FastLoRAAdapter snapshot, then disable cleanly."""
        self.world_predictor.load_state_dict(lora_state, strict=False)
        self.world_predictor.set_lora_enabled(True)
        with torch.no_grad():
            c_exp = z_adapt.expand(query_x.shape[0], -1)
            logits = self.world_predictor(query_x, query_edges, query_mask, c_exp)
        self.world_predictor.set_lora_enabled(False)
        return logits
