"""Unified ThoughtBox-Conditioned I/O Language Model (docs/designs/unified_protomind_plan.md v2.1 §4, §5.4).

Architecture:
- ProtoMindLM: Causal Transformer I/O model grown from scratch (no borrowed weights/tokenizer).
  Supports optional language-independent ThoughtBox prefix conditioning (n_prefix=4 slots):
  - When thought_prefix is None (Stage 2 pretraining / LM-only ablation), runs pure causal text modeling.
  - When thought_prefix is provided (Stage 4 integrated dialogue), attends to 4 ThoughtBox prefix tokens
    representing (epistemic_state, speech_act, polarity, concept_vec).
- ThoughtBoxEmbedder: Projects language-independent ThoughtBox signals into prefix tokens (zero-init out).
- WorkspaceProjector: Reads contextual hidden states from ProtoMindLM.encode_hidden() and outputs both
  discrete slot predictions (speech_act, polarity, entity/element spans) and straight-through continuous
  relaxations (Plan §4.4) with an MDL sparsity penalty so gradients flow end-to-end from speaking back
  into workspace projection.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from models.protomind_core import N_ACTS, N_STATES, N_UNKNOWN_KINDS

_HAS_RMS_NORM = hasattr(F, "rms_norm")


def _probe_sdpa_gqa() -> bool:
    try:
        q = torch.zeros(1, 2, 1, 4)
        k = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


_HAS_SDPA_GQA = _probe_sdpa_gqa()


class ThoughtBoxEmbedder(nn.Module):
    """Project language-independent ThoughtBox tuple + concept slots into `n_prefix` prefix tokens."""

    def __init__(
        self,
        d_model: int = 384,
        n_prefix: int = 4,
        slot_separated: bool = True,
        n_ent_slots: int = 4,
        n_el_slots: int = 4,
        desk_mode: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_prefix = n_prefix
        self.slot_separated = slot_separated
        self.n_ent_slots = n_ent_slots
        self.n_el_slots = n_el_slots
        self.desk_mode = bool(desk_mode)
        self.register_buffer("_desk_mode_flag", torch.tensor(1 if desk_mode else 0, dtype=torch.uint8))
        self.token_slots = bool(slot_separated and n_prefix >= (2 + n_ent_slots + n_el_slots))
        self.state_emb = nn.Embedding(N_STATES, d_model)
        self.act_emb = nn.Embedding(N_ACTS, d_model)
        self.pol_emb = nn.Embedding(3, d_model)   # 0:-1 (negative), 1:0 (neutral/unknown), 2:+1 (positive)
        self.concept_proj = nn.Linear(d_model, d_model)
        if slot_separated:
            self.unk_kind_emb = nn.Embedding(N_UNKNOWN_KINDS, d_model)
            self.entity_proj = nn.Linear(d_model, d_model)
            self.element_proj = nn.Linear(d_model, d_model)
            self.null_entity_emb = nn.Parameter(torch.zeros(1, d_model))
            self.null_element_emb = nn.Parameter(torch.zeros(1, d_model))
            self.slot_type_emb = nn.Embedding(n_prefix, d_model)
            with torch.no_grad():
                nn.init.normal_(self.entity_proj.weight, std=0.02)
                self.entity_proj.weight.add_(0.25 * torch.eye(d_model))
                nn.init.zeros_(self.entity_proj.bias)
                nn.init.normal_(self.element_proj.weight, std=0.02)
                self.element_proj.weight.add_(0.25 * torch.eye(d_model))
                nn.init.zeros_(self.element_proj.bias)
            mlp_out_dim = d_model
        else:
            mlp_out_dim = n_prefix * d_model
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, mlp_out_dim),
        )
        self.out_norm = nn.LayerNorm(d_model)
        # Match gentle initial injection scale so pretrained LM activations remain stable at step 0
        nn.init.normal_(self.mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)
        self.gate = nn.Parameter(torch.tensor(0.10))

    @classmethod
    def from_state_dict(
        cls,
        sd: dict[str, torch.Tensor],
        *,
        d_model: int,
        n_prefix: int = 4,
    ) -> ThoughtBoxEmbedder:
        """Load 10-slot token-level, 4-slot pooled, or legacy fused ThoughtBoxEmbedder checkpoints."""
        w = sd.get("mlp.3.weight")
        slot_w = sd.get("slot_type_emb.weight")
        inferred_np = int(slot_w.shape[0]) if slot_w is not None else n_prefix
        is_legacy = (w is not None and w.shape[0] == inferred_np * d_model and inferred_np > 1 and slot_w is None)
        has_flag = "_desk_mode_flag" in sd
        desk_mode = bool(int(sd["_desk_mode_flag"].item())) if has_flag else False
        emb = cls(d_model=d_model, n_prefix=inferred_np, slot_separated=not is_legacy, desk_mode=desk_mode)
        sd_load = sd if has_flag else {**sd, "_desk_mode_flag": torch.tensor(0, dtype=torch.uint8)}
        emb.load_state_dict(sd_load)
        return emb

    def forward(
        self,
        state_probs_or_ids: torch.Tensor,
        act_probs_or_ids: torch.Tensor,
        pol_probs_or_ids: torch.Tensor,
        concept_vec: torch.Tensor | None = None,
        *,
        entity_vec: torch.Tensor | None = None,
        element_vec: torch.Tensor | None = None,
        unk_kind_ids: torch.Tensor | None = None,
        has_entity: torch.Tensor | None = None,
        has_element: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Accept discrete IDs `(B,)` or soft probs `(B, C)` plus pooled `(B, D)` or token-level `(B, S, D)` slots."""
        if state_probs_or_ids.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            h_state = self.state_emb(state_probs_or_ids)
            is_empty = (state_probs_or_ids == 0)
            is_inquiry = (state_probs_or_ids == 4)
        else:
            h_state = state_probs_or_ids @ self.state_emb.weight
            is_empty = (state_probs_or_ids[:, 0] > 0.5)
            is_inquiry = (state_probs_or_ids[:, 4] > 0.5) if state_probs_or_ids.shape[-1] > 4 else torch.zeros_like(is_empty)

        B = h_state.shape[0]
        if self.desk_mode:
            h_act = torch.zeros_like(h_state)
        elif act_probs_or_ids.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            h_act = self.act_emb(act_probs_or_ids)
        else:
            h_act = act_probs_or_ids @ self.act_emb.weight

        if pol_probs_or_ids.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            pol_eff = torch.where(is_empty, torch.ones_like(pol_probs_or_ids), pol_probs_or_ids) if self.desk_mode else pol_probs_or_ids
            h_pol = self.pol_emb(pol_eff)
        else:
            h_pol = pol_probs_or_ids @ self.pol_emb.weight
            if self.desk_mode:
                neutral_pol = self.pol_emb.weight[1].view(1, self.d_model).expand(B, -1)
                h_pol = torch.where(is_empty.unsqueeze(-1), neutral_pol, h_pol)

        if concept_vec is None:
            h_c = torch.zeros_like(h_state)
        else:
            h_c = self.concept_proj(concept_vec.to(self.concept_proj.weight.dtype))
            if self.desk_mode:
                h_c = h_c * (~is_empty).unsqueeze(-1).to(h_c.dtype)

        if not self.slot_separated:
            fused = h_state + h_act + h_pol + h_c
            prefix = self.mlp(fused).view(B, self.n_prefix, self.d_model)
            return self.gate * self.out_norm(prefix) * (0.25 * math.sqrt(self.d_model))

        if unk_kind_ids is None:
            h_unk = self.unk_kind_emb(torch.zeros(B, dtype=torch.long, device=h_state.device))
        else:
            unk_in = torch.where(is_inquiry, unk_kind_ids, torch.zeros_like(unk_kind_ids)) if self.desk_mode else unk_kind_ids
            h_unk = self.unk_kind_emb(unk_in)

        if self.token_slots:
            def _fill_token_slots(
                vec: torch.Tensor | None,
                mask_in: torch.Tensor | None,
                proj: nn.Linear,
                null_p: nn.Parameter,
                n_slots: int,
            ) -> torch.Tensor:
                if self.desk_mode:
                    null_s = null_p.view(1, 1, self.d_model).expand(B, n_slots, self.d_model)
                else:
                    null_s = (null_p.view(1, 1, self.d_model) + 0.35 * h_c.unsqueeze(1)).expand(B, n_slots, self.d_model)
                if vec is None:
                    return null_s
                if vec.dim() == 2:
                    v_exp = torch.zeros(B, n_slots, self.d_model, dtype=vec.dtype, device=vec.device)
                    v_exp[:, 0] = vec
                    m_exp = torch.zeros(B, n_slots, dtype=torch.bool, device=vec.device)
                    m_exp[:, 0] = True if mask_in is None else mask_in.bool().view(B)
                else:
                    S = vec.shape[1]
                    if S >= n_slots:
                        v_exp = vec[:, :n_slots]
                    else:
                        pad = torch.zeros(B, n_slots - S, self.d_model, dtype=vec.dtype, device=vec.device)
                        v_exp = torch.cat([vec, pad], dim=1)
                    if mask_in is None:
                        m_exp = torch.zeros(B, n_slots, dtype=torch.bool, device=vec.device)
                        m_exp[:, : min(S, n_slots)] = True
                    elif mask_in.dim() == 1:
                        m_exp = mask_in.bool().view(B, 1).expand(B, n_slots)
                    elif mask_in.shape[1] >= n_slots:
                        m_exp = mask_in[:, :n_slots].bool()
                    else:
                        mpad = torch.zeros(B, n_slots - mask_in.shape[1], dtype=torch.bool, device=vec.device)
                        m_exp = torch.cat([mask_in.bool(), mpad], dim=1)
                if self.desk_mode:
                    m_exp = m_exp & (~is_empty).unsqueeze(1)
                proj_s = proj(v_exp.to(proj.weight.dtype)) + 0.15 * h_c.unsqueeze(1)
                w_m = m_exp.unsqueeze(-1).to(proj_s.dtype)
                return w_m * proj_s + (1.0 - w_m) * null_s

            ent_slots = _fill_token_slots(entity_vec, has_entity, self.entity_proj, self.null_entity_emb, self.n_ent_slots)
            el_slots = _fill_token_slots(element_vec, has_element, self.element_proj, self.null_element_emb, self.n_el_slots)
            core_slots = [(h_state + h_act).unsqueeze(1), (h_pol + h_unk).unsqueeze(1), ent_slots, el_slots]
            used = 2 + self.n_ent_slots + self.n_el_slots
            if self.n_prefix > used:
                core_slots.append(h_c.unsqueeze(1).expand(B, self.n_prefix - used, self.d_model))
            slots = torch.cat(core_slots, dim=1)[:, : self.n_prefix]
        else:
            def _collapse_vec(v: torch.Tensor | None, m: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
                if v is None or v.dim() == 2:
                    return v, m
                if m is None or m.dim() == 1:
                    return v.mean(dim=1), m
                wf = m.to(dtype=v.dtype).unsqueeze(-1)
                return (v * wf).sum(dim=1) / wf.sum(dim=1).clamp_min(1.0), m.any(dim=-1)

            ev2, hem2 = _collapse_vec(entity_vec, has_entity)
            lv2, hlm2 = _collapse_vec(element_vec, has_element)
            null_ent = self.null_entity_emb.expand(B, -1) if self.desk_mode else (self.null_entity_emb.expand(B, -1) + 0.5 * h_c)
            if ev2 is None:
                h_ent = null_ent
            else:
                proj_ent = self.entity_proj(ev2.to(self.entity_proj.weight.dtype)) + 0.25 * h_c
                if hem2 is not None:
                    m_ent = hem2.view(B, 1)
                    if self.desk_mode:
                        m_ent = m_ent & (~is_empty).view(B, 1)
                    m_ent_f = m_ent.to(proj_ent.dtype)
                    h_ent = m_ent_f * proj_ent + (1.0 - m_ent_f) * null_ent
                elif self.desk_mode:
                    m_ent_f = (~is_empty).view(B, 1).to(proj_ent.dtype)
                    h_ent = m_ent_f * proj_ent + (1.0 - m_ent_f) * null_ent
                else:
                    h_ent = proj_ent

            null_el = self.null_element_emb.expand(B, -1) if self.desk_mode else (self.null_element_emb.expand(B, -1) + 0.5 * h_c)
            if lv2 is None:
                h_el = null_el
            else:
                proj_el = self.element_proj(lv2.to(self.element_proj.weight.dtype)) + 0.25 * h_c
                if hlm2 is not None:
                    m_el = hlm2.view(B, 1)
                    if self.desk_mode:
                        m_el = m_el & (~is_empty).view(B, 1)
                    m_el_f = m_el.to(proj_el.dtype)
                    h_el = m_el_f * proj_el + (1.0 - m_el_f) * null_el
                elif self.desk_mode:
                    m_el_f = (~is_empty).view(B, 1).to(proj_el.dtype)
                    h_el = m_el_f * proj_el + (1.0 - m_el_f) * null_el
                else:
                    h_el = proj_el

            base_slots = [h_state + h_act, h_pol + h_unk, h_ent, h_el]
            if self.n_prefix == 1:
                slots = (h_state + h_act + h_pol + h_unk + h_ent + h_el).unsqueeze(1)
            elif self.n_prefix <= 4:
                slots = torch.stack(base_slots[: self.n_prefix], dim=1)
            else:
                extra = [h_c for _ in range(self.n_prefix - 4)]
                slots = torch.stack(base_slots + extra, dim=1)

        slot_pos = self.slot_type_emb(torch.arange(self.n_prefix, device=h_state.device)).unsqueeze(0)
        prefix = self.mlp(slots + slot_pos)
        return self.gate * self.out_norm(prefix) * (0.25 * math.sqrt(self.d_model))


class WorkspaceProjector(nn.Module):
    """Map hidden states of an utterance `H (B, T, D)` into innate workspace slot distributions (§4.4)."""

    def __init__(self, d_model: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.pool_q = nn.Linear(d_model, 1)
        self.act_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_ACTS))
        self.pol_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        self.entity_head = nn.Linear(d_model, 2)    # [start_logit, inside_logit]
        self.element_head = nn.Linear(d_model, 2)   # [start_logit, inside_logit]
        self.concept_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        hidden = hidden.to(self.pool_q.weight.dtype)
        B, T, _ = hidden.shape
        att_logits = self.pool_q(hidden).squeeze(-1)   # (B, T)
        if attention_mask is not None:
            att_logits = att_logits.masked_fill(~attention_mask.bool(), torch.finfo(att_logits.dtype).min)
        att = torch.softmax(att_logits, dim=-1)
        pooled = torch.bmm(att.unsqueeze(1), hidden).squeeze(1)   # (B, D)

        act_logits = self.act_head(pooled)
        pol_logits = self.pol_head(pooled)
        entity_logits = self.entity_head(hidden)
        element_logits = self.element_head(hidden)

        # Attention-weighted concept vector focused on predicted entity + element positions
        span_scores = torch.sigmoid(entity_logits[..., 1]) + torch.sigmoid(element_logits[..., 1])
        if attention_mask is not None:
            span_scores = span_scores * attention_mask.float()
        span_w = span_scores / span_scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        concept_vec = self.concept_head(torch.bmm(span_w.unsqueeze(1), hidden).squeeze(1))
        return {
            "act_logits": act_logits,
            "pol_logits": pol_logits,
            "entity_logits": entity_logits,
            "element_logits": element_logits,
            "concept_vec": concept_vec,
        }

    @staticmethod
    def straight_through(logits: torch.Tensor, tau: float = 1.0, hard: bool = True) -> torch.Tensor:
        p = torch.softmax(logits / tau, dim=-1)
        if not hard:
            return p
        idx = p.argmax(dim=-1, keepdim=True)
        hard_oh = torch.zeros_like(p).scatter_(-1, idx, 1.0)
        return (hard_oh - p).detach() + p

    def soft_thought_inputs(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None,
                            tau: float = 1.0, hard: bool = True) -> dict[str, torch.Tensor]:
        out = self.forward(hidden, attention_mask=attention_mask)
        out["act_probs"] = self.straight_through(out["act_logits"], tau=tau, hard=hard)
        out["pol_probs"] = self.straight_through(out["pol_logits"], tau=tau, hard=hard)
        return out

    @staticmethod
    def mdl_sparsity_loss(probs_batch: torch.Tensor) -> torch.Tensor:
        """Entropy minimization + low batch dispersion penalty encouraging reuse of shared polarity/element codes."""
        ent = -(probs_batch * probs_batch.clamp_min(1e-8).log()).sum(dim=-1).mean()
        return ent


class _RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_RMS_NORM:
            return F.rms_norm(x.float(), (self.dim,), self.weight.float(), self.eps).to(x.dtype)
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build split-half RoPE cosine/sine tables of shape `(seq_len, head_dim)`."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    L = q.shape[2]
    c = cos[:L].unsqueeze(0).unsqueeze(0).to(q.dtype)
    s = sin[:L].unsqueeze(0).unsqueeze(0).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class _ModernCausalBlock(nn.Module):
    """Pre-RMSNorm causal Transformer block with RoPE, GQA, SDPA, and SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        n_layers: int = 12,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.dropout = float(dropout)

        self.attn_norm = _RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

        self.ffn_norm = _RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        std_proj = 0.02
        std_out = 0.02 / math.sqrt(2.0 * max(1, n_layers))
        for m in (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.up_proj):
            nn.init.normal_(m.weight, std=std_proj)
        nn.init.normal_(self.o_proj.weight, std=std_out)
        nn.init.normal_(self.down_proj.weight, std=std_out)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        B, L, _ = h.shape
        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        drop_p = self.dropout if self.training else 0.0
        if self.n_rep > 1 and _HAS_SDPA_GQA:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=drop_p,
                is_causal=True,
                enable_gqa=True,
            )
        else:
            if self.n_rep > 1:
                k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, L, self.head_dim).reshape(B, self.n_heads, L, self.head_dim)
                v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, L, self.head_dim).reshape(B, self.n_heads, L, self.head_dim)
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=drop_p,
                is_causal=True,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, -1)
        x = x + self.resid_drop(self.o_proj(attn_out))

        h2 = self.ffn_norm(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        x = x + self.resid_drop(ffn_out)
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h = self.attn_norm(x)
        B, L, _ = h.shape
        q = self.q_proj(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)
        if self.n_rep > 1 and _HAS_SDPA_GQA:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=(kv_cache is None and L > 1),
                enable_gqa=True,
            )
        else:
            k_att, v_att = k, v
            if self.n_rep > 1:
                total_len = k.shape[2]
                k_att = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, total_len, self.head_dim).reshape(B, self.n_heads, total_len, self.head_dim)
                v_att = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, total_len, self.head_dim).reshape(B, self.n_heads, total_len, self.head_dim)
            attn_out = F.scaled_dot_product_attention(
                q, k_att, v_att,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=(kv_cache is None and L > 1),
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, -1)
        x = x + self.resid_drop(self.o_proj(attn_out))

        h2 = self.ffn_norm(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        x = x + self.resid_drop(ffn_out)
        return x, new_kv


def _default_swiglu_ff_dim(d_model: int) -> int:
    align = 256 if d_model >= 256 else 32
    raw = int((8 * d_model) / 3)
    return max(align, ((raw + align - 1) // align) * align)


class PointerCopyHead(nn.Module):
    """Learned Pointer-Generator copy gate + unpooled workspace-token attention head.

    Produces a soft copy distribution over `copy_ids` (workspace slot tokens) and blends
    it with the vocabulary distribution via a learned context-dependent generation gate
    `p_gen = sigmoid(W_g [h_aug; ctx])`, with zero lexical or language-specific rules.
    """

    def __init__(self, d_model: int, copy_dim: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.copy_dim = min(int(copy_dim), self.d_model)
        self.mem_norm = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.copy_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.copy_dim, bias=False)
        self.ws_out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ws_res_scale = nn.Parameter(torch.zeros(1))
        self.gate_proj = nn.Linear(self.d_model * 2, 1)
        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.normal_(self.ws_out_proj.weight, std=0.02)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        with torch.no_grad():
            self.gate_proj.bias.fill_(1.0)

    def compute_context(
        self,
        h: torch.Tensor,
        mem_emb: torch.Tensor,
        copy_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute unpooled workspace context vector and scalar `(p_gen_eff, p_copy)` gate."""
        has_copy = copy_mask.any(dim=-1)
        m_norm = self.mem_norm(mem_emb)
        q = self.q_proj(h)
        k = self.k_proj(m_norm)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() / math.sqrt(self.copy_dim)
        scores = scores.masked_fill(~copy_mask[:, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * copy_mask[:, None, :].float()
        denom = attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        attn = torch.where(has_copy[:, None, None], attn / denom, torch.zeros_like(attn))

        ctx = torch.matmul(attn.to(m_norm.dtype), m_norm)
        h_aug = h + self.ws_out_proj(ctx) * self.ws_res_scale
        gate_in = torch.cat([h_aug, ctx], dim=-1)
        p_gen = torch.sigmoid(self.gate_proj(gate_in).float())
        p_copy = (1.0 - p_gen) * has_copy[:, None, None].float()
        p_gen_eff = 1.0 - p_copy
        return h_aug, attn, p_gen_eff, p_copy

    def mix_log_probs(
        self,
        vocab_logits: torch.Tensor,
        attn: torch.Tensor,
        p_gen_eff: torch.Tensor,
        p_copy: torch.Tensor,
        copy_ids: torch.Tensor,
        copy_mask: torch.Tensor,
        *,
        return_copy_dist: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Mix vocabulary softmax and workspace copy attention in fp32 log-probability space."""
        B, T, V = vocab_logits.shape
        M = copy_ids.shape[1]
        p_vocab = torch.softmax(vocab_logits.float(), dim=-1)
        p_copy_dist = torch.zeros_like(p_vocab)
        idx = copy_ids.clamp(0, V - 1).unsqueeze(1).expand(B, T, M)
        weights = attn.float() * copy_mask[:, None, :].float()
        p_copy_dist.scatter_add_(-1, idx, weights)
        p_final = (p_gen_eff.float() * p_vocab + p_copy.float() * p_copy_dist).clamp_min(1e-12)
        log_probs = torch.log(p_final)
        if return_copy_dist:
            return log_probs, p_copy_dist
        return log_probs


class ProtoMindLM(nn.Module):
    """ThoughtBox-conditioned causal Transformer language I/O backbone."""

    # Class-level defaults keep subclasses/test doubles that bypass `__init__` on the legacy (no-copy) path.
    # NOTE: `pointer_copy` must NOT be a class attribute (it would shadow the registered nn.Module submodule).
    use_pointer_copy: bool = False
    pointer_copy_dim: int = 256
    last_copy_gate_mean: "float | None" = None

    def __init__(
        self,
        n_vocab: int,
        d_model: int = 384,
        n_layers: int = 8,
        n_heads: int = 6,
        ctx: int = 256,
        dropout: float = 0.1,
        n_prefix: int = 4,
        *,
        arch: str = "legacy",
        n_kv_heads: int | None = None,
        d_ff: int | None = None,
        rope_theta: float = 10000.0,
        grad_checkpoint: bool = False,
        prefix_scale: float | None = None,
        use_pointer_copy: bool = False,
        pointer_copy_dim: int = 256,
    ) -> None:
        super().__init__()
        if arch not in ("legacy", "modern"):
            raise ValueError(f"Unknown ProtoMindLM arch: {arch!r}")
        self.arch = arch
        self._use_kv_cache = True
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ctx = ctx
        self.dropout = dropout
        self.n_prefix = n_prefix
        self.grad_checkpoint = bool(grad_checkpoint)
        self.use_pointer_copy = bool(use_pointer_copy)
        self.pointer_copy_dim = int(pointer_copy_dim)
        self.last_copy_gate_mean: float | None = None

        self.emb = nn.Embedding(n_vocab, d_model)
        self.head = nn.Linear(d_model, n_vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        self.pointer_copy = (
            PointerCopyHead(d_model, copy_dim=self.pointer_copy_dim)
            if self.use_pointer_copy
            else None
        )

        if arch == "legacy":
            self._emb_scale = math.sqrt(d_model)
            self.prefix_scale = 1.0
            self.n_kv_heads = n_heads
            self.d_ff = 4 * d_model
            self.rope_theta = rope_theta
            self.pos = nn.Embedding(ctx + n_prefix, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model, n_heads, 4 * d_model, dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, n_layers)
            self.norm = nn.LayerNorm(d_model)
            nn.init.normal_(self.pos.weight, std=0.02)
            with torch.no_grad():
                self.pos.weight[ctx:].zero_()
            total_max = ctx + n_prefix
            self.register_buffer(
                "mask",
                torch.triu(torch.full((total_max, total_max), float("-inf")), diagonal=1),
                persistent=False,
            )
        else:
            self._emb_scale = 1.0
            self.prefix_scale = float(prefix_scale) if prefix_scale is not None else (1.0 / math.sqrt(d_model))
            self.n_kv_heads = int(n_kv_heads if n_kv_heads is not None else n_heads)
            self.d_ff = int(d_ff if d_ff is not None else _default_swiglu_ff_dim(d_model))
            self.rope_theta = float(rope_theta)
            self.prefix_pos = nn.Embedding(max(1, n_prefix), d_model)
            with torch.no_grad():
                self.prefix_pos.weight.zero_()
            self.blocks = nn.ModuleList([
                _ModernCausalBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_kv_heads=self.n_kv_heads,
                    d_ff=self.d_ff,
                    dropout=dropout,
                    n_layers=n_layers,
                )
                for _ in range(n_layers)
            ])
            self.norm = _RMSNorm(d_model)
            cos, sin = _build_rope_cache(ctx + max(1, n_prefix), d_model // n_heads, self.rope_theta)
            self.register_buffer("_rope_cos", cos, persistent=False)
            self.register_buffer("_rope_sin", sin, persistent=False)

    def set_grad_checkpoint(self, enabled: bool) -> None:
        self.grad_checkpoint = bool(enabled)

    def config(self) -> dict:
        cfg = {
            "arch": self.arch,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "ctx": self.ctx,
            "dropout": self.dropout,
            "n_prefix": self.n_prefix,
        }
        if self.arch == "modern":
            cfg["n_kv_heads"] = self.n_kv_heads
            cfg["d_ff"] = self.d_ff
            cfg["rope_theta"] = self.rope_theta
            cfg["prefix_scale"] = self.prefix_scale
        if self.use_pointer_copy:
            cfg["use_pointer_copy"] = True
            cfg["pointer_copy_dim"] = self.pointer_copy_dim
        return cfg

    @classmethod
    def from_config(cls, n_vocab: int, cfg: dict, **overrides) -> "ProtoMindLM":
        """Instantiate either legacy or modern ProtoMindLM from saved `model_config.json`."""
        merged = dict(cfg)
        merged.update(overrides)
        arch = merged.get("arch", "legacy")
        return cls(
            n_vocab,
            d_model=int(merged["d_model"]),
            n_layers=int(merged["n_layers"]),
            n_heads=int(merged["n_heads"]),
            ctx=int(merged["ctx"]),
            dropout=float(merged.get("dropout", 0.1)),
            n_prefix=int(merged.get("n_prefix", 4)),
            arch=arch,
            n_kv_heads=merged.get("n_kv_heads"),
            d_ff=merged.get("d_ff"),
            rope_theta=float(merged.get("rope_theta", 10000.0)),
            grad_checkpoint=bool(merged.get("grad_checkpoint", False)),
            prefix_scale=merged.get("prefix_scale", 1.0),
            use_pointer_copy=bool(merged.get("use_pointer_copy", False)),
            pointer_copy_dim=int(merged.get("pointer_copy_dim", 256)),
        )

    @classmethod
    def expand_modern_depth(
        cls,
        src: "ProtoMindLM",
        target_layers: int,
        *,
        noise_std: float = 1e-4,
        seed: int = 20261130,
    ) -> "ProtoMindLM":
        """Function-preserving interleaved depth expansion with zero-init residual projections."""
        if src.arch != "modern":
            raise ValueError(f"expand_modern_depth requires arch='modern', got {src.arch!r}")
        if target_layers <= src.n_layers:
            raise ValueError(f"target_layers ({target_layers}) must exceed src.n_layers ({src.n_layers})")

        ref_p = src.emb.weight
        dst = cls.from_config(src.emb.num_embeddings, src.config(), n_layers=int(target_layers)).to(
            device=ref_p.device, dtype=ref_p.dtype
        )

        L_s = src.n_layers
        if target_layers == 2 * L_s:
            base_positions = [2 * i for i in range(L_s)]
        elif L_s == 1:
            base_positions = [0]
        else:
            base_positions = [int(round(i * (target_layers - 1) / (L_s - 1))) for i in range(L_s)]

        base_map = {pos: i for i, pos in enumerate(base_positions)}
        gen = torch.Generator(device=ref_p.device)
        gen.manual_seed(int(seed))

        with torch.no_grad():
            dst.emb.weight.copy_(src.emb.weight)
            dst.prefix_pos.weight.copy_(src.prefix_pos.weight)
            dst.norm.weight.copy_(src.norm.weight)

            for dst_idx in range(target_layers):
                dst_blk = dst.blocks[dst_idx]
                if dst_idx in base_map:
                    src_blk = src.blocks[base_map[dst_idx]]
                    dst_blk.load_state_dict(src_blk.state_dict())
                    continue

                src_idx = max((i for i, bp in enumerate(base_positions) if bp < dst_idx), default=0)
                src_blk = src.blocks[src_idx]
                dst_blk.attn_norm.weight.copy_(src_blk.attn_norm.weight)
                dst_blk.ffn_norm.weight.copy_(src_blk.ffn_norm.weight)
                dst_blk.q_proj.weight.copy_(src_blk.q_proj.weight)
                dst_blk.k_proj.weight.copy_(src_blk.k_proj.weight)
                dst_blk.v_proj.weight.copy_(src_blk.v_proj.weight)
                dst_blk.gate_proj.weight.copy_(src_blk.gate_proj.weight)
                dst_blk.up_proj.weight.copy_(src_blk.up_proj.weight)
                if noise_std > 0.0:
                    q_noise = torch.randn(dst_blk.q_proj.weight.shape, generator=gen, device=ref_p.device, dtype=torch.float32) * float(noise_std)
                    u_noise = torch.randn(dst_blk.up_proj.weight.shape, generator=gen, device=ref_p.device, dtype=torch.float32) * float(noise_std)
                    dst_blk.q_proj.weight.add_(q_noise.to(dst_blk.q_proj.weight.dtype))
                    dst_blk.up_proj.weight.add_(u_noise.to(dst_blk.up_proj.weight.dtype))
                dst_blk.o_proj.weight.zero_()
                dst_blk.down_proj.weight.zero_()
        return dst

    def encode_hidden(self, x: torch.Tensor, thought_prefix: torch.Tensor | None = None) -> torch.Tensor:
        B, T = x.shape
        tok_h = self.emb(x) * self._emb_scale
        if self.arch == "legacy":
            pos_tok = self.pos(torch.arange(T, device=x.device)).unsqueeze(0)
            if thought_prefix is None:
                h = self.blocks(tok_h + pos_tok, mask=self.mask[:T, :T], is_causal=True)
                return self.norm(h)
            P = thought_prefix.shape[1]
            pos_pre = self.pos(torch.arange(self.ctx, self.ctx + P, device=x.device)).unsqueeze(0)
            seq = torch.cat([thought_prefix + pos_pre, tok_h + pos_tok], dim=1)   # (B, P+T, D)
            h = self.blocks(seq, mask=self.mask[:P + T, :P + T], is_causal=True)
            return self.norm(h[:, P:, :])

        if thought_prefix is None:
            P = 0
            h = tok_h
        else:
            P = thought_prefix.shape[1]
            p_idx = torch.arange(P, device=x.device)
            pos_pre = self.prefix_pos(p_idx).unsqueeze(0)
            h = torch.cat([thought_prefix.to(tok_h.dtype) * self.prefix_scale + pos_pre, tok_h], dim=1)
        need_len = P + T
        if need_len > self._rope_cos.shape[0]:
            cos, sin = _build_rope_cache(
                need_len, self.d_model // self.n_heads, self.rope_theta,
                device=x.device, dtype=self._rope_cos.dtype,
            )
            self.register_buffer("_rope_cos", cos, persistent=False)
            self.register_buffer("_rope_sin", sin, persistent=False)
        cos = self._rope_cos[:need_len]
        sin = self._rope_sin[:need_len]
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                h = _grad_checkpoint(blk, h, cos, sin, use_reentrant=False)
            else:
                h = blk(h, cos, sin)
        h = self.norm(h)
        return h if P == 0 else h[:, P:, :]

    @torch.no_grad()
    def forward_with_cache(
        self,
        x: torch.Tensor,
        thought_prefix: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        """Incremental KV-cached forward pass for `arch == 'modern'` returning `(last_logits_or_h, new_kvs, next_pos)`."""
        if self.arch != "modern":
            raise RuntimeError("forward_with_cache requires arch='modern'")
        tok_h = self.emb(x) * self._emb_scale
        if past_kvs is None:
            if thought_prefix is None:
                h = tok_h
            else:
                P = thought_prefix.shape[1]
                p_idx = torch.arange(P, device=x.device)
                pos_pre = self.prefix_pos(p_idx).unsqueeze(0)
                h = torch.cat([thought_prefix.to(tok_h.dtype) * self.prefix_scale + pos_pre, tok_h], dim=1)
        else:
            h = tok_h
        L = h.shape[1]
        need_len = pos_offset + L
        if need_len > self._rope_cos.shape[0]:
            cos_ext, sin_ext = _build_rope_cache(
                need_len, self.d_model // self.n_heads, self.rope_theta,
                device=x.device, dtype=self._rope_cos.dtype,
            )
            self.register_buffer("_rope_cos", cos_ext, persistent=False)
            self.register_buffer("_rope_sin", sin_ext, persistent=False)
        cos = self._rope_cos[pos_offset:need_len]
        sin = self._rope_sin[pos_offset:need_len]
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            kv_i = None if past_kvs is None else past_kvs[idx]
            h, kv_out = blk.forward_step(h, cos, sin, kv_cache=kv_i)
            new_kvs.append(kv_out)
        h = self.norm(h)
        last_h = h[:, -1:, :]
        if return_hidden:
            return last_h, new_kvs, need_len
        return self.head(last_h), new_kvs, need_len

    def pool_slot_embeddings(self, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool LM token embeddings across `ids (B, L)` weighted by `mask (B, L)` without full Transformer pass."""
        m = mask.to(dtype=self.emb.weight.dtype).unsqueeze(-1)
        tok_e = self.emb(ids) * self._emb_scale
        pooled = (tok_e * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        has_any = mask.any(dim=-1)
        return pooled, has_any

    def slot_token_embeddings(
        self, ids: torch.Tensor, mask: torch.Tensor, max_slots: int = 4
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return un-averaged token embeddings `(B, max_slots, D)` and bool mask `(B, max_slots)`."""
        B, L = ids.shape
        if L >= max_slots:
            sl_ids = ids[:, :max_slots]
            sl_mask = mask[:, :max_slots].bool()
        else:
            sl_ids = torch.zeros(B, max_slots, dtype=ids.dtype, device=ids.device)
            sl_ids[:, :L] = ids
            sl_mask = torch.zeros(B, max_slots, dtype=torch.bool, device=ids.device)
            sl_mask[:, :L] = mask.bool()
        safe_ids = sl_ids.masked_fill(~sl_mask, 0)
        tok_e = self.emb(safe_ids) * self._emb_scale
        return tok_e * sl_mask.unsqueeze(-1).to(tok_e.dtype), sl_mask

    def resize_prefix_positions(self, new_n_prefix: int) -> None:
        """Expand or shrink prefix positional embeddings while preserving existing prefix slots."""
        if new_n_prefix == self.n_prefix:
            return
        if self.arch == "modern":
            dev = self.prefix_pos.weight.device
            dtype = self.prefix_pos.weight.dtype
            new_pp = nn.Embedding(max(1, new_n_prefix), self.d_model, device=dev, dtype=dtype)
            with torch.no_grad():
                new_pp.weight.zero_()
                copy_p = min(self.prefix_pos.num_embeddings, new_n_prefix)
                if copy_p > 0:
                    new_pp.weight[:copy_p].copy_(self.prefix_pos.weight[:copy_p])
            self.prefix_pos = new_pp
            self.n_prefix = new_n_prefix
            cos, sin = _build_rope_cache(
                self.ctx + max(1, new_n_prefix), self.d_model // self.n_heads,
                self.rope_theta, device=dev, dtype=self._rope_cos.dtype,
            )
            self.register_buffer("_rope_cos", cos, persistent=False)
            self.register_buffer("_rope_sin", sin, persistent=False)
            return

        dev = self.pos.weight.device
        dtype = self.pos.weight.dtype
        new_pos = nn.Embedding(self.ctx + new_n_prefix, self.d_model, device=dev, dtype=dtype)
        with torch.no_grad():
            nn.init.normal_(new_pos.weight, std=0.02)
            new_pos.weight[: self.ctx].copy_(self.pos.weight[: self.ctx])
            new_pos.weight[self.ctx:].zero_()
            copy_p = min(self.n_prefix, new_n_prefix)
            if copy_p > 0:
                new_pos.weight[self.ctx:self.ctx + copy_p].copy_(self.pos.weight[self.ctx:self.ctx + copy_p])
        self.pos = new_pos
        self.n_prefix = new_n_prefix
        total_max = self.ctx + new_n_prefix
        self.register_buffer(
            "mask",
            torch.triu(torch.full((total_max, total_max), float("-inf"), device=dev), diagonal=1),
            persistent=False,
        )

    @torch.no_grad()
    def grow_vocab_compositional(
        self,
        new_unit_specs: list[tuple[list[int], list[int] | None]],
        *,
        context_weight: float = 0.25,
    ) -> int:
        """Append new immutable tail token embeddings initialized from constituent + neighbor embeddings."""
        if not new_unit_specs:
            return int(self.emb.num_embeddings)
        old_w = self.emb.weight.data
        old_v, d_model = old_w.shape
        new_v = old_v + len(new_unit_specs)
        dev = old_w.device
        dtype = old_w.dtype

        ref_start = 4 if old_v > 4 else 0
        target_norm = old_w[ref_start:].float().norm(dim=-1).mean().clamp_min(1e-4)

        new_emb = nn.Embedding(new_v, d_model, device=dev, dtype=dtype)
        new_head = nn.Linear(d_model, new_v, bias=False, device=dev, dtype=dtype)
        new_emb.weight.data[:old_v].copy_(old_w)

        fallback_vec = old_w[ref_start:].float().mean(dim=0)
        for offset, (const_ids, nbr_ids) in enumerate(new_unit_specs):
            cur_lim = old_v + offset
            valid_c = [i for i in const_ids if 0 <= i < cur_lim]
            base_vec = (
                new_emb.weight.data[valid_c].float().mean(dim=0)
                if valid_c
                else fallback_vec
            )
            valid_n = [i for i in (nbr_ids or []) if 0 <= i < cur_lim]
            if valid_n:
                ctx_vec = new_emb.weight.data[valid_n].float().mean(dim=0)
                vec = (1.0 - context_weight) * base_vec + context_weight * ctx_vec
            else:
                vec = base_vec
            vnorm = vec.norm()
            if vnorm > 1e-6:
                vec = vec * (target_norm / vnorm)
            new_emb.weight.data[cur_lim].copy_(vec.to(dtype))

        self.emb = new_emb
        self.head = new_head
        self.head.weight = self.emb.weight
        return new_v

    def forward(
        self,
        x: torch.Tensor,
        thought_prefix: torch.Tensor | None = None,
        *,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        h = self.encode_hidden(x, thought_prefix=thought_prefix)
        if return_hidden:
            return h
        return self.head(h)

    def compute_log_probs_with_copy(
        self,
        h: torch.Tensor,
        copy_ids: torch.Tensor | None = None,
        copy_mask: torch.Tensor | None = None,
        *,
        return_copy_dist: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute vocabulary (or Pointer-Generator mixed) log-probabilities from hidden states `h`."""
        if self.pointer_copy is None or copy_ids is None or copy_ids.numel() == 0:
            lp = F.log_softmax(self.head(h).float(), dim=-1)
            return (lp, None, None) if return_copy_dist else (lp, None)
        if copy_mask is None:
            copy_mask = copy_ids >= 0
        safe_ids = copy_ids.clamp(min=0)
        mem_emb = self.emb(safe_ids) * self._emb_scale
        h_aug, attn, p_gen_eff, p_copy = self.pointer_copy.compute_context(h, mem_emb, copy_mask.bool())
        vocab_logits = self.head(h_aug)
        mixed = self.pointer_copy.mix_log_probs(
            vocab_logits,
            attn,
            p_gen_eff,
            p_copy,
            safe_ids,
            copy_mask.bool(),
            return_copy_dist=return_copy_dist,
        )
        if return_copy_dist:
            log_probs, p_copy_dist = mixed
            return log_probs, p_copy, p_copy_dist
        return mixed, p_copy

    def loss(
        self,
        x: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        thought_prefix: torch.Tensor | None = None,
        reduction: str = "mean",
        *,
        copy_ids: torch.Tensor | None = None,
        copy_mask: torch.Tensor | None = None,
        copy_supervision_weight: float = 0.0,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float | None]]:
        tgt = x[:, 1:]
        p_copy: torch.Tensor | None = None
        p_copy_dist: torch.Tensor | None = None
        if self.use_pointer_copy and self.pointer_copy is not None and copy_ids is not None:
            h = self.encode_hidden(x[:, :-1], thought_prefix=thought_prefix)
            need_dist = bool(copy_supervision_weight > 0.0)
            res = self.compute_log_probs_with_copy(
                h, copy_ids=copy_ids, copy_mask=copy_mask, return_copy_dist=need_dist
            )
            if need_dist:
                log_probs, p_copy, p_copy_dist = res  # type: ignore[misc]
            else:
                log_probs, p_copy = res  # type: ignore[misc]
            per_tok = F.nll_loss(
                log_probs.reshape(-1, log_probs.shape[-1]),
                tgt.reshape(-1),
                reduction="none",
            ).view_as(tgt)
        else:
            logits = self.forward(x[:, :-1], thought_prefix=thought_prefix)
            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                reduction="none",
            ).view_as(tgt)

        if loss_mask is None:
            out_loss = per_tok.mean(dim=-1) if reduction == "none" else per_tok.mean()
            tok_valid = torch.ones_like(tgt, dtype=torch.bool)
        else:
            m = loss_mask[:, 1:].to(per_tok.dtype)
            tok_valid = loss_mask[:, 1:].bool()
            if reduction == "none":
                out_loss = (per_tok * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
            else:
                out_loss = (per_tok * m).sum() / m.sum().clamp_min(1.0)

        sup_loss_val: float | None = None
        if (
            copy_supervision_weight > 0.0
            and reduction == "mean"
            and p_copy is not None
            and p_copy_dist is not None
            and copy_ids is not None
        ):
            c_mask = (copy_mask.bool() if copy_mask is not None else (copy_ids >= 0))
            has_copy = c_mask.any(dim=-1, keepdim=True)
            valid = tok_valid & has_copy
            if valid.any():
                in_copy = ((tgt.unsqueeze(-1) == copy_ids.unsqueeze(1)) & c_mask.unsqueeze(1)).any(dim=-1)
                copyable = valid & in_copy
                noncopy = valid & (~in_copy)
                pc_live = p_copy.squeeze(-1).float()
                sup_terms: list[torch.Tensor] = []
                if copyable.any():
                    l_pos = -torch.log(pc_live[copyable].clamp_min(1e-6)).mean()
                    p_c_tgt = p_copy_dist.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    l_attn = -torch.log(p_c_tgt[copyable].clamp_min(1e-6)).mean()
                    sup_terms.append(0.5 * l_pos + 0.5 * l_attn)
                if noncopy.any():
                    l_neg = -torch.log((1.0 - pc_live[noncopy]).clamp_min(1e-6)).mean()
                    sup_terms.append(0.5 * l_neg)
                if sup_terms:
                    sup_loss = sum(sup_terms) * float(copy_supervision_weight)
                    out_loss = out_loss + sup_loss.to(out_loss.dtype)
                    sup_loss_val = float(sup_loss.detach().item())

        if not return_aux:
            return out_loss

        aux: dict[str, float | None] = {
            "copy_gate_mean": 0.0,
            "copy_gate_on_copyable": None,
            "copy_gate_on_noncopyable": None,
            "copy_sup_loss": sup_loss_val,
        }
        if p_copy is not None and copy_ids is not None:
            c_mask = (copy_mask.bool() if copy_mask is not None else (copy_ids >= 0))
            has_copy = c_mask.any(dim=-1, keepdim=True)
            valid = tok_valid & has_copy
            pc = p_copy.squeeze(-1).detach()
            if valid.any():
                aux["copy_gate_mean"] = float(pc[valid].mean().item())
                in_copy = ((tgt.unsqueeze(-1) == copy_ids.unsqueeze(1)) & c_mask.unsqueeze(1)).any(dim=-1)
                copyable = valid & in_copy
                noncopyable = valid & (~in_copy)
                if copyable.any():
                    aux["copy_gate_on_copyable"] = float(pc[copyable].mean().item())
                if noncopyable.any():
                    aux["copy_gate_on_noncopyable"] = float(pc[noncopyable].mean().item())
        return out_loss, aux

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        device: torch.device,
        *,
        max_new_tokens: int = 96,
        thought_prefix: torch.Tensor | None = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        min_p: float = 0.0,
        repetition_penalty: float = 1.22,
        no_repeat_ngram_size: int = 3,
        stop_ids: set[int] | None = None,
        no_immediate_repeat_ids: set[int] | None = None,
        whitespace_ids: set[int] | None = None,
        slot_copy_ids: set[int] | None = None,
        slot_copy_bias: float = 0.0,
        slot_copy_groups: list[list[list[int]]] | None = None,
        copy_ids: list[int] | None = None,
    ) -> list[int]:
        was_training = self.training
        self.eval()
        ids = list(prompt_ids)
        gen: list[int] = []
        stop_ids = stop_ids or set()
        ws_ids = whitespace_ids or set()
        use_kv = self.arch == "modern" and self._use_kv_cache
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        cur_pos = 0
        use_ptr = bool(self.use_pointer_copy and self.pointer_copy is not None and copy_ids)
        copy_t: torch.Tensor | None = None
        copy_m: torch.Tensor | None = None
        if use_ptr and copy_ids:
            copy_t = torch.tensor([copy_ids], dtype=torch.long, device=device)
            copy_m = torch.ones_like(copy_t, dtype=torch.bool)
        copy_gates: list[float] = []

        for _ in range(max_new_tokens):
            if use_kv and len(ids) <= self.ctx:
                if past_kvs is None:
                    x = torch.tensor(ids[-self.ctx:], dtype=torch.long, device=device).unsqueeze(0)
                    step_out, past_kvs, cur_pos = self.forward_with_cache(
                        x, thought_prefix=thought_prefix, past_kvs=None, pos_offset=0, return_hidden=use_ptr
                    )
                else:
                    x = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
                    step_out, past_kvs, cur_pos = self.forward_with_cache(
                        x, thought_prefix=None, past_kvs=past_kvs, pos_offset=cur_pos, return_hidden=use_ptr
                    )
                if use_ptr:
                    step_lp, p_copy_t = self.compute_log_probs_with_copy(step_out, copy_ids=copy_t, copy_mask=copy_m)
                    logits = step_lp[0, -1].float()
                    if p_copy_t is not None:
                        copy_gates.append(float(p_copy_t[0, -1, 0].item()))
                else:
                    logits = step_out[0, -1].float()
            else:
                past_kvs = None
                use_kv = False
                ctx_ids = ids[-self.ctx:]
                x = torch.tensor(ctx_ids, dtype=torch.long, device=device).unsqueeze(0)
                if use_ptr:
                    h_last = self.encode_hidden(x, thought_prefix=thought_prefix)[:, -1:, :]
                    step_lp, p_copy_t = self.compute_log_probs_with_copy(h_last, copy_ids=copy_t, copy_mask=copy_m)
                    logits = step_lp[0, -1].float()
                    if p_copy_t is not None:
                        copy_gates.append(float(p_copy_t[0, -1, 0].item()))
                else:
                    logits = self.forward(x, thought_prefix=thought_prefix)[0, -1].float()
            if slot_copy_bias > 0.0:
                gen_set = set(gen)
                if slot_copy_groups:
                    to_bias: set[int] = set()
                    for alt_seqs in slot_copy_groups:
                        if not any(bool(seq) and set(seq).issubset(gen_set) for seq in alt_seqs):
                            for seq in alt_seqs:
                                for tid in seq:
                                    if tid not in gen_set and tid not in ws_ids:
                                        to_bias.add(tid)
                    for tid in to_bias:
                        if 0 <= tid < logits.shape[-1]:
                            logits[tid] = logits[tid] + slot_copy_bias
                elif slot_copy_ids:
                    for tid in slot_copy_ids:
                        if 0 <= tid < logits.shape[-1] and tid not in gen_set and tid not in ws_ids:
                            logits[tid] = logits[tid] + slot_copy_bias
            if repetition_penalty > 1.0:
                for tok in set(gen[-48:]):
                    if tok in ws_ids:
                        continue
                    if logits[tok] > 0:
                        logits[tok] /= repetition_penalty
                    else:
                        logits[tok] *= repetition_penalty

            # Language-independent n-gram blocking over non-whitespace tokens + stutter guard
            banned: set[int] = set()
            non_ws_gen = [t for t in gen if t not in ws_ids] if ws_ids else gen
            if no_repeat_ngram_size >= 2 and len(non_ws_gen) >= no_repeat_ngram_size - 1:
                n = no_repeat_ngram_size
                suf = tuple(non_ws_gen[-(n - 1):])
                for j in range(len(non_ws_gen) - n + 1):
                    if tuple(non_ws_gen[j:j + n - 1]) == suf:
                        cand_ban = non_ws_gen[j + n - 1]
                        if cand_ban not in ws_ids:
                            banned.add(cand_ban)
            if len(gen) >= 2 and gen[-1] == gen[-2]:
                banned.add(gen[-1])
            if gen and gen[-1] in ws_ids:
                banned.update(ws_ids)
            if no_immediate_repeat_ids and gen and gen[-1] in no_immediate_repeat_ids:
                banned.add(gen[-1])
            banned.difference_update(stop_ids)
            if banned and len(banned) < logits.shape[-1]:
                cand_logits = logits.clone()
                cand_logits[list(banned)] = float("-inf")
                if torch.isfinite(cand_logits).any():
                    logits = cand_logits

            if temperature <= 0.0:
                nxt = int(logits.argmax().item())
            else:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                if min_p > 0.0:
                    p_max = probs.max()
                    min_mask = probs >= (min_p * p_max)
                    probs = probs * min_mask.to(probs.dtype)
                    probs = probs / probs.sum().clamp_min(1e-8)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    keep = cum - sorted_p < top_p
                    keep[0] = True
                    filtered = sorted_p * keep.to(sorted_p.dtype)
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    choice = int(torch.multinomial(filtered, 1).item())
                    nxt = int(sorted_idx[choice].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())
            if nxt in stop_ids:
                break
            ids.append(nxt)
            gen.append(nxt)
            # Language-independent loop breaker across periods 1..6
            if any(
                len(gen) >= 3 * p and gen[-p:] == gen[-2 * p:-p] == gen[-3 * p:-2 * p]
                for p in range(1, 7)
            ):
                break
        if self.use_pointer_copy:
            self.last_copy_gate_mean = (sum(copy_gates) / len(copy_gates)) if copy_gates else 0.0
        else:
            self.last_copy_gate_mean = None
        if was_training:
            self.train()
        return gen

    @torch.no_grad()
    def _continuation_token_log_probs(
        self,
        prompt_ids: list[int],
        gen_ids: list[int],
        device: torch.device,
        *,
        thought_prefix: torch.Tensor | None = None,
        copy_ids: list[int] | None = None,
    ) -> torch.Tensor | None:
        if not gen_ids:
            return None
        seq = (prompt_ids + gen_ids)[-(self.ctx + 1):]
        n_gen = min(len(gen_ids), len(seq) - 1)
        if n_gen <= 0:
            return None
        was_training = self.training
        self.eval()
        x = torch.tensor([seq], dtype=torch.long, device=device)
        if self.use_pointer_copy and self.pointer_copy is not None and copy_ids:
            h = self.encode_hidden(x[:, :-1], thought_prefix=thought_prefix)[:, -n_gen:]
            c_t = torch.tensor([copy_ids], dtype=torch.long, device=device)
            c_m = torch.ones_like(c_t, dtype=torch.bool)
            log_probs_b, _ = self.compute_log_probs_with_copy(h, copy_ids=c_t, copy_mask=c_m)
            log_probs = log_probs_b[0]
        else:
            logits = self.forward(x[:, :-1], thought_prefix=thought_prefix)[0, -n_gen:].float()
            log_probs = F.log_softmax(logits, dim=-1)
        targets = torch.tensor(seq[-n_gen:], dtype=torch.long, device=device)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if was_training:
            self.train()
        return tok_lp

    @torch.no_grad()
    def score_continuation(
        self,
        prompt_ids: list[int],
        gen_ids: list[int],
        device: torch.device,
        *,
        thought_prefix: torch.Tensor | None = None,
        copy_ids: list[int] | None = None,
    ) -> float:
        """Return exact length-normalized sequence log-probability of `gen_ids` given `prompt_ids`."""
        tok_lp = self._continuation_token_log_probs(
            prompt_ids, gen_ids, device, thought_prefix=thought_prefix, copy_ids=copy_ids
        )
        if tok_lp is None:
            return -1e9
        return float(tok_lp.mean().item())

    @torch.no_grad()
    def score_continuation_with_min(
        self,
        prompt_ids: list[int],
        gen_ids: list[int],
        device: torch.device,
        *,
        thought_prefix: torch.Tensor | None = None,
        copy_ids: list[int] | None = None,
    ) -> tuple[float, float]:
        """Return `(mean_tok_logp, min_non_initial_tok_logp)` in a single forward pass."""
        tok_lp = self._continuation_token_log_probs(
            prompt_ids, gen_ids, device, thought_prefix=thought_prefix, copy_ids=copy_ids
        )
        if tok_lp is None:
            return -1e9, -1e9
        mean_lp = float(tok_lp.mean().item())
        min_lp = float(tok_lp[1:].min().item()) if tok_lp.numel() >= 3 else mean_lp
        return mean_lp, min_lp
