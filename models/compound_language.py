"""Phase 5 Milestone 5B (Task 5-4): Pure-neural compound logic multi-step language model.

Zero regex, zero dictionary/delimiter rules, zero pretrained weights, zero next-token prediction.
Reuses `CharMatchLayer5D` + two-stage clause-isolated encoder from `models/program_language.py`
and executes decoded `CondExpr` trees through frozen Phase 2 `g15` (`ProtoMindV2`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.compound_logic import NUM_REL_MODES, OP_SINGLE, REL_SELF
from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import (
    blend_mask_and_action,
    encode_phi_q,
    eval_action_probs,
    eval_cond_expr_mask,
)
from models.graph_common import predict_graph_from_logits
from models.language_encoder import _rel_pos_bucket
from models.program_language import (
    CharMatchLayer5D,
    build_slot_char_match_features,
    collate_memory_and_body,
    encode_memory_and_body,
)

STEP_EMPTY = 0
STEP_DIRECT = 1
STEP_CHUNK = 2


class CompoundSentenceToProgram(nn.Module):
    """Two-stage clause-isolated encoder with structured per-clause `CondExpr` + pointer readout."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        d_text: int = 128,
        n_bound_layers: int = 2,
        n_read_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 512,
        max_steps: int = 4,
        rel_pos_max: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_text = d_text
        self.max_len = max_len
        self.max_steps = max_steps
        self.rel_pos_max = rel_pos_max

        self.tok = nn.Embedding(vocab_size, d_text, padding_idx=0)
        self.seg_emb = nn.Embedding(2, d_text)

        # Stage A: cross-clause boundary detector
        self.enc_bound = nn.ModuleList(
            [CharMatchLayer5D(d_text, n_heads, rel_pos_max=rel_pos_max) for _ in range(n_bound_layers)]
        )
        self.norm_bound = nn.LayerNorm(d_text)
        self.bound_head = nn.Linear(d_text, 1)
        nn.init.constant_(self.bound_head.bias, -3.5)

        # Stage B: clause-isolated shared reader
        self.iso_sharp = nn.Parameter(torch.tensor(2.0))
        self.enc_read = nn.ModuleList(
            [CharMatchLayer5D(d_text, n_heads, rel_pos_max=rel_pos_max) for _ in range(n_read_layers)]
        )
        self.norm = nn.LayerNorm(d_text)

        # Stage C: weight-shared per-clause compound condition + action + pointer readout
        self.read_sharp = nn.Parameter(torch.tensor(2.0))
        self.q_lit1 = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_lit2 = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_act = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_ptr = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_cls = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)

        d_half = d_model // 2
        self.lit1_zc_head = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
        self.lit2_zc_head = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
        self.lit1_neg_head = nn.Sequential(nn.Linear(2 * d_text, d_text), nn.GELU(), nn.Linear(d_text, 1))
        self.lit2_neg_head = nn.Sequential(nn.Linear(2 * d_text, d_text), nn.GELU(), nn.Linear(d_text, 1))
        self.lit1_rel_head = nn.Sequential(nn.Linear(2 * d_text, d_text), nn.GELU(), nn.Linear(d_text, NUM_REL_MODES))
        self.lit2_rel_head = nn.Sequential(nn.Linear(2 * d_text, d_text), nn.GELU(), nn.Linear(d_text, NUM_REL_MODES))

        self.act_head = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
        self.op_head = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, 4))
        self.step_mode_head = nn.Sequential(nn.Linear(d_text + 2, d_text), nn.GELU(), nn.Linear(d_text, 3))

        self.ptr_feat_proj = nn.Linear(5, 1)
        self.ptr_scale = nn.Parameter(torch.tensor(2.0))

    def _shared_clause_pool(
        self,
        q_vec: nn.Parameter,
        h_read: torch.Tensor,
        body_mask: torch.Tensor,
        step_clause_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = (torch.matmul(h_read, q_vec.view(-1)).unsqueeze(1) / math.sqrt(self.d_text)) + step_clause_bias
        logits = logits.masked_fill(~body_mask.unsqueeze(1), float("-inf"))
        weights = F.softmax(logits, dim=-1)
        ctx = torch.bmm(weights, h_read)
        return ctx, weights

    def forward(
        self,
        ids: torch.Tensor,
        raw_codes: torch.Tensor,
        seg_ids: torch.Tensor,
        attn_group_ids: torch.Tensor,
        slot_char_ids: torch.Tensor,
        mem_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, L = ids.shape
        if L > self.max_len:
            raise ValueError(f"Sequence length {L} exceeds max_len {self.max_len}")
        pad = ids == 0
        sids = seg_ids.long().clamp(0, 1)
        h_init = self.tok(ids) + self.seg_emb(sids)

        match_mask, match_feats = build_slot_char_match_features(raw_codes, sids, slot_char_ids, pad)
        pos_i = torch.arange(L, device=ids.device)
        rel_idx = _rel_pos_bucket(pos_i[None, :] - pos_i[:, None], num_half=self.rel_pos_max)

        # Stage A: cross-clause boundary detection
        h_b = h_init
        for blk in self.enc_bound:
            h_b = blk(h_b, pad, rel_idx, match_mask, match_feats, attn_group_ids)
        h_b = self.norm_bound(h_b)

        body_mask = (~pad) & (sids == 1)
        body_mask = torch.where(body_mask.any(dim=-1, keepdim=True), body_mask, ~pad)

        bound_logits = self.bound_head(h_b).squeeze(-1)
        bound_prob = torch.sigmoid(bound_logits) * body_mask.to(h_b.dtype)
        soft_clause_idx = torch.cumsum(bound_prob, dim=1)

        # Stage B: clause-isolated self-attention reader
        both_body = body_mask[:, :, None] & body_mask[:, None, :]
        intra_clause_bias = (
            -F.softplus(self.iso_sharp)
            * (soft_clause_idx[:, :, None] - soft_clause_idx[:, None, :]).pow(2)
            * both_body.to(h_b.dtype)
        )
        h_read = h_init
        for blk in self.enc_read:
            h_read = blk(h_read, pad, rel_idx, match_mask, match_feats, attn_group_ids, self_attn_bias=intra_clause_bias)
        h_read = self.norm(h_read)

        # Stage C: structured per-clause readout
        step_idx = torch.arange(self.max_steps, device=ids.device, dtype=h_read.dtype).view(1, self.max_steps, 1)
        step_clause_bias = -F.softplus(self.read_sharp) * (soft_clause_idx.unsqueeze(1) - step_idx).pow(2)

        l1_ctx, _ = self._shared_clause_pool(self.q_lit1, h_read, body_mask, step_clause_bias)
        l2_ctx, _ = self._shared_clause_pool(self.q_lit2, h_read, body_mask, step_clause_bias)
        act_ctx, _ = self._shared_clause_pool(self.q_act, h_read, body_mask, step_clause_bias)
        cls_ctx, _ = self._shared_clause_pool(self.q_cls, h_read, body_mask, step_clause_bias)
        _, w_ptr = self._shared_clause_pool(self.q_ptr, h_read, body_mask, step_clause_bias)

        c1_joint = torch.cat([cls_ctx, l1_ctx], dim=-1)
        c2_joint = torch.cat([cls_ctx, l2_ctx], dim=-1)

        lit1_z_c = self.lit1_zc_head(l1_ctx)
        lit2_z_c = self.lit2_zc_head(l2_ctx)
        lit1_neg_logit = self.lit1_neg_head(c1_joint).squeeze(-1)
        lit2_neg_logit = self.lit2_neg_head(c2_joint).squeeze(-1)
        lit1_rel_logits = self.lit1_rel_head(c1_joint)
        lit2_rel_logits = self.lit2_rel_head(c2_joint)
        z_a_pred = self.act_head(act_ctx)
        op_logits = self.op_head(cls_ctx)

        body_content = body_mask & (ids != 3)
        clause_mass = (
            torch.exp(-2.0 * (soft_clause_idx.unsqueeze(1) - step_idx).pow(2))
            * body_content.unsqueeze(1).to(h_read.dtype)
        ).sum(dim=-1, keepdim=True)
        rem_clauses = (bound_prob.sum(dim=1, keepdim=True) - step_idx.squeeze(-1)).unsqueeze(-1)
        step_mode_logits = self.step_mode_head(torch.cat([cls_ctx, torch.log1p(clause_mass), rem_clauses], dim=-1))

        # Script-invariant pointer over memory slots
        m_aff = torch.sigmoid(self.ptr_feat_proj(match_feats).squeeze(-1)) * match_mask.float()
        mem_hit = torch.bmm(w_ptr, m_aff)

        if mem_valid is None:
            m_max = max(1, int(slot_char_ids.max().item()) + 1 if bool((slot_char_ids >= 0).any()) else 1)
            mv = torch.zeros((B, m_max), dtype=torch.bool, device=ids.device)
            for m_i in range(m_max):
                mv[:, m_i] = (slot_char_ids == m_i).any(dim=-1)
        else:
            mv = mem_valid
            m_max = mv.shape[1]

        slot_idx = torch.arange(m_max, device=ids.device)
        slot_mask = (slot_char_ids.unsqueeze(1) == slot_idx[None, :, None]).float()
        slot_mass = torch.bmm(mem_hit, slot_mask.transpose(1, 2))
        ptr_logits = (F.softplus(self.ptr_scale) + 1.0) * slot_mass
        ptr_logits = ptr_logits.masked_fill(~mv.unsqueeze(1), -1e9)

        return {
            "step_mode_logits": step_mode_logits,
            "chunk_ptr_logits": ptr_logits,
            "op_logits": op_logits,
            "lit1_z_c": lit1_z_c,
            "lit1_neg_logit": lit1_neg_logit,
            "lit1_rel_logits": lit1_rel_logits,
            "lit2_z_c": lit2_z_c,
            "lit2_neg_logit": lit2_neg_logit,
            "lit2_rel_logits": lit2_rel_logits,
            "z_a_pred": z_a_pred,
            "bound_logits": bound_logits,
            "bound_count": bound_prob.sum(dim=1),
        }


@torch.no_grad()
def decode_compound_steps(
    out: dict[str, torch.Tensor],
    ep_idx: int = 0,
    chunk_mem: DynamicChunkMemory | None = None,
) -> list[ProgramItem]:
    """Decode predicted steps for `ep_idx` into `ProgramItem` list (`leaf` with `cond_expr` or `chunk_ref`)."""
    modes = out["step_mode_logits"][ep_idx].argmax(dim=-1)
    ptr_l = out["chunk_ptr_logits"][ep_idx]
    has_mem = chunk_mem is not None and len(chunk_mem) > 0

    items: list[ProgramItem] = []
    for t in range(modes.shape[0]):
        m = int(modes[t].item())
        if m == STEP_EMPTY:
            break
        if m == STEP_CHUNK:
            if not has_mem:
                break
            sid = int(ptr_l[t, : len(chunk_mem)].argmax().item())
            items.append(ProgramItem(kind="chunk_ref", ref_slot_id=sid))
            continue

        # STEP_DIRECT
        op = int(out["op_logits"][ep_idx, t].argmax().item())
        zc1 = out["lit1_z_c"][ep_idx, t].detach().clone()
        neg1 = int(float(out["lit1_neg_logit"][ep_idx, t].item()) > 0.0)
        rel1 = int(out["lit1_rel_logits"][ep_idx, t].argmax().item())
        za = out["z_a_pred"][ep_idx, t].detach().clone()
        lits = [{"z_c": zc1, "neg": neg1, "rel_mode": rel1}]
        ops: list[int] = []
        if op != OP_SINGLE:
            zc2 = out["lit2_z_c"][ep_idx, t].detach().clone()
            neg2 = int(float(out["lit2_neg_logit"][ep_idx, t].item()) > 0.0)
            rel2 = int(out["lit2_rel_logits"][ep_idx, t].argmax().item())
            lits.append({"z_c": zc2, "neg": neg2, "rel_mode": rel2})
            ops.append(op)
        zc_mean = torch.stack([lt["z_c"] for lt in lits], dim=0).mean(dim=0)
        expr = {"z_a": za, "lits": lits, "ops": ops}
        items.append(ProgramItem(kind="leaf", z=torch.cat([zc_mean, za], dim=-1), cond_expr=expr))
    return items


@torch.no_grad()
def execute_compound_program(
    pm: nn.Module,
    items: list[ProgramItem],
    chunk_mem: DynamicChunkMemory | None,
    x: torch.Tensor,
    edges: torch.Tensor,
    mask: torch.Tensor,
    max_depth: int = 4,
    max_steps: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Expand `chunk_ref` items via `chunk_mem.concretize_items` and sequentially execute leaf steps."""
    wp = pm.world_predictor
    single = x.ndim == 2
    cur = x.unsqueeze(0).clone() if single else x.clone()
    be = edges.unsqueeze(0) if single else edges
    bm = mask.unsqueeze(0).bool() if single else mask.bool()
    B, N, _ = cur.shape
    dev = cur.device

    leaves: list[ProgramItem] = []
    trace: list[dict] = []
    for it in items:
        if it.kind == "chunk_ref":
            if chunk_mem is None or it.ref_slot_id is None:
                raise ValueError("chunk_ref item encountered without valid chunk_mem / ref_slot_id")
            leaves.extend(chunk_mem.concretize_items(it.ref_slot_id, max_depth=max_depth, max_steps=max_steps))
            trace.append(chunk_mem.concretize_trace(it.ref_slot_id, max_depth=max_depth))
        else:
            leaves.append(it)
            trace.append({"kind": "leaf", "is_compound": it.cond_expr is not None})

    final_logits = (F.one_hot(cur.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float() * 20.0 - 10.0)
    for it in leaves:
        if it.cond_expr is not None:
            expr = it.cond_expr
            za = expr["z_a"].to(dev).unsqueeze(0).expand(B, -1)
            q_f = encode_phi_q(wp, cur, be, bm)
            cm = eval_cond_expr_mask(wp, q_f, be, bm, expr)
            p_act = eval_action_probs(wp, cur, be, bm, za)
            final_logits = blend_mask_and_action(cur, cm, p_act)
        elif it.z is not None:
            zf = it.z.to(dev)
            if zf.ndim == 1:
                zf = zf.unsqueeze(0).expand(B, -1)
            final_logits = wp(cur, be, bm, zf).view(B, N, NUM_ATTRS, ATTR_CARD)
        else:
            raise ValueError("Leaf item has neither cond_expr nor z")
        cur = predict_graph_from_logits(final_logits, bm)

    if single:
        return cur[0], final_logits[0], trace
    return cur, final_logits, trace


__all__ = [
    "CompoundSentenceToProgram",
    "STEP_CHUNK",
    "STEP_DIRECT",
    "STEP_EMPTY",
    "collate_memory_and_body",
    "decode_compound_steps",
    "encode_memory_and_body",
    "execute_compound_program",
]
