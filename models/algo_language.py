"""Phase 7 (Task 7-4): Two-Stage Clause-Isolated Weight-Shared Control-Flow Parser (`AlgoSentenceToProgram`).

Mirrors `CompoundSentenceToProgram` (Phase 5B):
- Stage A (`enc_bound`): 2 `CharMatchLayer5D` layers -> `bound_logits`, `bound_prob`, `soft_clause_idx`,
  and global `ctrl_type_logits` (`NO_BODY, SEQ, IF_ELSE, WHILE`).
- Stage B (`enc_read`): 4 `CharMatchLayer5D` layers with `intra_clause_bias` isolating Clauses `0, 1, 2`.
- Stage C: Weight-shared per-clause attention readout across `max_clauses = 3` sharing `cond_zc_head`,
  `act_za_head`, `is_chunk_head`, and script-invariant pointer `ptr_feat_proj` (exact `atol=1e-6` Greek/PUA invariance),
  plus `guard_quant_head` on Clause 0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.algo_language import (
    CTRL_IF_ELSE,
    CTRL_NO_BODY,
    CTRL_SEQ,
    CTRL_WHILE,
    NUM_CTRL_TYPES,
)
from env_graph.algo_world import GUARD_NOT_FIXED_POINT, NUM_GUARD_QUANTS
from models.algo_program import AlgoProgram, BoardGuard, IfBranch, WhileLoop
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.language_encoder import _rel_pos_bucket
from models.program_language import (
    CharMatchLayer5D,
    build_slot_char_match_features,
)


class AlgoSentenceToProgram(nn.Module):
    """Two-stage clause-isolated pure-neural Japanese control-flow AST parser."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        d_text: int = 160,
        n_bound_layers: int = 2,
        n_read_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 512,
        max_clauses: int = 3,
        rel_pos_max: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_text = d_text
        self.d_half = d_model // 2
        self.max_len = max_len
        self.max_clauses = max_clauses
        self.rel_pos_max = rel_pos_max

        self.tok = nn.Embedding(vocab_size, d_text, padding_idx=0)
        self.seg_emb = nn.Embedding(2, d_text)

        # Stage A: cross-clause boundary detection & global control-flow mode
        self.enc_bound = nn.ModuleList(
            [CharMatchLayer5D(d_text, n_heads, rel_pos_max=rel_pos_max) for _ in range(n_bound_layers)]
        )
        self.norm_bound = nn.LayerNorm(d_text)
        self.bound_head = nn.Linear(d_text, 1)
        nn.init.constant_(self.bound_head.bias, -3.5)

        self.q_ctrl = nn.Parameter(torch.randn(d_text) * 0.02)
        self.ctrl_type_head = nn.Sequential(
            nn.Linear(d_text + 1, d_text),
            nn.GELU(),
            nn.Linear(d_text, NUM_CTRL_TYPES),
        )

        # Stage B: clause-isolated self-attention reader
        self.iso_sharp = nn.Parameter(torch.tensor(2.0))
        self.enc_read = nn.ModuleList(
            [CharMatchLayer5D(d_text, n_heads, rel_pos_max=rel_pos_max) for _ in range(n_read_layers)]
        )
        self.norm = nn.LayerNorm(d_text)

        # Stage C: weight-shared per-clause reader (Clauses 0, 1, 2)
        self.read_sharp = nn.Parameter(torch.tensor(2.0))
        self.q_cond = nn.Parameter(torch.randn(d_text) * 0.02)
        self.q_act = nn.Parameter(torch.randn(d_text) * 0.02)
        self.q_cls = nn.Parameter(torch.randn(d_text) * 0.02)
        self.q_ptr = nn.Parameter(torch.randn(d_text) * 0.02)

        # Shared heads: condition z_c shared between Clause 0 guard & Clause 1/2 direct rules!
        self.cond_zc_head = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, self.d_half))
        self.act_za_head = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, self.d_half))
        self.is_chunk_head = nn.Sequential(nn.Linear(d_text, d_text // 2), nn.GELU(), nn.Linear(d_text // 2, 1))
        self.guard_quant_head = nn.Sequential(
            nn.Linear(d_text + 1, d_text),
            nn.GELU(),
            nn.Linear(d_text, NUM_GUARD_QUANTS),
        )

        # Script-invariant pointer projection over memory slots
        self.ptr_feat_proj = nn.Linear(5, 1)
        self.ptr_scale = nn.Parameter(torch.tensor(2.0))

    def _shared_clause_pool(
        self,
        q_vec: nn.Parameter,
        h_read: torch.Tensor,
        body_mask: torch.Tensor,
        clause_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = (torch.matmul(h_read, q_vec.view(-1)).unsqueeze(1) / math.sqrt(self.d_text)) + clause_bias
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

        # Stage A: boundary detection over un-isolated body
        h_b = h_init
        for blk in self.enc_bound:
            h_b = blk(h_b, pad, rel_idx, match_mask, match_feats, attn_group_ids)
        h_b = self.norm_bound(h_b)

        body_mask = (~pad) & (sids == 1)
        body_mask = torch.where(body_mask.any(dim=-1, keepdim=True), body_mask, ~pad)

        bound_logits = self.bound_head(h_b).squeeze(-1)
        bound_prob = torch.sigmoid(bound_logits) * body_mask.to(h_b.dtype)
        soft_clause_idx = torch.cumsum(bound_prob, dim=1)
        bound_count = bound_prob.sum(dim=1)  # (B,)

        # Global control-flow type prediction from Stage A features + soft boundary count
        ctrl_attn = (torch.matmul(h_b, self.q_ctrl) / math.sqrt(self.d_text)).masked_fill(~body_mask, float("-inf"))
        ctrl_w = F.softmax(ctrl_attn, dim=-1).unsqueeze(1)
        ctrl_ctx = torch.bmm(ctrl_w, h_b).squeeze(1)  # (B, D)
        ctrl_type_logits = self.ctrl_type_head(torch.cat([ctrl_ctx, bound_count.unsqueeze(-1)], dim=-1))

        # Stage B: clause-isolated attention encoding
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

        # Stage C: weight-shared readout across Clauses 0, 1, 2
        clause_idx = torch.arange(self.max_clauses, device=ids.device, dtype=h_read.dtype).view(1, self.max_clauses, 1)
        clause_bias = -F.softplus(self.read_sharp) * (soft_clause_idx.unsqueeze(1) - clause_idx).pow(2)

        cond_ctx, _ = self._shared_clause_pool(self.q_cond, h_read, body_mask, clause_bias)  # (B, 3, D)
        act_ctx, _ = self._shared_clause_pool(self.q_act, h_read, body_mask, clause_bias)    # (B, 3, D)
        cls_ctx, _ = self._shared_clause_pool(self.q_cls, h_read, body_mask, clause_bias)    # (B, 3, D)
        _, w_ptr = self._shared_clause_pool(self.q_ptr, h_read, body_mask, clause_bias)      # (B, 3, L)

        clause_zc_pred = self.cond_zc_head(cond_ctx)                  # (B, 3, 64)
        clause_za_pred = self.act_za_head(act_ctx)                    # (B, 3, 64)
        clause_is_chunk_logits = self.is_chunk_head(cls_ctx).squeeze(-1)  # (B, 3)
        guard_quant_logits = self.guard_quant_head(torch.cat([cls_ctx[:, 0], bound_count.unsqueeze(-1)], dim=-1))

        # Script-invariant pointer over dynamic memory slots (B, 3, M)
        m_aff = torch.sigmoid(self.ptr_feat_proj(match_feats).squeeze(-1)) * match_mask.float()
        mem_hit = torch.bmm(w_ptr, m_aff)  # (B, 3, L)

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
        slot_mass = torch.bmm(mem_hit, slot_mask.transpose(1, 2))  # (B, 3, M)
        ptr_logits = (F.softplus(self.ptr_scale) + 1.0) * slot_mass
        ptr_logits = ptr_logits.masked_fill(~mv.unsqueeze(1), -1e9)

        return {
            "ctrl_type_logits": ctrl_type_logits,
            "guard_quant_logits": guard_quant_logits,
            "clause_zc_pred": clause_zc_pred,
            "clause_za_pred": clause_za_pred,
            "clause_is_chunk_logits": clause_is_chunk_logits,
            "clause_ptr_logits": ptr_logits,
            "bound_logits": bound_logits,
            "bound_count": bound_count,
        }


@torch.no_grad()
def decode_to_algo_program(
    out: dict[str, torch.Tensor],
    ep_idx: int = 0,
    chunk_mem: DynamicChunkMemory | None = None,
    c_bank: torch.Tensor | None = None,
    a_bank: torch.Tensor | None = None,
) -> tuple[AlgoProgram | None, dict]:
    """Decode clause outputs at `ep_idx` into `(AlgoProgram | None, meta)`."""
    ctype = int(out["ctrl_type_logits"][ep_idx].argmax().item())
    gq = int(out["guard_quant_logits"][ep_idx].argmax().item())
    has_mem = chunk_mem is not None and len(chunk_mem) > 0

    def _pick_vec(vec: torch.Tensor, bank: torch.Tensor | None) -> torch.Tensor:
        v = vec.detach()
        if bank is None:
            return v.cpu()
        bn = F.normalize(bank.to(v.device), dim=-1)
        vn = F.normalize(v, dim=-1)
        idx = int((vn @ bn.T).argmax().item())
        return bank[idx].detach().cpu()

    def _mk_clause_item(c_i: int) -> ProgramItem:
        is_chk = float(out["clause_is_chunk_logits"][ep_idx, c_i].item()) > 0.0
        if is_chk and has_mem:
            assert chunk_mem is not None
            sid = int(out["clause_ptr_logits"][ep_idx, c_i, : len(chunk_mem)].argmax().item())
            return ProgramItem(kind="chunk_ref", ref_slot_id=sid)
        zc = _pick_vec(out["clause_zc_pred"][ep_idx, c_i], c_bank)
        za = _pick_vec(out["clause_za_pred"][ep_idx, c_i], a_bank)
        return ProgramItem(kind="leaf", z=torch.cat([zc, za], dim=-1))

    meta = {"ctrl_type": ctype, "guard_quant": gq}
    if ctype == CTRL_NO_BODY:
        return None, meta

    if ctype == CTRL_SEQ:
        return AlgoProgram(root_kind="seq", items=[_mk_clause_item(0)]), meta

    gz = _pick_vec(out["clause_zc_pred"][ep_idx, 0], c_bank)
    guard = BoardGuard(quant=GUARD_NOT_FIXED_POINT) if gq == GUARD_NOT_FIXED_POINT else BoardGuard(quant=gq, z_c=gz)

    if ctype == CTRL_WHILE:
        stop_fp = gq == GUARD_NOT_FIXED_POINT
        return (
            AlgoProgram(
                root_kind="while_loop",
                while_node=WhileLoop(guard=guard, body_items=[_mk_clause_item(1)], max_iter=10, stop_on_fixed_point=stop_fp),
            ),
            meta,
        )

    if ctype == CTRL_IF_ELSE:
        return (
            AlgoProgram(
                root_kind="if_branch",
                if_node=IfBranch(guard=guard, then_items=[_mk_clause_item(1)], else_items=[_mk_clause_item(2)]),
            ),
            meta,
        )

    raise ValueError(f"Unknown ctrl_type={ctype}")
