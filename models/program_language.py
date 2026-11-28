"""Phase 4 Milestone 4B (Task 4-5): Pure-neural compositional sequential program language model.

Zero regex, zero dictionary/delimiter rules, zero pretrained weights, zero next-token prediction.
Architecture:
- `encode_memory_and_body` / `collate_memory_and_body`: packs persistent memory slot names (`seg=0`,
  each isolated in self-attention via `attn_group_ids`, named chars tagged via `slot_char_ids`) and
  instruction body (`seg=1`).
- `CharMatchLayer5D`: slot-isolated T5-relative self-attention + maximal cross-segment 5D
  `CharMatchBlock` (`[log1p(run_len), log1p(left), log1p(right), is_interior, run_len/slot_len]`).
- `SequentialSentenceToProgram`: autoregressive causal step-query decoder producing per-step
  `halt_logits`, `is_chunk_logits`, factorized primitive `z_pred (128D)`, and script-invariant pointer
  `ptr_logits` over active memory slots.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.graph_common import predict_graph_from_logits
from models.language_encoder import _compute_char_run_spans, _rel_pos_bucket

PHASE4_EXTRA_CHARS: tuple[str, ...] = ("『』次にそれから実行する行うあとでをして、。",)


def encode_memory_and_body(
    mem_names: list[str],
    body: str,
    vocab_idx: dict[str, int],
    max_len: int = 512,
    pad_to: int | None = None,
) -> tuple[list[int], list[int], list[int], list[int], list[int], bool]:
    """Encode `(mem_names, body)` into `(ids, raw_codes, seg_ids, attn_group_ids, slot_char_ids, truncated)`.

    - `seg_ids`: `0` on `<始>` + memory context, `1` on body + `<終>`.
    - `attn_group_ids`: `-2` on `<始>`, `slot_id` on `『{name}』`, `-1` on body + `<終>` (isolates each
      memory slot in self-attention so unrelated distractor slots never perturb body representations).
    - `slot_char_ids`: `slot_id` strictly on the characters of `name` inside `seg=0`, `-1` elsewhere.
    """
    limit = max_len - 2
    body_c = body[:limit]
    ctx_budget = max(0, limit - len(body_c))

    ids = [2]
    raw_codes = [0]
    seg_ids = [0]
    attn_groups = [-2]
    slot_chars = [-1]

    ctx_len = 0
    truncated = len(body) > limit
    for sid, nm in enumerate(mem_names):
        need = len(nm) + 2
        if ctx_len + need > ctx_budget:
            truncated = True
            break
        ids.append(vocab_idx.get("『", 1))
        raw_codes.append(ord("『"))
        seg_ids.append(0)
        attn_groups.append(sid)
        slot_chars.append(-1)

        for ch in nm:
            ids.append(vocab_idx.get(ch, 1))
            raw_codes.append(ord(ch))
            seg_ids.append(0)
            attn_groups.append(sid)
            slot_chars.append(sid)

        ids.append(vocab_idx.get("』", 1))
        raw_codes.append(ord("』"))
        seg_ids.append(0)
        attn_groups.append(sid)
        slot_chars.append(-1)
        ctx_len += need

    for ch in body_c:
        ids.append(vocab_idx.get(ch, 1))
        raw_codes.append(ord(ch))
        seg_ids.append(1)
        attn_groups.append(-1)
        slot_chars.append(-1)

    ids.append(3)
    raw_codes.append(0)
    seg_ids.append(1)
    attn_groups.append(-1)
    slot_chars.append(-1)

    if pad_to is not None:
        pad = max(0, pad_to - len(ids))
        ids.extend([0] * pad)
        raw_codes.extend([0] * pad)
        seg_ids.extend([0] * pad)
        attn_groups.extend([-3] * pad)
        slot_chars.extend([-1] * pad)

    return ids, raw_codes, seg_ids, attn_groups, slot_chars, truncated


def collate_memory_and_body(
    items: list[tuple[list[str], str]],
    vocab_idx: dict[str, int],
    max_len: int,
    device: torch.device,
    dynamic_pad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Batch-encode `[(mem_names, body), ...]` and return padded tensors + `mem_valid (B, M_max)` + `n_trunc`."""
    encoded = [encode_memory_and_body(mn, bd, vocab_idx, max_len=max_len, pad_to=None if dynamic_pad else max_len)
               for mn, bd in items]
    n_trunc = sum(1 for _, _, _, _, _, tr in encoded if tr)
    pad_len = min(max_len, max(len(x[0]) for x in encoded)) if dynamic_pad else max_len
    m_max = max(1, max(len(mn) for mn, _ in items))

    b_ids, b_codes, b_segs, b_grps, b_slots, b_valid = [], [], [], [], [], []
    for (ids, cds, sgs, grps, schs, _tr), (mn, _bd) in zip(encoded, items):
        pad = max(0, pad_len - len(ids))
        b_ids.append(ids + [0] * pad)
        b_codes.append(cds + [0] * pad)
        b_segs.append(sgs + [0] * pad)
        b_grps.append(grps + [-3] * pad)
        b_slots.append(schs + [-1] * pad)
        # Active slots that fit without truncation
        fitted_max = max(schs) + 1 if any(c >= 0 for c in schs) else 0
        row_v = [idx_s < min(len(mn), max(len(mn), fitted_max)) and idx_s < fitted_max if mn else False for idx_s in range(m_max)]
        # Empty name slots have no characters in slot_chars; mark them valid only if actually present
        row_v = [(idx_s < len(mn)) and (idx_s in schs) for idx_s in range(m_max)]
        b_valid.append(row_v)

    return (
        torch.tensor(b_ids, dtype=torch.long, device=device),
        torch.tensor(b_codes, dtype=torch.long, device=device),
        torch.tensor(b_segs, dtype=torch.long, device=device),
        torch.tensor(b_grps, dtype=torch.long, device=device),
        torch.tensor(b_slots, dtype=torch.long, device=device),
        torch.tensor(b_valid, dtype=torch.bool, device=device),
        n_trunc,
    )


def build_slot_char_match_features(
    codes: torch.Tensor,
    seg_ids: torch.Tensor,
    slot_char_ids: torch.Tensor,
    pad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(maximal match_mask, 5D span+coverage features)` between `seg=1` body and `seg=0` slot names."""
    run_len, left, right, is_interior = _compute_char_run_spans(codes)
    valid_slot = slot_char_ids >= 0
    raw_mask = (run_len >= 2) & (seg_ids[:, :, None] == 1) & valid_slot[:, None, :] & (~pad[:, None, :])
    rf = run_len.float()
    max_run_i = (rf * raw_mask.float()).amax(dim=-1, keepdim=True)
    match_mask = raw_mask & (rf == max_run_i)

    same_slot = (slot_char_ids[:, :, None] == slot_char_ids[:, None, :]) & valid_slot[:, :, None]
    slot_len_j = same_slot.sum(dim=1).clamp(min=1).float()[:, None, :]  # (B, 1, L)

    f0 = torch.log1p(rf) / 4.0
    f1 = torch.log1p(left.float()) / 4.0
    f2 = torch.log1p(right.float()) / 4.0
    f3 = is_interior.float()
    f4 = (rf / slot_len_j).clamp(max=1.0)
    return match_mask, torch.stack([f0, f1, f2, f3, f4], dim=-1)


class CharMatchLayer5D(nn.Module):
    """Slot-isolated Pre-LN T5-relative self-attention + 5D maximal-span `CharMatchBlock` + GELU FFN."""

    def __init__(self, d_text: int, n_heads: int = 4, rel_pos_max: int = 32) -> None:
        super().__init__()
        self.d_text = d_text
        self.n_heads = n_heads
        self.head_dim = d_text // n_heads
        self.rel_pos_max = rel_pos_max

        self.norm1 = nn.LayerNorm(d_text)
        self.qkv = nn.Linear(d_text, 3 * d_text)
        self.out_proj = nn.Linear(d_text, d_text)
        self.rel_bias = nn.Embedding(2 * rel_pos_max + 1, n_heads)

        self.norm_m = nn.LayerNorm(d_text)
        self.m_q = nn.Linear(d_text, d_text)
        self.m_k = nn.Linear(d_text, d_text)
        self.m_v = nn.Linear(d_text, d_text)
        self.m_out = nn.Linear(d_text, d_text)
        self.char_bias = nn.Linear(5, n_heads, bias=False)
        self.k_noop = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim))
        self.noop_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.replace_gate = nn.Linear(d_text, d_text)

        self.norm2 = nn.LayerNorm(d_text)
        self.ffn = nn.Sequential(
            nn.Linear(d_text, 2 * d_text),
            nn.GELU(),
            nn.Linear(2 * d_text, d_text),
        )

    def forward(
        self,
        h: torch.Tensor,
        pad: torch.Tensor,
        rel_idx: torch.Tensor,
        match_mask: torch.Tensor,
        match_feats: torch.Tensor,
        attn_group_ids: torch.Tensor,
        self_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = h.shape
        H, dh = self.n_heads, self.head_dim
        eye = torch.eye(L, dtype=torch.bool, device=h.device)

        # 1. Group-isolated within-segment self-attention (keeps diagonal unmasked for finite softmax)
        same_group = attn_group_ids[:, :, None] == attn_group_ids[:, None, :]
        attn_mask = (pad[:, None, None, :] | (~same_group[:, None, :, :])) & (~eye[None, None, :, :])
        x = self.norm1(h)
        qkv = self.qkv(x).view(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) * (dh ** -0.5)
        logits = logits + self.rel_bias(rel_idx).permute(2, 0, 1).unsqueeze(0)
        if self_attn_bias is not None:
            logits = logits + self_attn_bias.unsqueeze(1)
        logits = logits.masked_fill(attn_mask, float("-inf"))
        attn = F.softmax(logits, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        h = h + self.out_proj(ctx)

        # 2. Cross-segment 5D CharMatchBlock
        xm = self.norm_m(h)
        mq = self.m_q(xm).view(B, L, H, dh).transpose(1, 2)
        mk = self.m_k(xm).view(B, L, H, dh).transpose(1, 2)
        mv = self.m_v(xm).view(B, L, H, dh).transpose(1, 2)
        mlog = torch.matmul(mq, mk.transpose(-2, -1)) * (dh ** -0.5)
        mlog = mlog + self.char_bias(match_feats).permute(0, 3, 1, 2)
        mlog = mlog.masked_fill(~match_mask[:, None, :, :], -1e9)
        noop_log = (mq * self.k_noop).sum(dim=-1, keepdim=True) * (dh ** -0.5) + self.noop_bias
        m_attn = F.softmax(torch.cat([mlog, noop_log], dim=-1), dim=-1)
        attn_ctx = m_attn[..., :-1]
        match_mass = (1.0 - m_attn[..., -1]).mean(dim=1).unsqueeze(-1)
        matched = self.m_out(torch.matmul(attn_ctx, mv).transpose(1, 2).reshape(B, L, D))
        has_match = match_mask.any(dim=-1, keepdim=True).float()
        alpha = has_match * match_mass * torch.sigmoid(self.replace_gate(xm))
        h = (1.0 - alpha) * h + alpha * matched

        # 3. Pre-LN GELU FFN
        h = h + self.ffn(self.norm2(h))
        return h


class SequentialSentenceToProgram(nn.Module):
    """Two-stage clause-isolated encoder + weight-shared per-clause readout with script-invariant pointers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        d_text: int = 128,
        n_bound_layers: int = 2,
        n_read_layers: int = 3,
        n_heads: int = 4,
        max_len: int = 512,
        max_steps: int = 4,
        rel_pos_max: int = 32,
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

        # Stage B: clause-isolated shared reader from fresh tok+seg embeddings
        self.iso_sharp = nn.Parameter(torch.tensor(2.0))
        self.enc_read = nn.ModuleList(
            [CharMatchLayer5D(d_text, n_heads, rel_pos_max=rel_pos_max) for _ in range(n_read_layers)]
        )
        self.norm = nn.LayerNorm(d_text)

        # Stage C: 100% weight-shared per-clause readout across t = 0..max_steps-1
        self.read_sharp = nn.Parameter(torch.tensor(2.0))
        self.q_cond = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_act = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_ptr = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)
        self.q_cls = nn.Parameter(torch.randn(1, 1, d_text) * 0.02)

        d_half = d_model // 2
        self.cond_out = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
        self.act_out = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
        self.is_chunk_head = nn.Linear(d_text, 1)
        self.halt_head = nn.Sequential(nn.Linear(d_text + 2, d_text), nn.GELU(), nn.Linear(d_text, 1))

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

        # Stage A: boundary detection with cross-clause context
        h_b = h_init
        for blk in self.enc_bound:
            h_b = blk(h_b, pad, rel_idx, match_mask, match_feats, attn_group_ids)
        h_b = self.norm_bound(h_b)

        body_mask = (~pad) & (sids == 1)
        body_mask = torch.where(body_mask.any(dim=-1, keepdim=True), body_mask, ~pad)

        bound_logits = self.bound_head(h_b).squeeze(-1)
        bound_prob = torch.sigmoid(bound_logits) * body_mask.to(h_b.dtype)
        soft_clause_idx = torch.cumsum(bound_prob, dim=1)

        # Stage B: clause-isolated self-attention reader from fresh embeddings (zero cross-clause bleed)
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

        # Stage C: weight-shared per-clause readout
        step_idx = torch.arange(self.max_steps, device=ids.device, dtype=h_read.dtype).view(1, self.max_steps, 1)
        step_clause_bias = -F.softplus(self.read_sharp) * (soft_clause_idx.unsqueeze(1) - step_idx).pow(2)

        cond_ctx, _ = self._shared_clause_pool(self.q_cond, h_read, body_mask, step_clause_bias)
        act_ctx, _ = self._shared_clause_pool(self.q_act, h_read, body_mask, step_clause_bias)
        cls_ctx, _ = self._shared_clause_pool(self.q_cls, h_read, body_mask, step_clause_bias)
        _, w_ptr = self._shared_clause_pool(self.q_ptr, h_read, body_mask, step_clause_bias)

        z_pred = torch.cat([self.cond_out(cond_ctx), self.act_out(act_ctx)], dim=-1)
        is_chunk_logits = self.is_chunk_head(cls_ctx).squeeze(-1)

        body_content = body_mask & (ids != 3)
        clause_mass = (
            torch.exp(-2.0 * (soft_clause_idx.unsqueeze(1) - step_idx).pow(2))
            * body_content.unsqueeze(1).to(h_read.dtype)
        ).sum(dim=-1, keepdim=True)
        rem_clauses = (bound_prob.sum(dim=1, keepdim=True) - step_idx.squeeze(-1)).unsqueeze(-1)
        halt_logits = self.halt_head(torch.cat([cls_ctx, torch.log1p(clause_mass), rem_clauses], dim=-1)).squeeze(-1)

        # Script-invariant pointer over memory slots via body-to-memory CharMatch affinity
        m_aff = torch.sigmoid(self.ptr_feat_proj(match_feats).squeeze(-1)) * match_mask.float()  # (B, L, L)
        mem_hit = torch.bmm(w_ptr, m_aff)  # (B, S, L)

        if mem_valid is None:
            m_max = max(1, int(slot_char_ids.max().item()) + 1 if bool((slot_char_ids >= 0).any()) else 1)
            mv = torch.zeros((B, m_max), dtype=torch.bool, device=ids.device)
            for m_i in range(m_max):
                mv[:, m_i] = (slot_char_ids == m_i).any(dim=-1)
        else:
            mv = mem_valid
            m_max = mv.shape[1]

        slot_idx = torch.arange(m_max, device=ids.device)
        slot_mask = (slot_char_ids.unsqueeze(1) == slot_idx[None, :, None]).float()  # (B, M_mem, L)
        slot_mass = torch.bmm(mem_hit, slot_mask.transpose(1, 2))  # (B, S, M_mem)
        ptr_logits = (F.softplus(self.ptr_scale) + 1.0) * slot_mass
        ptr_logits = ptr_logits.masked_fill(~mv.unsqueeze(1), -1e9)

        return {
            "z_pred": z_pred,
            "halt_logits": halt_logits,
            "is_chunk_logits": is_chunk_logits,
            "ptr_logits": ptr_logits,
            "bound_logits": bound_logits,
            "bound_count": bound_prob.sum(dim=1),
        }


@torch.no_grad()
def decode_program_steps(
    out: dict[str, torch.Tensor],
    mem: DynamicChunkMemory | None,
    ep_idx: int = 0,
    max_depth: int = 4,
) -> tuple[list[torch.Tensor], list[ProgramItem], list[dict]]:
    """Decode predicted steps for `ep_idx`, expanding chunk pointers via `mem.concretize`."""
    halt_l = out["halt_logits"][ep_idx]
    chunk_l = out["is_chunk_logits"][ep_idx]
    ptr_l = out["ptr_logits"][ep_idx]
    z_all = out["z_pred"][ep_idx]
    has_mem = mem is not None and len(mem) > 0

    leaf_zs: list[torch.Tensor] = []
    items: list[ProgramItem] = []
    traces: list[dict] = []
    for t in range(halt_l.shape[0]):
        if float(halt_l[t].item()) > 0.0:
            break
        if has_mem and float(chunk_l[t].item()) > 0.0:
            sid = int(ptr_l[t, : len(mem)].argmax().item())
            leaves = mem.concretize(sid, max_depth=max_depth)
            leaf_zs.extend([z.to(z_all.device) for z in leaves])
            items.append(ProgramItem(kind="chunk_ref", ref_slot_id=sid))
            traces.append(mem.concretize_trace(sid, max_depth=max_depth))
        else:
            z_t = z_all[t]
            leaf_zs.append(z_t)
            items.append(ProgramItem(kind="leaf", z=z_t.detach().clone()))
            traces.append({"kind": "leaf", "norm": round(float(z_t.norm().item()), 3)})
    return leaf_zs, items, traces


@torch.no_grad()
def execute_leaf_program(
    world_predictor: nn.Module,
    qx: torch.Tensor,
    qe: torch.Tensor,
    qm: torch.Tensor,
    leaf_zs: list[torch.Tensor],
) -> torch.Tensor:
    """Roll out sequential 128D leaf programs on single or batched query board(s)."""
    single = qx.ndim == 2
    cur = qx.unsqueeze(0).clone() if single else qx.clone()
    edges = qe.unsqueeze(0) if single else qe
    mask = qm.unsqueeze(0) if single else qm
    for z in leaf_zs:
        zf = z.unsqueeze(0).expand(cur.shape[0], -1) if z.ndim == 1 else z
        lg = world_predictor(cur, edges, mask.bool(), zf).view(cur.shape[0], cur.shape[1], NUM_ATTRS, ATTR_CARD)
        cur = predict_graph_from_logits(lg, mask)
    return cur[0] if single else cur
