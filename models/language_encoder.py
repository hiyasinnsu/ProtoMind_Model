"""Phase 3 手順 2: 言葉 → 思考のエンコーダ（外部の学習済み重みは使わない）。

日本語の文（文字単位）を、ProtoMindV2 の仮説ベクトル（[条件半分 | 行動半分]、d_model 次元）に写す。
出力はそのまま凍結した世界モデル `GraphWorldPredictor(x, edges, mask, cond)` の `cond` に入れられる。
条件の言葉と行動の言葉を分けて読めるよう、出力の 2 つの半分は別々の注意プーリングで作る。
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rel_pos_bucket(rel_pos: torch.Tensor, num_half: int = 16, max_dist: int = 256) -> torch.Tensor:
    """Signed T5-style logarithmic relative-position buckets in `[0, 2 * num_half]`."""
    n = rel_pos.abs()
    half_exact = num_half // 2
    is_small = n <= half_exact
    log_pos = half_exact + (
        (torch.log(n.float().clamp(min=1.0) / float(half_exact)) / math.log(float(max_dist) / float(half_exact)))
        * float(num_half - half_exact)
    ).long()
    mag = torch.where(is_small, n, log_pos.clamp(max=num_half))
    signed = torch.where(rel_pos >= 0, num_half + mag, num_half - mag)
    return signed


class CharEqTransformerLayer(nn.Module):
    """Within-segment relative self-attention + noise-free cross-segment `CharMatchBlock` + Pre-LN FFN."""

    def __init__(self, d_text: int, n_heads: int = 4, rel_pos_max: int = 16) -> None:
        super().__init__()
        if d_text % n_heads != 0:
            raise ValueError(f"d_text ({d_text}) must be divisible by n_heads ({n_heads})")
        self.d_text = d_text
        self.n_heads = n_heads
        self.head_dim = d_text // n_heads
        self.rel_pos_max = rel_pos_max

        # 1. Within-segment Pre-LN Self-Attention
        self.norm1 = nn.LayerNorm(d_text)
        self.qkv = nn.Linear(d_text, 3 * d_text)
        self.out_proj = nn.Linear(d_text, d_text)
        self.rel_bias = nn.Embedding(2 * rel_pos_max + 1, n_heads)

        # 2. Cross-segment CharMatchBlock (seg=1 -> seg=0, 2+ contiguous matching chars + learnable noop)
        self.norm_m = nn.LayerNorm(d_text)
        self.m_q = nn.Linear(d_text, d_text)
        self.m_k = nn.Linear(d_text, d_text)
        self.m_v = nn.Linear(d_text, d_text)
        self.m_out = nn.Linear(d_text, d_text)
        self.char_bias = nn.Linear(4, n_heads, bias=False)
        self.k_noop = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim))
        self.noop_bias = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.replace_gate = nn.Linear(d_text, d_text)

        # 3. Pre-LN GELU FFN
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
        seg_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = h.shape
        H, dh = self.n_heads, self.head_dim
        sids = seg_ids if seg_ids is not None else torch.ones((B, L), dtype=torch.long, device=h.device)
        eye = torch.eye(L, dtype=torch.bool, device=h.device)

        # 1. Within-segment self-attention (diagonal kept unmasked for padded queries so softmax is finite)
        same_seg = sids[:, :, None] == sids[:, None, :]
        attn_mask = (pad[:, None, None, :] | (~same_seg[:, None, :, :])) & (~eye[None, None, :, :])
        x = self.norm1(h)
        qkv = self.qkv(x).view(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) * (dh ** -0.5)
        logits = logits + self.rel_bias(rel_idx).permute(2, 0, 1).unsqueeze(0)
        logits = logits.masked_fill(attn_mask, float("-inf"))
        attn = F.softmax(logits, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        h = h + self.out_proj(ctx)

        # 2. Cross-segment CharMatchBlock (seg=1 queries attend only to 2+-char matched tokens in seg=0 + noop)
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


def _compute_char_run_spans(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact contiguous diagonal match `(run_len, left_span, right_span, is_interior)` via O(log L) doubling."""
    B, L = codes.shape
    valid = codes > 0
    eq0 = (codes[:, :, None] == codes[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(L, dtype=torch.bool, device=codes.device).unsqueeze(0)
    eq0 = eq0 & (~eye)

    left = eq0.long()
    right = eq0.long()
    alive_l = eq0.clone()
    alive_r = eq0.clone()
    for step in (1, 2, 4, 8, 16, 32):
        if step >= L:
            break
        nxt_l = torch.zeros_like(left)
        nxt_la = torch.zeros_like(alive_l)
        nxt_l[:, step:, step:] = left[:, :-step, :-step]
        nxt_la[:, step:, step:] = alive_l[:, :-step, :-step]
        left = left + torch.where(alive_l, nxt_l, torch.zeros_like(left))
        alive_l = alive_l & nxt_la

        nxt_r = torch.zeros_like(right)
        nxt_ra = torch.zeros_like(alive_r)
        nxt_r[:, :-step, :-step] = right[:, step:, step:]
        nxt_ra[:, :-step, :-step] = alive_r[:, step:, step:]
        right = right + torch.where(alive_r, nxt_r, torch.zeros_like(right))
        alive_r = alive_r & nxt_ra

    run_len = torch.where(eq0, left + right - 1, torch.zeros_like(left))
    is_interior = eq0 & (left >= 2) & (right >= 2)
    return run_len, left, right, is_interior


def compute_char_run_lengths(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact contiguous diagonal match length `run_len (B, L, L)` and `is_interior` via O(log L) doubling."""
    run_len, _, _, is_interior = _compute_char_run_spans(codes)
    return run_len, is_interior


def build_char_match_features(
    codes: torch.Tensor,
    seg_ids: torch.Tensor,
    pad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(maximal match_mask, 4D span-geometry features)` for cross-segment character binding."""
    run_len, left, right, is_interior = _compute_char_run_spans(codes)
    raw_mask = (run_len >= 2) & (seg_ids[:, :, None] == 1) & (seg_ids[:, None, :] == 0) & (~pad[:, None, :])
    rf = run_len.float()
    max_run_i = (rf * raw_mask.float()).amax(dim=-1, keepdim=True)
    match_mask = raw_mask & (rf == max_run_i)
    f0 = torch.log1p(rf) / 4.0
    f1 = torch.log1p(left.float()) / 4.0
    f2 = torch.log1p(right.float()) / 4.0
    f3 = is_interior.float()
    return match_mask, torch.stack([f0, f1, f2, f3], dim=-1)


def compute_char_eq_relations(codes: torch.Tensor, seg_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Build `(B, L, L, 4)` equality features `[eq0, eq_span2, eq3, eq_span2 & cross_seg]` from `codes > 0`."""
    B, L = codes.shape
    valid = codes > 0
    eq0 = (codes[:, :, None] == codes[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    eye = torch.eye(L, dtype=torch.bool, device=codes.device).unsqueeze(0)
    eq0 = eq0 & (~eye)
    eq_prev = torch.zeros_like(eq0)
    eq_next = torch.zeros_like(eq0)
    if L > 1:
        eq_prev[:, 1:, 1:] = eq0[:, :-1, :-1]
        eq_next[:, :-1, :-1] = eq0[:, 1:, 1:]
    eq_span2 = eq0 & (eq_prev | eq_next)
    eq3 = eq0 & eq_prev & eq_next
    cross_seg = (seg_ids[:, :, None] != seg_ids[:, None, :]) if seg_ids is not None else torch.zeros_like(eq0)
    eq_cross2 = eq_span2 & cross_seg
    return torch.stack([eq0, eq_span2, eq3, eq_cross2], dim=-1).float()


class SentenceToHypothesis(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, d_text: int = 128, n_layers: int = 3, n_heads: int = 4,
                 max_len: int = 96, factorized: bool = True, use_char_eq: bool = False,
                 rel_pos_max: int = 16) -> None:
        super().__init__()
        self.factorized = factorized  # False = control: one pooled vector -> the whole hypothesis (no cond/act split)
        self.use_char_eq = use_char_eq
        self.max_len = max_len
        self.rel_pos_max = rel_pos_max
        self.tok = nn.Embedding(vocab_size, d_text, padding_idx=0)
        if use_char_eq:
            # Shift-invariant relative-position mode: no absolute position embedding, only context/body turn IDs
            self.seg_emb = nn.Embedding(2, d_text)
            self.enc = nn.ModuleList([CharEqTransformerLayer(d_text, n_heads, rel_pos_max=rel_pos_max)
                                      for _ in range(n_layers)])
        else:
            self.pos = nn.Embedding(max_len, d_text)
            layer = nn.TransformerEncoderLayer(d_text, n_heads, dim_feedforward=2 * d_text, dropout=0.0,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_text)
        d_half = d_model // 2
        if factorized:
            # two attention-pooling queries: one reads the condition words, the other the action words
            self.pool_q = nn.Parameter(torch.randn(2, d_text) * 0.02)
            self.cond_out = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
            self.act_out = nn.Sequential(nn.Linear(d_text, d_text), nn.GELU(), nn.Linear(d_text, d_half))
        else:
            self.pool_q = nn.Parameter(torch.randn(1, d_text) * 0.02)
            self.whole_out = nn.Sequential(nn.Linear(d_text, 2 * d_text), nn.GELU(), nn.Linear(2 * d_text, d_model))

    def forward(
        self,
        ids: torch.Tensor,
        raw_codes: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """ids: (B, L) int64 (0 = padding) -> hypothesis (B, d_model)."""
        B, L = ids.shape
        if L > self.max_len:
            raise ValueError(f"Sequence length {L} exceeds max_len {self.max_len}")
        pad = ids == 0
        if self.use_char_eq:
            sids = (seg_ids if seg_ids is not None else torch.ones_like(ids)).long().clamp(0, 1)
            h = self.tok(ids) + self.seg_emb(sids)
            codes = raw_codes if raw_codes is not None else torch.where(ids >= 4, ids, torch.zeros_like(ids))
            match_mask, match_feats = build_char_match_features(codes, sids, pad)
            pos_i = torch.arange(L, device=ids.device)
            rel_idx = _rel_pos_bucket(pos_i[None, :] - pos_i[:, None], num_half=self.rel_pos_max)
            for blk in self.enc:
                h = blk(h, pad, rel_idx, match_mask, match_feats, sids)
            h = self.norm(h)
            pool_mask = pad | (sids == 0)
            pool_mask = torch.where(pool_mask.all(dim=-1, keepdim=True), pad, pool_mask)
        else:
            h = self.tok(ids) + self.pos(torch.arange(L, device=ids.device))[None]
            h = self.norm(self.enc(h, src_key_padding_mask=pad))
            pool_mask = pad
        att = torch.einsum("bld,qd->bql", h, self.pool_q) / h.shape[-1] ** 0.5
        att = att.masked_fill(pool_mask[:, None, :], float("-inf")).softmax(dim=-1)
        pooled = torch.einsum("bql,bld->bqd", att, h)          # (B, 1 or 2, d_text)
        if not self.factorized:
            return self.whole_out(pooled[:, 0])
        return torch.cat([self.cond_out(pooled[:, 0]), self.act_out(pooled[:, 1])], dim=-1)


class HypothesisToSentence(nn.Module):
    """Phase 3 手順 3: 思考 → 言葉。仮説ベクトル（[条件半分 | 行動半分]）から日本語の文を 1 文字ずつ生成する。

    仮説の 2 つの半分を、それぞれ 2 個ずつの「記憶トークン」に広げ、文字列の Transformer デコーダが参照する
    （条件の言葉は条件半分から、行動の言葉は行動半分から読めるようにする）。
    """

    def __init__(self, vocab_size: int, d_model: int = 128, d_text: int = 128, n_layers: int = 3, n_heads: int = 4,
                 max_len: int = 96, n_mem: int = 2) -> None:
        super().__init__()
        d_half = d_model // 2
        self.n_mem = n_mem
        self.cond_mem = nn.Linear(d_half, n_mem * d_text)
        self.act_mem = nn.Linear(d_half, n_mem * d_text)
        self.mem_type = nn.Parameter(torch.randn(2, d_text) * 0.02)
        self.tok = nn.Embedding(vocab_size, d_text, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_text)
        layer = nn.TransformerDecoderLayer(d_text, n_heads, dim_feedforward=2 * d_text, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_text)
        self.out = nn.Linear(d_text, vocab_size)
        self.max_len = max_len

    def memory(self, hyp: torch.Tensor) -> torch.Tensor:
        B = hyp.shape[0]
        d_half = hyp.shape[-1] // 2
        c = self.cond_mem(hyp[:, :d_half]).view(B, self.n_mem, -1) + self.mem_type[0]
        a = self.act_mem(hyp[:, d_half:]).view(B, self.n_mem, -1) + self.mem_type[1]
        return torch.cat([c, a], dim=1)

    def forward(self, hyp: torch.Tensor, ids_in: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: ids_in (B, L) starts with <始>; returns logits (B, L, vocab)."""
        L = ids_in.shape[1]
        h = self.tok(ids_in) + self.pos(torch.arange(L, device=ids_in.device))[None]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=ids_in.device), diagonal=1)
        h = self.dec(h, self.memory(hyp), tgt_mask=causal, tgt_key_padding_mask=(ids_in == 0))
        return self.out(self.norm(h))

    @torch.no_grad()
    def generate(self, hyp: torch.Tensor, bos: int = 2, eos: int = 3) -> torch.Tensor:
        """Greedy decoding -> ids (B, <=max_len) without <始>; stops at <終>."""
        B = hyp.shape[0]
        ids = torch.full((B, 1), bos, dtype=torch.long, device=hyp.device)
        done = torch.zeros(B, dtype=torch.bool, device=hyp.device)
        mem = self.memory(hyp)
        for _ in range(self.max_len - 1):
            L = ids.shape[1]
            h = self.tok(ids) + self.pos(torch.arange(L, device=ids.device))[None]
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=ids.device), diagonal=1)
            nxt = self.out(self.norm(self.dec(h, mem, tgt_mask=causal)))[:, -1].argmax(-1)
            nxt = torch.where(done, torch.zeros_like(nxt), nxt)
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            done |= nxt == eos
            if bool(done.all()):
                break
        return ids[:, 1:]
