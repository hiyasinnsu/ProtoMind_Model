"""Phase 9 (Task 9-3): Pure-neural Japanese associative memory encoder (`models/assoc_language.py`).

Zero regex, zero keyword dictionaries, zero exact slot name match (`find_by_name` unused),
zero pretrained weights:
- `JapaneseAssocEncoder`: maps Japanese sentences directly into `R^96 = [e_pre | e_delta | e_struct]`
  aligned with `MemoryCoordEncoder`.
- `query_memory_by_japanese`: retrieves `top_k` memory indices purely by coordinate distance.
- `query_fuzzy_with_system2`: combines fuzzy Japanese cue coordinate search with 1-board System-2
  exact rollout verification.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.assoc_language import encode_assoc_text
from models.associative_memory import AssociativeMemorySpace


class JapaneseAssocEncoder(nn.Module):
    """From-scratch char Transformer projecting Japanese queries into `R^96 = [e_pre | e_delta | e_struct]`."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        d_sub: int = 32,
        max_len: int = 128,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.d_sub = d_sub
        self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Linear(d_model, 1)
        self.proj_pre = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.proj_delta = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.proj_struct = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.cue_head = nn.Linear(2 * d_model, 3)  # 0=full, 1=cond_only, 2=act_only

    def forward(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        B, L = token_ids.shape
        pad_mask = token_ids == 0
        x = self.char_emb(token_ids) + self.pos_emb[:, :L, :]
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        valid = (~pad_mask).float().unsqueeze(-1)
        h_mean = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        attn_w = F.softmax(self.attn_pool(h).squeeze(-1).masked_fill(pad_mask, -1e9), dim=-1).unsqueeze(-1)
        h_attn = (h * attn_w).sum(dim=1)
        rep = torch.cat([h_mean, h_attn], dim=-1)

        e_pre = F.normalize(self.proj_pre(rep), dim=-1)
        e_delta = F.normalize(self.proj_delta(rep), dim=-1)
        e_struct = F.normalize(self.proj_struct(rep), dim=-1)
        coord = torch.cat([e_pre, e_delta, e_struct], dim=-1) / math.sqrt(3.0)
        return {
            "e_pre": e_pre,
            "e_delta": e_delta,
            "e_struct": e_struct,
            "coord": coord,
            "cue_logits": self.cue_head(rep),
        }


@torch.no_grad()
def query_memory_by_japanese(
    mem_space: AssociativeMemorySpace,
    lang_enc: JapaneseAssocEncoder,
    vocab: dict[str, int],
    text: str,
    device: torch.device,
    top_k: int = 5,
    max_len: int = 128,
) -> tuple[list[int], list[float], bool]:
    """Encode Japanese sentence directly to `R^96` and run distance search (zero exact name match)."""
    ids, trunc = encode_assoc_text(text, vocab, max_len=max_len)
    t_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out = lang_enc(t_ids)
    cue_probs = F.softmax(out["cue_logits"][0], dim=-1)
    # Automatically adapt subspace weights if neural cue head detects cond-only or act-only query
    w_pre = float(cue_probs[0] + 1.5 * cue_probs[1] + 0.1 * cue_probs[2])
    w_del = float(cue_probs[0] + 0.1 * cue_probs[1] + 1.5 * cue_probs[2])
    w_str = float(cue_probs[0] + 0.2)
    idxs, vals = mem_space.distance_search(out["coord"][0], top_k=top_k, weights=(w_pre, w_del, w_str))
    return [int(i) for i in idxs.tolist()], [float(v) for v in vals.tolist()], trunc


@torch.no_grad()
def query_fuzzy_with_system2(
    mem_space: AssociativeMemorySpace,
    lang_enc: JapaneseAssocEncoder,
    vocab: dict[str, int],
    text: str,
    sx: torch.Tensor,
    sy: torch.Tensor,
    se: torch.Tensor,
    sm: torch.Tensor,
    qx: torch.Tensor,
    qe: torch.Tensor,
    qm: torch.Tensor,
    device: torch.device,
    top_k: int = 18,
    tau_verify: float = 0.22,
    max_len: int = 128,
) -> dict:
    """Combine partial/fuzzy Japanese distance cue + 1 visual board `(sx[:1], sy[:1])` System-2 verification."""
    ids, trunc = encode_assoc_text(text, vocab, max_len=max_len)
    t_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out_l = lang_enc(t_ids)
    cue_probs = F.softmax(out_l["cue_logits"][0], dim=-1)
    w_pre = float(cue_probs[0] + 1.5 * cue_probs[1] + 0.1 * cue_probs[2])
    w_del = float(cue_probs[0] + 0.1 * cue_probs[1] + 1.5 * cue_probs[2])
    w_str = float(cue_probs[0] + 0.2)

    # Also blend with 1-board visual coordinate (handles 1 visual example cleanly!)
    sx1 = sx[:1] if sx.ndim == 3 else sx.unsqueeze(0)
    sy1 = sy[:1] if sy.ndim == 3 else sy.unsqueeze(0)
    se1 = se[:1] if se.ndim == 3 else se.unsqueeze(0)
    sm1 = sm[:1] if sm.ndim == 2 else sm.unsqueeze(0)
    out_v = mem_space.encode_examples(sx1, sy1, se1, sm1)

    d_sub = lang_enc.d_sub
    ql = out_l["coord"][0] * math.sqrt(3.0)
    qv = out_v["coord"][0] * math.sqrt(3.0)
    assert mem_space._M_pre is not None and mem_space._M_delta is not None and mem_space._M_struct is not None
    # Complementary subspace fusion: trust language strongly on the mentioned subspace (`pre` or `delta`)
    # and trust the 1-board visual encoder on the unmentioned complementary subspace!
    w_l_pre = float(cue_probs[0] + 1.5 * cue_probs[1] + 0.05 * cue_probs[2])
    w_v_pre = float(0.4 * cue_probs[0] + 0.25 * cue_probs[1] + 1.4 * cue_probs[2])
    w_l_del = float(cue_probs[0] + 0.05 * cue_probs[1] + 1.5 * cue_probs[2])
    w_v_del = float(0.4 * cue_probs[0] + 1.4 * cue_probs[1] + 0.25 * cue_probs[2])
    w_str = float(0.5 * cue_probs[0] + 0.3)

    s_pre_l = mem_space._M_pre @ ql[:d_sub]
    s_del_l = mem_space._M_delta @ ql[d_sub : 2 * d_sub]
    s_str_l = mem_space._M_struct @ ql[2 * d_sub :]
    s_pre_v = mem_space._M_pre @ qv[:d_sub]
    s_del_v = mem_space._M_delta @ qv[d_sub : 2 * d_sub]
    s_str_v = mem_space._M_struct @ qv[2 * d_sub :]

    score = (
        w_l_pre * s_pre_l
        + w_v_pre * s_pre_v
        + w_l_del * s_del_l
        + w_v_del * s_del_v
        + w_str * (0.5 * s_str_l + 0.5 * s_str_v)
    ) / max(1e-6, w_l_pre + w_v_pre + w_l_del + w_v_del + w_str)
    idxs = torch.topk(score, k=min(top_k, len(mem_space.entries))).indices.tolist()
    top_ids = [int(i) for i in idxs]

    cand_hyps = [mem_space.entries[i].hypothesis for i in top_ids]
    # Verify on all provided visual support boards when >1 available, else sx1
    sx_v = sx if sx.ndim == 4 else sx1
    sy_v = sy if sy.ndim == 4 else sy1
    se_v = se if se.ndim == 4 else se1
    sm_v = sm if sm.ndim == 3 else sm1
    if sx.ndim == 3:
        sx_v, sy_v, se_v, sm_v = sx1, sy1, se1, sm1
    mms, ces = mem_space._eval_hyps_support_error(cand_hyps, sx_v, sy_v, se_v, sm_v)
    best_k = min(range(len(top_ids)), key=lambda k: (mms[k], ces[k] >= 0.05, -float(score[top_ids[k]].item()), ces[k]))
    if mms[best_k] > 1 or ces[best_k] >= tau_verify + 0.05:
        return {"status": "NO_MATCH", "mem_id": -1, "pred_qy": qx.to(device).clone(), "truncated": trunc}

    pred_qy = mem_space.vs.rollout_hypotheses([cand_hyps[best_k]], qx, qe, qm)[0]
    return {"status": "VERIFIED", "mem_id": top_ids[best_k], "pred_qy": pred_qy, "truncated": trunc}
