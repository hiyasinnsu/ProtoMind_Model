"""Phase 8 (Task 8-4): Pure-neural Japanese Q&A classifier & Version Space updater (`models/inquiry_language.py`).

Zero regex, zero keyword dictionaries, zero pretrained weights:
- `AnswerUpdateNet` is trained strictly from scratch on character IDs (`AFFIRM`, `DENY`, `UNCERTAIN`).
- `select_balanced_reference_outcome` chooses a balanced equivalence-class outcome `y_ref` (~50/50 split)
  on synthesized probe board `P*` for binary Japanese confirmation questions.
- `update_vs_from_japanese_answer` maps the predicted answer class to VS filtering.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.inquiry_language import ANS_AFFIRM, ANS_DENY, ANS_UNCERTAIN, encode_qa_text
from models.active_inquiry import ActiveExperimentSynthesizer
from models.version_space import Hypothesis, VersionSpaceEngine


class AnswerUpdateNet(nn.Module):
    """From-scratch character-level Transformer classifying Japanese inquiry responses (`AFFIRM / DENY / UNCERTAIN`)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = max_len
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
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """`token_ids (B, L)` long -> `logits (B, 3)` (`AFFIRM`, `DENY`, `UNCERTAIN`)."""
        B, L = token_ids.shape
        pad_mask = token_ids == 0
        x = self.char_emb(token_ids) + self.pos_emb[:, :L, :]
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        valid = (~pad_mask).float().unsqueeze(-1)  # (B, L, 1)
        h_mean = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        attn_logits = self.attn_pool(h).squeeze(-1).masked_fill(pad_mask, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        h_attn = (h * attn_w).sum(dim=1)

        return self.head(torch.cat([h_mean, h_attn], dim=-1))


@torch.no_grad()
def select_balanced_reference_outcome(
    outs: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Pick candidate outcome `y_ref (N, 4)` from `outs (M, 1, N, 4)` closest to a 50/50 split of `V`."""
    M = outs.shape[0]
    m_act = mask.to(outs.device).bool().unsqueeze(0).unsqueeze(-1)  # (1, N, 1)
    ym = torch.where(m_act, outs[:, 0], 0)  # (M, N, 4)
    flat = ym.reshape(M, -1)
    eq_mat = (flat.unsqueeze(1) == flat.unsqueeze(0)).all(dim=-1)

    best_idx = 0
    best_dist = 1e9
    for i in range(M):
        cnt = int(eq_mat[i].sum().item())
        dist = abs((float(cnt) / float(M)) - 0.5)
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    return outs[best_idx, 0].clone()


@torch.no_grad()
def select_binary_qa_probe(
    vs_engine: VersionSpaceEngine,
    synth: ActiveExperimentSynthesizer,
    hyps: list[Hypothesis],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize `(x_probe, e_probe, m_probe, y_ref)` maximizing binary Yes/No entropy `H_2(p)` of `V`."""
    cx, ce, cm, _ = synth._build_seed_pool()
    M = len(hyps)
    if M <= 1:
        outs = vs_engine.rollout_hypotheses(hyps, cx[:1], ce[:1], cm[:1])
        return cx[0].cpu(), ce[0].cpu(), cm[0].cpu(), outs[0, 0].cpu()

    def _score_pool(px: torch.Tensor, pe: torch.Tensor, pm: torch.Tensor) -> tuple[float, int, torch.Tensor, torch.Tensor]:
        outs = vs_engine.rollout_hypotheses(hyps, px, pe, pm)  # (M, C, N, 4)
        C = px.shape[0]
        m_act = pm.to(outs.device).bool()
        scores = torch.zeros((C,), dtype=torch.float32, device=outs.device)
        best_y = outs[0].clone()  # (C, N, 4)
        for c in range(C):
            yc = torch.where(m_act[c : c + 1, :, None], outs[:, c], 0)
            flat = yc.reshape(M, -1)
            eq_mat = (flat.unsqueeze(1) == flat.unsqueeze(0)).all(dim=-1)
            best_h_c = -1.0
            best_i_c = 0
            for i in range(M):
                p = float(eq_mat[i].sum().item()) / float(M)
                if 0.0 < p < 1.0:
                    hb = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
                else:
                    hb = 0.0
                if hb > best_h_c:
                    best_h_c = hb
                    best_i_c = i
            scores[c] = best_h_c
            best_y[c] = outs[best_i_c, c]
        idx = int(scores.argmax().item())
        return float(scores[idx].item()), idx, best_y[idx], scores

    best_hb, idx, best_y, scores = _score_pool(cx, ce, cm)
    best_x, best_e, best_m = cx[idx], ce[idx], cm[idx]

    top_k = torch.topk(scores, k=min(8, cx.shape[0])).indices
    cur_x, cur_e, cur_m = cx[top_k], ce[top_k], cm[top_k]
    for _ in range(3):
        if best_hb >= 0.999:
            break
        ch_x, ch_e, ch_m = synth._mutate_boards(cur_x, cur_e, cur_m, n_children=24)
        hb_c, idx_c, y_c, sc_c = _score_pool(ch_x, ch_e, ch_m)
        if hb_c > best_hb:
            best_hb = hb_c
            best_x, best_e, best_m, best_y = ch_x[idx_c], ch_e[idx_c], ch_m[idx_c], y_c
        top_c = torch.topk(sc_c, k=min(8, ch_x.shape[0])).indices
        cur_x, cur_e, cur_m = ch_x[top_c], ch_e[top_c], ch_m[top_c]

    return best_x.cpu(), best_e.cpu(), best_m.cpu(), best_y.cpu()


@torch.no_grad()
def update_vs_from_japanese_answer(
    vs_engine: VersionSpaceEngine,
    hyps: list[Hypothesis],
    x_probe: torch.Tensor,
    e_probe: torch.Tensor,
    m_probe: torch.Tensor,
    y_ref: torch.Tensor,
    answer_text: str,
    qa_model: AnswerUpdateNet,
    vocab: dict[str, int],
    device: torch.device,
    max_len: int = 128,
) -> tuple[list[Hypothesis], str, int, bool]:
    """Classify Japanese answer purely neutrally & update explicit Version Space `hyps`."""
    ids, truncated = encode_qa_text(answer_text, vocab, max_len=max_len)
    if not ids:
        ids = [vocab["<pad>"]]
    t_ids = torch.tensor([ids], dtype=torch.long, device=device)
    logits = qa_model(t_ids)
    pred_cls = int(logits.argmax(dim=-1).item())

    if not hyps:
        return [], "CONTRADICTORY", pred_cls, truncated
    if pred_cls == ANS_UNCERTAIN:
        st = "CERTAIN" if len(hyps) == 1 else "AMBIGUOUS"
        return list(hyps), st, pred_cls, truncated

    x1 = x_probe.unsqueeze(0).to(vs_engine.dev)
    e1 = e_probe.unsqueeze(0).to(vs_engine.dev)
    m1 = m_probe.unsqueeze(0).to(vs_engine.dev).bool()
    yr = y_ref.unsqueeze(0).to(vs_engine.dev)
    outs = vs_engine.rollout_hypotheses(hyps, x1, e1, m1)  # (M, 1, N, 4)
    mms = ((outs[:, 0] != yr) & m1.unsqueeze(-1)).sum(dim=(-2, -1)).tolist()

    if pred_cls == ANS_AFFIRM:
        exact = [h for h, mm in zip(hyps, mms) if mm == 0]
        if exact:
            survivors = exact
        else:
            min_mm = min(mms)
            if min_mm <= 1:
                survivors = [h for h, mm in zip(hyps, mms) if mm == min_mm]
            else:
                return [], "CONTRADICTORY", pred_cls, truncated
    else:  # ANS_DENY
        survivors = [h for h, mm in zip(hyps, mms) if mm > 0]
        if not survivors:
            return [], "CONTRADICTORY", pred_cls, truncated

    st = "CERTAIN" if len(survivors) == 1 else "AMBIGUOUS"
    return survivors, st, pred_cls, truncated
