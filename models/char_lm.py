"""Character-level language model: the bottom (character) layer of ProtoMind's language input/output
(docs/designs/unified_protomind_plan.md v2.1 §4). Grown from scratch; no borrowed weights, no borrowed tokenizer.

Reads characters only and predicts the next character. Units (the layer above characters) are found later from this
model's own predictions (§4.2); nothing here knows about words, conjugation or negation.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

UNK = "\ufffd"
# Anonymous structural turn/document boundary markers (no speaker-role labels inside the LM)
TURN_A = "\ue000"
TURN_B = "\ue001"
DOC_SEP = "\ue002"
SPECIAL_TOKENS = [TURN_A, TURN_B, DOC_SEP]


class CharVocab:
    """Numbers the characters seen in the learning text (an index only; it carries no knowledge of the language)."""

    def __init__(self, chars: list[str]) -> None:
        self.itos = [UNK] + sorted(set(chars) - {UNK})
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))

    def __len__(self) -> int:
        return len(self.itos)


class CharLM(nn.Module):
    def __init__(self, n_vocab: int, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, ctx: int = 128,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ctx = ctx
        self.dropout = dropout
        self.emb = nn.Embedding(n_vocab, d_model)
        self.pos = nn.Embedding(ctx, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_vocab, bias=False)
        self.head.weight = self.emb.weight   # tied
        nn.init.normal_(self.emb.weight, std=0.02)
        self.register_buffer("mask", torch.triu(torch.full((ctx, ctx), float("-inf")), diagonal=1), persistent=False)

    def config(self) -> dict:
        return {"d_model": self.d_model, "n_layers": self.n_layers, "n_heads": self.n_heads,
                "ctx": self.ctx, "dropout": self.dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        h = self.emb(x) * math.sqrt(self.emb.embedding_dim) + self.pos(torch.arange(T, device=x.device))
        h = self.blocks(h, mask=self.mask[:T, :T], is_causal=True)
        return self.head(self.norm(h))

    def loss(self, x: torch.Tensor, loss_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self(x[:, :-1])
        tgt = x[:, 1:]
        if loss_mask is None:
            return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
        m = loss_mask[:, 1:].to(per_tok.dtype)
        return (per_tok * m).sum() / m.sum().clamp_min(1.0)

    @torch.no_grad()
    def entropies(self, ids: list[int], device: torch.device) -> list[float]:
        """H[i] = entropy (nats) of the prediction of character i from the characters before it; H[0] = nan.
        Long texts are read in windows that overlap by half the context, so every prediction sees >= ctx/2 characters
        (or the whole text before it)."""
        n = len(ids)
        out = [float("nan")] * n
        if n < 2:
            return out
        step = self.ctx // 2
        start = 0
        while True:
            seg = ids[start:start + self.ctx]
            x = torch.tensor(seg, device=device).unsqueeze(0)
            p = torch.log_softmax(self(x)[0].float(), -1)
            h = (-(p.exp() * p).sum(-1)).tolist()      # h[k] predicts seg[k+1]
            first = 1 if start == 0 else step
            for k in range(first, len(seg)):
                out[start + k] = h[k - 1]
            if start + self.ctx >= n:
                break
            start += step
        return out

    @torch.no_grad()
    def batch_entropies(self, id_lists: list[list[int]], device: torch.device, batch_size: int = 64) -> list[list[float]]:
        """Batched equivalent of `entropies()` matching within numerical precision across many sequences."""
        outputs = [[float("nan")] * len(ids) for ids in id_lists]
        windows: list[tuple[int, int, int, list[int]]] = []
        step = self.ctx // 2
        for seq_idx, ids in enumerate(id_lists):
            n = len(ids)
            if n < 2:
                continue
            start = 0
            while True:
                seg = ids[start:start + self.ctx]
                first = 1 if start == 0 else step
                windows.append((seq_idx, start, first, seg))
                if start + self.ctx >= n:
                    break
                start += step
        windows.sort(key=lambda w: len(w[3]))
        for b0 in range(0, len(windows), batch_size):
            batch = windows[b0:b0 + batch_size]
            max_len = max(len(w[3]) for w in batch)
            x = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            for bi, (_, _, _, seg) in enumerate(batch):
                x[bi, :len(seg)] = torch.tensor(seg, dtype=torch.long, device=device)
            p = torch.log_softmax(self(x).float(), -1)
            h_all = (-(p.exp() * p).sum(-1)).cpu()
            for bi, (seq_idx, start, first, seg) in enumerate(batch):
                row = h_all[bi].tolist()
                for k in range(first, len(seg)):
                    outputs[seq_idx][start + k] = row[k - 1]
        return outputs

    @torch.no_grad()
    def batch_span_logprobs(self, items: list[tuple[list[int], int, int]], device: torch.device,
                            batch_size: int = 64) -> list[float]:
        """Mean log-probability per character of `ids[span_start:span_end]` conditioned on preceding context."""
        scores = [float("-inf")] * len(items)
        prepared: list[tuple[int, list[int], int, int]] = []
        for idx, (ids, s0, s1) in enumerate(items):
            if len(ids) < 2 or s1 <= s0:
                continue
            offset = max(0, s1 - self.ctx)
            seg = ids[offset:s1]
            a = max(1, s0 - offset)
            b = s1 - offset
            if b <= a or len(seg) < 2:
                continue
            prepared.append((idx, seg, a, b))
        prepared.sort(key=lambda w: len(w[1]))
        for b0 in range(0, len(prepared), batch_size):
            batch = prepared[b0:b0 + batch_size]
            max_len = max(len(w[1]) for w in batch)
            x = torch.zeros((len(batch), max_len - 1), dtype=torch.long, device=device)
            for bi, (_, seg, _, _) in enumerate(batch):
                x[bi, :len(seg) - 1] = torch.tensor(seg[:-1], dtype=torch.long, device=device)
            lp = torch.log_softmax(self(x).float(), -1).cpu()
            for bi, (idx, seg, a, b) in enumerate(batch):
                total = 0.0
                for k in range(a, b):
                    total += float(lp[bi, k - 1, seg[k]])
                scores[idx] = total / float(b - a)
        return scores
