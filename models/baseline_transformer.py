"""Standard single-pass Transformer baseline matched in parameter count to ProtoMindV1."""
from __future__ import annotations

import torch
from torch import nn

from .common import GridEncoder, PairDiffEncoder, grid_entropy


class BaselineTransformer(nn.Module):
    """Standard Transformer processing flattened [CLS, example pairs, query] in one pass."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 8,
        d_ff: int = 384,
        dropout: float = 0.0,
        max_examples: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.grid_encoder = GridEncoder(d_model=d_model)
        self.pair_encoder = PairDiffEncoder(d_model=d_model)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        # type_emb: 0=CLS, 1=example, 2=query
        self.type_emb = nn.Embedding(3, d_model)
        # example index embedding (up to max_examples + 1)
        self.ex_idx_emb = nn.Embedding(max_examples + 1, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        self.head_c = nn.Linear(d_model, 7)
        self.head_s = nn.Linear(d_model, 5)
        self.head_z = nn.Linear(d_model, 3)

        self.meta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def forward(
        self,
        examples_x: torch.Tensor,
        examples_y: torch.Tensor,
        query_x: torch.Tensor,
        example_mask: torch.Tensor | None = None,
        steps: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        examples_x, examples_y: (B, K, 5, 5, 3)
        query_x: (B, 5, 5, 3)
        example_mask: optional (B, K) bool where True = valid example
        """
        del steps  # Single-pass baseline ignores recursive step count
        B, K = examples_x.shape[:2]
        device = examples_x.device

        ex_feats = self.grid_encoder(examples_x)  # (B, K, 25, D)
        ey_feats = self.grid_encoder(examples_y)  # (B, K, 25, D)
        pair_feats = self.pair_encoder(ex_feats, ey_feats, examples_x, examples_y)  # (B, K, 25, D)

        ex_idx = torch.arange(K, device=device).view(1, K, 1).expand(B, K, 25)
        pair_tokens = (
            pair_feats
            + self.type_emb(torch.ones((B, K, 25), dtype=torch.long, device=device))
            + self.ex_idx_emb(ex_idx)
        ).reshape(B, K * 25, self.d_model)

        q_feats = self.grid_encoder(query_x)  # (B, 25, D)
        q_tokens = q_feats + self.type_emb(torch.full((B, 25), 2, dtype=torch.long, device=device))

        cls_tok = self.cls_token.expand(B, -1, -1) + self.type_emb(
            torch.zeros((B, 1), dtype=torch.long, device=device)
        )

        tokens = torch.cat([cls_tok, pair_tokens, q_tokens], dim=1)  # (B, 1 + K*25 + 25, D)

        key_padding_mask = None
        if example_mask is not None:
            ex_pad = (~example_mask.bool()).unsqueeze(-1).expand(B, K, 25).reshape(B, K * 25)
            cls_pad = torch.zeros((B, 1), dtype=torch.bool, device=device)
            q_pad = torch.zeros((B, 25), dtype=torch.bool, device=device)
            key_padding_mask = torch.cat([cls_pad, ex_pad, q_pad], dim=1)

        out = self.encoder(tokens, src_key_padding_mask=key_padding_mask)
        cls_out = out[:, 0]
        q_out = out[:, -25:]

        logits = (self.head_c(q_out), self.head_s(q_out), self.head_z(q_out))

        meta_logits = self.meta_head(cls_out)
        ent = grid_entropy(logits)
        meta_probs = torch.softmax(meta_logits, dim=-1)
        ood_prob_score = 1.0 - meta_probs[:, 0]

        return {
            "logits": logits,
            "meta_logits": meta_logits,
            "raw_ood_score": ent,
            "ood_prob_score": ood_prob_score,
        }

    @torch.no_grad()
    def score_candidates(
        self,
        examples_x: torch.Tensor,
        examples_y: torch.Tensor,
        cand_x: torch.Tensor,
        example_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score each candidate board (B, M, 5, 5, 3) by predictive entropy when queried."""
        M = cand_x.shape[1]
        scores = []
        for m in range(M):
            out = self.forward(examples_x, examples_y, cand_x[:, m], example_mask=example_mask)
            scores.append(out["raw_ood_score"])
        return torch.stack(scores, dim=1)  # (B, M)
