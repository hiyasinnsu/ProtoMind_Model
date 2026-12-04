"""Self-Supervised Next-Concept Latent Predictor (JEPA-style) over ProtoMindLM internal states.

Zero external embedding models (Principles #5): encodes sequences purely from our own
ProtoMindLM hidden states with an EMA target encoder and symmetric InfoNCE contrastive loss,
supporting Stage 1 concept representation alignment and Stage 3 multilingual alias discovery.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConceptEncoderHead(nn.Module):
    """Attention-pooled projection mapping `(B, T, D_lm) -> unit vector (B, D_jepa)`."""

    def __init__(self, d_model: int = 2048, d_jepa: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_jepa = int(d_jepa)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.att_q = nn.Linear(self.d_model, 1)
        self.proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_jepa),
            nn.GELU(),
            nn.Linear(self.d_jepa, self.d_jepa),
        )

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.in_norm(hidden.to(self.att_q.weight.dtype))
        att_logits = self.att_q(h).squeeze(-1)
        if attention_mask is not None:
            att_logits = att_logits.masked_fill(~attention_mask.bool(), torch.finfo(att_logits.dtype).min)
        att = torch.softmax(att_logits, dim=-1)
        pooled = torch.bmm(att.unsqueeze(1), h).squeeze(1)
        return F.normalize(self.proj(pooled), dim=-1, eps=1e-6)


class ConceptJEPA(nn.Module):
    """Joint-Embedding Predictive Architecture over ProtoMindLM concept sequences."""

    def __init__(self, d_model: int = 2048, d_jepa: int = 256) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_jepa = int(d_jepa)
        self.online_encoder = ConceptEncoderHead(d_model=self.d_model, d_jepa=self.d_jepa)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(self.d_jepa, self.d_jepa),
            nn.GELU(),
            nn.Linear(self.d_jepa, self.d_jepa),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def config(self) -> dict[str, int]:
        return {"d_model": self.d_model, "d_jepa": self.d_jepa}

    def encode_online(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.online_encoder(hidden, attention_mask=attention_mask)

    @torch.no_grad()
    def encode_target(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.target_encoder(hidden, attention_mask=attention_mask)

    def predict_next(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.predictor(z_ctx), dim=-1, eps=1e-6)

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.99) -> None:
        m = max(0.0, min(0.9999, float(momentum)))
        for p_on, p_tg in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(m).add_(p_on.data, alpha=1.0 - m)

    def jepa_loss(
        self,
        h_ctx: torch.Tensor,
        mask_ctx: torch.Tensor | None,
        h_nxt: torch.Tensor,
        mask_nxt: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Symmetric latent prediction + temperature-scaled in-batch InfoNCE loss."""
        z_ctx = self.encode_online(h_ctx, mask_ctx)
        z_pred = self.predict_next(z_ctx)
        with torch.no_grad():
            z_tgt = self.encode_target(h_nxt, mask_nxt)

        cos_align = (1.0 - (z_pred * z_tgt).sum(dim=-1)).mean()
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        logits = (z_pred @ z_tgt.T) * scale
        labels = torch.arange(logits.size(0), device=logits.device)
        if logits.size(0) >= 2:
            nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            top1 = float((logits.argmax(dim=-1) == labels).float().mean().item())
        else:
            nce = logits.new_zeros(())
            top1 = 1.0
        loss = 0.5 * cos_align + 0.5 * nce
        return loss, {
            "jepa_loss": float(loss.item()),
            "jepa_cos_align": float(cos_align.item()),
            "jepa_top1": top1,
        }

    def hard_negative_margin_loss(
        self,
        h_a: torch.Tensor,
        mask_a: torch.Tensor | None,
        h_b: torch.Tensor,
        mask_b: torch.Tensor | None,
        *,
        margin: float = 0.35,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Push mutually exclusive/contrastive concept pairs below cosine `margin`."""
        z_a = self.encode_online(h_a, mask_a)
        z_b = self.encode_online(h_b, mask_b)
        cos = (z_a * z_b).sum(dim=-1)
        viol = F.relu(cos - float(margin))
        loss = viol.mean()
        return loss, {
            "hn_loss": float(loss.item()),
            "hn_mean_cos": float(cos.mean().item()),
            "hn_viol_rate": float((cos > float(margin)).float().mean().item()),
        }

    def symmetric_contrastive_loss(
        self,
        h_a: torch.Tensor,
        mask_a: torch.Tensor | None,
        h_b: torch.Tensor,
        mask_b: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Symmetric in-batch InfoNCE + cosine alignment directly in `encode_online` space."""
        z_a = self.encode_online(h_a, mask_a)
        z_b = self.encode_online(h_b, mask_b)
        pos_cos = (z_a * z_b).sum(dim=-1)
        cos_align = (1.0 - pos_cos).mean()
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        logits = (z_a @ z_b.T) * scale
        labels = torch.arange(logits.size(0), device=logits.device)
        if logits.size(0) >= 2:
            nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            top1 = float((logits.argmax(dim=-1) == labels).float().mean().item())
        else:
            nce = logits.new_zeros(())
            top1 = 1.0
        loss = 0.5 * cos_align + 0.5 * nce
        return loss, {
            "sym_loss": float(loss.item()),
            "sym_pos_cos": float(pos_cos.mean().item()),
            "sym_top1": top1,
        }

    @torch.no_grad()
    def encode_surface(
        self,
        text: str,
        vocab: Any,
        lm: nn.Module,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute unit `d_jepa` latent from raw `text` via `lm.encode_hidden`."""
        ids = vocab.encode(text.strip()) if text.strip() else []
        if not ids:
            return torch.zeros(self.d_jepa, device=device, dtype=torch.float32)
        ctx_lim = int(getattr(lm, "ctx", 512))
        x = torch.tensor(ids[:ctx_lim], dtype=torch.long, device=device).unsqueeze(0)
        h = lm.encode_hidden(x)
        return self.encode_online(h).squeeze(0).float()

    @torch.no_grad()
    def cosine_similarity_texts(
        self,
        text_a: str,
        text_b: str,
        vocab: Any,
        lm: nn.Module,
        device: torch.device,
    ) -> float:
        va = self.encode_surface(text_a, vocab, lm, device)
        vb = self.encode_surface(text_b, vocab, lm, device)
        na, nb = float(va.norm().item()), float(vb.norm().item())
        if na <= 1e-6 or nb <= 1e-6:
            return 0.0
        return float(torch.dot(va, vb).item() / (na * nb))
