"""Common perception encoders, losses, and grid utilities shared by ProtoMind and Baseline."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GridEncoder(nn.Module):
    """Encode a 5x5x3 grid into 25 spatial tokens of dimension d_model."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.color_emb = nn.Embedding(7, d_model)
        self.shape_emb = nn.Embedding(5, d_model)
        self.size_emb = nn.Embedding(3, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 25, d_model) * 0.02)

        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """grid: (..., 5, 5, 3) integer tensor -> (..., 25, d_model)."""
        lead_shape = grid.shape[:-3]
        flat = grid.reshape(-1, 5, 5, 3).long()
        B = flat.shape[0]
        emb = (
            self.color_emb(flat[..., 0])
            + self.shape_emb(flat[..., 1])
            + self.size_emb(flat[..., 2])
        )  # (B, 5, 5, D)
        emb_seq = emb.reshape(B, 25, self.d_model) + self.pos_emb
        feat_map = emb_seq.reshape(B, 5, 5, self.d_model).permute(0, 3, 1, 2)  # (B, D, 5, 5)
        conv_out = self.conv(feat_map).permute(0, 2, 3, 1).reshape(B, 25, self.d_model)
        out = self.norm(emb_seq + conv_out)
        return out.reshape(*lead_shape, 25, self.d_model)


class PairDiffEncoder(nn.Module):
    """Encode (X_i, Y_i) example pairs using spatial embeddings, difference, and changed flag."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(d_model * 3 + 1, d_model)
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ex_feats: torch.Tensor,
        ey_feats: torch.Tensor,
        ex_grid: torch.Tensor,
        ey_grid: torch.Tensor,
    ) -> torch.Tensor:
        """
        ex_feats, ey_feats: (B, K, 25, D)
        ex_grid, ey_grid: (B, K, 5, 5, 3)
        Returns: (B, K, 25, D)
        """
        B, K, _, D = ex_feats.shape
        changed = (ex_grid != ey_grid).any(dim=-1).reshape(B, K, 25, 1).to(ex_feats.dtype)
        cat = torch.cat([ex_feats, ey_feats, ey_feats - ex_feats, changed], dim=-1)
        base = self.proj(cat)
        h = base.reshape(B * K, 5, 5, D).permute(0, 3, 1, 2)
        h_conv = self.conv(h).permute(0, 2, 3, 1).reshape(B, K, 25, D)
        return self.norm(base + h_conv)


def grid_ce_loss(
    logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    target_grid: torch.Tensor,
    input_grid: torch.Tensor | None = None,
    change_weight: float = 8.0,
    unchg_obj_weight: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Cross-entropy loss over (color, shape, size) per cell.
    logits: (logits_c [..., 25, 7], logits_s [..., 25, 5], logits_z [..., 25, 3])
    target_grid: (..., 5, 5, 3)
    """
    lc, ls, lz = logits
    lead_shape = lc.shape[:-2]
    target_flat = target_grid.reshape(*lead_shape, 25, 3).long()

    ce_c = F.cross_entropy(lc.reshape(-1, 7), target_flat[..., 0].reshape(-1), reduction="none").reshape(*lead_shape, 25)
    ce_s = F.cross_entropy(ls.reshape(-1, 5), target_flat[..., 1].reshape(-1), reduction="none").reshape(*lead_shape, 25)
    ce_z = F.cross_entropy(lz.reshape(-1, 3), target_flat[..., 2].reshape(-1), reduction="none").reshape(*lead_shape, 25)
    cell_loss = ce_c + ce_s + ce_z  # (..., 25)

    if input_grid is not None and (change_weight != 1.0 or unchg_obj_weight != 1.0):
        in_flat = input_grid.reshape(*lead_shape, 25, 3).long()
        changed = (target_flat != in_flat).any(dim=-1)
        if unchg_obj_weight != 1.0:
            non_empty_unchg = (~changed) & (in_flat[..., 0] > 0)
            weights = torch.where(
                changed,
                float(change_weight),
                torch.where(non_empty_unchg, float(unchg_obj_weight), 1.0),
            )
        else:
            weights = torch.where(changed, float(change_weight), 1.0)
        per_grid = (cell_loss * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)
    else:
        per_grid = cell_loss.mean(dim=-1)

    if reduction == "none":
        return per_grid
    if reduction == "mean":
        return per_grid.mean()
    if reduction == "sum":
        return per_grid.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")


def predict_grid_from_logits(
    logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Decode argmax (..., 5, 5, 3) uint8/long tensor from (lc, ls, lz)."""
    lc, ls, lz = logits
    lead_shape = lc.shape[:-2]
    c = lc.argmax(dim=-1)
    s = ls.argmax(dim=-1)
    z = lz.argmax(dim=-1)
    return torch.stack([c, s, z], dim=-1).reshape(*lead_shape, 5, 5, 3)


def grid_entropy(logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Mean per-cell predictive entropy summed across (color, shape, size) -> (...)."""
    lc, ls, lz = logits
    ent = 0.0
    for lg in (lc, ls, lz):
        p = F.softmax(lg, dim=-1)
        log_p = F.log_softmax(lg, dim=-1)
        ent = ent - (p * log_p).sum(dim=-1)
    return ent.mean(dim=-1)
