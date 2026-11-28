"""Generic Entity-Relation Attention and Spatial Transport blocks (zero Conv2d)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

EDGE_FEAT_DIM = 14


def build_grid_coords(grid_size: int = 5) -> torch.Tensor:
    """Return normalized 2D entity coordinates of shape (grid_size*grid_size, 2)."""
    denom = float(max(1, grid_size - 1))
    coords = []
    for r in range(grid_size):
        rn = (r / denom) * 2.0 - 1.0
        for c in range(grid_size):
            cn = (c / denom) * 2.0 - 1.0
            coords.append([rn, cn])
    return torch.tensor(coords, dtype=torch.float32)


def build_grid_edge_features(grid_size: int = 5) -> torch.Tensor:
    """
    Return pure Euclidean 2D pairwise edge features (N, N, 14) for a grid of size grid_size.
    For target entity i=(r_i, c_i) and source entity j=(r_j, c_j):
    [dr/d, dc/d, |dr|/d, |dc|/d, is_self, is_adj, same_row, same_col,
     (r_i+r_j-d)/d, (c_i+c_j-d)/d, is_sym_r, is_sym_c, sign(dr), sign(dc)]
    """
    denom = float(max(1, grid_size - 1))
    n = grid_size * grid_size
    edges = torch.zeros((n, n, EDGE_FEAT_DIM), dtype=torch.float32)
    for i in range(n):
        ri, ci = divmod(i, grid_size)
        for j in range(n):
            rj, cj = divmod(j, grid_size)
            dr = float(ri - rj)
            dc = float(ci - cj)
            adr = abs(dr)
            adc = abs(dc)
            is_self = 1.0 if i == j else 0.0
            is_adj = 1.0 if (adr + adc) == 1.0 else 0.0
            same_row = 1.0 if ri == rj else 0.0
            same_col = 1.0 if ci == cj else 0.0
            sym_r_dist = float(ri + rj - (grid_size - 1)) / denom
            sym_c_dist = float(ci + cj - (grid_size - 1)) / denom
            is_sym_r = 1.0 if (ri + rj == grid_size - 1 and ci == cj) else 0.0
            is_sym_c = 1.0 if (ci + cj == grid_size - 1 and ri == rj) else 0.0
            sgn_dr = 0.0 if dr == 0.0 else (1.0 if dr > 0.0 else -1.0)
            sgn_dc = 0.0 if dc == 0.0 else (1.0 if dc > 0.0 else -1.0)
            edges[i, j] = torch.tensor(
                [
                    dr / denom,
                    dc / denom,
                    adr / denom,
                    adc / denom,
                    is_self,
                    is_adj,
                    same_row,
                    same_col,
                    sym_r_dist,
                    sym_c_dist,
                    is_sym_r,
                    is_sym_c,
                    sgn_dr,
                    sgn_dc,
                ],
                dtype=torch.float32,
            )
    return edges


class RelationalAttentionBlock(nn.Module):
    """
    Entity-Relation Transformer block with bilinear edge-bias attention and optional FiLM/edge conditioning.
    Works for arbitrary entity count N and shared (N, N, D_e) or per-sample (B, N, N, D_e) edge features.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        edge_dim: int = EDGE_FEAT_DIM,
        edge_rank: int = 32,
        cond_dim: int | None = None,
        dropout: float = 0.0,
        use_edge_val: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.edge_rank = edge_rank
        self.cond_dim = cond_dim

        self.norm1 = nn.LayerNorm(d_model)
        self.to_qkv = nn.Linear(d_model, d_model * 3)
        self.to_out = nn.Linear(d_model, d_model)

        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, edge_rank),
            nn.GELU(),
            nn.Linear(edge_rank, edge_rank),
        )
        self.static_edge_head = nn.Linear(edge_rank, n_heads, bias=False)
        self.edge_val_proj = nn.Linear(n_heads * edge_rank, d_model) if use_edge_val else None

        if cond_dim is not None:
            self.film = nn.Sequential(
                nn.Linear(cond_dim, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model * 2),
            )
            self.hyp_to_edge = nn.Linear(cond_dim, n_heads * edge_rank)
        else:
            self.film = None
            self.hyp_to_edge = None

        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_feats: torch.Tensor,
        cond: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: (N_b, N, D)
        edge_feats: (N, N, edge_dim) or (N_b, N, N, edge_dim)
        cond: optional (N_b, cond_dim) when cond_dim is not None
        """
        N_b, N, D = x.shape
        h_in = self.norm1(x)
        if self.cond_dim is not None:
            if cond is None:
                raise ValueError("cond must be provided when cond_dim is configured")
            scale, shift = self.film(cond).chunk(2, dim=-1)
            h_in = h_in * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        qkv = self.to_qkv(h_in).reshape(N_b, N, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (N_b, H, N, d_head)

        e_feat = self.edge_enc(edge_feats)
        if e_feat.ndim == 3:
            static_b = self.static_edge_head(e_feat).permute(2, 0, 1).unsqueeze(0)  # (1, H, N, N)
        elif e_feat.ndim == 4:
            static_b = self.static_edge_head(e_feat).permute(0, 3, 1, 2)  # (N_b, H, N, N)
        else:
            raise ValueError(f"Unsupported edge_feats ndim: {e_feat.ndim}")

        if self.cond_dim is not None:
            w_edge = self.hyp_to_edge(cond).reshape(N_b, self.n_heads, self.edge_rank)
            if e_feat.ndim == 3:
                dyn_b = torch.einsum("ijr,nhr->nhij", e_feat, w_edge)
            else:
                dyn_b = torch.einsum("nijr,nhr->nhij", e_feat, w_edge)
            edge_bias = static_b + dyn_b * (self.edge_rank ** -0.5)
        else:
            edge_bias = static_b

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + edge_bias
        if node_mask is not None:
            key_invalid = ~node_mask.bool().unsqueeze(1).unsqueeze(2)
            eye = torch.eye(N, device=attn_logits.device, dtype=torch.bool).view(1, 1, N, N)
            attn_logits = attn_logits.masked_fill(key_invalid & (~eye), -1e9)
        attn = F.softmax(attn_logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(N_b, N, D)
        if self.edge_val_proj is not None:
            if e_feat.ndim == 3:
                e_out = torch.einsum("nhij,ijr->nhir", attn, e_feat)
            else:
                e_out = torch.einsum("nhij,nijr->nhir", attn, e_feat)
            e_out = e_out.transpose(1, 2).reshape(N_b, N, self.n_heads * self.edge_rank)
            x = x + self.drop(self.to_out(out) + self.edge_val_proj(e_out))
        else:
            x = x + self.drop(self.to_out(out))
        x = x + self.drop(self.ffn(self.norm2(x)))
        if node_mask is not None:
            x = x * node_mask.bool().unsqueeze(-1).to(x.dtype)
        return x


class RelationalGridEncoder(nn.Module):
    """Encode a 5x5x3 grid into 25 entity tokens using coordinate projection + RelationalAttentionBlock."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        edge_rank: int = 32,
        grid_size: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.grid_size = grid_size
        self.color_emb = nn.Embedding(7, d_model)
        self.shape_emb = nn.Embedding(5, d_model)
        self.size_emb = nn.Embedding(3, d_model)
        self.coord_proj = nn.Linear(2, d_model)

        self.register_buffer("coords", build_grid_coords(grid_size))
        self.register_buffer("edge_feats", build_grid_edge_features(grid_size))

        self.rel_block = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_model * 2,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=None,
            dropout=dropout,
            use_edge_val=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def raw_content_embed(self, grid: torch.Tensor) -> torch.Tensor:
        """grid: (..., H, W, 3) -> (..., N, d_model) coordinate-free attribute sum."""
        lead_shape = grid.shape[:-3]
        n = self.coords.shape[0]
        flat = grid.reshape(-1, n, 3).long()
        emb = (
            self.color_emb(flat[..., 0])
            + self.shape_emb(flat[..., 1])
            + self.size_emb(flat[..., 2])
        )
        return emb.reshape(*lead_shape, n, self.d_model)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        """grid: (..., 5, 5, 3) integer tensor -> (..., 25, d_model)."""
        lead_shape = grid.shape[:-3]
        n = self.coords.shape[0]
        raw = self.raw_content_embed(grid).reshape(-1, n, self.d_model)
        tok = raw + self.coord_proj(self.coords).unsqueeze(0)
        out = self.norm(self.rel_block(tok, self.edge_feats))
        return out.reshape(*lead_shape, n, self.d_model)


class RelationalPairDiffEncoder(nn.Module):
    """Encode (X_i, Y_i) example pairs using pairwise difference flags and 2-layer Edge-Val RelationalAttention."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        edge_rank: int = 32,
        grid_size: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.register_buffer("edge_feats", build_grid_edge_features(grid_size))
        self.proj = nn.Linear(d_model * 3 + 3, d_model)
        self.rel_block1 = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_model * 2,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=None,
            dropout=dropout,
            use_edge_val=True,
        )
        self.rel_block2 = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_model * 2,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=None,
            dropout=dropout,
            use_edge_val=True,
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
        ex_feats, ey_feats: (B, K, N, D)
        ex_grid, ey_grid: (B, K, H, W, 3)
        Returns: (B, K, N, D)
        """
        B, K, N, D = ex_feats.shape
        changed = (ex_grid != ey_grid).any(dim=-1).reshape(B, K, N, 1).to(ex_feats.dtype)
        appeared = ((ex_grid[..., 0] == 0) & (ey_grid[..., 0] > 0)).reshape(B, K, N, 1).to(ex_feats.dtype)
        disappeared = ((ex_grid[..., 0] > 0) & (ey_grid[..., 0] == 0)).reshape(B, K, N, 1).to(ex_feats.dtype)

        cat = torch.cat([ex_feats, ey_feats, ey_feats - ex_feats, changed, appeared, disappeared], dim=-1)
        base = self.proj(cat).reshape(B * K, N, D)
        h = self.rel_block1(base, self.edge_feats)
        rel_out = self.rel_block2(h, self.edge_feats).reshape(B, K, N, D)
        return self.norm(rel_out)


class TransportEditHead(nn.Module):
    """
    Spatially equivariant feature-space transport + unconstrained linear logit heads.
    """

    def __init__(
        self,
        d_model: int = 128,
        cond_dim: int = 64,
        edge_dim: int = EDGE_FEAT_DIM,
        edge_rank: int = 32,
        trans_dim: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.trans_dim = trans_dim
        self.edge_rank = edge_rank

        self.trans_q = nn.Linear(d_model, trans_dim)
        self.trans_k = nn.Linear(d_model, trans_dim)
        self.trans_edge_enc = nn.Sequential(
            nn.Linear(edge_dim, edge_rank),
            nn.GELU(),
            nn.Linear(edge_rank, edge_rank),
        )
        self.trans_static = nn.Linear(edge_rank, 1, bias=False)
        self.trans_hyp = nn.Linear(cond_dim, edge_rank)

        self.trans_feat_proj = nn.Linear(d_model, d_model)
        self.edit_norm = nn.LayerNorm(d_model)

        self.head_c = nn.Linear(d_model, 7)
        self.head_s = nn.Linear(d_model, 5)
        self.head_z = nn.Linear(d_model, 3)

    def forward(
        self,
        z_out: torch.Tensor,
        raw_content: torch.Tensor,
        edge_feats: torch.Tensor,
        cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        z_out: (N_b, N, D)
        raw_content: (N_b, N, D)
        edge_feats: (N, N, edge_dim) or (N_b, N, N, edge_dim)
        cond: (N_b, cond_dim)
        Returns: (logits_c [N_b, N, 7], logits_s [N_b, N, 5], logits_z [N_b, N, 3])
        """
        q_t = self.trans_q(z_out)
        k_t = self.trans_k(z_out)
        e_t = self.trans_edge_enc(edge_feats)
        w_t = self.trans_hyp(cond)

        if e_t.ndim == 3:
            static_b = self.trans_static(e_t).squeeze(-1).unsqueeze(0)  # (1, N, N)
            dyn_b = torch.einsum("ijr,nr->nij", e_t, w_t)
        elif e_t.ndim == 4:
            static_b = self.trans_static(e_t).squeeze(-1)  # (N_b, N, N)
            dyn_b = torch.einsum("nijr,nr->nij", e_t, w_t)
        else:
            raise ValueError(f"Unsupported edge_feats ndim: {e_t.ndim}")

        t_logits = (
            torch.bmm(q_t, k_t.transpose(1, 2)) * (self.trans_dim ** -0.5)
            + dyn_b * (self.edge_rank ** -0.5)
            + static_b
        )
        t_attn = F.softmax(t_logits, dim=-1)  # (N_b, N, N)

        trans_feat = torch.bmm(t_attn, raw_content)
        out_feat = self.edit_norm(z_out + self.trans_feat_proj(trans_feat))

        return self.head_c(out_feat), self.head_s(out_feat), self.head_z(out_feat)
