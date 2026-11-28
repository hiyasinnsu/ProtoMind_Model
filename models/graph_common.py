"""Shared pure-relational graph encoders and losses for Phase 2 (`ConceptWorld`).

Zero `Conv2d` / zero spatial positional embeddings: permutation-equivariant
over arbitrary active entities `N <= MAX_ENTITIES = 8` via `node_mask`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.concept_world import ATTR_CARD, MAX_ENTITIES, NUM_ATTRS, NUM_EDGE_TYPES
from models.relational import RelationalAttentionBlock

GRAPH_EDGE_DIM = 2 * NUM_EDGE_TYPES + 1


def embed_graph_edges(edges: torch.Tensor) -> torch.Tensor:
    """Convert directed edge matrix `(..., N, N)` into `[out_oh, in_oh, self_eye]` of dim 15."""
    clean = edges.long().clamp(0, NUM_EDGE_TYPES - 1)
    out_oh = F.one_hot(clean, num_classes=NUM_EDGE_TYPES).float()
    in_oh = F.one_hot(clean.transpose(-2, -1), num_classes=NUM_EDGE_TYPES).float()
    N = edges.shape[-1]
    eye = torch.eye(N, device=edges.device, dtype=torch.float32)
    while eye.ndim < edges.ndim:
        eye = eye.unsqueeze(0)
    eye = eye.expand_as(clean).unsqueeze(-1)
    return torch.cat([out_oh, in_oh, eye], dim=-1)


def masked_mean_pool(x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool node embeddings `(B, N, D)` over valid entities `node_mask (B, N)`."""
    m = node_mask.bool().unsqueeze(-1).to(x.dtype)
    denom = m.sum(dim=1).clamp(min=1.0)
    return (x * m).sum(dim=1) / denom


N_DEG_FEATS = 4 * (NUM_EDGE_TYPES - 1)  # 16


def typed_degree_counts(edges: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Per-node, per-edge-type in/out degree counts `(.., N, 8)` among active nodes (self-loops excluded)."""
    m = node_mask.bool().float()
    e = edges.long().clamp(0, NUM_EDGE_TYPES - 1)
    N = e.shape[-1]
    eye = torch.eye(N, device=e.device, dtype=torch.bool)
    pres = ((e > 0) & ~eye).float() * m.unsqueeze(-1) * m.unsqueeze(-2)
    po = pres.unsqueeze(-1) * F.one_hot(e, NUM_EDGE_TYPES).float()[..., 1:]
    return torch.cat([po.sum(-3), po.sum(-2)], -1)


class TypedDegreeEmbedding(nn.Module):
    """Gate #13: learnable lookup table per (edge type, direction) indexed by the clamped degree count
    (Graphormer-style centrality encoding, typed). Output `(.., N, 16)` = 8 tables x 2 dims. No hand-given threshold:
    whether count 0 vs >=1 (or any other split) matters must be LEARNED from data."""

    def __init__(self, max_count: int = MAX_ENTITIES, dim: int = 2, init_std: float = 0.5) -> None:
        super().__init__()
        self.max_count = max_count
        self.table = nn.Parameter(torch.randn(2 * (NUM_EDGE_TYPES - 1), max_count, dim) * init_std)

    def forward(self, edges: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        cnt = typed_degree_counts(edges, node_mask).long().clamp(0, self.max_count - 1)  # (.., N, 8)
        j = torch.arange(cnt.shape[-1], device=cnt.device).expand_as(cnt)
        emb = self.table[j, cnt]                                                          # (.., N, 8, dim)
        return emb.reshape(*cnt.shape[:-1], -1) * node_mask.bool().unsqueeze(-1).to(emb.dtype)


def edge_degree_feats(edges: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Per-node, per-edge-type in/out degree statistics `(.., N, 16)`: [±1 presence (8), log1p(count) - 0.5 (8)].

    Computed only from the observed edge matrix among active nodes (never from outputs / labels). CAVEAT (verified
    2026-11-21): the presence bits "has >= 1 in/out edge of type k" coincide with 8 of the 20 ConceptWorld condition
    predicates (in_edge=k / out_edge=k), so this is a strong, task-aligned hand-given feature; an ablation keeping only
    the log1p counts did NOT reproduce the Gate #12 gain (edge-family acc stayed at 0.10-0.16, same as g10).
    """
    m = node_mask.bool().float()
    e = edges.long().clamp(0, NUM_EDGE_TYPES - 1)
    N = e.shape[-1]
    eye = torch.eye(N, device=e.device, dtype=torch.bool)
    pres = ((e > 0) & ~eye).float() * m.unsqueeze(-1) * m.unsqueeze(-2)
    po = pres.unsqueeze(-1) * F.one_hot(e, NUM_EDGE_TYPES).float()[..., 1:]
    cnt = torch.cat([po.sum(-3), po.sum(-2)], -1)  # in-degree at v | out-degree at v, per type
    f = torch.cat([(cnt > 0).float() * 2 - 1, torch.log1p(cnt) - 0.5], -1)
    return f * m.unsqueeze(-1)


def reserve_degree_channel(h: torch.Tensor, edges: torch.Tensor, node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate #12: overwrite the LAST 16 dims of node tokens with `edge_degree_feats` (an unmixed channel that the
    attention blocks cannot erode; no parameters). Returns `(tokens, mean-pooled summary)`."""
    h = torch.cat([h[..., :-N_DEG_FEATS], edge_degree_feats(edges, node_mask).to(h.dtype)], -1)
    return h, masked_mean_pool(h, node_mask)



class EdgeTypeReconHead(nn.Module):
    """Gate #14: self-supervised edge-type reconstruction from node tokens (graph-autoencoder style auxiliary loss).

    For every ordered pair (u, v) of distinct active nodes, predict the observed edge type of u->v (0 = none) with a
    low-rank per-type bilinear score <W_s^k h_u, W_d^k h_v>. Uses only the INPUT edge matrix (no outputs, no rule
    labels). Applied identically to both models (ProtoMindV2: world-model phi; Baseline: query encoder).
    """

    def __init__(self, d_model: int = 128, rank: int = 16, node_recon: bool = False, node_weight: float = 0.5) -> None:
        super().__init__()
        self.rank = rank
        self.src = nn.Linear(d_model, NUM_EDGE_TYPES * rank)
        self.dst = nn.Linear(d_model, NUM_EDGE_TYPES * rank)
        # Gate #15 (opt-in): also reconstruct each node's own attributes (full input-graph autoencoding), so that the
        # edge objective does not crowd out the node-attribute information (probe on g14 s42: kind cond-mask 0.135).
        self.node_weight = node_weight
        self.node = nn.Linear(d_model, NUM_ATTRS * ATTR_CARD) if node_recon else None

    def forward(self, h: torch.Tensor, edges: torch.Tensor, node_mask: torch.Tensor, nodes: torch.Tensor | None = None) -> torch.Tensor:
        B, N, _ = h.shape
        s = self.src(h).view(B, N, NUM_EDGE_TYPES, self.rank)
        d = self.dst(h).view(B, N, NUM_EDGE_TYPES, self.rank)
        logit = torch.einsum("bukr,bvkr->buvk", s, d) / self.rank ** 0.5
        m = node_mask.bool()
        pair = m.unsqueeze(-1) & m.unsqueeze(-2) & ~torch.eye(N, dtype=torch.bool, device=h.device)
        loss = F.cross_entropy(logit[pair], edges.long().clamp(0, NUM_EDGE_TYPES - 1)[pair])
        if self.node is not None and nodes is not None:
            nl = self.node(h).view(B, N, NUM_ATTRS, ATTR_CARD)[m]
            loss = loss + self.node_weight * F.cross_entropy(
                nl.reshape(-1, ATTR_CARD), nodes.long().clamp(0, ATTR_CARD - 1)[m].reshape(-1))
        return loss

class NodeAttrEmbedder(nn.Module):
    """Embed discrete `(..., N, 4)` attributes or soft probs `(..., N, 4, 6)` into `(..., N, D)`."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        if d_model % NUM_ATTRS != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by NUM_ATTRS ({NUM_ATTRS})")
        self.d_attr = d_model // NUM_ATTRS
        self.tables = nn.Parameter(torch.randn(NUM_ATTRS, ATTR_CARD, self.d_attr) * 0.02)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def embed_discrete(self, nodes: torch.Tensor) -> torch.Tensor:
        """nodes: `(..., N, 4)` int64 -> `(..., N, D)` before proj."""
        idx = nodes.long().clamp(0, ATTR_CARD - 1)
        # Gather per-attribute embeddings cleanly
        parts = [self.tables[a][idx[..., a]] for a in range(NUM_ATTRS)]
        return torch.cat(parts, dim=-1)

    def embed_probs(self, probs: torch.Tensor) -> torch.Tensor:
        """probs: `(..., N, 4, 6)` float -> `(..., N, D)` before proj."""
        # probs: ...nac, tables: acd -> ...nad -> flatten a*d
        emb = torch.einsum("...nac,acd->...nad", probs, self.tables)
        return emb.reshape(*probs.shape[:-2], NUM_ATTRS * self.d_attr)

    def forward(self, nodes_or_probs: torch.Tensor, node_mask: torch.Tensor | None = None) -> torch.Tensor:
        if nodes_or_probs.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            raw = self.embed_discrete(nodes_or_probs)
        else:
            raw = self.embed_probs(nodes_or_probs)
        out = self.norm(self.proj(raw))
        if node_mask is not None:
            out = out * node_mask.bool().unsqueeze(-1).to(out.dtype)
        return out


class EdgeSumAggregation(nn.Module):
    """GIN-style SUM neighbour aggregation (Gate #10, opt-in).

    Attention pools neighbours by a softmax-weighted MEAN, which cannot express "has >= 1 incoming edge of
    type e" or neighbour counts. Here each directed edge u->v carries a message MLP([h_u, onehot(type)]),
    summed separately over incoming and outgoing edges, then added residually: h_v += LN(W [in_v, out_v]).
    Generic GNN component; uses only the observed edge matrix (no rule knowledge).
    """

    def __init__(self, d_model: int = 128, deg_feat: bool = False) -> None:
        super().__init__()
        self.msg_in = nn.Sequential(nn.Linear(d_model + NUM_EDGE_TYPES, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.msg_out = nn.Sequential(nn.Linear(d_model + NUM_EDGE_TYPES, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # Gate #11 (opt-in, sum_agg="deg"): per-edge-type in/out degree features [cnt>0, log1p(cnt)] (R-GCN-style
        # relational degree; generic structural statistic of the observed edge matrix, no rule knowledge).
        self.n_deg = 4 * (NUM_EDGE_TYPES - 1) if deg_feat else 0
        self.mix = nn.Linear(2 * d_model + self.n_deg, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, edges: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        N = h.shape[-2]
        m = node_mask.bool().to(h.dtype)
        e = edges.long().clamp(0, NUM_EDGE_TYPES - 1)
        eye = torch.eye(N, device=h.device, dtype=torch.bool)
        present = ((e > 0) & ~eye).to(h.dtype) * m.unsqueeze(-1) * m.unsqueeze(-2)  # [.., u, v] for edge u->v
        oh = F.one_hot(e, NUM_EDGE_TYPES).to(h.dtype)                                 # (.., u, v, E)
        hu = h.unsqueeze(-2).expand(*h.shape[:-2], N, N, h.shape[-1])                  # h_u at [u, v]
        hv = h.unsqueeze(-3).expand(*h.shape[:-2], N, N, h.shape[-1])                  # h_v at [u, v]
        in_v = (self.msg_in(torch.cat([hu, oh], -1)) * present.unsqueeze(-1)).sum(dim=-3)
        out_u = (self.msg_out(torch.cat([hv, oh], -1)) * present.unsqueeze(-1)).sum(dim=-2)
        parts = [in_v, out_u]
        if self.n_deg:
            po = present.unsqueeze(-1) * oh[..., 1:]                     # (.., u, v, E-1) typed present edges
            cnt = torch.cat([po.sum(dim=-3), po.sum(dim=-2)], -1)        # in-degree at v | out-degree at u, per type
            parts += [(cnt > 0).to(h.dtype), torch.log1p(cnt)]
        upd = self.norm(self.mix(torch.cat(parts, -1)))
        return (h + upd) * m.unsqueeze(-1)


class GraphEncoder(nn.Module):
    """Permutation-equivariant graph encoder using masked `RelationalAttentionBlock`."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 3,
        edge_rank: int = 32,
        dropout: float = 0.0,
        use_edge_val: bool = True,
        sum_agg: bool | str = False,
    ) -> None:
        super().__init__()
        self.embed = NodeAttrEmbedder(d_model)
        self.sum_agg = EdgeSumAggregation(d_model, deg_feat=(sum_agg in ("deg", "deg_post"))) if sum_agg else None
        self.agg_post = sum_agg == "deg_post"  # Gate #11b: apply AFTER the attention blocks (probe: blocks erode it)
        self.deg_reserve = sum_agg == "res"  # Gate #12: plain sum_agg + reserved unmixed degree channel at the output
        self.deg_emb = TypedDegreeEmbedding() if sum_agg == "remb" else None  # Gate #13: learned typed degree channel
        self.blocks = nn.ModuleList([
            RelationalAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                edge_dim=GRAPH_EDGE_DIM,
                edge_rank=edge_rank,
                cond_dim=None,
                dropout=dropout,
                use_edge_val=use_edge_val,
            )
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(node_tokens (B, N, D), global_pool (B, D))`."""
        e_feats = embed_graph_edges(edges)
        h = self.embed(nodes, node_mask=node_mask)
        if self.sum_agg is not None and not self.agg_post:
            h = self.sum_agg(h, edges, node_mask)
        for blk in self.blocks:
            h = blk(h, e_feats, cond=None, node_mask=node_mask)
        if self.sum_agg is not None and self.agg_post:
            h = self.sum_agg(h, edges, node_mask)
        h = self.out_norm(h) * node_mask.bool().unsqueeze(-1).to(h.dtype)
        if self.deg_reserve:
            return reserve_degree_channel(h, edges, node_mask)
        if self.deg_emb is not None:
            h = torch.cat([h[..., :-N_DEG_FEATS], self.deg_emb(edges, node_mask).to(h.dtype)], -1)
        glob = masked_mean_pool(h, node_mask)
        return h, glob


class GraphPairDiffEncoder(nn.Module):
    """Encode input->output graph transition `(x, y, edges, node_mask)` -> `(tokens, summary)`."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_layers: int = 3,
        edge_rank: int = 32,
        dropout: float = 0.0,
        use_edge_val: bool = True,
        sum_agg: bool | str = False,
    ) -> None:
        super().__init__()
        self.embed = NodeAttrEmbedder(d_model)
        self.sum_agg = EdgeSumAggregation(d_model, deg_feat=(sum_agg in ("deg", "deg_post"))) if sum_agg else None
        self.agg_post = sum_agg == "deg_post"  # Gate #11b: apply AFTER the attention blocks (probe: blocks erode it)
        self.deg_reserve = sum_agg == "res"  # Gate #12: plain sum_agg + reserved unmixed degree channel at the output
        self.deg_emb = TypedDegreeEmbedding() if sum_agg == "remb" else None  # Gate #13: learned typed degree channel
        self.fuse = nn.Sequential(
            nn.Linear(3 * d_model + NUM_ATTRS, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.blocks = nn.ModuleList([
            RelationalAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                edge_dim=GRAPH_EDGE_DIM,
                edge_rank=edge_rank,
                cond_dim=None,
                dropout=dropout,
                use_edge_val=use_edge_val,
            )
            for _ in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        edges: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts leading `(B, ...)` dims; returns `(tokens (B, N, D), summary (B, D))`."""
        hx = self.embed.embed_discrete(x)
        if y.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            hy = self.embed.embed_discrete(y)
            diff_ind = (x.long() != y.long()).float()
        else:
            hy = self.embed.embed_probs(y)
            x_oh = F.one_hot(x.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
            diff_ind = 0.5 * torch.abs(y - x_oh).sum(dim=-1)

        cat = torch.cat([hx, hy, hy - hx, diff_ind], dim=-1)
        h = self.fuse(cat) * node_mask.bool().unsqueeze(-1).to(hx.dtype)
        if self.sum_agg is not None and not self.agg_post:
            h = self.sum_agg(h, edges, node_mask)
        e_feats = embed_graph_edges(edges)
        for blk in self.blocks:
            h = blk(h, e_feats, cond=None, node_mask=node_mask)
        if self.sum_agg is not None and self.agg_post:
            h = self.sum_agg(h, edges, node_mask)
        h = self.out_norm(h) * node_mask.bool().unsqueeze(-1).to(h.dtype)
        if self.deg_reserve:
            return reserve_degree_channel(h, edges, node_mask)
        if self.deg_emb is not None:
            h = torch.cat([h[..., :-N_DEG_FEATS], self.deg_emb(edges, node_mask).to(h.dtype)], -1)
        glob = masked_mean_pool(h, node_mask)
        return h, glob


def graph_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    query_x: torch.Tensor,
    node_mask: torch.Tensor,
    change_weight: float = 2.0,
    unchg_weight: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Weighted cross-entropy over active entity attributes `(..., N, 4)`."""
    ce = F.cross_entropy(logits.reshape(-1, ATTR_CARD), target.reshape(-1).long(), reduction="none")
    ce = ce.view_as(target)
    changed = (target.long() != query_x.long())
    w = torch.where(changed, change_weight, unchg_weight)
    active = node_mask.bool().unsqueeze(-1).float()
    w = w * active
    if reduction == "none":
        num = (ce * w).sum(dim=(-2, -1))
        den = w.sum(dim=(-2, -1)).clamp(min=1e-6)
        return num / den
    return (ce * w).sum() / w.sum().clamp(min=1e-6)


def predict_graph_from_logits(logits: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Argmax predictions `(..., N, 4)` zeroed on padded nodes."""
    pred = logits.argmax(dim=-1)
    return pred * node_mask.bool().unsqueeze(-1).long()


def graph_exact_accuracy(pred: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Per-sample boolean/float exact match over all active entities and attributes."""
    active = node_mask.bool().unsqueeze(-1)
    eq = (pred.long() == target.long()) | (~active)
    return eq.all(dim=(-2, -1)).float()


def graph_entropy(logits: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Mean per-sample predictive entropy across active `(entity, attr)` cells."""
    probs = F.softmax(logits, dim=-1)
    ent = -(probs * probs.clamp(min=1e-9).log()).sum(dim=-1)  # (B, N, 4)
    m = node_mask.bool().unsqueeze(-1).float()
    return (ent * m).sum(dim=(-2, -1)) / (m.sum(dim=(-2, -1)) * NUM_ATTRS).clamp(min=1.0)


def compute_weighted_graph_jsd(
    hyp_logits: torch.Tensor,
    weights: torch.Tensor,
    node_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Phase-1 weighted JSD `(js_mean, js_max)` across hypotheses `(B, M, N, 4, C)`."""
    B, M = hyp_logits.shape[:2]
    p = F.softmax(hyp_logits, dim=-1).clamp(min=1e-8)  # (B, M, N, 4, C)
    w = weights.view(B, M, 1, 1, 1)
    p_bar = (w * p).sum(dim=1).clamp(min=1e-8)  # (B, N, 4, C)
    ent_bar = -(p_bar * p_bar.log()).sum(dim=-1)  # (B, N, 4)
    ent_each = -(p * p.log()).sum(dim=-1)  # (B, M, N, 4)
    js_cell = (ent_bar - (weights.view(B, M, 1, 1) * ent_each).sum(dim=1)).clamp(min=0.0)

    active = node_mask.bool().unsqueeze(-1).float()  # (B, N, 1)
    js_active = js_cell * active
    denom = (active.sum(dim=(-2, -1)) * NUM_ATTRS).clamp(min=1.0)
    js_mean = js_active.sum(dim=(-2, -1)) / denom
    js_max = js_active.amax(dim=(-2, -1))
    return js_mean, js_max
