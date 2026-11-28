"""Fair non-recurrent relational graph Transformer baseline (`BaselineGraphTransformer`).

Pure graph attention (zero Conv2d):
- No SlotWorkspace, no generative GraphWorldPredictor, no GraphErrorEncoder,
  no System-2 verification loop, no DynamicMemoryBank, no FastLoRAAdapter.
- Matches parameter count with ProtoMindV2 via `baseline_graph_layers`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.concept_world import ATTR_CARD, NUM_ATTRS
from models.graph_common import (
    GRAPH_EDGE_DIM,
    EdgeTypeReconHead,
    GraphEncoder,
    GraphPairDiffEncoder,
    embed_graph_edges,
    graph_entropy,
    masked_mean_pool,
)
from models.relational import RelationalAttentionBlock


class BaselineGraphTransformer(nn.Module):
    """Feedforward AdaLN-conditioned graph Transformer for ConceptWorld."""

    def __init__(self, cfg) -> None:
        super().__init__()
        D = cfg.d_model
        self.d_model = D

        self.pair_enc = GraphPairDiffEncoder(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.enc_layers,
            edge_rank=cfg.edge_rank,
            dropout=cfg.dropout,
            use_edge_val=True,
            sum_agg=getattr(cfg, "sum_agg", False),
        )
        self.q_enc = GraphEncoder(
            d_model=D,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.enc_layers,
            edge_rank=cfg.edge_rank,
            dropout=cfg.dropout,
            use_edge_val=True,
            sum_agg=getattr(cfg, "sum_agg", False),
        )

        # Aggregate K support summaries (including changed-node pool) into conditioning vector
        self.cond_proj = nn.Sequential(
            nn.Linear(D * 4, D * 2),
            nn.GELU(),
            nn.Linear(D * 2, D),
            nn.LayerNorm(D),
        )

        self.dec_blocks = nn.ModuleList([
            RelationalAttentionBlock(
                d_model=D,
                n_heads=cfg.n_heads,
                d_ff=cfg.d_ff,
                edge_dim=GRAPH_EDGE_DIM,
                edge_rank=cfg.edge_rank,
                cond_dim=D,
                dropout=cfg.dropout,
                use_edge_val=True,
            )
            for _ in range(cfg.baseline_graph_layers)
        ])

        self.q_head = nn.Linear(D, NUM_ATTRS * ATTR_CARD)
        self.copy_bias = nn.Parameter(torch.tensor(2.0))
        self.meta_head = nn.Sequential(
            nn.Linear(D * 3, D),
            nn.GELU(),
            nn.Linear(D, 3),  # SOLVABLE, AMBIGUOUS, CONTRADICTORY
        )
        # Gate #14 (opt-in, same head as ProtoMindV2 for fairness): edge-type reconstruction on the query encoder
        self.edge_head = (EdgeTypeReconHead(D, node_recon=(getattr(cfg, "edge_aux", False) == "graph"))
                          if getattr(cfg, "edge_aux", False) else None)

    def edge_recon_loss(self, x: torch.Tensor, edges: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        h, _ = self.q_enc(x, edges, node_mask)
        return self.edge_head(h, edges, node_mask, nodes=x)

    def forward(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        support_edges: torch.Tensor,
        support_mask: torch.Tensor,
        query_x: torch.Tensor,
        query_edges: torch.Tensor,
        query_mask: torch.Tensor,
        n_steps: int | None = None,
        use_memory: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, K, N, _ = support_x.shape
        sx = support_x.reshape(B * K, N, NUM_ATTRS)
        sy = support_y.reshape(B * K, N, NUM_ATTRS)
        se = support_edges.reshape(B * K, N, N)
        sm = support_mask.reshape(B * K, N)

        pair_toks, pair_sum = self.pair_enc(sx, sy, se, sm)
        pair_sum = pair_sum.view(B, K, self.d_model)
        pair_mean = pair_sum.mean(dim=1)
        pair_max = pair_sum.max(dim=1).values
        pair_std = pair_sum.std(dim=1, unbiased=False)
        chg_nodes = ((sx != sy).any(dim=-1) & sm.bool()).view(B, K * N, 1).float()
        pair_chg_mean = (pair_toks.view(B, K * N, self.d_model) * chg_nodes).sum(dim=1) / chg_nodes.sum(dim=1).clamp(min=1.0)

        hq, zq = self.q_enc(query_x, query_edges, query_mask)
        cond = self.cond_proj(torch.cat([pair_mean, pair_max, pair_chg_mean, zq], dim=-1))

        e_q = embed_graph_edges(query_edges)
        h = hq
        for blk in self.dec_blocks:
            h = blk(h, e_q, cond=cond, node_mask=query_mask)

        x_oh = F.one_hot(query_x.long().clamp(0, ATTR_CARD - 1), num_classes=ATTR_CARD).float()
        out_logits = self.q_head(h).view(B, N, NUM_ATTRS, ATTR_CARD) + self.copy_bias * x_oh
        h_pool = masked_mean_pool(h, query_mask)
        meta_logits = self.meta_head(torch.cat([pair_mean, pair_std, h_pool], dim=-1))

        # Baseline has no explicit world-predictor verification; expose predictive entropy
        ood_proxy = graph_entropy(out_logits, query_mask)
        return {
            "query_logits": out_logits,
            "meta_logits": meta_logits,
            "verify_err": ood_proxy,
            "step_verify_errs": ood_proxy.unsqueeze(1),
            "jsd": torch.zeros((B,), device=query_x.device, dtype=torch.float32),
        }
