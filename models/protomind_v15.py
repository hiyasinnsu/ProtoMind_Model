"""ProtoMind v1.5: Generic Entity-Relation World Model + Fixed-Point Recursive Thinking."""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .common import grid_ce_loss
from .protomind import SlotWorkspace, compute_weighted_jsd
from .relational import (
    EDGE_FEAT_DIM,
    RelationalAttentionBlock,
    RelationalGridEncoder,
    RelationalPairDiffEncoder,
    TransportEditHead,
    build_grid_edge_features,
)


class RelationalErrorEncoder(nn.Module):
    """Zero-Conv2d entity-relation encoder of spatial prediction errors into hypothesis feedback."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        edge_rank: int = 32,
        grid_size: int = 5,
    ) -> None:
        super().__init__()
        self.register_buffer("edge_feats", build_grid_edge_features(grid_size))
        in_ch = 7 + 5 + 3 + 1  # 16
        self.in_proj = nn.Sequential(
            nn.Linear(in_ch, d_model),
            nn.GELU(),
        )
        self.rel_block = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_model,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=None,
            dropout=0.0,
        )
        self.proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        target_grid: torch.Tensor,
        example_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        logits: (lc, ls, lz) each (B, M, K, N, C)
        target_grid: (B, K, 5, 5, 3)
        example_mask: optional (B, K) bool
        Returns: (B, M, D)
        """
        lc, ls, lz = logits
        B, M, K, N, _ = lc.shape
        tgt = target_grid.unsqueeze(1).expand(B, M, K, 5, 5, 3).reshape(B * M * K, N, 3).long()

        pc = F.softmax(lc.reshape(B * M * K, N, 7), dim=-1)
        ps = F.softmax(ls.reshape(B * M * K, N, 5), dim=-1)
        pz = F.softmax(lz.reshape(B * M * K, N, 3), dim=-1)

        oh_c = F.one_hot(tgt[..., 0], num_classes=7).to(pc.dtype)
        oh_s = F.one_hot(tgt[..., 1], num_classes=5).to(ps.dtype)
        oh_z = F.one_hot(tgt[..., 2], num_classes=3).to(pz.dtype)

        nll = (
            -(torch.log_softmax(lc.reshape(B * M * K, N, 7), dim=-1) * oh_c).sum(dim=-1)
            - (torch.log_softmax(ls.reshape(B * M * K, N, 5), dim=-1) * oh_s).sum(dim=-1)
            - (torch.log_softmax(lz.reshape(B * M * K, N, 3), dim=-1) * oh_z).sum(dim=-1)
        ).unsqueeze(-1) / 5.0

        err_map = torch.cat([pc - oh_c, ps - oh_s, pz - oh_z, nll], dim=-1)  # (BMK, N, 16)
        x = self.in_proj(err_map)
        feat = self.rel_block(x, self.edge_feats)  # (BMK, N, D)
        mean_pool = feat.mean(dim=1)
        max_pool = feat.amax(dim=1)
        pair_err = self.proj(torch.cat([mean_pool, max_pool], dim=-1)).reshape(B, M, K, -1)

        if example_mask is not None:
            m = example_mask.unsqueeze(1).unsqueeze(-1).to(pair_err.dtype)  # (B, 1, K, 1)
            agg = (pair_err * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)
        else:
            agg = pair_err.mean(dim=2)
        return self.norm(agg)


class RelationalGridPredictor(nn.Module):
    """
    2-stage factorized world-model simulator using Entity-Relation Attention + Spatial Transport:
    Stage 1 (Condition perception modulated by h_cond) -> 1-dim cond_mask bottleneck
    Stage 2 (2 relational layers modulated by h_act) -> TransportEditHead
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        edge_rank: int = 32,
        grid_size: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        d_half = d_model // 2
        d_rem = d_model - d_half
        self.register_buffer("edge_feats", build_grid_edge_features(grid_size))

        # Stage 1: Condition selection bottleneck
        self.stage1_block = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=d_half,
            dropout=dropout,
        )
        self.cond_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

        # Stage 2: Action execution receiving clean x_flat + strong 1D condition mask signal
        self.cond_in_proj = nn.Linear(1, d_model)
        nn.init.normal_(self.cond_in_proj.weight, std=0.5)
        nn.init.zeros_(self.cond_in_proj.bias)
        self.stage2_in_norm = nn.LayerNorm(d_model)

        self.stage2_block1 = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=d_rem,
            dropout=dropout,
        )
        self.stage2_block2 = RelationalAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
            cond_dim=d_rem,
            dropout=dropout,
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.transport_head = TransportEditHead(
            d_model=d_model,
            cond_dim=d_rem,
            edge_dim=EDGE_FEAT_DIM,
            edge_rank=edge_rank,
        )

    def forward(
        self,
        x_feats: torch.Tensor,
        raw_content: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        x_feats: (*, 25, D)
        raw_content: (*, 25, D)
        h: (*, D)
        Returns: ((logits_c, logits_s, logits_z), cond_mask [*, 25])
        """
        lead_shape = h.shape[:-1]
        D = self.d_model
        d_half = D // 2
        N = self.edge_feats.shape[0]

        x_flat = x_feats.reshape(-1, N, D)
        raw_flat = raw_content.reshape(-1, N, D)
        h_flat = h.reshape(-1, D)
        h_cond = h_flat[:, :d_half]
        h_act = h_flat[:, d_half:]

        # Stage 1
        z1 = self.stage1_block(x_flat, self.edge_feats, cond=h_cond)
        cond_mask = torch.sigmoid(self.cond_head(z1))  # (N_b, N, 1)

        # Stage 2
        z2_in = self.stage2_in_norm(x_flat + self.cond_in_proj(2.0 * cond_mask - 1.0))
        z2 = self.stage2_block1(z2_in, self.edge_feats, cond=h_act)
        z2 = self.stage2_block2(z2, self.edge_feats, cond=h_act)
        z_out = self.out_norm(z2)

        lc, ls, lz = self.transport_head(z_out, raw_flat, self.edge_feats, h_act)
        return (
            lc.reshape(*lead_shape, N, 7),
            ls.reshape(*lead_shape, N, 5),
            lz.reshape(*lead_shape, N, 3),
        ), cond_mask.reshape(*lead_shape, N)


class ProtoMindV15(nn.Module):
    """
    ProtoMind v1.5:
    1. Zero-Conv2d RelationalGridEncoder + RelationalPairDiffEncoder
    2. Narrow SlotWorkspace (8 fact slots, 3 diverse hypothesis slots)
    3. Factorized RelationalGridPredictor with 1D cond_mask bottleneck + TransportEditHead
    4. Fixed-point error-gated recursive thinking loop (tanh(softplus(scale) * err))
    5. Dual-temperature verification weights (JSD vs prediction) + Metacognitive Monitor
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        num_fact_slots: int = 8,
        num_hyp_slots: int = 3,
        num_thinking_steps: int = 3,
        grad_steps: int = 2,
        predictor_d_ff: int = 256,
        relational_layers: int = 2,
        relational_d_ff: int = 256,
        edge_rank: int = 32,
        verify_temp: float = 0.5,
        verify_temp_pred: float = 0.35,
        dropout: float = 0.0,
        change_weight: float = 6.0,
        unchg_obj_weight: float = 1.5,
        max_examples: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_fact_slots = num_fact_slots
        self.num_hyp_slots = num_hyp_slots
        self.num_thinking_steps = num_thinking_steps
        self.grad_steps = grad_steps
        self.verify_temp = verify_temp
        self.verify_temp_pred = verify_temp_pred
        self.change_weight = change_weight
        self.unchg_obj_weight = unchg_obj_weight

        self.grid_encoder = RelationalGridEncoder(
            d_model=d_model, n_heads=n_heads, edge_rank=edge_rank, dropout=dropout
        )
        self.pair_encoder = RelationalPairDiffEncoder(
            d_model=d_model, n_heads=n_heads, edge_rank=edge_rank, dropout=dropout
        )
        self.ex_idx_emb = nn.Embedding(max_examples, d_model)

        self.workspace = SlotWorkspace(
            d_model=d_model,
            num_fact_slots=num_fact_slots,
            num_hyp_slots=num_hyp_slots,
        )
        self.predictor = RelationalGridPredictor(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=predictor_d_ff,
            edge_rank=edge_rank,
            dropout=dropout,
        )
        self.error_encoder = RelationalErrorEncoder(
            d_model=d_model, n_heads=n_heads, edge_rank=edge_rank
        )

        self.err_fb_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.err_fb_proj.weight, std=0.05)
        nn.init.zeros_(self.err_fb_proj.bias)
        self.slot_type_emb = nn.Embedding(2, d_model)
        self.hyp_slot_emb = nn.Parameter(torch.empty(1, num_hyp_slots, d_model))
        nn.init.orthogonal_(self.hyp_slot_emb[0])

        rel_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=relational_d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.relational_core = nn.TransformerEncoder(
            rel_layer,
            num_layers=relational_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.fact_reattend = nn.MultiheadAttention(d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.fact_gru = nn.GRUCell(d_model, d_model)
        self.hyp_gru = nn.GRUCell(d_model, d_model)

        # True fixed-point gates: gate(0) == 0 strictly
        self.err_gate_scale = nn.Parameter(torch.tensor(0.5))
        self.fact_gate_scale = nn.Parameter(torch.tensor(0.5))

        self.diag_proj = nn.Sequential(
            nn.Linear(9, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.meta_monitor = nn.Sequential(
            nn.Linear(d_model * 2 + d_model // 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 4),
        )

    def _verify_hypotheses(
        self,
        ex_feats: torch.Tensor,
        examples_x: torch.Tensor,
        ex_raw: torch.Tensor,
        examples_y: torch.Tensor,
        hyp_slots: torch.Tensor,
        example_mask: torch.Tensor | None = None,
        detach_predictor: bool = False,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Run shared RelationalGridPredictor across (hypothesis, example) pairs and score consistency."""
        B, K = ex_feats.shape[:2]
        M = self.num_hyp_slots
        D = self.d_model

        ctx = torch.no_grad() if detach_predictor else nullcontext()
        with ctx:
            x_in = ex_feats.unsqueeze(1).expand(B, M, K, 25, D)
            in_grid_exp = examples_x.unsqueeze(1).expand(B, M, K, 5, 5, 3)
            raw_in = ex_raw.unsqueeze(1).expand(B, M, K, 25, D)
            h_in = hyp_slots.unsqueeze(2).expand(B, M, K, D)
            ex_logits, _ = self.predictor(x_in, raw_in, h_in)

            tgt_grid_exp = examples_y.unsqueeze(1).expand(B, M, K, 5, 5, 3)
            per_ex_loss = grid_ce_loss(
                ex_logits,
                tgt_grid_exp,
                input_grid=in_grid_exp,
                change_weight=self.change_weight,
                unchg_obj_weight=self.unchg_obj_weight,
                reduction="none",
            )  # (B, M, K)

            if example_mask is not None:
                m = example_mask.unsqueeze(1).to(per_ex_loss.dtype)
                mean_err = (per_ex_loss * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
                masked_for_max = per_ex_loss.masked_fill(~example_mask.unsqueeze(1).bool(), -1e9)
                max_err = masked_for_max.max(dim=-1).values.clamp_min(0.0)
            else:
                mean_err = per_ex_loss.mean(dim=-1)
                max_err = per_ex_loss.max(dim=-1).values

            jsd_weights = F.softmax(-mean_err / self.verify_temp, dim=-1)
            pred_weights = F.softmax(-mean_err / self.verify_temp_pred, dim=-1)

        err_fb = self.error_encoder(ex_logits, examples_y, example_mask=example_mask)
        return ex_logits, mean_err, max_err, jsd_weights, pred_weights, err_fb

    def _predict_query(
        self,
        q_feats: torch.Tensor,
        q_raw: torch.Tensor,
        hyp_for_pred: torch.Tensor,
        jsd_weights: torch.Tensor,
        pred_weights: torch.Tensor,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        """Predict query output per hypothesis, compute JSD (jsd_weights) and mixture (pred_weights)."""
        B = q_feats.shape[0]
        M = self.num_hyp_slots
        D = self.d_model

        q_exp = q_feats.unsqueeze(1).expand(B, M, 25, D)
        qraw_exp = q_raw.unsqueeze(1).expand(B, M, 25, D)
        q_logits, cond_mask = self.predictor(q_exp, qraw_exp, hyp_for_pred)

        js_mean, js_max, _ = compute_weighted_jsd(q_logits, jsd_weights)

        w_pred = pred_weights.unsqueeze(-1).unsqueeze(-1)  # (B, M, 1, 1)
        mix_probs = tuple(
            (w_pred * F.softmax(lg, dim=-1).clamp_min(1e-8)).sum(dim=1).clamp_min(1e-8)
            for lg in q_logits
        )
        mix_logits = tuple(torch.log(p) for p in mix_probs)

        ent_cell = 0.0
        for p in mix_probs:
            p_c = p.clamp_min(1e-8)
            ent_cell = ent_cell - (p_c * torch.log(p_c)).sum(dim=-1)
        ent_mean = ent_cell.mean(dim=-1)
        ent_max = ent_cell.max(dim=-1).values

        return {
            "hyp_logits": q_logits,
            "cond_mask": cond_mask,
            "mix_probs": mix_probs,
            "mix_logits": mix_logits,
            "js_mean": js_mean,
            "js_max": js_max,
            "ent_mean": ent_mean,
            "ent_max": ent_max,
        }

    def _build_step_output(
        self,
        q_feats: torch.Tensor,
        q_raw: torch.Tensor,
        hyp_for_pred: torch.Tensor,
        hyp_slots: torch.Tensor,
        hyp_prev: torch.Tensor,
        fact_slots: torch.Tensor,
        mean_err: torch.Tensor,
        max_err: torch.Tensor,
        jsd_weights: torch.Tensor,
        pred_weights: torch.Tensor,
    ) -> dict[str, object]:
        q_pred = self._predict_query(q_feats, q_raw, hyp_for_pred, jsd_weights, pred_weights)

        best_idx = mean_err.argmin(dim=-1)
        min_ver_err = mean_err.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        mean_ver_err = mean_err.mean(dim=-1)
        max_ex_ver_err = max_err.gather(1, best_idx.unsqueeze(1)).squeeze(1)

        hyp_delta = (hyp_slots - hyp_prev).norm(dim=-1).mean(dim=-1)
        hyp_centered = hyp_slots - hyp_slots.mean(dim=1, keepdim=True)
        hyp_spread = hyp_centered.norm(dim=-1).mean(dim=-1)

        diag = torch.stack([
            min_ver_err,
            mean_ver_err,
            max_ex_ver_err,
            q_pred["js_mean"],
            q_pred["js_max"],
            q_pred["ent_mean"],
            q_pred["ent_max"],
            hyp_delta,
            hyp_spread,
        ], dim=-1)

        diag_feat = self.diag_proj(diag)
        mon_in = torch.cat([fact_slots.mean(dim=1), hyp_slots.mean(dim=1), diag_feat], dim=-1)
        mon_out = self.meta_monitor(mon_in)
        meta_logits = mon_out[:, :3]
        halt_logit = mon_out[:, 3]

        return {
            "logits": q_pred["mix_logits"],
            "mix_probs": q_pred["mix_probs"],
            "hyp_logits": q_pred["hyp_logits"],
            "cond_mask": q_pred["cond_mask"],
            "hyp_weights": pred_weights,
            "jsd_weights": jsd_weights,
            "verify_err": mean_err,
            "min_ver_err": min_ver_err,
            "max_ex_ver_err": max_ex_ver_err,
            "js_mean": q_pred["js_mean"],
            "js_max": q_pred["js_max"],
            "ent_mean": q_pred["ent_mean"],
            "meta_logits": meta_logits,
            "halt_logit": halt_logit,
            "diag": diag,
            "hyp_slots": hyp_slots,
            "fact_slots": fact_slots,
        }

    def forward(
        self,
        examples_x: torch.Tensor,
        examples_y: torch.Tensor,
        query_x: torch.Tensor,
        example_mask: torch.Tensor | None = None,
        steps: int | None = None,
    ) -> dict[str, object]:
        T = self.num_thinking_steps if steps is None else int(steps)
        B, K = examples_x.shape[:2]
        D = self.d_model
        device = examples_x.device

        ex_raw = self.grid_encoder.raw_content_embed(examples_x)  # (B, K, 25, D)
        ex_feats = self.grid_encoder(examples_x)                   # (B, K, 25, D)
        ey_feats = self.grid_encoder(examples_y)                   # (B, K, 25, D)
        pair_feats = self.pair_encoder(ex_feats, ey_feats, examples_x, examples_y)
        ex_idx = torch.arange(K, device=device).view(1, K, 1)
        pair_feats = pair_feats + self.ex_idx_emb(ex_idx)

        q_raw = self.grid_encoder.raw_content_embed(query_x)       # (B, 25, D)
        q_feats = self.grid_encoder(query_x)                       # (B, 25, D)

        pair_flat = pair_feats.reshape(B, K * 25, D)
        token_mask = None
        key_pad_mask = None
        if example_mask is not None:
            token_mask = example_mask.bool().unsqueeze(-1).expand(B, K, 25).reshape(B, K * 25)
            key_pad_mask = ~token_mask

        fact_slots, hyp_slots = self.workspace(pair_flat, token_mask=token_mask)

        # Step t = 0 (System 1): always retain gradients directly into workspace and encoders
        hyp_for_pred0 = hyp_slots + 0.25 * self.hyp_slot_emb
        _, mean_err, max_err, jsd_weights, pred_weights, err_fb = self._verify_hypotheses(
            ex_feats,
            examples_x,
            ex_raw,
            examples_y,
            hyp_for_pred0,
            example_mask=example_mask,
            detach_predictor=False,
        )
        step_outputs = [
            self._build_step_output(
                q_feats,
                q_raw,
                hyp_for_pred0,
                hyp_slots,
                hyp_slots,
                fact_slots,
                mean_err,
                max_err,
                jsd_weights,
                pred_weights,
            )
        ]

        slot_types = torch.cat([
            torch.zeros(self.num_fact_slots, dtype=torch.long, device=device),
            torch.ones(self.num_hyp_slots, dtype=torch.long, device=device),
        ], dim=0).unsqueeze(0).expand(B, -1)
        type_vecs = self.slot_type_emb(slot_types)

        for t_idx in range(1, T):
            need_grad = (not self.training) or (t_idx == T - 1)
            hyp_prev = hyp_slots
            min_ver_err_prev = mean_err.min(dim=-1).values

            re_ctx, _ = self.fact_reattend(fact_slots, pair_flat, pair_flat, key_padding_mask=key_pad_mask)
            hyp_with_err = hyp_slots + self.err_fb_proj(err_fb)
            ws_in = torch.cat([fact_slots + re_ctx, hyp_with_err], dim=1) + type_vecs
            ws_in[:, self.num_fact_slots :] = ws_in[:, self.num_fact_slots :] + self.hyp_slot_emb
            ws_out = self.relational_core(ws_in)

            fact_msg = ws_out[:, : self.num_fact_slots]
            hyp_msg = ws_out[:, self.num_fact_slots :]

            fact_cand = self.fact_gru(
                (fact_msg + re_ctx).reshape(B * self.num_fact_slots, D),
                fact_slots.reshape(B * self.num_fact_slots, D),
            ).reshape(B, self.num_fact_slots, D)
            fact_gate = torch.tanh(F.softplus(self.fact_gate_scale) * min_ver_err_prev.detach().view(B, 1, 1))
            fact_slots = fact_slots + fact_gate * (fact_cand - fact_slots)

            hyp_cand = self.hyp_gru(
                hyp_msg.reshape(B * self.num_hyp_slots, D),
                hyp_prev.reshape(B * self.num_hyp_slots, D),
            ).reshape(B, self.num_hyp_slots, D)
            err_gate = torch.tanh(F.softplus(self.err_gate_scale) * mean_err.detach().unsqueeze(-1))
            hyp_slots = hyp_prev + err_gate * (hyp_cand - hyp_prev)

            hyp_for_pred = hyp_slots + 0.25 * self.hyp_slot_emb
            _, mean_err, max_err, jsd_weights, pred_weights, err_fb = self._verify_hypotheses(
                ex_feats,
                examples_x,
                ex_raw,
                examples_y,
                hyp_for_pred,
                example_mask=example_mask,
                detach_predictor=(not need_grad),
            )
            if need_grad:
                step_outputs.append(
                    self._build_step_output(
                        q_feats,
                        q_raw,
                        hyp_for_pred,
                        hyp_slots,
                        hyp_prev,
                        fact_slots,
                        mean_err,
                        max_err,
                        jsd_weights,
                        pred_weights,
                    )
                )

        last = step_outputs[-1]
        raw_ood_score = last["min_ver_err"] + last["max_ex_ver_err"]
        ood_prob_score = 1.0 - torch.softmax(last["meta_logits"], dim=-1)[:, 0]

        return {
            "logits": last["logits"],
            "mix_probs": last["mix_probs"],
            "hyp_logits": last["hyp_logits"],
            "cond_mask": last["cond_mask"],
            "hyp_weights": last["hyp_weights"],
            "jsd_weights": last["jsd_weights"],
            "verify_err": last["verify_err"],
            "min_ver_err": last["min_ver_err"],
            "max_ex_ver_err": last["max_ex_ver_err"],
            "js_mean": last["js_mean"],
            "js_max": last["js_max"],
            "meta_logits": last["meta_logits"],
            "raw_ood_score": raw_ood_score,
            "ood_prob_score": ood_prob_score,
            "hyp_slots": last["hyp_slots"],
            "fact_slots": last["fact_slots"],
            "step_outputs": step_outputs,
        }

    @torch.no_grad()
    def score_candidates(
        self,
        examples_x: torch.Tensor,
        examples_y: torch.Tensor,
        cand_x: torch.Tensor,
        example_mask: torch.Tensor | None = None,
        steps: int | None = None,
    ) -> torch.Tensor:
        """
        Zero-shot active clarification score per candidate board (B, M_cand, 5, 5, 3).
        Runs thinking steps once on examples, then evaluates hypothesis disagreement (JSD) on each candidate.
        """
        T = self.num_thinking_steps if steps is None else int(steps)
        M_cand = cand_x.shape[1]
        out = self.forward(examples_x, examples_y, cand_x[:, 0], example_mask=example_mask, steps=T)
        hyp_for_pred = out["hyp_slots"] + 0.25 * self.hyp_slot_emb
        jsd_weights = out["jsd_weights"]
        pred_weights = out["hyp_weights"]

        cand_feats = self.grid_encoder(cand_x)                 # (B, M_cand, 25, D)
        cand_raw = self.grid_encoder.raw_content_embed(cand_x) # (B, M_cand, 25, D)
        scores = []
        for m in range(M_cand):
            pred = self._predict_query(cand_feats[:, m], cand_raw[:, m], hyp_for_pred, jsd_weights, pred_weights)
            scores.append(pred["js_mean"] + 0.5 * pred["js_max"])
        return torch.stack(scores, dim=1)
