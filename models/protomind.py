"""ProtoMind v1: Narrow Slot Working Memory, Factorized 2-Stage Predictor, and Metacognition."""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .common import GridEncoder, PairDiffEncoder, grid_ce_loss


class GridPredictor(nn.Module):
    """
    Shared 2-stage factorized world-model simulator:
    Stage 1 (Condition perception modulated by h_cond) -> Stage 2 (Action execution modulated by h_act).
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        del n_layers  # Always 2 hierarchical stages (Condition -> Action)
        self.d_model = d_model
        d_half = d_model // 2
        d_rem = d_model - d_half

        self.cond_film = nn.Sequential(
            nn.Linear(d_half, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.cond_tok_proj = nn.Linear(d_half, d_model)
        self.stage1_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.act_film = nn.Sequential(
            nn.Linear(d_rem, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * 2),
        )
        self.act_tok_proj = nn.Linear(d_rem, d_model)
        self.stage2_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_norm = nn.LayerNorm(d_model)

        self.head_c = nn.Linear(d_model, 7)
        self.head_s = nn.Linear(d_model, 5)
        self.head_z = nn.Linear(d_model, 3)

    def forward(
        self,
        x_feats: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_feats: (*, 25, D)
        h: (*, D)
        Returns: (logits_c [*, 25, 7], logits_s [*, 25, 5], logits_z [*, 25, 3])
        """
        lead_shape = h.shape[:-1]
        D = self.d_model
        d_half = D // 2

        x_flat = x_feats.reshape(-1, 25, D)
        h_flat = h.reshape(-1, D)
        h_cond = h_flat[:, :d_half]
        h_act = h_flat[:, d_half:]

        # Stage 1: Condition Perception
        s1, b1 = self.cond_film(h_cond).chunk(2, dim=-1)
        x1 = x_flat * (1.0 + s1.unsqueeze(1)) + b1.unsqueeze(1)
        seq1 = torch.cat([self.cond_tok_proj(h_cond).unsqueeze(1), x1], dim=1)  # (N, 26, D)
        z1 = self.stage1_layer(seq1)[:, 1:, :]  # (N, 25, D)

        # Stage 2: Action Execution
        s2, b2 = self.act_film(h_act).chunk(2, dim=-1)
        z2 = z1 * (1.0 + s2.unsqueeze(1)) + b2.unsqueeze(1)
        seq2 = torch.cat([self.act_tok_proj(h_act).unsqueeze(1), z2], dim=1)  # (N, 26, D)
        out = self.out_norm(self.stage2_layer(seq2)[:, 1:, :])  # (N, 25, D)

        return (
            self.head_c(out).reshape(*lead_shape, 25, 7),
            self.head_s(out).reshape(*lead_shape, 25, 5),
            self.head_z(out).reshape(*lead_shape, 25, 3),
        )


class ErrorEncoder(nn.Module):
    """Encode spatial cell prediction errors (probs - onehot + nll) into a hypothesis feedback vector."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        in_ch = 7 + 5 + 3 + 1  # 16
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, d_model // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=3, padding=1),
            nn.GELU(),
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
        logits: (lc, ls, lz) each (B, M, K, 25, C)
        target_grid: (B, K, 5, 5, 3)
        example_mask: optional (B, K) bool
        Returns: (B, M, D)
        """
        lc, ls, lz = logits
        B, M, K = lc.shape[:3]
        tgt = target_grid.unsqueeze(1).expand(B, M, K, 5, 5, 3).reshape(B * M * K, 25, 3).long()

        pc = F.softmax(lc.reshape(B * M * K, 25, 7), dim=-1)
        ps = F.softmax(ls.reshape(B * M * K, 25, 5), dim=-1)
        pz = F.softmax(lz.reshape(B * M * K, 25, 3), dim=-1)

        oh_c = F.one_hot(tgt[..., 0], num_classes=7).to(pc.dtype)
        oh_s = F.one_hot(tgt[..., 1], num_classes=5).to(ps.dtype)
        oh_z = F.one_hot(tgt[..., 2], num_classes=3).to(pz.dtype)

        nll = (
            -(torch.log_softmax(lc.reshape(B * M * K, 25, 7), dim=-1) * oh_c).sum(dim=-1)
            - (torch.log_softmax(ls.reshape(B * M * K, 25, 5), dim=-1) * oh_s).sum(dim=-1)
            - (torch.log_softmax(lz.reshape(B * M * K, 25, 3), dim=-1) * oh_z).sum(dim=-1)
        ).unsqueeze(-1) / 5.0

        err_map = torch.cat([pc - oh_c, ps - oh_s, pz - oh_z, nll], dim=-1)  # (BMK, 25, 16)
        err_2d = err_map.reshape(B * M * K, 5, 5, 16).permute(0, 3, 1, 2)
        feat_2d = self.net(err_2d)  # (BMK, D, 5, 5)
        mean_pool = feat_2d.mean(dim=(-2, -1))
        max_pool = feat_2d.amax(dim=(-2, -1))
        pair_err = self.proj(torch.cat([mean_pool, max_pool], dim=-1)).reshape(B, M, K, -1)

        if example_mask is not None:
            m = example_mask.unsqueeze(1).unsqueeze(-1).to(pair_err.dtype)  # (B, 1, K, 1)
            agg = (pair_err * m).sum(dim=2) / m.sum(dim=2).clamp_min(1.0)
        else:
            agg = pair_err.mean(dim=2)
        return self.norm(agg)


class SlotWorkspace(nn.Module):
    """Narrow capacity working memory with competitive Slot Attention compression."""

    def __init__(
        self,
        d_model: int = 128,
        num_fact_slots: int = 8,
        num_hyp_slots: int = 3,
        slot_iters: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_fact_slots = num_fact_slots
        self.num_hyp_slots = num_hyp_slots
        self.slot_iters = slot_iters

        self.fact_init = nn.Parameter(torch.empty(1, num_fact_slots, d_model))
        self.hyp_init = nn.Parameter(torch.empty(1, num_hyp_slots, d_model))
        nn.init.orthogonal_(self.fact_init[0])
        nn.init.orthogonal_(self.hyp_init[0])

        self.norm_in = nn.LayerNorm(d_model)
        self.norm_slots = nn.LayerNorm(d_model)
        self.to_q = nn.Linear(d_model, d_model, bias=False)
        self.to_k = nn.Linear(d_model, d_model, bias=False)
        self.to_v = nn.Linear(d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

        self.hyp_init_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.hyp_init_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        pair_tokens: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        pair_tokens: (B, L, D)
        token_mask: optional (B, L) bool where True = valid token
        Returns: fact_slots (B, N_f, D), hyp_slots (B, N_h, D)
        """
        B, L, D = pair_tokens.shape
        inputs = self.norm_in(pair_tokens)
        k = self.to_k(inputs)  # (B, L, D)
        v = self.to_v(inputs)  # (B, L, D)

        slots = self.fact_init.expand(B, -1, -1)
        scale = D ** -0.5

        for _ in range(self.slot_iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))  # (B, N_f, D)
            attn_logits = torch.bmm(k, q.transpose(1, 2)) * scale  # (B, L, N_f)
            attn = F.softmax(attn_logits, dim=-1) + 1e-8
            if token_mask is not None:
                attn = attn * token_mask.unsqueeze(-1).to(attn.dtype)
            attn = attn / attn.sum(dim=1, keepdim=True).clamp_min(1e-8)
            updates = torch.bmm(attn.transpose(1, 2), v)  # (B, N_f, D)

            slots = self.gru(
                updates.reshape(B * self.num_fact_slots, D),
                slots_prev.reshape(B * self.num_fact_slots, D),
            ).reshape(B, self.num_fact_slots, D)
            slots = slots + self.mlp(slots)

        hyp_q = self.hyp_init.expand(B, -1, -1)
        hyp_ctx, _ = self.hyp_init_attn(hyp_q, slots, slots)
        hyp_slots = self.hyp_init_norm(hyp_q + hyp_ctx)
        return slots, hyp_slots


def compute_weighted_jsd(
    logits_per_hyp: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Compute weighted mixture probabilities and Jensen-Shannon divergence across hypotheses.
    logits_per_hyp: (lc, ls, lz) with shape (B, M, 25, C)
    weights: (B, M) summing to 1 along dim=1
    Returns: (js_mean [B], js_max [B], mixture_probs (pc_bar, ps_bar, pz_bar) each [B, 25, C])
    """
    w = weights.unsqueeze(-1).unsqueeze(-1)  # (B, M, 1, 1)
    js_cell = 0.0
    mix_probs = []
    for lg in logits_per_hyp:
        p = F.softmax(lg, dim=-1).clamp_min(1e-8)
        p_bar = (w * p).sum(dim=1).clamp_min(1e-8)  # (B, 25, C)
        ent_bar = -(p_bar * torch.log(p_bar)).sum(dim=-1)  # (B, 25)
        ent_each = -(p * torch.log(p)).sum(dim=-1)          # (B, M, 25)
        ent_weighted = (weights.unsqueeze(-1) * ent_each).sum(dim=1)  # (B, 25)
        js_attr = (ent_bar - ent_weighted).clamp_min(0.0)
        js_cell = js_cell + js_attr
        mix_probs.append(p_bar)

    js_mean = js_cell.mean(dim=-1)
    js_max = js_cell.max(dim=-1).values
    return js_mean, js_max, (mix_probs[0], mix_probs[1], mix_probs[2])


class ProtoMindV1(nn.Module):
    """
    ProtoMind v1:
    1. GridEncoder + PairDiffEncoder + Example Index Embeddings
    2. Narrow SlotWorkspace (8 fact slots, 3 diverse hypothesis slots)
    3. Factorized 2-Stage GridPredictor (Condition -> Action)
    4. Recursive Relational Core with error-gated fixed-point updates and verification feedback
    5. Metacognitive Monitor from structured diagnostics
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        num_fact_slots: int = 8,
        num_hyp_slots: int = 3,
        num_thinking_steps: int = 3,
        grad_steps: int = 2,
        predictor_layers: int = 2,
        predictor_d_ff: int = 256,
        relational_layers: int = 2,
        relational_d_ff: int = 256,
        verify_temp: float = 0.5,
        dropout: float = 0.0,
        change_weight: float = 8.0,
        max_examples: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_fact_slots = num_fact_slots
        self.num_hyp_slots = num_hyp_slots
        self.num_thinking_steps = num_thinking_steps
        self.grad_steps = grad_steps
        self.verify_temp = verify_temp
        self.change_weight = change_weight

        self.grid_encoder = GridEncoder(d_model=d_model)
        self.pair_encoder = PairDiffEncoder(d_model=d_model)
        self.ex_idx_emb = nn.Embedding(max_examples, d_model)

        self.workspace = SlotWorkspace(
            d_model=d_model,
            num_fact_slots=num_fact_slots,
            num_hyp_slots=num_hyp_slots,
        )
        self.predictor = GridPredictor(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=predictor_layers,
            d_ff=predictor_d_ff,
            dropout=dropout,
        )
        self.error_encoder = ErrorEncoder(d_model=d_model)

        self.err_proj = nn.Linear(d_model * 2, d_model)
        self.slot_type_emb = nn.Embedding(2, d_model)  # 0=fact, 1=hypothesis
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

        self.err_gate_proj = nn.Linear(1, 1)
        nn.init.constant_(self.err_gate_proj.weight, 1.0)
        nn.init.constant_(self.err_gate_proj.bias, 0.0)

        self.diag_proj = nn.Sequential(
            nn.Linear(9, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
        )
        self.meta_monitor = nn.Sequential(
            nn.Linear(d_model * 2 + d_model // 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 4),  # 3 meta logits + 1 halt logit
        )

    def _verify_hypotheses(
        self,
        ex_feats: torch.Tensor,
        examples_x: torch.Tensor,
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
    ]:
        """Run shared GridPredictor across all (hypothesis, example) pairs and score consistency."""
        B, K = ex_feats.shape[:2]
        M = self.num_hyp_slots
        D = self.d_model

        ctx = torch.no_grad() if detach_predictor else nullcontext()
        with ctx:
            x_in = ex_feats.unsqueeze(1).expand(B, M, K, 25, D)
            h_in = hyp_slots.unsqueeze(2).expand(B, M, K, D)
            ex_logits = self.predictor(x_in, h_in)  # each (B, M, K, 25, C)

            in_grid_exp = examples_x.unsqueeze(1).expand(B, M, K, 5, 5, 3)
            tgt_grid_exp = examples_y.unsqueeze(1).expand(B, M, K, 5, 5, 3)
            per_ex_loss = grid_ce_loss(
                ex_logits,
                tgt_grid_exp,
                input_grid=in_grid_exp,
                change_weight=self.change_weight,
                reduction="none",
            )  # (B, M, K)

            if example_mask is not None:
                m = example_mask.unsqueeze(1).to(per_ex_loss.dtype)  # (B, 1, K)
                mean_err = (per_ex_loss * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
                masked_for_max = per_ex_loss.masked_fill(~example_mask.unsqueeze(1).bool(), -1e9)
                max_err = masked_for_max.max(dim=-1).values.clamp_min(0.0)
            else:
                mean_err = per_ex_loss.mean(dim=-1)
                max_err = per_ex_loss.max(dim=-1).values

            weights = F.softmax(-mean_err / self.verify_temp, dim=-1)  # (B, M)

        err_fb = self.error_encoder(ex_logits, examples_y, example_mask=example_mask)  # (B, M, D)
        return ex_logits, mean_err, max_err, weights, err_fb

    def _predict_query(
        self,
        q_feats: torch.Tensor,
        hyp_for_pred: torch.Tensor,
        weights: torch.Tensor,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        """Predict query output per hypothesis and compute weighted mixture + JSD."""
        B = q_feats.shape[0]
        M = self.num_hyp_slots
        D = self.d_model

        q_exp = q_feats.unsqueeze(1).expand(B, M, 25, D)
        q_logits = self.predictor(q_exp, hyp_for_pred)  # each (B, M, 25, C)

        js_mean, js_max, mix_probs = compute_weighted_jsd(q_logits, weights)
        mix_logits = tuple(torch.log(p.clamp_min(1e-8)) for p in mix_probs)

        ent_cell = 0.0
        for p in mix_probs:
            p_c = p.clamp_min(1e-8)
            ent_cell = ent_cell - (p_c * torch.log(p_c)).sum(dim=-1)
        ent_mean = ent_cell.mean(dim=-1)
        ent_max = ent_cell.max(dim=-1).values

        return {
            "hyp_logits": q_logits,
            "mix_probs": mix_probs,
            "mix_logits": mix_logits,
            "js_mean": js_mean,
            "js_max": js_max,
            "ent_mean": ent_mean,
            "ent_max": ent_max,
        }

    def forward(
        self,
        examples_x: torch.Tensor,
        examples_y: torch.Tensor,
        query_x: torch.Tensor,
        example_mask: torch.Tensor | None = None,
        steps: int | None = None,
    ) -> dict[str, object]:
        """
        examples_x, examples_y: (B, K, 5, 5, 3)
        query_x: (B, 5, 5, 3)
        example_mask: optional (B, K) bool
        steps: override recursive thinking steps T
        """
        T = self.num_thinking_steps if steps is None else int(steps)
        B, K = examples_x.shape[:2]
        D = self.d_model
        device = examples_x.device

        ex_feats = self.grid_encoder(examples_x)  # (B, K, 25, D)
        ey_feats = self.grid_encoder(examples_y)  # (B, K, 25, D)
        pair_feats = self.pair_encoder(ex_feats, ey_feats, examples_x, examples_y)  # (B, K, 25, D)
        ex_idx = torch.arange(K, device=device).view(1, K, 1)
        pair_feats = pair_feats + self.ex_idx_emb(ex_idx)

        q_feats = self.grid_encoder(query_x)      # (B, 25, D)

        pair_flat = pair_feats.reshape(B, K * 25, D)
        token_mask = None
        key_pad_mask = None
        if example_mask is not None:
            token_mask = example_mask.bool().unsqueeze(-1).expand(B, K, 25).reshape(B, K * 25)
            key_pad_mask = ~token_mask

        fact_slots, hyp_slots = self.workspace(pair_flat, token_mask=token_mask)

        _, mean_err, max_err, weights, err_fb = self._verify_hypotheses(
            ex_feats,
            examples_x,
            examples_y,
            hyp_slots + 0.25 * self.hyp_slot_emb,
            example_mask=example_mask,
            detach_predictor=True,
        )

        slot_types = torch.cat([
            torch.zeros(self.num_fact_slots, dtype=torch.long, device=device),
            torch.ones(self.num_hyp_slots, dtype=torch.long, device=device),
        ], dim=0).unsqueeze(0).expand(B, -1)
        type_vecs = self.slot_type_emb(slot_types)

        step_outputs = []
        grad_start = max(0, T - self.grad_steps)

        for t_idx in range(T):
            need_grad = (not self.training) or (t_idx >= grad_start)
            hyp_prev = hyp_slots
            hyp_with_err = self.err_proj(torch.cat([hyp_slots, err_fb], dim=-1))
            ws_in = torch.cat([fact_slots, hyp_with_err], dim=1) + type_vecs
            ws_in[:, self.num_fact_slots :] = ws_in[:, self.num_fact_slots :] + self.hyp_slot_emb
            ws_out = self.relational_core(ws_in)

            fact_msg = ws_out[:, : self.num_fact_slots]
            hyp_msg = ws_out[:, self.num_fact_slots :]

            re_ctx, _ = self.fact_reattend(fact_msg, pair_flat, pair_flat, key_padding_mask=key_pad_mask)
            fact_slots = self.fact_gru(
                (fact_msg + re_ctx).reshape(B * self.num_fact_slots, D),
                fact_slots.reshape(B * self.num_fact_slots, D),
            ).reshape(B, self.num_fact_slots, D)

            hyp_cand = self.hyp_gru(
                hyp_msg.reshape(B * self.num_hyp_slots, D),
                hyp_prev.reshape(B * self.num_hyp_slots, D),
            ).reshape(B, self.num_hyp_slots, D)
            err_gate = torch.sigmoid(self.err_gate_proj(mean_err.detach().unsqueeze(-1)))
            hyp_slots = hyp_prev + err_gate * (hyp_cand - hyp_prev)

            hyp_for_pred = hyp_slots + 0.25 * self.hyp_slot_emb

            if not need_grad:
                _, mean_err, max_err, weights, err_fb = self._verify_hypotheses(
                    ex_feats,
                    examples_x,
                    examples_y,
                    hyp_for_pred,
                    example_mask=example_mask,
                    detach_predictor=True,
                )
                continue

            _, mean_err, max_err, weights, err_fb = self._verify_hypotheses(
                ex_feats,
                examples_x,
                examples_y,
                hyp_for_pred,
                example_mask=example_mask,
                detach_predictor=False,
            )
            q_pred = self._predict_query(q_feats, hyp_for_pred, weights)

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
            ], dim=-1)  # (B, 9)

            diag_feat = self.diag_proj(diag)
            mon_in = torch.cat([fact_slots.mean(dim=1), hyp_slots.mean(dim=1), diag_feat], dim=-1)
            mon_out = self.meta_monitor(mon_in)
            meta_logits = mon_out[:, :3]
            halt_logit = mon_out[:, 3]

            step_outputs.append({
                "logits": q_pred["mix_logits"],
                "mix_probs": q_pred["mix_probs"],
                "hyp_logits": q_pred["hyp_logits"],
                "hyp_weights": weights,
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
            })

        last = step_outputs[-1]
        raw_ood_score = last["min_ver_err"] + last["max_ex_ver_err"]
        ood_prob_score = 1.0 - torch.softmax(last["meta_logits"], dim=-1)[:, 0]

        return {
            "logits": last["logits"],
            "mix_probs": last["mix_probs"],
            "hyp_logits": last["hyp_logits"],
            "hyp_weights": last["hyp_weights"],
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
        weights = out["hyp_weights"]

        cand_feats = self.grid_encoder(cand_x)  # (B, M_cand, 25, D)
        scores = []
        for m in range(M_cand):
            pred = self._predict_query(cand_feats[:, m], hyp_for_pred, weights)
            scores.append(pred["js_mean"] + 0.5 * pred["js_max"])
        return torch.stack(scores, dim=1)  # (B, M_cand)
