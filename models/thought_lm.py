"""Unified ThoughtBox-Conditioned I/O Language Model (docs/designs/unified_protomind_plan.md v2.1 §4, §5.4).

Architecture:
- ProtoMindLM: Causal Transformer I/O model grown from scratch (no borrowed weights/tokenizer).
  Supports optional language-independent ThoughtBox prefix conditioning (n_prefix=4 slots):
  - When thought_prefix is None (Stage 2 pretraining / LM-only ablation), runs pure causal text modeling.
  - When thought_prefix is provided (Stage 4 integrated dialogue), attends to 4 ThoughtBox prefix tokens
    representing (epistemic_state, speech_act, polarity, concept_vec).
- ThoughtBoxEmbedder: Projects language-independent ThoughtBox signals into prefix tokens (zero-init out).
- WorkspaceProjector: Reads contextual hidden states from ProtoMindLM.encode_hidden() and outputs both
  discrete slot predictions (speech_act, polarity, entity/element spans) and straight-through continuous
  relaxations (Plan §4.4) with an MDL sparsity penalty so gradients flow end-to-end from speaking back
  into workspace projection.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.protomind_core import N_ACTS, N_STATES


class ThoughtBoxEmbedder(nn.Module):
    """Project language-independent ThoughtBox tuple + concept vector into `n_prefix` prefix tokens."""

    def __init__(self, d_model: int = 384, n_prefix: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_prefix = n_prefix
        self.state_emb = nn.Embedding(N_STATES, d_model)
        self.act_emb = nn.Embedding(N_ACTS, d_model)
        self.pol_emb = nn.Embedding(3, d_model)   # 0:-1 (negative), 1:0 (neutral/unknown), 2:+1 (positive)
        self.concept_proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, n_prefix * d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        # Match gentle initial injection scale so pretrained LM activations remain stable at step 0
        nn.init.normal_(self.mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)
        self.gate = nn.Parameter(torch.tensor(0.05))

    def forward(
        self,
        state_probs_or_ids: torch.Tensor,
        act_probs_or_ids: torch.Tensor,
        pol_probs_or_ids: torch.Tensor,
        concept_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Accept either integer ID tensors `(B,)` or probability distributions `(B, C)` (straight-through)."""
        if state_probs_or_ids.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            h_state = self.state_emb(state_probs_or_ids)
        else:
            h_state = state_probs_or_ids @ self.state_emb.weight

        if act_probs_or_ids.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            h_act = self.act_emb(act_probs_or_ids)
        else:
            h_act = act_probs_or_ids @ self.act_emb.weight

        if pol_probs_or_ids.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            h_pol = self.pol_emb(pol_probs_or_ids)
        else:
            h_pol = pol_probs_or_ids @ self.pol_emb.weight

        B = h_state.shape[0]
        if concept_vec is None:
            h_c = torch.zeros_like(h_state)
        else:
            h_c = self.concept_proj(concept_vec)
        fused = h_state + h_act + h_pol + h_c
        prefix = self.mlp(fused).view(B, self.n_prefix, self.d_model)
        return self.gate * self.out_norm(prefix) * (0.25 * math.sqrt(self.d_model))


class WorkspaceProjector(nn.Module):
    """Map hidden states of an utterance `H (B, T, D)` into innate workspace slot distributions (§4.4)."""

    def __init__(self, d_model: int = 384) -> None:
        super().__init__()
        self.d_model = d_model
        self.pool_q = nn.Linear(d_model, 1)
        self.act_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, N_ACTS))
        self.pol_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        self.entity_head = nn.Linear(d_model, 2)    # [start_logit, inside_logit]
        self.element_head = nn.Linear(d_model, 2)   # [start_logit, inside_logit]
        self.concept_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        B, T, _ = hidden.shape
        att_logits = self.pool_q(hidden).squeeze(-1)   # (B, T)
        if attention_mask is not None:
            att_logits = att_logits.masked_fill(~attention_mask.bool(), -1e9)
        att = torch.softmax(att_logits, dim=-1)
        pooled = torch.bmm(att.unsqueeze(1), hidden).squeeze(1)   # (B, D)

        act_logits = self.act_head(pooled)
        pol_logits = self.pol_head(pooled)
        entity_logits = self.entity_head(hidden)
        element_logits = self.element_head(hidden)

        # Attention-weighted concept vector focused on predicted entity + element positions
        span_scores = torch.sigmoid(entity_logits[..., 1]) + torch.sigmoid(element_logits[..., 1])
        if attention_mask is not None:
            span_scores = span_scores * attention_mask.float()
        span_w = span_scores / span_scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        concept_vec = self.concept_head(torch.bmm(span_w.unsqueeze(1), hidden).squeeze(1))
        return {
            "act_logits": act_logits,
            "pol_logits": pol_logits,
            "entity_logits": entity_logits,
            "element_logits": element_logits,
            "concept_vec": concept_vec,
        }

    @staticmethod
    def straight_through(logits: torch.Tensor, tau: float = 1.0, hard: bool = True) -> torch.Tensor:
        p = torch.softmax(logits / tau, dim=-1)
        if not hard:
            return p
        idx = p.argmax(dim=-1, keepdim=True)
        hard_oh = torch.zeros_like(p).scatter_(-1, idx, 1.0)
        return (hard_oh - p).detach() + p

    def soft_thought_inputs(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None,
                            tau: float = 1.0, hard: bool = True) -> dict[str, torch.Tensor]:
        out = self.forward(hidden, attention_mask=attention_mask)
        out["act_probs"] = self.straight_through(out["act_logits"], tau=tau, hard=hard)
        out["pol_probs"] = self.straight_through(out["pol_logits"], tau=tau, hard=hard)
        return out

    @staticmethod
    def mdl_sparsity_loss(probs_batch: torch.Tensor) -> torch.Tensor:
        """Entropy minimization + low batch dispersion penalty encouraging reuse of shared polarity/element codes."""
        ent = -(probs_batch * probs_batch.clamp_min(1e-8).log()).sum(dim=-1).mean()
        return ent


class ProtoMindLM(nn.Module):
    """ThoughtBox-conditioned causal Transformer language I/O backbone."""

    def __init__(self, n_vocab: int, d_model: int = 384, n_layers: int = 8, n_heads: int = 6,
                 ctx: int = 256, dropout: float = 0.1, n_prefix: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ctx = ctx
        self.dropout = dropout
        self.n_prefix = n_prefix

        self.emb = nn.Embedding(n_vocab, d_model)
        self.pos = nn.Embedding(ctx + n_prefix, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.pos.weight[ctx:].zero_()

        total_max = ctx + n_prefix
        self.register_buffer("mask", torch.triu(torch.full((total_max, total_max), float("-inf")), diagonal=1), persistent=False)

    def config(self) -> dict:
        return {
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "ctx": self.ctx,
            "dropout": self.dropout,
            "n_prefix": self.n_prefix,
        }

    def encode_hidden(self, x: torch.Tensor, thought_prefix: torch.Tensor | None = None) -> torch.Tensor:
        B, T = x.shape
        tok_h = self.emb(x) * math.sqrt(self.d_model)
        pos_tok = self.pos(torch.arange(T, device=x.device)).unsqueeze(0)
        if thought_prefix is None:
            h = self.blocks(tok_h + pos_tok, mask=self.mask[:T, :T], is_causal=True)
            return self.norm(h)
        P = thought_prefix.shape[1]
        pos_pre = self.pos(torch.arange(self.ctx, self.ctx + P, device=x.device)).unsqueeze(0)
        seq = torch.cat([thought_prefix + pos_pre, tok_h + pos_tok], dim=1)   # (B, P+T, D)
        h = self.blocks(seq, mask=self.mask[:P + T, :P + T], is_causal=True)
        return self.norm(h[:, P:, :])

    def forward(self, x: torch.Tensor, thought_prefix: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode_hidden(x, thought_prefix=thought_prefix))

    def loss(self, x: torch.Tensor, loss_mask: torch.Tensor | None = None,
             thought_prefix: torch.Tensor | None = None, reduction: str = "mean") -> torch.Tensor:
        logits = self.forward(x[:, :-1], thought_prefix=thought_prefix)
        tgt = x[:, 1:]
        per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
        if loss_mask is None:
            if reduction == "none":
                return per_tok.mean(dim=-1)
            return per_tok.mean()
        m = loss_mask[:, 1:].to(per_tok.dtype)
        if reduction == "none":
            return (per_tok * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
        return (per_tok * m).sum() / m.sum().clamp_min(1.0)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        device: torch.device,
        *,
        max_new_tokens: int = 96,
        thought_prefix: torch.Tensor | None = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.22,
        no_repeat_ngram_size: int = 3,
        stop_ids: set[int] | None = None,
    ) -> list[int]:
        was_training = self.training
        self.eval()
        ids = list(prompt_ids)
        gen: list[int] = []
        stop_ids = stop_ids or set()
        for _ in range(max_new_tokens):
            ctx_ids = ids[-self.ctx:]
            x = torch.tensor(ctx_ids, dtype=torch.long, device=device).unsqueeze(0)
            logits = self.forward(x, thought_prefix=thought_prefix)[0, -1].float()
            if repetition_penalty > 1.0:
                for tok in set(gen[-48:]):
                    if logits[tok] > 0:
                        logits[tok] /= repetition_penalty
                    else:
                        logits[tok] *= repetition_penalty

            # Language-independent n-gram blocking + triple-token repeat guard
            banned: set[int] = set()
            if no_repeat_ngram_size >= 2 and len(gen) >= no_repeat_ngram_size - 1:
                n = no_repeat_ngram_size
                suf = tuple(gen[-(n - 1):])
                for j in range(len(gen) - n + 1):
                    if tuple(gen[j:j + n - 1]) == suf:
                        banned.add(gen[j + n - 1])
            if len(gen) >= 2 and gen[-1] == gen[-2]:
                banned.add(gen[-1])
            banned.difference_update(stop_ids)
            if banned and len(banned) < logits.shape[-1]:
                cand_logits = logits.clone()
                cand_logits[list(banned)] = float("-inf")
                if torch.isfinite(cand_logits).any():
                    logits = cand_logits

            if temperature <= 0.0:
                nxt = int(logits.argmax().item())
            else:
                logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    keep = cum - sorted_p < top_p
                    keep[0] = True
                    filtered = sorted_p * keep.to(sorted_p.dtype)
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    choice = int(torch.multinomial(filtered, 1).item())
                    nxt = int(sorted_idx[choice].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())
            if nxt in stop_ids:
                break
            ids.append(nxt)
            gen.append(nxt)
            # Language-independent loop breaker across periods 1..6
            if any(
                len(gen) >= 3 * p and gen[-p:] == gen[-2 * p:-p] == gen[-3 * p:-2 * p]
                for p in range(1, 7)
            ):
                break
        if was_training:
            self.train()
        return gen

    @torch.no_grad()
    def score_continuation(
        self,
        prompt_ids: list[int],
        gen_ids: list[int],
        device: torch.device,
        *,
        thought_prefix: torch.Tensor | None = None,
    ) -> float:
        """Return exact length-normalized sequence log-probability of `gen_ids` given `prompt_ids`."""
        if not gen_ids:
            return -1e9
        seq = (prompt_ids + gen_ids)[-(self.ctx + 1):]
        n_gen = min(len(gen_ids), len(seq) - 1)
        if n_gen <= 0:
            return -1e9
        was_training = self.training
        self.eval()
        x = torch.tensor([seq], dtype=torch.long, device=device)
        logits = self.forward(x[:, :-1], thought_prefix=thought_prefix)[0, -n_gen:].float()
        log_probs = F.log_softmax(logits, dim=-1)
        targets = torch.tensor(seq[-n_gen:], dtype=torch.long, device=device)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        if was_training:
            self.train()
        return float(tok_lp.mean().item())
