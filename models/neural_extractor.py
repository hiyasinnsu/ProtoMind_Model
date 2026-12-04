"""Learned Neural Workspace Extractor reading frozen ProtoMindLM internal hidden states.

Maps contextual token states `(B, T, D_lm)` into the innate workspace schema (Principles #6):
- Speech act (`ACT_ASSERT` .. `ACT_INVITE`)
- Polarity (`-1, 0, +1`)
- Relation kind (`ATTR`, `IS_A`, `CAUSAL_POS`, `CAUSAL_NEG`)
- BIO token spans for Entity / Element(or Cause) / Target(or Effect)
- Continuous slot bottleneck verified via counterfactual polarity-flip regularization.

Zero external teachers or hardcoded lexical tables.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.protomind_core import (
    ACT_ASSERT,
    N_ACTS,
    REL_IS_A,
    Proposition,
)

TAG_O = 0
TAG_B_ENT = 1
TAG_I_ENT = 2
TAG_B_EL = 3
TAG_I_EL = 4
TAG_B_TGT = 5
TAG_I_TGT = 6
N_SPAN_TAGS = 7

REL_TYPE_ATTR = 0
REL_TYPE_IS_A = 1
REL_TYPE_CAUSAL_POS = 2
REL_TYPE_CAUSAL_NEG = 3
N_REL_TYPES = 4

POL_IDX_TO_VAL = (1, 0, -1)  # index 0 -> +1, index 1 -> 0, index 2 -> -1
POL_VAL_TO_IDX = {1: 0, 0: 1, -1: 2}


def compute_token_byte_spans(ids: list[int], vocab: Any, raw_text: str) -> list[tuple[int, int]]:
    """Return `(start_byte, end_byte)` per token ID inside `raw_text.encode('utf-8')`."""
    tb_list = getattr(vocab, "token_bytes", None)
    if tb_list is not None:
        spans: list[tuple[int, int]] = []
        pos = 0
        for tid in ids:
            b = tb_list[tid] if 0 <= tid < len(tb_list) else b""
            step = len(b)
            spans.append((pos, pos + step))
            pos += step
        return spans

    # Fallback for CharVocab tests
    spans_c: list[tuple[int, int]] = []
    pos = 0
    for tid in ids:
        s = vocab.itos[tid] if hasattr(vocab, "itos") and 0 <= tid < len(vocab.itos) else ""
        if s.startswith("<") and s.endswith(">"):
            s = ""
        step = len(s.encode("utf-8"))
        spans_c.append((pos, pos + step))
        pos += step
    return spans_c


def align_substrings_to_bio_tags(
    ids: list[int],
    vocab: Any,
    raw_text: str,
    *,
    ent_text: str = "",
    el_text: str = "",
    tgt_text: str = "",
) -> list[int]:
    """Align substring byte intervals cleanly to 7-class BIO token tags."""
    raw_bytes = raw_text.encode("utf-8")
    tok_spans = compute_token_byte_spans(ids, vocab, raw_text)
    tags = [TAG_O] * len(ids)

    def _find_interval(sub: str, min_start: int = 0) -> tuple[int, int] | None:
        sub_c = sub.strip()
        if not sub_c:
            return None
        sb = sub_c.encode("utf-8")
        idx = raw_bytes.find(sb, min_start)
        if idx < 0 and min_start > 0:
            idx = raw_bytes.find(sb)
        if idx < 0:
            idx = raw_text.lower().find(sub_c.lower())
            if idx >= 0:
                b0 = len(raw_text[:idx].encode("utf-8"))
                return (b0, b0 + len(raw_text[idx : idx + len(sub_c)].encode("utf-8")))
            return None
        return (idx, idx + len(sb))

    def _paint(interval: tuple[int, int] | None, b_tag: int, i_tag: int) -> int:
        if interval is None:
            return 0
        a, b = interval
        first = True
        for ti, (ts, te) in enumerate(tok_spans):
            if te <= ts:
                continue
            ov = min(b, te) - max(a, ts)
            if ov > 0 and (ov >= (te - ts) * 0.5 or tags[ti] == TAG_O):
                if tags[ti] == TAG_O:
                    tags[ti] = b_tag if first else i_tag
                    first = False
        return b

    ent_end = _paint(_find_interval(ent_text, 0), TAG_B_ENT, TAG_I_ENT)
    el_end = _paint(_find_interval(el_text, ent_end), TAG_B_EL, TAG_I_EL)
    _paint(_find_interval(tgt_text, max(ent_end, el_end)), TAG_B_TGT, TAG_I_TGT)
    return tags


def decode_bio_span_text(
    ids: list[int],
    tags: list[int],
    vocab: Any,
    b_tag: int,
    i_tag: int,
) -> str:
    """Reconstruct text surface from contiguous `(b_tag, i_tag)` token positions."""
    best_span: list[int] = []
    cur: list[int] = []
    for tid, tg in zip(ids, tags):
        if tg == b_tag:
            if len(cur) > len(best_span):
                best_span = cur
            cur = [tid]
        elif tg == i_tag:
            cur.append(tid)
        else:
            if len(cur) > len(best_span):
                best_span = cur
            cur = []
    if len(cur) > len(best_span):
        best_span = cur
    if not best_span:
        return ""
    return vocab.decode(best_span).strip()


def viterbi_decode_bio(span_logits: torch.Tensor) -> list[int]:
    """Exact 7-state BIO Viterbi decoder forbidding illegal `O -> I_*` & cross-type `I_Y` jumps."""
    if span_logits.ndim == 3:
        logits = span_logits[0].float().cpu()
    else:
        logits = span_logits.float().cpu()
    T = int(logits.size(0))
    if T == 0:
        return []
    neg_inf = -1e9
    allowed_prev = {
        TAG_O: (0, 1, 2, 3, 4, 5, 6),
        TAG_B_ENT: (0, 1, 2, 3, 4, 5, 6),
        TAG_I_ENT: (TAG_B_ENT, TAG_I_ENT),
        TAG_B_EL: (0, 1, 2, 3, 4, 5, 6),
        TAG_I_EL: (TAG_B_EL, TAG_I_EL),
        TAG_B_TGT: (0, 1, 2, 3, 4, 5, 6),
        TAG_I_TGT: (TAG_B_TGT, TAG_I_TGT),
    }
    dp = torch.full((T, N_SPAN_TAGS), neg_inf, dtype=torch.float32)
    bp = torch.zeros((T, N_SPAN_TAGS), dtype=torch.long)
    # Initial position cannot start with any `I_*` continuation tag
    for st in (TAG_O, TAG_B_ENT, TAG_B_EL, TAG_B_TGT):
        dp[0, st] = logits[0, st]
    for t in range(1, T):
        for st in range(N_SPAN_TAGS):
            prevs = allowed_prev[st]
            best_val = neg_inf
            best_p = 0
            for p_st in prevs:
                val = float(dp[t - 1, p_st].item())
                if val > best_val:
                    best_val = val
                    best_p = p_st
            dp[t, st] = best_val + logits[t, st]
            bp[t, st] = best_p
    path = [0] * T
    path[T - 1] = int(dp[T - 1].argmax().item())
    for t in range(T - 1, 0, -1):
        path[t - 1] = int(bp[t, path[t]].item())
    return path


class NeuralWorkspaceExtractor(nn.Module):
    """Bidirectional contextual extractor + counterfactual continuous slot bottleneck."""

    def __init__(
        self,
        d_model: int = 2048,
        hidden_dim: int = 384,
        slot_dim: int = 128,
        d_jepa: int = 256,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.slot_dim = int(slot_dim)
        self.d_jepa = int(d_jepa)
        self.n_layers = max(1, int(n_layers))

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
        )
        self.context_block = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=6,
            dim_feedforward=self.hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.extra_context_blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=self.hidden_dim,
                    nhead=6,
                    dim_feedforward=self.hidden_dim * 2,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(self.n_layers - 1)
            ]
        )
        self.pool_q = nn.Linear(self.hidden_dim, 1)
        self.act_head = nn.Linear(self.hidden_dim, N_ACTS)
        self.pol_head = nn.Linear(self.hidden_dim, 3)
        self.rel_head = nn.Linear(self.hidden_dim, N_REL_TYPES)
        self.span_head = nn.Linear(self.hidden_dim, N_SPAN_TAGS)

        # Continuous slot bottleneck enforcing causal dependency on polarity & slot vectors
        self.ent_slot_proj = nn.Linear(self.hidden_dim, self.slot_dim)
        self.el_slot_proj = nn.Linear(self.hidden_dim, self.slot_dim)
        self.pol_slot_emb = nn.Embedding(3, 32)
        self.rel_slot_emb = nn.Embedding(N_REL_TYPES, 32)
        bottleneck_in = self.slot_dim * 2 + 64
        self.slot_reconstructor = nn.Sequential(
            nn.Linear(bottleneck_in, self.d_jepa),
            nn.GELU(),
            nn.Linear(self.d_jepa, self.d_jepa),
        )
        self.cf_pol_probe = nn.Linear(self.d_jepa, 3)

    def config(self) -> dict[str, int]:
        return {
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "slot_dim": self.slot_dim,
            "d_jepa": self.d_jepa,
            "n_layers": self.n_layers,
        }

    def forward(
        self,
        lm_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = lm_hidden.shape
        dtype = self.pool_q.weight.dtype
        h = self.in_proj(lm_hidden.to(dtype))
        pad_mask = (~attention_mask.bool()) if attention_mask is not None else None
        h = self.context_block(h, src_key_padding_mask=pad_mask)
        for extra_blk in self.extra_context_blocks:
            h = extra_blk(h, src_key_padding_mask=pad_mask)

        att_logits = self.pool_q(h).squeeze(-1)
        if attention_mask is not None:
            att_logits = att_logits.masked_fill(~attention_mask.bool(), torch.finfo(att_logits.dtype).min)
        att = torch.softmax(att_logits, dim=-1)
        pooled = torch.bmm(att.unsqueeze(1), h).squeeze(1)

        act_logits = self.act_head(pooled)
        pol_logits = self.pol_head(pooled)
        rel_logits = self.rel_head(pooled)
        span_logits = self.span_head(h)

        # Soft span-weighted slot vectors
        span_probs = torch.softmax(span_logits, dim=-1)
        m_valid = (
            attention_mask.to(dtype)
            if attention_mask is not None
            else torch.ones((B, T), device=h.device, dtype=dtype)
        )
        w_ent = (span_probs[:, :, TAG_B_ENT] + span_probs[:, :, TAG_I_ENT]) * m_valid + 1e-4 * m_valid
        w_ent = w_ent / w_ent.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_el = (span_probs[:, :, TAG_B_EL] + span_probs[:, :, TAG_I_EL]) * m_valid + 1e-4 * m_valid
        w_el = w_el / w_el.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        z_ent = self.ent_slot_proj(torch.bmm(w_ent.unsqueeze(1), h).squeeze(1))
        z_el = self.el_slot_proj(torch.bmm(w_el.unsqueeze(1), h).squeeze(1))

        pol_probs = torch.softmax(pol_logits, dim=-1)
        rel_probs = torch.softmax(rel_logits, dim=-1)
        z_pol = pol_probs @ self.pol_slot_emb.weight
        z_rel = rel_probs @ self.rel_slot_emb.weight
        slot_cat = torch.cat([z_ent, z_el, z_pol, z_rel], dim=-1)
        recon_raw = self.slot_reconstructor(slot_cat)
        recon_latent = F.normalize(recon_raw, dim=-1, eps=1e-6)
        cf_pol_logits = self.cf_pol_probe(recon_raw)

        # Counterfactual polarity slot swap (idx 0=+1 <-> idx 2=-1, keep idx 1=0)
        pol_flipped = torch.stack([pol_probs[:, 2], pol_probs[:, 1], pol_probs[:, 0]], dim=-1)
        z_pol_cf = pol_flipped @ self.pol_slot_emb.weight
        slot_cat_cf = torch.cat([z_ent, z_el, z_pol_cf, z_rel], dim=-1)
        recon_cf_raw = self.slot_reconstructor(slot_cat_cf)
        recon_cf_latent = F.normalize(recon_cf_raw, dim=-1, eps=1e-6)
        cf_pol_logits_flipped = self.cf_pol_probe(recon_cf_raw)

        return {
            "act_logits": act_logits,
            "pol_logits": pol_logits,
            "rel_logits": rel_logits,
            "span_logits": span_logits,
            "recon_latent": recon_latent,
            "cf_pol_logits": cf_pol_logits,
            "recon_cf_latent": recon_cf_latent,
            "cf_pol_logits_flipped": cf_pol_logits_flipped,
        }

    @staticmethod
    def counterfactual_flip_loss(
        out: dict[str, torch.Tensor],
        pol_targets: torch.Tensor,
        *,
        min_cos_gap: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Enforce that flipping the polarity slot changes bottleneck latent & flips probe polarity."""
        non_neutral = pol_targets != 1
        if not bool(non_neutral.any().item()):
            zero = out["recon_latent"].new_zeros(())
            return zero, {"cf_loss": 0.0, "cf_flip_acc": 1.0}
        # Probe on original bottleneck matches true polarity
        probe_loss = F.cross_entropy(out["cf_pol_logits"], pol_targets)
        flipped_targets = 2 - pol_targets[non_neutral]
        cf_probe_loss = F.cross_entropy(out["cf_pol_logits_flipped"][non_neutral], flipped_targets)
        cos_sim = (out["recon_latent"][non_neutral] * out["recon_cf_latent"][non_neutral]).sum(dim=-1)
        dist_pen = (cos_sim - (1.0 - min_cos_gap)).clamp_min(0.0).mean()
        loss = 0.5 * probe_loss + 0.5 * cf_probe_loss + dist_pen
        with torch.no_grad():
            flip_acc = float(
                (out["cf_pol_logits_flipped"][non_neutral].argmax(dim=-1) == flipped_targets).float().mean().item()
            )
        return loss, {"cf_loss": float(loss.item()), "cf_flip_acc": flip_acc}

    @staticmethod
    def contrastive_polarity_loss(
        pol_logits_pos: torch.Tensor,
        pol_logits_neg: torch.Tensor,
        *,
        margin: float = 0.5,
    ) -> torch.Tensor:
        """Margin contrastive loss pushing positive vs negative pair polarity margins apart."""
        if pol_logits_pos.numel() == 0 or pol_logits_neg.numel() == 0:
            return pol_logits_pos.new_zeros(())
        p_pos = torch.softmax(pol_logits_pos.float(), dim=-1)
        p_neg = torch.softmax(pol_logits_neg.float(), dim=-1)
        score_pos = p_pos[:, 0] - p_pos[:, 2]  # idx 0=+1, idx 2=-1
        score_neg = p_neg[:, 0] - p_neg[:, 2]
        return F.relu(margin - (score_pos - score_neg)).mean()

    @torch.no_grad()
    def decode_clause(
        self,
        clause_text: str,
        vocab: Any,
        lm: nn.Module,
        device: torch.device,
    ) -> dict[str, Any]:
        """Decode one clause into structured workspace slots using frozen LM hidden states."""
        clean = clause_text.strip()
        if not clean:
            return {"act": ACT_ASSERT, "polarity": 0, "rel_type": REL_TYPE_ATTR, "ent": "", "el": "", "tgt": "", "confidence": 0.0}
        ids = vocab.encode(clean)
        if not ids:
            return {"act": ACT_ASSERT, "polarity": 0, "rel_type": REL_TYPE_ATTR, "ent": "", "el": "", "tgt": "", "confidence": 0.0}
        ctx_lim = int(getattr(lm, "ctx", 512))
        ids = ids[:ctx_lim]
        x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        h = lm.encode_hidden(x)
        out = self.forward(h)
        act_probs = torch.softmax(out["act_logits"][0].float(), dim=-1)
        pol_probs = torch.softmax(out["pol_logits"][0].float(), dim=-1)
        rel_probs = torch.softmax(out["rel_logits"][0].float(), dim=-1)
        act_idx = int(act_probs.argmax().item())
        pol_idx = int(pol_probs.argmax().item())
        rel_idx = int(rel_probs.argmax().item())
        span_tags = viterbi_decode_bio(out["span_logits"][0])

        ent_txt = decode_bio_span_text(ids, span_tags, vocab, TAG_B_ENT, TAG_I_ENT)
        el_txt = decode_bio_span_text(ids, span_tags, vocab, TAG_B_EL, TAG_I_EL)
        tgt_txt = decode_bio_span_text(ids, span_tags, vocab, TAG_B_TGT, TAG_I_TGT)
        conf = float((act_probs.max().item() + pol_probs.max().item() + rel_probs.max().item()) / 3.0)
        return {
            "act": act_idx,
            "polarity": POL_IDX_TO_VAL[pol_idx],
            "rel_type": rel_idx,
            "ent": ent_txt,
            "el": el_txt,
            "tgt": tgt_txt,
            "confidence": conf,
        }

    @torch.no_grad()
    def extract_propositions_and_causal(
        self,
        text: str,
        stat_extractor: Any,
        vocab: Any,
        lm: nn.Module,
        device: torch.device,
        *,
        speaker_id: int = 0,
        turn_id: int = 0,
        doc_id: str = "chat",
    ) -> tuple[list[Proposition], list[tuple[str, int, str, int]], list[dict[str, Any]]]:
        """Extract `Proposition`s and causal edges `(src_surf, src_pol, dst_surf, dst_pol)` from text."""
        props: list[Proposition] = []
        causal_edges: list[tuple[str, int, str, int]] = []
        raw_preds: list[dict[str, Any]] = []
        split_sents_kp = getattr(stat_extractor, "split_sentences_keep_punct", None)
        sents = [s for s in split_sents_kp(text) if s.strip()] if callable(split_sents_kp) else stat_extractor.split_sentences(text)
        if not sents:
            sents = stat_extractor.split_sentences(text)
        split_clauses_fn = getattr(stat_extractor, "split_clauses", None)
        anaph_set = {
            p.lower()
            for p in getattr(getattr(stat_extractor, "stats", None), "anaphoric_pronouns", [])
            if p
        }
        prev_ent_s = ""

        for s_idx, sent in enumerate(sents):
            clauses = [c.strip() for c in split_clauses_fn(sent) if c.strip()] if callable(split_clauses_fn) else [sent]
            if not clauses:
                clauses = [sent]

            if len(clauses) >= 2:
                sent_pred = self.decode_clause(sent, vocab, lm, device)
                sent_rel = int(sent_pred["rel_type"])
                s_ent = sent_pred["ent"].strip(" 。、.,?!\"'「」")
                s_el = sent_pred["el"].strip(" 。、.,?!\"'「」")
                s_tgt = sent_pred["tgt"].strip(" 。、.,?!\"'「」")
                if sent_rel in (REL_TYPE_CAUSAL_POS, REL_TYPE_CAUSAL_NEG) and s_ent and (s_el or s_tgt):
                    causal_edges.append((s_ent, 1, s_el or s_tgt, (-1 if sent_rel == REL_TYPE_CAUSAL_NEG else 1)))

            for cl in clauses:
                pred = self.decode_clause(cl, vocab, lm, device)
                pred["sentence"] = sent
                pred["clause"] = cl
                raw_preds.append(pred)

                rel_type = int(pred["rel_type"])
                ent_s = pred["ent"].strip(" 。、.,?!\"'「」")
                el_s = pred["el"].strip(" 。、.,?!\"'「」")
                tgt_s = pred["tgt"].strip(" 。、.,?!\"'「」")
                pol = int(pred["polarity"])
                act = int(pred["act"])

                if len(clauses) == 1 and rel_type in (REL_TYPE_CAUSAL_POS, REL_TYPE_CAUSAL_NEG) and ent_s and (el_s or tgt_s):
                    causal_edges.append((ent_s, 1, el_s or tgt_s, (-1 if rel_type == REL_TYPE_CAUSAL_NEG else 1)))
                    continue

                if (not ent_s or ent_s.lower() in anaph_set) and prev_ent_s and (el_s or tgt_s):
                    ent_s = prev_ent_s
                elif ent_s and ent_s.lower() not in anaph_set and stat_extractor._is_valid_concept_surface(ent_s):
                    prev_ent_s = ent_s

                if rel_type == REL_TYPE_IS_A and ent_s and (tgt_s or el_s):
                    cat_s = tgt_s or el_s
                    ent_id = stat_extractor._get_or_create_concept(ent_s.lower()) if stat_extractor._is_valid_concept_surface(ent_s) else None
                    tgt_id = stat_extractor._get_or_create_concept(cat_s.lower()) if stat_extractor._is_valid_concept_surface(cat_s) else None
                    if ent_id is not None and tgt_id is not None:
                        props.append(Proposition(
                            speech_act=act if act in (0, 1, 2, 4) else ACT_ASSERT,
                            entity_id=ent_id,
                            element_id=REL_IS_A,
                            polarity=(0 if act in (1, 2) and pol > 0 else (pol or 1)),
                            target_entity_id=tgt_id,
                            speaker_id=speaker_id,
                            turn_id=turn_id,
                            doc_id=doc_id,
                            raw_text=sent,
                            sent_idx=s_idx,
                        ))
                    continue

                if ent_s and el_s:
                    ent_id = stat_extractor._get_or_create_concept(ent_s.lower()) if stat_extractor._is_valid_concept_surface(ent_s) else None
                    stem, el_surf, pol_c = stat_extractor.canonical_element_surface(el_s)
                    if not stem:
                        stem = el_s.lower()
                    if not el_surf:
                        el_surf = el_s
                    eff_pol = pol if pol != 0 else pol_c
                    if act in (1, 2) and eff_pol > 0:
                        eff_pol = 0
                    el_id = stat_extractor._register_element_with_tokens(stem, el_surf, pol=(1 if eff_pol == 0 else eff_pol), raw_pred=el_s)
                    props.append(Proposition(
                        speech_act=act,
                        entity_id=ent_id,
                        element_id=el_id,
                        polarity=eff_pol,
                        speaker_id=speaker_id,
                        turn_id=turn_id,
                        doc_id=doc_id,
                        raw_text=sent,
                        surface_element=el_surf,
                        sent_idx=s_idx,
                    ))
        return props, causal_edges, raw_preds
