"""Phase 10 (Task 10-3): Pure-neural SituationLangAbstractor (`models/situation_language.py`).

Zero regex, zero keyword dictionaries, zero exact slot name matching (`find_by_name` unused),
zero pretrained weights. Uses a 3-layer from-scratch character Transformer with learned
salience attention pooling to ignore irrelevant situational fluff and project directly to
Phase 9 `R^96` associative memory coordinates.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from env_graph.situation_language import encode_situation_text
from models.associative_memory import AssociativeMemorySpace
from models.scene_abstractor import SceneAbstractor, _eval_hyp_high_conf, pack_salient_graph


class SituationLangAbstractor(nn.Module):
    """From-scratch char Transformer with salience attention pooling -> `R^96` memory coord."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        d_sub: int = 32,
        max_len: int = 128,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.d_sub = d_sub
        self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        # Dual learned salience attention heads (suppress situational fluff, attend causal clauses)
        self.sal_pool_1 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.sal_pool_2 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.proj_pre = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.proj_delta = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))
        self.proj_struct = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_sub))

    def forward(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        B, L = token_ids.shape
        pad_mask = token_ids == 0
        x = self.char_emb(token_ids) + self.pos_emb[:, :L, :]
        h = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        valid = (~pad_mask).float().unsqueeze(-1)
        h_mean = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        w1 = F.softmax(self.sal_pool_1(h).squeeze(-1).masked_fill(pad_mask, -1e9), dim=-1).unsqueeze(-1)
        w2 = F.softmax(self.sal_pool_2(h).squeeze(-1).masked_fill(pad_mask, -1e9), dim=-1).unsqueeze(-1)
        h_sal1 = (h * w1).sum(dim=1)
        h_sal2 = (h * w2).sum(dim=1)
        rep = torch.cat([h_mean, h_sal1, h_sal2], dim=-1)

        e_pre = F.normalize(self.proj_pre(rep), dim=-1)
        e_delta = F.normalize(self.proj_delta(rep), dim=-1)
        e_struct = F.normalize(self.proj_struct(rep), dim=-1)
        coord = torch.cat([e_pre, e_delta, e_struct], dim=-1) / math.sqrt(3.0)
        return {
            "e_pre": e_pre,
            "e_delta": e_delta,
            "e_struct": e_struct,
            "coord": coord,
        }


@torch.no_grad()
def query_situation_top_k(
    sit_net: SituationLangAbstractor,
    mem: AssociativeMemorySpace,
    vocab: dict[str, int],
    text: str,
    device: torch.device,
    top_k: int = 5,
    max_len: int = 128,
) -> tuple[list[int], list[float], bool]:
    ids, trunc = encode_situation_text(text, vocab, max_len=max_len)
    t_ids = torch.tensor([ids], dtype=torch.long, device=device)
    out = sit_net(t_ids)
    idxs, vals = mem.distance_search(out["coord"][0], top_k=top_k, weights=(1.0, 1.0, 1.0))
    return [int(i) for i in idxs.tolist()], [float(v) for v in vals.tolist()], trunc


@torch.no_grad()
def query_situation_to_raw_scene(
    sit_net: SituationLangAbstractor,
    vocab: dict[str, int],
    text: str,
    abstractor: SceneAbstractor,
    mem: AssociativeMemorySpace,
    qx_obs: torch.Tensor,
    qe_x: torch.Tensor,
    qm_obs: torch.Tensor,
    sx_obs: torch.Tensor | None = None,
    sy_obs: torch.Tensor | None = None,
    se_x: torch.Tensor | None = None,
    se_y: torch.Tensor | None = None,
    sm_obs: torch.Tensor | None = None,
    device: torch.device | None = None,
    max_len: int = 128,
    top_k: int = 10,
    tau_conf: float = 0.78,
) -> dict[str, Any]:
    """Abstract verbose noisy Japanese + cluttered query scene (with optional visual support verification)."""
    dev = device if device is not None else mem.dev
    ids, trunc = encode_situation_text(text, vocab, max_len=max_len)
    t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    out_l = sit_net(t_ids)
    idxs, vals = mem.distance_search(out_l["coord"][0], top_k=top_k, weights=(1.0, 1.0, 1.0))
    top_ids = [int(i) for i in idxs.tolist()]
    top_scores = [float(v) for v in vals.tolist()]

    # Abstract cluttered single-frame query board(s)
    qx_b = qx_obs.unsqueeze(0) if qx_obs.ndim == 2 else qx_obs
    qe_b = qe_x.unsqueeze(0) if qe_x.ndim == 3 else qe_x
    qm_b = qm_obs.unsqueeze(0) if qm_obs.ndim == 1 else qm_obs
    fq = abstractor.encode_scene(qx_b.to(dev), qe_b.to(dev), qm_b.to(dev))
    qx_l, qe_l, qm_l, q_sels = [], [], [], []
    for q in range(qx_b.shape[0]):
        pk = pack_salient_graph(fq["node_logits"][q], fq["edge_logits"][q], fq["sal_logits"][q], qm_b[q].to(dev))
        qx_l.append(pk["nodes"]); qe_l.append(pk["edges"]); qm_l.append(pk["mask"]); q_sels.append(pk["sel_indices"])
    qx_hat, qe_hat, qm_hat = torch.stack(qx_l), torch.stack(qe_l), torch.stack(qm_l)

    chosen_mem_id = top_ids[0]
    if sx_obs is not None and sy_obs is not None and se_x is not None and se_y is not None and sm_obs is not None:
        sx_b = sx_obs.unsqueeze(0) if sx_obs.ndim == 2 else sx_obs
        sy_b = sy_obs.unsqueeze(0) if sy_obs.ndim == 2 else sy_obs
        sex_b = se_x.unsqueeze(0) if se_x.ndim == 3 else se_x
        sey_b = se_y.unsqueeze(0) if se_y.ndim == 3 else se_y
        sm_b = sm_obs.unsqueeze(0) if sm_obs.ndim == 1 else sm_obs
        fp = abstractor.forward_pair(sx_b.to(dev), sy_b.to(dev), sex_b.to(dev), sey_b.to(dev), sm_b.to(dev))
        sx_l, sy_l, se_l, sm_l, py_l, px_l = [], [], [], [], [], []
        for k in range(sx_b.shape[0]):
            pkx = pack_salient_graph(fp["nx_p"][k], fp["e_p"][k], fp["sal_p"][k], sm_b[k].to(dev))
            sel = pkx["sel_indices"]
            idx_t = torch.tensor(sel, dtype=torch.long, device=dev)
            p_sy = torch.softmax(fp["ny_p"][k][idx_t], dim=-1)
            sy_k = torch.zeros_like(pkx["nodes"]); py_k = torch.zeros_like(pkx["p_nodes"])
            sy_k[: len(sel)] = p_sy.argmax(dim=-1)
            py_k[: len(sel)] = p_sy
            sx_l.append(pkx["nodes"]); sy_l.append(sy_k); se_l.append(pkx["edges"]); sm_l.append(pkx["mask"])
            px_l.append(pkx["p_nodes"]); py_l.append(py_k)
        sx_h, sy_h, se_h, sm_h = torch.stack(sx_l), torch.stack(sy_l), torch.stack(se_l), torch.stack(sm_l)
        px_h, py_h = torch.stack(px_l), torch.stack(py_l)
        node_xc = px_h.max(dim=-1).values.min(dim=-1, keepdim=True).values
        conf_cell = torch.minimum(node_xc, py_h.max(dim=-1).values)
        sm_cell = sm_h.unsqueeze(-1).expand_as(conf_cell)
        hc = (conf_cell >= tau_conf) & sm_cell
        if int(hc.sum().item()) == 0:
            hc = sm_cell
        w_cell = torch.where(hc, torch.where((sx_h != sy_h) & hc, torch.full_like(conf_cell, 3.0), torch.ones_like(conf_cell)), torch.where(sm_cell, torch.full_like(conf_cell, 0.25), torch.zeros_like(conf_cell)))

        cand_hyps = [mem.entries[i].hypothesis for i in top_ids]
        best_key = None
        for k_idx, h in enumerate(cand_hyps):
            if h.kind in ("atomic", "compound"):
                mm_h, ce_h, _ = _eval_hyp_high_conf(mem.vs, h, sx_h, sy_h, se_h, sm_h, py_h, hc, w_cell)
            else:
                mms, ces = mem._eval_hyps_support_error([h], sx_h, sy_h, se_h, sm_h)
                mm_h, ce_h = mms[0], ces[0]
            # Tie-break clean candidates by language cosine similarity!
            key = (mm_h, ce_h >= 0.08, -top_scores[k_idx], ce_h)
            if best_key is None or key < best_key:
                best_key = key
                chosen_mem_id = top_ids[k_idx]

    hyp = mem.entries[chosen_mem_id].hypothesis
    pred_qy = mem.vs.rollout_hypotheses([hyp], qx_hat, qe_hat, qm_hat)[0]
    return {
        "mem_id": chosen_mem_id,
        "top_k_ids": top_ids,
        "pred_qy": pred_qy,
        "q_sels": q_sels,
        "truncated": trunc,
    }
