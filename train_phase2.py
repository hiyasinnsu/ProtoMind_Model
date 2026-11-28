"""Training script for Phase 2 (`ConceptWorld`): Stage A (`episode`) & Stage B (`session`).

GTX 1660 SUPER thermal/VRAM safe:
- Strictly FP32 (`dropout=0.0`)
- Batch-bounded (`batch_size=32` episode, `batch_size=16` session)
- `epoch_cooldown_sec=1.5` + `torch.cuda.empty_cache()` after every epoch
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from config import ModelConfigV2, TrainConfigV2
from env_graph.generator import META_AMBIGUOUS, META_CONTRADICTORY, META_SOLVABLE, ROLE_RECALL
from evaluate import compute_meta_metrics
from models.baseline_graph import BaselineGraphTransformer
from models.graph_common import (
    graph_ce_loss,
    graph_exact_accuracy,
    predict_graph_from_logits,
)
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed


def build_phase2_model(model_name: str, cfg: ModelConfigV2, device: torch.device):
    if model_name == "baseline_graph":
        return BaselineGraphTransformer(cfg).to(device)
    if model_name == "protomind_v2":
        return ProtoMindV2(cfg).to(device)
    raise ValueError(f"Unknown model_name={model_name}")


def _to_device_batch(data: dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            t = v[idx].to(device)
            if t.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32):
                t = t.long()
            out[k] = t
    return out


def compute_episode_loss(
    model_name: str,
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    tr_cfg: TrainConfigV2,
    jsd_scale: float = 1.0,
    induct_warmup: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    meta_label = batch["meta_label"].long()
    meta_loss = F.cross_entropy(out["meta_logits"], meta_label)
    is_solv = (meta_label == META_SOLVABLE)

    if induct_warmup:
        # Induction warmup (Gate #6, applied identically to BOTH models): first epochs train only
        # rule induction + execution on SOLVABLE episodes (query CE, plus support verification CE
        # for ProtoMindV2). Meta / MCL / JSD / diversity terms are switched on afterwards.
        if is_solv.any():
            q_loss = graph_ce_loss(
                out["query_logits"][is_solv], batch["query_y"][is_solv],
                batch["query_x"][is_solv], batch["query_mask"][is_solv],
                change_weight=tr_cfg.change_weight, unchg_weight=tr_cfg.unchg_weight,
            )
            v_loss = out["hyp_errs"][is_solv].min(dim=-1).values.mean() if "hyp_errs" in out else q_loss * 0.0
        else:
            q_loss = out["query_logits"].sum() * 0.0
            v_loss = q_loss
        total = tr_cfg.query_weight * q_loss + tr_cfg.verify_weight * v_loss
        return total, {
            "total": float(total.item()),
            "query": float(q_loss.item()),
            "meta": float(meta_loss.item()),
            "verify": float(v_loss.item()),
            "jsd_loss": 0.0,
        }

    if model_name == "baseline_graph":
        if is_solv.any():
            q_loss = graph_ce_loss(
                out["query_logits"][is_solv],
                batch["query_y"][is_solv],
                batch["query_x"][is_solv],
                batch["query_mask"][is_solv],
                change_weight=tr_cfg.change_weight,
                unchg_weight=tr_cfg.unchg_weight,
            )
        else:
            q_loss = out["query_logits"].sum() * 0.0
        total = tr_cfg.query_weight * q_loss + tr_cfg.meta_weight * meta_loss
        return total, {
            "total": float(total.item()),
            "query": float(q_loss.item()),
            "meta": float(meta_loss.item()),
            "verify": 0.0,
            "jsd_loss": 0.0,
        }

    # ProtoMindV2 losses
    is_ambig = (meta_label == META_AMBIGUOUS)
    is_cons = is_solv | is_ambig
    if is_cons.any():
        hyp_errs = out["hyp_errs"][is_cons]
        v_loss = (0.5 * hyp_errs.mean(dim=-1) + 0.5 * hyp_errs.min(dim=-1).values).mean()
    else:
        v_loss = meta_loss * 0.0

    # Per-hypothesis query CE + Multiple Choice Learning (MCL) for AMBIGUOUS
    hyp_q_logits = out["hyp_q_logits"]  # (B, M, N, 4, C)
    B, M = hyp_q_logits.shape[:2]
    qx_exp = batch["query_x"].unsqueeze(1).expand(-1, M, -1, -1)
    qy1_exp = batch["query_y"].unsqueeze(1).expand(-1, M, -1, -1)
    alt_qy = batch.get("alt_query_y", batch["query_y"])
    qy2_exp = alt_qy.unsqueeze(1).expand(-1, M, -1, -1)
    qm_exp = batch["query_mask"].unsqueeze(1).expand(-1, M, -1)

    d1 = graph_ce_loss(
        hyp_q_logits, qy1_exp, qx_exp, qm_exp,
        change_weight=tr_cfg.change_weight, unchg_weight=tr_cfg.unchg_weight, reduction="none",
    )  # (B, M)
    d2 = graph_ce_loss(
        hyp_q_logits, qy2_exp, qx_exp, qm_exp,
        change_weight=tr_cfg.change_weight, unchg_weight=tr_cfg.unchg_weight, reduction="none",
    )  # (B, M)
    l_mix = graph_ce_loss(
        out["query_logits"], batch["query_y"], batch["query_x"], batch["query_mask"],
        change_weight=tr_cfg.change_weight, unchg_weight=tr_cfg.unchg_weight, reduction="none",
    )  # (B,)

    q_num = meta_loss * 0.0
    if is_solv.any():
        pw = out["pred_weights"][is_solv]
        d1_s = d1[is_solv]
        l_solv = 0.5 * l_mix[is_solv] + 0.25 * (pw * d1_s).sum(dim=-1) + 0.25 * d1_s.mean(dim=-1)
        q_num = q_num + l_solv.sum()
    if is_ambig.any():
        diag_inf = torch.eye(M, device=d1.device).unsqueeze(0) * 1e9
        d1_a, d2_a = d1[is_ambig], d2[is_ambig]
        pair_cost = d1_a.unsqueeze(2) + d2_a.unsqueeze(1) + diag_inf
        best_pair = 0.5 * pair_cost.amin(dim=(1, 2))
        nearest_each = torch.minimum(d1_a, d2_a).mean(dim=-1)
        l_amb = 0.7 * best_pair + 0.3 * nearest_each
        q_num = q_num + l_amb.sum()
    q_loss = q_num / float(max(1, int(is_cons.sum().item())))

    # Weighted JSD diversity shaping on (js_mean, js_max) scaled by jsd_scale
    jsd_loss = meta_loss * 0.0
    if is_ambig.any():
        jsd_loss = jsd_loss + tr_cfg.jsd_margin_weight * F.relu(tr_cfg.jsd_margin - out["js_max"][is_ambig]).mean()
    if is_solv.any():
        jsd_loss = jsd_loss + tr_cfg.jsd_solv_weight * (
            out["js_mean"][is_solv] + 0.5 * out["js_max"][is_solv]
        ).mean()
    jsd_loss = jsd_loss * jsd_scale

    # Hypothesis slot diversity regularization
    h = F.normalize(out["hyp_slots"], dim=-1)
    gram = torch.bmm(h, h.transpose(1, 2))
    eye = torch.eye(M, device=h.device).unsqueeze(0)
    l_div_per = ((gram * (1.0 - eye)) ** 2).sum(dim=(1, 2)) / float(max(1, M * (M - 1)))
    div_loss = (0.7 * l_div_per[is_ambig].mean() + 0.3 * l_div_per.mean()) if is_ambig.any() else l_div_per.mean()

    total = (
        tr_cfg.query_weight * q_loss
        + tr_cfg.meta_weight * meta_loss
        + tr_cfg.verify_weight * v_loss
        + jsd_loss
        + tr_cfg.div_weight * div_loss
    )
    return total, {
        "total": float(total.item()),
        "query": float(q_loss.item()),
        "meta": float(meta_loss.item()),
        "verify": float(v_loss.item()),
        "jsd_loss": float(jsd_loss.item()),
    }


def compute_session_loss(
    outputs: list[dict[str, torch.Tensor]],
    sess_batch: dict[str, torch.Tensor],
    tr_cfg: TrainConfigV2,
) -> tuple[torch.Tensor, dict[str, float]]:
    L = len(outputs)
    meta_losses = []
    q_solv_losses = []
    q_recall_losses = []
    v_losses = []
    w_losses = []
    jsd_losses = []
    rg_losses = []

    for t in range(L):
        out_t = outputs[t]
        meta_t = sess_batch["meta_label"][:, t].long()
        role_t = sess_batch["ep_role"][:, t].long()

        meta_losses.append(F.cross_entropy(out_t["meta_logits"], meta_t))

        is_solv = (meta_t == META_SOLVABLE)
        is_ambig = (meta_t == META_AMBIGUOUS)
        is_contra = (meta_t == META_CONTRADICTORY)
        is_recall = (role_t == ROLE_RECALL)

        if is_solv.any():
            q_solv_losses.append(graph_ce_loss(
                out_t["query_logits"][is_solv],
                sess_batch["query_y"][:, t][is_solv],
                sess_batch["query_x"][:, t][is_solv],
                sess_batch["query_mask"][:, t][is_solv],
                change_weight=tr_cfg.change_weight,
                unchg_weight=tr_cfg.unchg_weight,
            ))

        # Supervise RECALL query predictions through DynamicMemoryBank (upweighted for crisp memory routing)
        if is_recall.any():
            q_recall_losses.append(graph_ce_loss(
                out_t["query_logits"][is_recall],
                sess_batch["query_y"][:, t][is_recall],
                sess_batch["query_x"][:, t][is_recall],
                sess_batch["query_mask"][:, t][is_recall],
                change_weight=tr_cfg.change_weight,
                unchg_weight=tr_cfg.unchg_weight,
            ))

        is_cons = is_solv | is_ambig
        if is_cons.any():
            he = out_t["hyp_errs"][is_cons]
            v_losses.append((0.5 * he.mean(dim=-1) + 0.5 * he.min(dim=-1).values).mean())

        # Write gate supervision: write consistent non-ambiguous rules (SOLVABLE -> 1), reject CONTRADICTORY & AMBIGUOUS
        if "write_gate" in out_t:
            w_target = is_solv.float()
            w_pred = out_t["write_gate"].clamp(1e-5, 1.0 - 1e-5)
            w_losses.append(F.binary_cross_entropy(w_pred, w_target))

        # Read-gate self-supervision (design review 2026-11-20 (c)): open the gate only when the
        # memory-path prediction explains the query better than the intrinsic one. Uses query_y only
        # (no rule / role labels); CONTRADICTORY episodes are excluded because their query is unreliable.
        if "logp_int" in out_t and tr_cfg.read_gate_weight > 0:
            rg_sel = (out_t["has_mem"] > 0.5) & ~is_contra
            if rg_sel.any():
                qy = sess_batch["query_y"][:, t][rg_sel]
                qx = sess_batch["query_x"][:, t][rg_sel]
                qm = sess_batch["query_mask"][:, t][rg_sel]
                with torch.no_grad():
                    ce_int = graph_ce_loss(out_t["logp_int"][rg_sel], qy, qx, qm,
                                           change_weight=tr_cfg.change_weight, unchg_weight=tr_cfg.unchg_weight,
                                           reduction="none")
                    ce_mem = graph_ce_loss(out_t["logp_mem"][rg_sel], qy, qx, qm,
                                           change_weight=tr_cfg.change_weight, unchg_weight=tr_cfg.unchg_weight,
                                           reduction="none")
                    rg_target = (ce_mem < ce_int).float()
                rg_pred = out_t["read_gate"][rg_sel].clamp(1e-5, 1.0 - 1e-5)
                rg_losses.append(F.binary_cross_entropy(rg_pred, rg_target))

        if is_ambig.any():
            jsd_losses.append(
                tr_cfg.jsd_margin_weight * F.relu(tr_cfg.jsd_margin - out_t["js_max"][is_ambig]).mean()
            )
        if is_solv.any():
            jsd_losses.append(
                tr_cfg.jsd_solv_weight * (out_t["js_mean"][is_solv] + 0.5 * out_t["js_max"][is_solv]).mean()
            )

    m_loss = torch.stack(meta_losses).mean()
    q_s = torch.stack(q_solv_losses).mean() if q_solv_losses else m_loss * 0.0
    q_r = torch.stack(q_recall_losses).mean() if q_recall_losses else m_loss * 0.0
    v_loss = torch.stack(v_losses).mean() if v_losses else m_loss * 0.0
    w_loss = torch.stack(w_losses).mean() if w_losses else m_loss * 0.0
    j_loss = torch.stack(jsd_losses).mean() if jsd_losses else m_loss * 0.0
    rg_loss = torch.stack(rg_losses).mean() if rg_losses else m_loss * 0.0

    total = (
        tr_cfg.query_weight * (q_s + 2.0 * q_r)
        + tr_cfg.meta_weight * m_loss
        + tr_cfg.verify_weight * v_loss
        + tr_cfg.write_gate_weight * w_loss
        + tr_cfg.read_gate_weight * rg_loss
        + j_loss
    )
    return total, {
        "total": float(total.item()),
        "q_solv": float(q_s.item()),
        "q_recall": float(q_r.item()),
        "meta": float(m_loss.item()),
        "w_loss": float(w_loss.item()),
        "rg_loss": float(rg_loss.item()),
    }


@torch.no_grad()
def eval_episode_val(
    model,
    model_name: str,
    val_data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    N = val_data["meta_label"].shape[0]
    y_true, y_pred = [], []
    solv_accs = []
    v_solv, v_con, j_solv, j_amb = [], [], [], []

    for s in range(0, N, batch_size):
        idx = torch.arange(s, min(N, s + batch_size))
        b = _to_device_batch(val_data, idx, device)
        out = model(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
        )
        m_true = b["meta_label"].cpu().numpy()
        m_pred = out["meta_logits"].argmax(dim=-1).cpu().numpy()
        y_true.append(m_true)
        y_pred.append(m_pred)

        q_pred = predict_graph_from_logits(out["query_logits"], b["query_mask"])
        acc_b = graph_exact_accuracy(q_pred, b["query_y"], b["query_mask"])
        solv_m = (b["meta_label"] == META_SOLVABLE)
        amb_m = (b["meta_label"] == META_AMBIGUOUS)
        con_m = (b["meta_label"] == META_CONTRADICTORY)

        if solv_m.any():
            solv_accs.append(acc_b[solv_m].cpu())
            v_solv.append(out["verify_err"][solv_m].cpu())
            j_solv.append(out["jsd"][solv_m].cpu())
        if amb_m.any():
            j_amb.append(out["jsd"][amb_m].cpu())
        if con_m.any():
            v_con.append(out["verify_err"][con_m].cpu())

    meta_res = compute_meta_metrics(np.concatenate(y_true), np.concatenate(y_pred))
    solv_acc = float(torch.cat(solv_accs).mean().item()) if solv_accs else 0.0
    return {
        "meta_f1": meta_res["meta_macro_f1"],
        "meta_acc": meta_res["meta_acc"],
        "solv_acc": solv_acc,
        "v_solv": float(torch.cat(v_solv).mean().item()) if v_solv else 0.0,
        "v_contra": float(torch.cat(v_con).mean().item()) if v_con else 0.0,
        "jsd_solv": float(torch.cat(j_solv).mean().item()) if j_solv else 0.0,
        "jsd_ambig": float(torch.cat(j_amb).mean().item()) if j_amb else 0.0,
    }


@torch.no_grad()
def eval_session_val(
    model: ProtoMindV2,
    sess_val: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 16,
    n_steps: int = 2,
) -> dict[str, float]:
    model.eval()
    N = sess_val["meta_label"].shape[0]
    recall_accs, solv_accs = [], []
    y_true, y_pred = [], []

    for s in range(0, N, batch_size):
        idx = torch.arange(s, min(N, s + batch_size))
        sb = _to_device_batch(sess_val, idx, device)
        outputs = model.forward_session(sb, n_steps=n_steps, use_memory=True, unprotected_write=False)
        for t, out_t in enumerate(outputs):
            mt = sb["meta_label"][:, t]
            rt = sb["ep_role"][:, t]
            qm = sb["query_mask"][:, t]
            qp = predict_graph_from_logits(out_t["query_logits"], qm)
            acc = graph_exact_accuracy(qp, sb["query_y"][:, t], qm)
            if (mt == META_SOLVABLE).any():
                solv_accs.append(acc[mt == META_SOLVABLE].cpu())
            if (rt == ROLE_RECALL).any():
                recall_accs.append(acc[rt == ROLE_RECALL].cpu())
            y_true.append(mt.cpu().numpy())
            y_pred.append(out_t["meta_logits"].argmax(dim=-1).cpu().numpy())

    meta_res = compute_meta_metrics(np.concatenate(y_true), np.concatenate(y_pred))
    return {
        "recall_acc": float(torch.cat(recall_accs).mean().item()) if recall_accs else 0.0,
        "solv_acc": float(torch.cat(solv_accs).mean().item()) if solv_accs else 0.0,
        "meta_f1": meta_res["meta_macro_f1"],
    }


def make_scheduler(optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        prog = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_episode_stage(args, m_cfg: ModelConfigV2, tr_cfg: TrainConfigV2, device: torch.device) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_data = torch.load(data_dir / "train.pt", weights_only=True)
    val_data = torch.load(data_dir / "val.pt", weights_only=True)

    if getattr(args, "init_ckpt", None):
        # Phase 2.5: fine-tune an existing episode checkpoint (its architecture flags win; CLI only overrides
        # options that were explicitly requested on the command line).
        init_payload = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        m_cfg = ModelConfigV2(**init_payload["model_config"])
        if getattr(args, "noise_attr", False):
            m_cfg.noise_attr = True
        if getattr(args, "noise_meta", False):
            m_cfg.noise_meta = True
        if getattr(args, "noise_reinduce_at", None) is not None:
            m_cfg.noise_reinduce_at = args.noise_reinduce_at
        if getattr(args, "noise_budget", None) is not None:
            m_cfg.noise_budget = args.noise_budget
        if getattr(args, "induct_warmup_epochs", None) is None:
            tr_cfg.induct_warmup_epochs = 0
            print("[init] induct_warmup_epochs -> 0 (fine-tuning from --init-ckpt)")
        model = build_phase2_model(args.model, m_cfg, device)
        missing, unexpected = model.load_state_dict(init_payload["model_state"], strict=False)
        assert not unexpected and all(k.startswith("meta_noise.") for k in missing), (missing, unexpected)
        print(f"[init] {args.init_ckpt} (new params: {missing})")
    else:
        model = build_phase2_model(args.model, m_cfg, device)
    lr = args.lr if args.lr is not None else tr_cfg.lr_ep
    bs = args.batch_size if args.batch_size is not None else tr_cfg.batch_size_ep
    epochs = args.epochs if args.epochs is not None else tr_cfg.epochs_ep
    noise_p = float(getattr(args, "noise_p", 0.0) or 0.0)
    tr_clean = tr_data
    if noise_p > 0:
        from env_graph.nuisance import add_support_nuisance
        noise_kinds = tuple(k for k in args.noise_kinds.split(",") if k)
        noise_rng = np.random.default_rng(args.seed + 7919)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tr_cfg.weight_decay)
    sched = make_scheduler(opt, epochs, tr_cfg.warmup_epochs)

    N = tr_data["meta_label"].shape[0]
    solv_idx = (tr_data["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
    best_score = -1.0

    for ep in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        warm = ep <= tr_cfg.induct_warmup_epochs
        if getattr(model, "noise_attr", False) or getattr(args, "noise_attr_start_epoch", 1) > 1:
            # Gate #17 schedule: noise attribution only from `noise_attr_start_epoch` on. Early in training the
            # predictor still says "no change" almost everywhere, so genuine rule changes would be written off as
            # noise and the verification signal would vanish (g25 first launch: val ID 0.26-0.33 vs 0.72-0.81 at ep 11).
            if hasattr(model, "noise_attr"):
                model.noise_attr = bool(m_cfg.noise_attr) and ep >= int(getattr(args, "noise_attr_start_epoch", 1))
        if noise_p > 0 and ep < int(getattr(args, "noise_start_epoch", 1)):
            tr_data = tr_clean  # curriculum: learn the clean world first (g25: noise from epoch 1 slowed learning)
        elif noise_p > 0:
            # Phase 2.5: fresh support noise every epoch on a random `noise_p` fraction of ALL episodes (every meta
            # class, so "a stray change" is not a shortcut to any label); labels and query targets are unchanged.
            _nz = add_support_nuisance(tr_clean, noise_rng, n_noisy_pairs=1, kinds=noise_kinds)
            _sel = torch.from_numpy(noise_rng.random(N) < noise_p).view(-1, 1, 1, 1)
            tr_data = dict(tr_clean)
            tr_data["support_y"] = torch.where(_sel, _nz["support_y"], tr_clean["support_y"])
        # Gate #7: warmup batches are drawn from SOLVABLE episodes only (both models)
        perm = solv_idx[torch.randperm(len(solv_idx))] if warm else torch.randperm(N)
        loss_sums: dict[str, float] = {}
        n_batches = 0
        ep_after = ep - tr_cfg.induct_warmup_epochs
        jsd_scale = min(1.0, max(0.0, float(ep_after - 1) / float(max(1, tr_cfg.jsd_warmup_epochs))))

        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            b = _to_device_batch(tr_data, idx, device)
            opt.zero_grad(set_to_none=True)
            out = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
            )
            loss, stats = compute_episode_loss(
                args.model, out, b, tr_cfg, jsd_scale=jsd_scale, induct_warmup=warm
            )
            if getattr(model, "edge_head", None) is not None and tr_cfg.edge_aux_weight > 0:
                l_aux = model.edge_recon_loss(b["query_x"], b["query_edges"], b["query_mask"])
                loss = loss + tr_cfg.edge_aux_weight * l_aux
                stats["edge_aux"] = float(l_aux.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg.grad_clip)
            opt.step()

            for k, v in stats.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v
            n_batches += 1

        sched.step()
        val_m = eval_episode_val(model, args.model, val_data, device, batch_size=bs)
        score = val_m["meta_f1"] + 0.6 * val_m["solv_acc"]
        avg_l = loss_sums["total"] / max(1, n_batches)

        print(
            f"[Ep {ep:02d}/{epochs}] loss={avg_l:.4f} | val_metaF1={val_m['meta_f1']:.4f} "
            f"solvAcc={val_m['solv_acc']:.4f} v=({val_m['v_solv']:.3f}/{val_m['v_contra']:.3f}) "
            f"jsd=({val_m['jsd_solv']:.3f}/{val_m['jsd_ambig']:.3f})"
        )

        ckpt = {
            "model_name": args.model,
            "stage": "episode",
            "epoch": ep,
            "model_config": m_cfg.__dict__,
            "model_state": model.state_dict(),
            "val_metrics": val_m,
        }
        atomic_save_checkpoint(ckpt, out_dir / "last.pt")
        # Meta head is untrained during warmup, so only select best.pt after warmup ends
        # best.pt only once the final configuration (incl. scheduled noise attribution) is active
        if (not warm) and ep >= int(getattr(args, "noise_attr_start_epoch", 1)) and score > best_score:
            best_score = score
            atomic_save_checkpoint(ckpt, out_dir / "best.pt")

        if device.type == "cuda":
            torch.cuda.empty_cache()
        if tr_cfg.epoch_cooldown_sec > 0 and ep < epochs:
            time.sleep(tr_cfg.epoch_cooldown_sec)


def train_session_stage(args, m_cfg: ModelConfigV2, tr_cfg: TrainConfigV2, device: torch.device) -> None:
    if args.model != "protomind_v2":
        raise ValueError("Session stage applies to protomind_v2")
    if not args.init_ckpt:
        raise ValueError("--init-ckpt is required for Stage B (--stage session)")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sess_tr = torch.load(data_dir / "sess_train.pt", weights_only=True)
    sess_val = torch.load(data_dir / "sess_val.pt", weights_only=True)
    ep_tr = torch.load(data_dir / "train.pt", weights_only=True)

    init_payload = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    # Rebuild the exact Stage A architecture (e.g. induct_pool) from the checkpoint's saved config
    m_cfg = ModelConfigV2(**init_payload["model_config"])
    model = ProtoMindV2(m_cfg).to(device)
    model.load_state_dict(init_payload["model_state"], strict=True)
    if args.mem_decay_init is not None:
        # Stage A never trains memory params, so the checkpoint carries the old init; reset it explicitly.
        with torch.no_grad():
            model.memory_bank.recency_decay.fill_(args.mem_decay_init)
        print(f"[Sess] recency_decay raw <- {args.mem_decay_init} "
              f"(softplus={float(F.softplus(model.memory_bank.recency_decay)):.3f}/step)")

    lr = args.lr if args.lr is not None else tr_cfg.lr_sess
    bs = args.batch_size if args.batch_size is not None else tr_cfg.batch_size_sess
    epochs = args.epochs if args.epochs is not None else tr_cfg.epochs_sess

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tr_cfg.weight_decay)
    sched = make_scheduler(opt, epochs, tr_cfg.warmup_epochs)

    N_sess = sess_tr["meta_label"].shape[0]
    N_ep = ep_tr["meta_label"].shape[0]
    best_score = -1.0
    noise_p = float(getattr(args, "noise_p", 0.0) or 0.0)
    ep_clean = ep_tr
    if noise_p > 0:
        from env_graph.nuisance import add_support_nuisance
        noise_kinds = tuple(k for k in args.noise_kinds.split(",") if k)
        noise_rng = np.random.default_rng(args.seed + 104729)

    for ep in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        if noise_p > 0:  # Phase 2.5: same support noise on the single-episode rehearsal batches as in Stage A
            _nz = add_support_nuisance(ep_clean, noise_rng, n_noisy_pairs=1, kinds=noise_kinds)
            _sel = torch.from_numpy(noise_rng.random(N_ep) < noise_p).view(-1, 1, 1, 1)
            ep_tr = dict(ep_clean)
            ep_tr["support_y"] = torch.where(_sel, _nz["support_y"], ep_clean["support_y"])
        perm = torch.randperm(N_sess)
        ep_perm = torch.randperm(N_ep)
        ep_ptr = 0
        loss_sums: dict[str, float] = {}
        n_batches = 0

        for s in range(0, N_sess, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            # Rehearsal batch (16 single episodes) for this optimizer step
            if ep_ptr + 16 > N_ep:
                ep_perm = torch.randperm(N_ep)
                ep_ptr = 0
            ep_idx = ep_perm[ep_ptr:ep_ptr + 16]
            ep_ptr += 16
            # Gradient accumulation (VRAM): split both the session batch and the rehearsal batch into
            # `sess_accum_steps` micro-batches; session and rehearsal losses are back-propagated separately
            # so their graphs are never held at the same time. accum=1 keeps the original batch composition.
            A = max(1, int(tr_cfg.sess_accum_steps))
            s_chunks = [c for c in idx.chunk(A) if len(c) > 0]
            e_chunks = [c for c in ep_idx.chunk(len(s_chunks)) if len(c) > 0]
            stats_acc: dict[str, float] = {}
            for ci, s_idx in enumerate(s_chunks):
                w = len(s_idx) / len(idx)
                sb = _to_device_batch(sess_tr, s_idx, device)
                outputs = model.forward_session(
                    sb, n_steps=tr_cfg.sess_eval_steps, use_memory=True, unprotected_write=False
                )
                sess_loss, stats = compute_session_loss(outputs, sb, tr_cfg)
                (w * sess_loss).backward()
                del outputs, sess_loss
                for k, v in stats.items():
                    stats_acc[k] = stats_acc.get(k, 0.0) + w * v

                e_idx = e_chunks[min(ci, len(e_chunks) - 1)]
                we = len(e_idx) / len(ep_idx)
                eb = _to_device_batch(ep_tr, e_idx, device)
                out_ep = model(
                    eb["support_x"], eb["support_y"], eb["support_edges"], eb["support_mask"],
                    eb["query_x"], eb["query_edges"], eb["query_mask"], use_memory=False,
                )
                ep_loss, _ = compute_episode_loss("protomind_v2", out_ep, eb, tr_cfg)
                rehearsal = 0.30 * ep_loss
                if getattr(model, "edge_head", None) is not None and tr_cfg.edge_aux_weight > 0:
                    rehearsal = rehearsal + 0.30 * tr_cfg.edge_aux_weight * model.edge_recon_loss(
                        eb["query_x"], eb["query_edges"], eb["query_mask"])
                (we * rehearsal).backward()
                del out_ep, ep_loss, rehearsal
            stats = stats_acc
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg.grad_clip)
            opt.step()

            for k, v in stats.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v
            n_batches += 1

        sched.step()
        val_m = eval_session_val(model, sess_val, device, batch_size=bs, n_steps=tr_cfg.sess_eval_steps)
        score = val_m["recall_acc"] + 0.5 * val_m["solv_acc"] + 0.5 * val_m["meta_f1"]
        print(
            f"[Sess {ep:02d}/{epochs}] loss={loss_sums['total']/max(1, n_batches):.4f} "
            f"q_rec={loss_sums['q_recall']/max(1, n_batches):.4f} "
            f"w_loss={loss_sums['w_loss']/max(1, n_batches):.4f} "
            f"rg_loss={loss_sums['rg_loss']/max(1, n_batches):.4f} | "
            f"val_recall={val_m['recall_acc']:.4f} val_solv={val_m['solv_acc']:.4f} "
            f"val_metaF1={val_m['meta_f1']:.4f}"
            + (f" | peak_vram={torch.cuda.max_memory_allocated() / 1024**3:.3f}GB" if device.type == "cuda" else "")
        )

        ckpt = {
            "model_name": "protomind_v2",
            "stage": "session",
            "epoch": ep,
            "model_config": m_cfg.__dict__,
            "model_state": model.state_dict(),
            "val_metrics": val_m,
        }
        atomic_save_checkpoint(ckpt, out_dir / "last.pt")
        if score > best_score:
            best_score = score
            atomic_save_checkpoint(ckpt, out_dir / "best.pt")

        if device.type == "cuda":
            torch.cuda.empty_cache()
        if tr_cfg.epoch_cooldown_sec > 0 and ep < epochs:
            time.sleep(tr_cfg.epoch_cooldown_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 ConceptWorld models")
    parser.add_argument("--model", type=str, required=True, choices=["baseline_graph", "protomind_v2"])
    parser.add_argument("--stage", type=str, default="episode", choices=["episode", "session"])
    parser.add_argument("--data-dir", type=str, default="data_graph/smoke")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mem-decay-init", type=float, default=None,
                        help="Stage B: overwrite memory_bank.recency_decay (raw, pre-softplus) after loading --init-ckpt")
    parser.add_argument("--sum-agg", action="store_true",
                        help="Gate #10: add GIN-style edge SUM aggregation to graph encoders (both models)")
    parser.add_argument("--deg-reserve", type=str, nargs="?", const="all", default=None, choices=["all", "phi"],
                        help="Gate #12: --sum-agg plus a reserved, unmixed per-edge-type degree channel; all = every graph "
                             "encoder, phi = ProtoMindV2 world-model phi only (other encoders plain sum_agg)")
    parser.add_argument("--edge-aux", type=str, nargs="?", const="edge", default=None, choices=["edge", "graph"],
                        help="Gate #14: self-supervised edge-type reconstruction auxiliary loss (both models); "
                             "graph = Gate #15, also reconstruct node attributes")
    parser.add_argument("--deg-embed", type=str, nargs="?", const="all", default=None, choices=["all", "phi"],
                        help="Gate #13: --sum-agg plus a LEARNED typed degree-embedding channel (no hand-given presence bits)")
    parser.add_argument("--edge-deg", type=str, nargs="?", const="pre", default=None, choices=["pre", "post"],
                        help="Gate #11: --sum-agg plus per-edge-type degree features (both models); post = after attention")
    parser.add_argument("--induct-pool", type=str, default=None, choices=["mean", "minmax"],
                        help="ProtoMindV2 condition-induction pooling (default from ModelConfigV2)")
    parser.add_argument("--noise-p", type=float, default=0.0,
                        help="Phase 2.5: fraction of training episodes (all meta classes) with 1 noisy support pair per epoch")
    parser.add_argument("--noise-kinds", type=str, default="jitter",
                        help="Phase 2.5: comma list of training noise kinds (jitter,misread); hold one out for evaluation")
    parser.add_argument("--noise-attr", action="store_true",
                        help="Gate #17: explicit per-node noise attribution in verification (+1 re-induction), no params")
    parser.add_argument("--noise-start-epoch", type=int, default=1,
                        help="Phase 2.5 curriculum: add support noise to Stage A data only from this epoch on")
    parser.add_argument("--noise-attr-start-epoch", type=int, default=1,
                        help="Gate #17: switch noise attribution on only from this Stage A epoch (model config keeps it on)")
    parser.add_argument("--noise-reinduce-at", type=str, default=None, choices=["first", "last"],
                        help="Gate #17: re-induce after the 1st verification (first) or after the refinement loop (last, #17d)")
    parser.add_argument("--noise-meta", action="store_true",
                        help="Gate #18: give the meta head the amount of support noise set aside (zero-init)")
    parser.add_argument("--noise-budget", type=float, default=None,
                        help="Gate #17b: max noise mass per support pair (sparsity prior), e.g. 1.0")
    parser.add_argument("--induct-warmup-epochs", type=int, default=None,
                        help="Override TrainConfigV2.induct_warmup_epochs (0 when fine-tuning from --init-ckpt)")
    parser.add_argument("--sess-accum", type=int, default=None,
                        help="Stage B: gradient-accumulation micro-batches per step (VRAM); default from TrainConfigV2")
    parser.add_argument("--read-gate-weight", type=float, default=None,
                        help="Stage B: read-gate self-supervision weight (0 disables; default from TrainConfigV2)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = ModelConfigV2()
    if args.induct_pool is not None:
        m_cfg.induct_pool = args.induct_pool
    if args.sum_agg:
        m_cfg.sum_agg = True
    if args.deg_reserve:
        m_cfg.sum_agg = "res_phi" if args.deg_reserve == "phi" else "res"
    if args.edge_aux:
        m_cfg.edge_aux = "graph" if args.edge_aux == "graph" else True
    if args.deg_embed:
        m_cfg.sum_agg = "remb_phi" if args.deg_embed == "phi" else "remb"
    if args.edge_deg:
        m_cfg.sum_agg = "deg_post" if args.edge_deg == "post" else "deg"
    tr_cfg = TrainConfigV2()
    if args.read_gate_weight is not None:
        tr_cfg.read_gate_weight = args.read_gate_weight
    if args.sess_accum is not None:
        tr_cfg.sess_accum_steps = args.sess_accum
    if args.noise_attr:
        m_cfg.noise_attr = True
    if args.noise_budget is not None:
        m_cfg.noise_budget = args.noise_budget
    if args.noise_reinduce_at is not None:
        m_cfg.noise_reinduce_at = args.noise_reinduce_at
    if args.noise_meta:
        m_cfg.noise_meta = True
    if args.induct_warmup_epochs is not None:
        tr_cfg.induct_warmup_epochs = args.induct_warmup_epochs

    if args.stage == "episode":
        train_episode_stage(args, m_cfg, tr_cfg, device)
    else:
        train_session_stage(args, m_cfg, tr_cfg, device)


if __name__ == "__main__":
    main()
