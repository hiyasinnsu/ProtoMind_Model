"""Comprehensive evaluation suite for ProtoMindV1 and BaselineTransformer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ModelConfig, ModelConfigV15, TrainConfig, TrainConfigV15
from env.generator import META_AMBIGUOUS, META_CONTRADICTORY, META_SOLVABLE
from models.common import predict_grid_from_logits
from train import build_model


def compute_auroc(neg_scores: np.ndarray | list[float], pos_scores: np.ndarray | list[float]) -> float:
    """
    Exact Mann-Whitney U AUROC with tie-averaging (no sklearn dependency).
    pos_scores are expected to be larger than neg_scores.
    """
    neg = np.asarray(neg_scores, dtype=np.float64)
    pos = np.asarray(pos_scores, dtype=np.float64)
    n0 = len(neg)
    n1 = len(pos)
    if n0 == 0 or n1 == 0:
        return float("nan")

    all_scores = np.concatenate([neg, pos])
    labels = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])

    order = np.argsort(all_scores, kind="mergesort")
    sorted_scores = all_scores[order]
    sorted_labels = labels[order]

    ranks = np.empty(n0 + n1, dtype=np.float64)
    i = 0
    total = n0 + n1
    while i < total:
        j = i + 1
        while j < total and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank for ties
        ranks[i:j] = avg_rank
        i = j

    rank_sum_pos = ranks[sorted_labels == 1].sum()
    u_pos = rank_sum_pos - n1 * (n1 + 1) / 2.0
    return float(u_pos / (n0 * n1))


def compute_meta_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class recall, confusion matrix, and overconfidence."""
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    f1s = []
    recalls = {}
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < 3 and 0 <= p < 3:
            cm[t, p] += 1

    names = {META_SOLVABLE: "SOLVABLE", META_AMBIGUOUS: "AMBIGUOUS", META_CONTRADICTORY: "CONTRADICTORY"}
    for c in range(3):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        recalls[names[c]] = round(rec, 4)

    uncertain_mask = (y_true == META_AMBIGUOUS) | (y_true == META_CONTRADICTORY)
    if uncertain_mask.any():
        overconf = float((y_pred[uncertain_mask] == META_SOLVABLE).mean())
    else:
        overconf = 0.0

    return {
        "meta_acc": round(acc, 4),
        "meta_macro_f1": round(float(np.mean(f1s)), 4),
        "per_class_recall": recalls,
        "dangerous_overconfidence_rate": round(overconf, 4),
        "confusion_matrix": cm.tolist(),
    }


def _load_split_tensors(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def _eval_standard_split(
    model: torch.nn.Module,
    model_type: str,
    data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
    steps: int | None = None,
) -> dict[str, Any]:
    model.eval()
    ds = TensorDataset(
        data["examples_x"],
        data["examples_y"],
        data["query_x"],
        data["query_y"],
        data["meta_label"],
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_meta_true = []
    all_meta_pred = []
    solv_exact = 0
    solv_cell_correct = 0
    solv_cell_total = 0
    solv_total = 0

    raw_ood_solv = []
    prob_ood_solv = []

    js_by_cls: dict[int, list[float]] = {0: [], 1: [], 2: []}
    js_max_by_cls: dict[int, list[float]] = {0: [], 1: [], 2: []}
    ver_by_cls: dict[int, list[float]] = {0: [], 1: [], 2: []}
    max_ex_ver_by_cls: dict[int, list[float]] = {0: [], 1: [], 2: []}

    for ex_x, ex_y, qx, qy, meta in loader:
        ex_x = ex_x.to(device)
        ex_y = ex_y.to(device)
        qx = qx.to(device)
        qy = qy.to(device)
        meta = meta.to(device)

        is_proto = model_type in ("protomind", "protomind_v15")
        out = model(ex_x, ex_y, qx, steps=steps) if is_proto else model(ex_x, ex_y, qx)
        pred_grid = predict_grid_from_logits(out["logits"])
        meta_pred = out["meta_logits"].argmax(dim=-1)

        all_meta_true.append(meta.cpu().numpy())
        all_meta_pred.append(meta_pred.cpu().numpy())

        solv_m = meta == META_SOLVABLE
        if solv_m.any():
            pg = pred_grid[solv_m]
            tg = qy[solv_m].long()
            solv_exact += int((pg == tg).all(dim=(-3, -2, -1)).sum().item())
            cell_match = (pg == tg).all(dim=-1)  # (Bs, 5, 5)
            solv_cell_correct += int(cell_match.sum().item())
            solv_cell_total += int(cell_match.numel())
            solv_total += int(solv_m.sum().item())
            raw_ood_solv.append(out["raw_ood_score"][solv_m].cpu().numpy())
            prob_ood_solv.append(out["ood_prob_score"][solv_m].cpu().numpy())

        if is_proto:
            for c in (0, 1, 2):
                cm = meta == c
                if cm.any():
                    js_by_cls[c].extend(out["js_mean"][cm].cpu().tolist())
                    js_max_by_cls[c].extend(out["js_max"][cm].cpu().tolist())
                    ver_by_cls[c].extend(out["min_ver_err"][cm].cpu().tolist())
                    max_ex_ver_by_cls[c].extend(out["max_ex_ver_err"][cm].cpu().tolist())

    y_true = np.concatenate(all_meta_true, axis=0)
    y_pred = np.concatenate(all_meta_pred, axis=0)
    meta_stats = compute_meta_metrics(y_true, y_pred)

    res: dict[str, Any] = {
        "solvable_exact_match": round(solv_exact / max(1, solv_total), 4),
        "solvable_cell_acc": round(solv_cell_correct / max(1, solv_cell_total), 4),
        "solvable_count": solv_total,
        **meta_stats,
        "_raw_ood_solv": np.concatenate(raw_ood_solv, axis=0) if raw_ood_solv else np.array([]),
        "_prob_ood_solv": np.concatenate(prob_ood_solv, axis=0) if prob_ood_solv else np.array([]),
    }

    if model_type in ("protomind", "protomind_v15"):
        res["diagnostics_by_class"] = {
            name: {
                "mean_js_mean": round(float(np.mean(js_by_cls[c])), 4) if js_by_cls[c] else None,
                "mean_js_max": round(float(np.mean(js_max_by_cls[c])), 4) if js_max_by_cls[c] else None,
                "mean_min_ver_err": round(float(np.mean(ver_by_cls[c])), 4) if ver_by_cls[c] else None,
                "mean_max_ex_ver_err": round(float(np.mean(max_ex_ver_by_cls[c])), 4) if max_ex_ver_by_cls[c] else None,
            }
            for c, name in ((0, "SOLVABLE"), (1, "AMBIGUOUS"), (2, "CONTRADICTORY"))
        }
    return res


@torch.no_grad()
def _eval_rule_ood(
    model: torch.nn.Module,
    model_type: str,
    ood_data: dict[str, torch.Tensor],
    solv_raw_neg: np.ndarray,
    solv_prob_neg: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    ds = TensorDataset(ood_data["examples_x"], ood_data["examples_y"], ood_data["query_x"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    raw_pos = []
    prob_pos = []
    pred_non_solv = 0
    total = 0

    for ex_x, ex_y, qx in loader:
        ex_x = ex_x.to(device)
        ex_y = ex_y.to(device)
        qx = qx.to(device)
        out = model(ex_x, ex_y, qx)
        raw_pos.append(out["raw_ood_score"].cpu().numpy())
        prob_pos.append(out["ood_prob_score"].cpu().numpy())
        meta_pred = out["meta_logits"].argmax(dim=-1)
        pred_non_solv += int((meta_pred != META_SOLVABLE).sum().item())
        total += int(meta_pred.numel())

    raw_p = np.concatenate(raw_pos, axis=0)
    prob_p = np.concatenate(prob_pos, axis=0)

    return {
        "count": total,
        "raw_ood_auroc": round(compute_auroc(solv_raw_neg, raw_p), 4),
        "meta_prob_ood_auroc": round(compute_auroc(solv_prob_neg, prob_p), 4),
        "flag_non_solvable_rate": round(pred_non_solv / max(1, total), 4),
        "mean_raw_score_id_solv": round(float(np.mean(solv_raw_neg)), 4),
        "mean_raw_score_rule_ood": round(float(np.mean(raw_p)), 4),
    }


@torch.no_grad()
def _eval_active_clarification(
    model: torch.nn.Module,
    model_type: str,
    data: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 32,
    seed: int = 1234,
) -> dict[str, Any]:
    model.eval()
    amb_mask = (data["meta_label"] == META_AMBIGUOUS) & (data["best_cand_idx"] >= 0)
    n_amb = int(amb_mask.sum().item())
    if n_amb == 0:
        return {"count": 0}

    ex_x_all = data["examples_x"][amb_mask]
    ex_y_all = data["examples_y"][amb_mask]
    qx_all = data["query_x"][amb_mask]
    qy_all = data["query_y"][amb_mask]
    cand_x_all = data["cand_x"][amb_mask]
    cand_y_all = data["cand_y"][amb_mask]
    best_idx_all = data["best_cand_idx"][amb_mask]

    rng = torch.Generator().manual_seed(seed)
    rand_idx_all = torch.randint(0, cand_x_all.shape[1], (n_amb,), generator=rng)

    ds = TensorDataset(ex_x_all, ex_y_all, qx_all, qy_all, cand_x_all, cand_y_all, best_idx_all, rand_idx_all)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    sel_correct = 0
    res = {
        "model": {"solv_trans": 0, "exact": 0},
        "random": {"solv_trans": 0, "exact": 0},
        "oracle": {"solv_trans": 0, "exact": 0},
    }

    for ex_x, ex_y, qx, qy, cx, cy, best_idx, rand_idx in loader:
        ex_x = ex_x.to(device)
        ex_y = ex_y.to(device)
        qx = qx.to(device)
        qy = qy.to(device)
        cx = cx.to(device)
        cy = cy.to(device)
        best_idx = best_idx.to(device)
        rand_idx = rand_idx.to(device)

        scores = model.score_candidates(ex_x, ex_y, cx)  # (B, M)
        model_idx = scores.argmax(dim=-1)
        sel_correct += int((model_idx == best_idx).sum().item())

        B = ex_x.shape[0]
        b_arange = torch.arange(B, device=device)

        for key, idx_tensor in (("model", model_idx), ("random", rand_idx), ("oracle", best_idx)):
            chosen_x = cx[b_arange, idx_tensor].unsqueeze(1)  # (B, 1, 5, 5, 3)
            chosen_y = cy[b_arange, idx_tensor].unsqueeze(1)
            ex4_x = torch.cat([ex_x, chosen_x], dim=1)
            ex4_y = torch.cat([ex_y, chosen_y], dim=1)
            out4 = model(ex4_x, ex4_y, qx)
            pred_grid = predict_grid_from_logits(out4["logits"])
            meta_pred = out4["meta_logits"].argmax(dim=-1)
            res[key]["solv_trans"] += int((meta_pred == META_SOLVABLE).sum().item())
            res[key]["exact"] += int((pred_grid == qy.long()).all(dim=(-3, -2, -1)).sum().item())

    return {
        "count": n_amb,
        "best_candidate_acc": round(sel_correct / n_amb, 4),
        "random_baseline_acc": 0.25,
        "after_model_question": {
            "transition_to_solvable_rate": round(res["model"]["solv_trans"] / n_amb, 4),
            "query_exact_match": round(res["model"]["exact"] / n_amb, 4),
        },
        "after_random_question": {
            "transition_to_solvable_rate": round(res["random"]["solv_trans"] / n_amb, 4),
            "query_exact_match": round(res["random"]["exact"] / n_amb, 4),
        },
        "after_oracle_question": {
            "transition_to_solvable_rate": round(res["oracle"]["solv_trans"] / n_amb, 4),
            "query_exact_match": round(res["oracle"]["exact"] / n_amb, 4),
        },
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    model_type: str | None = None,
    device_str: str = "auto",
    batch_size: int = 32,
) -> dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m_type = model_type or ckpt["model_type"]
    mcfg_dict = ckpt.get("model_config", {})
    tcfg_dict = ckpt.get("train_config", {})

    is_v15 = m_type in ("protomind_v15", "baseline_rel")
    m_cls = ModelConfigV15 if is_v15 else ModelConfig
    t_cls = TrainConfigV15 if is_v15 else TrainConfig

    m_kwargs = {
        k: (tuple(v) if isinstance(v, list) else v)
        for k, v in mcfg_dict.items()
        if hasattr(m_cls, k)
    }
    t_kwargs = {
        k: (tuple(v) if isinstance(v, list) else v)
        for k, v in tcfg_dict.items()
        if hasattr(t_cls, k)
    }
    mcfg = m_cls(**m_kwargs)
    tcfg = t_cls(**t_kwargs)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str)
    model = build_model(m_type, mcfg, tcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    data_root = Path(data_dir)
    test_id = _load_split_tensors(data_root / "test_id.pt")
    test_comp = _load_split_tensors(data_root / "test_comp_ood.pt")
    test_rule = _load_split_tensors(data_root / "test_rule_ood.pt")

    id_res = _eval_standard_split(model, m_type, test_id, device, batch_size=batch_size)
    comp_res = _eval_standard_split(model, m_type, test_comp, device, batch_size=batch_size)

    solv_raw_neg = id_res.pop("_raw_ood_solv")
    solv_prob_neg = id_res.pop("_prob_ood_solv")
    comp_res.pop("_raw_ood_solv", None)
    comp_res.pop("_prob_ood_solv", None)

    rule_res = _eval_rule_ood(model, m_type, test_rule, solv_raw_neg, solv_prob_neg, device, batch_size=batch_size)
    clar_id = _eval_active_clarification(model, m_type, test_id, device, batch_size=batch_size, seed=1001)
    clar_comp = _eval_active_clarification(model, m_type, test_comp, device, batch_size=batch_size, seed=1002)

    step_sweep: dict[str, Any] = {}
    if m_type in ("protomind", "protomind_v15"):
        for T in tcfg.eval_steps:
            r_id_t = _eval_standard_split(model, m_type, test_id, device, batch_size=batch_size, steps=T)
            r_comp_t = _eval_standard_split(model, m_type, test_comp, device, batch_size=batch_size, steps=T)
            step_sweep[str(T)] = {
                "id_solvable_exact": r_id_t["solvable_exact_match"],
                "id_meta_macro_f1": r_id_t["meta_macro_f1"],
                "id_solvable_min_ver_err": r_id_t["diagnostics_by_class"]["SOLVABLE"]["mean_min_ver_err"],
                "comp_ood_solvable_exact": r_comp_t["solvable_exact_match"],
                "comp_ood_meta_macro_f1": r_comp_t["meta_macro_f1"],
            }

    return {
        "checkpoint": str(checkpoint_path),
        "model_type": m_type,
        "seed": ckpt.get("seed"),
        "param_count": ckpt.get("param_count"),
        "test_id": id_res,
        "test_comp_ood": comp_res,
        "test_rule_ood": rule_res,
        "active_clarification_id": clar_id,
        "active_clarification_comp_ood": clar_comp,
        "thinking_step_sweep": step_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PROTO_MIND checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument(
        "--model",
        choices=["protomind", "baseline", "protomind_v15", "baseline_rel"],
        default=None,
    )
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    results = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        model_type=args.model,
        device_str=args.device,
        batch_size=args.batch_size,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
