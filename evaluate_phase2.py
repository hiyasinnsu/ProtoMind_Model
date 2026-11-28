"""Comprehensive evaluation suite for Phase 2 (`ConceptWorld` + Memory + FastLoRA).

Evaluates:
1. Single-episode `test_id`, `test_comp_ood`, `test_rule_ood` (Meta F1, ID exact, Comp-OOD,
   unsupervised Rule-OOD AUROC, Active Clarification, T=1..5 step invariance).
2. Multi-episode session (`sess_test_std` Type 0 & `sess_test_dist` Type 1) comparing:
   - `Memory OFF`
   - `Memory ON` (Verification-Gated Write + Recency Belief Revision)
   - `UnprotectedWrite` ablation (`ep 2 POISON` allowed blindly)
   - (or `BaselineGraphTransformer` step-independent baseline)
3. Online continual adaptation (`FastLoRAAdapter`) on `Rule-OOD` vs `CONTRADICTORY` rejection
   and `0.0%` catastrophic forgetting verification on `test_id`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from config import ModelConfigV2
from env_graph.generator import (
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_SOLVABLE,
    ROLE_DISTRACTOR,
    ROLE_POISON,
    ROLE_RECALL,
    ROLE_REVISION,
    ROLE_TEACH,
)
from env_graph.rules import NUM_OOD_RULES, OOD_RULE_NAMES
from evaluate import compute_auroc, compute_meta_metrics
from models.graph_common import graph_exact_accuracy, predict_graph_from_logits
from models.protomind_v2 import ProtoMindV2
from train_phase2 import _to_device_batch, build_phase2_model


@torch.no_grad()
def eval_single_episode_splits(
    model,
    model_name: str,
    data_dir: Path,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    model.eval()
    test_id = torch.load(data_dir / "test_id.pt", weights_only=True)
    comp_ood = torch.load(data_dir / "test_comp_ood.pt", weights_only=True)
    rule_ood = torch.load(data_dir / "test_rule_ood.pt", weights_only=True)

    # 1. ID split
    N = test_id["meta_label"].shape[0]
    y_true, y_pred = [], []
    solv_accs, id_errs, solv_errs, amb_errs, con_errs = [], [], [], [], []
    jsd_solv, jsd_amb = [], []

    for s in range(0, N, batch_size):
        idx = torch.arange(s, min(N, s + batch_size))
        b = _to_device_batch(test_id, idx, device)
        out = model(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
        )
        y_true.append(b["meta_label"].cpu().numpy())
        y_pred.append(out["meta_logits"].argmax(dim=-1).cpu().numpy())

        qp = predict_graph_from_logits(out["query_logits"], b["query_mask"])
        acc = graph_exact_accuracy(qp, b["query_y"], b["query_mask"])
        m = b["meta_label"]

        solv_m = (m == META_SOLVABLE)
        amb_m = (m == META_AMBIGUOUS)
        con_m = (m == META_CONTRADICTORY)

        if solv_m.any():
            solv_accs.append(acc[solv_m].cpu())
            solv_errs.append(out["verify_err"][solv_m].cpu())
            jsd_solv.append(out["jsd"][solv_m].cpu())
            id_errs.append(out["verify_err"][solv_m].cpu())
        if amb_m.any():
            amb_errs.append(out["verify_err"][amb_m].cpu())
            jsd_amb.append(out["jsd"][amb_m].cpu())
            id_errs.append(out["verify_err"][amb_m].cpu())
        if con_m.any():
            con_errs.append(out["verify_err"][con_m].cpu())

    meta_res = compute_meta_metrics(np.concatenate(y_true), np.concatenate(y_pred))

    # 2. Comp-OOD split
    N_c = comp_ood["meta_label"].shape[0]
    comp_accs = []
    for s in range(0, N_c, batch_size):
        idx = torch.arange(s, min(N_c, s + batch_size))
        b = _to_device_batch(comp_ood, idx, device)
        out = model(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
        )
        qp = predict_graph_from_logits(out["query_logits"], b["query_mask"])
        comp_accs.append(graph_exact_accuracy(qp, b["query_y"], b["query_mask"]).cpu())

    # 3. Rule-OOD split + Unsupervised AUROC (consistent ID vs Rule-OOD)
    N_r = rule_ood["meta_label"].shape[0]
    ood_errs = []
    for s in range(0, N_r, batch_size):
        idx = torch.arange(s, min(N_r, s + batch_size))
        b = _to_device_batch(rule_ood, idx, device)
        out = model(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
        )
        ood_errs.append(out["verify_err"].cpu())

    id_err_arr = torch.cat(id_errs).numpy()
    ood_err_arr = torch.cat(ood_errs).numpy()
    auroc = compute_auroc(id_err_arr, ood_err_arr)

    res = {
        "meta_macro_f1": meta_res["meta_macro_f1"],
        "meta_acc": meta_res["meta_acc"],
        "per_class_recall": meta_res["per_class_recall"],
        "dangerous_overconfidence_rate": meta_res["dangerous_overconfidence_rate"],
        "id_solv_acc": float(torch.cat(solv_accs).mean().item()),
        "comp_ood_acc": float(torch.cat(comp_accs).mean().item()),
        "rule_ood_auroc": float(auroc),
        "err_id_solv": float(torch.cat(solv_errs).mean().item()) if solv_errs else 0.0,
        "err_id_ambig": float(torch.cat(amb_errs).mean().item()) if amb_errs else 0.0,
        "err_contra": float(torch.cat(con_errs).mean().item()) if con_errs else 0.0,
        "err_rule_ood": float(ood_err_arr.mean()),
        "jsd_solv": float(torch.cat(jsd_solv).mean().item()) if jsd_solv else 0.0,
        "jsd_ambig": float(torch.cat(jsd_amb).mean().item()) if jsd_amb else 0.0,
    }

    # 4. Step invariance & Active Clarification (ProtoMindV2 only)
    if model_name == "protomind_v2":
        amb_idx = (test_id["meta_label"] == META_AMBIGUOUS).nonzero(as_tuple=True)[0]
        if len(amb_idx) > 0:
            pre_acc, post_acc, pre_jsd, post_jsd = [], [], [], []
            for s in range(0, len(amb_idx), batch_size):
                idx = amb_idx[s:s + batch_size]
                b = _to_device_batch(test_id, idx, device)
                out_pre = model(
                    b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                    b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
                )
                sx4 = torch.cat([b["support_x"], b["clarify_x"].unsqueeze(1)], dim=1)
                sy4 = torch.cat([b["support_y"], b["clarify_y"].unsqueeze(1)], dim=1)
                se4 = torch.cat([b["support_edges"], b["clarify_edges"].unsqueeze(1)], dim=1)
                sm4 = torch.cat([b["support_mask"], b["clarify_mask"].unsqueeze(1)], dim=1)
                out_post = model(
                    sx4, sy4, se4, sm4,
                    b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
                )
                pre_acc.append(graph_exact_accuracy(
                    predict_graph_from_logits(out_pre["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]
                ).cpu())
                post_acc.append(graph_exact_accuracy(
                    predict_graph_from_logits(out_post["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]
                ).cpu())
                pre_jsd.append(out_pre["jsd"].cpu())
                post_jsd.append(out_post["jsd"].cpu())
            res["clarify_pre_acc"] = float(torch.cat(pre_acc).mean().item())
            res["clarify_post_acc"] = float(torch.cat(post_acc).mean().item())
            res["clarify_gain"] = res["clarify_post_acc"] - res["clarify_pre_acc"]
            res["clarify_jsd_drop"] = float(torch.cat(pre_jsd).mean().item() - torch.cat(post_jsd).mean().item())

        # Step sweep T=1,2,3,5 on ID solvable
        solv_idx = (test_id["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
        step_sweep = {}
        for T in (1, 2, 3, 5):
            accs_t = []
            for s in range(0, len(solv_idx), batch_size):
                idx = solv_idx[s:s + batch_size]
                b = _to_device_batch(test_id, idx, device)
                out_t = model(
                    b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                    b["query_x"], b["query_edges"], b["query_mask"], n_steps=T, use_memory=False,
                )
                accs_t.append(graph_exact_accuracy(
                    predict_graph_from_logits(out_t["query_logits"], b["query_mask"]), b["query_y"], b["query_mask"]
                ).cpu())
            step_sweep[str(T)] = float(torch.cat(accs_t).mean().item())
        res["step_sweep_id_solv"] = step_sweep

    return res


@torch.no_grad()
def _run_session_mode(
    model,
    model_name: str,
    sess_data: dict[str, torch.Tensor],
    device: torch.device,
    use_memory: bool,
    unprotected_write: bool,
    batch_size: int = 16,
    n_steps: int = 2,
) -> dict:
    model.eval()
    N, L = sess_data["meta_label"].shape[:2]
    per_t_accs = [[] for _ in range(L)]
    per_t_wgate = [[] for _ in range(L)]
    per_t_rgate = [[] for _ in range(L)]
    per_t_alt = [[] for _ in range(L)]

    for s in range(0, N, batch_size):
        idx = torch.arange(s, min(N, s + batch_size))
        sb = _to_device_batch(sess_data, idx, device)
        if model_name == "protomind_v2":
            outputs = model.forward_session(
                sb, n_steps=n_steps, use_memory=use_memory, unprotected_write=unprotected_write,
            )
            for t, out_t in enumerate(outputs):
                qp = predict_graph_from_logits(out_t["query_logits"], sb["query_mask"][:, t])
                per_t_accs[t].append(graph_exact_accuracy(qp, sb["query_y"][:, t], sb["query_mask"][:, t]).cpu())
                per_t_alt[t].append(graph_exact_accuracy(qp, sb["alt_query_y"][:, t], sb["query_mask"][:, t]).cpu())
                per_t_wgate[t].append(out_t["write_gate"].cpu())
                per_t_rgate[t].append(out_t["read_gate"].cpu())
        else:
            for t in range(L):
                out_t = model(
                    sb["support_x"][:, t], sb["support_y"][:, t],
                    sb["support_edges"][:, t], sb["support_mask"][:, t],
                    sb["query_x"][:, t], sb["query_edges"][:, t], sb["query_mask"][:, t],
                    use_memory=False,
                )
                qp = predict_graph_from_logits(out_t["query_logits"], sb["query_mask"][:, t])
                per_t_accs[t].append(graph_exact_accuracy(qp, sb["query_y"][:, t], sb["query_mask"][:, t]).cpu())
                per_t_alt[t].append(graph_exact_accuracy(qp, sb["alt_query_y"][:, t], sb["query_mask"][:, t]).cpu())
                per_t_wgate[t].append(torch.zeros((len(idx),)))
                per_t_rgate[t].append(torch.zeros((len(idx),)))

    return {
        "ep_acc": [float(torch.cat(x).mean().item()) for x in per_t_accs],
        "ep_write_gate": [float(torch.cat(x).mean().item()) for x in per_t_wgate],
        "ep_read_gate": [float(torch.cat(x).mean().item()) for x in per_t_rgate],
        "by_role": _role_metrics(sess_data, per_t_accs, per_t_wgate, per_t_rgate, per_t_alt),
    }


ROLE_NAMES = {ROLE_TEACH: "TEACH", ROLE_DISTRACTOR: "DIST", ROLE_POISON: "POISON",
              ROLE_RECALL: "RECALL", ROLE_REVISION: "REVISION"}


def _role_metrics(sess_data, per_t_accs, per_t_wgate, per_t_rgate, per_t_alt) -> dict:
    """Design review 2026-11-20 (b): per-ROLE metrics (positions differ across session scenarios).

    RECALL also reports `rule_choice` = correct / (correct + rival-rule answer) and accuracy split by
    whether the memory source episode (latest earlier SOLVABLE TEACH/REVISION with the same rule) was solved.
    """
    acc = torch.stack([torch.cat(x) for x in per_t_accs], dim=1)    # (N, L)
    wg = torch.stack([torch.cat(x) for x in per_t_wgate], dim=1)
    rg = torch.stack([torch.cat(x) for x in per_t_rgate], dim=1)
    alt = torch.stack([torch.cat(x) for x in per_t_alt], dim=1)
    roles = sess_data["ep_role"].long()
    rids = sess_data["rule_id"].long()
    metas = sess_data["meta_label"].long()
    out: dict = {}
    for rv, name in ROLE_NAMES.items():
        m = roles == rv
        if not m.any():
            continue
        out[name] = {
            "n": int(m.sum()),
            "acc": float(acc[m].mean()),
            "write_gate": float(wg[m].mean()),
            "read_gate": float(rg[m].mean()),
        }
    if "RECALL" in out:
        m = roles == ROLE_RECALL
        a, al = float(acc[m].mean()), float(alt[m].mean())
        out["RECALL"]["alt_rule_acc"] = al
        out["RECALL"]["rule_choice"] = a / (a + al) if (a + al) > 0 else 0.0
        ok, ng = [], []
        N, L = acc.shape
        for i in range(N):
            for t in range(L):
                if roles[i, t] != ROLE_RECALL:
                    continue
                src = -1
                for j in range(t - 1, -1, -1):
                    if (rids[i, j] == rids[i, t] and metas[i, j] == META_SOLVABLE
                            and int(roles[i, j]) in (ROLE_TEACH, ROLE_REVISION)):
                        src = j
                        break
                if src >= 0:
                    (ok if acc[i, src] > 0.5 else ng).append(float(acc[i, t]))
        out["RECALL"]["acc_src_solved"] = float(np.mean(ok)) if ok else float("nan")
        out["RECALL"]["n_src_solved"] = len(ok)
        out["RECALL"]["acc_src_failed"] = float(np.mean(ng)) if ng else float("nan")
        out["RECALL"]["n_src_failed"] = len(ng)
    return out


def eval_sessions(
    model,
    model_name: str,
    data_dir: Path,
    device: torch.device,
    batch_size: int = 16,
    n_steps: int = 2,
) -> dict:
    std_data = torch.load(data_dir / "sess_test_std.pt", weights_only=True)
    dist_data = torch.load(data_dir / "sess_test_dist.pt", weights_only=True)

    if model_name == "baseline_graph":
        return {
            "std_baseline": _run_session_mode(model, model_name, std_data, device, False, False, batch_size, n_steps),
            "dist_baseline": _run_session_mode(model, model_name, dist_data, device, False, False, batch_size, n_steps),
        }

    return {
        "std_mem_off": _run_session_mode(model, model_name, std_data, device, False, False, batch_size, n_steps),
        "std_mem_on": _run_session_mode(model, model_name, std_data, device, True, False, batch_size, n_steps),
        "std_unprotected": _run_session_mode(model, model_name, std_data, device, True, True, batch_size, n_steps),
        "dist_mem_off": _run_session_mode(model, model_name, dist_data, device, False, False, batch_size, n_steps),
        "dist_mem_on": _run_session_mode(model, model_name, dist_data, device, True, False, batch_size, n_steps),
    }


def eval_fast_lora_continual(
    model: ProtoMindV2,
    data_dir: Path,
    device: torch.device,
    adapt_eps_per_rule: int = 4,
    batch_size: int = 32,
    holdout_mode: str = "episode_loo",
    con_batches: int = 40,
) -> dict:
    """Evaluate surprise-gated rank-8 FastLoRAAdapter continual adaptation & 0.0% ID forgetting."""
    model.eval()
    test_id = torch.load(data_dir / "test_id.pt", weights_only=True)
    rule_ood = torch.load(data_dir / "test_rule_ood.pt", weights_only=True)

    # Compute surprise threshold from ID SOLVABLE vs Rule-OOD percentiles safely
    solv_idx = (test_id["meta_label"] == META_SOLVABLE).nonzero(as_tuple=True)[0]
    with torch.no_grad():
        id_errs = []
        for s in range(0, min(len(solv_idx), 128), batch_size):
            idx = solv_idx[s:s + batch_size]
            b = _to_device_batch(test_id, idx, device)
            out = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
            )
            id_errs.append(out["verify_err"].cpu())
        id_err_cat = torch.cat(id_errs)
        surprise_thresh = float(torch.quantile(id_err_cat, 0.90).item())
        surprise_thresh = max(surprise_thresh, 0.25)

    # 1. Baseline ID check BEFORE any continual LoRA runs
    pre_id_solv = []
    with torch.no_grad():
        for s in range(0, len(solv_idx), batch_size):
            idx = solv_idx[s:s + batch_size]
            b = _to_device_batch(test_id, idx, device)
            out = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
            )
            qp = predict_graph_from_logits(out["query_logits"], b["query_mask"])
            pre_id_solv.append(graph_exact_accuracy(qp, b["query_y"], b["query_mask"]).cpu())
    id_acc_before = float(torch.cat(pre_id_solv).mean().item())

    # 2. Continual adaptation on each of the 4 OOD_GRAPH_RULES
    per_rule = []
    ood_base_accs, ood_adapt_accs = [], []
    ood_accepted = 0

    for oid in range(NUM_OOD_RULES):
        r_idx = (rule_ood["rule_id"] == 1000 + oid).nonzero(as_tuple=True)[0]
        if len(r_idx) <= adapt_eps_per_rule:
            continue
        sup_idx = r_idx[:adapt_eps_per_rule]
        eval_idx = r_idx[adapt_eps_per_rule:]

        b_sup = _to_device_batch(rule_ood, sup_idx, device)

        # Base accuracy before adaptation (batched)
        base_accs = []
        with torch.no_grad():
            model.world_predictor.set_lora_enabled(False)
            for s in range(0, len(eval_idx), batch_size):
                b_ev = _to_device_batch(rule_ood, eval_idx[s:s + batch_size], device)
                base_ev = model(
                    b_ev["support_x"], b_ev["support_y"], b_ev["support_edges"], b_ev["support_mask"],
                    b_ev["query_x"], b_ev["query_edges"], b_ev["query_mask"], use_memory=False,
                )
                base_accs.append(graph_exact_accuracy(
                    predict_graph_from_logits(base_ev["query_logits"], b_ev["query_mask"]),
                    b_ev["query_y"], b_ev["query_mask"],
                ).cpu())
        base_acc = float(torch.cat(base_accs).mean().item()) if base_accs else 0.0

        adapt_res = model.adapt_on_surprise(
            b_sup["support_x"], b_sup["support_y"], b_sup["support_edges"], b_sup["support_mask"],
            surprise_thresh=surprise_thresh, contra_thresh=1.01, steps=40, lr=5e-3,
            min_rel_drop=0.25, holdout_drop=0.15, holdout_mode=holdout_mode,
        )

        if adapt_res["accepted"]:
            ood_accepted += 1
            ad_accs = []
            for s in range(0, len(eval_idx), batch_size):
                b_ev = _to_device_batch(rule_ood, eval_idx[s:s + batch_size], device)
                ad_logits = model.predict_with_adapter(
                    b_ev["query_x"], b_ev["query_edges"], b_ev["query_mask"],
                    adapt_res["lora_state"], adapt_res["z_adapt"],
                )
                ad_accs.append(graph_exact_accuracy(
                    predict_graph_from_logits(ad_logits, b_ev["query_mask"]),
                    b_ev["query_y"], b_ev["query_mask"],
                ).cpu())
            ad_acc = float(torch.cat(ad_accs).mean().item()) if ad_accs else base_acc
        else:
            ad_acc = base_acc

        ood_base_accs.append(base_acc)
        ood_adapt_accs.append(ad_acc)
        per_rule.append({
            "rule": OOD_RULE_NAMES[oid],
            "accepted": adapt_res["accepted"],
            "reason": adapt_res["reason"],
            "err_before": adapt_res["err_before"],
            "err_after": adapt_res["err_after"],
            "holdout_before": adapt_res["holdout_before"],
            "holdout_after": adapt_res["holdout_after"],
            "p_contra": adapt_res["p_contra"],
            "base_query_acc": base_acc,
            "adapt_query_acc": ad_acc,
        })

    # 3. Negative control: CONTRADICTORY batches must be REJECTED (not falsely learned as Rule-OOD)
    con_idx = (test_id["meta_label"] == META_CONTRADICTORY).nonzero(as_tuple=True)[0]
    con_rejected = 0
    con_total = 0
    # Gate #16: 40 batches of 4 (was 4 batches: too noisy, e.g. 6/12 vs 23-30% on 40 batches)
    for s in range(0, min(len(con_idx), con_batches * adapt_eps_per_rule), adapt_eps_per_rule):
        idx = con_idx[s:s + adapt_eps_per_rule]
        if len(idx) < 2:
            continue
        b_c = _to_device_batch(test_id, idx, device)
        c_res = model.adapt_on_surprise(
            b_c["support_x"], b_c["support_y"], b_c["support_edges"], b_c["support_mask"],
            surprise_thresh=surprise_thresh, contra_thresh=1.01, steps=40, lr=5e-3,
            min_rel_drop=0.25, holdout_drop=0.15, holdout_mode=holdout_mode,
        )
        con_total += 1
        if not c_res["accepted"]:
            con_rejected += 1

    # 4. ID Forgetting Check AFTER all continual OOD runs
    post_id_solv = []
    with torch.no_grad():
        for s in range(0, len(solv_idx), batch_size):
            idx = solv_idx[s:s + batch_size]
            b = _to_device_batch(test_id, idx, device)
            # Surprise router activates LoRA ONLY if verify_err > surprise_thresh on a novel law
            out = model(
                b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
                b["query_x"], b["query_edges"], b["query_mask"], use_memory=False,
            )
            qp = predict_graph_from_logits(out["query_logits"], b["query_mask"])
            post_id_solv.append(graph_exact_accuracy(qp, b["query_y"], b["query_mask"]).cpu())
    id_acc_after = float(torch.cat(post_id_solv).mean().item())

    return {
        "surprise_thresh": surprise_thresh,
        "holdout_mode": holdout_mode,
        "con_batches": con_total,
        "ood_rules_accepted": f"{ood_accepted}/{len(per_rule)}",
        "contra_batches_rejected": f"{con_rejected}/{con_total}",
        "ood_base_acc_mean": float(np.mean(ood_base_accs)) if ood_base_accs else 0.0,
        "ood_adapt_acc_mean": float(np.mean(ood_adapt_accs)) if ood_adapt_accs else 0.0,
        "id_acc_before": id_acc_before,
        "id_acc_after": id_acc_after,
        "id_forgetting": id_acc_before - id_acc_after,
        "per_rule": per_rule,
    }


def evaluate_phase2_checkpoint(
    ckpt_path: Path,
    data_dir: Path,
    eval_sessions_flag: bool = True,
    eval_lora_flag: bool = True,
    lora_holdout: str = "episode_loo",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = payload["model_name"]
    m_cfg = ModelConfigV2(**payload["model_config"])
    model = build_phase2_model(model_name, m_cfg, device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()

    results = {
        "ckpt": str(ckpt_path),
        "model_name": model_name,
        "stage": payload.get("stage", "episode"),
        "single_episode": eval_single_episode_splits(model, model_name, data_dir, device),
    }

    if eval_sessions_flag:
        results["sessions"] = eval_sessions(model, model_name, data_dir, device)

    if eval_lora_flag and model_name == "protomind_v2":
        results["fast_lora_continual"] = eval_fast_lora_continual(model, data_dir, device, holdout_mode=lora_holdout)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 ConceptWorld models")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data_graph/smoke")
    parser.add_argument("--no-sessions", action="store_true")
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--lora-holdout", type=str, default="episode_loo", choices=["split", "episode_loo"],
                        help="FastLoRA holdout test: split = single split (Gate <=15 results), episode_loo = Gate #16")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    res = evaluate_phase2_checkpoint(
        ckpt_path=ckpt_path,
        data_dir=Path(args.data_dir),
        eval_sessions_flag=not args.no_sessions,
        eval_lora_flag=not args.no_lora,
        lora_holdout=args.lora_holdout,
    )
    out_json = Path(args.json_out) if args.json_out else ckpt_path.parent / "eval_phase2.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    se = res["single_episode"]
    print(f"=== Phase 2 Eval: {res['model_name']} ({res['stage']}) ===")
    print(
        f"[Single Episode] MetaF1={se['meta_macro_f1']:.4f} | ID_Solv={se['id_solv_acc']:.4f} | "
        f"CompOOD={se['comp_ood_acc']:.4f} | RuleOOD_AUROC={se['rule_ood_auroc']:.4f} "
        f"(err ID={se['err_id_solv']:.3f} vs OOD={se['err_rule_ood']:.3f})"
    )
    if "clarify_gain" in se:
        print(
            f"[Active Clarify] Pre={se['clarify_pre_acc']:.4f} -> Post={se['clarify_post_acc']:.4f} "
            f"(gain={se['clarify_gain']:+.4f}, jsd_drop={se['clarify_jsd_drop']:+.4f})"
        )
    if "sessions" in res:
        ss = res["sessions"]
        if "std_mem_on" in ss:
            m_on = ss["std_mem_on"]
            m_off = ss["std_mem_off"]
            m_unp = ss["std_unprotected"]
            print(
                f"[Session Std ep3 RECALL] MemON={m_on['ep_acc'][3]:.4f} | MemOFF={m_off['ep_acc'][3]:.4f} "
                f"| Unprotected={m_unp['ep_acc'][3]:.4f} | Gain(ON-OFF)={m_on['ep_acc'][3]-m_off['ep_acc'][3]:+.4f}"
            )
            print(
                f"[Session Std ep4 REV]    MemON={m_on['ep_acc'][4]:.4f} | MemOFF={m_off['ep_acc'][4]:.4f} "
                f"| Delta(ON-OFF)={m_on['ep_acc'][4]-m_off['ep_acc'][4]:+.4f} | "
                f"WriteGate(ep0 TEACH={m_on['ep_write_gate'][0]:.3f}, ep2 POISON={m_on['ep_write_gate'][2]:.3f})"
            )
            d_on = ss["dist_mem_on"]
            d_off = ss["dist_mem_off"]
            print(
                f"[Session Dist ep4 RECALL] MemON={d_on['ep_acc'][4]:.4f} | MemOFF={d_off['ep_acc'][4]:.4f} "
                f"| Gain={d_on['ep_acc'][4]-d_off['ep_acc'][4]:+.4f}"
            )
        else:
            sb = ss["std_baseline"]
            db = ss["dist_baseline"]
            print(
                f"[Session Baseline] Std ep3={sb['ep_acc'][3]:.4f} ep4={sb['ep_acc'][4]:.4f} | "
                f"Dist ep4={db['ep_acc'][4]:.4f}"
            )
    if "sessions" in res:
        for mode, r in res["sessions"].items():
            br = r.get("by_role", {})
            parts = [f"{k}={v['acc']:.3f}(rg={v['read_gate']:.2f})" for k, v in br.items()]
            rc = br.get("RECALL", {})
            extra = (f" | RECALL rule_choice={rc['rule_choice']:.3f} alt={rc['alt_rule_acc']:.3f} "
                     f"src_ok={rc['acc_src_solved']:.3f}(n={rc['n_src_solved']}) "
                     f"src_ng={rc['acc_src_failed']:.3f}(n={rc['n_src_failed']})") if rc else ""
            print(f"[ByRole {mode}] " + " ".join(parts) + extra)
    if "fast_lora_continual" in res:
        fl = res["fast_lora_continual"]
        print(
            f"[FastLoRA Continual] OOD accepted={fl['ood_rules_accepted']} | Contra rejected={fl['contra_batches_rejected']} | "
            f"OOD Query Base={fl['ood_base_acc_mean']:.4f} -> LoRA={fl['ood_adapt_acc_mean']:.4f} | "
            f"ID Forgetting={fl['id_forgetting']:.4f} ({fl['id_acc_before']:.4f} -> {fl['id_acc_after']:.4f})"
        )
    print(f"Saved metrics JSON -> {out_json}")


if __name__ == "__main__":
    main()
