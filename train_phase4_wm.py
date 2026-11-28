"""Phase 4 Milestone 4A (Task 4-3): Train & evaluate `MultiStepWorkingMemory`.

Uses a frozen Phase 2 `g15` teacher (`ProtoMindV2`) to train `MultiStepProposer` and `ProgressCritic`
on `data_graph/phase4` (1-step and 2-step ID chains; 3-step & pair/comp-OOD never seen in training).
Calibrates `tau_contra` strictly on `val`; evaluates `test_*` splits only when `EVAL_TEST=1`.

Run:
  EVAL_TEST=0 python -X utf8 train_phase4_wm.py runs/p2_full_protomind_sess_g15_s42/last.pt 42 25 runs/p4_wm_s42
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2, TrainConfigV2
from env_graph.multistep import rule_writes_attr
from env_graph.rules import apply_known_rule
from models.graph_common import graph_ce_loss, graph_exact_accuracy, predict_graph_from_logits
from models.multistep_wm import MultiStepWorkingMemory
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed


def _cos_dist_factorized(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dh = pred.shape[-1] // 2
    t = target.unsqueeze(1).expand_as(pred)
    return (
        0.5 * (1.0 - F.cosine_similarity(pred[..., :dh], t[..., :dh], dim=-1))
        + 0.5 * (1.0 - F.cosine_similarity(pred[..., dh:], t[..., dh:], dim=-1))
        + 0.5 * (1.0 - F.cosine_similarity(pred, t, dim=-1))
    )


def _eval_wta_branches(
    wm: MultiStepWorkingMemory,
    cur_x: torch.Tensor,
    target_y: torch.Tensor,
    edges: torch.Tensor,
    mask: torch.Tensor,
    mid_gt: torch.Tensor,
    z_tgt: torch.Tensor,
    tc: TrainConfigV2,
    cand_z: torch.Tensor | None = None,
    cand_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Selective branch rollout and decoupled WTA losses `(l_attr_vec, l_sl_vec, lg_sel, win_sel_idx)`."""
    if cand_z is None or cand_valid is None:
        cand_z, cand_valid = wm.propose_candidates(cur_x, target_y, edges, mask)
    B_in, K, N_n, _ = cur_x.shape
    M_c = cand_z.shape[1]
    n_a = wm.proposer.n_attr

    cos_all = _cos_dist_factorized(cand_z, z_tgt).masked_fill(~cand_valid, 1e6)
    idx_a = torch.arange(n_a, device=cur_x.device).unsqueeze(0).expand(B_in, n_a)
    idx_sl = n_a + cos_all[:, n_a:].topk(min(4, M_c - n_a), dim=1, largest=False).indices
    sel_all = torch.cat([idx_a, idx_sl], dim=1)
    M_sel = sel_all.shape[1]

    cz_sel = cand_z.gather(1, sel_all.unsqueeze(-1).expand(B_in, M_sel, wm.d_model))
    cv_sel = cand_valid.gather(1, sel_all)
    cos_sel = cos_all.gather(1, sel_all)

    lg_sel = wm.pm.world_predictor(
        cur_x.unsqueeze(1).expand(B_in, M_sel, K, N_n, 4).reshape(B_in * M_sel * K, N_n, 4),
        edges.unsqueeze(1).expand(B_in, M_sel, K, N_n, N_n).reshape(B_in * M_sel * K, N_n, N_n),
        mask.unsqueeze(1).expand(B_in, M_sel, K, N_n).reshape(B_in * M_sel * K, N_n),
        cz_sel.unsqueeze(2).expand(B_in, M_sel, K, wm.d_model).reshape(B_in * M_sel * K, wm.d_model),
    ).view(B_in, M_sel, K, N_n, 4, 4)

    ce_sel = graph_ce_loss(
        lg_sel,
        mid_gt.unsqueeze(1).expand(B_in, M_sel, K, N_n, 4),
        cur_x.unsqueeze(1).expand(B_in, M_sel, K, N_n, 4),
        mask.unsqueeze(1).expand(B_in, M_sel, K, N_n),
        change_weight=tc.change_weight,
        unchg_weight=tc.unchg_weight,
        reduction="none",
    ).mean(dim=-1)
    cost_sel = (ce_sel + cos_sel).masked_fill(~cv_sel, 1e6)

    has_a = cv_sel[:, :n_a].any(dim=1)
    l_attr_vec = torch.where(
        has_a,
        cost_sel[:, :n_a].min(dim=1).values,
        torch.zeros((B_in,), device=cur_x.device, dtype=cost_sel.dtype),
    )
    l_sl_vec = cost_sel[:, n_a:].min(dim=1).values
    win_sel_idx = cost_sel.argmin(dim=1)
    return l_attr_vec, l_sl_vec, lg_sel, win_sel_idx


def _to_dev_ms(d: dict[str, torch.Tensor], idx: torch.Tensor, dev: torch.device) -> dict[str, torch.Tensor]:
    return {k: v[idx].to(dev) for k, v in d.items()}


@torch.no_grad()
def _precompute_train_targets(wm: MultiStepWorkingMemory, tr: dict[str, torch.Tensor], dev: torch.device) -> dict[str, torch.Tensor]:
    """Precompute teacher 1-step hypothesis vectors `(z1*, z2*, z1_rev*, g1_rev*)` using frozen `pm`."""
    N_ep = len(tr["n_steps"])
    D = wm.d_model
    z1 = torch.zeros((N_ep, D), dtype=torch.float32)
    z2 = torch.zeros((N_ep, D), dtype=torch.float32)
    z1_rev = torch.zeros((N_ep, D), dtype=torch.float32)
    g1_rev = tr["support_mid"][:, :, 0].clone()  # fallback copy

    # Build g1_rev on disjoint L=2 episodes where r1 and r2 commute
    disj_idx = ((tr["n_steps"] == 2) & (tr["is_causal"] == 0)).nonzero(as_tuple=True)[0].tolist()
    for i in disj_idx:
        r2 = int(tr["rule_seq"][i, 1].item())
        sx_i = tr["support_x"][i].numpy()
        se_i = tr["support_edges"][i].numpy()
        sm_i = tr["support_mask"][i].numpy()
        g1_rev[i] = torch.from_numpy(np.stack([apply_known_rule(r2, sx_i[k], se_i[k], sm_i[k]) for k in range(sx_i.shape[0])]))

    for s in range(0, N_ep, 64):
        idx = torch.arange(s, min(s + 64, N_ep))
        b = _to_dev_ms(tr, idx, dev)
        solv = b["is_contra"] == 0
        if not bool(solv.any()):
            continue
        g0 = b["support_x"][solv]
        g1 = b["support_mid"][solv, :, 0]
        g2 = b["support_y"][solv]
        se = b["support_edges"][solv]
        sm = b["support_mask"][solv]

        zv1, _, _ = wm.solve_one_step(g0, g1, se, sm)
        zv2, _, _ = wm.solve_one_step(g1, g2, se, sm)
        solv_cpu = solv.cpu()
        z1[idx[solv_cpu]] = zv1.cpu()
        z2[idx[solv_cpu]] = zv2.cpu()

        is_disj = solv & (b["n_steps"] == 2) & (b["is_causal"] == 0)
        if bool(is_disj.any()):
            is_disj_cpu = is_disj.cpu()
            gr = g1_rev[idx[is_disj_cpu]].to(dev)
            zv_r, _, _ = wm.solve_one_step(b["support_x"][is_disj], gr, b["support_edges"][is_disj], b["support_mask"][is_disj])
            z1_rev[idx[is_disj_cpu]] = zv_r.cpu()

    return {"z1": z1, "z2": z2, "z1_rev": z1_rev, "g1_rev": g1_rev}


@torch.no_grad()
def _build_proc_mem_from_train(
    wm: MultiStepWorkingMemory, tr: dict[str, torch.Tensor], dev: torch.device, n_c: int = 48, n_a: int = 24
) -> None:
    """Build unsupervised factorized procedural memory strictly from clean `train.pt` 1-step programs."""
    solv_tr = (tr["is_contra"] == 0).nonzero(as_tuple=True)[0]
    zs: list[torch.Tensor] = []
    for s in range(0, len(solv_tr), 64):
        idx = solv_tr[s : s + 64]
        sx_b = tr["support_x"][idx].to(dev)
        g1_b = tr["support_mid"][idx, :, 0].to(dev)
        sy_b = tr["support_y"][idx].to(dev)
        se_b = tr["support_edges"][idx].to(dev)
        sm_b = tr["support_mask"][idx].to(dev)
        z1, _, a1 = wm.solve_one_step(sx_b, g1_b, se_b, sm_b)
        if bool((a1 > 0.999).any()):
            zs.append(z1[a1 > 0.999].cpu())
        m2 = (tr["n_steps"][idx] == 2).to(dev)
        if bool(m2.any()):
            z2, _, a2 = wm.solve_one_step(g1_b[m2], sy_b[m2], se_b[m2], sm_b[m2])
            if bool((a2 > 0.999).any()):
                zs.append(z2[a2 > 0.999].cpu())
    z_clean = torch.cat(zs, dim=0)
    wm.build_procedural_memory(
        z_clean,
        tr["support_x"][:32, 0].to(dev),
        tr["support_edges"][:32, 0].to(dev),
        tr["support_mask"][:32, 0].to(dev),
        n_c=n_c,
        n_a=n_a,
    )


@torch.no_grad()
def _collect_solve_outputs(
    wm: MultiStepWorkingMemory,
    d: dict[str, torch.Tensor],
    dev: torch.device,
    max_steps: int = 2,
    beam_width: int = 6,
    tau_halt: float = 0.08,
    tau_contra: float = 0.20,
    use_proc_mem: bool = False,
) -> dict[str, torch.Tensor]:
    wm.eval()
    same_w = torch.tensor(
        [
            int(rule_writes_attr(int(r[0])) == rule_writes_attr(int(r[1])))
            if (int(ns) == 2 and int(r[0]) >= 0 and int(r[1]) >= 0)
            else 0
            for ns, r in zip(d["n_steps"].tolist(), d["rule_seq"].tolist())
        ],
        dtype=torch.long,
    )
    outs = {
        "q_ok": [], "sup_acc": [], "best_err": [], "pred_steps": [],
        "n_steps": [], "is_causal": [], "is_contra": [], "same_writes": [same_w],
    }
    for s in range(0, len(d["n_steps"]), 32):
        idx = torch.arange(s, min(s + 32, len(d["n_steps"])))
        b = _to_dev_ms(d, idx, dev)
        res = wm.solve(
            b["support_x"], b["support_y"], b["support_edges"], b["support_mask"],
            b["query_x"], b["query_edges"], b["query_mask"],
            max_steps=max_steps, beam_width=beam_width, tau_halt=tau_halt, tau_contra=tau_contra,
            use_proc_mem=use_proc_mem,
        )
        q_ok = graph_exact_accuracy(res["query_pred"], b["query_y"], b["query_mask"]).cpu()
        outs["q_ok"].append(q_ok)
        outs["sup_acc"].append(res["best_sup_acc"].cpu())
        outs["best_err"].append(res["best_err"].cpu())
        outs["pred_steps"].append(res["pred_steps"].cpu())
        outs["n_steps"].append(d["n_steps"][idx].cpu())
        outs["is_causal"].append(d["is_causal"][idx].cpu())
        outs["is_contra"].append(d["is_contra"][idx].cpu())
    return {k: torch.cat(v, dim=0) for k, v in outs.items()}


def _metrics_from_raw(raw: dict[str, torch.Tensor], tau_contra: float) -> dict[str, float]:
    pred_contra = (raw["sup_acc"] < 0.999) | (raw["best_err"] >= tau_contra)
    # Anti-shortcut: any SOLVABLE episode mistakenly rejected as CONTRADICTORY scores 0.0
    solv_acc = (raw["q_ok"] * (~pred_contra).float())

    m: dict[str, float] = {}
    is_c = raw["is_contra"] == 1
    m1 = (~is_c) & (raw["n_steps"] == 1)
    m2 = (~is_c) & (raw["n_steps"] == 2)
    m3 = (~is_c) & (raw["n_steps"] == 3)
    mc = m2 & (raw["is_causal"] == 1)
    md = m2 & (raw["is_causal"] == 0)

    if bool(m1.any()):
        m["step1"] = float(solv_acc[m1].mean())
        m["step1_halt1"] = float((raw["pred_steps"][m1] == 1).float().mean())
    if bool(m2.any()):
        m["step2"] = float(solv_acc[m2].mean())
    if bool(mc.any()):
        m["step2_causal"] = float(solv_acc[mc].mean())
        mc_same = mc & (raw["same_writes"] == 1)
        mc_diff = mc & (raw["same_writes"] == 0)
        if bool(mc_same.any()):
            m["step2_causal_same"] = float(solv_acc[mc_same].mean())
        if bool(mc_diff.any()):
            m["step2_causal_diff"] = float(solv_acc[mc_diff].mean())
    if bool(md.any()):
        m["step2_disjoint"] = float(solv_acc[md].mean())
    if bool(m3.any()):
        m["step3"] = float(solv_acc[m3].mean())
        m3c = m3 & (raw["is_causal"] == 1)
        m3d = m3 & (raw["is_causal"] == 0)
        if bool(m3c.any()):
            m["step3_causal"] = float(solv_acc[m3c].mean())
        if bool(m3d.any()):
            m["step3_disjoint"] = float(solv_acc[m3d].mean())
    if bool(is_c.any()):
        m["contra_recall"] = float(pred_contra[is_c].float().mean())
        solv_all = ~is_c
        m["false_contra_rate"] = float(pred_contra[solv_all].float().mean())
    return {k: round(v, 4) for k, v in m.items()}


def _calibrate_tau_contra(raw_val: dict[str, torch.Tensor]) -> float:
    grid = (0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.28, 0.35)
    best_tau = 0.20
    best_bal = -1.0
    solv = raw_val["is_contra"] == 0
    cont = raw_val["is_contra"] == 1
    for tau in grid:
        pred_contra = (raw_val["sup_acc"] < 0.999) | (raw_val["best_err"] >= tau)
        solv_ok = float(((raw_val["q_ok"] > 0.5) & (~pred_contra))[solv].float().mean())
        cont_ok = float(pred_contra[cont].float().mean())
        bal = 0.5 * (solv_ok + cont_ok)
        if bal >= best_bal - 1e-6:
            best_bal = max(best_bal, bal)
            best_tau = float(tau)
    return best_tau


def main() -> None:
    ck = sys.argv[1]
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(f"runs/p4_wm_v4_s{seed}")
    eval_test = os.environ.get("EVAL_TEST") == "1"
    eval_ckpt = os.environ.get("EVAL_CKPT")
    data_dir = Path(os.environ.get("DATA_DIR", "data_graph/phase4"))
    beam_w = int(os.environ.get("BEAM_WIDTH", "10"))

    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tc = TrainConfigV2()

    pm_pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pm_pl["model_config"])).to(dev)
    pm.load_state_dict(pm_pl["model_state"])
    wm = MultiStepWorkingMemory(pm, n_proposer_layers=3, n_critic_layers=2, k_attr=1, k_slot=16, n_slot_layers=3).to(dev)

    tr = torch.load(data_dir / "train.pt", weights_only=True)
    va = torch.load(data_dir / "val.pt", weights_only=True)
    tr_same_w = torch.tensor(
        [
            int(
                int(ns) == 2
                and int(isc) == 1
                and int(r[0]) >= 0
                and int(r[1]) >= 0
                and rule_writes_attr(int(r[0])) == rule_writes_attr(int(r[1]))
            )
            for ns, isc, r in zip(tr["n_steps"].tolist(), tr["is_causal"].tolist(), tr["rule_seq"].tolist())
        ],
        dtype=torch.bool,
    )
    same_tr_idx = tr_same_w.nonzero(as_tuple=True)[0]

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if eval_ckpt:
        epochs = 0
        targets = {}
    else:
        targets = _precompute_train_targets(wm, tr, dev)

    params = [p for p in wm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=6e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=3e-5)

    N = len(tr["n_steps"])
    BS = int(os.environ.get("BATCH_SIZE", "32"))
    best_score = -1.0
    hist: list[dict] = []

    for ep in range(1, epochs + 1):
        wm.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ep_pool = torch.cat([torch.arange(N), same_tr_idx, same_tr_idx], dim=0)
        perm = ep_pool[torch.randperm(len(ep_pool))]
        tot_loss = 0.0
        n_steps_ep = 0

        for s in range(0, len(ep_pool), BS):
            idx = perm[s : s + BS]
            b = _to_dev_ms(tr, idx, dev)
            solv = b["is_contra"] == 0
            if not bool(solv.any()):
                continue

            sx = b["support_x"][solv]
            sy = b["support_y"][solv]
            se = b["support_edges"][solv]
            sm = b["support_mask"][solv]
            g1_gt = b["support_mid"][solv, :, 0]
            ns = b["n_steps"][solv]
            is_c = b["is_causal"][solv] == 1
            idx_solv_cpu = idx[solv.cpu()]
            same_c = tr_same_w[idx_solv_cpu].to(dev)
            z1_t = targets["z1"][idx_solv_cpu].to(dev)
            z2_t = targets["z2"][idx_solv_cpu].to(dev)
            z1_r = targets["z1_rev"][idx_solv_cpu].to(dev)
            g1_r = targets["g1_rev"][idx_solv_cpu].to(dev)

            B_s, K, N_n, _ = sx.shape
            cand_z, cand_valid = wm.propose_candidates(sx, sy, se, sm)  # (B_s, M_c, D)

            # Decoupled attr & slot WTA losses with equal 1.0 slot weight
            l1_at_f, l1_sl_f, lg1_sel, win1_sel = _eval_wta_branches(
                wm, sx, sy, se, sm, g1_gt, z1_t, tc, cand_z, cand_valid
            )
            loss1_vec = l1_at_f + 1.0 * l1_sl_f

            # Symmetric supervision on commuting disjoint L=2 episodes (trains proposer for BOTH orders)
            is_disj2 = (ns == 2) & (~is_c)
            if bool(is_disj2.any()):
                l1_at_r, l1_sl_r, _, _ = _eval_wta_branches(
                    wm,
                    sx[is_disj2],
                    sy[is_disj2],
                    se[is_disj2],
                    sm[is_disj2],
                    g1_r[is_disj2],
                    z1_r[is_disj2],
                    tc,
                    cand_z[is_disj2],
                    cand_valid[is_disj2],
                )
                loss1_rev = l1_at_r + 1.0 * l1_sl_r
                loss1_sym = loss1_vec.clone()
                loss1_sym[is_disj2] = 0.5 * loss1_vec[is_disj2] + 0.5 * loss1_rev
                loss1_vec = loss1_sym

            w1 = torch.where(same_c, 2.0, torch.where(is_c, 1.5, 1.0))
            l_step1 = (loss1_vec * w1).mean()

            # Step-2 proposer supervision on L=2 (symmetric GT fwd/rev + detached rollout G_1_hat != sy)
            m2 = ns == 2
            l_step2 = torch.zeros((), device=dev)
            if bool(m2.any()):
                w2 = w1[m2]
                l2_at_f, l2_sl_f, _, _ = _eval_wta_branches(
                    wm, g1_gt[m2], sy[m2], se[m2], sm[m2], sy[m2], z2_t[m2], tc
                )
                loss2_vec = l2_at_f + 1.0 * l2_sl_f

                d_sub = m2 & (~is_c)
                if bool(d_sub.any()):
                    l2_at_r, l2_sl_r, _, _ = _eval_wta_branches(
                        wm, g1_r[d_sub], sy[d_sub], se[d_sub], sm[d_sub], sy[d_sub], z1_t[d_sub], tc
                    )
                    loss2_sym = loss2_vec.clone()
                    disj_in_m2 = ~is_c[m2]
                    loss2_sym[disj_in_m2] = 0.5 * loss2_vec[disj_in_m2] + 0.5 * (l2_at_r + 1.0 * l2_sl_r)
                    loss2_vec = loss2_sym

                l_step2 = (loss2_vec * w2).mean()
                if ep >= 5:
                    with torch.no_grad():
                        lg1_m2 = lg1_sel[m2][torch.arange(int(m2.sum()), device=dev), win1_sel[m2]]
                        g1_hat = predict_graph_from_logits(lg1_m2, sm[m2])
                        closer_rev = is_disj2[m2] & (
                            (g1_hat != g1_r[m2]).sum(dim=(1, 2, 3)) < (g1_hat != g1_gt[m2]).sum(dim=(1, 2, 3))
                        )
                        z2_hat_tgt = torch.where(closer_rev.unsqueeze(-1), z1_t[m2], z2_t[m2])
                        still_diff = ((g1_hat != sy[m2]) & sm[m2].unsqueeze(-1)).any(dim=(1, 2, 3))
                    if bool(still_diff.any()):
                        l2_at_h, l2_sl_h, _, _ = _eval_wta_branches(
                            wm,
                            g1_hat[still_diff],
                            sy[m2][still_diff],
                            se[m2][still_diff],
                            sm[m2][still_diff],
                            sy[m2][still_diff],
                            z2_hat_tgt[still_diff],
                            tc,
                        )
                        l_step2 = 0.5 * l_step2 + 0.5 * ((l2_at_h + 1.0 * l2_sl_h) * w2[still_diff]).mean()

            # ProgressCritic loss: positive G_1 (fwd or rev for disjoint) vs wrong proposal, noop, and causal reverse
            with torch.no_grad():
                sm_sel = sm.unsqueeze(1).expand(B_s, lg1_sel.shape[1], K, N_n)
                pred1_sel = predict_graph_from_logits(lg1_sel, sm_sel)
                diff_gt = ((pred1_sel != g1_gt.unsqueeze(1)) & sm_sel.unsqueeze(-1)).any(dim=(-3, -2, -1))
                diff_rev = ((pred1_sel != g1_r.unsqueeze(1)) & sm_sel.unsqueeze(-1)).any(dim=(-3, -2, -1))
                diff_valid_neg = torch.where(is_disj2.unsqueeze(1), diff_gt & diff_rev, diff_gt)
                if bool(diff_valid_neg.any()):
                    neg_scores = diff_valid_neg.float() + torch.rand(pred1_sel.shape[:2], device=dev) * 0.1
                    neg_idx_sel = neg_scores.argmax(dim=1)
                else:
                    neg_idx_sel = torch.zeros((B_s,), dtype=torch.long, device=dev)
                neg_wrong = pred1_sel[torch.arange(B_s, device=dev), neg_idx_sel]

                no_sel_neg = ~diff_valid_neg.any(dim=1)
                if bool(no_sel_neg.any()):
                    n_fb = int(no_sel_neg.sum())
                    fb_z = cand_z[no_sel_neg, torch.randint(0, cand_z.shape[1], (n_fb,), device=dev)]
                    _, fb_pred = wm.rollout_step(sx[no_sel_neg], se[no_sel_neg], sm[no_sel_neg], fb_z)
                    neg_wrong[no_sel_neg] = fb_pred

                caus_idx = (m2 & is_c).nonzero(as_tuple=True)[0]
                if len(caus_idx) > 0:
                    _, wrong_order = wm.rollout_step(sx[caus_idx], se[caus_idx], sm[caus_idx], z2_t[caus_idx])
                    neg_wrong[caus_idx] = wrong_order

                use_rev_pos = is_disj2 & (torch.rand((B_s,), device=dev) < 0.5)
                g1_pos_tgt = torch.where(use_rev_pos.view(B_s, 1, 1, 1), g1_r, g1_gt)

            sc_pos = wm.critic(sx, g1_pos_tgt, sy, se, sm)
            sc_noop = wm.critic(sx, sx, sy, se, sm)
            sc_neg = wm.critic(sx, neg_wrong, sy, se, sm)
            l_critic = (
                F.binary_cross_entropy_with_logits(sc_pos, torch.ones_like(sc_pos))
                + 0.5 * F.binary_cross_entropy_with_logits(sc_noop, torch.zeros_like(sc_noop))
                + 0.5 * F.binary_cross_entropy_with_logits(sc_neg, torch.zeros_like(sc_neg))
                + 0.5 * F.relu(1.5 - (sc_pos - sc_neg)).mean()
                + 0.5 * F.relu(1.5 - (sc_pos - sc_noop)).mean()
            )

            loss = l_step1 + l_step2 + 0.5 * l_critic
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += float(loss)
            n_steps_ep += 1

        sched.step()
        if ep % 5 == 0 or ep == epochs:
            raw_va = _collect_solve_outputs(wm, va, dev, max_steps=2, beam_width=beam_w)
            tau_c = _calibrate_tau_contra(raw_va)
            vm = _metrics_from_raw(raw_va, tau_c)
            score = (
                0.25 * vm.get("step1", 0.0)
                + 0.35 * vm.get("step2", 0.0)
                + 0.25 * vm.get("step2_causal", 0.0)
                + 0.15 * vm.get("contra_recall", 0.0)
            )
            peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if dev.type == "cuda" else 0.0
            row = {
                "ep": ep,
                "loss": round(tot_loss / max(1, n_steps_ep), 4),
                "score": round(score, 4),
                "tau_contra": tau_c,
                "peak_vram_gb": peak_gb,
                **vm,
            }
            hist.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if score > best_score:
                best_score = score
                atomic_save_checkpoint({
                    "version": "v4",
                    "teacher": ck,
                    "seed": seed,
                    "epoch": ep,
                    "tau_contra": tau_c,
                    "d_model": wm.d_model,
                    "n_proposer_layers": 3,
                    "k_attr": 1,
                    "k_slot": 16,
                    "n_slot_layers": 3,
                    "beam_width": beam_w,
                    "proposer_state": wm.proposer.state_dict(),
                    "critic_state": wm.critic.state_dict(),
                    "val_metrics": vm,
                }, out_dir / "best.pt")

    if not eval_ckpt:
        atomic_save_checkpoint({
            "version": "v4",
            "teacher": ck,
            "seed": seed,
            "epoch": epochs,
            "tau_contra": hist[-1]["tau_contra"] if hist else 0.20,
            "d_model": wm.d_model,
            "n_proposer_layers": 3,
            "k_attr": 1,
            "k_slot": 16,
            "n_slot_layers": 3,
            "beam_width": beam_w,
            "proposer_state": wm.proposer.state_dict(),
            "critic_state": wm.critic.state_dict(),
        }, out_dir / "last.pt")

    best_ckpt_path = Path(eval_ckpt) if eval_ckpt else (out_dir / "best.pt")
    best_pl = torch.load(best_ckpt_path, map_location=dev, weights_only=False)
    wm.proposer.load_state_dict(best_pl["proposer_state"])
    wm.critic.load_state_dict(best_pl["critic_state"])

    if "proc_c_bank" in best_pl and best_pl["proc_c_bank"].shape[0] > 0:
        wm.load_procedural_memory(best_pl["proc_c_bank"], best_pl["proc_a_bank"], best_pl["proc_a_dom"])
        raw_va = _collect_solve_outputs(wm, va, dev, max_steps=2, beam_width=beam_w, use_proc_mem=True)
        tau_best = float(best_pl["tau_contra"])
    else:
        _build_proc_mem_from_train(wm, tr, dev)
        raw_va = _collect_solve_outputs(wm, va, dev, max_steps=2, beam_width=beam_w, use_proc_mem=True)
        tau_best = _calibrate_tau_contra(raw_va)
        best_pl["proc_c_bank"] = wm.proc_c_bank.cpu()
        best_pl["proc_a_bank"] = wm.proc_a_bank.cpu()
        best_pl["proc_a_dom"] = wm.proc_a_dom.cpu()
        best_pl["tau_contra"] = tau_best
        best_pl["version"] = "v4_procmem"
        best_pl["val_metrics"] = _metrics_from_raw(raw_va, tau_best)
        atomic_save_checkpoint(best_pl, best_ckpt_path)

    val_best = _metrics_from_raw(raw_va, tau_best)
    res: dict = {
        "version": "v4_procmem",
        "seed": seed,
        "teacher": ck,
        "n_proposer_layers": 3,
        "k_attr": 1,
        "k_slot": 16,
        "n_slot_layers": 3,
        "proc_c_size": int(wm.proc_c_bank.shape[0]),
        "proc_a_size": int(wm.proc_a_bank.shape[0]),
        "beam_width": beam_w,
        "tau_contra": tau_best,
        "best_epoch": best_pl.get("epoch"),
        "params_trainable": sum(p.numel() for p in params),
        "params_total": sum(p.numel() for p in wm.parameters()),
        "sec": round(time.time() - t0, 1),
        "hist": hist,
        "val_best": val_best,
    }
    if eval_test:
        for sp, ms in (("test_id", 2), ("test_pair_ood", 2), ("test_comp_ood", 2), ("test_len3_ood", 3)):
            ds = torch.load(data_dir / f"{sp}.pt", weights_only=True)
            raw_sp = _collect_solve_outputs(wm, ds, dev, max_steps=ms, beam_width=beam_w, use_proc_mem=True)
            res[sp] = _metrics_from_raw(raw_sp, tau_best)

    print(json.dumps(res, ensure_ascii=False), flush=True)
    out_json = out_dir / ("eval_test.json" if eval_ckpt else "result.json")
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out_dir, flush=True)


if __name__ == "__main__":
    main()
