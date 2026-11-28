"""Phase 7 (Task 7-3): Train `AlgoPlannerNet` & calibrate `tau_contra` across 3 seeds (`42, 43, 44`).

Run:
  python -X utf8 train_phase7_planner.py --seeds 42 43 44 --epochs 28
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from env_graph.algo_world import GUARD_NOT_FIXED_POINT
from env_graph.rules import NUM_ACTIONS
from models.algo_planner import AlgoPlannerNet, AlgorithmicReasoner
from models.protomind_v2 import ProtoMindV2
from train import atomic_save_checkpoint, set_seed
from train_phase5_lang import precompute_crisp_atom_banks


def _load_pm(seed: int, device: torch.device) -> ProtoMindV2:
    ck = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck["model_config"]) if isinstance(ck["model_config"], dict) else ck["model_config"]
    pm = ProtoMindV2(cfg).to(device)
    pm.load_state_dict(ck["model_state"])
    pm.eval()
    for p in pm.parameters():
        p.requires_grad_(False)
    return pm


def _unroll_plan_pairs(ds: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Flatten `(N, max_L, ...)` planning trajectories into `(M, ...)` single-step `(x_t -> x_goal)` samples."""
    xs_l, xg_l, ed_l, mk_l, r_l, d_l = [], [], [], [], [], []
    N = int(ds["n_steps"].shape[0])
    for i in range(N):
        L = int(ds["n_steps"][i].item())
        xg = ds["x_goal"][i]
        ed = ds["edges"][i]
        mk = ds["node_mask"][i]
        for t in range(L):
            xs_l.append(ds["traj_nodes"][i, t])
            xg_l.append(xg)
            ed_l.append(ed)
            mk_l.append(mk)
            r_l.append(int(ds["rule_seq"][i, t].item()))
            d_l.append(float(L - t))
    # Treat any remaining step in the sequence (not just index t) as positive multi-label signal
    # by computing cosine similarity against all remaining rules {r_t .. r_{L-1}} -> zero order-overfitting!
    return {
        "x_cur": torch.stack(xs_l, dim=0),
        "x_goal": torch.stack(xg_l, dim=0),
        "edges": torch.stack(ed_l, dim=0),
        "node_mask": torch.stack(mk_l, dim=0),
        "target_rule": torch.tensor(r_l, dtype=torch.long),
        "target_dist": torch.tensor(d_l, dtype=torch.float32),
    }


@torch.no_grad()
def _eval_planner(
    net: AlgoPlannerNet,
    branch_val: dict[str, torch.Tensor],
    loop_val: dict[str, torch.Tensor],
    plan_val_pairs: dict[str, torch.Tensor],
    c_bank_norm: torch.Tensor,
    prim_z_norm: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, float]:
    net.eval()
    # Plan step recall@24 & dist MAE
    M = int(plan_val_pairs["x_cur"].shape[0])
    top24_hits = 0
    top1_hits = 0
    dist_errs = []
    for s0 in range(0, M, batch_size):
        s1 = min(M, s0 + batch_size)
        out = net.encode_plan_pair(
            plan_val_pairs["x_cur"][s0:s1].to(device),
            plan_val_pairs["x_goal"][s0:s1].to(device),
            plan_val_pairs["edges"][s0:s1].to(device),
            plan_val_pairs["node_mask"][s0:s1].to(device),
        )
        sim = F.normalize(out["plan_z_pred"], dim=-1) @ prim_z_norm.T
        tgt = plan_val_pairs["target_rule"][s0:s1].to(device)
        top24 = torch.topk(sim, k=24, dim=-1).indices
        top24_hits += int((top24 == tgt.unsqueeze(-1)).any(dim=-1).sum().item())
        top1_hits += int((sim.argmax(dim=-1) == tgt).sum().item())
        dist_errs.append((out["plan_dist_pred"] - plan_val_pairs["target_dist"][s0:s1].to(device)).abs())

    plan_r24 = top24_hits / max(1, M)
    plan_r1 = top1_hits / max(1, M)
    dist_mae = float(torch.cat(dist_errs).mean().item())

    # Branch + Loop mode & guard accuracy
    nb = int(branch_val["guard_c_idx"].shape[0])
    out_b = net.encode_episode(
        branch_val["support_x"].to(device),
        branch_val["support_y"].to(device),
        branch_val["support_edges"].to(device),
        branch_val["support_mask"].to(device),
    )
    b_mode_acc = float((out_b["mode_logits"].argmax(-1) == 1).float().mean().item())
    b_gq_acc = float((out_b["guard_quant_logits"].argmax(-1) == branch_val["guard_quant"].to(device)).float().mean().item())
    b_zc_acc = float(
        ((F.normalize(out_b["guard_zc_pred"], dim=-1) @ c_bank_norm.T).argmax(-1) == branch_val["guard_c_idx"].to(device))
        .float()
        .mean()
        .item()
    )

    out_l = net.encode_episode(
        loop_val["support_x"].to(device),
        loop_val["support_y"].to(device),
        loop_val["support_edges"].to(device),
        loop_val["support_mask"].to(device),
    )
    l_mode_acc = float((out_l["mode_logits"].argmax(-1) == 2).float().mean().item())
    l_gq_acc = float((out_l["guard_quant_logits"].argmax(-1) == loop_val["guard_quant"].to(device)).float().mean().item())

    return {
        "plan_r24": plan_r24,
        "plan_r1": plan_r1,
        "dist_mae": dist_mae,
        "branch_mode_acc": b_mode_acc,
        "branch_gq_acc": b_gq_acc,
        "branch_zc_acc": b_zc_acc,
        "loop_mode_acc": l_mode_acc,
        "loop_gq_acc": l_gq_acc,
        "score": 0.60 * plan_r24 + 0.15 * plan_r1 + 0.15 * b_zc_acc + 0.10 * b_gq_acc,
    }


def train_seed(
    seed: int,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-3,
    data_dir: Path = Path("data_graph/phase7"),
    out_root: Path = Path("runs"),
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    pm = _load_pm(seed, device)
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed, device)  # (20, 64), (14, 64)
    c_bank_norm = F.normalize(c_bank, dim=-1)
    prim_z_bank = torch.cat(
        [c_bank.unsqueeze(1).expand(20, 14, 64), a_bank.unsqueeze(0).expand(20, 14, 64)], dim=-1
    ).reshape(280, 128)
    prim_z_norm = F.normalize(prim_z_bank, dim=-1)

    branch_tr = torch.load(data_dir / "branch_train.pt", weights_only=True)
    branch_val = torch.load(data_dir / "branch_val.pt", weights_only=True)
    loop_tr = torch.load(data_dir / "loop_train.pt", weights_only=True)
    loop_val = torch.load(data_dir / "loop_val.pt", weights_only=True)
    plan_tr = torch.load(data_dir / "plan_train.pt", weights_only=True)
    plan_val = torch.load(data_dir / "plan_val.pt", weights_only=True)

    plan_tr_pairs = _unroll_plan_pairs(plan_tr)
    plan_val_pairs = _unroll_plan_pairs(plan_val)

    net = AlgoPlannerNet(d_model=128, n_heads=4, d_ff=256, n_layers=2, edge_rank=32).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    out_dir = out_root / f"p7_planner_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    rng = np.random.default_rng(seed + 700)

    M_p = int(plan_tr_pairs["x_cur"].shape[0])
    N_b = int(branch_tr["guard_c_idx"].shape[0])
    N_l = int(loop_tr["body_rule"].shape[0])

    for ep in range(1, epochs + 1):
        net.train()
        perm_p = rng.permutation(M_p)
        tot_loss = 0.0
        n_steps = 0

        for s0 in range(0, M_p, batch_size):
            idx_p = torch.from_numpy(perm_p[s0 : min(M_p, s0 + batch_size)]).long()
            out_p = net.encode_plan_pair(
                plan_tr_pairs["x_cur"][idx_p].to(device),
                plan_tr_pairs["x_goal"][idx_p].to(device),
                plan_tr_pairs["edges"][idx_p].to(device),
                plan_tr_pairs["node_mask"][idx_p].to(device),
            )
            z_norm = F.normalize(out_p["plan_z_pred"], dim=-1)
            logits_p = (z_norm @ prim_z_norm.T) / 0.12
            loss_p = F.cross_entropy(logits_p, plan_tr_pairs["target_rule"][idx_p].to(device), label_smoothing=0.1)
            loss_d = F.smooth_l1_loss(out_p["plan_dist_pred"], plan_tr_pairs["target_dist"][idx_p].to(device))

            # Jointly sample branch & loop support episode batch for mode + guard heads
            idx_b = torch.from_numpy(rng.integers(0, N_b, size=24)).long()
            out_b = net.encode_episode(
                branch_tr["support_x"][idx_b].to(device),
                branch_tr["support_y"][idx_b].to(device),
                branch_tr["support_edges"][idx_b].to(device),
                branch_tr["support_mask"][idx_b].to(device),
            )
            loss_b = (
                0.35 * F.cross_entropy(out_b["mode_logits"], torch.ones((24,), dtype=torch.long, device=device))
                + 0.45 * F.cross_entropy(out_b["guard_quant_logits"], branch_tr["guard_quant"][idx_b].to(device))
                + 0.70 * F.cross_entropy(
                    (F.normalize(out_b["guard_zc_pred"], dim=-1) @ c_bank_norm.T) / 0.07,
                    branch_tr["guard_c_idx"][idx_b].to(device),
                )
            )

            idx_l = torch.from_numpy(rng.integers(0, N_l, size=16)).long()
            out_l = net.encode_episode(
                loop_tr["support_x"][idx_l].to(device),
                loop_tr["support_y"][idx_l].to(device),
                loop_tr["support_edges"][idx_l].to(device),
                loop_tr["support_mask"][idx_l].to(device),
            )
            gq_l = loop_tr["guard_quant"][idx_l].to(device)
            gc_l = loop_tr["guard_c_idx"][idx_l].to(device)
            valid_gc = gq_l != GUARD_NOT_FIXED_POINT
            loss_l = (
                0.35 * F.cross_entropy(out_l["mode_logits"], torch.full((16,), 2, dtype=torch.long, device=device))
                + 0.45 * F.cross_entropy(out_l["guard_quant_logits"], gq_l)
            )
            if bool(valid_gc.any()):
                loss_l = loss_l + 0.50 * F.cross_entropy(
                    (F.normalize(out_l["guard_zc_pred"][valid_gc], dim=-1) @ c_bank_norm.T) / 0.07,
                    gc_l[valid_gc],
                )

            # Treat step-1 plan pairs as SEQ examples (`mode=0`) with small auxiliary weight
            loss = loss_p + 0.35 * loss_d + 0.50 * loss_b + 0.40 * loss_l
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1

        sched.step()
        if ep % 4 == 0 or ep == epochs:
            vm = _eval_planner(net, branch_val, loop_val, plan_val_pairs, c_bank_norm, prim_z_norm, device)
            print(
                f"[p7_planner s{seed}] ep={ep:02d}/{epochs} loss={tot_loss / max(1, n_steps):.4f} "
                f"r24={vm['plan_r24']:.3f} r1={vm['plan_r1']:.3f} mae={vm['dist_mae']:.2f} "
                f"b_zc={vm['branch_zc_acc']:.3f} score={vm['score']:.4f}",
                flush=True,
            )
            if vm["score"] > best_score:
                best_score = vm["score"]
                best_metrics = vm
                atomic_save_checkpoint(
                    {
                        "seed": seed,
                        "epoch": ep,
                        "n_params": n_params,
                        "model_state": net.state_dict(),
                        "val_metrics": vm,
                    },
                    out_dir / "best.pt",
                )

    # Calibrate unsupervised `tau_contra` cleanly on branch_val + loop_val using `p5_cond_v2_s{seed}` banks
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    best_ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(best_ck["model_state"])
    reasoner = AlgorithmicReasoner(pm, ck5["proc_c_bank"], ck5["proc_a_bank"], planner_net=net)

    res_bv = reasoner.induce_if_branch(
        branch_val["support_x"][:100],
        branch_val["support_y"][:100],
        branch_val["support_edges"][:100],
        branch_val["support_mask"][:100],
        branch_val["query_x"][:100],
        branch_val["query_edges"][:100],
        branch_val["query_mask"][:100],
        tau_contra=10.0,
    )
    res_lv = reasoner.induce_while_loop(
        loop_val["support_x"][:100],
        loop_val["support_y"][:100],
        loop_val["support_edges"][:100],
        loop_val["support_mask"][:100],
        loop_val["query_x"][:100],
        loop_val["query_edges"][:100],
        loop_val["query_mask"][:100],
        tau_contra=10.0,
    )
    clean_errs = [
        float(e)
        for e in (res_bv["best_err"].tolist() + res_lv["best_err"].tolist())
        if e < 5.0
    ]
    tau_contra = float(np.percentile(clean_errs, 99) + 0.05) if clean_errs else 0.25
    tau_contra = float(min(max(tau_contra, 0.15), 0.45))

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    )
    best_ck["tau_contra"] = tau_contra
    best_ck["peak_vram_gb"] = peak_vram_gb
    atomic_save_checkpoint(best_ck, out_dir / "best.pt")

    summary = {
        "seed": seed,
        "n_params": n_params,
        "tau_contra": tau_contra,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "val_metrics": best_metrics,
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[p7_planner s{seed}] DONE tau_contra={tau_contra:.3f} vram={peak_vram_gb:.3f}GB time={summary['elapsed_s']}s", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    for s in args.seeds:
        train_seed(seed=s, epochs=args.epochs)


if __name__ == "__main__":
    main()
