"""Phase 10 (Task 10-2): Train SceneAbstractor (`42, 43, 44`) on noisy cluttered sensory scenes.

Run:
  python -X utf8 train_phase10_abstractor.py --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from env_graph.concept_world import NUM_ATTRS
from env_graph.perception_world import D_OBJ, D_REL, M_MAX_SLOTS, SensorPhysics
from models.scene_abstractor import SceneAbstractor


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _render_batch_np(
    physics: SensorPhysics,
    rng: np.random.Generator,
    x_b: np.ndarray,
    y_b: np.ndarray,
    e_b: np.ndarray,
    m_b: np.ndarray,
) -> dict[str, torch.Tensor]:
    B = x_b.shape[0]
    obs_x = np.zeros((B, M_MAX_SLOTS, D_OBJ), dtype=np.float32)
    obs_y = np.zeros((B, M_MAX_SLOTS, D_OBJ), dtype=np.float32)
    rel_x = np.zeros((B, M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32)
    rel_y = np.zeros((B, M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32)
    obs_mask = np.zeros((B, M_MAX_SLOTS), dtype=bool)
    gt_x = np.zeros((B, M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64)
    gt_y = np.zeros((B, M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64)
    gt_e = np.zeros((B, M_MAX_SLOTS, M_MAX_SLOTS), dtype=np.int64)
    gt_sal = np.zeros((B, M_MAX_SLOTS), dtype=bool)

    for i in range(B):
        sig_o = float(rng.uniform(0.25, 0.50))
        sig_e = float(rng.uniform(0.25, 0.50))
        occ_n = float(rng.uniform(0.05, 0.16))
        occ_e = float(rng.uniform(0.04, 0.14))
        sp_e = float(rng.uniform(0.08, 0.18))
        c_lo = int(rng.integers(4, 9))
        gain = float(rng.uniform(0.85, 1.15))
        bias_s = float(rng.uniform(0.0, 0.20))
        r = physics.render_scene_pair(
            x_b[i], y_b[i], e_b[i], m_b[i], rng,
            n_clutter_range=(c_lo, min(8, c_lo + 1)),
            sigma_obj=sig_o,
            sigma_edge=sig_e,
            occ_node=occ_n,
            occ_edge=occ_e,
            occ_both=bool(rng.random() < 0.25),
            spurious_edge_p=sp_e,
            gain_range=(gain, gain),
            bias_std=bias_s,
        )
        obs_x[i] = r["obs_x"]
        obs_y[i] = r["obs_y"]
        rel_x[i] = r["rel_x"]
        rel_y[i] = r["rel_y"]
        obs_mask[i] = r["obs_mask"]
        gt_x[i] = r["gt_x_full"]
        gt_y[i] = r["gt_y_full"]
        gt_e[i] = r["gt_e_full"]
        gt_sal[i] = r["gt_sal_mask"]

    return {
        "obs_x": torch.from_numpy(obs_x),
        "obs_y": torch.from_numpy(obs_y),
        "rel_x": torch.from_numpy(rel_x),
        "rel_y": torch.from_numpy(rel_y),
        "obs_mask": torch.from_numpy(obs_mask),
        "gt_x_full": torch.from_numpy(gt_x),
        "gt_y_full": torch.from_numpy(gt_y),
        "gt_e_full": torch.from_numpy(gt_e),
        "gt_sal_mask": torch.from_numpy(gt_sal),
    }


def _compute_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    edge_w: torch.Tensor,
) -> torch.Tensor:
    obs_m = batch["obs_mask"].bool()
    sal_m = batch["gt_sal_mask"].bool()
    gt_x = batch["gt_x_full"].long()
    gt_y = batch["gt_y_full"].long()
    gt_e = batch["gt_e_full"].long()

    # Salience BCE over active observed slots (causal vs clutter)
    sal_f = sal_m.float()
    loss_sal = (
        F.binary_cross_entropy_with_logits(out["sal_x"][obs_m], sal_f[obs_m])
        + F.binary_cross_entropy_with_logits(out["sal_y"][obs_m], sal_f[obs_m])
        + 1.5 * F.binary_cross_entropy_with_logits(out["sal_p"][obs_m], sal_f[obs_m])
    ) / 3.5

    # Attribute CE over causal entity slots ONLY (clutter slots have no causal attr supervision)
    loss_attr = (
        F.cross_entropy(out["nx_s"][sal_m].reshape(-1, 4), gt_x[sal_m].reshape(-1))
        + F.cross_entropy(out["ny_s"][sal_m].reshape(-1, 4), gt_y[sal_m].reshape(-1))
        + F.cross_entropy(out["nx_p"][sal_m].reshape(-1, 4), gt_x[sal_m].reshape(-1))
        + F.cross_entropy(out["ny_p"][sal_m].reshape(-1, 4), gt_y[sal_m].reshape(-1))
    ) / 4.0

    # Causal-to-causal non-diagonal edges ONLY
    M = obs_m.shape[1]
    eye = torch.eye(M, dtype=torch.bool, device=obs_m.device).unsqueeze(0)
    e_sal_pair = (sal_m.unsqueeze(2) & sal_m.unsqueeze(1)) & (~eye)
    loss_edge = (
        F.cross_entropy(out["ex_s"][e_sal_pair], gt_e[e_sal_pair], weight=edge_w)
        + F.cross_entropy(out["ey_s"][e_sal_pair], gt_e[e_sal_pair], weight=edge_w)
        + 1.5 * F.cross_entropy(out["e_p"][e_sal_pair], gt_e[e_sal_pair], weight=edge_w)
    ) / 3.5

    return loss_sal + loss_attr + loss_edge


@torch.no_grad()
def evaluate_abstractor_val(
    model: SceneAbstractor,
    val_ds: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    obs_x = val_ds["obs_x"].to(device)
    obs_y = val_ds["obs_y"].to(device)
    rel_x = val_ds["rel_x"].to(device)
    rel_y = val_ds["rel_y"].to(device)
    obs_m = val_ds["obs_mask"].to(device).bool()
    sal_m = val_ds["gt_sal_mask"].to(device).bool()
    gt_x = val_ds["gt_x_full"].to(device)
    gt_y = val_ds["gt_y_full"].to(device)
    gt_e = val_ds["gt_e_full"].to(device)

    out = model.forward_pair(obs_x, obs_y, rel_x, rel_y, obs_m)
    pred_sal = (torch.sigmoid(out["sal_p"]) > 0.5) & obs_m
    tp = int((pred_sal & sal_m).sum().item())
    fp = int((pred_sal & (~sal_m) & obs_m).sum().item())
    fn = int(((~pred_sal) & sal_m).sum().item())
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

    ax = float((out["nx_p"].argmax(-1)[sal_m] == gt_x[sal_m]).float().mean().item())
    ay = float((out["ny_p"].argmax(-1)[sal_m] == gt_y[sal_m]).float().mean().item())
    attr_acc = 0.5 * (ax + ay)

    M = obs_m.shape[1]
    eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)
    ep_m = (sal_m.unsqueeze(2) & sal_m.unsqueeze(1)) & (~eye)
    edge_acc = float((out["e_p"].argmax(-1)[ep_m] == gt_e[ep_m]).float().mean().item())
    return {"clutter_f1": f1, "attr_acc": attr_acc, "edge_acc": edge_acc}


def train_seed(seed: int, epochs: int = 25, batch_size: int = 64) -> dict[str, float]:
    _set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tr_ds = torch.load("data_graph/phase10/scene_train.pt", weights_only=True)
    val_ds = torch.load("data_graph/phase10/scene_val.pt", weights_only=True)
    physics = SensorPhysics(seed=10001)
    rng = np.random.default_rng(seed + 10200)

    tr_x = tr_ds["x"].numpy()
    tr_y = tr_ds["y"].numpy()
    tr_e = tr_ds["e"].numpy()
    tr_m = tr_ds["m"].numpy()
    N_tr = tr_x.shape[0]

    model = SceneAbstractor(d_obj=D_OBJ, d_rel=D_REL, d_model=128, edge_dim=32, n_heads=4, n_layers=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps_per_ep = max(1, N_tr // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-5)
    edge_w = torch.tensor([1.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float32, device=dev)

    out_dir = Path(f"runs/p10_abstractor_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_metrics = {}
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(N_tr)
        tot_loss = 0.0
        n_b = 0
        for st in range(0, N_tr, batch_size):
            idxs = perm[st : st + batch_size]
            if len(idxs) < 8:
                continue
            b_cpu = _render_batch_np(physics, rng, tr_x[idxs], tr_y[idxs], tr_e[idxs], tr_m[idxs])
            batch = {k: v.to(dev) for k, v in b_cpu.items()}
            out = model.forward_pair(batch["obs_x"], batch["obs_y"], batch["rel_x"], batch["rel_y"], batch["obs_mask"])
            loss = _compute_loss(out, batch, edge_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
            n_b += 1

        val_m = evaluate_abstractor_val(model, val_ds, dev)
        sc = (val_m["clutter_f1"] + val_m["attr_acc"] + val_m["edge_acc"]) / 3.0
        if sc > best_score:
            best_score = sc
            best_metrics = val_m
            torch.save({"model_state": model.state_dict(), "val": val_m, "seed": seed}, out_dir / "best.pt")
        if ep in (1, 10, 20, 30, epochs):
            print(
                f"[p10_abs s{seed}] ep={ep:02d}/{epochs} loss={tot_loss / max(1, n_b):.4f} "
                f"val_f1={val_m['clutter_f1']:.4f} attr={val_m['attr_acc']:.4f} edge={val_m['edge_acc']:.4f}"
            )

    vram_gb = (torch.cuda.max_memory_allocated() / 1024**3) if dev.type == "cuda" else 0.0
    print(f"[p10_abs s{seed}] DONE in {time.time() - t0:.1f}s | best={best_metrics} | Peak VRAM={vram_gb:.3f}GB")
    return {**best_metrics, "peak_vram_gb": vram_gb}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    for s in args.seeds:
        train_seed(s, epochs=args.epochs)


if __name__ == "__main__":
    main()
