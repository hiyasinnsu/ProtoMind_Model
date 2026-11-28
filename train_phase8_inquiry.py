"""Phase 8 (Task 8-3): Train `InquiryValueNet` & calibrate `tau_contra` across 3 seeds (`42, 43, 44`).

Run:
  python -X utf8 train_phase8_inquiry.py --seeds 42 43 44 --epochs 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from config import ModelConfigV2
from models.active_inquiry import ActiveExperimentSynthesizer, InquiryValueNet
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine
from train import atomic_save_checkpoint, set_seed


def _load_vs(seed: int, device: torch.device) -> VersionSpaceEngine:
    ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    for p in pm.parameters():
        p.requires_grad_(False)
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    return VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])


@torch.no_grad()
def _build_eig_supervision(
    vs: VersionSpaceEngine,
    ac_ds: dict[str, torch.Tensor],
    br_ds: dict[str, torch.Tensor],
    n_ac: int = 120,
    n_br: int = 100,
    seed: int = 8300,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
    """Compute exact Version Space EIG targets across diverse seed candidate boards."""
    synth = ActiveExperimentSynthesizer(vs, value_net=None, seed=seed)
    pool_x, pool_e, pool_m, _ = synth._build_seed_pool()  # (36, N, 4)
    # Use a balanced 12-board subset (random + isolated + uniform) as EIG scoring targets
    idx_sub = torch.tensor([0, 1, 2, 10, 11, 14, 18, 19, 22, 26, 28, 30], device=vs.dev)
    cx, ce, cm = pool_x[idx_sub], pool_e[idx_sub], pool_m[idx_sub]

    def _collect(ds: dict[str, torch.Tensor], mode: str, count: int) -> tuple[dict[str, torch.Tensor], list[float]]:
        sx_l, sy_l, se_l, sm_l, eig_l = [], [], [], [], []
        errs: list[float] = []
        for i in range(min(count, len(ds["support_x"]))):
            if mode == "ac":
                hyps, _, err = vs.build_atomic_compound_vs(
                    ds["support_x"][i], ds["support_y"][i], ds["support_edges"][i], ds["support_mask"][i], tau_contra=10.0
                )
            else:
                hyps, _, err = vs.build_branch_vs(
                    ds["support_x"][i], ds["support_y"][i], ds["support_edges"][i], ds["support_mask"][i], tau_contra=10.0
                )
            if err < 5.0:
                errs.append(err)
            eigs, _ = vs.compute_eig(hyps, cx, ce, cm)
            sx_l.append(ds["support_x"][i])
            sy_l.append(ds["support_y"][i])
            se_l.append(ds["support_edges"][i])
            sm_l.append(ds["support_mask"][i])
            eig_l.append(eigs.detach().cpu())
        return {
            "sx": torch.stack(sx_l),
            "sy": torch.stack(sy_l),
            "se": torch.stack(se_l),
            "sm": torch.stack(sm_l),
            "eig": torch.stack(eig_l),
            "cx": cx.cpu(),
            "ce": ce.cpu(),
            "cm": cm.cpu(),
        }, errs

    ac_pack, errs_a = _collect(ac_ds, "ac", n_ac)
    br_pack, errs_b = _collect(br_ds, "branch", n_br)
    all_e = errs_a + errs_b
    tau = float(min(max(np.percentile(all_e, 99) + 0.06, 0.18), 0.42)) if all_e else 0.25
    return ac_pack, br_pack, tau


def train_seed(
    seed: int,
    epochs: int = 12,
    lr: float = 1e-3,
    data_dir: Path = Path("data_graph/phase8"),
    out_root: Path = Path("runs"),
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    vs = _load_vs(seed, device)
    ac_tr = torch.load(data_dir / "ambig_ac_train.pt", weights_only=True)
    br_tr = torch.load(data_dir / "ambig_br_train.pt", weights_only=True)
    ca_tr = torch.load(data_dir / "certain_ac_train.pt", weights_only=True)
    cb_tr = torch.load(data_dir / "certain_br_train.pt", weights_only=True)
    xa_tr = torch.load(data_dir / "contra_ac_train.pt", weights_only=True)
    xb_tr = torch.load(data_dir / "contra_br_train.pt", weights_only=True)

    ac_val = torch.load(data_dir / "ambig_ac_val.pt", weights_only=True)
    br_val = torch.load(data_dir / "ambig_br_val.pt", weights_only=True)

    ac_eig_tr, br_eig_tr, tau_init = _build_eig_supervision(vs, ac_tr, br_tr, n_ac=140, n_br=120, seed=seed + 8300)
    ac_eig_va, br_eig_va, tau_val = _build_eig_supervision(vs, ac_val, br_val, n_ac=60, n_br=50, seed=seed + 9300)
    tau_contra = float(max(tau_init, tau_val))

    net = InquiryValueNet(d_model=128, n_heads=4, d_ff=256, n_layers=2, edge_rank=32).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    out_dir = out_root / f"p8_inquiry_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 8400)
    best_val = 1e9
    best_metrics: dict[str, float] = {}

    cx_tr = ac_eig_tr["cx"].to(device)
    ce_tr = ac_eig_tr["ce"].to(device)
    cm_tr = ac_eig_tr["cm"].to(device)

    for ep in range(1, epochs + 1):
        net.train()
        tot_loss = 0.0
        steps = 25
        for _ in range(steps):
            # 1) EIG regression on ambiguous batches (16 ac + 16 br)
            ia = torch.from_numpy(rng.integers(0, len(ac_eig_tr["sx"]), size=16)).long()
            ib = torch.from_numpy(rng.integers(0, len(br_eig_tr["sx"]), size=16)).long()
            ep_a = net.encode_episode(
                ac_eig_tr["sx"][ia].to(device), ac_eig_tr["sy"][ia].to(device),
                ac_eig_tr["se"][ia].to(device), ac_eig_tr["sm"][ia].to(device),
            )
            ep_b = net.encode_episode(
                br_eig_tr["sx"][ib].to(device), br_eig_tr["sy"][ib].to(device),
                br_eig_tr["se"][ib].to(device), br_eig_tr["sm"][ib].to(device),
            )
            pred_eig_a = net.score_probes(ep_a["ep_h"], cx_tr, ce_tr, cm_tr)
            pred_eig_b = net.score_probes(ep_b["ep_h"], cx_tr, ce_tr, cm_tr)
            loss_eig = F.smooth_l1_loss(pred_eig_a, ac_eig_tr["eig"][ia].to(device)) + F.smooth_l1_loss(
                pred_eig_b, br_eig_tr["eig"][ib].to(device)
            )

            # 2) Epistemic status classification across CERTAIN (0), AMBIGUOUS (1), CONTRADICTORY (2)
            ica = torch.from_numpy(rng.integers(0, len(ca_tr["support_x"]), size=12)).long()
            icb = torch.from_numpy(rng.integers(0, len(cb_tr["support_x"]), size=12)).long()
            ixa = torch.from_numpy(rng.integers(0, len(xa_tr["support_x"]), size=12)).long()
            ixb = torch.from_numpy(rng.integers(0, len(xb_tr["support_x"]), size=12)).long()

            ep_ca = net.encode_episode(ca_tr["support_x"][ica].to(device), ca_tr["support_y"][ica].to(device), ca_tr["support_edges"][ica].to(device), ca_tr["support_mask"][ica].to(device))
            ep_cb = net.encode_episode(cb_tr["support_x"][icb].to(device), cb_tr["support_y"][icb].to(device), cb_tr["support_edges"][icb].to(device), cb_tr["support_mask"][icb].to(device))
            ep_xa = net.encode_episode(xa_tr["support_x"][ixa].to(device), xa_tr["support_y"][ixa].to(device), xa_tr["support_edges"][ixa].to(device), xa_tr["support_mask"][ixa].to(device))
            ep_xb = net.encode_episode(xb_tr["support_x"][ixb].to(device), xb_tr["support_y"][ixb].to(device), xb_tr["support_edges"][ixb].to(device), xb_tr["support_mask"][ixb].to(device))

            logits_ep = torch.cat([
                ep_a["epistemic_logits"], ep_b["epistemic_logits"],
                ep_ca["epistemic_logits"], ep_cb["epistemic_logits"],
                ep_xa["epistemic_logits"], ep_xb["epistemic_logits"],
            ], dim=0)
            targets_ep = torch.cat([
                torch.ones((32,), dtype=torch.long, device=device),
                torch.zeros((24,), dtype=torch.long, device=device),
                torch.full((24,), 2, dtype=torch.long, device=device),
            ], dim=0)
            loss = loss_eig + 0.6 * F.cross_entropy(logits_ep, targets_ep)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()

        if ep % 3 == 0 or ep == epochs:
            net.eval()
            with torch.no_grad():
                va_a = net.encode_episode(ac_eig_va["sx"].to(device), ac_eig_va["sy"].to(device), ac_eig_va["se"].to(device), ac_eig_va["sm"].to(device))
                va_b = net.encode_episode(br_eig_va["sx"].to(device), br_eig_va["sy"].to(device), br_eig_va["se"].to(device), br_eig_va["sm"].to(device))
                mae_a = float((net.score_probes(va_a["ep_h"], cx_tr, ce_tr, cm_tr) - ac_eig_va["eig"].to(device)).abs().mean().item())
                mae_b = float((net.score_probes(va_b["ep_h"], cx_tr, ce_tr, cm_tr) - br_eig_va["eig"].to(device)).abs().mean().item())
                val_mae = 0.5 * (mae_a + mae_b)
                ep_acc = float(
                    torch.cat([
                        va_a["epistemic_logits"].argmax(-1) == 1,
                        va_b["epistemic_logits"].argmax(-1) == 1,
                    ]).float().mean().item()
                )
            print(f"[p8_inquiry s{seed}] ep={ep:02d}/{epochs} loss={tot_loss/steps:.4f} val_eig_mae={val_mae:.4f} val_ambig_acc={ep_acc:.3f}", flush=True)
            if val_mae < best_val:
                best_val = val_mae
                best_metrics = {"val_eig_mae": val_mae, "val_ambig_acc": ep_acc}
                atomic_save_checkpoint(
                    {
                        "seed": seed,
                        "epoch": ep,
                        "n_params": n_params,
                        "tau_contra": tau_contra,
                        "model_state": net.state_dict(),
                        "val_metrics": best_metrics,
                    },
                    out_dir / "best.pt",
                )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    summary = {
        "seed": seed,
        "n_params": n_params,
        "tau_contra": round(tau_contra, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "val_metrics": best_metrics,
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[p8_inquiry s{seed}] DONE tau_contra={tau_contra:.3f} vram={peak_vram_gb:.3f}GB time={summary['elapsed_s']}s", flush=True)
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
