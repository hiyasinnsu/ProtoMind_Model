"""Phase 9 (Task 9-2): Train `MemoryCoordEncoder` across 3 seeds (`42, 43, 44`).

Run:
  python -X utf8 train_phase9_memory.py --seeds 42 43 44 --epochs 35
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
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine
from train import atomic_save_checkpoint, set_seed


def _supcon_loss(feats: torch.Tensor, labels: torch.Tensor, temp: float = 0.10) -> torch.Tensor:
    """Supervised contrastive loss over L2-normalized features `(B, D)` and int labels `(B,)`."""
    B = feats.shape[0]
    sim = (feats @ feats.T) / temp
    eye = torch.eye(B, dtype=torch.bool, device=feats.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    valid = same.any(dim=1)
    if not valid.any():
        return feats.sum() * 0.0
    sim_m = sim.masked_fill(eye, -1e9)
    log_prob = sim_m - torch.logsumexp(sim_m, dim=-1, keepdim=True)
    pos_cnt = same.float().sum(dim=-1).clamp(min=1.0)
    loss_i = -(same.float() * log_prob).sum(dim=-1) / pos_cnt
    return loss_i[valid].mean()


@torch.no_grad()
def _subspace_sep(feats: torch.Tensor, labels: torch.Tensor) -> float:
    B = feats.shape[0]
    sim = feats @ feats.T
    eye = torch.eye(B, dtype=torch.bool, device=feats.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    diff = (labels.unsqueeze(0) != labels.unsqueeze(1)) & (~eye)
    if not same.any() or not diff.any():
        return 0.0
    return float(sim[same].mean().item() - sim[diff].mean().item())


def train_seed(seed: int, epochs: int = 35, lr: float = 1e-3, bs: int = 128) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    tr = torch.load("data_graph/phase9/coord_train.pt", weights_only=True)
    va = torch.load("data_graph/phase9/coord_val.pt", weights_only=True)

    model = MemoryCoordEncoder(d_model=128, d_sub=32, n_heads=4, d_ff=256, n_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N_tr = tr["support_x"].shape[0]
    non_atom = torch.nonzero(tr["mem_kind"] > 0, as_tuple=False).reshape(-1)
    tr_pool = torch.cat([torch.arange(N_tr), non_atom], dim=0)
    best_score = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_pool[torch.randperm(tr_pool.shape[0])]
        tot_loss, n_b = 0.0, 0
        for s in range(0, perm.shape[0], bs):
            idx = perm[s : s + bs]
            sx, sy, se, sm = tr["support_x"][idx].to(device), tr["support_y"][idx].to(device), tr["support_edges"][idx].to(device), tr["support_mask"][idx].to(device)
            qx, qy, qe, qm = tr["query_x"][idx].to(device), tr["query_y"][idx].to(device), tr["query_edges"][idx].to(device), tr["query_mask"][idx].to(device)

            # Two K=4 views matching canonical/test cardinality
            v1 = model(sx, sy, se, sm)
            v2 = model(
                torch.cat([sx[:, :2], qx], dim=1),
                torch.cat([sy[:, :2], qy], dim=1),
                torch.cat([se[:, :2], qe], dim=1),
                torch.cat([sm[:, :2], qm], dim=1),
            )

            uid = tr["rule_uid"][idx].to(device)
            cf = tr["cond_fam"][idx].to(device)
            af = tr["act_fam"][idx].to(device)
            mk = tr["mem_kind"][idx].to(device)

            c_cat = torch.cat([v1["coord"], v2["coord"]], dim=0)
            p_cat = torch.cat([v1["e_pre"], v2["e_pre"]], dim=0)
            d_cat = torch.cat([v1["e_delta"], v2["e_delta"]], dim=0)
            s_cat = torch.cat([v1["e_struct"], v2["e_struct"]], dim=0)

            l_uid = _supcon_loss(c_cat, torch.cat([uid, uid]), temp=0.08)
            l_pre = _supcon_loss(p_cat, torch.cat([cf, cf]), temp=0.10)
            l_del = _supcon_loss(d_cat, torch.cat([af, af]), temp=0.10)
            l_str = _supcon_loss(s_cat, torch.cat([mk, mk]), temp=0.12)
            # Consistency across views
            l_cons = (1.0 - (v1["coord"] * v2["coord"]).sum(dim=-1)).mean()
            loss = 0.6 * l_uid + 1.4 * l_pre + 1.4 * l_del + 0.8 * l_str + 0.25 * l_cons

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(va["support_x"].to(device), va["support_y"].to(device), va["support_edges"].to(device), va["support_mask"].to(device))
            sep_pre = _subspace_sep(vo["e_pre"], va["cond_fam"].to(device))
            sep_del = _subspace_sep(vo["e_delta"], va["act_fam"].to(device))
            sep_uid = _subspace_sep(vo["coord"], va["rule_uid"].to(device))
            val_sc = sep_pre + sep_del + sep_uid
        if val_sc > best_score:
            best_score = val_sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 7 == 0 or ep == epochs:
            print(
                f"[p9_mem s{seed}] ep={ep:02d}/{epochs} loss={tot_loss / max(1, n_b):.4f} "
                f"sep_pre={sep_pre:.3f} sep_delta={sep_del:.3f} sep_uid={sep_uid:.3f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Calibrate `tau_verify` on `coord_val` using a freshly built base memory space (zero `rule_id`!)
    ck2 = torch.load(f"runs/p2_full_protomind_sess_g15_s{seed}/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])
    mem = AssociativeMemorySpace(vs, model)

    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()

    val_errs: list[float] = []
    for i in range(min(80, va["support_x"].shape[0])):
        r = mem.retrieve_and_verify_single(
            va["support_x"][i], va["support_y"][i], va["support_edges"][i], va["support_mask"][i],
            va["query_x"][i], va["query_edges"][i], va["query_mask"][i],
            top_k=10, tau_verify=10.0,
        )
        if r["best_mm"] <= 1 and r["best_err"] < 1.0:
            val_errs.append(float(r["best_err"]))
    tau_verify = float(min(max(np.percentile(val_errs, 98) + 0.06, 0.16), 0.28)) if val_errs else 0.22

    run_dir = Path(f"runs/p9_memory_s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_checkpoint(
        {
            "model_state": best_state,
            "tau_verify": tau_verify,
            "best_val_score": best_score,
            "seed": seed,
        },
        run_dir / "best.pt",
    )
    vram = float(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    print(f"[p9_mem s{seed}] DONE tau_verify={tau_verify:.3f} best_score={best_score:.3f} vram={vram:.3f}GB time={time.time() - t0:.1f}s")
    return {"seed": seed, "tau_verify": tau_verify, "best_val_score": best_score, "vram_gb": vram}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args()
    res = [train_seed(s, epochs=args.epochs) for s in args.seeds]
    with open("runs/p9_memory_train.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
