"""Audit Recommendation #5: Phase 7 `AlgoPlannerNet` Removal Ablation (ON vs OFF across seeds 42, 43, 44).

Usage (from PROTO_MIND root):
  python -X utf8 -u analysis/audit_p7_planner_ablation.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ModelConfigV2
from evaluate_phase7_algo import _discover_p6_macros, _load_pm, _load_wm
from models.abstraction_reasoner import _WPCallCounter
from models.algo_planner import AlgoPlannerNet, AlgorithmicReasoner
from models.graph_common import graph_exact_accuracy
from train import set_seed

SEEDS = (42, 43, 44)


@torch.no_grad()
def _eval_reasoner(
    reasoner: AlgorithmicReasoner,
    pm,
    datasets: dict[str, dict[str, torch.Tensor]],
    tau_contra: float,
    dev: torch.device,
) -> dict[str, float]:
    def _run_branch(ds: dict[str, torch.Tensor]) -> float:
        N_ep, Q, N_q, _ = ds["query_x"].shape
        hits = 0
        for s in range(0, N_ep, 32):
            s1 = min(N_ep, s + 32)
            res = reasoner.induce_if_branch(
                ds["support_x"][s:s1], ds["support_y"][s:s1], ds["support_edges"][s:s1], ds["support_mask"][s:s1],
                ds["query_x"][s:s1], ds["query_edges"][s:s1], ds["query_mask"][s:s1],
                tau_contra=tau_contra,
            )
            acc_q = graph_exact_accuracy(
                res["pred_qy"].reshape(-1, N_q, 4),
                ds["query_y"][s:s1].to(dev).reshape(-1, N_q, 4),
                ds["query_mask"][s:s1].to(dev).reshape(-1, N_q),
            )
            hits += int((acc_q > 0.999).sum().item())
        return hits / float(N_ep * Q)

    def _run_loop(ds: dict[str, torch.Tensor]) -> float:
        N_ep, Q, N_q, _ = ds["query_x"].shape
        hits = 0
        for s in range(0, N_ep, 24):
            s1 = min(N_ep, s + 24)
            res = reasoner.induce_while_loop(
                ds["support_x"][s:s1], ds["support_y"][s:s1], ds["support_edges"][s:s1], ds["support_mask"][s:s1],
                ds["query_x"][s:s1], ds["query_edges"][s:s1], ds["query_mask"][s:s1],
                tau_contra=tau_contra, max_exec_iter=10,
            )
            acc_q = graph_exact_accuracy(
                res["pred_qy"].reshape(-1, N_q, 4),
                ds["query_y"][s:s1].to(dev).reshape(-1, N_q, 4),
                ds["query_mask"][s:s1].to(dev).reshape(-1, N_q),
            )
            hits += int((acc_q > 0.999).sum().item())
        return hits / float(N_ep * Q)

    branch_id = _run_branch(datasets["b_id"])
    branch_ood = _run_branch(datasets["b_ood"])
    loop_id = _run_loop(datasets["l_id"])
    loop_extrap = _run_loop(datasets["l_ex"])

    p_68 = datasets["p_68"]
    t_p0 = time.perf_counter()
    with _WPCallCounter(pm.world_predictor) as wp_cnt:
        plan_res = reasoner.plan_to_goal(
            p_68["x_start"], p_68["x_goal"], p_68["edges"], p_68["node_mask"], max_depth=8, beam_width=16
        )
    plan_sec = time.perf_counter() - t_p0
    wp_calls = float(wp_cnt.calls)
    wp_graphs = float(wp_cnt.graphs)
    acc_p = (graph_exact_accuracy(plan_res["pred_y"], p_68["x_goal"].to(dev), p_68["node_mask"].to(dev)) > 0.999).float()
    is_mac = p_68["used_macros"] == 1
    plan_exact = float(acc_p.mean().item())
    plan_mac = float(acc_p[is_mac].mean().item())
    plan_gen = float(acc_p[~is_mac].mean().item())

    c_sup = datasets["c_sup"]
    c_pln = datasets["c_pln"]
    rc_br = reasoner.induce_if_branch(
        c_sup["support_x"][:20], c_sup["support_y"][:20], c_sup["support_edges"][:20], c_sup["support_mask"][:20],
        c_sup["query_x"][:20], c_sup["query_edges"][:20], c_sup["query_mask"][:20], tau_contra=tau_contra,
    )
    rc_lp = reasoner.induce_while_loop(
        c_sup["support_x"][20:40], c_sup["support_y"][20:40], c_sup["support_edges"][20:40], c_sup["support_mask"][20:40],
        c_sup["query_x"][20:40], c_sup["query_edges"][20:40], c_sup["query_mask"][20:40], tau_contra=tau_contra,
    )
    rc_pl = reasoner.plan_to_goal(c_pln["x_start"], c_pln["x_goal"], c_pln["edges"], c_pln["node_mask"], max_depth=8, beam_width=16)
    contra_reject = (
        float(rc_br["is_contra"].float().sum().item())
        + float(rc_lp["is_contra"].float().sum().item())
        + float(rc_pl["is_contra"].float().sum().item())
    ) / 60.0

    return {
        "branch_id": branch_id,
        "branch_comp_ood": branch_ood,
        "loop_id": loop_id,
        "loop_extrap_ood": loop_extrap,
        "plan_horizon_6_8": plan_exact,
        "plan_macro_sub": plan_mac,
        "plan_general_sub": plan_gen,
        "plan_wp_calls": wp_calls,
        "plan_wp_graphs": wp_graphs,
        "plan_sec": plan_sec,
        "contra_reject": contra_reject,
    }


def _agg(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "sample_sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path("data_graph/phase7")
    datasets = {
        "b_id": torch.load(data_dir / "branch_test_id.pt", weights_only=True),
        "b_ood": torch.load(data_dir / "branch_comp_ood.pt", weights_only=True),
        "l_id": torch.load(data_dir / "loop_test_id.pt", weights_only=True),
        "l_ex": torch.load(data_dir / "loop_extrap_ood.pt", weights_only=True),
        "p_68": torch.load(data_dir / "plan_horizon_6_8.pt", weights_only=True),
        "c_sup": torch.load(data_dir / "algo_contra_sup.pt", weights_only=True),
        "c_pln": torch.load(data_dir / "algo_contra_plan.pt", weights_only=True),
    }

    per_seed = []
    for seed in SEEDS:
        set_seed(seed)
        pm = _load_pm(seed, dev)
        wm, tau_wm = _load_wm(pm, seed, dev)
        ck5 = torch.load(f"runs/p5_cond_v2_s{seed}/best.pt", map_location="cpu", weights_only=False)
        ck7_p = torch.load(f"runs/p7_planner_s{seed}/best.pt", map_location="cpu", weights_only=False)
        pnet = AlgoPlannerNet().to(dev)
        pnet.load_state_dict(ck7_p["model_state"])
        pnet.eval()
        tau_contra = float(ck7_p.get("tau_contra", 0.25))
        chunk_mem = _discover_p6_macros(wm, tau_wm, pm, dev)

        r_on = AlgorithmicReasoner(pm, ck5["proc_c_bank"], ck5["proc_a_bank"], planner_net=pnet, chunk_mem=chunk_mem)
        r_off = AlgorithmicReasoner(pm, ck5["proc_c_bank"], ck5["proc_a_bank"], planner_net=None, chunk_mem=chunk_mem)
        m_on = _eval_reasoner(r_on, pm, datasets, tau_contra, dev)
        m_off = _eval_reasoner(r_off, pm, datasets, tau_contra, dev)
        per_seed.append({"seed": seed, "planner_on": m_on, "planner_off": m_off})
        print(
            f"[audit_p7_planner s{seed}] branch_id={m_on['branch_id']:.3f}/{m_off['branch_id']:.3f} | "
            f"loop_extrap={m_on['loop_extrap_ood']:.3f}/{m_off['loop_extrap_ood']:.3f} | "
            f"plan={m_on['plan_horizon_6_8']:.3f}/{m_off['plan_horizon_6_8']:.3f} | "
            f"wp_calls={int(m_on['plan_wp_calls'])}/{int(m_off['plan_wp_calls'])} | sec={m_on['plan_sec']:.2f}/{m_off['plan_sec']:.2f}",
            flush=True,
        )

    keys = list(per_seed[0]["planner_on"].keys())
    summary = {
        "seeds": list(SEEDS),
        "sd_note": "sample SD (ddof=1)",
        "planner_on": {k: _agg([r["planner_on"][k] for r in per_seed]) for k in keys},
        "planner_off": {k: _agg([r["planner_off"][k] for r in per_seed]) for k in keys},
        "delta_on_minus_off": {k: _agg([r["planner_on"][k] - r["planner_off"][k] for r in per_seed]) for k in keys},
        "per_seed": per_seed,
        "elapsed_sec": time.time() - t0,
    }
    Path("runs/audit_p7_planner_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved runs/audit_p7_planner_ablation.json", flush=True)


if __name__ == "__main__":
    main()
