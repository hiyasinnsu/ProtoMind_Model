"""Phase 7 (Task 7-3) tests: zero-rule_id AlgoPlannerNet & AlgorithmicReasoner integration."""

from __future__ import annotations

from pathlib import Path
import torch
import pytest

from config import ModelConfigV2
from models.algo_planner import AlgoPlannerNet, AlgorithmicReasoner
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2


def test_planner_net_shapes_and_param_budget() -> None:
    net = AlgoPlannerNet(d_model=128, n_heads=4, d_ff=256, n_layers=2, edge_rank=32)
    n_p = sum(p.numel() for p in net.parameters())
    assert 300_000 <= n_p <= 1_200_000, f"Unexpected param count {n_p}"

    sx = torch.randint(0, 4, (2, 8, 8, 4))
    sy = torch.randint(0, 4, (2, 8, 8, 4))
    se = torch.randint(0, 5, (2, 8, 8, 8))
    sm = torch.ones((2, 8, 8), dtype=torch.bool)
    ep = net.encode_episode(sx, sy, se, sm)
    assert ep["mode_logits"].shape == (2, 3)
    assert ep["guard_quant_logits"].shape == (2, 5)
    assert ep["guard_zc_pred"].shape == (2, 64)

    pl = net.encode_plan_pair(sx[:, 0], sy[:, 0], se[:, 0], sm[:, 0])
    assert pl["plan_z_pred"].shape == (2, 128)
    assert pl["plan_dist_pred"].shape == (2,)


def test_reasoner_smoke_on_trained_seed42() -> None:
    p7_ck = Path("runs/p7_planner_s42/best.pt")
    if not p7_ck.exists():
        pytest.skip("runs/p7_planner_s42/best.pt not trained yet")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device)
    pm.load_state_dict(ck2["model_state"])
    pm.eval()

    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    ck7 = torch.load(p7_ck, map_location="cpu", weights_only=False)
    net = AlgoPlannerNet().to(device)
    net.load_state_dict(ck7["model_state"])
    net.eval()

    reasoner = AlgorithmicReasoner(pm, ck5["proc_c_bank"], ck5["proc_a_bank"], planner_net=net)
    tau = float(ck7.get("tau_contra", 0.25))

    # Branch ID smoke (24 eps)
    b_id = torch.load("data_graph/phase7/branch_test_id.pt", weights_only=True)
    res_b = reasoner.induce_if_branch(
        b_id["support_x"][:24], b_id["support_y"][:24], b_id["support_edges"][:24], b_id["support_mask"][:24],
        b_id["query_x"][:24], b_id["query_edges"][:24], b_id["query_mask"][:24], tau_contra=tau,
    )
    acc_b = float(graph_exact_accuracy(
        res_b["pred_qy"].reshape(-1, 8, 4),
        b_id["query_y"][:24].to(device).reshape(-1, 8, 4),
        b_id["query_mask"][:24].to(device).reshape(-1, 8),
    ).mean().item())
    assert acc_b >= 0.80, f"branch_id smoke acc={acc_b:.3f}"

    # Loop extrap OOD smoke (24 eps, 5..8 iter on N=10)
    l_ex = torch.load("data_graph/phase7/loop_extrap_ood.pt", weights_only=True)
    res_l = reasoner.induce_while_loop(
        l_ex["support_x"][:24], l_ex["support_y"][:24], l_ex["support_edges"][:24], l_ex["support_mask"][:24],
        l_ex["query_x"][:24], l_ex["query_edges"][:24], l_ex["query_mask"][:24], max_exec_iter=10, tau_contra=tau,
    )
    acc_l = float(graph_exact_accuracy(
        res_l["pred_qy"].reshape(-1, 10, 4),
        l_ex["query_y"][:24].to(device).reshape(-1, 10, 4),
        l_ex["query_mask"][:24].to(device).reshape(-1, 10),
    ).mean().item())
    assert acc_l >= 0.70, f"loop_extrap_ood smoke acc={acc_l:.3f}"

    # Contra rejection smoke
    cs = torch.load("data_graph/phase7/algo_contra_sup.pt", weights_only=True)
    rc_b = reasoner.induce_if_branch(
        cs["support_x"][:20], cs["support_y"][:20], cs["support_edges"][:20], cs["support_mask"][:20],
        cs["query_x"][:20], cs["query_edges"][:20], cs["query_mask"][:20], tau_contra=tau,
    )
    assert float(rc_b["is_contra"].float().mean().item()) >= 0.85
