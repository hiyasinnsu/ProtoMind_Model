"""Phase 8 (Task 8-3) tests: `InquiryValueNet`, `ActiveExperimentSynthesizer`, & `ActiveInquiryAgent`."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from config import ModelConfigV2
from env_graph.inquiry_world import extract_ep_meta, oracle_eval_board
from models.active_inquiry import ActiveInquiryAgent, InquiryValueNet
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine


def test_inquiry_value_net_shapes_and_budget() -> None:
    net = InquiryValueNet(d_model=128, n_heads=4, d_ff=256, n_layers=2, edge_rank=32)
    n_p = sum(p.numel() for p in net.parameters())
    assert 300_000 <= n_p <= 1_200_000, f"Unexpected param count {n_p}"

    sx = torch.randint(0, 4, (2, 3, 8, 4))
    sy = torch.randint(0, 4, (2, 3, 8, 4))
    se = torch.randint(0, 5, (2, 3, 8, 8))
    sm = torch.ones((2, 3, 8), dtype=torch.bool)
    ep = net.encode_episode(sx, sy, se, sm)
    assert ep["ep_h"].shape == (2, 128) and ep["epistemic_logits"].shape == (2, 3)

    cx = torch.randint(0, 4, (6, 8, 4))
    ce = torch.randint(0, 5, (6, 8, 8))
    cm = torch.ones((6, 8), dtype=torch.bool)
    sc = net.score_probes(ep["ep_h"], cx, ce, cm)
    assert sc.shape == (2, 6) and torch.all(sc >= 0.0)


def test_active_inquiry_agent_smoke_s42() -> None:
    ck_p = Path("runs/p8_inquiry_s42/best.pt")
    if not ck_p.exists():
        pytest.skip("runs/p8_inquiry_s42/best.pt not trained yet")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(dev).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck8 = torch.load(ck_p, map_location="cpu", weights_only=False)
    vnet = InquiryValueNet().to(dev).eval()
    vnet.load_state_dict(ck8["model_state"])
    tau = float(ck8.get("tau_contra", 0.25))
    agent = ActiveInquiryAgent(vs, value_net=vnet, seed=42)

    # 8A smoke (24 eps): Passive vs EIG Synthesis (B=2)
    ac = torch.load("data_graph/phase8/ambig_ac_test.pt", weights_only=True)
    pas_hits, eig_hits = 0, 0
    for i in range(24):
        meta = extract_ep_meta(ac, i)
        rp = agent.solve_episode(
            ac["support_x"][i], ac["support_y"][i], ac["support_edges"][i], ac["support_mask"][i],
            ac["query_x"][i], ac["query_edges"][i], ac["query_mask"][i],
            oracle_fn=None, mode="ac", strategy="passive", tau_contra=tau,
        )
        re = agent.solve_episode(
            ac["support_x"][i], ac["support_y"][i], ac["support_edges"][i], ac["support_mask"][i],
            ac["query_x"][i], ac["query_edges"][i], ac["query_mask"][i],
            oracle_fn=lambda x, e, m, _m=meta: oracle_eval_board(_m, x, e, m),
            mode="ac", budget=2, strategy="eig_synth", tau_contra=tau,
        )
        qm = ac["query_mask"][i].to(dev)
        qy = ac["query_y"][i].to(dev)
        pas_hits += int((graph_exact_accuracy(rp["pred_qy"], qy, qm) > 0.999).sum().item())
        eig_hits += int((graph_exact_accuracy(re["pred_qy"], qy, qm) > 0.999).sum().item())
    assert (eig_hits / 96.0) >= 0.85 and (eig_hits - pas_hits) / 96.0 >= 0.30

    # 8C smoke: Certain asks 0, Contra rejects without asking
    ca = torch.load("data_graph/phase8/certain_ac_test.pt", weights_only=True)
    xa = torch.load("data_graph/phase8/contra_ac_test.pt", weights_only=True)
    stops = 0
    for i in range(15):
        r_c = agent.solve_episode(
            ca["support_x"][i], ca["support_y"][i], ca["support_edges"][i], ca["support_mask"][i],
            ca["query_x"][i], ca["query_edges"][i], ca["query_mask"][i],
            oracle_fn=lambda x, e, m: x, mode="ac", budget=2, strategy="eig_synth", tau_contra=tau,
        )
        stops += int(r_c["n_asked"] == 0 and r_c["status"] == "CERTAIN")
    assert stops >= 13

    rej = 0
    for i in range(15):
        r_x = agent.solve_episode(
            xa["support_x"][i], xa["support_y"][i], xa["support_edges"][i], xa["support_mask"][i],
            xa["query_x"][i], xa["query_edges"][i], xa["query_mask"][i],
            oracle_fn=lambda x, e, m: x, mode="ac", budget=2, strategy="eig_synth", tau_contra=tau,
        )
        rej += int(r_x["is_contra"] and r_x["n_asked"] == 0)
    assert rej >= 14
