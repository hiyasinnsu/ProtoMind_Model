"""Phase 10 Tests (Task 10-2): SceneAbstractor permutation equivariance & Top-Down Predictive Coding."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ModelConfigV2
from env_graph.perception_world import M_MAX_SLOTS
from models.protomind_v2 import ProtoMindV2
from models.scene_abstractor import (
    SceneAbstractor,
    induce_and_predict_raw_episode,
    score_raw_prediction_exact,
)
from models.version_space import VersionSpaceEngine


def test_scene_abstractor_permutation_equivariance() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SceneAbstractor().to(dev).eval()
    obs_x = torch.randn(2, M_MAX_SLOTS, 32, device=dev)
    obs_y = torch.randn(2, M_MAX_SLOTS, 32, device=dev)
    rel_x = torch.randn(2, M_MAX_SLOTS, M_MAX_SLOTS, 12, device=dev)
    rel_y = torch.randn(2, M_MAX_SLOTS, M_MAX_SLOTS, 12, device=dev)
    mask = torch.zeros(2, M_MAX_SLOTS, dtype=torch.bool, device=dev)
    mask[:, :11] = True

    perm = torch.cat([torch.randperm(11), torch.arange(11, M_MAX_SLOTS)]).to(dev)
    out1 = model.forward_pair(obs_x, obs_y, rel_x, rel_y, mask)
    out2 = model.forward_pair(
        obs_x[:, perm],
        obs_y[:, perm],
        rel_x[:, perm][:, :, perm],
        rel_y[:, perm][:, :, perm],
        mask[:, perm],
    )
    assert torch.allclose(out1["nx_p"][:, perm], out2["nx_p"], atol=1e-4)
    assert torch.allclose(out1["sal_p"][:, perm], out2["sal_p"], atol=1e-4)
    assert torch.allclose(out1["e_p"][:, perm][:, :, perm], out2["e_p"], atol=1e-4)


def test_raw_id_topdown_and_contradiction_guard_s42() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(dev).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck10 = torch.load("runs/p10_abstractor_s42/best.pt", map_location="cpu", weights_only=False)
    abs_net = SceneAbstractor().to(dev).eval()
    abs_net.load_state_dict(ck10["model_state"])

    id_ds = torch.load("data_graph/phase10/id_scene_test.pt", weights_only=True)
    occ_ds = torch.load("data_graph/phase10/heavy_occlusion_test.pt", weights_only=True)
    ctr_ds = torch.load("data_graph/phase10/raw_contra_test.pt", weights_only=True)

    # Mini slice exact check on ID scenes (20 eps)
    hits, tot = 0, 0
    for b in range(20):
        r = induce_and_predict_raw_episode(
            abs_net, vs,
            id_ds["s_obs_x"][b], id_ds["s_obs_y"][b], id_ds["s_rel_x"][b], id_ds["s_rel_y"][b], id_ds["s_obs_mask"][b],
            id_ds["q_obs_x"][b], id_ds["q_rel_x"][b], id_ds["q_obs_mask"][b],
            use_topdown=True,
        )
        for q in range(4):
            hits += int(score_raw_prediction_exact(r["pred_qy"][q], r["q_sels"][q], id_ds["q_gt_y_full"][b, q], id_ds["q_gt_sal_mask"][b, q]))
            tot += 1
    assert hits / tot >= 0.80, f"ID raw mini-slice exact={hits/tot:.3f} < 0.80"

    # Top-Down beats Bottom-Up under heavy occlusion (25 eps)
    td_h, bu_h, o_tot = 0, 0, 0
    for b in range(25):
        r_td = induce_and_predict_raw_episode(
            abs_net, vs,
            occ_ds["s_obs_x"][b], occ_ds["s_obs_y"][b], occ_ds["s_rel_x"][b], occ_ds["s_rel_y"][b], occ_ds["s_obs_mask"][b],
            occ_ds["q_obs_x"][b], occ_ds["q_rel_x"][b], occ_ds["q_obs_mask"][b],
            use_topdown=True,
        )
        r_bu = induce_and_predict_raw_episode(
            abs_net, vs,
            occ_ds["s_obs_x"][b], occ_ds["s_obs_y"][b], occ_ds["s_rel_x"][b], occ_ds["s_rel_y"][b], occ_ds["s_obs_mask"][b],
            occ_ds["q_obs_x"][b], occ_ds["q_rel_x"][b], occ_ds["q_obs_mask"][b],
            use_topdown=False,
        )
        for q in range(4):
            td_h += int(score_raw_prediction_exact(r_td["pred_qy"][q], r_td["q_sels"][q], occ_ds["q_gt_y_full"][b, q], occ_ds["q_gt_sal_mask"][b, q]))
            bu_h += int(score_raw_prediction_exact(r_bu["pred_qy"][q], r_bu["q_sels"][q], occ_ds["q_gt_y_full"][b, q], occ_ds["q_gt_sal_mask"][b, q]))
            o_tot += 1
    assert td_h >= bu_h, f"Top-Down ({td_h}) did not beat/match Bottom-Up ({bu_h})"

    # Rule contradiction rejection check (first 15 ep_type==0 episodes)
    rej = 0
    for b in range(15):
        r_c = induce_and_predict_raw_episode(
            abs_net, vs,
            ctr_ds["s_obs_x"][b], ctr_ds["s_obs_y"][b], ctr_ds["s_rel_x"][b], ctr_ds["s_rel_y"][b], ctr_ds["s_obs_mask"][b],
            ctr_ds["q_obs_x"][b], ctr_ds["q_rel_x"][b], ctr_ds["q_obs_mask"][b],
            use_topdown=True,
        )
        rej += int(r_c["status"] == "CONTRADICTORY")
    assert rej / 15 >= 0.80, f"Contra reject={rej}/15 < 0.80"
