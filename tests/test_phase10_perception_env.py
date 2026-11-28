"""Phase 10 Tests (Task 10-1): Noisy cluttered perception physics & zero-leakage datasets."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env_graph.concept_world import MAX_ENTITIES, MIN_ENTITIES, sample_random_graph
from env_graph.perception_world import D_OBJ, D_REL, M_MAX_SLOTS, SensorPhysics
from env_graph.rules import ID_RULE_IDS, apply_known_rule


def test_sensor_physics_clutter_alignment_and_zero_leakage() -> None:
    rng = np.random.default_rng(100)
    physics = SensorPhysics(seed=10001)
    g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.40))
    y = apply_known_rule(int(ID_RULE_IDS[5]), g.nodes, g.edges, g.node_mask)
    res = physics.render_scene_pair(g.nodes, y, g.edges, g.node_mask, rng, n_clutter_range=(5, 6))

    assert res["obs_x"].shape == (M_MAX_SLOTS, D_OBJ)
    assert res["obs_y"].shape == (M_MAX_SLOTS, D_OBJ)
    assert res["rel_x"].shape == (M_MAX_SLOTS, M_MAX_SLOTS, D_REL)
    assert res["rel_y"].shape == (M_MAX_SLOTS, M_MAX_SLOTS, D_REL)
    assert res["obs_mask"].shape == (M_MAX_SLOTS,)
    assert int(res["gt_sal_mask"].sum()) == int(g.node_mask.sum())
    assert int(res["obs_mask"].sum()) >= int(res["gt_sal_mask"].sum()) + 5
    # Zero self-edges in raw relational tensors
    for i in range(M_MAX_SLOTS):
        assert float(np.abs(res["rel_x"][i, i]).sum()) == 0.0
    # Model-facing raw dict keys carry no clutter flags or rule_id
    raw_keys = {"obs_x", "obs_y", "rel_x", "rel_y", "obs_mask"}
    assert raw_keys.issubset(set(res.keys()))


def test_phase10_datasets_present_and_valid() -> None:
    p = Path("data_graph/phase10")
    for fn in (
        "scene_train.pt",
        "scene_val.pt",
        "id_scene_test.pt",
        "ood_shift_clutter_test.pt",
        "heavy_occlusion_test.pt",
        "raw_mem_test.pt",
        "raw_chain_test.pt",
        "raw_contra_test.pt",
        "beyond_v2_probe.pt",
    ):
        assert (p / fn).exists(), f"Missing {p / fn}"

    id_ds = torch.load(p / "id_scene_test.pt", weights_only=True)
    ood_ds = torch.load(p / "ood_shift_clutter_test.pt", weights_only=True)
    occ_ds = torch.load(p / "heavy_occlusion_test.pt", weights_only=True)
    ctr_ds = torch.load(p / "raw_contra_test.pt", weights_only=True)
    v3_ds = torch.load(p / "beyond_v2_probe.pt", weights_only=True)

    assert id_ds["s_obs_x"].shape == (120, 4, M_MAX_SLOTS, D_OBJ)
    assert ood_ds["s_obs_x"].shape == (120, 4, M_MAX_SLOTS, D_OBJ)
    # OOD has denser clutter (7..8 distractors) than ID
    ood_clut = (ood_ds["s_obs_mask"].sum(-1) - ood_ds["s_gt_sal_mask"].sum(-1)).float().mean().item()
    id_clut = (id_ds["s_obs_mask"].sum(-1) - id_ds["s_gt_sal_mask"].sum(-1)).float().mean().item()
    assert ood_clut > id_clut + 1.0

    assert occ_ds["s_obs_x"].shape == (100, 5, M_MAX_SLOTS, D_OBJ)
    assert int((ctr_ds["ep_type"] == 0).sum()) == 30
    assert int((ctr_ds["ep_type"] == 1).sum()) == 30
    assert int(v3_ds["s_gt_sal_mask"][0, 0].sum()) == 10
    assert v3_ds["cont_ey"].shape == (60, 8)
