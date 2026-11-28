"""Phase 8 (Task 8-2) tests: Version Space construction, deduplication, EIG calculation, and updates."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from config import ModelConfigV2
from env_graph.inquiry_world import extract_ep_meta, oracle_eval_board
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine


def _load_vs_s42(device: torch.device) -> VersionSpaceEngine:
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(device).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    return VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])


def test_version_space_statuses_and_eig() -> None:
    if not Path("data_graph/phase8/ambig_ac_test.pt").exists():
        pytest.skip("data_graph/phase8 missing")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vs = _load_vs_s42(dev)

    # 1. Ambiguous atomic/compound -> |V| >= 2, EIG > 0 on query boards
    ac = torch.load("data_graph/phase8/ambig_ac_test.pt", weights_only=True)
    ambig_hits = 0
    for i in range(15):
        hyps, st, _ = vs.build_atomic_compound_vs(
            ac["support_x"][i], ac["support_y"][i], ac["support_edges"][i], ac["support_mask"][i]
        )
        if st == "AMBIGUOUS" and len(hyps) >= 2:
            ambig_hits += 1
            eigs, _ = vs.compute_eig(hyps, ac["query_x"][i], ac["query_edges"][i], ac["query_mask"][i])
            assert float(eigs.max().item()) > 0.0
            # Updating with oracle outcome of highest-EIG query shrinks V
            q_best = int(eigs.argmax().item())
            meta = extract_ep_meta(ac, i)
            y_obs = oracle_eval_board(
                meta,
                ac["query_x"][i, q_best].numpy(),
                ac["query_edges"][i, q_best].numpy(),
                ac["query_mask"][i, q_best].numpy(),
            )
            hyps2, _ = vs.update_vs(
                hyps, ac["query_x"][i, q_best], torch.from_numpy(y_obs), ac["query_edges"][i, q_best], ac["query_mask"][i, q_best]
            )
            assert 1 <= len(hyps2) < len(hyps)
    assert ambig_hits >= 12, f"Expected >=12/15 AMBIGUOUS on ac, got {ambig_hits}"

    # 2. Ambiguous branch -> |V| >= 2
    br = torch.load("data_graph/phase8/ambig_br_test.pt", weights_only=True)
    br_hits = 0
    for i in range(15):
        hyps, st, _ = vs.build_branch_vs(
            br["support_x"][i], br["support_y"][i], br["support_edges"][i], br["support_mask"][i]
        )
        if st == "AMBIGUOUS" and len(hyps) >= 2:
            br_hits += 1
    assert br_hits >= 11, f"Expected >=11/15 AMBIGUOUS on br, got {br_hits}"

    # 3. Certain episodes -> CERTAIN on majority; Contra episodes -> CONTRADICTORY
    ca = torch.load("data_graph/phase8/certain_ac_test.pt", weights_only=True)
    cert_hits = sum(
        vs.build_atomic_compound_vs(ca["support_x"][i], ca["support_y"][i], ca["support_edges"][i], ca["support_mask"][i])[1]
        == "CERTAIN"
        for i in range(15)
    )
    assert cert_hits >= 12, f"Expected >=12/15 CERTAIN, got {cert_hits}"

    xa = torch.load("data_graph/phase8/contra_ac_test.pt", weights_only=True)
    ctr_hits = sum(
        vs.build_atomic_compound_vs(xa["support_x"][i], xa["support_y"][i], xa["support_edges"][i], xa["support_mask"][i])[1]
        == "CONTRADICTORY"
        for i in range(15)
    )
    assert ctr_hits >= 14, f"Expected >=14/15 CONTRADICTORY, got {ctr_hits}"
