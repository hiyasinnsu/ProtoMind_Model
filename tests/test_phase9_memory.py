"""Phase 9 (Task 9-2) tests: n-dim coordinates, dynamic OOD insertion, spreading activation, & NO_MATCH rejection."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from config import ModelConfigV2
from models.associative_memory import AssociativeMemorySpace, MemoryCoordEncoder
from models.graph_common import graph_exact_accuracy
from models.protomind_v2 import ProtoMindV2
from models.version_space import VersionSpaceEngine
from train_phase9_memory import _subspace_sep


def test_memory_coord_encoder_shapes() -> None:
    enc = MemoryCoordEncoder()
    sx = torch.randint(0, 4, (2, 4, 8, 4))
    sy = torch.randint(0, 4, (2, 4, 8, 4))
    se = torch.randint(0, 5, (2, 4, 8, 8))
    sm = torch.ones((2, 4, 8), dtype=torch.bool)
    out = enc(sx, sy, se, sm)
    assert out["e_pre"].shape == (2, 32)
    assert out["e_delta"].shape == (2, 32)
    assert out["e_struct"].shape == (2, 32)
    assert out["coord"].shape == (2, 96)
    assert torch.allclose(out["e_pre"].norm(dim=-1), torch.ones(2), atol=1e-4)


def test_associative_memory_space_smoke_s42() -> None:
    ck_p = Path("runs/p9_memory_s42/best.pt")
    if not ck_p.exists():
        pytest.skip("runs/p9_memory_s42/best.pt not trained yet")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck2 = torch.load("runs/p2_full_protomind_sess_g15_s42/last.pt", map_location="cpu", weights_only=False)
    cfg = ModelConfigV2(**ck2["model_config"]) if isinstance(ck2["model_config"], dict) else ck2["model_config"]
    pm = ProtoMindV2(cfg).to(dev).eval()
    pm.load_state_dict(ck2["model_state"])
    ck5 = torch.load("runs/p5_cond_v2_s42/best.pt", map_location="cpu", weights_only=False)
    vs = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])

    ck9 = torch.load(ck_p, map_location="cpu", weights_only=False)
    enc = MemoryCoordEncoder().to(dev).eval()
    enc.load_state_dict(ck9["model_state"])
    tau = float(ck9["tau_verify"])
    mem = AssociativeMemorySpace(vs, enc)

    spec = torch.load("data_graph/phase9/memory_bank_spec.pt", weights_only=True)
    n_base = int((spec["origin"] == 0).sum().item())
    n_tot = int(spec["origin"].shape[0])
    for i in range(n_base):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="base")
    mem.rebuild_associative_graph()
    assert len(mem) == 148

    # 9A Subspace separation on id_mem_test
    id_ds = torch.load("data_graph/phase9/id_mem_test.pt", weights_only=True)
    with torch.no_grad():
        qo = enc(id_ds["support_x"].to(dev), id_ds["support_y"].to(device=dev), id_ds["support_edges"].to(dev), id_ds["support_mask"].to(dev))
    assert _subspace_sep(qo["e_pre"], id_ds["cond_fam"].to(dev)) >= 0.45
    assert _subspace_sep(qo["e_delta"], id_ds["act_fam"].to(dev)) >= 0.45

    # 9B Chain smoke (40 eps): Spreading Activation ON vs OFF (same 64-pair budget)
    ch = torch.load("data_graph/phase9/chain_assoc_test.pt", weights_only=True)
    on_hits, off_hits, qt = 0, 0, 0
    for i in range(40):
        qm, qy = ch["query_mask"][i].to(dev), ch["query_y"][i].to(dev)
        r_on = mem.retrieve_and_verify_chain(
            ch["support_x"][i], ch["support_y"][i], ch["support_edges"][i], ch["support_mask"][i],
            ch["query_x"][i], ch["query_edges"][i], ch["query_mask"][i], use_spreading=True, pair_budget=64, tau_verify=tau,
        )
        r_off = mem.retrieve_and_verify_chain(
            ch["support_x"][i], ch["support_y"][i], ch["support_edges"][i], ch["support_mask"][i],
            ch["query_x"][i], ch["query_edges"][i], ch["query_mask"][i], use_spreading=False, pair_budget=64, tau_verify=tau,
        )
        assert r_on["n_pairs_checked"] <= 64 and r_off["n_pairs_checked"] <= 64
        on_hits += int((graph_exact_accuracy(r_on["pred_qy"], qy, qm) > 0.999).sum().item())
        off_hits += int((graph_exact_accuracy(r_off["pred_qy"], qy, qm) > 0.999).sum().item())
        qt += int(qy.shape[0])
    assert (on_hits / float(qt)) >= 0.85 and (on_hits - off_hits) / float(qt) >= 0.20

    # Dynamic OOD insertion WITHOUT retraining -> ood_dynamic_test (30 eps)
    for i in range(n_base, n_tot):
        k = int(spec["k_len"][i].item())
        md = "branch" if int(spec["kind"][i].item()) == 2 else "ac"
        mem.insert_from_examples(spec["sx"][i, :k], spec["sy"][i, :k], spec["se"][i, :k], spec["sm"][i, :k], mode=md, origin="dynamic")
    mem.rebuild_associative_graph()
    assert len(mem) == 192

    ood_ds = torch.load("data_graph/phase9/ood_dynamic_test.pt", weights_only=True)
    n_ood = int(ood_ds["support_x"].shape[0])
    ood_top5, ood_exact, qt_o = 0, 0, 0
    for i in range(n_ood):
        r = mem.retrieve_and_verify_single(
            ood_ds["support_x"][i], ood_ds["support_y"][i], ood_ds["support_edges"][i], ood_ds["support_mask"][i],
            ood_ds["query_x"][i], ood_ds["query_edges"][i], ood_ds["query_mask"][i], top_k=10, tau_verify=tau,
        )
        ood_top5 += int(int(ood_ds["target_mem_idx"][i].item()) in r["top_k_ids"][:5])
        ood_exact += int((graph_exact_accuracy(r["pred_qy"], ood_ds["query_y"][i].to(dev), ood_ds["query_mask"][i].to(dev)) > 0.999).sum().item())
        qt_o += 4
    assert (ood_top5 / float(n_ood)) >= 0.85 and (ood_exact / float(qt_o)) >= 0.85

    # 9C Absent & contradictory rejection (30 eps)
    ab_ds = torch.load("data_graph/phase9/absent_distractor_test.pt", weights_only=True)
    rej = 0
    for i in range(0, 60, 2):
        r = mem.retrieve_and_verify_single(
            ab_ds["support_x"][i], ab_ds["support_y"][i], ab_ds["support_edges"][i], ab_ds["support_mask"][i],
            ab_ds["query_x"][i], ab_ds["query_edges"][i], ab_ds["query_mask"][i], top_k=10, tau_verify=tau,
        )
        rej += int(r["status"] == "NO_MATCH")
    assert (rej / 30.0) >= 0.93
