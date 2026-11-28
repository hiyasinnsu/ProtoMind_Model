"""Phase 4 Task 4-2 unit tests: MultiStepWorkingMemory equivariance, gradients, and VRAM."""

from __future__ import annotations

import torch

from config import ModelConfigV2
from models.multistep_wm import MultiStepWorkingMemory
from models.protomind_v2 import ProtoMindV2


def _make_pm() -> ProtoMindV2:
    cfg = ModelConfigV2()
    cfg.sum_agg = True
    cfg.induct_pool = "minmax"
    cfg.edge_aux = "graph"
    return ProtoMindV2(cfg)


def test_multistep_wm_frozen_pm_and_trainable_grads():
    torch.manual_seed(0)
    pm = _make_pm()
    wm = MultiStepWorkingMemory(pm)
    wm.train()
    assert not wm.pm.training
    for p in wm.pm.parameters():
        assert not p.requires_grad

    B, K, N = 2, 3, 6
    cx = torch.randint(0, 4, (B, K, N, 4))
    ty = torch.randint(0, 4, (B, K, N, 4))
    se = torch.randint(0, 5, (B, K, N, N))
    sm = torch.ones(B, K, N, dtype=torch.bool)

    cz, cv = wm.propose_candidates(cx, ty, se, sm)
    assert cz.shape == (B, wm.proposer.num_cands, pm.d_model)
    assert cv.shape == (B, wm.proposer.num_cands)

    lg, _ = wm.rollout_step(cx, se, sm, cz[:, 0])
    sc = wm.critic(cx, lg.softmax(-1), ty, se, sm)
    loss = cz.pow(2).mean() + lg.pow(2).mean() + sc.pow(2).mean()
    loss.backward()

    for p in wm.pm.parameters():
        assert p.grad is None
    for name, p in list(wm.proposer.named_parameters()) + list(wm.critic.named_parameters()):
        if "embed.proj." in name or "embed.norm." in name:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"


def test_multistep_wm_permutation_equivariance():
    torch.manual_seed(1)
    pm = _make_pm()
    wm = MultiStepWorkingMemory(pm)
    wm.eval()

    B, K, N = 2, 3, 6
    cx = torch.randint(0, 4, (B, K, N, 4))
    nx = torch.randint(0, 4, (B, K, N, 4))
    ty = torch.randint(0, 4, (B, K, N, 4))
    se = torch.randint(0, 5, (B, K, N, N))
    sm = torch.tensor([
        [[1, 1, 1, 1, 1, 0]] * K,
        [[1, 1, 1, 1, 0, 0]] * K,
    ], dtype=torch.bool)
    perm = torch.tensor([2, 0, 3, 1, 4, 5], dtype=torch.long)

    with torch.no_grad():
        cz1, cv1 = wm.propose_candidates(cx, ty, se, sm)
        sc1 = wm.critic(cx, nx, ty, se, sm)

        cx_p = cx[:, :, perm]
        nx_p = nx[:, :, perm]
        ty_p = ty[:, :, perm]
        se_p = se[:, :, perm][:, :, :, perm]
        sm_p = sm[:, :, perm]
        cz2, cv2 = wm.propose_candidates(cx_p, ty_p, se_p, sm_p)
        sc2 = wm.critic(cx_p, nx_p, ty_p, se_p, sm_p)

    assert torch.equal(cv1, cv2)
    assert torch.allclose(cz1, cz2, atol=1e-4)
    assert torch.allclose(sc1, sc2, atol=1e-4)


def test_multistep_wm_solve_variable_steps_and_vram():
    torch.manual_seed(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm = _make_pm().to(dev)
    wm = MultiStepWorkingMemory(pm).to(dev)
    wm.eval()

    B, K, N = 4, 3, 8
    sx = torch.randint(0, 4, (B, K, N, 4), device=dev)
    sy = torch.randint(0, 4, (B, K, N, 4), device=dev)
    se = torch.randint(0, 5, (B, K, N, N), device=dev)
    sm = torch.ones(B, K, N, dtype=torch.bool, device=dev)
    qx = torch.randint(0, 4, (B, N, 4), device=dev)
    qe = torch.randint(0, 5, (B, N, N), device=dev)
    qm = torch.ones(B, N, dtype=torch.bool, device=dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ms in (1, 2, 3):
        out = wm.solve(sx, sy, se, sm, qx, qe, qm, max_steps=ms, beam_width=4)
        assert out["query_pred"].shape == (B, N, 4)
        assert out["query_logits"].shape == (B, N, 4, 4)
        assert out["pred_steps"].shape == (B,)
        assert out["is_contra"].shape == (B,)
        assert out["programs"].shape == (B, ms, pm.d_model)
        assert torch.isfinite(out["query_logits"]).all()
        assert torch.isfinite(out["best_err"]).all()
    if dev.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        assert peak_gb < 2.0, f"Peak VRAM {peak_gb:.3f} GB >= 2.0 GB"


def test_multistep_wm_procedural_memory_fallback():
    torch.manual_seed(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm = _make_pm().to(dev)
    wm = MultiStepWorkingMemory(pm).to(dev)
    wm.eval()

    z_dummy = torch.randn(32, pm.d_model, device=dev)
    B, K, N = 2, 3, 6
    sx = torch.randint(0, 4, (B, K, N, 4), device=dev)
    sy = torch.randint(0, 4, (B, K, N, 4), device=dev)
    se = torch.randint(0, 5, (B, K, N, N), device=dev)
    sm = torch.tensor([
        [[1, 1, 1, 1, 1, 0]] * K,
        [[1, 1, 1, 1, 0, 0]] * K,
    ], dtype=torch.bool, device=dev)
    qx = torch.randint(0, 4, (B, N, 4), device=dev)
    qe = torch.randint(0, 5, (B, N, N), device=dev)
    qm = sm[:, 0]

    wm.build_procedural_memory(z_dummy, sx[:, 0], se[:, 0], sm[:, 0], n_c=6, n_a=4)
    assert wm.proc_c_bank.shape == (6, pm.d_model // 2)
    assert wm.proc_a_bank.shape == (4, pm.d_model // 2)
    assert wm.proc_a_dom.shape == (4,)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ms in (2, 3):
        out = wm.solve(sx, sy, se, sm, qx, qe, qm, max_steps=ms, beam_width=4, use_proc_mem=True)
        assert out["query_pred"].shape == (B, N, 4)
        assert torch.isfinite(out["query_logits"]).all()
        assert torch.isfinite(out["best_err"]).all()

    # Permutation equivariance check with procedural memory active
    perm = torch.tensor([2, 0, 3, 1, 4, 5], dtype=torch.long, device=dev)
    out1 = wm.solve(sx, sy, se, sm, qx, qe, qm, max_steps=2, beam_width=4, use_proc_mem=True)
    out2 = wm.solve(
        sx[:, :, perm], sy[:, :, perm], se[:, :, perm][:, :, :, perm], sm[:, :, perm],
        qx[:, perm], qe[:, perm][:, :, perm], qm[:, perm],
        max_steps=2, beam_width=4, use_proc_mem=True,
    )
    assert torch.allclose(out1["best_err"], out2["best_err"], atol=1e-4)
    assert torch.equal(out1["query_pred"][:, perm], out2["query_pred"])
    if dev.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        assert peak_gb < 1.5, f"Peak VRAM {peak_gb:.3f} GB >= 1.5 GB"
