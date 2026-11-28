"""Unit tests for Phase 5 Milestone 5A (`models/compound_cond.py`)."""

from __future__ import annotations

from pathlib import Path

import torch

from config import ModelConfigV2
from env_graph.compound_logic import OP_AND, OP_OR, OP_SINGLE, OP_XOR, REL_IN_1, REL_OUT_ANY, REL_SELF
from models.compound_cond import (
    CompoundLogicReasoner,
    apply_rel_prop_soft,
    blend_mask_and_action,
    combine_logic_masks_soft,
    encode_phi_q,
    eval_action_probs,
    eval_atomic_cond_mask_from_qf,
)
from models.protomind_v2 import ProtoMindV2


def test_decoupled_primitives_match_frozen_world_predictor() -> None:
    torch.manual_seed(0)
    pm = ProtoMindV2(ModelConfigV2())
    pm.eval()
    wp = pm.world_predictor

    B, N = 3, 8
    x = torch.randint(0, 4, (B, N, 4))
    edges = torch.randint(0, 5, (B, N, N))
    edges.diagonal(dim1=1, dim2=2).zero_()
    mask = torch.tensor([[True] * 6 + [False] * 2] * B)
    cond = torch.randn(B, 128)

    lg_ref, cm_ref = wp(x, edges, mask, cond, return_cond_mask=True)
    q_f = encode_phi_q(wp, x, edges, mask)
    cm_dec = eval_atomic_cond_mask_from_qf(wp, q_f, mask, cond[:, :64])
    p_act = eval_action_probs(wp, x, edges, mask, cond[:, 64:])
    lg_dec = blend_mask_and_action(x, cm_dec, p_act)

    assert torch.allclose(cm_dec, cm_ref, atol=1e-5)
    assert torch.allclose(lg_dec, lg_ref, atol=1e-4)


def test_soft_rel_and_boolean_ops_exact_and_differentiable() -> None:
    m1 = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    m2 = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True] * 5 + [False] * 3])
    edges = torch.zeros((1, 8, 8), dtype=torch.long)
    edges[0, 0, 3] = 1  # parent 0 has m1=1 -> child 3 under REL_IN_1
    edges[0, 2, 4] = 3

    torch.testing.assert_close(combine_logic_masks_soft(m1, m2, OP_SINGLE, mask)[0, :4], torch.tensor([1.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(combine_logic_masks_soft(m1, m2, OP_AND, mask)[0, :4], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(combine_logic_masks_soft(m1, m2, OP_OR, mask)[0, :4], torch.tensor([1.0, 1.0, 1.0, 0.0]))
    torch.testing.assert_close(combine_logic_masks_soft(m1, m2, OP_XOR, mask)[0, :4], torch.tensor([0.0, 1.0, 1.0, 0.0]))

    rel_m = apply_rel_prop_soft(m1, edges, mask, REL_IN_1)
    torch.testing.assert_close(rel_m[0, :5], torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]))
    rel_out = apply_rel_prop_soft(m2, edges, mask, REL_OUT_ANY)
    torch.testing.assert_close(rel_out[0, :5], torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0]))

    # Soft operator/relation differentiability
    op_p = torch.softmax(torch.randn(1, 4, requires_grad=True), dim=-1)
    rel_p = torch.softmax(torch.randn(1, 11, requires_grad=True), dim=-1)
    r_soft = apply_rel_prop_soft(m1, edges, mask, rel_p)
    c_soft = combine_logic_masks_soft(r_soft, m2, op_p, mask)
    c_soft.sum().backward()
    assert m1.grad is not None and m2.grad is not None


def test_proposer_grads_and_reasoner_solve_smoke() -> None:
    pm = ProtoMindV2(ModelConfigV2())
    reasoner = CompoundLogicReasoner(pm)

    # All proposer parameters receive finite gradients; frozen pm receives None
    sx = torch.randint(0, 4, (2, 4, 8, 4))
    sy = torch.randint(0, 4, (2, 4, 8, 4))
    se = torch.randint(0, 5, (2, 4, 8, 8))
    se.diagonal(dim1=2, dim2=3).zero_()
    sm = torch.tensor([[[True] * 6 + [False] * 2] * 4] * 2)

    out = reasoner.propose(sx, sy, se, sm)
    loss = (
        out["z_a_pred"].pow(2).mean()
        + out["lit_z_c"].pow(2).mean()
        + out["lit_neg_logits"].pow(2).mean()
        + out["lit_rel_logits"].pow(2).mean()
        + out["op_logits"].pow(2).mean()
        + out["is_compound_logit"].pow(2).mean()
    )
    loss.backward()
    for n, p in reasoner.proposer.named_parameters():
        if "pair_enc.embed.proj" in n or "pair_enc.embed.norm" in n:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {n}"
    for p in reasoner.pm.parameters():
        assert p.grad is None

    # Solve smoke with SUPPORT_K=6 & build_behavioral_memory
    sx6 = torch.randint(0, 4, (2, 6, 8, 4))
    sy6 = torch.randint(0, 4, (2, 6, 8, 4))
    se6 = torch.randint(0, 5, (2, 6, 8, 8))
    se6.diagonal(dim1=2, dim2=3).zero_()
    sm6 = torch.tensor([[[True] * 6 + [False] * 2] * 6] * 2)

    reasoner.eval()
    px = torch.randint(0, 4, (12, 8, 4))
    pe = torch.randint(0, 5, (12, 8, 8))
    pmask = torch.tensor([[True] * 6 + [False] * 2] * 12)
    reasoner.build_behavioral_memory(torch.randn(64, 128), torch.rand(64) * 0.01, px, pe, pmask, min_count=1, max_c=16, max_a=12)
    qx = torch.randint(0, 4, (2, 8, 4))
    qe = torch.randint(0, 5, (2, 8, 8))
    qm = torch.tensor([[True] * 6 + [False] * 2] * 2)
    res = reasoner.solve(sx6, sy6, se6, sm6, qx, qe, qm, max_lits=3)
    assert res["query_pred"].shape == (2, 8, 4)
    assert res["is_contra"].shape == (2,)
    assert len(res["best_exprs"]) == 2
