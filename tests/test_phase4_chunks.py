"""Phase 4 Task 4-4 unit tests: DynamicChunkMemory verification gate, updates, recursion, and safety."""

from __future__ import annotations

import pytest
import torch

from models.chunk_memory import DynamicChunkMemory, ProgramItem


def test_chunk_memory_verified_write_and_poison_rejection():
    mem = DynamicChunkMemory(d_model=128)
    z1 = torch.randn(128)
    z2 = torch.randn(128)
    items = [ProgramItem("leaf", z=z1), ProgramItem("leaf", z=z2)]

    # 1. Rejected on empty name, is_contra=True, high verify_err, NaN err
    assert mem.register_chunk("", items, verify_err=0.01, tau_write=0.20) == (False, None)
    assert mem.register_chunk("bad_c", items, verify_err=0.01, is_contra=True, tau_write=0.20) == (False, None)
    assert mem.register_chunk("bad_e", items, verify_err=0.25, is_contra=False, tau_write=0.20) == (False, None)
    assert mem.register_chunk("bad_nan", items, verify_err=float("nan"), tau_write=0.20) == (False, None)
    assert len(mem) == 0

    # 2. Rejected via register_from_wm_result when sup_acc < 1 or is_contra=True or best_err >= tau_write
    wm_bad_contra = {
        "is_contra": torch.tensor([True]),
        "best_err": torch.tensor([0.05]),
        "best_sup_acc": torch.tensor([1.0]),
        "pred_steps": torch.tensor([2]),
        "programs": torch.stack([z1, z2]).unsqueeze(0),
    }
    assert mem.register_from_wm_result("poison1", wm_bad_contra, tau_write=0.35) == (False, None)

    wm_bad_acc = {
        "is_contra": torch.tensor([False]),
        "best_err": torch.tensor([0.05]),
        "best_sup_acc": torch.tensor([0.67]),
        "pred_steps": torch.tensor([2]),
        "programs": torch.stack([z1, z2]).unsqueeze(0),
    }
    assert mem.register_from_wm_result("poison2", wm_bad_acc, tau_write=0.35) == (False, None)

    # 3. Clean verified write succeeds
    wm_ok = {
        "is_contra": torch.tensor([False]),
        "best_err": torch.tensor([0.02]),
        "best_sup_acc": torch.tensor([1.0]),
        "pred_steps": torch.tensor([2]),
        "programs": torch.stack([z1, z2]).unsqueeze(0),
    }
    ok, sid = mem.register_from_wm_result("αβγ", wm_ok, tau_write=0.35)
    assert ok and sid == 0 and len(mem) == 1
    leaves = mem.concretize(sid)
    assert len(leaves) == 2 and torch.allclose(leaves[0], z1) and torch.allclose(leaves[1], z2)


def test_chunk_memory_belief_update_overwrite():
    mem = DynamicChunkMemory(d_model=128)
    z1, z2, z3 = torch.randn(128), torch.randn(128), torch.randn(128)
    ok1, s1 = mem.register_chunk("ルールX", [ProgramItem("leaf", z=z1)], verify_err=0.01, tau_write=0.35)
    assert ok1 and s1 == 0 and mem.slots[0].version == 1

    # Poison overwrite must NOT mutate stored version=1 slot
    ok_bad, _ = mem.register_chunk("ルールX", [ProgramItem("leaf", z=z3)], is_contra=True, tau_write=0.35)
    assert not ok_bad
    assert mem.slots[0].version == 1 and torch.allclose(mem.concretize(0)[0], z1)

    # Verified overwrite updates in-place & increments version
    ok2, s2 = mem.register_chunk("ルールX", [ProgramItem("leaf", z=z2), ProgramItem("leaf", z=z3)], verify_err=0.02, tau_write=0.35)
    assert ok2 and s2 == 0 and len(mem) == 1 and mem.slots[0].version == 2
    leaves = mem.concretize(0)
    assert len(leaves) == 2 and torch.allclose(leaves[0], z2) and torch.allclose(leaves[1], z3)


def test_chunk_memory_level2_recursion_and_trace():
    mem = DynamicChunkMemory(d_model=128)
    z1, z2, z3, z4 = [torch.randn(128) for _ in range(4)]
    _, s_a = mem.register_chunk("αβγ", [ProgramItem("leaf", z=z1), ProgramItem("leaf", z=z2)], verify_err=0.01)
    _, s_b = mem.register_chunk("δζ", [ProgramItem("chunk_ref", ref_slot_id=s_a), ProgramItem("leaf", z=z3), ProgramItem("leaf", z=z4)], verify_err=0.02)
    leaves = mem.concretize(s_b)
    assert len(leaves) == 4
    assert torch.allclose(leaves[0], z1) and torch.allclose(leaves[3], z4)

    _, s_c = mem.register_chunk("εη", [ProgramItem("leaf", z=z3), ProgramItem("leaf", z=z4)], verify_err=0.01)
    _, s_d = mem.register_chunk("複合4", [ProgramItem("chunk_ref", ref_slot_id=s_a), ProgramItem("chunk_ref", ref_slot_id=s_c)], verify_err=0.01)
    assert len(mem.concretize(s_d)) == 4

    tr = mem.concretize_trace(s_d)
    assert tr["name"] == "複合4" and len(tr["children"]) == 2
    assert tr["children"][0]["name"] == "αβγ" and tr["children"][1]["name"] == "εη"


def test_chunk_memory_cycle_and_depth_guards():
    mem = DynamicChunkMemory(d_model=128)
    z1 = torch.randn(128)
    _, s_a = mem.register_chunk("A", [ProgramItem("leaf", z=z1)], verify_err=0.0)
    _, s_b = mem.register_chunk("B", [ProgramItem("chunk_ref", ref_slot_id=s_a)], verify_err=0.0)

    # Indirect overwrite cycle A -> B -> A must be rejected by register_chunk
    ok_cyc, _ = mem.register_chunk("A", [ProgramItem("chunk_ref", ref_slot_id=s_b)], verify_err=0.0)
    assert not ok_cyc

    # Manually corrupted cycle raises ValueError in concretize & concretize_trace
    mem.slots[s_a].program_items = [ProgramItem("chunk_ref", ref_slot_id=s_b)]
    with pytest.raises(ValueError, match="Cycle"):
        mem.concretize(s_a)
    with pytest.raises(ValueError, match="Cycle"):
        mem.concretize_trace(s_a)

    # Depth guard
    mem2 = DynamicChunkMemory(d_model=128)
    _, cur = mem2.register_chunk("L0", [ProgramItem("leaf", z=z1)], verify_err=0.0)
    for d in range(1, 6):
        _, cur = mem2.register_chunk(f"L{d}", [ProgramItem("chunk_ref", ref_slot_id=cur)], verify_err=0.0)
    with pytest.raises(ValueError, match="max_depth"):
        mem2.concretize(cur, max_depth=4)


def test_chunk_memory_multilingual_name_codes():
    mem = DynamicChunkMemory(d_model=128)
    z1 = torch.randn(128)
    names = ["αβγ", "\uE010\uE011\uE012", "複合操作1"]
    for idx, nm in enumerate(names):
        ok, sid = mem.register_chunk(nm, [ProgramItem("leaf", z=z1)], verify_err=0.01)
        assert ok and sid == idx
        assert mem.find_by_name(nm) == idx
        assert mem.slots[idx].name_codes == [ord(c) for c in nm]
    assert mem.slot_names() == names
