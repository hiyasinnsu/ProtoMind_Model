"""Phase 6 Task 6-2 unit tests: DynamicChunkMemory aliases + Unsupervised SpontaneousAbstractionLibrary."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from config import ModelConfigV2
from env_graph.compound_logic import AtomLit, CompoundRuleSpec, OP_AND, OP_OR, OP_XOR, REL_SELF
from env_graph.concept_world import ATTR_STATE, sample_random_graph
from env_graph.multistep import apply_rule_sequence
from env_graph.rules import ID_RULE_IDS, apply_known_rule
from models.abstraction_library import SpontaneousAbstractionLibrary, eval_tree_cond_expr_mask
from models.chunk_memory import DynamicChunkMemory, ProgramItem
from models.compound_cond import encode_phi_q
from models.protomind_v2 import ProtoMindV2
from train_phase5_lang import precompute_crisp_atom_banks


def _load_frozen_pm(dev: torch.device) -> ProtoMindV2:
    ck = Path("runs/p2_full_protomind_sess_g15_s42/last.pt")
    pl = torch.load(ck, map_location=dev, weights_only=False)
    pm = ProtoMindV2(ModelConfigV2(**pl["model_config"])).to(dev)
    pm.load_state_dict(pl["model_state"])
    pm.eval()
    return pm


def test_chunk_memory_alias_and_origin():
    mem = DynamicChunkMemory(d_model=128)
    ok, sid = mem.register_chunk(
        "自動手順1",
        [ProgramItem("leaf", z=torch.randn(128)), ProgramItem("leaf", z=torch.randn(128))],
        verify_err=0.0,
        origin="auto_macro",
        description="test macro",
    )
    assert ok and sid == 0 and mem.slots[0].origin == "auto_macro"
    ok_a, sid_a = mem.bind_alias("自動手順1", "α")
    assert ok_a and sid_a == 1 and mem.slots[sid_a].origin == "alias"
    leaves = mem.concretize(sid_a)
    assert len(leaves) == 2


def test_abstraction_library_macros_poison_and_random_guard():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm = _load_frozen_pm(dev)
    lib = SpontaneousAbstractionLibrary(probe_seed=101, n_probe=16)

    rng = np.random.default_rng(7)
    # Build clean 128D vectors via crisp ID banks (zero rule_id passed to lib!)
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed=42, dev=dev)
    def _z(r: int) -> torch.Tensor:
        return torch.cat([c_bank[r // 14], a_bank[r % 14]], dim=-1).cpu()

    r1, r2, r3, r4 = ID_RULE_IDS[20], ID_RULE_IDS[65], ID_RULE_IDS[90], ID_RULE_IDS[120]
    trajs = []
    for _ in range(8):
        trajs.append({"z_steps": [_z(r1), _z(r2)], "err": 0.01, "is_contra": False})
    for _ in range(7):
        trajs.append({"z_steps": [_z(r3), _z(r1), _z(r2)], "err": 0.02, "is_contra": False})
    # Poisoned trajectories with contradictory / high error MUST be blocked cleanly
    for _ in range(10):
        trajs.append({"z_steps": [_z(r4), _z(r3)], "err": 0.90, "is_contra": True})

    mem = DynamicChunkMemory(d_model=128)
    stat = lib.consolidate_macros(pm, trajs, mem, min_freq=4, mdl_overhead=3.5)
    assert stat["n_rejected"] == 10
    assert stat["n_macros"] >= 1
    assert len(mem) == stat["n_macros"]
    assert all(s.origin == "auto_macro" for s in mem.slots)
    assert len(lib.macro_sigs) == stat["n_macros"]

    # Random non-repeating 2-step stream must yield 0 spurious macros
    lib_rand = SpontaneousAbstractionLibrary(probe_seed=101, n_probe=16)
    mem_rand = DynamicChunkMemory(d_model=128)
    rand_trajs = []
    for idx in range(0, 40, 2):
        ra = ID_RULE_IDS[(idx * 3) % len(ID_RULE_IDS)]
        rb = ID_RULE_IDS[(idx * 5 + 17) % len(ID_RULE_IDS)]
        if ra != rb:
            rand_trajs.append({"z_steps": [_z(ra), _z(rb)], "err": 0.01, "is_contra": False})
    stat_rand = lib_rand.consolidate_macros(pm, rand_trajs, mem_rand, min_freq=4, mdl_overhead=3.5)
    assert stat_rand["n_macros"] == 0 and len(mem_rand) == 0


def test_abstraction_library_predicates_and_tree_eval():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm = _load_frozen_pm(dev)
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed=42, dev=dev)
    lib = SpontaneousAbstractionLibrary(probe_seed=202, n_probe=16)

    p_expr = {
        "lits": [{"z_c": c_bank[2], "neg": 0, "rel_mode": REL_SELF}, {"z_c": c_bank[6], "neg": 1, "rel_mode": REL_SELF}],
        "ops": [OP_AND],
    }
    q_expr = {
        "lits": [{"z_c": c_bank[3], "neg": 1, "rel_mode": REL_SELF}, {"z_c": c_bank[7], "neg": 1, "rel_mode": REL_SELF}],
        "ops": [OP_OR],
    }
    verified_exprs = []
    # 6 clean occurrences of p_expr across 3 distinct actions + 4 contra rejected
    for i in range(6):
        ex = dict(p_expr)
        ex["z_a"] = a_bank[(i % 3) + 4]
        verified_exprs.append({"expr": ex, "err": 0.01, "is_contra": False})
    for _ in range(4):
        ex = dict(q_expr)
        ex["z_a"] = a_bank[2]
        verified_exprs.append({"expr": ex, "err": 0.8, "is_contra": True})

    stat = lib.consolidate_predicates(pm, verified_exprs, c_bank, min_freq=4, min_distinct_actions=2)
    assert stat["n_preds"] == 1 and stat["n_rejected"] == 4
    ap = lib.predicates[0]
    assert ap.name == "自動条件1" and ap.distinct_actions == 3

    # Verify nested tree evaluation op_xor(auto_pred, atomic_lit) matches truth table
    px = lib.probe_x[:4].to(dev)
    pe = lib.probe_edges[:4].to(dev)
    pmask = lib.probe_mask[:4].to(dev)
    qf = encode_phi_q(pm.world_predictor, px, pe, pmask)
    tree = {
        "lits": [{"sub_expr": ap.expr, "neg": 0, "rel_mode": REL_SELF}, {"z_c": c_bank[1], "neg": 0, "rel_mode": REL_SELF}],
        "ops": [OP_XOR],
    }
    m_tree = (eval_tree_cond_expr_mask(pm.world_predictor, qf, pe, pmask, tree) >= 0.5) & pmask
    m_sub = (eval_tree_cond_expr_mask(pm.world_predictor, qf, pe, pmask, ap.expr) >= 0.5) & pmask
    m_lit = (eval_tree_cond_expr_mask(pm.world_predictor, qf, pe, pmask, {"z_c": c_bank[1], "neg": 0, "rel_mode": REL_SELF}) >= 0.5) & pmask
    assert torch.equal(m_tree, pmask & (m_sub ^ m_lit))


def test_abstraction_library_relay_schema():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm = _load_frozen_pm(dev)
    c_bank, a_bank = precompute_crisp_atom_banks(pm, seed=42, dev=dev)
    lib = SpontaneousAbstractionLibrary(probe_seed=303, n_probe=16)

    def _z(r: int) -> torch.Tensor:
        return torch.cat([c_bank[r // 14], a_bank[r % 14]], dim=-1).cpu()

    # Feed 6 distinct non-repeating STATE-relay pairs from ID_RULE_IDS
    # e.g. c=kind(0..3)/in_edge(1..4) -> set_state(s), then state(s) -> set_tag(t)/inc_energy(1)
    trajs = []
    from env_graph.rules import decode_known_rule
    id_set = set(ID_RULE_IDS)
    pairs_seen = 0
    for r1 in ID_RULE_IDS:
        d1 = decode_known_rule(r1)
        if d1["action_family"] != "set_state" or d1["cond_family"] == "all":
            continue
        sv = int(d1["action_param"])
        for r2 in ID_RULE_IDS:
            d2 = decode_known_rule(r2)
            if d2["cond_family"] == "state" and int(d2["cond_param"]) == sv and d2["action_family"] == "inc_energy":
                trajs.append({"z_steps": [_z(r1), _z(r2)], "err": 0.01, "is_contra": False})
                pairs_seen += 1
                break
        if pairs_seen >= 8:
            break

    stat = lib.consolidate_relay_schemas(pm, trajs, min_distinct_instances=5)
    assert stat["n_schemas"] >= 1
    assert any(s.kind == "attr_relay" and s.attr_idx == ATTR_STATE for s in lib.schemas)
