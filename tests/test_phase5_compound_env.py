"""Unit tests for Phase 5 compound logic environment, bitpacked oracle, and split hygiene."""

from __future__ import annotations

import numpy as np
import torch

from env_graph.compound_logic import (
    CAT_CONTRA,
    CAT_NAMES,
    OP_AND,
    OP_OR,
    OP_XOR,
    REL_IN_1,
    REL_OUT_ANY,
    REL_SELF,
    AtomLit,
    CompoundRuleSpec,
    apply_compound_rule,
    eval_compound_mask,
    generate_compound_split,
    has_consistent_depth2_compound,
    is_comp_ood_spec,
)
from env_graph.rules import find_consistent_single_rules


def _sample_toy_graph() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 5 active entities, 3 padded
    nodes = np.zeros((8, 4), dtype=np.int64)
    # (kind, state, energy, tag)
    nodes[0] = [0, 1, 0, 0]  # k=0, s=1
    nodes[1] = [1, 1, 0, 0]  # k=1, s=1
    nodes[2] = [0, 2, 0, 0]  # k=0, s=2
    nodes[3] = [2, 3, 0, 0]  # k=2, s=3
    nodes[4] = [3, 0, 0, 0]  # k=3, s=0
    edges = np.zeros((8, 8), dtype=np.int64)
    edges[0, 2] = 1  # TRIGGERS from state=1, kind=0 -> node 2
    edges[3, 4] = 2  # FEEDS from state=3, kind=2 -> node 4
    mask = np.array([True, True, True, True, True, False, False, False], dtype=bool)
    return nodes, edges, mask


def test_truth_tables_and_rel_operators() -> None:
    nodes, edges, mask = _sample_toy_graph()
    lit_k0 = AtomLit(1, neg=0, rel_mode=REL_SELF)   # kind == 0 -> {0, 2}
    lit_s1 = AtomLit(6, neg=0, rel_mode=REL_SELF)   # state == 1 -> {0, 1}
    lit_nk0 = AtomLit(1, neg=1, rel_mode=REL_SELF)  # kind != 0 -> {1, 3, 4}
    lit_ns1 = AtomLit(6, neg=1, rel_mode=REL_SELF)  # state != 1 -> {2, 3, 4}

    m_and = eval_compound_mask(CompoundRuleSpec((lit_k0, lit_s1), (OP_AND,), 0), nodes, edges, mask)
    m_or = eval_compound_mask(CompoundRuleSpec((lit_k0, lit_s1), (OP_OR,), 0), nodes, edges, mask)
    m_xor = eval_compound_mask(CompoundRuleSpec((lit_k0, lit_s1), (OP_XOR,), 0), nodes, edges, mask)
    m_nor = eval_compound_mask(CompoundRuleSpec((lit_nk0, lit_ns1), (OP_AND,), 0), nodes, edges, mask)
    m_nand = eval_compound_mask(CompoundRuleSpec((lit_nk0, lit_ns1), (OP_OR,), 0), nodes, edges, mask)

    np.testing.assert_array_equal(m_and[:5], [True, False, False, False, False])
    np.testing.assert_array_equal(m_or[:5], [True, True, True, False, False])
    np.testing.assert_array_equal(m_xor[:5], [False, True, True, False, False])
    np.testing.assert_array_equal(m_nor[:5], ~m_or[:5])
    np.testing.assert_array_equal(m_nand[:5], ~m_and[:5])

    # 1-hop incoming edge 1 from kind==0 (node 0 -> node 2)
    m_rel_in = eval_compound_mask(CompoundRuleSpec((AtomLit(1, 0, REL_IN_1),), (), 4), nodes, edges, mask)
    np.testing.assert_array_equal(m_rel_in[:5], [False, False, True, False, False])
    # 1-hop outgoing any to state==0 (node 3 -> node 4)
    m_rel_out = eval_compound_mask(CompoundRuleSpec((AtomLit(5, 0, REL_OUT_ANY),), (), 4), nodes, edges, mask)
    np.testing.assert_array_equal(m_rel_out[:5], [False, False, False, True, False])


def test_split_hygiene_oracle_and_equivariance() -> None:
    counts_id = {"single": 6, "neg": 6, "rel": 6, "and": 6, "or": 6, "nor": 6, "nand": 6, "xor": 6, "rel_logic": 6, "contra": 8}
    d_id = generate_compound_split("train", seed=11, counts=counts_id)
    d_co = generate_compound_split("test_comp_ood", seed=11, counts={"and": 5, "or": 5, "nor": 5, "nand": 5, "xor": 5, "rel": 5, "rel_logic": 5})
    d_d3 = generate_compound_split("test_depth3_ood", seed=11, counts={"depth3": 8})

    for i in range(len(d_id["n_lits"])):
        cat = int(d_id["category"][i].item())
        sx = d_id["support_x"][i].numpy()
        sy = d_id["support_y"][i].numpy()
        se = d_id["support_edges"][i].numpy()
        sm = d_id["support_mask"][i].numpy()
        if cat == CAT_CONTRA:
            assert int(d_id["is_contra"][i].item()) == 1
            assert not has_consistent_depth2_compound(sx, sy, se, sm)
        else:
            nl = int(d_id["n_lits"][i].item())
            lits = tuple(
                AtomLit(int(d_id["lit_c"][i, k]), int(d_id["lit_neg"][i, k]), int(d_id["lit_rel"][i, k]))
                for k in range(nl)
            )
            ops = tuple(int(d_id["ops"][i, k]) for k in range(max(0, nl - 1)))
            spec = CompoundRuleSpec(lits, ops, int(d_id["a_idx"][i]))
            assert not is_comp_ood_spec(spec), f"Leak in ID split: {spec}"
            if CAT_NAMES[cat] != "single":
                assert find_consistent_single_rules(sx, sy, se, sm) == []
            assert has_consistent_depth2_compound(sx, sy, se, sm)

    for i in range(len(d_co["n_lits"])):
        nl = int(d_co["n_lits"][i].item())
        lits = tuple(AtomLit(int(d_co["lit_c"][i, k]), int(d_co["lit_neg"][i, k]), int(d_co["lit_rel"][i, k])) for k in range(nl))
        ops = tuple(int(d_co["ops"][i, k]) for k in range(max(0, nl - 1)))
        assert is_comp_ood_spec(CompoundRuleSpec(lits, ops, int(d_co["a_idx"][i])))

    for i in range(len(d_d3["n_lits"])):
        assert not has_consistent_depth2_compound(
            d_d3["support_x"][i].numpy(), d_d3["support_y"][i].numpy(),
            d_d3["support_edges"][i].numpy(), d_d3["support_mask"][i].numpy(),
        )

    # Permutation equivariance on NOR and REL
    nodes, edges, mask = _sample_toy_graph()
    perm = np.array([3, 1, 4, 0, 2, 5, 6, 7], dtype=np.int64)
    inv = np.argsort(perm)
    spec = CompoundRuleSpec((AtomLit(1, 1, REL_IN_1), AtomLit(6, 1, REL_SELF)), (OP_AND,), 5)
    y = apply_compound_rule(spec, nodes, edges, mask)
    yp = apply_compound_rule(spec, nodes[perm], edges[perm][:, perm], mask[perm])
    np.testing.assert_array_equal(y, yp[inv])
