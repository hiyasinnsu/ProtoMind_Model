"""Phase 6 Task 6-1 unit tests: Wake-Sleep abstraction environment & Depth-4 oracle."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from env_graph.abstraction_world import (
    NestedCondNode,
    apply_nested_cond_rule,
    eval_nested_cond_mask,
    generate_phase6_benchmark,
)
from env_graph.compound_logic import AtomLit, CompoundRuleSpec, OP_AND, OP_OR, OP_XOR, REL_SELF
from env_graph.concept_world import sample_random_graph
from env_graph.rules import COMP_OOD_RULE_IDS


def test_nested_cond_depth4_oracle_semantics():
    rng = np.random.default_rng(7)
    p1 = CompoundRuleSpec((AtomLit(1, 0, REL_SELF), AtomLit(5, 0, REL_SELF)), (OP_AND,), 0)
    p2 = CompoundRuleSpec((AtomLit(2, 1, REL_SELF), AtomLit(6, 1, REL_SELF)), (OP_OR,), 0)
    tree = NestedCondNode(OP_XOR, p1, p2)
    for _ in range(10):
        g = sample_random_graph(rng)
        m_tree = eval_nested_cond_mask(tree, g.nodes, g.edges, g.node_mask)
        m1 = eval_nested_cond_mask(p1, g.nodes, g.edges, g.node_mask)
        m2 = eval_nested_cond_mask(p2, g.nodes, g.edges, g.node_mask)
        assert np.array_equal(m_tree, g.node_mask & (m1 ^ m2))
        y = apply_nested_cond_rule(tree, 4, g.nodes, g.edges, g.node_mask)
        assert y.shape == g.nodes.shape


def test_phase6_benchmark_isolation_and_non_degeneracy():
    data_dir = Path("data_graph/phase6")
    if (data_dir / "wake_macro_stream.pt").exists():
        bench = {p.stem: torch.load(p, weights_only=True) for p in data_dir.glob("*.pt")}
    else:
        bench = generate_phase6_benchmark(seed=20261124)
    comp_set = set(COMP_OOD_RULE_IDS)

    # 1. Zero COMP_OOD leakage in Wake/Random streams
    for k in ("wake_macro_stream", "rand_macro_stream", "wake_relay_stream"):
        seq = bench[k]["rule_seq"].numpy()
        for r in seq[seq >= 0].tolist():
            assert r not in comp_set, f"COMP_OOD rule {r} leaked into {k}"

    # 2. Macro stream counts & contra count
    wm = bench["wake_macro_stream"]
    assert len(wm["is_contra"]) == 180
    assert int((wm["is_contra"] == 1).sum()) == 30
    assert int(wm["support_x"].shape[1]) == 4

    # 3. Random macro stream has strictly unique (r1, r2) pairs (zero repetition)
    rm_seq = bench["rand_macro_stream"]["rule_seq"][:, :2].numpy()
    pairs = [tuple(row.tolist()) for row in rm_seq]
    assert len(set(pairs)) == len(pairs) == 120

    # 4. Wake relay stream has strictly unique (r1, r2) pairs
    wr_seq = bench["wake_relay_stream"]["rule_seq"][:, :2].numpy()
    wr_pairs = [tuple(row.tolist()) for row in wr_seq]
    assert len(set(wr_pairs)) == len(wr_pairs) == 80

    # 5. COMP_OOD checks on transfer splits & SUPPORT_K=3 check on fewshot
    t4_ood = bench["test_4step_macro_comp_ood"]["rule_seq"].numpy()
    for row in t4_ood:
        assert any(int(r) in comp_set for r in row if r >= 0)
    assert int(bench["test_fewshot_k3"]["support_x"].shape[1]) == 3
    assert len(bench["test_depth3_transfer"]["a_idx"]) == 120
    assert len(bench["test_depth4_transfer"]["a_idx"]) == 100
    assert len(bench["test_56step_macro"]["n_steps"]) == 100
    assert len(bench["test_relay_comp_ood"]["n_steps"]) == 120
