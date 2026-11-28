"""Phase 4 Task 4-1 unit tests: multi-step environment, strict non-collapsibility, and shortcut audit."""

from __future__ import annotations

import numpy as np
import torch

from env_graph.multistep import (
    COMP_OOD_RULE_SET,
    ID_RULE_SET,
    apply_rule_sequence,
    generate_multistep_split,
    has_consistent_two_step,
    is_causal_pair,
    is_pair_heldout,
    rule_writes_attr,
)
from env_graph.rules import apply_known_rule, find_consistent_single_rules
from tests.test_env_graph import _extract_surface_features, _five_fold_linear_cv


def test_multistep_determinism_and_oracle_non_collapsibility():
    a = generate_multistep_split(
        "train",
        seed=42,
        counts={"step1": 15, "step2_causal": 20, "step2_disjoint": 20, "contra": 15},
    )
    b = generate_multistep_split(
        "train",
        seed=42,
        counts={"step1": 15, "step2_causal": 20, "step2_disjoint": 20, "contra": 15},
    )
    for k in a:
        assert torch.equal(a[k], b[k])

    for i in range(len(a["n_steps"])):
        n = int(a["n_steps"][i])
        seq = [int(r) for r in a["rule_seq"][i].tolist() if r >= 0]
        sx, sy = a["support_x"][i].numpy(), a["support_y"][i].numpy()
        se, sm = a["support_edges"][i].numpy(), a["support_mask"][i].numpy()
        qx, qy = a["query_x"][i].numpy(), a["query_y"][i].numpy()
        qe, qm = a["query_edges"][i].numpy(), a["query_mask"][i].numpy()

        cons1 = find_consistent_single_rules(sx, sy, se, sm)
        if int(a["is_contra"][i]) == 1:
            assert n == 0 and len(seq) == 0
            assert not cons1
            assert not has_consistent_two_step(sx, sy, se, sm)
        elif n == 1:
            assert len(seq) == 1 and seq[0] in cons1
            y_check, _ = apply_rule_sequence(seq, qx, qe, qm)
            assert np.array_equal(y_check[qm], qy[qm])
        else:
            assert n == 2 and len(seq) == 2
            # Strict non-collapsibility: NO single rule 0..279 may explain all 3 supports
            assert not cons1
            y_check, mids = apply_rule_sequence(seq, qx, qe, qm)
            assert np.array_equal(y_check[qm], qy[qm])
            assert np.any(mids[0][qm] != qx[qm]) and np.any(qy[qm] != mids[0][qm])
            if int(a["is_causal"][i]) == 1:
                assert is_causal_pair(seq[0], seq[1])
                y_rev, _ = apply_rule_sequence((seq[1], seq[0]), qx, qe, qm)
                assert np.any(qy[qm] != y_rev[qm])
            else:
                assert rule_writes_attr(seq[0]) != rule_writes_attr(seq[1])
                assert not is_causal_pair(seq[0], seq[1])


def test_multistep_splits_and_len3_non_collapsibility():
    tr = generate_multistep_split("train", seed=1, counts={"step1": 10, "step2_causal": 20, "step2_disjoint": 20, "contra": 10})
    po = generate_multistep_split("test_pair_ood", seed=1, counts={"step2_causal": 20, "step2_disjoint": 20})
    co = generate_multistep_split("test_comp_ood", seed=1, counts={"step2_causal": 20, "step2_disjoint": 20})
    l3 = generate_multistep_split("test_len3_ood", seed=1, counts={"step3_causal": 12, "step3_disjoint": 12})

    for i in range(len(tr["n_steps"])):
        seq = [int(r) for r in tr["rule_seq"][i].tolist() if r >= 0]
        for r in seq:
            assert r in ID_RULE_SET
        if len(seq) == 2:
            assert not is_pair_heldout(seq[0], seq[1])

    for i in range(len(po["n_steps"])):
        seq = [int(r) for r in po["rule_seq"][i].tolist() if r >= 0]
        assert len(seq) == 2 and all(r in ID_RULE_SET for r in seq)
        assert is_pair_heldout(seq[0], seq[1])

    for i in range(len(co["n_steps"])):
        seq = [int(r) for r in co["rule_seq"][i].tolist() if r >= 0]
        assert len(seq) == 2 and any(r in COMP_OOD_RULE_SET for r in seq)

    for i in range(len(l3["n_steps"])):
        seq = [int(r) for r in l3["rule_seq"][i].tolist() if r >= 0]
        assert len(seq) == 3 and all(r in ID_RULE_SET for r in seq)
        sx, sy = l3["support_x"][i].numpy(), l3["support_y"][i].numpy()
        se, sm = l3["support_edges"][i].numpy(), l3["support_mask"][i].numpy()
        assert not find_consistent_single_rules(sx, sy, se, sm)
        assert not has_consistent_two_step(sx, sy, se, sm)


def test_multistep_surface_shortcut_cv_below_055():
    sp = generate_multistep_split(
        "val",
        seed=2026,
        counts={"step1": 0, "step2_causal": 60, "step2_disjoint": 60, "contra": 120},
    )
    feats = _extract_surface_features(sp)
    labels = sp["is_contra"].numpy()
    cv_acc = _five_fold_linear_cv(feats, labels, num_classes=2)
    assert cv_acc < 0.55, f"Surface shortcut leaked: 5-fold CV = {cv_acc:.4f}"
