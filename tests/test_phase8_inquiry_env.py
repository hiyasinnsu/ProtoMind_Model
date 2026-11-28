"""Phase 8 (Task 8-1) tests: ambiguous version-space separation, certain uniqueness, contra emptiness, black-box oracle."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from env_graph.algo_world import (
    GUARD_COUNT_GE2,
    GUARD_EXISTS,
    GUARD_FORALL,
    GUARD_NOT_EXISTS,
    apply_if_branch_gt,
    eval_board_guard_gt,
)
from env_graph.inquiry_world import extract_ep_meta, oracle_eval_board
from env_graph.rules import find_consistent_single_rules


def test_ambig_ac_and_branch_non_degenerate() -> None:
    d = Path("data_graph/phase8")
    ac = torch.load(d / "ambig_ac_test.pt", weights_only=True)
    br = torch.load(d / "ambig_br_test.pt", weights_only=True)

    # Check mode 0 correlated atomic ac episodes have >= 2 single consistent rules on support_x
    for i in range(0, min(30, len(ac["oracle_kind"])), 3):
        rules = find_consistent_single_rules(
            ac["support_x"][i].numpy(),
            ac["support_y"][i].numpy(),
            ac["support_edges"][i].numpy(),
            ac["support_mask"][i].numpy(),
        )
        assert len(rules) >= 2, f"Expected >=2 consistent rules on mode-0 ep {i}, got {rules}"

    # Check oracle_eval_board reproduces query_y across all ac & br episodes
    for ds in (ac, br):
        for i in range(min(30, len(ds["oracle_kind"]))):
            meta = extract_ep_meta(ds, i)
            for q in range(4):
                yo = oracle_eval_board(
                    meta,
                    ds["query_x"][i, q].numpy(),
                    ds["query_edges"][i, q].numpy(),
                    ds["query_mask"][i, q].numpy(),
                )
                assert np.array_equal(yo, ds["query_y"][i, q].numpy())

    # Check ambig_br has >= 2 colliding (gc, gq) partitions on support boards
    for i in range(min(30, len(br["guard_c_idx"]))):
        gc = int(br["guard_c_idx"][i])
        gq = int(br["guard_quant"][i])
        sx = br["support_x"][i].numpy()
        se = br["support_edges"][i].numpy()
        sm = br["support_mask"][i].numpy()
        k_n = sx.shape[0]
        part_true = np.array([eval_board_guard_gt(gc, gq, sx[k], se[k], sm[k]) for k in range(k_n)])
        hits = 0
        for g2 in range(1, 20):
            for q2 in (GUARD_EXISTS, GUARD_FORALL, GUARD_COUNT_GE2, GUARD_NOT_EXISTS):
                if g2 == gc and q2 == gq:
                    continue
                if np.array_equal(part_true, [eval_board_guard_gt(g2, q2, sx[k], se[k], sm[k]) for k in range(k_n)]):
                    hits += 1
        assert hits >= 1, f"Branch ep {i} did not collide with any competing guard"


def test_certain_and_contra_gt_guarantees() -> None:
    d = Path("data_graph/phase8")
    ca = torch.load(d / "certain_ac_test.pt", weights_only=True)
    cb = torch.load(d / "certain_br_test.pt", weights_only=True)
    xa = torch.load(d / "contra_ac_test.pt", weights_only=True)

    for i in range(len(ca["true_rule"])):
        rules = find_consistent_single_rules(
            ca["support_x"][i].numpy(), ca["support_y"][i].numpy(), ca["support_edges"][i].numpy(), ca["support_mask"][i].numpy()
        )
        assert rules == [int(ca["true_rule"][i])]

    for i in range(len(cb["guard_c_idx"])):
        gc, gq = int(cb["guard_c_idx"][i]), int(cb["guard_quant"][i])
        sx, se, sm = cb["support_x"][i].numpy(), cb["support_edges"][i].numpy(), cb["support_mask"][i].numpy()
        p_t = np.array([eval_board_guard_gt(gc, gq, sx[k], se[k], sm[k]) for k in range(8)])
        neg_p = ~p_t
        for g2 in range(1, 20):
            for q2 in (GUARD_EXISTS, GUARD_FORALL, GUARD_COUNT_GE2, GUARD_NOT_EXISTS):
                if g2 == gc and (q2 == gq or {q2, gq} == {GUARD_EXISTS, GUARD_NOT_EXISTS}):
                    continue
                p2 = np.array([eval_board_guard_gt(g2, q2, sx[k], se[k], sm[k]) for k in range(8)])
                assert not np.array_equal(p_t, p2) and not np.array_equal(neg_p, p2)

    for i in range(len(xa["support_x"])):
        assert not find_consistent_single_rules(
            xa["support_x"][i].numpy(), xa["support_y"][i].numpy(), xa["support_edges"][i].numpy(), xa["support_mask"][i].numpy()
        )
