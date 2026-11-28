"""Phase 7 (Task 7-1) unit tests: benchmark non-degeneracy, OOD isolation, iteration counts, and cycle halts."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from env_graph.algo_world import (
    GUARD_FORALL,
    GUARD_NOT_FIXED_POINT,
    ID_GUARD_CINDS,
    ID_GUARD_QUANTS,
    OOD_GUARD_CINDS,
    apply_if_branch_gt,
    apply_while_loop_gt,
    eval_board_guard_gt,
)
from env_graph.multistep import apply_rule_sequence
from env_graph.rules import COMP_OOD_RULE_IDS, ID_RULE_IDS, find_consistent_single_rules


def test_branch_splits_non_degenerate_and_zero_leakage() -> None:
    d_dir = Path("data_graph/phase7")
    tr = torch.load(d_dir / "branch_train.pt", weights_only=True)
    ood = torch.load(d_dir / "branch_comp_ood.pt", weights_only=True)

    id_set = set(ID_RULE_IDS)
    comp_set = set(COMP_OOD_RULE_IDS)

    # Zero OOD leakage in branch_train
    assert all(int(c) in ID_GUARD_CINDS for c in tr["guard_c_idx"].tolist())
    assert all(int(q) in ID_GUARD_QUANTS for q in tr["guard_quant"].tolist())
    assert all(int(r) in id_set for r in tr["then_rule"].tolist())
    assert all(int(r) in id_set for r in tr["else_rule"].tolist())

    # OOD split uses held-out guard / COMP_OOD rules and balanced True/False
    for i in range(min(30, len(ood["guard_c_idx"]))):
        assert int(ood["then_rule"][i]) in comp_set and int(ood["else_rule"][i]) in comp_set
        in_ood_guard = int(ood["guard_c_idx"][i]) in OOD_GUARD_CINDS or int(ood["guard_quant"][i]) == GUARD_FORALL
        assert in_ood_guard

    for ds in (tr, ood):
        for i in range(min(20, len(ds["guard_c_idx"]))):
            sg = ds["support_guard_val"][i].numpy()
            assert int((sg == 1).sum()) == 4 and int((sg == 0).sum()) == 4
            sx = ds["support_x"][i].numpy()
            sy = ds["support_y"][i].numpy()
            se = ds["support_edges"][i].numpy()
            sm = ds["support_mask"][i].numpy()
            assert not find_consistent_single_rules(sx, sy, se, sm)
            gc = int(ds["guard_c_idx"][i])
            gq = int(ds["guard_quant"][i])
            tr_r = int(ds["then_rule"][i])
            el_r = int(ds["else_rule"][i])
            for k in range(sx.shape[0]):
                y_gt, g_gt = apply_if_branch_gt(gc, gq, tr_r, el_r, sx[k], se[k], sm[k])
                assert g_gt == bool(sg[k])
                assert np.array_equal(y_gt, sy[k])


def test_loop_extrap_ood_exact_iters_and_cycle_safety() -> None:
    d_dir = Path("data_graph/phase7")
    l_id = torch.load(d_dir / "loop_test_id.pt", weights_only=True)
    l_ex = torch.load(d_dir / "loop_extrap_ood.pt", weights_only=True)
    cyc = torch.load(d_dir / "loop_cycle_safety.pt", weights_only=True)

    # loop_extrap_ood: support strictly 2..4 iters, query strictly 5..8 iters
    assert int(l_ex["support_iters"].min()) >= 2 and int(l_ex["support_iters"].max()) <= 4
    assert int(l_ex["query_iters"].min()) >= 5 and int(l_ex["query_iters"].max()) <= 8

    for ds, mn, mx in ((l_id, 1, 4), (l_ex, 5, 8)):
        for i in range(min(25, len(ds["body_rule"]))):
            gc = int(ds["guard_c_idx"][i])
            gq = int(ds["guard_quant"][i])
            br = int(ds["body_rule"][i])
            if int(ds["loop_family"][i]) != 5:
                assert not find_consistent_single_rules(
                    ds["support_x"][i].numpy(),
                    ds["support_y"][i].numpy(),
                    ds["support_edges"][i].numpy(),
                    ds["support_mask"][i].numpy(),
                )
            for q in range(ds["query_x"].shape[1]):
                y_gt, n_it, st = apply_while_loop_gt(
                    gc,
                    gq,
                    br,
                    ds["query_x"][i, q].numpy(),
                    ds["query_edges"][i, q].numpy(),
                    ds["query_mask"][i, q].numpy(),
                    max_iter=12,
                    stop_on_fixed_point=(gq == GUARD_NOT_FIXED_POINT),
                )
                assert st == "OK"
                assert mn <= n_it <= mx
                assert n_it == int(ds["query_iters"][i, q])
                assert np.array_equal(y_gt, ds["query_y"][i, q].numpy())

    # 100% cycle halt
    for i in range(len(cyc["body_rule"])):
        _, _, st = apply_while_loop_gt(
            int(cyc["guard_c_idx"][i]),
            int(cyc["guard_quant"][i]),
            int(cyc["body_rule"][i]),
            cyc["nodes"][i].numpy(),
            cyc["edges"][i].numpy(),
            cyc["node_mask"][i].numpy(),
            max_iter=10,
            stop_on_fixed_point=True,
        )
        assert st == "CYCLE_HALT"


def test_plan_horizon_6_8_non_trivial_reachability() -> None:
    d_dir = Path("data_graph/phase7")
    pl = torch.load(d_dir / "plan_horizon_6_8.pt", weights_only=True)
    assert int(pl["n_steps"].min()) == 6 and int(pl["n_steps"].max()) == 8
    for i in range(min(30, len(pl["n_steps"]))):
        L = int(pl["n_steps"][i])
        seq = [int(r) for r in pl["rule_seq"][i, :L].tolist()]
        xs = pl["x_start"][i].numpy()
        xg = pl["x_goal"][i].numpy()
        ed = pl["edges"][i].numpy()
        mk = pl["node_mask"][i].numpy()
        y, mids = apply_rule_sequence(seq, xs, ed, mk)
        assert np.array_equal(y, xg)
        assert not np.array_equal(xs, xg)
        prev = xs
        for m in mids:
            assert not np.array_equal(m, prev)
            prev = m
