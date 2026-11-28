"""Phase 7 (Task 7-1): Algorithmic Thinking benchmark generator & oracle (`env_graph/algo_world.py`).

Generates zero-leakage datasets in `data_graph/phase7/` for:
- 7A (`IfBranch`): Board-level quantifier guards (`EXISTS, FORALL, COUNT_GE2, NOT_EXISTS`)
  with balanced non-degenerate `K=8` support boards & strict ID vs `COMP_OOD` split.
- 7B (`WhileLoop`): Iterative fixed-point propagation & guarded non-fixed-point loops
  (`loop_id`: 2-4 iters; `loop_extrap_ood`: train/support 2-4 iters -> query 5-8 iters)
  plus cyclic infinite-loop safety traps (`CYCLE_HALT`).
- 7C (`PlanHorizon` + `AlgoContra`): 6-8 step goal-reaching puzzles (both general causal chains
  and Phase 6 AutoMacro-aligned sequences) + contradictory episodes across all 3 families.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from env_graph.concept_world import (
    ATTR_CARD,
    ATTR_ENERGY,
    ATTR_KIND,
    ATTR_STATE,
    ATTR_TAG,
    MAX_ENTITIES,
    MIN_ENTITIES,
    NUM_ATTRS,
    NUM_EDGE_TYPES,
    sample_random_graph,
)
from env_graph.multistep import (
    _sample_contradictory_2step,
    apply_rule_sequence,
    has_consistent_two_step,
    is_causal_pair,
    rule_writes_attr,
)
from env_graph.rules import (
    ALL_CONDITIONS,
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    _eval_condition_scalar,
    apply_known_rule,
    decode_known_rule,
    find_consistent_single_rules,
)

GUARD_EXISTS = 0
GUARD_FORALL = 1
GUARD_COUNT_GE2 = 2
GUARD_NOT_EXISTS = 3
GUARD_NOT_FIXED_POINT = 4
NUM_GUARD_QUANTS = 5

GUARD_QUANT_NAMES: tuple[str, ...] = (
    "EXISTS",
    "FORALL",
    "COUNT_GE2",
    "NOT_EXISTS",
    "NOT_FIXED_POINT",
)

# Condition split for BoardGuard (condition 0 = "all" is trivial, excluded from branch guards)
ID_GUARD_CINDS: tuple[int, ...] = tuple(range(1, 15))   # kind, state, in_edge=1..4, out_edge=1..2
OOD_GUARD_CINDS: tuple[int, ...] = tuple(range(15, 20)) # out_edge=3..4, has_active_parent, high_degree, isolated

ID_GUARD_QUANTS: tuple[int, ...] = (GUARD_EXISTS, GUARD_COUNT_GE2, GUARD_NOT_EXISTS)
ALL_BRANCH_QUANTS: tuple[int, ...] = (GUARD_EXISTS, GUARD_FORALL, GUARD_COUNT_GE2, GUARD_NOT_EXISTS)


def eval_cond_mask_gt(
    c_idx: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Evaluate scalar condition `c_idx` (0..19) across all nodes -> `(N,)` bool."""
    cf, cp = ALL_CONDITIONS[int(c_idx)]
    N = nodes.shape[0]
    m_bool = node_mask.astype(bool)
    active = [i for i in range(N) if m_bool[i]]
    out = np.zeros((N,), dtype=bool)
    for v in active:
        out[v] = _eval_condition_scalar(cf, cp, v, nodes, edges, active)
    return out


def eval_board_guard_gt(
    guard_c_idx: int,
    guard_quant: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> bool:
    """Evaluate board-level quantifier guard on `(nodes, edges, node_mask)`."""
    if guard_quant == GUARD_NOT_FIXED_POINT:
        return True
    m_bool = node_mask.astype(bool)
    if not m_bool.any():
        return False
    cm = eval_cond_mask_gt(guard_c_idx, nodes, edges, m_bool)
    cnt = int(cm[m_bool].sum())
    act = int(m_bool.sum())
    if guard_quant == GUARD_EXISTS:
        return cnt >= 1
    if guard_quant == GUARD_FORALL:
        return cnt == act
    if guard_quant == GUARD_COUNT_GE2:
        return cnt >= 2
    if guard_quant == GUARD_NOT_EXISTS:
        return cnt == 0
    raise ValueError(f"Unknown guard_quant={guard_quant}")


def apply_if_branch_gt(
    guard_c_idx: int,
    guard_quant: int,
    then_rule: int,
    else_rule: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Execute GT `IfBranch` on one board -> `(next_nodes, branch_taken)`."""
    g_val = eval_board_guard_gt(guard_c_idx, guard_quant, nodes, edges, node_mask)
    r = int(then_rule if g_val else else_rule)
    return apply_known_rule(r, nodes, edges, node_mask), g_val


def apply_while_loop_gt(
    guard_c_idx: int,
    guard_quant: int,
    body_rule: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
    max_iter: int = 12,
    stop_on_fixed_point: bool = True,
) -> tuple[np.ndarray, int, str]:
    """Execute GT `WhileLoop` with cycle detection -> `(final_nodes, n_iters, status)`."""
    m_bool = node_mask.astype(bool)
    cur = np.where(m_bool[:, None], nodes, 0).astype(np.int64, copy=True)
    visited: set[bytes] = {cur.tobytes()}
    iters = 0
    for _ in range(int(max_iter)):
        if guard_quant != GUARD_NOT_FIXED_POINT:
            if not eval_board_guard_gt(guard_c_idx, guard_quant, cur, edges, m_bool):
                return cur, iters, "OK"
        nxt = apply_known_rule(int(body_rule), cur, edges, m_bool)
        if stop_on_fixed_point and np.array_equal(nxt, cur):
            return cur, iters, "OK"
        key = nxt.tobytes()
        if key in visited:
            return cur, iters + 1, "CYCLE_HALT"
        visited.add(key)
        cur = nxt
        iters += 1
        if guard_quant != GUARD_NOT_FIXED_POINT:
            if not eval_board_guard_gt(guard_c_idx, guard_quant, cur, edges, m_bool):
                return cur, iters, "OK"
    return cur, iters, "MAX_ITER_HALT"


def _force_graph_for_guard(
    rng: np.random.Generator,
    c_idx: int,
    quant: int,
    want_true: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a graph guaranteeing `eval_board_guard_gt(c_idx, quant) == want_true`."""
    cf, cp = ALL_CONDITIONS[int(c_idx)]
    # Fast rejection first for easy conditions
    if quant != GUARD_FORALL:
        for _ in range(36):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.20, 0.45))
            if eval_board_guard_gt(c_idx, quant, g.nodes, g.edges, g.node_mask) == want_true:
                return g.nodes, g.edges, g.node_mask

    # Constructive guarantee when rejection didn't hit quickly (especially FORALL, COUNT_GE2, NOT_EXISTS, out_edge=3/4)
    g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.18, 0.40))
    nodes = g.nodes.copy()
    edges = g.edges.copy()
    mask = g.node_mask.copy()
    active = [i for i in range(MAX_ENTITIES) if mask[i]]

    def _set_node_match(v: int, flag: bool) -> None:
        if cf == "kind":
            nodes[v, ATTR_KIND] = int(cp) if flag else (int(cp) + 1 + int(rng.integers(0, 3))) % ATTR_CARD
        elif cf == "state":
            nodes[v, ATTR_STATE] = int(cp) if flag else (int(cp) + 1 + int(rng.integers(0, 3))) % ATTR_CARD
        elif cf == "in_edge":
            e = int(cp)
            others = [u for u in active if u != v]
            if flag and others:
                u = int(others[int(rng.integers(0, len(others)))])
                edges[u, v] = e
            else:
                for u in others:
                    if edges[u, v] == e:
                        edges[u, v] = 0
        elif cf == "out_edge":
            e = int(cp)
            others = [w for w in active if w != v]
            if flag and others:
                w = int(others[int(rng.integers(0, len(others)))])
                edges[v, w] = e
            else:
                for w in others:
                    if edges[v, w] == e:
                        edges[v, w] = 0
        elif cf == "struct":
            others = [u for u in active if u != v]
            if cp == "has_active_parent":
                if flag and others:
                    u = int(others[0])
                    edges[u, v] = int(rng.integers(1, NUM_EDGE_TYPES))
                    nodes[u, ATTR_STATE] = 1
                else:
                    for u in others:
                        if edges[u, v] > 0 and nodes[u, ATTR_STATE] == 1:
                            nodes[u, ATTR_STATE] = 0
            elif cp == "high_degree":
                if flag and len(others) >= 3:
                    deg = sum(1 for u in others if edges[u, v] > 0) + sum(1 for w in others if edges[v, w] > 0)
                    for u in others:
                        if deg >= 3:
                            break
                        if edges[u, v] == 0:
                            edges[u, v] = int(rng.integers(1, NUM_EDGE_TYPES))
                            deg += 1
                else:
                    kept = 0
                    for u in others:
                        if edges[u, v] > 0:
                            if kept < 1:
                                kept += 1
                            else:
                                edges[u, v] = 0
                    for w in others:
                        if edges[v, w] > 0:
                            if kept < 2:
                                kept += 1
                            else:
                                edges[v, w] = 0
            elif cp == "isolated":
                if flag:
                    for u in others:
                        edges[u, v] = 0
                        edges[v, u] = 0
                elif others:
                    u = int(others[0])
                    edges[u, v] = int(rng.integers(1, NUM_EDGE_TYPES))

    if quant == GUARD_FORALL:
        if want_true:
            for v in active:
                _set_node_match(v, True)
        else:
            for v in active[:-1]:
                if rng.random() < 0.7:
                    _set_node_match(v, True)
            _set_node_match(active[-1], False)
    elif quant == GUARD_NOT_EXISTS:
        if want_true:
            for v in active:
                _set_node_match(v, False)
        else:
            k_pick = int(rng.integers(1, min(3, len(active)) + 1))
            for v in rng.choice(active, size=k_pick, replace=False):
                _set_node_match(int(v), True)
    elif quant == GUARD_COUNT_GE2:
        if want_true:
            picks = rng.choice(active, size=min(len(active), int(rng.integers(2, 4))), replace=False)
            for v in picks:
                _set_node_match(int(v), True)
        else:
            for v in active:
                _set_node_match(v, False)
            if rng.random() < 0.5 and active:
                _set_node_match(int(active[0]), True)
    else:  # GUARD_EXISTS
        if want_true:
            _set_node_match(int(rng.choice(active)), True)
        else:
            for v in active:
                _set_node_match(v, False)

    if eval_board_guard_gt(c_idx, quant, nodes, edges, mask) == want_true:
        return nodes, edges, mask
    # Ultimate retry fallback
    for _ in range(100):
        g2 = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.44))
        if eval_board_guard_gt(c_idx, quant, g2.nodes, g2.edges, g2.node_mask) == want_true:
            return g2.nodes, g2.edges, g2.node_mask
    raise RuntimeError(f"Could not satisfy guard c={c_idx} quant={quant} want={want_true}")


def _sample_branch_episode(
    rng: np.random.Generator,
    guard_c_inds: tuple[int, ...],
    guard_quants: tuple[int, ...],
    rule_pool: tuple[int, ...],
    support_k: int = 8,
    query_k: int = 4,
) -> dict:
    """Sample balanced, non-degenerate `IfBranch` episode."""
    half_s = support_k // 2
    half_q = query_k // 2
    for _ in range(400):
        gc = int(guard_c_inds[int(rng.integers(0, len(guard_c_inds)))])
        gq = int(guard_quants[int(rng.integers(0, len(guard_quants)))])
        r_then = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
        r_else = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
        if r_then == r_else:
            continue
        # Skip guaranteed-empty combinations when guard forces all nodes isolated
        if gc == 19 and gq == GUARD_FORALL:
            sp_t = decode_known_rule(r_then)
            if sp_t["cond_family"] in ("in_edge", "out_edge"):
                continue

        # Avoid trivial action identity on both branches having identical delta everywhere
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        sg_l = []
        ok = True
        diff_then_vs_else_true = 0
        diff_then_vs_else_false = 0

        for idx_b in range(support_k):
            want = idx_b < half_s
            hit = False
            for _t in range(28):
                try:
                    x, e, m = _force_graph_for_guard(rng, gc, gq, want)
                except RuntimeError:
                    break
                yt = apply_known_rule(r_then, x, e, m)
                ye = apply_known_rule(r_else, x, e, m)
                y = yt if want else ye
                if np.any(y != x):
                    if want and np.any(yt != ye):
                        diff_then_vs_else_true += 1
                    if (not want) and np.any(yt != ye):
                        diff_then_vs_else_false += 1
                    sx_l.append(x)
                    sy_l.append(y)
                    se_l.append(e)
                    sm_l.append(m)
                    sg_l.append(int(want))
                    hit = True
                    break
            if not hit:
                ok = False
                break

        if not ok or diff_then_vs_else_true < 2 or diff_then_vs_else_false < 2:
            continue

        sx = np.stack(sx_l)
        sy = np.stack(sy_l)
        se = np.stack(se_l)
        sm = np.stack(sm_l)
        sg = np.array(sg_l, dtype=np.int64)

        # Ensure neither single rule nor 2-step flat rule explains all K support boards
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        if has_consistent_two_step(sx, sy, se, sm):
            continue

        # Sample Q=4 balanced query boards (2 True, 2 False)
        qx_l, qy_l, qe_l, qm_l, qg_l = [], [], [], [], []
        ok_q = True
        for iq in range(query_k):
            want_q = iq < half_q
            hit_q = False
            for _t in range(28):
                try:
                    x, e, m = _force_graph_for_guard(rng, gc, gq, want_q)
                except RuntimeError:
                    break
                y = apply_known_rule(r_then if want_q else r_else, x, e, m)
                if np.any(y != x):
                    qx_l.append(x)
                    qy_l.append(y)
                    qe_l.append(e)
                    qm_l.append(m)
                    qg_l.append(int(want_q))
                    hit_q = True
                    break
            if not hit_q:
                ok_q = False
                break
        if not ok_q:
            continue

        s_perm = rng.permutation(support_k)
        q_perm = rng.permutation(query_k)
        return {
            "support_x": sx[s_perm],
            "support_y": sy[s_perm],
            "support_edges": se[s_perm],
            "support_mask": sm[s_perm],
            "support_guard_val": sg[s_perm],
            "query_x": np.stack(qx_l)[q_perm],
            "query_y": np.stack(qy_l)[q_perm],
            "query_edges": np.stack(qe_l)[q_perm],
            "query_mask": np.stack(qm_l)[q_perm],
            "query_guard_val": np.array(qg_l, dtype=np.int64)[q_perm],
            "guard_c_idx": gc,
            "guard_quant": gq,
            "then_rule": r_then,
            "else_rule": r_else,
            "is_contra": 0,
        }
    raise RuntimeError("Failed sampling branch episode")


def _build_chain_loop_board(
    rng: np.random.Generator,
    family: int,
    param: int,
    target_iters: int,
    board_n: int | None = None,
    seed_val: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Construct a clean propagation board with exact `target_iters` steps to fixed point.

    Returns `(nodes, edges, node_mask, final_y, guard_c, guard_quant, body_rule)`.
    All `body_rule`s belong to `ID_RULE_IDS`. Multi-value `seed_val` eliminates 1-step
    constant-action shortcuts across `K` support boards.
    """
    chain_len = int(target_iters)
    cap_n = max(MAX_ENTITIES, chain_len + 2) if board_n is None else int(board_n)
    low_n = max(MIN_ENTITIES, chain_len + 3 if cap_n >= chain_len + 3 else chain_len + 1)
    n_active = cap_n if low_n >= cap_n else int(rng.integers(low_n, cap_n + 1))
    nodes = np.zeros((cap_n, NUM_ATTRS), dtype=np.int64)
    edges = np.zeros((cap_n, cap_n), dtype=np.int64)
    mask = np.zeros((cap_n,), dtype=bool)
    mask[:n_active] = True

    nodes[:n_active] = rng.integers(0, ATTR_CARD, size=(n_active, NUM_ATTRS), dtype=np.int64)

    perm = rng.permutation(n_active)
    chain = [int(perm[i]) for i in range(chain_len + 1)]
    decoys = [int(perm[i]) for i in range(chain_len + 1, n_active)]

    if family == 0:
        # has_active_parent (17) -> set_state:1 (1)
        body_rule = 17 * 14 + 1
        nodes[chain[0], ATTR_STATE] = 1
        for v in chain[1:]:
            nodes[v, ATTR_STATE] = int(rng.choice([0, 2, 3]))
        for v in decoys:
            nodes[v, ATTR_STATE] = int(rng.choice([0, 2, 3]))
        for i in range(chain_len):
            edges[chain[i], chain[i + 1]] = int(rng.integers(1, NUM_EDGE_TYPES))
        if len(decoys) >= 2:
            edges[decoys[0], decoys[1]] = int(rng.integers(1, NUM_EDGE_TYPES))
        for d in decoys:
            if rng.random() < 0.35 and len(decoys) > 1:
                d2 = int(rng.choice(decoys))
                if d2 != d:
                    edges[d, d2] = int(rng.integers(1, NUM_EDGE_TYPES))
        gc, gq = 0, GUARD_NOT_FIXED_POINT

    elif family == 1:
        # in_edge=e (9..12) -> copy_in_tag (12)
        e = int(param)
        sv = int(rng.integers(0, 3)) if seed_val is None else (int(seed_val) % 3)
        body_rule = (9 + (e - 1)) * 14 + 12
        nodes[chain[0], ATTR_TAG] = sv
        for v in chain[1:]:
            nodes[v, ATTR_TAG] = 3
        for v in decoys:
            nodes[v, ATTR_TAG] = int(rng.choice([2, 3]))
        for i in range(chain_len):
            edges[chain[i], chain[i + 1]] = e
        if len(decoys) >= 2:
            edges[decoys[0], decoys[1]] = int(rng.choice([x for x in range(1, NUM_EDGE_TYPES) if x != e]))
        for d in decoys:
            if rng.random() < 0.3 and decoys:
                d2 = int(rng.choice(decoys))
                if d2 != d:
                    edges[d, d2] = int(rng.choice([x for x in range(1, NUM_EDGE_TYPES) if x != e]))
        gc, gq = 0, GUARD_NOT_FIXED_POINT

    elif family == 2:
        # out_edge=e (13..16) -> copy_out_state (13)
        e = int(param)
        sv = 1 + (int(rng.integers(0, 3)) if seed_val is None else (int(seed_val) % 3))
        body_rule = (13 + (e - 1)) * 14 + 13
        nodes[chain[0], ATTR_STATE] = sv
        for v in chain[1:]:
            nodes[v, ATTR_STATE] = 0
        for v in decoys:
            nodes[v, ATTR_STATE] = int(rng.choice([0, 1]))
        for i in range(chain_len):
            edges[chain[i + 1], chain[i]] = e
        if len(decoys) >= 2:
            edges[decoys[0], decoys[1]] = int(rng.choice([x for x in range(1, NUM_EDGE_TYPES) if x != e]))
        for d in decoys:
            if rng.random() < 0.3 and decoys:
                d2 = int(rng.choice(decoys))
                if d2 != d:
                    edges[d, d2] = int(rng.choice([x for x in range(1, NUM_EDGE_TYPES) if x != e]))
        gc, gq = 0, GUARD_NOT_FIXED_POINT

    elif family == 3:
        # kind=k (1..4) -> copy_in_tag (12)
        k = int(param)
        sv = int(rng.integers(0, 3)) if seed_val is None else (int(seed_val) % 3)
        other_ks = [x for x in range(ATTR_CARD) if x != k]
        body_rule = (1 + k) * 14 + 12
        nodes[chain[0], ATTR_KIND] = int(rng.choice(other_ks))
        nodes[chain[0], ATTR_TAG] = sv
        for v in chain[1:]:
            nodes[v, ATTR_KIND] = k
            nodes[v, ATTR_TAG] = 3
        for v in decoys:
            nodes[v, ATTR_KIND] = int(rng.choice(other_ks))
        for i in range(chain_len):
            edges[chain[i], chain[i + 1]] = int(rng.integers(1, NUM_EDGE_TYPES))
        gc, gq = 0, GUARD_NOT_FIXED_POINT

    else:
        # kind=k (1..4) -> copy_out_state (13)
        k = int(param)
        sv = 1 + (int(rng.integers(0, 3)) if seed_val is None else (int(seed_val) % 3))
        other_ks = [x for x in range(ATTR_CARD) if x != k]
        body_rule = (1 + k) * 14 + 13
        nodes[chain[0], ATTR_KIND] = int(rng.choice(other_ks))
        nodes[chain[0], ATTR_STATE] = sv
        for v in chain[1:]:
            nodes[v, ATTR_KIND] = k
            nodes[v, ATTR_STATE] = 0
        for v in decoys:
            nodes[v, ATTR_KIND] = int(rng.choice(other_ks))
        for i in range(chain_len):
            edges[chain[i + 1], chain[i]] = int(rng.integers(1, NUM_EDGE_TYPES))
        gc, gq = 0, GUARD_NOT_FIXED_POINT

    final_y, n_it, st = apply_while_loop_gt(gc, gq, body_rule, nodes, edges, mask, max_iter=12, stop_on_fixed_point=True)
    if st != "OK" or n_it != target_iters:
        raise RuntimeError(f"Chain loop mismatch: fam={family}, target={target_iters}, got={n_it}, status={st}")
    return nodes, edges, mask, final_y, gc, gq, body_rule


def _build_guarded_cycle_loop_board(
    rng: np.random.Generator,
    target_k: int,
    target_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Construct `While(NOT_EXISTS(kind == target_k)) { all -> shift_kind:1 }` taking `target_iters` (1..3)."""
    n_active = int(rng.integers(MIN_ENTITIES, MAX_ENTITIES + 1))
    nodes = np.zeros((MAX_ENTITIES, NUM_ATTRS), dtype=np.int64)
    mask = np.zeros((MAX_ENTITIES,), dtype=bool)
    mask[:n_active] = True
    nodes[:n_active] = rng.integers(0, ATTR_CARD, size=(n_active, NUM_ATTRS), dtype=np.int64)
    g = sample_random_graph(rng, n_active, n_active, edge_prob_range=(0.20, 0.40))
    nodes[:n_active] = g.nodes[:n_active]
    edges = g.edges.copy()
    mask = g.node_mask.copy()

    # Ensure target_k appears at step `target_iters`, and not before!
    # Under `shift_kind:1`, kind at t=0 is `(target_k - target_iters) % 4` at anchor node v0;
    # other nodes cannot hit `target_k` before `target_iters`, so assign kinds in `(target_k - target_iters - d) % 4` (`d in {0, 1}` if target_iters+d < 4)
    allowed_init = [(target_k - target_iters - d) % ATTR_CARD for d in range(max(1, ATTR_CARD - target_iters))]
    active = [i for i in range(MAX_ENTITIES) if mask[i]]
    v_anchor = int(active[0])
    nodes[v_anchor, ATTR_KIND] = (target_k - target_iters) % ATTR_CARD
    for v in active[1:]:
        nodes[v, ATTR_KIND] = int(rng.choice(allowed_init))

    gc = 1 + int(target_k)
    gq = GUARD_NOT_EXISTS
    body_rule = 0 * 14 + 10  # all -> shift_kind:1
    final_y, n_it, st = apply_while_loop_gt(gc, gq, body_rule, nodes, edges, mask, max_iter=10, stop_on_fixed_point=False)
    if st != "OK" or n_it != target_iters:
        raise RuntimeError(f"Guarded loop mismatch: target={target_iters}, got={n_it}, status={st}")
    return nodes, edges, mask, final_y, gc, gq, body_rule


def _sample_loop_episode(
    rng: np.random.Generator,
    family: int,
    param: int,
    sup_iter_range: tuple[int, int] = (2, 4),
    qry_iter_range: tuple[int, int] = (2, 4),
    support_k: int = 6,
    query_k: int = 4,
) -> dict:
    """Sample a `WhileLoop` episode guaranteeing zero 1-step constant shortcuts."""
    for _try in range(40):
        sx_l, sy_l, se_l, sm_l, si_l = [], [], [], [], []
        gc, gq, body_rule = 0, GUARD_NOT_FIXED_POINT, 0
        sv_perm = [int(v) for v in rng.permutation(3)]
        for k_i in range(support_k):
            if family != 5 and k_i < 2 and sup_iter_range[1] >= 4:
                it_s = 4  # ensure multiple 4-step supports so max_steps=3 cannot match by unrolling
            else:
                it_s = int(rng.integers(sup_iter_range[0], sup_iter_range[1] + 1))
            if family == 5:
                x, e, m, y, gc, gq, body_rule = _build_guarded_cycle_loop_board(rng, param, it_s)
            else:
                x, e, m, y, gc, gq, body_rule = _build_chain_loop_board(
                    rng, family, param, it_s, seed_val=sv_perm[k_i % 3]
                )
            sx_l.append(x)
            sy_l.append(y)
            se_l.append(e)
            sm_l.append(m)
            si_l.append(it_s)

        sx = np.stack(sx_l)
        sy = np.stack(sy_l)
        se = np.stack(se_l)
        sm = np.stack(sm_l)
        if family != 5 and find_consistent_single_rules(sx, sy, se, sm):
            continue

        qx_l, qy_l, qe_l, qm_l, qi_l = [], [], [], [], []
        q_cap_n = max(MAX_ENTITIES, qry_iter_range[1] + 2)
        for q_i in range(query_k):
            it_q = int(rng.integers(qry_iter_range[0], qry_iter_range[1] + 1))
            if family == 5:
                x, e, m, y, gc, gq, body_rule = _build_guarded_cycle_loop_board(rng, param, it_q)
            else:
                x, e, m, y, gc, gq, body_rule = _build_chain_loop_board(
                    rng, family, param, it_q, board_n=q_cap_n, seed_val=sv_perm[q_i % 3]
                )
            qx_l.append(x)
            qy_l.append(y)
            qe_l.append(e)
            qm_l.append(m)
            qi_l.append(it_q)

        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "support_iters": np.array(si_l, dtype=np.int64),
            "query_x": np.stack(qx_l),
            "query_y": np.stack(qy_l),
            "query_edges": np.stack(qe_l),
            "query_mask": np.stack(qm_l),
            "query_iters": np.array(qi_l, dtype=np.int64),
            "guard_c_idx": gc,
            "guard_quant": gq,
            "body_rule": body_rule,
            "loop_family": family,
            "is_contra": 0,
        }
    raise RuntimeError(f"Failed sampling non-degenerate loop episode fam={family} param={param}")


def _sample_cycle_safety_cases(rng: np.random.Generator, n_cases: int = 40) -> dict[str, torch.Tensor]:
    """Generate cyclic loop specifications guaranteed to trigger `CYCLE_HALT`."""
    x_l, e_l, m_l, gc_l, gq_l, br_l = [], [], [], [], [], []
    cyclic_bodies = (
        0 * 14 + 8,   # all -> inc_energy:1 (period 4)
        0 * 14 + 10,  # all -> shift_kind:1 (period 4)
        0 * 14 + 9,   # all -> inc_energy:2 (period 2)
        0 * 14 + 11,  # all -> shift_kind:2 (period 2)
    )
    for idx in range(n_cases):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.20, 0.40))
        br = int(cyclic_bodies[idx % len(cyclic_bodies)])
        gc, gq = 0, GUARD_NOT_FIXED_POINT
        _, _, st = apply_while_loop_gt(gc, gq, br, g.nodes, g.edges, g.node_mask, max_iter=10, stop_on_fixed_point=True)
        assert st == "CYCLE_HALT", f"Expected CYCLE_HALT, got {st}"
        x_l.append(g.nodes)
        e_l.append(g.edges)
        m_l.append(g.node_mask)
        gc_l.append(gc)
        gq_l.append(gq)
        br_l.append(br)
    return {
        "nodes": torch.from_numpy(np.stack(x_l)).long(),
        "edges": torch.from_numpy(np.stack(e_l)).long(),
        "node_mask": torch.from_numpy(np.stack(m_l)).bool(),
        "guard_c_idx": torch.tensor(gc_l, dtype=torch.long),
        "guard_quant": torch.tensor(gq_l, dtype=torch.long),
        "body_rule": torch.tensor(br_l, dtype=torch.long),
    }


def _sample_plan_episode(
    rng: np.random.Generator,
    len_range: tuple[int, int],
    macro_pairs: list[tuple[int, int]] | None = None,
    n_macros_use: int = 0,
    rule_pool: tuple[int, ...] = ID_RULE_IDS,
    max_seq_len: int = 8,
) -> dict:
    """Sample a multi-step `(x_start -> x_goal)` puzzle with every intermediate step non-noop."""
    id_list = list(rule_pool)
    for _ in range(400):
        L = int(rng.integers(len_range[0], len_range[1] + 1))
        seq: list[int] = []
        if macro_pairs and n_macros_use > 0:
            chosen_m = [macro_pairs[int(rng.integers(0, len(macro_pairs)))] for _ in range(n_macros_use)]
            parts: list[list[int]] = [[r1, r2] for r1, r2 in chosen_m]
            rem = L - 2 * len(parts)
            for _ in range(max(0, rem)):
                parts.append([int(id_list[int(rng.integers(0, len(id_list)))])])
            perm_idx = rng.permutation(len(parts))
            for pi in perm_idx:
                seq.extend(parts[int(pi)])
            seq = seq[:L]
        else:
            # Mix causal extensions so steps actually build on each other
            cur_r = int(id_list[int(rng.integers(0, len(id_list)))])
            seq.append(cur_r)
            while len(seq) < L:
                nxt_cands = [r for r in id_list if r != seq[-1]]
                if rng.random() < 0.45:
                    causal_c = [r for r in nxt_cands if is_causal_pair(seq[-1], r)]
                    if causal_c:
                        nxt_cands = causal_c
                cand = int(nxt_cands[int(rng.integers(0, len(nxt_cands)))])
                seq.append(cand)

        if len(seq) != L:
            continue

        for _try_g in range(18):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
            y, mids = apply_rule_sequence(seq, g.nodes, g.edges, g.node_mask)
            prev = g.nodes
            all_changed = True
            for mj in mids:
                if not np.any(mj != prev):
                    all_changed = False
                    break
                prev = mj
            if not all_changed:
                continue
            if not np.any(y != g.nodes):
                continue
            # Ensure not solvable in 1 or 2 steps
            sx = g.nodes[None, :, :]
            sy = y[None, :, :]
            se = g.edges[None, :, :]
            sm = g.node_mask[None, :]
            if find_consistent_single_rules(sx, sy, se, sm):
                continue
            if L >= 4 and has_consistent_two_step(sx, sy, se, sm):
                continue
            seq_pad = list(seq) + [-1] * (max_seq_len - L)
            mids_arr = np.stack([g.nodes] + list(mids) + [y] * (max_seq_len - L), axis=0)[: max_seq_len + 1]
            return {
                "x_start": g.nodes,
                "x_goal": y,
                "edges": g.edges,
                "node_mask": g.node_mask,
                "rule_seq": np.array(seq_pad, dtype=np.int64),
                "traj_nodes": mids_arr,
                "n_steps": L,
                "used_macros": int(macro_pairs is not None and n_macros_use > 0),
                "is_contra": 0,
            }
    raise RuntimeError(f"Failed sampling plan episode len_range={len_range}")


def _sample_algo_contra(rng: np.random.Generator) -> tuple[dict, dict]:
    """Generate contradictory episodes: `branch_loop_contra` (60/2*2) & `plan_contra` (20).

    Returns `(sup_contra_dict, plan_contra_dict)`.
    """
    # Support-based contradictions (incompatible transforms across K=8 or impossible single-board random targets)
    bl_eps = []
    for k_type in range(40):
        cc = _sample_contradictory_2step(rng, causal=(k_type % 2 == 0))
        # Expand K=3 contradiction to K=8 boards with conflicting node perturbations
        sx_list, sy_list, se_list, sm_list = [], [], [], []
        for bi in range(8):
            idx_s = bi % cc["support_x"].shape[0]
            bx = cc["support_x"][idx_s].copy()
            by = cc["support_y"][idx_s].copy()
            be = cc["support_edges"][idx_s].copy()
            bm = cc["support_mask"][idx_s].copy()
            if bi >= 3:
                act = np.flatnonzero(bm)
                v = int(act[bi % len(act)])
                by[v, :] = (by[v, :] + np.array([1 + (bi % 3), 2, 1 + (bi % 2), 3])) % ATTR_CARD
            sx_list.append(bx)
            sy_list.append(by)
            se_list.append(be)
            sm_list.append(bm)
        sx = np.stack(sx_list)
        sy = np.stack(sy_list)
        se = np.stack(se_list)
        sm = np.stack(sm_list)
        qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
        bl_eps.append({
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": qg.nodes,
            "query_y": qg.nodes,
            "query_edges": qg.edges,
            "query_mask": qg.node_mask,
            "contra_kind": 0 if k_type < 20 else 1,  # 0=branch, 1=loop
            "is_contra": 1,
        })

    # Plan contradictions: impossible goals (e.g. padded inactive nodes modified, or disconnected random full-board scramble with all attrs mutated on >6 nodes)
    pl_eps = []
    for _ in range(20):
        g = sample_random_graph(rng, 8, MAX_ENTITIES, edge_prob_range=(0.25, 0.40))
        # Apply random incompatible per-node multi-attribute mutations on EVERY active node
        xg = g.nodes.copy()
        for v in range(MAX_ENTITIES):
            if g.node_mask[v]:
                # Shift all 4 attributes independently per node with different offsets (unreachable by single/macro rules within 8 steps cleanly)
                xg[v, ATTR_KIND] = (xg[v, ATTR_KIND] + 1 + (v % 3)) % ATTR_CARD
                xg[v, ATTR_STATE] = (xg[v, ATTR_STATE] + 1 + ((v + 1) % 3)) % ATTR_CARD
                xg[v, ATTR_TAG] = (xg[v, ATTR_TAG] + 1 + ((v + 2) % 3)) % ATTR_CARD
                xg[v, ATTR_ENERGY] = (xg[v, ATTR_ENERGY] + 1 + ((v + 1) % 2)) % ATTR_CARD
        pl_eps.append({
            "x_start": g.nodes,
            "x_goal": xg,
            "edges": g.edges,
            "node_mask": g.node_mask,
            "rule_seq": np.full((8,), -1, dtype=np.int64),
            "n_steps": 8,
            "contra_kind": 2,
            "is_contra": 1,
        })

    return _pack_dict(bl_eps), _pack_dict(pl_eps)


def _pack_dict(items: list[dict]) -> dict[str, torch.Tensor]:
    out: dict[str, list] = {}
    for it in items:
        for k, v in it.items():
            out.setdefault(k, []).append(v)
    res: dict[str, torch.Tensor] = {}
    for k, lst in out.items():
        arr = np.asarray(lst)
        if arr.dtype == np.bool_:
            res[k] = torch.from_numpy(arr).bool()
        else:
            res[k] = torch.from_numpy(arr).long()
    return res


def generate_phase7_benchmark(
    seed: int = 20261124,
    phase6_macro_path: Path | None = Path("data_graph/phase6/meta_macros.pt"),
) -> dict[str, dict[str, torch.Tensor]]:
    """Build all Phase 7 zero-leakage train/val/ID/OOD datasets."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    macro_pairs: list[tuple[int, int]] | None = None
    if phase6_macro_path is not None and phase6_macro_path.exists():
        meta_m = torch.load(phase6_macro_path, map_location="cpu", weights_only=True)
        macro_pairs = [(int(r[0]), int(r[1])) for r in meta_m["macros"].tolist()]

    # --- 7A: IfBranch splits ---
    branch_train = [_sample_branch_episode(rng, ID_GUARD_CINDS, ID_GUARD_QUANTS, ID_RULE_IDS) for _ in range(1600)]
    branch_val = [_sample_branch_episode(rng, ID_GUARD_CINDS, ID_GUARD_QUANTS, ID_RULE_IDS) for _ in range(200)]
    branch_test_id = [_sample_branch_episode(rng, ID_GUARD_CINDS, ID_GUARD_QUANTS, ID_RULE_IDS) for _ in range(120)]
    # branch_comp_ood: unseen guards (OOD_GUARD_CINDS or GUARD_FORALL) + COMP_OOD_RULE_IDS mixed in then/else
    branch_comp_ood: list[dict] = []
    for k in range(120):
        if k % 3 == 0:
            gc_pool = OOD_GUARD_CINDS
            gq_pool = ID_GUARD_QUANTS
        elif k % 3 == 1:
            gc_pool = ID_GUARD_CINDS
            gq_pool = (GUARD_FORALL,)
        else:
            gc_pool = OOD_GUARD_CINDS
            gq_pool = (GUARD_FORALL, GUARD_EXISTS, GUARD_NOT_EXISTS)
        branch_comp_ood.append(_sample_branch_episode(rng, gc_pool, gq_pool, COMP_OOD_RULE_IDS))

    # --- 7B: WhileLoop splits ---
    def _loop_configs_id() -> list[tuple[int, int]]:
        cfgs = [(0, 0)]
        cfgs.extend((1, e) for e in (1, 2, 3))
        cfgs.extend((2, e) for e in (1, 2, 3))
        cfgs.extend((3, k) for k in (0, 1, 2))
        cfgs.extend((4, k) for k in (0, 1, 2))
        cfgs.extend((5, k) for k in (0, 1, 2))
        return cfgs

    def _loop_configs_ood_extrap() -> list[tuple[int, int]]:
        # Include both held-out params (e=4, k=3) and propagation chains for 5..8 iter
        cfgs = [(0, 0), (1, 4), (2, 4), (3, 3), (4, 3)]
        cfgs.extend((1, e) for e in (1, 2, 3, 4))
        cfgs.extend((2, e) for e in (1, 2, 3, 4))
        cfgs.extend((3, k) for k in (0, 1, 2, 3))
        cfgs.extend((4, k) for k in (0, 1, 2, 3))
        return cfgs

    id_cfgs = _loop_configs_id()
    ood_cfgs = _loop_configs_ood_extrap()

    def _gen_loops(n: int, cfgs: list[tuple[int, int]], sup_rng: tuple[int, int], qry_rng: tuple[int, int]) -> list[dict]:
        res = []
        for idx in range(n):
            fam, par = cfgs[idx % len(cfgs)]
            if fam == 5:
                s_r = (1, min(3, sup_rng[1]))
                q_r = (1, min(3, qry_rng[1]))
            else:
                s_r = sup_rng
                q_r = qry_rng
            res.append(_sample_loop_episode(rng, fam, par, sup_iter_range=s_r, qry_iter_range=q_r))
        return res

    loop_train = _gen_loops(1200, id_cfgs, (2, 4), (2, 4))
    loop_val = _gen_loops(150, id_cfgs, (2, 4), (2, 4))
    loop_test_id = _gen_loops(120, id_cfgs, (2, 4), (2, 4))
    # Support boards strictly 2..4 iters; Query boards strictly 5..8 iters!
    loop_extrap_ood = _gen_loops(120, ood_cfgs, (2, 4), (5, 8))
    loop_cycle_safety = _sample_cycle_safety_cases(rng, n_cases=40)

    # --- 7C: Plan splits ---
    plan_train = [_sample_plan_episode(rng, (2, 8), macro_pairs=None) for _ in range(2400)]
    plan_val = [_sample_plan_episode(rng, (4, 8), macro_pairs=None) for _ in range(200)]
    # plan_horizon_6_8: 60 macro-aligned + 60 general causal 6..8 step puzzles
    plan_h_macro = [
        _sample_plan_episode(rng, (6, 8), macro_pairs=macro_pairs, n_macros_use=3 if macro_pairs else 0)
        for _ in range(60)
    ]
    plan_h_gen = [_sample_plan_episode(rng, (6, 8), macro_pairs=None) for _ in range(60)]
    plan_horizon_6_8 = plan_h_macro + plan_h_gen

    algo_contra_sup, algo_contra_plan = _sample_algo_contra(rng)

    print(f"[7-1] All Phase 7 splits built in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "branch_train": _pack_dict(branch_train),
        "branch_val": _pack_dict(branch_val),
        "branch_test_id": _pack_dict(branch_test_id),
        "branch_comp_ood": _pack_dict(branch_comp_ood),
        "loop_train": _pack_dict(loop_train),
        "loop_val": _pack_dict(loop_val),
        "loop_test_id": _pack_dict(loop_test_id),
        "loop_extrap_ood": _pack_dict(loop_extrap_ood),
        "loop_cycle_safety": loop_cycle_safety,
        "plan_train": _pack_dict(plan_train),
        "plan_val": _pack_dict(plan_val),
        "plan_horizon_6_8": _pack_dict(plan_horizon_6_8),
        "algo_contra_sup": algo_contra_sup,
        "algo_contra_plan": algo_contra_plan,
    }


def generate_phase7_loops_only(seed: int = 20261124) -> dict[str, dict[str, torch.Tensor]]:
    """Regenerate strictly the 4 `loop_*` splits cleanly (~5s)."""
    rng = np.random.default_rng(seed + 7101)
    id_cfgs = [(0, 0)]
    id_cfgs.extend((1, e) for e in (1, 2, 3))
    id_cfgs.extend((2, e) for e in (1, 2, 3))
    id_cfgs.extend((3, k) for k in (0, 1, 2))
    id_cfgs.extend((4, k) for k in (0, 1, 2))
    id_cfgs.extend((5, k) for k in (0, 1, 2))

    ood_cfgs = [(0, 0), (1, 4), (2, 4), (3, 3), (4, 3)]
    ood_cfgs.extend((1, e) for e in (1, 2, 3, 4))
    ood_cfgs.extend((2, e) for e in (1, 2, 3, 4))
    ood_cfgs.extend((3, k) for k in (0, 1, 2, 3))
    ood_cfgs.extend((4, k) for k in (0, 1, 2, 3))

    def _gen(n: int, cfgs: list[tuple[int, int]], sup_rng: tuple[int, int], qry_rng: tuple[int, int]) -> list[dict]:
        res = []
        for idx in range(n):
            fam, par = cfgs[idx % len(cfgs)]
            if fam == 5:
                s_r, q_r = (1, min(3, sup_rng[1])), (1, min(3, qry_rng[1]))
            else:
                s_r, q_r = sup_rng, qry_rng
            res.append(_sample_loop_episode(rng, fam, par, sup_iter_range=s_r, qry_iter_range=q_r))
        return res

    return {
        "loop_train": _pack_dict(_gen(1200, id_cfgs, (2, 4), (2, 4))),
        "loop_val": _pack_dict(_gen(150, id_cfgs, (2, 4), (2, 4))),
        "loop_test_id": _pack_dict(_gen(120, id_cfgs, (2, 4), (2, 4))),
        "loop_extrap_ood": _pack_dict(_gen(120, ood_cfgs, (2, 4), (5, 8))),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data_graph/phase7"))
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--only-loops", action="store_true")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_phase7_loops_only(args.seed) if args.only_loops else generate_phase7_benchmark(args.seed)
    for name, data in splits.items():
        out_p = args.out_dir / f"{name}.pt"
        torch.save(data, out_p)
        first_v = next(iter(data.values()))
        print(f"saved {out_p}: N={first_v.shape[0]}", flush=True)


if __name__ == "__main__":
    main()
