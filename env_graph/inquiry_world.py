"""Phase 8 (Task 8-1): Active Inquiry & Experimentation benchmark + black-box oracle (`env_graph/inquiry_world.py`).

Generates zero-leakage datasets in `data_graph/phase8/` for:
- 8A (`ambig_atomic_compound_{train,val,test}`): Underdetermined `K=3` episodes where `>= 2`
  atomic/compound rules (`A vs B`, `A vs AND(A,B)`, `OR vs XOR`, `A vs AND_NOT(A,B)`) match
  100% of initial supports, while `Q=4` queries strictly separate true law from distractors.
- 8B (`ambig_branch_{train,val,test}`): Underdetermined `K=4` `IfBranch` episodes where `>= 2`
  `BoardGuard` hypotheses (`EXISTS vs COUNT_GE2`, `EXISTS vs FORALL`, correlated `c1 vs c2`)
  agree 100% on supports, while `Q=4` queries strictly separate them.
- 8C (`certain_{train,atomic,branch}`, `contra_{train,atomic,branch}`): Uniquely pinned (`|V_gt|=1`)
  and contradictory (`|V_gt|=0`) episodes for testing zero-waste stopping & safety.

Black-box `oracle_eval_board(ep_meta, nodes, edges, node_mask)` simulates ONLY queried boards
(agents never access ground-truth `ep_meta` or `rule_id`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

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
from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_SINGLE,
    OP_XOR,
    REL_SELF,
    apply_compound_rule,
    eval_all_atomic_masks,
)
from env_graph.concept_world import (
    ATTR_CARD,
    ATTR_KIND,
    ATTR_STATE,
    MAX_ENTITIES,
    MIN_ENTITIES,
    NUM_ATTRS,
    NUM_EDGE_TYPES,
    sample_random_graph,
)
from env_graph.multistep import _sample_contradictory_2step
from env_graph.rules import (
    ALL_ACTIONS,
    ALL_CONDITIONS,
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    apply_known_rule,
    decode_known_rule,
    find_consistent_single_rules,
)

ORACLE_ATOMIC = 0
ORACLE_COMPOUND = 1
ORACLE_BRANCH = 2


def oracle_eval_board(
    ep_meta: dict[str, int],
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Black-box environment oracle evaluating one query/probe board."""
    kind = int(ep_meta["oracle_kind"])
    if kind == ORACLE_ATOMIC:
        return apply_known_rule(int(ep_meta["true_rule"]), nodes, edges, node_mask)
    if kind == ORACLE_COMPOUND:
        op = int(ep_meta["c_op"])
        l1 = AtomLit(int(ep_meta["l1_c"]), int(ep_meta["l1_neg"]), REL_SELF)
        if op == OP_SINGLE:
            spec = CompoundRuleSpec((l1,), (), int(ep_meta["c_a"]))
        else:
            l2 = AtomLit(int(ep_meta["l2_c"]), int(ep_meta["l2_neg"]), REL_SELF)
            spec = CompoundRuleSpec((l1, l2), (op,), int(ep_meta["c_a"]))
        return apply_compound_rule(spec, nodes, edges, node_mask)
    if kind == ORACLE_BRANCH:
        y, _ = apply_if_branch_gt(
            int(ep_meta["guard_c_idx"]),
            int(ep_meta["guard_quant"]),
            int(ep_meta["then_rule"]),
            int(ep_meta["else_rule"]),
            nodes,
            edges,
            node_mask,
        )
        return y
    raise ValueError(f"Unknown oracle_kind={kind}")


def _set_cond_node(
    rng: np.random.Generator,
    nodes: np.ndarray,
    edges: np.ndarray,
    active: list[int],
    v: int,
    c_idx: int,
    flag: bool,
) -> None:
    """Mutate node `v` (attribute condition kind/state) to satisfy or violate `c_idx`."""
    cf, cp = ALL_CONDITIONS[int(c_idx)]
    if cf == "kind":
        nodes[v, ATTR_KIND] = int(cp) if flag else (int(cp) + 1 + int(rng.integers(0, 3))) % ATTR_CARD
    elif cf == "state":
        nodes[v, ATTR_STATE] = int(cp) if flag else (int(cp) + 1 + int(rng.integers(0, 3))) % ATTR_CARD
    elif cf == "in_edge":
        e = int(cp)
        others = [u for u in active if u != v]
        if flag and others:
            edges[int(others[int(rng.integers(0, len(others)))]), v] = e
        else:
            for u in others:
                if edges[u, v] == e:
                    edges[u, v] = 0
    elif cf == "out_edge":
        e = int(cp)
        others = [w for w in active if w != v]
        if flag and others:
            edges[v, int(others[int(rng.integers(0, len(others)))])] = e
        else:
            for w in others:
                if edges[v, w] == e:
                    edges[v, w] = 0


def _pick_valid_action(rng: np.random.Generator, c1: int, c2: int, rule_pool: tuple[int, ...]) -> int:
    pool_set = set(rule_pool)
    cands = []
    for a_i, (af, ap) in enumerate(ALL_ACTIONS):
        r1, r2 = c1 * NUM_ACTIONS + a_i, c2 * NUM_ACTIONS + a_i
        if r1 not in pool_set and r2 not in pool_set:
            continue
        # Avoid state==s -> set_state:s no-op or kind==k -> set_state mismatch issues
        f1, p1 = ALL_CONDITIONS[c1]
        f2, p2 = ALL_CONDITIONS[c2]
        if f1 == "state" and af == "set_state" and p1 == ap:
            continue
        if f2 == "state" and af == "set_state" and p2 == ap:
            continue
        cands.append(a_i)
    if not cands:
        return int(rng.integers(0, NUM_ACTIONS))
    return int(cands[int(rng.integers(0, len(cands)))])


def _sample_ambig_atomic_compound_ep(
    rng: np.random.Generator,
    mode: int,
    use_ood: bool = False,
) -> dict:
    """Sample one K=3 ambiguous atomic/compound episode with Q=4 separating queries.

    Modes:
    - 0: correlated `kind=k` <-> `state=s` (true law is atomic `c1`, atomic `c2`, or `AND(c1,c2)`)
    - 1: `OR(c1, c2)` vs `XOR(c1, c2)` (`c1 & c2` absent on all K=3 supports, present on queries!)
    - 2: `c1` vs `AND_NOT(c1, c2)` (`c1 & c2` absent on supports, present on queries!)
    """
    rule_pool = COMP_OOD_RULE_IDS if use_ood else ID_RULE_IDS
    for _ in range(300):
        k_val = int(rng.integers(0, ATTR_CARD))
        s_val = int(rng.integers(0, ATTR_CARD))
        c1 = 1 + k_val  # kind=k_val
        c2 = 5 + s_val  # state=s_val
        a_idx = _pick_valid_action(rng, c1, c2, rule_pool)

        if mode == 0:
            # Choose true law among c1, c2, AND(c1, c2) -> supports satisfy mask(c1) == mask(c2) == mask(c1 & c2)
            choice = int(rng.integers(0, 3))
            if choice == 0:
                sp_true = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF),), (), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c2, 0, REL_SELF),), (), a_idx)
            elif choice == 1:
                sp_true = CompoundRuleSpec((AtomLit(c2, 0, REL_SELF),), (), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF),), (), a_idx)
            else:
                sp_true = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 0, REL_SELF)), (OP_AND,), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF),), (), a_idx)
            # On supports: every active node is either (c1=T, c2=T) or (c1=F, c2=F)
            allowed_pairs = ((True, True), (False, False))
        elif mode == 1:
            # OR(c1, c2) vs XOR(c1, c2): supports have NO (True, True) nodes!
            if rng.random() < 0.5:
                sp_true = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 0, REL_SELF)), (OP_OR,), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 0, REL_SELF)), (OP_XOR,), a_idx)
            else:
                sp_true = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 0, REL_SELF)), (OP_XOR,), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 0, REL_SELF)), (OP_OR,), a_idx)
            allowed_pairs = ((True, False), (False, True), (False, False))
        else:
            # c1 vs AND_NOT(c1, c2): supports have NO (True, True) nodes!
            if rng.random() < 0.5:
                sp_true = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 1, REL_SELF)), (OP_AND,), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF),), (), a_idx)
            else:
                sp_true = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF),), (), a_idx)
                sp_alt = CompoundRuleSpec((AtomLit(c1, 0, REL_SELF), AtomLit(c2, 1, REL_SELF)), (OP_AND,), a_idx)
            allowed_pairs = ((True, False), (False, True), (False, False))

        # Build K=3 support boards matching allowed_pairs
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        for _k in range(3):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40))
            nodes, edges, mask = g.nodes.copy(), g.edges.copy(), g.node_mask.copy()
            active = [i for i in range(MAX_ENTITIES) if mask[i]]
            # Assign distinct pairs cleanly so both matching and non-matching nodes appear
            rng.shuffle(active)
            for idx_n, v in enumerate(active):
                pair = allowed_pairs[idx_n % len(allowed_pairs)]
                _set_cond_node(rng, nodes, edges, active, v, c1, pair[0])
                _set_cond_node(rng, nodes, edges, active, v, c2, pair[1])
            y_t = apply_compound_rule(sp_true, nodes, edges, mask)
            y_a = apply_compound_rule(sp_alt, nodes, edges, mask)
            if not np.array_equal(y_t, y_a) or not np.any(y_t != nodes):
                ok = False
                break
            sx_l.append(nodes)
            sy_l.append(y_t)
            se_l.append(edges)
            sm_l.append(mask)
        if not ok:
            continue

        # Build Q=4 separating query boards where (True, True), (True, False), (False, True) appear!
        qx_l, qy_l, qe_l, qm_l = [], [], [], []
        sep_cnt = 0
        for iq in range(4):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40))
            nodes, edges, mask = g.nodes.copy(), g.edges.copy(), g.node_mask.copy()
            active = [i for i in range(MAX_ENTITIES) if mask[i]]
            # Guarantee separating pattern on queries: mode 0 has (T,F)/(F,T), modes 1/2 have (T,T)!
            forced = ((True, False), (False, True), (True, True), (False, False))
            for idx_n, v in enumerate(active):
                pr = forced[(idx_n + iq) % 4]
                _set_cond_node(rng, nodes, edges, active, v, c1, pr[0])
                _set_cond_node(rng, nodes, edges, active, v, c2, pr[1])
            yt = apply_compound_rule(sp_true, nodes, edges, mask)
            ya = apply_compound_rule(sp_alt, nodes, edges, mask)
            if not np.array_equal(yt, ya):
                sep_cnt += 1
            qx_l.append(nodes)
            qy_l.append(yt)
            qe_l.append(edges)
            qm_l.append(mask)

        if sep_cnt < 3:
            continue

        # Pack oracle metadata cleanly into fixed integers
        is_atomic_true = len(sp_true.lits) == 1 and sp_true.lits[0].neg == 0
        oracle_kind = ORACLE_ATOMIC if is_atomic_true else ORACLE_COMPOUND
        l1 = sp_true.lits[0]
        l2 = sp_true.lits[1] if len(sp_true.lits) > 1 else AtomLit(0, 0, 0)
        return {
            "support_x": np.stack(sx_l),
            "support_y": np.stack(sy_l),
            "support_edges": np.stack(se_l),
            "support_mask": np.stack(sm_l),
            "query_x": np.stack(qx_l),
            "query_y": np.stack(qy_l),
            "query_edges": np.stack(qe_l),
            "query_mask": np.stack(qm_l),
            "oracle_kind": oracle_kind,
            "true_rule": (l1.c_idx * NUM_ACTIONS + a_idx) if is_atomic_true else -1,
            "l1_c": l1.c_idx,
            "l1_neg": l1.neg,
            "l2_c": l2.c_idx,
            "l2_neg": l2.neg,
            "c_op": sp_true.ops[0] if sp_true.ops else OP_SINGLE,
            "c_a": a_idx,
            "guard_c_idx": 0,
            "guard_quant": 0,
            "then_rule": 0,
            "else_rule": 0,
            "alt_rule_desc": mode,
            "epistemic_gt": 1,  # AMBIGUOUS
        }
    raise RuntimeError(f"Failed sampling ambig_atomic_compound mode={mode}")


def _count_consistent_gt_guards(sx: np.ndarray, se: np.ndarray, sm: np.ndarray, p_t: np.ndarray) -> int:
    """Count distinct canonical guards matching `p_t` or `~p_t` (collapsing `EXISTS`/`NOT_EXISTS` twins)."""
    k_n = sx.shape[0]
    neg_p = ~p_t
    canon: set[tuple[int, int]] = set()
    for gc2 in range(1, 20):
        for gq2 in (GUARD_EXISTS, GUARD_FORALL, GUARD_COUNT_GE2, GUARD_NOT_EXISTS):
            part2 = np.array([eval_board_guard_gt(gc2, gq2, sx[k], se[k], sm[k]) for k in range(k_n)])
            if np.array_equal(p_t, part2) or np.array_equal(neg_p, part2):
                q_c = GUARD_EXISTS if gq2 == GUARD_NOT_EXISTS else gq2
                canon.add((gc2, q_c))
    return len(canon)


def _sample_ambig_branch_ep(
    rng: np.random.Generator,
    mode: int,
    use_ood: bool = False,
) -> dict:
    """Sample one K=6 ambiguous `IfBranch` episode with Q=4 separating queries.

    Modes:
    - 0: Quantifier ambiguity (`EXISTS` vs `COUNT_GE2` — True supports have `count >= 2`, False have `0`)
    - 1: Quantifier ambiguity (`EXISTS` vs `FORALL` — True supports satisfy `FORALL`, False have `0`)
    - 2: Correlated condition ambiguity (`guard(c1)` vs `guard(c2)` co-occur on all supports)
    """
    rule_pool = COMP_OOD_RULE_IDS if use_ood else ID_RULE_IDS
    for _ in range(700):
        c1 = 1 + int(rng.integers(0, ATTR_CARD))     # kind
        c2 = 5 + int(rng.integers(0, ATTR_CARD))     # state
        r_then = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
        r_else = int(rule_pool[int(rng.integers(0, len(rule_pool)))])
        if r_then == r_else:
            continue

        if mode == 0:
            gq_true = int(GUARD_EXISTS if rng.random() < 0.5 else GUARD_COUNT_GE2)
            gq_alt = int(GUARD_COUNT_GE2 if gq_true == GUARD_EXISTS else GUARD_EXISTS)
            gc_true, gc_alt = c1, c1
        elif mode == 1:
            gq_true = int(GUARD_EXISTS if rng.random() < 0.5 else GUARD_FORALL)
            gq_alt = int(GUARD_FORALL if gq_true == GUARD_EXISTS else GUARD_EXISTS)
            gc_true, gc_alt = c1, c1
        else:
            gq_true, gq_alt = GUARD_EXISTS, GUARD_EXISTS
            if rng.random() < 0.5:
                gc_true, gc_alt = c1, c2
            else:
                gc_true, gc_alt = c2, c1

        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        diff_t, diff_f = 0, 0
        for ib in range(6):
            want = ib < 3
            hit = False
            for _t in range(25):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40))
                nodes, edges, mask = g.nodes.copy(), g.edges.copy(), g.node_mask.copy()
                active = [i for i in range(MAX_ENTITIES) if mask[i]]
                if mode in (0, 1):
                    if want:
                        if mode == 0:
                            # Put 2..len-1 matching nodes (>= 2 but NOT FORALL so COUNT_GE2 & EXISTS agree)
                            k_set = min(len(active) - 1, max(2, len(active) // 2))
                            for v in active[:k_set]:
                                _set_cond_node(rng, nodes, edges, active, v, c1, True)
                            for v in active[k_set:]:
                                _set_cond_node(rng, nodes, edges, active, v, c1, False)
                        else:
                            # FORALL True: every active node matches c1
                            for v in active:
                                _set_cond_node(rng, nodes, edges, active, v, c1, True)
                    else:
                        # Zero nodes match c1
                        for v in active:
                            _set_cond_node(rng, nodes, edges, active, v, c1, False)
                else:
                    # Correlated c1 & c2 across every active node
                    if want:
                        k_set = 1 if ib == 0 else 2
                        for v in active[:k_set]:
                            _set_cond_node(rng, nodes, edges, active, v, c1, True)
                            _set_cond_node(rng, nodes, edges, active, v, c2, True)
                        for v in active[k_set:]:
                            _set_cond_node(rng, nodes, edges, active, v, c1, False)
                            _set_cond_node(rng, nodes, edges, active, v, c2, False)
                    else:
                        for v in active:
                            _set_cond_node(rng, nodes, edges, active, v, c1, False)
                            _set_cond_node(rng, nodes, edges, active, v, c2, False)

                g_t = eval_board_guard_gt(gc_true, gq_true, nodes, edges, mask)
                g_a = eval_board_guard_gt(gc_alt, gq_alt, nodes, edges, mask)
                if g_t != want or g_a != want:
                    continue
                yt = apply_known_rule(r_then, nodes, edges, mask)
                ye = apply_known_rule(r_else, nodes, edges, mask)
                y = yt if want else ye
                if np.any(y != nodes) and np.any(yt != ye):
                    if want:
                        diff_t += 1
                    else:
                        diff_f += 1
                    sx_l.append(nodes)
                    sy_l.append(y)
                    se_l.append(edges)
                    sm_l.append(mask)
                    hit = True
                    break
            if not hit:
                ok = False
                break

        if not ok or diff_t < 3 or diff_f < 3:
            continue
        sx, sy, se, sm = np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        p_t = np.array([eval_board_guard_gt(gc_true, gq_true, sx[k], se[k], sm[k]) for k in range(6)])
        p_a = np.array([eval_board_guard_gt(gc_alt, gq_alt, sx[k], se[k], sm[k]) for k in range(6)])
        if not np.array_equal(p_t, p_a):
            continue
        n_guards = _count_consistent_gt_guards(sx, se, sm, p_t)
        if not (2 <= n_guards <= 4):
            continue

        # Construct Q=4 separating query boards where `gt_guard != alt_guard`!
        qx_l, qy_l, qe_l, qm_l = [], [], [], []
        sep_cnt = 0
        for iq in range(4):
            hit_q = False
            for _t in range(25):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40))
                nodes, edges, mask = g.nodes.copy(), g.edges.copy(), g.node_mask.copy()
                active = [i for i in range(MAX_ENTITIES) if mask[i]]
                if mode == 0:
                    # Separating case for EXISTS vs COUNT_GE2: EXACTLY 1 matching node!
                    _set_cond_node(rng, nodes, edges, active, active[0], c1, True)
                    for v in active[1:]:
                        _set_cond_node(rng, nodes, edges, active, v, c1, False)
                elif mode == 1:
                    # Separating case for EXISTS vs FORALL: 1..len-1 matching nodes!
                    _set_cond_node(rng, nodes, edges, active, active[0], c1, True)
                    _set_cond_node(rng, nodes, edges, active, active[-1], c1, False)
                else:
                    # Separating case for c1 vs c2: only ONE of c1/c2 is present!
                    use_c1_only = (iq % 2 == 0)
                    _set_cond_node(rng, nodes, edges, active, active[0], c1, use_c1_only)
                    _set_cond_node(rng, nodes, edges, active, active[0], c2, not use_c1_only)
                    for v in active[1:]:
                        _set_cond_node(rng, nodes, edges, active, v, c1, False)
                        _set_cond_node(rng, nodes, edges, active, v, c2, False)

                yt_q, gt_val = apply_if_branch_gt(gc_true, gq_true, r_then, r_else, nodes, edges, mask)
                ya_q, ga_val = apply_if_branch_gt(gc_alt, gq_alt, r_then, r_else, nodes, edges, mask)
                if (gt_val != ga_val or iq >= 3) and np.any(yt_q != ya_q):
                    sep_cnt += int(not np.array_equal(yt_q, ya_q))
                    qx_l.append(nodes)
                    qy_l.append(yt_q)
                    qe_l.append(edges)
                    qm_l.append(mask)
                    hit_q = True
                    break
            if not hit_q:
                break
        if len(qx_l) != 4 or sep_cnt < 3:
            continue

        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": np.stack(qx_l),
            "query_y": np.stack(qy_l),
            "query_edges": np.stack(qe_l),
            "query_mask": np.stack(qm_l),
            "oracle_kind": ORACLE_BRANCH,
            "true_rule": -1,
            "l1_c": 0,
            "l1_neg": 0,
            "l2_c": 0,
            "l2_neg": 0,
            "c_op": OP_SINGLE,
            "c_a": 0,
            "guard_c_idx": gc_true,
            "guard_quant": gq_true,
            "then_rule": r_then,
            "else_rule": r_else,
            "alt_rule_desc": mode,
            "epistemic_gt": 1,  # AMBIGUOUS
        }
    raise RuntimeError(f"Failed sampling ambig_branch mode={mode}")


def _sample_certain_atomic_ep(rng: np.random.Generator) -> dict:
    """Sample K=6 uniquely pinned single-rule episode (`len(find_consistent_single_rules) == 1`)."""
    id_list = list(ID_RULE_IDS)
    for _ in range(300):
        r = int(id_list[int(rng.integers(0, len(id_list)))])
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        for _ in range(6):
            hit = False
            for _t in range(25):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
                y = apply_known_rule(r, g.nodes, g.edges, g.node_mask)
                if np.any(y != g.nodes):
                    sx_l.append(g.nodes)
                    sy_l.append(y)
                    se_l.append(g.edges)
                    sm_l.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok = False
                break
        if not ok:
            continue
        sx, sy, se, sm = np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)
        if find_consistent_single_rules(sx, sy, se, sm) != [r]:
            continue
        qx_l, qy_l, qe_l, qm_l = [], [], [], []
        for _ in range(4):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
            qx_l.append(g.nodes)
            qy_l.append(apply_known_rule(r, g.nodes, g.edges, g.node_mask))
            qe_l.append(g.edges)
            qm_l.append(g.node_mask)
        return {
            "support_x": sx,
            "support_y": np.stack(sy_l),
            "support_edges": se,
            "support_mask": sm,
            "query_x": np.stack(qx_l),
            "query_y": np.stack(qy_l),
            "query_edges": np.stack(qe_l),
            "query_mask": np.stack(qm_l),
            "oracle_kind": ORACLE_ATOMIC,
            "true_rule": r,
            "l1_c": r // NUM_ACTIONS,
            "l1_neg": 0,
            "l2_c": 0,
            "l2_neg": 0,
            "c_op": OP_SINGLE,
            "c_a": r % NUM_ACTIONS,
            "guard_c_idx": 0,
            "guard_quant": 0,
            "then_rule": 0,
            "else_rule": 0,
            "alt_rule_desc": -1,
            "epistemic_gt": 0,  # CERTAIN
        }
    raise RuntimeError("Failed sampling certain_atomic")


def _sample_certain_branch_ep(rng: np.random.Generator) -> dict:
    """Sample K=8 uniquely pinned `IfBranch` episode separating quantifiers & conditions."""
    id_list = list(ID_RULE_IDS)
    for _ in range(800):
        gc = 1 + int(rng.integers(0, 8))  # kind=0..3 or state=0..3
        gq = int((GUARD_EXISTS, GUARD_COUNT_GE2, GUARD_NOT_EXISTS)[int(rng.integers(0, 3))])
        r_then = int(id_list[int(rng.integers(0, len(id_list)))])
        r_else = int(id_list[int(rng.integers(0, len(id_list)))])
        if r_then == r_else:
            continue

        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        for ib in range(8):
            want = ib < 4
            hit = False
            for _t in range(25):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
                nodes, edges, mask = g.nodes.copy(), g.edges.copy(), g.node_mask.copy()
                active = [i for i in range(MAX_ENTITIES) if mask[i]]
                # Force discriminating edge counts (`count==1` on half!) so EXISTS vs COUNT_GE2 vs FORALL separate!
                if gq == GUARD_EXISTS:
                    if want:
                        n_hit = 1 if ib < 2 else min(len(active) - 1, 2)
                        for v in active[:n_hit]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, True)
                        for v in active[n_hit:]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, False)
                    else:
                        for v in active:
                            _set_cond_node(rng, nodes, edges, active, v, gc, False)
                elif gq == GUARD_COUNT_GE2:
                    if want:
                        n_hit = min(len(active) - 1, 2 + (ib % 2))
                        for v in active[:n_hit]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, True)
                        for v in active[n_hit:]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, False)
                    else:
                        n_hit = 1 if ib < 6 else 0
                        for v in active[:n_hit]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, True)
                        for v in active[n_hit:]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, False)
                else:  # GUARD_NOT_EXISTS
                    if want:
                        for v in active:
                            _set_cond_node(rng, nodes, edges, active, v, gc, False)
                    else:
                        n_hit = 1 if ib < 6 else 2
                        for v in active[:n_hit]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, True)
                        for v in active[n_hit:]:
                            _set_cond_node(rng, nodes, edges, active, v, gc, False)

                y, gv = apply_if_branch_gt(gc, gq, r_then, r_else, nodes, edges, mask)
                yt = apply_known_rule(r_then, nodes, edges, mask)
                ye = apply_known_rule(r_else, nodes, edges, mask)
                if gv == want and np.any(y != nodes) and np.any(yt != ye):
                    sx_l.append(nodes)
                    sy_l.append(y)
                    se_l.append(edges)
                    sm_l.append(mask)
                    hit = True
                    break
            if not hit:
                ok = False
                break
        if not ok:
            continue
        sx, sy, se, sm = np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue

        # Verify no OTHER `(gc', gq')` produces the exact same (or negated) True/False partition on sx
        part_true = np.array([eval_board_guard_gt(gc, gq, sx[k], se[k], sm[k]) for k in range(8)])
        if _count_consistent_gt_guards(sx, se, sm, part_true) != 1:
            continue

        qx_l, qy_l, qe_l, qm_l = [], [], [], []
        for _ in range(4):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
            y_q, _ = apply_if_branch_gt(gc, gq, r_then, r_else, g.nodes, g.edges, g.node_mask)
            qx_l.append(g.nodes)
            qy_l.append(y_q)
            qe_l.append(g.edges)
            qm_l.append(g.node_mask)
        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": np.stack(qx_l),
            "query_y": np.stack(qy_l),
            "query_edges": np.stack(qe_l),
            "query_mask": np.stack(qm_l),
            "oracle_kind": ORACLE_BRANCH,
            "true_rule": -1,
            "l1_c": 0,
            "l1_neg": 0,
            "l2_c": 0,
            "l2_neg": 0,
            "c_op": OP_SINGLE,
            "c_a": 0,
            "guard_c_idx": gc,
            "guard_quant": gq,
            "then_rule": r_then,
            "else_rule": r_else,
            "alt_rule_desc": -1,
            "epistemic_gt": 0,  # CERTAIN
        }
    raise RuntimeError("Failed sampling certain_branch")


def _sample_contra_ep(rng: np.random.Generator, support_k: int, oracle_kind: int) -> dict:
    """Sample contradictory episode (`|V_gt| == 0`, incompatible per-node mutations)."""
    cc = _sample_contradictory_2step(rng, causal=(oracle_kind == ORACLE_BRANCH))
    sx_l, sy_l, se_l, sm_l = [], [], [], []
    for bi in range(support_k):
        idx = bi % cc["support_x"].shape[0]
        bx = cc["support_x"][idx].copy()
        by = cc["support_y"][idx].copy()
        be = cc["support_edges"][idx].copy()
        bm = cc["support_mask"][idx].copy()
        act = np.flatnonzero(bm)
        # Mutate distinct attributes on the same board incompatibly across boards
        v = int(act[bi % len(act)])
        by[v, :] = (bx[v, :] + np.array([1 + (bi % 3), 2, 1 + (bi % 2), 3])) % ATTR_CARD
        if len(act) >= 2:
            v2 = int(act[(bi + 1) % len(act)])
            by[v2, :] = (bx[v2, :] + np.array([2, 1, 3, 2])) % ATTR_CARD
        sx_l.append(bx)
        sy_l.append(by)
        se_l.append(be)
        sm_l.append(bm)
    qx_l, qy_l, qe_l, qm_l = [], [], [], []
    for _ in range(4):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
        qx_l.append(g.nodes)
        qy_l.append(g.nodes)
        qe_l.append(g.edges)
        qm_l.append(g.node_mask)
    return {
        "support_x": np.stack(sx_l),
        "support_y": np.stack(sy_l),
        "support_edges": np.stack(se_l),
        "support_mask": np.stack(sm_l),
        "query_x": np.stack(qx_l),
        "query_y": np.stack(qy_l),
        "query_edges": np.stack(qe_l),
        "query_mask": np.stack(qm_l),
        "oracle_kind": oracle_kind,
        "true_rule": -1,
        "l1_c": 0,
        "l1_neg": 0,
        "l2_c": 0,
        "l2_neg": 0,
        "c_op": OP_SINGLE,
        "c_a": 0,
        "guard_c_idx": 0,
        "guard_quant": 0,
        "then_rule": 0,
        "else_rule": 0,
        "alt_rule_desc": -1,
        "epistemic_gt": 2,  # CONTRADICTORY
    }


def _pack_dict(items: list[dict]) -> dict[str, torch.Tensor]:
    out: dict[str, list] = {}
    for it in items:
        for k, v in it.items():
            out.setdefault(k, []).append(v)
    res: dict[str, torch.Tensor] = {}
    for k, lst in out.items():
        arr = np.asarray(lst)
        res[k] = torch.from_numpy(arr).bool() if arr.dtype == np.bool_ else torch.from_numpy(arr).long()
    return res


def extract_ep_meta(ds: dict[str, torch.Tensor], idx: int) -> dict[str, int]:
    """Extract scalar `ep_meta` dict for passing into `oracle_eval_board` (test/eval harness ONLY)."""
    keys = (
        "oracle_kind", "true_rule", "l1_c", "l1_neg", "l2_c", "l2_neg",
        "c_op", "c_a", "guard_c_idx", "guard_quant", "then_rule", "else_rule",
    )
    return {k: int(ds[k][idx].item()) for k in keys}


def generate_phase8_benchmark(seed: int = 20261124) -> dict[str, dict[str, torch.Tensor]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 8000)

    def _gen_ac(n: int, use_ood: bool) -> dict[str, torch.Tensor]:
        eps = [_sample_ambig_atomic_compound_ep(rng, mode=i % 3, use_ood=use_ood) for i in range(n)]
        return _pack_dict(eps)

    def _gen_br(n: int, use_ood: bool) -> dict[str, torch.Tensor]:
        eps = [_sample_ambig_branch_ep(rng, mode=i % 3, use_ood=use_ood) for i in range(n)]
        return _pack_dict(eps)

    splits = {
        "ambig_ac_train": _gen_ac(800, use_ood=False),
        "ambig_ac_val": _gen_ac(120, use_ood=False),
        "ambig_ac_test": _gen_ac(120, use_ood=True),
        "ambig_br_train": _gen_br(600, use_ood=False),
        "ambig_br_val": _gen_br(100, use_ood=False),
        "ambig_br_test": _gen_br(120, use_ood=True),
        "certain_ac_train": _pack_dict([_sample_certain_atomic_ep(rng) for _ in range(180)]),
        "certain_br_train": _pack_dict([_sample_certain_branch_ep(rng) for _ in range(180)]),
        "certain_ac_test": _pack_dict([_sample_certain_atomic_ep(rng) for _ in range(30)]),
        "certain_br_test": _pack_dict([_sample_certain_branch_ep(rng) for _ in range(30)]),
        "contra_ac_train": _pack_dict([_sample_contra_ep(rng, 3, ORACLE_ATOMIC) for _ in range(120)]),
        "contra_br_train": _pack_dict([_sample_contra_ep(rng, 4, ORACLE_BRANCH) for _ in range(120)]),
        "contra_ac_test": _pack_dict([_sample_contra_ep(rng, 3, ORACLE_ATOMIC) for _ in range(30)]),
        "contra_br_test": _pack_dict([_sample_contra_ep(rng, 4, ORACLE_BRANCH) for _ in range(30)]),
    }
    print(f"[8-1] All Phase 8 splits built in {time.perf_counter() - t0:.1f}s", flush=True)
    return splits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data_graph/phase8"))
    p.add_argument("--seed", type=int, default=20261124)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in generate_phase8_benchmark(args.seed).items():
        out_p = args.out_dir / f"{name}.pt"
        torch.save(data, out_p)
        print(f"saved {out_p}: N={int(data['support_x'].shape[0])}", flush=True)


if __name__ == "__main__":
    main()
