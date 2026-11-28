"""Deterministic multi-step (1..3 step) relational composition environment & exact oracle (`Phase 4`).

Reuses `ConceptGraph`, `ID_RULE_IDS`, `COMP_OOD_RULE_IDS`, and rule semantics from `env_graph`:
- Guarantees every L=2 SOLVABLE episode cannot collapse into ANY single rule in `0..279`.
- Guarantees every L=3 SOLVABLE episode cannot collapse into ANY 1-step OR 2-step sequence.
- Guarantees every CONTRADICTORY episode matches 2-step surface mutation statistics while having
  ZERO consistent 1-step OR 2-step rule solutions across supports.
- Cleanly separates `train` / `val` / `test_id` / `test_pair_ood` / `test_comp_ood` / `test_len3_ood`.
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
    ConceptGraph,
    sample_random_graph,
)
from env_graph.rules import (
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    NUM_CONDITIONS,
    NUM_KNOWN_RULES,
    apply_all_known_rules_vec,
    apply_known_rule,
    decode_known_rule,
    find_consistent_single_rules,
)

SUPPORT_K = 3
MAX_SEQ_STEPS = 3
ID_RULE_SET = frozenset(ID_RULE_IDS)
COMP_OOD_RULE_SET = frozenset(COMP_OOD_RULE_IDS)

_ACTION_WRITES: dict[str, int] = {
    "set_state": ATTR_STATE,
    "copy_out_state": ATTR_STATE,
    "set_tag": ATTR_TAG,
    "copy_in_tag": ATTR_TAG,
    "inc_energy": ATTR_ENERGY,
    "shift_kind": ATTR_KIND,
}

_DEFAULT_COUNTS: dict[str, dict[str, int]] = {
    "train": {"step1": 1500, "step2_causal": 1950, "step2_disjoint": 1950, "contra": 600},
    "val": {"step1": 200, "step2_causal": 200, "step2_disjoint": 200, "contra": 150},
    "test_id": {"step1": 200, "step2_causal": 200, "step2_disjoint": 200, "contra": 150},
    "test_pair_ood": {"step2_causal": 200, "step2_disjoint": 200},
    "test_comp_ood": {"step2_causal": 200, "step2_disjoint": 200},
    "test_len3_ood": {"step3_causal": 150, "step3_disjoint": 150},
}


def rule_writes_attr(rule_id: int) -> int:
    """Return the entity attribute index (`0..3`) mutated by `rule_id`."""
    af = decode_known_rule(rule_id)["action_family"]
    return _ACTION_WRITES[af]


def rule_reads_attr(rule_id: int) -> int | None:
    """Return the attribute read by `rule_id`'s condition (`KIND` / `STATE` / `None`)."""
    spec = decode_known_rule(rule_id)
    cf, cp = spec["cond_family"], spec["cond_param"]
    if cf == "kind":
        return ATTR_KIND
    if cf == "state" or (cf == "struct" and cp == "has_active_parent"):
        return ATTR_STATE
    return None


def is_causal_pair(r1: int, r2: int) -> bool:
    """True when `r2`'s condition reads the attribute mutated by `r1`."""
    return rule_reads_attr(r2) == rule_writes_attr(r1)


def is_pair_heldout(r1: int, r2: int) -> bool:
    """Deterministic ~15% split reserving `(r1, r2)` ID pairs exclusively for `test_pair_ood`."""
    return ((int(r1) * 131 + int(r2) * 977 + 17) % 100) < 15


def apply_rule_sequence(
    rule_seq: list[int] | tuple[int, ...],
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Apply `rule_seq` sequentially; return `(final_nodes, intermediates=[G_1, ..., G_L])`."""
    cur = np.where(node_mask[:, None], nodes, 0).astype(np.int64, copy=True)
    mids: list[np.ndarray] = []
    for r in rule_seq:
        cur = apply_known_rule(int(r), cur, edges, node_mask)
        mids.append(cur)
    return cur, mids


def _find_two_step_matches_single_graph(
    x: np.ndarray,
    y: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
    cand_r1_ids: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Exhaustive vectorized check returning all `(r1, r2)` where `r2(r1(x)) == y` on active nodes."""
    M = x.shape[0]
    m_bool = node_mask.astype(bool)
    m2 = m_bool[:, None] & m_bool[None, :]
    np.fill_diagonal(m2, False)
    clean_edges = np.where(m2, edges, 0)
    adj_any = clean_edges > 0

    g1_all = apply_all_known_rules_vec(x, edges, m_bool)  # (280, M, 4)
    if cand_r1_ids is not None:
        r1_list = np.asarray(cand_r1_ids, dtype=np.int64)
        base = g1_all[r1_list]
    else:
        r1_list = np.arange(NUM_KNOWN_RULES, dtype=np.int64)
        base = g1_all

    R = base.shape[0]
    cond_masks = np.zeros((R, NUM_CONDITIONS, M), dtype=bool)
    cond_masks[:, 0, :] = m_bool[None, :]
    for k in range(ATTR_CARD):
        cond_masks[:, 1 + k, :] = m_bool[None, :] & (base[:, :, ATTR_KIND] == k)
    for s in range(ATTR_CARD):
        cond_masks[:, 5 + s, :] = m_bool[None, :] & (base[:, :, ATTR_STATE] == s)
    for e_idx, e in enumerate(range(1, NUM_EDGE_TYPES)):
        e_mat = (clean_edges == e)
        cond_masks[:, 9 + e_idx, :] = (m_bool & e_mat.any(axis=0))[None, :]
        cond_masks[:, 13 + e_idx, :] = (m_bool & e_mat.any(axis=1))[None, :]

    u_state1 = m_bool[None, :] & (base[:, :, ATTR_STATE] == 1)
    cond_masks[:, 17, :] = m_bool[None, :] & np.einsum("uv,ru->rv", adj_any.astype(np.int64), u_state1.astype(np.int64)) > 0
    deg = adj_any.sum(axis=0) + adj_any.sum(axis=1)
    cond_masks[:, 18, :] = (m_bool & (deg >= 3))[None, :]
    cond_masks[:, 19, :] = (m_bool & (deg == 0))[None, :]

    act_outs = np.broadcast_to(base[:, None, :, :], (R, NUM_ACTIONS, M, NUM_ATTRS)).copy()
    for s in range(ATTR_CARD):
        act_outs[:, s, :, ATTR_STATE] = np.where(m_bool[None, :], s, 0)
    for t in range(ATTR_CARD):
        act_outs[:, 4 + t, :, ATTR_TAG] = np.where(m_bool[None, :], t, 0)
    for d_i, d in enumerate((1, 2)):
        act_outs[:, 8 + d_i, :, ATTR_ENERGY] = np.where(m_bool[None, :], (base[:, :, ATTR_ENERGY] + d) % ATTR_CARD, 0)
        act_outs[:, 10 + d_i, :, ATTR_KIND] = np.where(m_bool[None, :], (base[:, :, ATTR_KIND] + d) % ATTR_CARD, 0)

    has_in = adj_any.any(axis=0)[None, :]
    u_tags = np.where(adj_any[None, :, :], base[:, :, ATTR_TAG][:, :, None], 999).min(axis=1)
    act_outs[:, 12, :, ATTR_TAG] = np.where(
        m_bool[None, :],
        np.where(has_in, u_tags, (base[:, :, ATTR_TAG] + 1) % ATTR_CARD),
        0,
    )
    has_out = adj_any.any(axis=1)[None, :]
    w_states = np.where(adj_any[None, :, :], base[:, :, ATTR_STATE][:, None, :], -1).max(axis=2)
    act_outs[:, 13, :, ATTR_STATE] = np.where(
        m_bool[None, :],
        np.where(has_out, w_states, (base[:, :, ATTR_STATE] + 1) % ATTR_CARD),
        0,
    )

    base_ok = np.all((base == y[None, :, :]) | (~m_bool[None, :, None]), axis=-1)       # (R, M)
    act_ok = np.all((act_outs == y[None, None, :, :]) | (~m_bool[None, None, :, None]), axis=-1)  # (R, 14, M)

    # For condition c: no unmasked mismatch (~c & ~base_ok), for (c, a): no active condition mismatch (c & ~act_ok)
    cond_base_ok = ~np.any((~cond_masks) & (~base_ok[:, None, :]), axis=-1)             # (R, 20)
    cond_act_bad = np.einsum("rcm,ram->rca", cond_masks.astype(np.int32), (~act_ok).astype(np.int32)) > 0
    valid = cond_base_ok[:, :, None] & (~cond_act_bad)                                  # (R, 20, 14)

    ri, ci, ai = np.nonzero(valid)
    return [(int(r1_list[r]), int(c * NUM_ACTIONS + a)) for r, c, a in zip(ri, ci, ai)]


def has_consistent_two_step(
    support_x: np.ndarray,
    support_y: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
    cand_r1_ids: list[int] | np.ndarray | None = None,
) -> bool:
    """Exact oracle checking whether ANY 2-step known rule pair `(r1, r2)` explains all supports."""
    cands = _find_two_step_matches_single_graph(
        support_x[0], support_y[0], edges[0], node_mask[0],
        cand_r1_ids=np.asarray(cand_r1_ids, dtype=np.int64) if cand_r1_ids is not None else None,
    )
    if not cands:
        return False
    K = support_x.shape[0]
    g1_cache: dict[tuple[int, int], np.ndarray] = {}
    for r1, r2 in cands:
        ok = True
        for k in range(1, K):
            key = (k, r1)
            g1 = g1_cache.get(key)
            if g1 is None:
                g1 = apply_known_rule(r1, support_x[k], edges[k], node_mask[k])
                g1_cache[key] = g1
            g2 = apply_known_rule(r2, g1, edges[k], node_mask[k])
            mk = node_mask[k].astype(bool)[:, None]
            if not np.all((g2 == support_y[k]) | (~mk)):
                ok = False
                break
        if ok:
            return True
    return False


def _build_pair_pools() -> dict[str, list[tuple[int, int]]]:
    pools: dict[str, list[tuple[int, int]]] = {
        "train_causal": [],
        "train_disjoint": [],
        "pair_ood_causal": [],
        "pair_ood_disjoint": [],
        "comp_ood_causal": [],
        "comp_ood_disjoint": [],
    }
    all_valid = list(ID_RULE_IDS) + list(COMP_OOD_RULE_IDS)
    for r1 in ID_RULE_IDS:
        w1 = rule_writes_attr(r1)
        for r2 in ID_RULE_IDS:
            if r1 == r2:
                continue
            w2 = rule_writes_attr(r2)
            causal = is_causal_pair(r1, r2)
            disjoint = (w1 != w2) and not causal
            if not causal and not disjoint:
                continue
            key_prefix = "pair_ood" if is_pair_heldout(r1, r2) else "train"
            pools[f"{key_prefix}_{'causal' if causal else 'disjoint'}"].append((int(r1), int(r2)))

    for r1 in all_valid:
        w1 = rule_writes_attr(r1)
        for r2 in all_valid:
            if r1 == r2 or (r1 not in COMP_OOD_RULE_SET and r2 not in COMP_OOD_RULE_SET):
                continue
            w2 = rule_writes_attr(r2)
            causal = is_causal_pair(r1, r2)
            disjoint = (w1 != w2) and not causal
            if causal:
                pools["comp_ood_causal"].append((int(r1), int(r2)))
            elif disjoint:
                pools["comp_ood_disjoint"].append((int(r1), int(r2)))
    return pools


_PAIR_POOLS = _build_pair_pools()

_LEN3_TRIPLES_CACHE: dict[bool, list[tuple[int, int, int]]] = {}


def _get_len3_triples(causal: bool) -> list[tuple[int, int, int]]:
    if causal in _LEN3_TRIPLES_CACHE:
        return _LEN3_TRIPLES_CACHE[causal]
    # Sample/build compact catalog of valid 3-step ID rule triples
    by_attr: dict[int, list[int]] = {a: [] for a in range(NUM_ATTRS)}
    for r in ID_RULE_IDS:
        by_attr[rule_writes_attr(r)].append(int(r))
    rng = np.random.default_rng(7771 if causal else 7772)
    triples: list[tuple[int, int, int]] = []
    if not causal:
        # Three distinct mutated attributes with no causal reads between stages
        while len(triples) < 1200:
            attrs = rng.choice(NUM_ATTRS, size=3, replace=False)
            r1 = int(by_attr[int(attrs[0])][int(rng.integers(0, len(by_attr[int(attrs[0])])))])
            r2 = int(by_attr[int(attrs[1])][int(rng.integers(0, len(by_attr[int(attrs[1])])))])
            r3 = int(by_attr[int(attrs[2])][int(rng.integers(0, len(by_attr[int(attrs[2])])))])
            if not is_causal_pair(r1, r2) and not is_causal_pair(r2, r3) and not is_causal_pair(r1, r3):
                triples.append((r1, r2, r3))
    else:
        while len(triples) < 1200:
            r1, r2 = _PAIR_POOLS["train_causal"][int(rng.integers(0, len(_PAIR_POOLS["train_causal"])))]
            w1, w2 = rule_writes_attr(r1), rule_writes_attr(r2)
            # Pick third step (different attr from w2 so progress is cumulative)
            cand_r3 = [r for r in ID_RULE_IDS if rule_writes_attr(r) != w2 and rule_writes_attr(r) != w1]
            r3 = int(cand_r3[int(rng.integers(0, len(cand_r3)))])
            if rng.random() < 0.5:
                triples.append((r1, r2, r3))
            else:
                # Reverse order causal link at step 2 -> 3
                cand_r0 = [r for r in ID_RULE_IDS if rule_writes_attr(r) not in (w1, w2)]
                r0 = int(cand_r0[int(rng.integers(0, len(cand_r0)))])
                triples.append((r0, r1, r2))
    _LEN3_TRIPLES_CACHE[causal] = triples
    return triples


def _sample_active_step1(rng: np.random.Generator) -> dict:
    for _ in range(300):
        r = int(ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))])
        s_x, s_y, s_mids, s_e, s_m = [], [], [], [], []
        ok_sup = True
        for _k in range(SUPPORT_K):
            hit = False
            for _ in range(50):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
                y = apply_known_rule(r, g.nodes, g.edges, g.node_mask)
                if np.any(y != g.nodes):
                    s_x.append(g.nodes); s_y.append(y)
                    s_mids.append(np.stack([y, y], axis=0))
                    s_e.append(g.edges); s_m.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok_sup = False
                break
        if not ok_sup:
            continue
        sx, sy = np.stack(s_x), np.stack(s_y)
        se, sm = np.stack(s_e), np.stack(s_m)
        cons = find_consistent_single_rules(sx, sy, se, sm)
        if not cons or r not in cons:
            continue
        found_q = False
        for _ in range(30):
            qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
            qy = apply_known_rule(r, qg.nodes, qg.edges, qg.node_mask)
            if np.any(qy != qg.nodes) and all(np.array_equal(apply_known_rule(rc, qg.nodes, qg.edges, qg.node_mask), qy) for rc in cons):
                found_q = True
                break
        if not found_q:
            continue
        return {
            "support_x": sx, "support_y": sy, "support_mid": np.stack(s_mids),
            "support_edges": se, "support_mask": sm,
            "query_x": qg.nodes, "query_y": qy, "query_edges": qg.edges, "query_mask": qg.node_mask,
            "rule_seq": np.array([r, -1, -1], dtype=np.int64),
            "n_steps": 1, "is_causal": 0, "is_contra": 0,
        }
    raise RuntimeError("Failed to sample 1-step episode")


def _sample_active_step2(
    rng: np.random.Generator,
    pool: list[tuple[int, int]],
    causal: bool,
) -> dict:
    for _ in range(400):
        r1, r2 = pool[int(rng.integers(0, len(pool)))]
        s_x, s_y, s_mids, s_e, s_m = [], [], [], [], []
        ok_sup = True
        order_diff_sup = not causal
        for _k in range(SUPPORT_K):
            hit = False
            for _ in range(50):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.38))
                y2, mids = apply_rule_sequence((r1, r2), g.nodes, g.edges, g.node_mask)
                g1 = mids[0]
                if np.any(g1 != g.nodes) and np.any(y2 != g1) and np.any(y2 != g.nodes):
                    if causal:
                        y_rev, _ = apply_rule_sequence((r2, r1), g.nodes, g.edges, g.node_mask)
                        if np.any(y2 != y_rev):
                            order_diff_sup = True
                    s_x.append(g.nodes); s_y.append(y2)
                    s_mids.append(np.stack([g1, y2], axis=0))
                    s_e.append(g.edges); s_m.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok_sup = False
                break
        if not ok_sup or not order_diff_sup:
            continue
        sx, sy = np.stack(s_x), np.stack(s_y)
        se, sm = np.stack(s_e), np.stack(s_m)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue

        found_q = False
        for _ in range(40):
            qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.38))
            qy, q_mids = apply_rule_sequence((r1, r2), qg.nodes, qg.edges, qg.node_mask)
            qg1 = q_mids[0]
            if not (np.any(qg1 != qg.nodes) and np.any(qy != qg1) and np.any(qy != qg.nodes)):
                continue
            if causal:
                qy_rev, _ = apply_rule_sequence((r2, r1), qg.nodes, qg.edges, qg.node_mask)
                if not np.any(qy != qy_rev):
                    continue
            found_q = True
            break
        if not found_q:
            continue
        return {
            "support_x": sx, "support_y": sy, "support_mid": np.stack(s_mids),
            "support_edges": se, "support_mask": sm,
            "query_x": qg.nodes, "query_y": qy, "query_edges": qg.edges, "query_mask": qg.node_mask,
            "rule_seq": np.array([r1, r2, -1], dtype=np.int64),
            "n_steps": 2, "is_causal": int(causal), "is_contra": 0,
        }
    raise RuntimeError(f"Failed to sample 2-step episode (causal={causal})")


def _sample_active_step3(rng: np.random.Generator, causal: bool) -> dict:
    triples = _get_len3_triples(causal)
    for _ in range(500):
        r1, r2, r3 = triples[int(rng.integers(0, len(triples)))]
        s_x, s_y, s_mids, s_e, s_m = [], [], [], [], []
        ok_sup = True
        for _k in range(SUPPORT_K):
            hit = False
            for _ in range(50):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.38))
                y3, mids = apply_rule_sequence((r1, r2, r3), g.nodes, g.edges, g.node_mask)
                g1, g2 = mids[0], mids[1]
                if np.any(g1 != g.nodes) and np.any(g2 != g1) and np.any(y3 != g2) and np.any(y3 != g.nodes):
                    s_x.append(g.nodes); s_y.append(y3)
                    s_mids.append(np.stack([g1, g2], axis=0))
                    s_e.append(g.edges); s_m.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok_sup = False
                break
        if not ok_sup:
            continue
        sx, sy = np.stack(s_x), np.stack(s_y)
        se, sm = np.stack(s_e), np.stack(s_m)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        if has_consistent_two_step(sx, sy, se, sm):
            continue

        found_q = False
        for _ in range(40):
            qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.38))
            qy, q_mids = apply_rule_sequence((r1, r2, r3), qg.nodes, qg.edges, qg.node_mask)
            qg1, qg2 = q_mids[0], q_mids[1]
            if np.any(qg1 != qg.nodes) and np.any(qg2 != qg1) and np.any(qy != qg2) and np.any(qy != qg.nodes):
                found_q = True
                break
        if not found_q:
            continue
        return {
            "support_x": sx, "support_y": sy, "support_mid": np.stack(s_mids),
            "support_edges": se, "support_mask": sm,
            "query_x": qg.nodes, "query_y": qy, "query_edges": qg.edges, "query_mask": qg.node_mask,
            "rule_seq": np.array([r1, r2, r3], dtype=np.int64),
            "n_steps": 3, "is_causal": int(causal), "is_contra": 0,
        }
    raise RuntimeError(f"Failed to sample 3-step episode (causal={causal})")


def _build_same_attr_buckets() -> dict[tuple[str, str, int, int, bool], list[tuple[int, int]]]:
    buckets: dict[tuple[str, str, int, int, bool], list[tuple[int, int]]] = {}
    for is_c, key in ((True, "train_causal"), (False, "train_disjoint")):
        for r1, r2 in _PAIR_POOLS[key]:
            s1, s2 = decode_known_rule(r1), decode_known_rule(r2)
            bkey = (s1["cond_family"], s2["cond_family"], rule_writes_attr(r1), rule_writes_attr(r2), is_c)
            buckets.setdefault(bkey, []).append((r1, r2))
    return buckets


_SAME_ATTR_BUCKETS = _build_same_attr_buckets()


def _sample_contradictory_2step(rng: np.random.Generator, causal: bool) -> dict:
    pool = _PAIR_POOLS["train_causal" if causal else "train_disjoint"]
    for _ in range(500):
        r1a, r2a = pool[int(rng.integers(0, len(pool)))]
        s1a, s2a = decode_known_rule(r1a), decode_known_rule(r2a)
        bkey = (s1a["cond_family"], s2a["cond_family"], rule_writes_attr(r1a), rule_writes_attr(r2a), causal)
        rivals = _SAME_ATTR_BUCKETS.get(bkey, [])
        if len(rivals) < 2:
            continue
        r1b, r2b = rivals[int(rng.integers(0, len(rivals)))]
        if (r1b, r2b) == (r1a, r2a):
            continue

        odd_idx = int(rng.integers(0, SUPPORT_K))
        s_x, s_y, s_mids, s_e, s_m = [], [], [], [], []
        ok_sup = True
        for k in range(SUPPORT_K):
            pair_k = (r1b, r2b) if k == odd_idx else (r1a, r2a)
            hit = False
            for _ in range(40):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.38))
                y2, mids = apply_rule_sequence(pair_k, g.nodes, g.edges, g.node_mask)
                g1 = mids[0]
                if np.any(g1 != g.nodes) and np.any(y2 != g1) and np.any(y2 != g.nodes):
                    s_x.append(g.nodes); s_y.append(y2)
                    s_mids.append(np.stack([g1, y2], axis=0))
                    s_e.append(g.edges); s_m.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok_sup = False
                break
        if not ok_sup:
            continue
        sx, sy = np.stack(s_x), np.stack(s_y)
        se, sm = np.stack(s_e), np.stack(s_m)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        if has_consistent_two_step(sx, sy, se, sm):
            continue

        found_q = False
        for _ in range(40):
            qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.22, 0.38))
            qy, q_mids = apply_rule_sequence((r1a, r2a), qg.nodes, qg.edges, qg.node_mask)
            qg1 = q_mids[0]
            if not (np.any(qg1 != qg.nodes) and np.any(qy != qg1) and np.any(qy != qg.nodes)):
                continue
            if causal:
                qy_rev, _ = apply_rule_sequence((r2a, r1a), qg.nodes, qg.edges, qg.node_mask)
                if not np.any(qy != qy_rev):
                    continue
            found_q = True
            break
        if not found_q:
            continue
        return {
            "support_x": sx, "support_y": sy, "support_mid": np.stack(s_mids),
            "support_edges": se, "support_mask": sm,
            "query_x": qg.nodes, "query_y": qy, "query_edges": qg.edges, "query_mask": qg.node_mask,
            "rule_seq": np.array([-1, -1, -1], dtype=np.int64),
            "n_steps": 0, "is_causal": int(causal), "is_contra": 1,
        }
    raise RuntimeError("Failed to sample CONTRADICTORY 2-step episode")


def generate_multistep_split(
    split: str,
    seed: int,
    counts: dict[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Deterministically generate a Phase 4 multi-step split dict of tensors."""
    if split not in _DEFAULT_COUNTS:
        raise ValueError(f"Unknown split={split}; expected one of {tuple(_DEFAULT_COUNTS)}")
    cfg_counts = dict(_DEFAULT_COUNTS[split] if counts is None else counts)
    split_offset = {"train": 101, "val": 202, "test_id": 303, "test_pair_ood": 404, "test_comp_ood": 505, "test_len3_ood": 606}[split]
    rng = np.random.default_rng(int(seed) * 1009 + split_offset)

    eps: list[dict] = []
    if cfg_counts.get("step1", 0) > 0:
        for _ in range(cfg_counts["step1"]):
            eps.append(_sample_active_step1(rng))
    for causal, key in ((True, "step2_causal"), (False, "step2_disjoint")):
        n = cfg_counts.get(key, 0)
        if n <= 0:
            continue
        if split == "test_pair_ood":
            pool = _PAIR_POOLS["pair_ood_causal" if causal else "pair_ood_disjoint"]
        elif split == "test_comp_ood":
            pool = _PAIR_POOLS["comp_ood_causal" if causal else "comp_ood_disjoint"]
        else:
            pool = _PAIR_POOLS["train_causal" if causal else "train_disjoint"]
        for _ in range(n):
            eps.append(_sample_active_step2(rng, pool, causal=causal))
    for causal, key in ((True, "step3_causal"), (False, "step3_disjoint")):
        for _ in range(cfg_counts.get(key, 0)):
            eps.append(_sample_active_step3(rng, causal=causal))
    n_contra = cfg_counts.get("contra", 0)
    for k in range(n_contra):
        eps.append(_sample_contradictory_2step(rng, causal=(k % 2 == 0)))

    perm = rng.permutation(len(eps))
    eps = [eps[int(i)] for i in perm]
    return {
        "support_x": torch.from_numpy(np.stack([e["support_x"] for e in eps])).long(),
        "support_y": torch.from_numpy(np.stack([e["support_y"] for e in eps])).long(),
        "support_mid": torch.from_numpy(np.stack([e["support_mid"] for e in eps])).long(),
        "support_edges": torch.from_numpy(np.stack([e["support_edges"] for e in eps])).long(),
        "support_mask": torch.from_numpy(np.stack([e["support_mask"] for e in eps])).bool(),
        "query_x": torch.from_numpy(np.stack([e["query_x"] for e in eps])).long(),
        "query_y": torch.from_numpy(np.stack([e["query_y"] for e in eps])).long(),
        "query_edges": torch.from_numpy(np.stack([e["query_edges"] for e in eps])).long(),
        "query_mask": torch.from_numpy(np.stack([e["query_mask"] for e in eps])).bool(),
        "rule_seq": torch.from_numpy(np.stack([e["rule_seq"] for e in eps])).long(),
        "n_steps": torch.tensor([e["n_steps"] for e in eps], dtype=torch.long),
        "is_causal": torch.tensor([e["is_causal"] for e in eps], dtype=torch.long),
        "is_contra": torch.tensor([e["is_contra"] for e in eps], dtype=torch.long),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data_graph/phase4"))
    p.add_argument("--seed", type=int, default=20261122)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for sp in ("train", "val", "test_id", "test_pair_ood", "test_comp_ood", "test_len3_ood"):
        ts = time.perf_counter()
        d = generate_multistep_split(sp, args.seed)
        out_p = args.out_dir / f"{sp}.pt"
        torch.save(d, out_p)
        print(f"saved {out_p}: N={len(d['n_steps'])} ({time.perf_counter() - ts:.1f}s)", flush=True)
    print(f"done all splits in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
