"""Factorized symbolic graph rules (`20 conditions x 14 actions = 280 rules`), OOD laws, and fast oracle.

Known rules (`NUM_KNOWN_RULES = 280`, rule_id = `c_idx * 14 + a_idx`):
- Conditions (20 across 6 families): all, kind=0..3, state=0..3, in_edge=1..4, out_edge=1..4,
  struct (has_active_parent, high_degree, isolated)
- Actions (14 across 6 families): set_state(0..3), set_tag(0..3), inc_energy(1,2),
  shift_kind(1,2), copy_in_tag, copy_out_state
- Compositional OOD pairs (`COMP_OOD_PAIRS`): 6 held-out `(cond_family, action_family)` pairs
  yielding `64` COMP_OOD_RULE_IDS and `216` ID_RULE_IDS.
- Held-out `OOD_GRAPH_RULES` (4): each mutates one distinct attribute across STATE/ENERGY/TAG/KIND.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from env_graph.concept_world import (
    ATTR_CARD,
    ATTR_ENERGY,
    ATTR_KIND,
    ATTR_STATE,
    ATTR_TAG,
    EDGE_TYPE_NAMES,
    NUM_ATTRS,
    NUM_EDGE_TYPES,
)

ALL_CONDITIONS: tuple[tuple[str, Any], ...] = (
    ("all", None),
    *[("kind", k) for k in range(ATTR_CARD)],
    *[("state", s) for s in range(ATTR_CARD)],
    *[("in_edge", e) for e in range(1, NUM_EDGE_TYPES)],
    *[("out_edge", e) for e in range(1, NUM_EDGE_TYPES)],
    ("struct", "has_active_parent"),
    ("struct", "high_degree"),
    ("struct", "isolated"),
)

ALL_ACTIONS: tuple[tuple[str, Any], ...] = (
    *[("set_state", s) for s in range(ATTR_CARD)],
    *[("set_tag", t) for t in range(ATTR_CARD)],
    ("inc_energy", 1),
    ("inc_energy", 2),
    ("shift_kind", 1),
    ("shift_kind", 2),
    ("copy_in_tag", None),
    ("copy_out_state", None),
)

NUM_CONDITIONS = len(ALL_CONDITIONS)  # 20
NUM_ACTIONS = len(ALL_ACTIONS)        # 14
NUM_KNOWN_RULES = NUM_CONDITIONS * NUM_ACTIONS  # 280
NUM_OOD_RULES = 4

COMP_OOD_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("kind", "set_tag"),
    ("state", "shift_kind"),
    ("in_edge", "inc_energy"),
    ("out_edge", "set_state"),
    ("struct", "set_tag"),
    ("in_edge", "copy_out_state"),
})

ID_RULE_IDS: tuple[int, ...] = tuple(
    c_idx * NUM_ACTIONS + a_idx
    for c_idx, (cf, cp) in enumerate(ALL_CONDITIONS)
    for a_idx, (af, ap) in enumerate(ALL_ACTIONS)
    if (cf, af) not in COMP_OOD_PAIRS
    and not (cf == "state" and af == "set_state" and cp == ap)
)

COMP_OOD_RULE_IDS: tuple[int, ...] = tuple(
    c_idx * NUM_ACTIONS + a_idx
    for c_idx, (cf, _) in enumerate(ALL_CONDITIONS)
    for a_idx, (af, _) in enumerate(ALL_ACTIONS)
    if (cf, af) in COMP_OOD_PAIRS
)

OOD_RULE_NAMES: tuple[str, ...] = (
    "ood_equal_attr_complement",
    "ood_mutual_edge_complement",
    "ood_directed_triangle_shift",
    "ood_two_hop_same_kind_complement",
)


def decode_known_rule(rule_id: int) -> dict[str, Any]:
    """Decode rule_id (0..279) into condition/action families and parameters."""
    if not (0 <= rule_id < NUM_KNOWN_RULES):
        raise ValueError(f"Unknown rule_id={rule_id}, expected 0..{NUM_KNOWN_RULES - 1}")
    c_idx = rule_id // NUM_ACTIONS
    a_idx = rule_id % NUM_ACTIONS
    cf, cp = ALL_CONDITIONS[c_idx]
    af, ap = ALL_ACTIONS[a_idx]
    return {
        "c_idx": c_idx,
        "a_idx": a_idx,
        "cond_family": cf,
        "cond_param": cp,
        "action_family": af,
        "action_param": ap,
        "family": f"{cf}->{af}",
    }


def describe_known_rule(rule_id: int) -> str:
    spec = decode_known_rule(rule_id)
    cf, cp = spec["cond_family"], spec["cond_param"]
    af, ap = spec["action_family"], spec["action_param"]
    c_str = cf if cp is None else f"{cf}={EDGE_TYPE_NAMES[cp] if cf.endswith('_edge') else cp}"
    a_str = af if ap is None else f"{af}:{ap}"
    return f"R{rule_id:03d}: IF({c_str}) -> {a_str}"


def _eval_condition_scalar(
    cond_family: str,
    cond_param: Any,
    v: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    active: list[int],
) -> bool:
    if cond_family == "all":
        return True
    if cond_family == "kind":
        return int(nodes[v, ATTR_KIND]) == int(cond_param)
    if cond_family == "state":
        return int(nodes[v, ATTR_STATE]) == int(cond_param)
    if cond_family == "in_edge":
        e = int(cond_param)
        return any(edges[u, v] == e for u in active if u != v)
    if cond_family == "out_edge":
        e = int(cond_param)
        return any(edges[v, w] == e for w in active if w != v)
    # struct
    in_deg = sum(1 for u in active if u != v and edges[u, v] > 0)
    out_deg = sum(1 for w in active if w != v and edges[v, w] > 0)
    if cond_param == "has_active_parent":
        return any(edges[u, v] > 0 and nodes[u, ATTR_STATE] == 1 for u in active if u != v)
    if cond_param == "high_degree":
        return (in_deg + out_deg) >= 3
    if cond_param == "isolated":
        return (in_deg + out_deg) == 0
    raise ValueError(f"Unknown struct cond_param={cond_param}")


def _apply_action_scalar(
    action_family: str,
    action_param: Any,
    v: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    active: list[int],
    out_row: np.ndarray,
) -> None:
    if action_family == "set_state":
        out_row[ATTR_STATE] = int(action_param)
    elif action_family == "set_tag":
        out_row[ATTR_TAG] = int(action_param)
    elif action_family == "inc_energy":
        out_row[ATTR_ENERGY] = (int(nodes[v, ATTR_ENERGY]) + int(action_param)) % ATTR_CARD
    elif action_family == "shift_kind":
        out_row[ATTR_KIND] = (int(nodes[v, ATTR_KIND]) + int(action_param)) % ATTR_CARD
    elif action_family == "copy_in_tag":
        in_nodes = [u for u in active if u != v and edges[u, v] > 0]
        if in_nodes:
            out_row[ATTR_TAG] = min(int(nodes[u, ATTR_TAG]) for u in in_nodes)
        else:
            out_row[ATTR_TAG] = (int(nodes[v, ATTR_TAG]) + 1) % ATTR_CARD
    elif action_family == "copy_out_state":
        out_nodes = [w for w in active if w != v and edges[v, w] > 0]
        if out_nodes:
            out_row[ATTR_STATE] = max(int(nodes[w, ATTR_STATE]) for w in out_nodes)
        else:
            out_row[ATTR_STATE] = (int(nodes[v, ATTR_STATE]) + 1) % ATTR_CARD
    else:
        raise ValueError(f"Unknown action_family={action_family}")


def apply_known_rule(
    rule_id: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Scalar reference implementation for a single factorized known rule_id (0..279)."""
    out = np.where(node_mask[:, None], nodes, 0).astype(np.int64, copy=True)
    spec = decode_known_rule(rule_id)
    cf, cp = spec["cond_family"], spec["cond_param"]
    af, ap = spec["action_family"], spec["action_param"]
    active = [i for i in range(nodes.shape[0]) if node_mask[i]]

    for v in active:
        if _eval_condition_scalar(cf, cp, v, nodes, edges, active):
            _apply_action_scalar(af, ap, v, nodes, edges, active, out[v])
    return out


def apply_composed_rule(
    r1: int,
    r2: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Sequential composition: apply r1 then r2."""
    mid = apply_known_rule(r1, nodes, edges, node_mask)
    return apply_known_rule(r2, mid, edges, node_mask)


def apply_ood_rule(
    ood_id: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Apply one of the 4 held-out structural OOD_GRAPH_RULES across STATE/ENERGY/TAG/KIND."""
    if not (0 <= ood_id < NUM_OOD_RULES):
        raise ValueError(f"Unknown ood_id={ood_id}, expected 0..{NUM_OOD_RULES - 1}")
    out = np.where(node_mask[:, None], nodes, 0).astype(np.int64, copy=True)
    m2 = node_mask[:, None] & node_mask[None, :]
    n = nodes.shape[0]
    active = [i for i in range(n) if node_mask[i]]
    adj = (edges > 0) & m2
    np.fill_diagonal(adj, False)

    if ood_id == 0:  # ood_equal_attr_complement
        for v in active:
            if nodes[v, ATTR_KIND] == nodes[v, ATTR_TAG] or nodes[v, ATTR_STATE] == nodes[v, ATTR_ENERGY]:
                out[v, ATTR_STATE] = (ATTR_CARD - 1) - int(nodes[v, ATTR_STATE])
    elif ood_id == 1:  # ood_mutual_edge_complement
        for v in active:
            if any(adj[u, v] and adj[v, u] for u in active if u != v):
                out[v, ATTR_ENERGY] = (ATTR_CARD - 1) - int(nodes[v, ATTR_ENERGY])
    elif ood_id == 2:  # ood_directed_triangle_shift
        adj_i = adj.astype(np.int64)
        tri_mat = adj_i @ adj_i @ adj_i
        for v in active:
            if tri_mat[v, v] > 0:
                out[v, ATTR_TAG] = (int(nodes[v, ATTR_TAG]) + 2) % ATTR_CARD
    else:  # ood_two_hop_same_kind_complement
        for v in active:
            hit = False
            for w in active:
                if w != v and adj[w, v]:
                    for u in active:
                        if u != v and u != w and adj[u, w] and nodes[u, ATTR_KIND] == nodes[v, ATTR_KIND]:
                            hit = True
                            break
                if hit:
                    break
            if hit:
                out[v, ATTR_KIND] = (ATTR_CARD - 1) - int(nodes[v, ATTR_KIND])
    return out


def apply_all_known_rules_vec(
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Vectorized evaluator for ALL 280 factorized known rules (`(280, M, 4)`)."""
    M = nodes.shape[0]
    m_bool = node_mask.astype(bool)
    base = np.where(m_bool[:, None], nodes, 0).astype(np.int64)

    m2 = m_bool[:, None] & m_bool[None, :]
    np.fill_diagonal(m2, False)
    clean_edges = np.where(m2, edges, 0)
    adj_any = clean_edges > 0  # (M, M) u -> v

    # 1. Compute condition masks: shape (20, M) bool
    cond_masks = np.zeros((NUM_CONDITIONS, M), dtype=bool)
    cond_masks[0] = m_bool  # all
    for k in range(ATTR_CARD):
        cond_masks[1 + k] = m_bool & (base[:, ATTR_KIND] == k)
    for s in range(ATTR_CARD):
        cond_masks[5 + s] = m_bool & (base[:, ATTR_STATE] == s)
    for e_idx, e in enumerate(range(1, NUM_EDGE_TYPES)):
        e_mat = (clean_edges == e)
        cond_masks[9 + e_idx] = m_bool & e_mat.any(axis=0)   # in_edge
        cond_masks[13 + e_idx] = m_bool & e_mat.any(axis=1)  # out_edge

    # struct conditions
    u_state1 = m_bool & (base[:, ATTR_STATE] == 1)
    cond_masks[17] = m_bool & (adj_any & u_state1[:, None]).any(axis=0)  # has_active_parent
    deg = adj_any.sum(axis=0) + adj_any.sum(axis=1)
    cond_masks[18] = m_bool & (deg >= 3)   # high_degree
    cond_masks[19] = m_bool & (deg == 0)   # isolated

    # 2. Compute action outputs applied everywhere on active nodes: shape (14, M, 4)
    act_outs = np.broadcast_to(base[None, :, :], (NUM_ACTIONS, M, NUM_ATTRS)).copy()
    for s in range(ATTR_CARD):
        act_outs[s, :, ATTR_STATE] = np.where(m_bool, s, 0)
    for t in range(ATTR_CARD):
        act_outs[4 + t, :, ATTR_TAG] = np.where(m_bool, t, 0)
    for d_i, d in enumerate((1, 2)):
        act_outs[8 + d_i, :, ATTR_ENERGY] = np.where(m_bool, (base[:, ATTR_ENERGY] + d) % ATTR_CARD, 0)
        act_outs[10 + d_i, :, ATTR_KIND] = np.where(m_bool, (base[:, ATTR_KIND] + d) % ATTR_CARD, 0)

    # copy_in_tag (index 12)
    has_in = adj_any.any(axis=0)
    u_tags = np.where(adj_any, base[:, ATTR_TAG][:, None], 999).min(axis=0)
    act_outs[12, :, ATTR_TAG] = np.where(
        m_bool,
        np.where(has_in, u_tags, (base[:, ATTR_TAG] + 1) % ATTR_CARD),
        0,
    )

    # copy_out_state (index 13)
    has_out = adj_any.any(axis=1)
    w_states = np.where(adj_any, base[:, ATTR_STATE][None, :], -1).max(axis=1)
    act_outs[13, :, ATTR_STATE] = np.where(
        m_bool,
        np.where(has_out, w_states, (base[:, ATTR_STATE] + 1) % ATTR_CARD),
        0,
    )

    # 3. Combine (20, 14, M, 4) -> (280, M, 4)
    combined = np.where(
        cond_masks[:, None, :, None],
        act_outs[None, :, :, :],
        base[None, None, :, :],
    )
    return combined.reshape(NUM_KNOWN_RULES, M, NUM_ATTRS)


def find_consistent_single_rules(
    support_x: np.ndarray,
    support_y: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> list[int]:
    """Exact oracle: return all single rule_ids in 0..279 matching every support pair."""
    K = support_x.shape[0]
    consistent = np.ones((NUM_KNOWN_RULES,), dtype=bool)
    for k in range(K):
        preds = apply_all_known_rules_vec(support_x[k], edges[k], node_mask[k])
        mask_k = node_mask[k][None, :, None]
        eq = np.all((preds == support_y[k][None, :, :]) | (~mask_k), axis=(1, 2))
        consistent &= eq
        if not consistent.any():
            return []
    return [int(r) for r in np.flatnonzero(consistent)]


def find_consistent_known_rules(
    support_x: np.ndarray,
    support_y: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> list[int]:
    """Alias for `find_consistent_single_rules` mirroring Phase 1 oracle API."""
    return find_consistent_single_rules(support_x, support_y, edges, node_mask)
