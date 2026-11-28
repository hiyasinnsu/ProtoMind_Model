"""Phase 5 Milestone 5A (Task 5-1): Compound logic relational environment & exact bitpacked oracle.

Supports 1..3-literal compound boolean conditions (`SINGLE, AND, OR, XOR`, literal negation `neg`
capturing `NOR = AND(!A, !B)` / `NAND = OR(!A, !B)` / `XNOR = XOR(A, !B)` at depth 1) + 1-hop
relational propagation (`REL_SELF=0`, `REL_IN_1..4=1..4`, `REL_OUT_1..4=5..8`, `REL_IN_ANY=9`,
`REL_OUT_ANY=10`), paired with any of the 14 decoupled actions in `env_graph/rules.py`.

Zero `COMP_OOD` or `depth3` leakage into `train`/`val`/`test_id`. Guarantees non-degeneracy and
exact empty Depth-1/Depth-2 solution checks for `CONTRADICTORY` and `test_depth3_ood` episodes via
a fast `uint64` bitpacked exhaustive oracle.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
from env_graph.rules import (
    ALL_ACTIONS,
    ALL_CONDITIONS,
    COMP_OOD_PAIRS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    NUM_CONDITIONS,
    apply_known_rule,
    find_consistent_single_rules,
)

OP_SINGLE = 0
OP_AND = 1
OP_OR = 2
OP_XOR = 3
OP_NAMES: tuple[str, ...] = ("single", "and", "or", "xor")
NUM_OPS = len(OP_NAMES)

REL_SELF = 0
REL_IN_1 = 1
REL_IN_2 = 2
REL_IN_3 = 3
REL_IN_4 = 4
REL_OUT_1 = 5
REL_OUT_2 = 6
REL_OUT_3 = 7
REL_OUT_4 = 8
REL_IN_ANY = 9
REL_OUT_ANY = 10
NUM_REL_MODES = 11
REL_NAMES: tuple[str, ...] = (
    "self",
    "in_1",
    "in_2",
    "in_3",
    "in_4",
    "out_1",
    "out_2",
    "out_3",
    "out_4",
    "in_any",
    "out_any",
)

CAT_SINGLE = 0
CAT_NEG = 1
CAT_REL = 2
CAT_AND = 3
CAT_OR = 4
CAT_NOR = 5
CAT_NAND = 6
CAT_XOR = 7
CAT_REL_LOGIC = 8
CAT_DEPTH3 = 9
CAT_CONTRA = 10
CAT_NAMES: tuple[str, ...] = (
    "single",
    "neg",
    "rel",
    "and",
    "or",
    "nor",
    "nand",
    "xor",
    "rel_logic",
    "depth3",
    "contra",
)

NONTRIVIAL_COND_IDS: tuple[int, ...] = tuple(range(1, NUM_CONDITIONS))
SUPPORT_K = 6

# Held-out compositional OOD constraints (never in train/val/test_id)
COMP_OOD_COND_FAM_PAIRS: frozenset[tuple[str, str]] = frozenset({
    tuple(sorted(("kind", "out_edge"))),
    tuple(sorted(("state", "in_edge"))),
    tuple(sorted(("in_edge", "struct"))),
})
COMP_OOD_REL_FAMS: frozenset[str] = frozenset({"kind"})
COMP_OOD_XOR_FAMS: frozenset[str] = frozenset({"struct"})

_DEFAULT_COUNTS: dict[str, dict[str, int]] = {
    "train": {
        "single": 800,
        "neg": 400,
        "rel": 600,
        "and": 800,
        "or": 700,
        "nor": 600,
        "nand": 500,
        "xor": 700,
        "rel_logic": 600,
        "contra": 600,
    },
    "val": {
        "single": 120,
        "neg": 80,
        "rel": 100,
        "and": 120,
        "or": 100,
        "nor": 100,
        "nand": 80,
        "xor": 120,
        "rel_logic": 120,
        "contra": 150,
    },
    "test_id": {
        "single": 120,
        "neg": 80,
        "rel": 100,
        "and": 120,
        "or": 100,
        "nor": 100,
        "nand": 80,
        "xor": 120,
        "rel_logic": 120,
        "contra": 150,
    },
    "test_comp_ood": {
        "and": 100,
        "or": 100,
        "nor": 100,
        "nand": 80,
        "xor": 100,
        "rel": 100,
        "rel_logic": 120,
    },
    "test_depth3_ood": {
        "depth3": 300,
    },
}


@dataclass(frozen=True)
class AtomLit:
    """Single condition literal `(c_idx, neg, rel_mode)`."""

    c_idx: int
    neg: int = 0
    rel_mode: int = REL_SELF


@dataclass(frozen=True)
class CompoundRuleSpec:
    """1..3-literal compound boolean rule with decoupled `a_idx ∈ 0..13`."""

    lits: tuple[AtomLit, ...]
    ops: tuple[int, ...]
    a_idx: int


def is_comp_ood_spec(spec: CompoundRuleSpec) -> bool:
    """True if `spec` touches ANY held-out `(cond, act)`, `(cond1, cond2)`, `REL`, or `XOR` OOD split."""
    af = ALL_ACTIONS[spec.a_idx][0]
    fams: list[str] = []
    for lit in spec.lits:
        cf = ALL_CONDITIONS[lit.c_idx][0]
        fams.append(cf)
        if (cf, af) in COMP_OOD_PAIRS:
            return True
        if lit.rel_mode > 0 and cf in COMP_OOD_REL_FAMS:
            return True
    if len(fams) >= 2:
        for i in range(len(fams)):
            for j in range(i + 1, len(fams)):
                pair = tuple(sorted((fams[i], fams[j])))
                if pair in COMP_OOD_COND_FAM_PAIRS:
                    return True
    if any(op == OP_XOR for op in spec.ops):
        if any(cf in COMP_OOD_XOR_FAMS for cf in fams):
            return True
    return False


def eval_all_atomic_masks(
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Evaluate all `20` atomic condition masks -> bool `(20, N)`."""
    M = nodes.shape[0]
    m_bool = node_mask.astype(bool)
    base = np.where(m_bool[:, None], nodes, 0).astype(np.int64)
    m2 = m_bool[:, None] & m_bool[None, :]
    np.fill_diagonal(m2, False)
    clean_edges = np.where(m2, edges, 0)
    adj_any = clean_edges > 0

    cond_masks = np.zeros((NUM_CONDITIONS, M), dtype=bool)
    cond_masks[0] = m_bool
    for k in range(ATTR_CARD):
        cond_masks[1 + k] = m_bool & (base[:, ATTR_KIND] == k)
    for s in range(ATTR_CARD):
        cond_masks[5 + s] = m_bool & (base[:, ATTR_STATE] == s)
    for e_idx, e in enumerate(range(1, NUM_EDGE_TYPES)):
        e_mat = clean_edges == e
        cond_masks[9 + e_idx] = m_bool & e_mat.any(axis=0)
        cond_masks[13 + e_idx] = m_bool & e_mat.any(axis=1)
    u_state1 = m_bool & (base[:, ATTR_STATE] == 1)
    cond_masks[17] = m_bool & (adj_any & u_state1[:, None]).any(axis=0)
    deg = adj_any.sum(axis=0) + adj_any.sum(axis=1)
    cond_masks[18] = m_bool & (deg >= 3)
    cond_masks[19] = m_bool & (deg == 0)
    return cond_masks


def apply_rel_mode_np(
    mask_1d: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
    rel_mode: int,
) -> np.ndarray:
    """Propagate node bool mask `1`-hop along `rel_mode` (`0..10`)."""
    m_bool = node_mask.astype(bool)
    base_m = mask_1d.astype(bool) & m_bool
    if rel_mode == REL_SELF:
        return base_m
    m2 = m_bool[:, None] & m_bool[None, :]
    np.fill_diagonal(m2, False)
    clean_edges = np.where(m2, edges, 0)
    if 1 <= rel_mode <= 4:
        e_mat = clean_edges == rel_mode
        return m_bool & (e_mat & base_m[:, None]).any(axis=0)
    if 5 <= rel_mode <= 8:
        e_mat = clean_edges == (rel_mode - 4)
        return m_bool & (e_mat & base_m[None, :]).any(axis=1)
    if rel_mode == REL_IN_ANY:
        return m_bool & ((clean_edges > 0) & base_m[:, None]).any(axis=0)
    if rel_mode == REL_OUT_ANY:
        return m_bool & ((clean_edges > 0) & base_m[None, :]).any(axis=1)
    raise ValueError(f"Unknown rel_mode={rel_mode}")


def eval_literal_np(
    lit: AtomLit,
    atomic_masks: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Evaluate `AtomLit` (with `rel_mode` then `neg`) on `node_mask`."""
    m_bool = node_mask.astype(bool)
    m = apply_rel_mode_np(atomic_masks[lit.c_idx], edges, m_bool, lit.rel_mode)
    if lit.neg:
        return m_bool & (~m)
    return m


def combine_bool_np(m1: np.ndarray, m2: np.ndarray, op: int, node_mask: np.ndarray) -> np.ndarray:
    m_bool = node_mask.astype(bool)
    if op == OP_AND:
        return m_bool & (m1 & m2)
    if op == OP_OR:
        return m_bool & (m1 | m2)
    if op == OP_XOR:
        return m_bool & (m1 ^ m2)
    raise ValueError(f"Unsupported binary op={op}")


def eval_compound_mask(
    spec: CompoundRuleSpec,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Evaluate final condition mask `(N,)` bool for a 1..3-literal `CompoundRuleSpec`."""
    atomic = eval_all_atomic_masks(nodes, edges, node_mask)
    cur = eval_literal_np(spec.lits[0], atomic, edges, node_mask)
    for idx, op in enumerate(spec.ops):
        nxt = eval_literal_np(spec.lits[idx + 1], atomic, edges, node_mask)
        cur = combine_bool_np(cur, nxt, op, node_mask)
    return cur


def eval_all_actions_np(
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Compute outputs of ALL `14` actions applied unconditionally to active nodes: `(14, N, 4)`."""
    M = nodes.shape[0]
    m_bool = node_mask.astype(bool)
    base = np.where(m_bool[:, None], nodes, 0).astype(np.int64)
    m2 = m_bool[:, None] & m_bool[None, :]
    np.fill_diagonal(m2, False)
    adj_any = np.where(m2, edges, 0) > 0

    act_outs = np.broadcast_to(base[None, :, :], (NUM_ACTIONS, M, NUM_ATTRS)).copy()
    for s in range(ATTR_CARD):
        act_outs[s, :, ATTR_STATE] = np.where(m_bool, s, 0)
    for t in range(ATTR_CARD):
        act_outs[4 + t, :, ATTR_TAG] = np.where(m_bool, t, 0)
    for d_i, d in enumerate((1, 2)):
        act_outs[8 + d_i, :, ATTR_ENERGY] = np.where(m_bool, (base[:, ATTR_ENERGY] + d) % ATTR_CARD, 0)
        act_outs[10 + d_i, :, ATTR_KIND] = np.where(m_bool, (base[:, ATTR_KIND] + d) % ATTR_CARD, 0)

    has_in = adj_any.any(axis=0)
    u_tags = np.where(adj_any, base[:, ATTR_TAG][:, None], 999).min(axis=0)
    act_outs[12, :, ATTR_TAG] = np.where(m_bool, np.where(has_in, u_tags, (base[:, ATTR_TAG] + 1) % ATTR_CARD), 0)

    has_out = adj_any.any(axis=1)
    w_states = np.where(adj_any, base[:, ATTR_STATE][None, :], -1).max(axis=1)
    act_outs[13, :, ATTR_STATE] = np.where(m_bool, np.where(has_out, w_states, (base[:, ATTR_STATE] + 1) % ATTR_CARD), 0)
    return act_outs


def apply_compound_rule(
    spec: CompoundRuleSpec,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Apply `CompoundRuleSpec` to `nodes` -> next `(N, 4)` int64 graph."""
    m_bool = node_mask.astype(bool)
    base = np.where(m_bool[:, None], nodes, 0).astype(np.int64)
    cmask = eval_compound_mask(spec, nodes, edges, m_bool)
    act_out = eval_all_actions_np(nodes, edges, m_bool)[spec.a_idx]
    return np.where(cmask[:, None], act_out, base)


def _pack_bool_vec_u64(vec: np.ndarray) -> int:
    """Pack `<= 64` booleans into one Python `int` (`uint64`-safe bitmask)."""
    bits = 0
    for idx in np.flatnonzero(vec):
        bits |= 1 << int(idx)
    return bits


def _all_literal_bitmasks_u64(sx: np.ndarray, se: np.ndarray, sm: np.ndarray) -> np.ndarray:
    """Return sorted unique `uint64` bitmasks across all self & 1-hop literals (both polarities)."""
    K, N, _ = sx.shape
    total_bits = K * N
    if total_bits > 64:
        raise ValueError(f"K*N={total_bits} exceeds 64-bit packing limit")

    # Precompute atomic masks + all 10 rel modes across K support graphs -> (M_raw, K, N)
    base_pos: list[np.ndarray] = []
    for k in range(K):
        at = eval_all_atomic_masks(sx[k], se[k], sm[k])  # (20, N)
        # All 19 non-trivial atoms x 11 rel modes
        modes_k = [at[1:]]  # rel=0: (19, N)
        for rm in range(1, NUM_REL_MODES):
            rm_masks = np.stack([apply_rel_mode_np(at[c], se[k], sm[k], rm) for c in NONTRIVIAL_COND_IDS], axis=0)
            modes_k.append(rm_masks)
        base_pos.append(np.concatenate(modes_k, axis=0))  # (209, N)

    # Shape (209, K*N) + negated (209, K*N)
    pos_flat = np.concatenate(base_pos, axis=1)  # (209, K*N)
    act_flat = sm.reshape(-1)[None, :].astype(bool)
    all_flat = np.concatenate([pos_flat & act_flat, (~pos_flat) & act_flat], axis=0)

    weights = (np.uint64(1) << np.arange(total_bits, dtype=np.uint64))
    bits = (all_flat.astype(np.uint64) * weights[None, :]).sum(axis=1, dtype=np.uint64)
    return np.unique(bits)


def has_consistent_depth1_compound(
    sx: np.ndarray,
    sy: np.ndarray,
    se: np.ndarray,
    sm: np.ndarray,
) -> bool:
    """Exact bitpacked oracle: True iff ANY action + single literal (with optional `neg`/`rel`) matches supports."""
    K, N, _ = sx.shape
    weights = np.uint64(1) << np.arange(K * N, dtype=np.uint64)
    act_all = np.stack([eval_all_actions_np(sx[k], se[k], sm[k]) for k in range(K)], axis=1)
    chg_flat = (np.any(sx != sy, axis=-1) & sm).reshape(-1)
    sm_flat = sm.reshape(-1)
    u_lit: np.ndarray | None = None

    for a in range(NUM_ACTIONS):
        pred_a = act_all[a]
        eq_y = (np.all(pred_a == sy, axis=-1) | (~sm)).reshape(-1)
        if not np.all(eq_y[chg_flat]):
            continue
        eq_x = (np.all(pred_a == sx, axis=-1) | (~sm)).reshape(-1)
        neg_flat = sm_flat & (~chg_flat) & (~eq_x)
        pos_u64 = np.uint64(int((chg_flat.astype(np.uint64) * weights).sum()))
        neg_u64 = np.uint64(int((neg_flat.astype(np.uint64) * weights).sum()))
        if u_lit is None:
            u_lit = _all_literal_bitmasks_u64(sx, se, sm)
        if bool(np.any(((u_lit & pos_u64) == pos_u64) & ((u_lit & neg_u64) == 0))):
            return True
    return False


def has_consistent_depth2_compound(
    sx: np.ndarray,
    sy: np.ndarray,
    se: np.ndarray,
    sm: np.ndarray,
) -> bool:
    """Exact bitpacked oracle: True iff ANY action + Depth<=2 literal `(AND/OR/XOR, NOT, REL)` matches supports."""
    K, N, _ = sx.shape
    total_bits = K * N
    weights = (np.uint64(1) << np.arange(total_bits, dtype=np.uint64))
    act_all = np.stack([eval_all_actions_np(sx[k], se[k], sm[k]) for k in range(K)], axis=1)  # (14, K, N, 4)

    chg_flat = (np.any(sx != sy, axis=-1) & sm).reshape(-1)
    sm_flat = sm.reshape(-1)
    u_lit: np.ndarray | None = None

    for a in range(NUM_ACTIONS):
        pred_a = act_all[a]  # (K, N, 4)
        eq_y = (np.all(pred_a == sy, axis=-1) | (~sm)).reshape(-1)
        if not np.all(eq_y[chg_flat]):
            continue
        # Nodes not matching target cannot be selected by condition
        eq_x = (np.all(pred_a == sx, axis=-1) | (~sm)).reshape(-1)
        neg_flat = sm_flat & (~chg_flat) & (~eq_x)

        pos_u64 = np.uint64(int((chg_flat.astype(np.uint64) * weights).sum()))
        neg_u64 = np.uint64(int((neg_flat.astype(np.uint64) * weights).sum()))

        if u_lit is None:
            u_lit = _all_literal_bitmasks_u64(sx, se, sm)

        # Depth 1 exact check
        if bool(np.any(((u_lit & pos_u64) == pos_u64) & ((u_lit & neg_u64) == 0))):
            return True

        # Depth 2 AND: both operands must cover pos_u64
        cov_pos = u_lit[(u_lit & pos_u64) == pos_u64]
        if len(cov_pos) > 0:
            inter = cov_pos[:, None] & cov_pos[None, :]
            if bool(np.any((inter & neg_u64) == 0)):
                return True

        # Depth 2 OR: neither operand can overlap neg_u64
        no_neg = u_lit[(u_lit & neg_u64) == 0]
        if len(no_neg) > 0:
            uni = no_neg[:, None] | no_neg[None, :]
            if bool(np.any((uni & pos_u64) == pos_u64)):
                return True

        # Depth 2 XOR
        if len(u_lit) > 0:
            xmat = u_lit[:, None] ^ u_lit[None, :]
            if bool(np.any(((xmat & pos_u64) == pos_u64) & ((xmat & neg_u64) == 0))):
                return True

    return False


def _sample_literal(
    rng: np.random.Generator,
    rel_mode: int | None = None,
    neg: int | None = None,
    allowed_conds: tuple[int, ...] = NONTRIVIAL_COND_IDS,
) -> AtomLit:
    c_idx = int(allowed_conds[int(rng.integers(0, len(allowed_conds)))])
    if neg is None:
        neg = int(rng.integers(0, 2))
    if rel_mode is None:
        rel_mode = int(rng.integers(1, NUM_REL_MODES))
    return AtomLit(c_idx=c_idx, neg=neg, rel_mode=rel_mode)


def _sample_spec_for_category(
    rng: np.random.Generator,
    category: str,
    want_ood: bool,
) -> CompoundRuleSpec:
    for _ in range(500):
        a_idx = int(rng.integers(0, NUM_ACTIONS))
        if category == "single":
            r = int(ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))])
            c_idx, a_idx = r // NUM_ACTIONS, r % NUM_ACTIONS
            spec = CompoundRuleSpec((AtomLit(c_idx, 0, REL_SELF),), (), a_idx)
        elif category == "neg":
            spec = CompoundRuleSpec((_sample_literal(rng, rel_mode=REL_SELF, neg=1),), (), a_idx)
        elif category == "rel":
            rm = int(rng.integers(1, NUM_REL_MODES))
            if want_ood:
                cond_pool = tuple(c for c in NONTRIVIAL_COND_IDS if ALL_CONDITIONS[c][0] in COMP_OOD_REL_FAMS)
                spec = CompoundRuleSpec((_sample_literal(rng, rel_mode=rm, neg=int(rng.random() < 0.25), allowed_conds=cond_pool),), (), a_idx)
            else:
                spec = CompoundRuleSpec((_sample_literal(rng, rel_mode=rm, neg=int(rng.random() < 0.25)),), (), a_idx)
        elif category == "and":
            neg1, neg2 = (1, 0) if rng.random() < 0.4 else ((0, 1) if rng.random() < 0.5 else (0, 0))
            l1 = _sample_literal(rng, REL_SELF, neg1)
            l2 = _sample_literal(rng, REL_SELF, neg2)
            if l1.c_idx == l2.c_idx:
                continue
            spec = CompoundRuleSpec((l1, l2), (OP_AND,), a_idx)
        elif category == "or":
            neg1, neg2 = (1, 0) if rng.random() < 0.25 else (0, 0)
            l1 = _sample_literal(rng, REL_SELF, neg1)
            l2 = _sample_literal(rng, REL_SELF, neg2)
            if l1.c_idx == l2.c_idx:
                continue
            spec = CompoundRuleSpec((l1, l2), (OP_OR,), a_idx)
        elif category == "nor":
            l1 = _sample_literal(rng, REL_SELF, 1)
            l2 = _sample_literal(rng, REL_SELF, 1)
            if l1.c_idx == l2.c_idx:
                continue
            spec = CompoundRuleSpec((l1, l2), (OP_AND,), a_idx)
        elif category == "nand":
            l1 = _sample_literal(rng, REL_SELF, 1)
            l2 = _sample_literal(rng, REL_SELF, 1)
            if l1.c_idx == l2.c_idx:
                continue
            spec = CompoundRuleSpec((l1, l2), (OP_OR,), a_idx)
        elif category == "xor":
            neg1 = int(rng.random() < 0.3)
            neg2 = int(rng.random() < 0.3)
            l1 = _sample_literal(rng, REL_SELF, neg1)
            l2 = _sample_literal(rng, REL_SELF, neg2)
            if l1.c_idx == l2.c_idx:
                continue
            spec = CompoundRuleSpec((l1, l2), (OP_XOR,), a_idx)
        elif category == "rel_logic":
            rm1 = int(rng.integers(1, NUM_REL_MODES))
            rm2 = int(rng.integers(1, NUM_REL_MODES)) if rng.random() < 0.3 else REL_SELF
            op = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
            l1 = _sample_literal(rng, rm1, int(rng.random() < 0.3))
            l2 = _sample_literal(rng, rm2, int(rng.random() < 0.3))
            if l1.c_idx == l2.c_idx and rm1 == rm2:
                continue
            spec = CompoundRuleSpec((l1, l2), (op,), a_idx)
        elif category == "depth3":
            use_rel = rng.random() < 0.33
            rm1 = int(rng.integers(1, NUM_REL_MODES)) if use_rel else REL_SELF
            l1 = _sample_literal(rng, rm1, int(rng.random() < 0.3))
            l2 = _sample_literal(rng, REL_SELF, int(rng.random() < 0.3))
            l3 = _sample_literal(rng, REL_SELF, int(rng.random() < 0.3))
            if len({l1.c_idx, l2.c_idx, l3.c_idx}) < 2:
                continue
            op1 = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
            op2 = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
            spec = CompoundRuleSpec((l1, l2, l3), (op1, op2), a_idx)
        else:
            raise ValueError(f"Unknown category={category}")

        if want_ood != is_comp_ood_spec(spec):
            continue
        return spec
    raise RuntimeError(f"Failed sampling spec for category={category}, want_ood={want_ood}")


def _is_nondegenerate_on_graph(spec: CompoundRuleSpec, g_nodes: np.ndarray, g_edges: np.ndarray, g_mask: np.ndarray) -> tuple[bool, np.ndarray]:
    atomic = eval_all_atomic_masks(g_nodes, g_edges, g_mask)
    cm = eval_compound_mask(spec, g_nodes, g_edges, g_mask)
    y = apply_compound_rule(spec, g_nodes, g_edges, g_mask)
    if not np.any(y != g_nodes):
        return False, y
    if len(spec.lits) >= 2:
        m_bool = g_mask.astype(bool)
        for lit in spec.lits:
            lm = eval_literal_np(lit, atomic, g_edges, m_bool)
            if np.array_equal(cm, lm) or np.array_equal(cm, m_bool & (~lm)):
                return False, y
    if len(spec.lits) == 1 and spec.lits[0].rel_mode > 0:
        self_lit = AtomLit(spec.lits[0].c_idx, spec.lits[0].neg, REL_SELF)
        sm_self = eval_literal_np(self_lit, atomic, g_edges, g_mask)
        if np.array_equal(cm, sm_self):
            return False, y
    return True, y


def _sample_episode(rng: np.random.Generator, category: str, want_ood: bool) -> dict:
    for _ in range(400):
        spec = _sample_spec_for_category(rng, category, want_ood)
        s_x, s_y, s_e, s_m = [], [], [], []
        ok_sup = True
        tot_chg = 0
        tot_unc = 0
        cm_cat: list[np.ndarray] = []
        l_cats: list[list[np.ndarray]] = [[] for _ in spec.lits]
        self_cats: list[np.ndarray] = []

        for _k in range(SUPPORT_K):
            hit = False
            for _t in range(40):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42))
                y = apply_compound_rule(spec, g.nodes, g.edges, g.node_mask)
                chg = int(np.any(y != g.nodes, axis=-1).sum())
                act = int(g.node_mask.sum())
                if chg >= 1 and (act - chg) >= (0 if category == "single" else 1):
                    s_x.append(g.nodes)
                    s_y.append(y)
                    s_e.append(g.edges)
                    s_m.append(g.node_mask)
                    tot_chg += chg
                    tot_unc += act - chg
                    at = eval_all_atomic_masks(g.nodes, g.edges, g.node_mask)
                    cm = eval_compound_mask(spec, g.nodes, g.edges, g.node_mask)
                    cm_cat.append(cm)
                    for li, lit in enumerate(spec.lits):
                        l_cats[li].append(eval_literal_np(lit, at, g.edges, g.node_mask))
                    if len(spec.lits) == 1 and spec.lits[0].rel_mode > 0:
                        self_cats.append(eval_literal_np(AtomLit(spec.lits[0].c_idx, spec.lits[0].neg, REL_SELF), at, g.edges, g.node_mask))
                    hit = True
                    break
            if not hit:
                ok_sup = False
                break
        if not ok_sup:
            continue
        if category != "single" and (tot_chg < 4 or tot_unc < 4):
            continue

        sx, sy, se, sm = np.stack(s_x), np.stack(s_y), np.stack(s_e), np.stack(s_m)
        cons_single = find_consistent_single_rules(sx, sy, se, sm) if category == "single" else []
        if category == "single" and not cons_single:
            continue
        if category != "single":
            if find_consistent_single_rules(sx, sy, se, sm):
                continue
        if len(spec.lits) >= 2:
            if has_consistent_depth1_compound(sx, sy, se, sm):
                continue
            cm_all = np.concatenate(cm_cat)
            sm_all = np.concatenate(s_m)
            deg = False
            for li in range(len(spec.lits)):
                lm_all = np.concatenate(l_cats[li])
                if np.array_equal(cm_all, lm_all) or np.array_equal(cm_all, sm_all & (~lm_all)):
                    deg = True
                    break
            if deg:
                continue
        if len(spec.lits) == 1 and spec.lits[0].rel_mode > 0:
            if np.array_equal(np.concatenate(cm_cat), np.concatenate(self_cats)):
                continue
        if category == "depth3":
            if has_consistent_depth2_compound(sx, sy, se, sm):
                continue

        # Sample query graph where the rule produces non-trivial changes
        found_q = False
        for _t in range(40):
            qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42))
            ok_q, qy = _is_nondegenerate_on_graph(spec, qg.nodes, qg.edges, qg.node_mask)
            if category == "single":
                if np.any(qy != qg.nodes) and all(np.array_equal(apply_known_rule(rc, qg.nodes, qg.edges, qg.node_mask), qy) for rc in cons_single):
                    found_q = True
                    break
            elif ok_q or (_t >= 20 and np.any(qy != qg.nodes)):
                found_q = True
                break
        if not found_q:
            continue

        lit_c = [-1, -1, -1]
        lit_neg = [0, 0, 0]
        lit_rel = [0, 0, 0]
        for li, lit in enumerate(spec.lits):
            lit_c[li] = lit.c_idx
            lit_neg[li] = lit.neg
            lit_rel[li] = lit.rel_mode
        ops_arr = [-1, -1]
        for oi, ov in enumerate(spec.ops):
            ops_arr[oi] = ov

        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": qg.nodes,
            "query_y": qy,
            "query_edges": qg.edges,
            "query_mask": qg.node_mask,
            "lit_c": np.array(lit_c, dtype=np.int64),
            "lit_neg": np.array(lit_neg, dtype=np.int64),
            "lit_rel": np.array(lit_rel, dtype=np.int64),
            "ops": np.array(ops_arr, dtype=np.int64),
            "n_lits": len(spec.lits),
            "a_idx": spec.a_idx,
            "category": CAT_NAMES.index(category),
            "is_contra": 0,
        }
    raise RuntimeError(f"Failed sampling episode for category={category}, want_ood={want_ood}")


def _sample_contradictory_episode(rng: np.random.Generator) -> dict:
    """Sample contradictory 4-pair episode matching surface mutation stats with zero Depth<=2 solutions."""
    cats = ("and", "or", "nor", "nand", "xor", "rel_logic")
    for _ in range(400):
        cat = cats[int(rng.integers(0, len(cats)))]
        s1 = _sample_spec_for_category(rng, cat, want_ood=False)
        s2 = _sample_spec_for_category(rng, cat, want_ood=False)
        if s1 == s2:
            continue
        # Match action index so contradiction is genuinely in condition logic, not noisy target attr
        s2 = CompoundRuleSpec(s2.lits, s2.ops, s1.a_idx)
        odd_mask = [k in (1, 3, 5) for k in range(SUPPORT_K)]
        s_x, s_y, s_e, s_m = [], [], [], []
        ok_sup = True
        for k in range(SUPPORT_K):
            sk = s2 if odd_mask[k] else s1
            hit = False
            for _t in range(30):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42))
                y = apply_compound_rule(sk, g.nodes, g.edges, g.node_mask)
                if np.any(y != g.nodes):
                    s_x.append(g.nodes)
                    s_y.append(y)
                    s_e.append(g.edges)
                    s_m.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok_sup = False
                break
        if not ok_sup:
            continue
        sx, sy, se, sm = np.stack(s_x), np.stack(s_y), np.stack(s_e), np.stack(s_m)
        if has_consistent_depth2_compound(sx, sy, se, sm):
            continue
        qg = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42))
        qy = apply_compound_rule(s1, qg.nodes, qg.edges, qg.node_mask)
        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": qg.nodes,
            "query_y": qy,
            "query_edges": qg.edges,
            "query_mask": qg.node_mask,
            "lit_c": np.array([-1, -1, -1], dtype=np.int64),
            "lit_neg": np.array([0, 0, 0], dtype=np.int64),
            "lit_rel": np.array([0, 0, 0], dtype=np.int64),
            "ops": np.array([-1, -1], dtype=np.int64),
            "n_lits": 0,
            "a_idx": -1,
            "category": CAT_CONTRA,
            "is_contra": 1,
        }
    raise RuntimeError("Failed sampling contradictory compound episode")


def generate_compound_split(
    split: str,
    seed: int,
    counts: dict[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Deterministically generate a Phase 5 compound-logic dataset split."""
    if split not in _DEFAULT_COUNTS:
        raise ValueError(f"Unknown split={split}")
    cfg = dict(_DEFAULT_COUNTS[split] if counts is None else counts)
    offsets = {"train": 101, "val": 202, "test_id": 303, "test_comp_ood": 404, "test_depth3_ood": 505}
    rng = np.random.default_rng(int(seed) * 1009 + offsets[split])
    want_ood = split == "test_comp_ood"

    eps: list[dict] = []
    for cat, n in cfg.items():
        if n <= 0:
            continue
        if cat == "contra":
            for _ in range(n):
                eps.append(_sample_contradictory_episode(rng))
        else:
            for _ in range(n):
                eps.append(_sample_episode(rng, cat, want_ood=want_ood))

    perm = rng.permutation(len(eps))
    eps = [eps[int(i)] for i in perm]
    return {
        "support_x": torch.from_numpy(np.stack([e["support_x"] for e in eps])).long(),
        "support_y": torch.from_numpy(np.stack([e["support_y"] for e in eps])).long(),
        "support_edges": torch.from_numpy(np.stack([e["support_edges"] for e in eps])).long(),
        "support_mask": torch.from_numpy(np.stack([e["support_mask"] for e in eps])).bool(),
        "query_x": torch.from_numpy(np.stack([e["query_x"] for e in eps])).long(),
        "query_y": torch.from_numpy(np.stack([e["query_y"] for e in eps])).long(),
        "query_edges": torch.from_numpy(np.stack([e["query_edges"] for e in eps])).long(),
        "query_mask": torch.from_numpy(np.stack([e["query_mask"] for e in eps])).bool(),
        "lit_c": torch.from_numpy(np.stack([e["lit_c"] for e in eps])).long(),
        "lit_neg": torch.from_numpy(np.stack([e["lit_neg"] for e in eps])).long(),
        "lit_rel": torch.from_numpy(np.stack([e["lit_rel"] for e in eps])).long(),
        "ops": torch.from_numpy(np.stack([e["ops"] for e in eps])).long(),
        "n_lits": torch.tensor([e["n_lits"] for e in eps], dtype=torch.long),
        "a_idx": torch.tensor([e["a_idx"] for e in eps], dtype=np.int64 if False else torch.long),
        "category": torch.tensor([e["category"] for e in eps], dtype=torch.long),
        "is_contra": torch.tensor([e["is_contra"] for e in eps], dtype=torch.long),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data_graph/phase5"))
    p.add_argument("--seed", type=int, default=20261123)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for sp in ("train", "val", "test_id", "test_comp_ood", "test_depth3_ood"):
        ts = time.perf_counter()
        d = generate_compound_split(sp, args.seed)
        out_p = args.out_dir / f"{sp}.pt"
        torch.save(d, out_p)
        print(f"saved {out_p}: N={len(d['n_lits'])} ({time.perf_counter() - ts:.1f}s)", flush=True)
    print(f"done all splits in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
