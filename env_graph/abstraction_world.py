"""Phase 6 (Task 6-1): Wake-Sleep spontaneous abstraction benchmark & Depth-4 oracle.

Generates zero-leakage Wake/Random/Transfer splits for evaluating:
- 6A: Concrete 2-step Macro MDL Discovery -> 4-step (ID & Comp-OOD) and 5-6-step composition
- 6B: Compound Condition Subtree Promotion -> Depth-3, Depth-4, Few-Shot (K=3), and Attribute-Relay Schema (Comp-OOD)
- 6C: Poison resistance (contradictory Wake items) and anti-over-abstraction (structureless random streams)

Strict isolation: Wake streams use ONLY `ID_RULE_IDS` / `!is_comp_ood_spec`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch

from env_graph.compound_logic import (
    AtomLit,
    CAT_AND,
    CAT_NAND,
    CAT_NOR,
    CAT_OR,
    CAT_REL_LOGIC,
    CAT_XOR,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_XOR,
    REL_IN_ANY,
    REL_OUT_ANY,
    REL_SELF,
    _sample_contradictory_episode as _sample_contra_compound,
    _sample_spec_for_category,
    combine_bool_np,
    eval_all_actions_np,
    eval_all_atomic_masks,
    eval_compound_mask,
    eval_literal_np,
    has_consistent_depth1_compound,
    has_consistent_depth2_compound,
    is_comp_ood_spec,
)
from env_graph.concept_world import MAX_ENTITIES, MIN_ENTITIES, NUM_ATTRS, sample_random_graph
from env_graph.multistep import (
    _sample_contradictory_2step,
    apply_rule_sequence,
    has_consistent_two_step,
    is_causal_pair,
    rule_writes_attr,
)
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

ID_RULE_SET = frozenset(ID_RULE_IDS)
COMP_OOD_RULE_SET = frozenset(COMP_OOD_RULE_IDS)


@dataclass(frozen=True)
class NestedCondNode:
    """Recursive binary boolean tree combining `CompoundRuleSpec | NestedCondNode` leaves."""

    op: int
    left: "CompoundRuleSpec | NestedCondNode"
    right: "CompoundRuleSpec | NestedCondNode"


def eval_nested_cond_mask(
    expr: CompoundRuleSpec | NestedCondNode,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Evaluate arbitrary-depth `CompoundRuleSpec | NestedCondNode` mask `(N,)` bool."""
    if isinstance(expr, CompoundRuleSpec):
        return eval_compound_mask(expr, nodes, edges, node_mask)
    m_l = eval_nested_cond_mask(expr.left, nodes, edges, node_mask)
    m_r = eval_nested_cond_mask(expr.right, nodes, edges, node_mask)
    return combine_bool_np(m_l, m_r, expr.op, node_mask)


def apply_nested_cond_rule(
    expr: CompoundRuleSpec | NestedCondNode,
    a_idx: int,
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    """Apply condition `expr` + action `a_idx` to `(N, 4)` graph."""
    m_bool = node_mask.astype(bool)
    base = np.where(m_bool[:, None], nodes, 0).astype(np.int64)
    cmask = eval_nested_cond_mask(expr, nodes, edges, m_bool)
    act_out = eval_all_actions_np(nodes, edges, m_bool)[int(a_idx)]
    return np.where(cmask[:, None], act_out, base)


def _select_hidden_macros(rng: np.random.Generator, n_macros: int = 8) -> list[tuple[int, int]]:
    """Select `n_macros` non-degenerate distinct 2-step ID rule pairs with diverse behavior."""
    probe = [sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40)) for _ in range(12)]
    cands: list[tuple[int, int]] = []
    seen_rules: set[int] = set()
    used_sigs: list[np.ndarray] = []

    id_list = list(ID_RULE_IDS)
    for _ in range(2000):
        if len(cands) >= n_macros:
            break
        r1 = int(id_list[int(rng.integers(0, len(id_list)))])
        r2 = int(id_list[int(rng.integers(0, len(id_list)))])
        if r1 == r2 or r1 in seen_rules or r2 in seen_rules:
            continue
        if rule_writes_attr(r1) == rule_writes_attr(r2) and not is_causal_pair(r1, r2):
            continue
        # Check non-degeneracy on probes: both steps activate, output != step1, output != step2, and no single rule matches
        sx = np.stack([g.nodes for g in probe[:4]])
        se = np.stack([g.edges for g in probe[:4]])
        sm = np.stack([g.node_mask for g in probe[:4]])
        sy_list = []
        active_cnt = 0
        for g in probe:
            y, mids = apply_rule_sequence([r1, r2], g.nodes, g.edges, g.node_mask)
            if np.any(mids[0] != g.nodes) and np.any(y != mids[0]) and np.any(y != g.nodes):
                active_cnt += 1
            sy_list.append(y)
        if active_cnt < 8:
            continue
        sy = np.stack(sy_list[:4])
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        sig = np.concatenate([y[g.node_mask] for y, g in zip(sy_list, probe)], axis=0)
        if any(np.mean(sig == prev) > 0.90 for prev in used_sigs):
            continue
        used_sigs.append(sig)
        seen_rules.add(r1)
        seen_rules.add(r2)
        cands.append((r1, r2))
    if len(cands) < n_macros:
        raise RuntimeError(f"Only found {len(cands)}/{n_macros} distinct macros")
    return cands


def _select_hidden_predicates(rng: np.random.Generator, n_preds: int = 8) -> list[CompoundRuleSpec]:
    """Select `n_preds` distinct non-OOD Depth-2 compound condition predicates (`0..7`)."""
    probe = [sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42)) for _ in range(16)]
    cats = ("and", "and_not", "nor", "or", "nand", "xor", "rel_logic", "and")
    preds: list[CompoundRuleSpec] = []
    used_masks: list[np.ndarray] = []

    for ci, cat in enumerate(cats[:n_preds]):
        found = False
        for _ in range(1000):
            if cat == "and_not":
                sp = _sample_spec_for_category(rng, "and", want_ood=False)
                l0 = AtomLit(sp.lits[0].c_idx, 0, sp.lits[0].rel_mode)
                l1 = AtomLit(sp.lits[1].c_idx, 1, sp.lits[1].rel_mode)
                sp = CompoundRuleSpec((l0, l1), (OP_AND,), 0)
            else:
                sp = _sample_spec_for_category(rng, cat, want_ood=False)
                if cat == "and" and (sp.lits[0].neg != 0 or sp.lits[1].neg != 0):
                    sp = CompoundRuleSpec(
                        (AtomLit(sp.lits[0].c_idx, 0, sp.lits[0].rel_mode), AtomLit(sp.lits[1].c_idx, 0, sp.lits[1].rel_mode)),
                        (OP_AND,),
                        0,
                    )
            if is_comp_ood_spec(sp):
                continue
            masks = np.concatenate([eval_compound_mask(sp, g.nodes, g.edges, g.node_mask)[g.node_mask] for g in probe])
            rate = float(masks.mean())
            if not (0.12 <= rate <= 0.85):
                continue
            # Ensure distinctness from all 20 atomic masks and prior hidden predicates
            atom_all = np.concatenate([eval_all_atomic_masks(g.nodes, g.edges, g.node_mask)[:, g.node_mask] for g in probe], axis=1)
            if any(float(np.mean(masks == atom_all[a])) >= 0.88 for a in range(atom_all.shape[0])):
                continue
            if any(float(np.mean(masks == pm)) >= 0.86 or float(np.mean(masks == (~pm))) >= 0.86 for pm in used_masks):
                continue
            used_masks.append(masks)
            preds.append(CompoundRuleSpec(sp.lits, sp.ops, 0))
            found = True
            break
        if not found:
            raise RuntimeError(f"Failed selecting hidden predicate #{ci} ({cat})")
    return preds


def _sample_rule_seq_episode(
    rng: np.random.Generator,
    rule_seq: list[int],
    support_k: int,
    require_no_2step: bool = False,
    macro_ids: list[int] | None = None,
) -> dict:
    L = len(rule_seq)
    for _ in range(500):
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok_s = True
        for _k in range(support_k):
            hit = False
            for _t in range(45):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40))
                y, mids = apply_rule_sequence(rule_seq, g.nodes, g.edges, g.node_mask)
                step_changes = sum(int(np.any(mids[j] != (g.nodes if j == 0 else mids[j - 1]))) for j in range(L))
                if np.any(y != g.nodes) and step_changes >= min(L, max(2, L - 1)):
                    sx_l.append(g.nodes)
                    sy_l.append(y)
                    se_l.append(g.edges)
                    sm_l.append(g.node_mask)
                    hit = True
                    break
            if not hit:
                ok_s = False
                break
        if not ok_s:
            continue
        sx, sy, se, sm = np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        if require_no_2step and has_consistent_two_step(sx, sy, se, sm):
            continue

        qg = None
        qy = None
        for _t in range(45):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.40))
            y, _ = apply_rule_sequence(rule_seq, g.nodes, g.edges, g.node_mask)
            if np.any(y != g.nodes):
                qg, qy = g, y
                break
        if qg is None or qy is None:
            continue
        pad_seq = list(rule_seq) + [-1] * (6 - L)
        m_pad = (list(macro_ids) if macro_ids else []) + [-1] * (3 - (len(macro_ids) if macro_ids else 0))
        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": qg.nodes,
            "query_y": qy,
            "query_edges": qg.edges,
            "query_mask": qg.node_mask,
            "rule_seq": np.array(pad_seq[:6], dtype=np.int64),
            "n_steps": L,
            "macro_ids": np.array(m_pad[:3], dtype=np.int64),
            "is_contra": 0,
        }
    raise RuntimeError(f"Failed sampling seq episode {rule_seq}")


def _sample_cond_episode(
    rng: np.random.Generator,
    expr: CompoundRuleSpec | NestedCondNode,
    a_idx: int,
    support_k: int,
    pred_id: int = -1,
    require_no_depth2: bool = False,
) -> dict:
    for _ in range(500):
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok_s = True
        tot_chg, tot_unc = 0, 0
        for _k in range(support_k):
            hit = False
            for _t in range(45):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42))
                y = apply_nested_cond_rule(expr, a_idx, g.nodes, g.edges, g.node_mask)
                chg = int(np.any(y != g.nodes, axis=-1).sum())
                act = int(g.node_mask.sum())
                if chg >= 1 and (act - chg) >= 1:
                    sx_l.append(g.nodes)
                    sy_l.append(y)
                    se_l.append(g.edges)
                    sm_l.append(g.node_mask)
                    tot_chg += chg
                    tot_unc += act - chg
                    hit = True
                    break
            if not hit:
                ok_s = False
                break
        if not ok_s or tot_chg < support_k or tot_unc < support_k:
            continue
        sx, sy, se, sm = np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)
        if find_consistent_single_rules(sx, sy, se, sm):
            continue
        if has_consistent_depth1_compound(sx, sy, se, sm):
            continue
        if require_no_depth2 and has_consistent_depth2_compound(sx, sy, se, sm):
            continue

        qg = None
        qy = None
        for _t in range(45):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42))
            y = apply_nested_cond_rule(expr, a_idx, g.nodes, g.edges, g.node_mask)
            if np.any(y != g.nodes):
                qg, qy = g, y
                break
        if qg is None or qy is None:
            continue
        return {
            "support_x": sx,
            "support_y": sy,
            "support_edges": se,
            "support_mask": sm,
            "query_x": qg.nodes,
            "query_y": qy,
            "query_edges": qg.edges,
            "query_mask": qg.node_mask,
            "a_idx": int(a_idx),
            "pred_id": int(pred_id),
            "is_contra": 0,
        }
    raise RuntimeError(f"Failed sampling cond episode (a_idx={a_idx})")


def _pack_dict(eps: list[dict]) -> dict[str, torch.Tensor]:
    keys = list(eps[0].keys())
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        vals = [e[k] for e in eps]
        if isinstance(vals[0], np.ndarray):
            arr = np.stack(vals, axis=0)
            out[k] = torch.from_numpy(arr).bool() if arr.dtype == np.bool_ else torch.from_numpy(arr).long()
        else:
            out[k] = torch.tensor(vals, dtype=torch.long)
    return out


def _pad_contra_to_6(e: dict, target_k: int) -> dict:
    # Align tensor keys for macro or cond streams cleanly
    return {
        "support_x": e["support_x"][:target_k],
        "support_y": e["support_y"][:target_k],
        "support_edges": e["support_edges"][:target_k],
        "support_mask": e["support_mask"][:target_k],
        "query_x": e["query_x"],
        "query_y": e["query_y"],
        "query_edges": e["query_edges"],
        "query_mask": e["query_mask"],
    }


def _pack_cond_exprs_meta(preds: list[CompoundRuleSpec]) -> dict[str, torch.Tensor]:
    lit_c = np.array([[p.lits[0].c_idx, p.lits[1].c_idx] for p in preds], dtype=np.int64)
    lit_neg = np.array([[p.lits[0].neg, p.lits[1].neg] for p in preds], dtype=np.int64)
    lit_rel = np.array([[p.lits[0].rel_mode, p.lits[1].rel_mode] for p in preds], dtype=np.int64)
    ops = np.array([p.ops[0] for p in preds], dtype=np.int64)
    return {
        "lit_c": torch.from_numpy(lit_c),
        "lit_neg": torch.from_numpy(lit_neg),
        "lit_rel": torch.from_numpy(lit_rel),
        "ops": torch.from_numpy(ops),
    }


def _collect_state_relay_pairs(pool: tuple[int, ...], require_comp_ood: bool) -> list[tuple[int, int, int]]:
    """Return `(r1, r2, state_val)` triples where `r1` sets `STATE=s` and `r2` reads `STATE==s`."""
    triples: list[tuple[int, int, int]] = []
    for r1 in pool:
        d1 = decode_known_rule(r1)
        if d1["action_family"] != "set_state":
            continue
        s_val = int(d1["action_param"])
        for r2 in pool:
            if r1 == r2:
                continue
            d2 = decode_known_rule(r2)
            if d2["cond_family"] == "state" and int(d2["cond_param"]) == s_val:
                if require_comp_ood:
                    if (r1 in COMP_OOD_RULE_SET) or (r2 in COMP_OOD_RULE_SET):
                        triples.append((int(r1), int(r2), s_val))
                else:
                    if (r1 in ID_RULE_SET) and (r2 in ID_RULE_SET):
                        triples.append((int(r1), int(r2), s_val))
    return triples


def generate_phase6_benchmark(seed: int = 20261124) -> dict[str, dict[str, torch.Tensor]]:
    """Generate deterministic zero-leakage Phase 6 Wake-Sleep + Transfer suites."""
    rng = np.random.default_rng(int(seed))
    t0 = time.perf_counter()

    # 1. Hidden macros (ID only) & hidden Depth-2 compound predicates (non-Comp-OOD only)
    macros = _select_hidden_macros(rng, n_macros=8)
    preds = _select_hidden_predicates(rng, n_preds=8)
    print(f"[6-1] Selected {len(macros)} macros & {len(preds)} predicates ({time.perf_counter() - t0:.1f}s)", flush=True)

    id_list = list(ID_RULE_IDS)
    comp_list = list(COMP_OOD_RULE_IDS)
    macro_rule_set = {r for pair in macros for r in pair}
    non_macro_id = [r for r in id_list if r not in macro_rule_set]

    # --- 6A: wake_macro_stream (180 eps: 120 macro instances + 30 random 2-step + 30 contra) ---
    wake_m_eps: list[dict] = []
    for mi, (mr1, mr2) in enumerate(macros):
        for j in range(15):
            mod = j % 3
            while True:
                if mod == 0:
                    seq = [mr1, mr2]
                elif mod == 1:
                    r_x = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                    while rule_writes_attr(r_x) in (rule_writes_attr(mr1), rule_writes_attr(mr2)):
                        r_x = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                    seq = [mr1, mr2, r_x]
                else:
                    r_x = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                    while rule_writes_attr(r_x) in (rule_writes_attr(mr1), rule_writes_attr(mr2)):
                        r_x = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                    seq = [r_x, mr1, mr2]
                try:
                    wake_m_eps.append(_sample_rule_seq_episode(rng, seq, support_k=4, macro_ids=[mi]))
                    break
                except RuntimeError:
                    continue

    used_rand_pairs: set[tuple[int, int]] = set(macros)
    for _ in range(30):
        while True:
            ra = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
            rb = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
            if ra != rb and (ra, rb) not in used_rand_pairs and rule_writes_attr(ra) != rule_writes_attr(rb):
                try:
                    ep_r = _sample_rule_seq_episode(rng, [ra, rb], support_k=4)
                    used_rand_pairs.add((ra, rb))
                    wake_m_eps.append(ep_r)
                    break
                except RuntimeError:
                    continue

    for ci in range(30):
        c2 = _sample_contradictory_2step(rng, causal=(ci % 2 == 0))
        while c2["support_x"].shape[0] < 4:
            c2["support_x"] = np.concatenate([c2["support_x"], c2["support_x"][:1]], axis=0)
            c2["support_y"] = np.concatenate([c2["support_y"], c2["support_y"][:1]], axis=0)
            c2["support_edges"] = np.concatenate([c2["support_edges"], c2["support_edges"][:1]], axis=0)
            c2["support_mask"] = np.concatenate([c2["support_mask"], c2["support_mask"][:1]], axis=0)
        wake_m_eps.append({
            **_pad_contra_to_6(c2, 4),
            "rule_seq": np.full((6,), -1, dtype=np.int64),
            "n_steps": 0,
            "macro_ids": np.full((3,), -1, dtype=np.int64),
            "is_contra": 1,
        })
    wake_m_eps = [wake_m_eps[int(i)] for i in rng.permutation(len(wake_m_eps))]

    # --- 6A: rand_macro_stream (120 unique non-repeating ID pairs) ---
    rand_m_eps: list[dict] = []
    for _ in range(120):
        while True:
            ra = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
            rb = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
            if ra != rb and (ra, rb) not in used_rand_pairs and rule_writes_attr(ra) != rule_writes_attr(rb):
                try:
                    ep_r = _sample_rule_seq_episode(rng, [ra, rb], support_k=4)
                    used_rand_pairs.add((ra, rb))
                    rand_m_eps.append(ep_r)
                    break
                except RuntimeError:
                    continue

    # --- 6A: test_4step_macro_id (120 eps) & test_4step_macro_comp_ood (120 eps) ---
    t4_id_eps: list[dict] = []
    for k in range(120):
        mi = k % len(macros)
        while True:
            if k < 60:
                mj = (mi + 1 + int(rng.integers(0, len(macros) - 1))) % len(macros)
                seq = [*macros[mi], *macros[mj]]
                mids = [mi, mj]
            else:
                rx = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                ry = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                while ry == rx:
                    ry = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                seq = [*macros[mi], rx, ry] if k % 2 == 0 else [rx, *macros[mi], ry]
                mids = [mi]
            try:
                t4_id_eps.append(_sample_rule_seq_episode(rng, seq, support_k=4, require_no_2step=True, macro_ids=mids))
                break
            except RuntimeError:
                continue

    t4_ood_eps: list[dict] = []
    for k in range(120):
        mi = k % len(macros)
        while True:
            rc1 = int(comp_list[int(rng.integers(0, len(comp_list)))])
            pool2 = comp_list if k % 2 == 0 else non_macro_id
            rc2 = int(pool2[int(rng.integers(0, len(pool2)))])
            while rc2 == rc1:
                rc2 = int(pool2[int(rng.integers(0, len(pool2)))])
            seq = [*macros[mi], rc1, rc2] if k % 2 == 0 else [rc1, *macros[mi], rc2]
            try:
                t4_ood_eps.append(_sample_rule_seq_episode(rng, seq, support_k=4, require_no_2step=True, macro_ids=[mi]))
                break
            except RuntimeError:
                continue

    # --- 6A: test_56step_macro (100 eps: 50 5-step + 50 6-step) ---
    t56_eps: list[dict] = []
    for k in range(100):
        while True:
            perm_m = rng.permutation(len(macros)).tolist()
            mi, mj, mk = perm_m[0], perm_m[1], perm_m[2]
            if k < 50:
                rx = int(non_macro_id[int(rng.integers(0, len(non_macro_id)))])
                seq = [*macros[mi], *macros[mj], rx]
                mids = [mi, mj]
            else:
                seq = [*macros[mi], *macros[mj], *macros[mk]]
                mids = [mi, mj, mk]
            try:
                t56_eps.append(_sample_rule_seq_episode(rng, seq, support_k=4, require_no_2step=True, macro_ids=mids))
                break
            except RuntimeError:
                continue

    print(f"[6-1] Macro streams ready ({time.perf_counter() - t0:.1f}s)", flush=True)

    # --- 6B: wake_cond_stream (160 eps: 120 hidden preds with >=5 distinct actions each + 20 rand + 20 contra) ---
    wake_acts_all = list(range(NUM_ACTIONS))
    wake_c_eps: list[dict] = []
    for pi, pred_sp in enumerate(preds):
        safe_acts = [
            ai for ai in wake_acts_all
            if not is_comp_ood_spec(CompoundRuleSpec(pred_sp.lits, pred_sp.ops, ai))
        ]
        # Keep only actions that actually mutate nodes selected by pred_sp on probe boards
        g_probe = [sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.42)) for _ in range(8)]
        active_acts = [
            ai for ai in safe_acts
            if any(np.any(apply_nested_cond_rule(pred_sp, ai, g.nodes, g.edges, g.node_mask) != g.nodes) for g in g_probe)
        ]
        if len(active_acts) < 4:
            active_acts = [
                ai for ai in wake_acts_all
                if any(np.any(apply_nested_cond_rule(pred_sp, ai, g.nodes, g.edges, g.node_mask) != g.nodes) for g in g_probe)
            ]
        for j in range(15):
            off = 0
            while True:
                ai = int(active_acts[(j + off) % len(active_acts)])
                try:
                    wake_c_eps.append(_sample_cond_episode(rng, pred_sp, ai, support_k=6, pred_id=pi))
                    break
                except RuntimeError:
                    off += 1
                    if off > len(active_acts) * 2:
                        raise

    for _ in range(20):
        while True:
            cat_d = ("and", "or", "nor", "nand", "xor")[int(rng.integers(0, 5))]
            sp_d = _sample_spec_for_category(rng, cat_d, want_ood=False)
            try:
                wake_c_eps.append(_sample_cond_episode(rng, sp_d, sp_d.a_idx, support_k=6, pred_id=-1))
                break
            except RuntimeError:
                continue

    for _ in range(20):
        cc = _sample_contra_compound(rng)
        wake_c_eps.append({
            **_pad_contra_to_6(cc, 6),
            "a_idx": -1,
            "pred_id": -1,
            "is_contra": 1,
        })
    wake_c_eps = [wake_c_eps[int(i)] for i in rng.permutation(len(wake_c_eps))]

    # --- 6B: rand_cond_stream (100 unique non-repeating Depth-2 expressions) ---
    rand_c_eps: list[dict] = []
    seen_cond_sets: set[tuple] = {tuple(sorted((l.c_idx, l.neg, l.rel_mode) for l in p.lits)) for p in preds}
    for _ in range(100):
        while True:
            cat_r = ("and", "or", "nor", "nand", "xor", "rel_logic")[int(rng.integers(0, 6))]
            sp_r = _sample_spec_for_category(rng, cat_r, want_ood=False)
            key = (tuple(sorted((l.c_idx, l.neg, l.rel_mode) for l in sp_r.lits)), sp_r.ops)
            if key not in seen_cond_sets:
                try:
                    ep_rc = _sample_cond_episode(rng, sp_r, sp_r.a_idx, support_k=6, pred_id=-1)
                    seen_cond_sets.add(key)
                    rand_c_eps.append(ep_rc)
                    break
                except RuntimeError:
                    continue

    # --- 6B: test_depth3_transfer (120 eps: op2(P_k, L3) -> a_new) ---
    d3_eps: list[dict] = []
    for k in range(120):
        pi = k % len(preds)
        pred_sp = preds[pi]
        op_top = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
        while True:
            ai = int(rng.integers(0, NUM_ACTIONS))
            c3 = int(rng.integers(1, len(ALL_CONDITIONS)))
            if c3 in (pred_sp.lits[0].c_idx, pred_sp.lits[1].c_idx):
                continue
            l3 = CompoundRuleSpec((AtomLit(c3, int(rng.random() < 0.35), REL_SELF),), (), ai)
            tree = NestedCondNode(op_top, pred_sp, l3)
            g_chk = sample_random_graph(rng)
            mt = eval_nested_cond_mask(tree, g_chk.nodes, g_chk.edges, g_chk.node_mask)
            mp = eval_compound_mask(pred_sp, g_chk.nodes, g_chk.edges, g_chk.node_mask)
            ml = eval_compound_mask(l3, g_chk.nodes, g_chk.edges, g_chk.node_mask)
            if not np.array_equal(mt, mp) and not np.array_equal(mt, ml):
                try:
                    d3_eps.append(_sample_cond_episode(rng, tree, ai, support_k=6, pred_id=pi, require_no_depth2=True))
                    break
                except RuntimeError:
                    continue

    # --- 6B: test_depth4_transfer (100 eps: op_top(P_i, P_j) -> a_new) ---
    d4_eps: list[dict] = []
    for k in range(100):
        pi = k % len(preds)
        pj = (pi + 1 + int(rng.integers(0, len(preds) - 1))) % len(preds)
        op_top = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
        while True:
            ai = int(rng.integers(0, NUM_ACTIONS))
            tree = NestedCondNode(op_top, preds[pi], preds[pj])
            try:
                d4_eps.append(_sample_cond_episode(rng, tree, ai, support_k=6, pred_id=pi, require_no_depth2=True))
                break
            except RuntimeError:
                pj = (pj + 1) % len(preds)
                if pj == pi:
                    pj = (pi + 1) % len(preds)
                op_top = int(rng.choice([OP_AND, OP_OR, OP_XOR]))

    # --- 6B: test_fewshot_k3 (120 eps, SUPPORT_K=3, unseen P_k x a_new pairs) ---
    fs_eps: list[dict] = []
    for k in range(120):
        pi = k % len(preds)
        pred_sp = preds[pi]
        while True:
            ai = int(rng.integers(0, NUM_ACTIONS))
            try:
                fs_eps.append(_sample_cond_episode(rng, pred_sp, ai, support_k=3, pred_id=pi))
                break
            except RuntimeError:
                continue

    # --- 6B: wake_relay_stream (80 distinct non-repeating ID state-relay chains) & test_relay_comp_ood (120 eps) ---
    id_relays = _collect_state_relay_pairs(ID_RULE_IDS, require_comp_ood=False)
    ood_relays = _collect_state_relay_pairs(ID_RULE_IDS + COMP_OOD_RULE_IDS, require_comp_ood=True)
    rng.shuffle(id_relays)
    rng.shuffle(ood_relays)

    wake_rel_eps: list[dict] = []
    for r1, r2, _sv in id_relays:
        if len(wake_rel_eps) >= 80:
            break
        try:
            wake_rel_eps.append(_sample_rule_seq_episode(rng, [r1, r2], support_k=4))
        except RuntimeError:
            continue

    t_rel_ood_eps: list[dict] = []
    idx_ro = 0
    while len(t_rel_ood_eps) < 120:
        r1, r2, _sv = ood_relays[idx_ro % len(ood_relays)]
        idx_ro += 1
        try:
            t_rel_ood_eps.append(_sample_rule_seq_episode(rng, [r1, r2], support_k=4))
        except RuntimeError:
            continue

    print(f"[6-1] All Phase 6 splits built in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "meta_macros": {
            "macros": torch.tensor(macros, dtype=torch.long),
        },
        "meta_preds": _pack_cond_exprs_meta(preds),
        "wake_macro_stream": _pack_dict(wake_m_eps),
        "rand_macro_stream": _pack_dict(rand_m_eps),
        "test_4step_macro_id": _pack_dict(t4_id_eps),
        "test_4step_macro_comp_ood": _pack_dict(t4_ood_eps),
        "test_56step_macro": _pack_dict(t56_eps),
        "wake_cond_stream": _pack_dict(wake_c_eps),
        "rand_cond_stream": _pack_dict(rand_c_eps),
        "test_depth3_transfer": _pack_dict(d3_eps),
        "test_depth4_transfer": _pack_dict(d4_eps),
        "test_fewshot_k3": _pack_dict(fs_eps),
        "wake_relay_stream": _pack_dict(wake_rel_eps),
        "test_relay_comp_ood": _pack_dict(t_rel_ood_eps),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data_graph/phase6"))
    p.add_argument("--seed", type=int, default=20261124)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_phase6_benchmark(args.seed)
    for name, data in splits.items():
        out_p = args.out_dir / f"{name}.pt"
        torch.save(data, out_p)
        first_val = next(iter(data.values()))
        print(f"saved {out_p}: N={first_val.shape[0]}", flush=True)


if __name__ == "__main__":
    main()
