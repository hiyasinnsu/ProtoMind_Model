"""Phase 9 (Task 9-1): Associative Memory Space benchmark & disjoint splits (`env_graph/assoc_world.py`).

Generates zero-leakage datasets in `data_graph/phase9/`:
- `coord_train.pt` (N=1200) & `coord_val.pt` (N=240): multi-view contrastive episodes (`K=4, Q=2`)
  over `BASE_ATOMIC_IDS` + ID compound (`AND/AND_NOT/OR/XOR`) + ID `IfBranch` rules.
  Zero overlap with `OOD_DYNAMIC_ATOMIC_IDS` (`COMP_OOD`) or `ABSENT_RULE_IDS`.
- `memory_bank_spec.pt`: clean support examples `(sx, sy, se, sm)` for inserting `148` base memories
  (`120` atomic + `16` ID compound + `12` ID `IfBranch`) + `44` unseen OOD dynamic memories
  (`24` `COMP_OOD` atomic + `12` OOD compound + `8` OOD `IfBranch`) PURELY from visual examples.
- `id_mem_test.pt` (N=120): recall & System-2 verification on base memory entries.
- `ood_dynamic_test.pt` (N=90): recall & System-2 verification after online insertion of unseen OOD entries.
- `chain_assoc_test.pt` (N=120): genuine 2-hop causal chains `y = B(A(x))` with `A, B in BASE_ATOMIC_IDS`.
- `absent_distractor_test.pt` (N=60): 30 episodes from held-out `ABSENT_RULE_IDS` + 30 contradictory mixes.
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
    ID_GUARD_CINDS,
    OOD_GUARD_CINDS,
    apply_if_branch_gt,
    eval_board_guard_gt,
)
from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_XOR,
    REL_SELF,
    apply_compound_rule,
    eval_all_atomic_masks,
)
from env_graph.concept_world import (
    ATTR_CARD,
    MAX_ENTITIES,
    MIN_ENTITIES,
    NUM_ATTRS,
    sample_random_graph,
)
from env_graph.multistep import apply_rule_sequence, is_causal_pair
from env_graph.rules import (
    ALL_ACTIONS,
    ALL_CONDITIONS,
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    apply_known_rule,
    find_consistent_single_rules,
)

# Deterministic disjoint rule partitions over `ID_RULE_IDS` (len=212) and `COMP_OOD_RULE_IDS` (len=64)
_NONTRIVIAL_ID: tuple[int, ...] = tuple(r for r in ID_RULE_IDS if (r // NUM_ACTIONS) >= 1)
# Reserve 28 ID rules (diverse across cond/act) strictly for 9C `absent_distractor_test`
ABSENT_RULE_IDS: tuple[int, ...] = tuple(_NONTRIVIAL_ID[i] for i in range(3, len(_NONTRIVIAL_ID), 7))[:28]
_ABSENT_SET = frozenset(ABSENT_RULE_IDS)
_REM_ID: list[int] = [r for r in ID_RULE_IDS if r not in _ABSENT_SET]
# Pick 120 atomic base rules ensuring strong coverage of causal `state`/`kind` writers & readers
_CAUSAL_FRIENDLY = [
    r for r in _REM_ID
    if (1 <= (r // NUM_ACTIONS) <= 8) or (ALL_ACTIONS[r % NUM_ACTIONS][0] in ("set_state", "shift_kind"))
]
_OTHER_ID = [r for r in _REM_ID if r not in frozenset(_CAUSAL_FRIENDLY)]
BASE_ATOMIC_IDS: tuple[int, ...] = tuple((_CAUSAL_FRIENDLY + _OTHER_ID)[:120])
_BASE_SET = frozenset(BASE_ATOMIC_IDS)

# Pick 24 COMP_OOD rules strictly for dynamic unseen OOD insertion (excluding `c_idx == 0`)
_NONTRIVIAL_OOD: tuple[int, ...] = tuple(r for r in COMP_OOD_RULE_IDS if (r // NUM_ACTIONS) >= 1)
OOD_DYNAMIC_ATOMIC_IDS: tuple[int, ...] = tuple(_NONTRIVIAL_OOD[:24])
_OOD_DYN_SET = frozenset(OOD_DYNAMIC_ATOMIC_IDS)

assert not (_ABSENT_SET & _BASE_SET)
assert not (_ABSENT_SET & _OOD_DYN_SET)
assert not (_BASE_SET & _OOD_DYN_SET)


def _sample_single_rule_boards(
    rng: np.random.Generator,
    rule_id: int,
    k_boards: int,
    require_unique: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    for _ in range(350):
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        for _ in range(k_boards):
            hit = False
            for _t in range(30):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
                y = apply_known_rule(rule_id, g.nodes, g.edges, g.node_mask)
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
        if require_unique and find_consistent_single_rules(sx, sy, se, sm) != [rule_id]:
            continue
        return sx, sy, se, sm
    # Fallback without uniqueness if rare structural rule
    return _sample_single_rule_boards(rng, rule_id, k_boards, require_unique=False)


def _build_compound_catalog(is_ood: bool) -> list[CompoundRuleSpec]:
    specs: list[CompoundRuleSpec] = []
    if not is_ood:
        # 16 ID Depth-2 compound rules (AND, AND_NOT, OR, XOR over kind + state with ID actions)
        pairs = [
            (1, 0, 5, 0, OP_AND, 10),
            (2, 0, 6, 0, OP_AND, 11),
            (3, 0, 7, 0, OP_AND, 8),
            (4, 0, 8, 0, OP_AND, 9),
            (1, 0, 6, 1, OP_AND, 4),
            (2, 0, 5, 1, OP_AND, 5),
            (3, 0, 8, 1, OP_AND, 6),
            (4, 0, 7, 1, OP_AND, 7),
            (1, 0, 7, 0, OP_OR, 10),
            (2, 0, 8, 0, OP_OR, 11),
            (3, 0, 5, 0, OP_OR, 12),
            (4, 0, 6, 0, OP_OR, 13),
            (1, 0, 5, 0, OP_XOR, 4),
            (2, 0, 6, 0, OP_XOR, 5),
            (3, 0, 7, 0, OP_XOR, 8),
            (4, 0, 8, 0, OP_XOR, 9),
        ]
    else:
        # 12 unseen OOD compound rules (e.g. structural/edge mixes + COMP_OOD actions)
        pairs = [
            (1, 0, 9, 0, OP_AND, 4),
            (2, 0, 10, 0, OP_AND, 5),
            (5, 0, 13, 0, OP_AND, 10),
            (6, 0, 14, 0, OP_AND, 11),
            (1, 0, 11, 1, OP_AND, 6),
            (3, 0, 12, 1, OP_AND, 7),
            (1, 0, 13, 0, OP_OR, 4),
            (2, 0, 14, 0, OP_OR, 5),
            (5, 0, 17, 0, OP_OR, 10),
            (1, 0, 9, 0, OP_XOR, 6),
            (2, 0, 10, 0, OP_XOR, 7),
            (7, 0, 18, 0, OP_XOR, 11),
        ]
    for c1, n1, c2, n2, op, a_idx in pairs:
        specs.append(
            CompoundRuleSpec(
                lits=(AtomLit(c1, n1, REL_SELF), AtomLit(c2, n2, REL_SELF)),
                ops=(op,),
                a_idx=a_idx,
            )
        )
    return specs


def _sample_compound_boards(
    rng: np.random.Generator,
    spec: CompoundRuleSpec,
    k_boards: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    for _ in range(400):
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        for _ in range(k_boards):
            hit = False
            for _t in range(30):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
                y = apply_compound_rule(spec, g.nodes, g.edges, g.node_mask)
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
        if not find_consistent_single_rules(sx, sy, se, sm):
            return sx, sy, se, sm
    return np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)


def _build_branch_catalog(is_ood: bool) -> list[tuple[int, int, int, int]]:
    """Return list of `(guard_c, guard_quant, r_then, r_else)` tuples with non-conflicting branch rules."""
    base_list = [r for r in BASE_ATOMIC_IDS if (r // NUM_ACTIONS) >= 1]
    ood_list = [r for r in OOD_DYNAMIC_ATOMIC_IDS if (r // NUM_ACTIONS) >= 1]
    out: list[tuple[int, int, int, int]] = []
    if not is_ood:
        configs = [
            (1, GUARD_EXISTS), (2, GUARD_EXISTS), (5, GUARD_EXISTS), (6, GUARD_EXISTS),
            (1, GUARD_COUNT_GE2), (3, GUARD_COUNT_GE2), (7, GUARD_COUNT_GE2), (8, GUARD_COUNT_GE2),
            (2, GUARD_NOT_EXISTS), (4, GUARD_NOT_EXISTS), (1, GUARD_FORALL), (5, GUARD_FORALL),
        ]
        pool = base_list
    else:
        configs = [
            (15, GUARD_EXISTS), (16, GUARD_EXISTS), (17, GUARD_EXISTS), (18, GUARD_EXISTS),
            (15, GUARD_COUNT_GE2), (17, GUARD_COUNT_GE2), (19, GUARD_EXISTS), (16, GUARD_NOT_EXISTS),
        ]
        pool = ood_list

    for i, (gc, gq) in enumerate(configs):
        gc_fam = ALL_CONDITIONS[gc][0]
        if gc_fam == "kind":
            compat = [r for r in pool if ALL_CONDITIONS[r // NUM_ACTIONS][0] == "state"]
        elif gc_fam == "state":
            compat = [r for r in pool if ALL_CONDITIONS[r // NUM_ACTIONS][0] == "kind"]
        else:
            compat = [r for r in pool if ALL_CONDITIONS[r // NUM_ACTIONS][0] in ("kind", "state")]
        if len(compat) < 2:
            compat = [r for r in pool if (r // NUM_ACTIONS) != gc]
        rt = compat[(i * 7 + 1) % len(compat)]
        re = compat[(i * 11 + 5) % len(compat)]
        if re == rt:
            re = compat[(i * 11 + 6) % len(compat)]
        out.append((gc, gq, rt, re))
    return out


def _sample_branch_boards(
    rng: np.random.Generator,
    gc: int,
    gq: int,
    rt: int,
    re: int,
    k_boards: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    half = k_boards // 2
    for _ in range(450):
        sx_l, sy_l, se_l, sm_l = [], [], [], []
        ok = True
        for ib in range(k_boards):
            want = ib < half
            hit = False
            for _t in range(40):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
                nodes, edges, mask = g.nodes.copy(), g.edges.copy(), g.node_mask.copy()
                act_idx = [j for j in range(MAX_ENTITIES) if mask[j]]
                cf, cp = ALL_CONDITIONS[gc]
                if cf in ("kind", "state") and act_idx:
                    a_i = 0 if cf == "kind" else 1
                    other = lambda: (int(cp) + 1 + int(rng.integers(0, 3))) % ATTR_CARD
                    want_pos = want if gq != GUARD_NOT_EXISTS else (not want)
                    if gq == GUARD_FORALL:
                        if want_pos:
                            nodes[mask, a_i] = int(cp)
                        else:
                            nodes[act_idx[0], a_i] = other()
                    elif gq == GUARD_COUNT_GE2:
                        for v in act_idx:
                            nodes[v, a_i] = other()
                        if want_pos and len(act_idx) >= 2:
                            for v in act_idx[:2]:
                                nodes[v, a_i] = int(cp)
                        elif not want_pos:
                            nodes[act_idx[0], a_i] = int(cp)
                    else:  # EXISTS or NOT_EXISTS
                        for v in act_idx:
                            nodes[v, a_i] = other()
                        if want_pos:
                            nodes[act_idx[0], a_i] = int(cp)
                elif cf == "out_edge" and len(act_idx) >= 3:
                    ev = int(cp)
                    want_pos = want if gq != GUARD_NOT_EXISTS else (not want)
                    if not want_pos:
                        edges[edges == ev] = 0
                        if gq == GUARD_COUNT_GE2:
                            edges[act_idx[0], act_idx[1]] = ev
                    elif gq == GUARD_COUNT_GE2:
                        edges[act_idx[0], act_idx[1]] = ev
                        edges[act_idx[1], act_idx[2]] = ev
                    else:
                        edges[act_idx[0], act_idx[1]] = ev
                elif cf == "struct" and cp == "isolated" and len(act_idx) >= 2:
                    want_pos = want if gq != GUARD_NOT_EXISTS else (not want)
                    if want_pos:
                        v0 = act_idx[0]
                        edges[v0, :] = 0
                        edges[:, v0] = 0
                    else:
                        for u in act_idx:
                            if edges[u, :].sum() + edges[:, u].sum() == 0:
                                w = act_idx[1] if u != act_idx[1] else act_idx[0]
                                edges[u, w] = 1

                y, gv = apply_if_branch_gt(gc, gq, rt, re, nodes, edges, mask)
                yt = apply_known_rule(rt, nodes, edges, mask)
                ye = apply_known_rule(re, nodes, edges, mask)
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
        if ok and len(sx_l) == k_boards:
            return np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l)
    raise RuntimeError(f"Failed sampling branch ({gc}, {gq}, {rt}, {re})")


def _build_bank_and_episodes(seed: int = 9001) -> dict[str, dict[str, torch.Tensor]]:
    rng = np.random.default_rng(seed)
    base_compounds = _build_compound_catalog(is_ood=False)
    ood_compounds = _build_compound_catalog(is_ood=True)
    base_branches = _build_branch_catalog(is_ood=False)
    ood_branches = _build_branch_catalog(is_ood=True)

    # 1) Memory Bank Spec (K=6 per entry so VersionSpaceEngine cleanly extracts executable Hypothesis)
    bank_entries: list[dict] = []
    # Base atomic (120)
    for uid, r in enumerate(BASE_ATOMIC_IDS):
        sx, sy, se, sm = _sample_single_rule_boards(rng, r, 6, require_unique=True)
        bank_entries.append({
            "kind": 0, "origin": 0, "rule_uid": uid, "gt_rule": r,
            "cond_fam": r // NUM_ACTIONS, "act_fam": r % NUM_ACTIONS,
            "sx": sx, "sy": sy, "se": se, "sm": sm,
        })
    # Base compound (16)
    for idx, sp in enumerate(base_compounds):
        sx, sy, se, sm = _sample_compound_boards(rng, sp, 6)
        bank_entries.append({
            "kind": 1, "origin": 0, "rule_uid": 1000 + idx, "gt_spec": sp,
            "cond_fam": 20 + idx, "act_fam": sp.a_idx,
            "sx": sx, "sy": sy, "se": se, "sm": sm,
        })
    # Base branch (12)
    for idx, (gc, gq, rt, re) in enumerate(base_branches):
        sx, sy, se, sm = _sample_branch_boards(rng, gc, gq, rt, re, 8)
        bank_entries.append({
            "kind": 2, "origin": 0, "rule_uid": 2000 + idx, "gt_br": (gc, gq, rt, re),
            "cond_fam": 40 + gc, "act_fam": 14 + gq,
            "sx": sx, "sy": sy, "se": se, "sm": sm,
        })

    # Dynamic OOD entries (24 atomic + 12 compound + 8 branch = 44)
    dyn_entries: list[dict] = []
    for idx, r in enumerate(OOD_DYNAMIC_ATOMIC_IDS):
        sx, sy, se, sm = _sample_single_rule_boards(rng, r, 6, require_unique=True)
        dyn_entries.append({
            "kind": 0, "origin": 1, "rule_uid": 3000 + idx, "gt_rule": r,
            "cond_fam": r // NUM_ACTIONS, "act_fam": r % NUM_ACTIONS,
            "sx": sx, "sy": sy, "se": se, "sm": sm,
        })
    for idx, sp in enumerate(ood_compounds):
        sx, sy, se, sm = _sample_compound_boards(rng, sp, 6)
        dyn_entries.append({
            "kind": 1, "origin": 1, "rule_uid": 4000 + idx, "gt_spec": sp,
            "cond_fam": 60 + idx, "act_fam": sp.a_idx,
            "sx": sx, "sy": sy, "se": se, "sm": sm,
        })
    for idx, (gc, gq, rt, re) in enumerate(ood_branches):
        sx, sy, se, sm = _sample_branch_boards(rng, gc, gq, rt, re, 8)
        dyn_entries.append({
            "kind": 2, "origin": 1, "rule_uid": 5000 + idx, "gt_br": (gc, gq, rt, re),
            "cond_fam": 80 + gc, "act_fam": 14 + gq,
            "sx": sx, "sy": sy, "se": se, "sm": sm,
        })

    def _eval_entry(entry: dict, x: np.ndarray, e: np.ndarray, m: np.ndarray) -> np.ndarray:
        k = entry["kind"]
        if k == 0:
            return apply_known_rule(entry["gt_rule"], x, e, m)
        if k == 1:
            return apply_compound_rule(entry["gt_spec"], x, e, m)
        gc, gq, rt, re = entry["gt_br"]
        y, _ = apply_if_branch_gt(gc, gq, rt, re, x, e, m)
        return y

    def _sample_episode_for_entry(entry: dict, mem_idx: int, k_sup: int, q_cnt: int) -> dict:
        if entry["kind"] == 2:
            gc, gq, rt, re = entry["gt_br"]
            sx, sy, se, sm = _sample_branch_boards(rng, gc, gq, rt, re, k_sup)
        elif entry["kind"] == 1:
            sx, sy, se, sm = _sample_compound_boards(rng, entry["gt_spec"], k_sup)
        else:
            sx, sy, se, sm = _sample_single_rule_boards(rng, entry["gt_rule"], k_sup, require_unique=(q_cnt == 4))

        qx_l, qy_l, qe_l, qm_l = [], [], [], []
        for _ in range(q_cnt):
            g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
            qx_l.append(g.nodes)
            qy_l.append(_eval_entry(entry, g.nodes, g.edges, g.node_mask))
            qe_l.append(g.edges)
            qm_l.append(g.node_mask)
        return {
            "sx": sx, "sy": sy, "se": se, "sm": sm,
            "qx": np.stack(qx_l), "qy": np.stack(qy_l), "qe": np.stack(qe_l), "qm": np.stack(qm_l),
            "mem_idx": mem_idx, "rule_uid": entry["rule_uid"],
            "mem_kind": entry["kind"], "cond_fam": entry["cond_fam"], "act_fam": entry["act_fam"],
        }

    def _pack_episodes(eps: list[dict]) -> dict[str, torch.Tensor]:
        return {
            "support_x": torch.from_numpy(np.stack([e["sx"] for e in eps])).long(),
            "support_y": torch.from_numpy(np.stack([e["sy"] for e in eps])).long(),
            "support_edges": torch.from_numpy(np.stack([e["se"] for e in eps])).long(),
            "support_mask": torch.from_numpy(np.stack([e["sm"] for e in eps])).bool(),
            "query_x": torch.from_numpy(np.stack([e["qx"] for e in eps])).long(),
            "query_y": torch.from_numpy(np.stack([e["qy"] for e in eps])).long(),
            "query_edges": torch.from_numpy(np.stack([e["qe"] for e in eps])).long(),
            "query_mask": torch.from_numpy(np.stack([e["qm"] for e in eps])).bool(),
            "target_mem_idx": torch.tensor([e["mem_idx"] for e in eps], dtype=torch.long),
            "rule_uid": torch.tensor([e["rule_uid"] for e in eps], dtype=torch.long),
            "mem_kind": torch.tensor([e["mem_kind"] for e in eps], dtype=torch.long),
            "cond_fam": torch.tensor([e["cond_fam"] for e in eps], dtype=torch.long),
            "act_fam": torch.tensor([e["act_fam"] for e in eps], dtype=torch.long),
        }

    # 2) Build coord_train (1200) & coord_val (240) across base entries (NEVER touching OOD or ABSENT)
    coord_train_eps = [_sample_episode_for_entry(bank_entries[i % len(bank_entries)], i % len(bank_entries), 4, 2) for i in range(1200)]
    coord_val_eps = [_sample_episode_for_entry(bank_entries[(i * 7 + 3) % len(bank_entries)], (i * 7 + 3) % len(bank_entries), 4, 2) for i in range(240)]

    # 3) id_mem_test (120): atomic + compound + IfBranch from base memory
    id_test_eps = []
    for i in range(120):
        idx = (i * 11 + 5) % len(bank_entries)
        id_test_eps.append(_sample_episode_for_entry(bank_entries[idx], idx, 4, 4))

    # 4) ood_dynamic_test (90): over the 44 unseen OOD dynamic entries (offset `len(bank_entries) + d_i`)
    n_base = len(bank_entries)
    ood_test_eps = []
    for i in range(90):
        d_i = (i * 5 + 1) % len(dyn_entries)
        ood_test_eps.append(_sample_episode_for_entry(dyn_entries[d_i], n_base + d_i, 4, 4))

    # 5) chain_assoc_test (120): genuine feed-forward 2-hop causal chains y = B(A(x)), BOTH A & B in BASE_ATOMIC_IDS!
    def _is_genuine_feed(r1: int, r2: int) -> bool:
        if not is_causal_pair(r1, r2):
            return False
        af1, ap1 = ALL_ACTIONS[r1 % NUM_ACTIONS]
        cf2, cp2 = ALL_CONDITIONS[r2 // NUM_ACTIONS]
        if af1 == "set_state":
            if cf2 == "state":
                return ap1 == cp2
            if cf2 == "struct" and cp2 == "has_active_parent":
                return ap1 == 1
            return False
        return True

    causal_pairs: list[tuple[int, int]] = []
    for ia, r1 in enumerate(BASE_ATOMIC_IDS):
        for ib, r2 in enumerate(BASE_ATOMIC_IDS):
            if ia == ib:
                continue
            c2 = r2 // NUM_ACTIONS
            if c2 == 0:
                continue
            if _is_genuine_feed(r1, r2):
                causal_pairs.append((ia, ib))

    chain_eps: list[dict] = []
    for ci in range(120):
        for _ in range(500):
            ia, ib = causal_pairs[int(rng.integers(0, len(causal_pairs)))]
            r1, r2 = BASE_ATOMIC_IDS[ia], BASE_ATOMIC_IDS[ib]
            c2 = r2 // NUM_ACTIONS
            sx_l, sy_l, se_l, sm_l = [], [], [], []
            qx_l, qy_l, qe_l, qm_l = [], [], [], []
            ok = True
            for is_q in (0, 0, 0, 0, 0, 0, 1, 1, 1, 1):
                hit = False
                for _t in range(25):
                    g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
                    y1 = apply_known_rule(r1, g.nodes, g.edges, g.node_mask)
                    y2 = apply_known_rule(r2, g.nodes, g.edges, g.node_mask)
                    y12 = apply_known_rule(r2, y1, g.edges, g.node_mask)
                    m_pre = eval_all_atomic_masks(g.nodes, g.edges, g.node_mask)[c2]
                    m_post = eval_all_atomic_masks(y1, g.edges, g.node_mask)[c2]
                    if np.any(m_post & (~m_pre)) and np.any(y12 != g.nodes) and np.any(y12 != y1) and np.any(y12 != y2):
                        if is_q == 0:
                            sx_l.append(g.nodes); sy_l.append(y12); se_l.append(g.edges); sm_l.append(g.node_mask)
                        else:
                            qx_l.append(g.nodes); qy_l.append(y12); qe_l.append(g.edges); qm_l.append(g.node_mask)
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
            chain_eps.append({
                "sx": sx, "sy": sy, "se": se, "sm": sm,
                "qx": np.stack(qx_l), "qy": np.stack(qy_l), "qe": np.stack(qe_l), "qm": np.stack(qm_l),
                "mem_idx": ia * 1000 + ib,  # encoded target pair `(ia, ib)`
                "rule_uid": r1 * 1000 + r2,
                "mem_kind": 3, "cond_fam": r1 // NUM_ACTIONS, "act_fam": r2 % NUM_ACTIONS,
            })
            break
        else:
            raise RuntimeError(f"Failed sampling causal chain ep {ci}")

    # 6) absent_distractor_test (60): 30 ABSENT_RULE_IDS + 30 contradictory mixes
    abs_eps: list[dict] = []
    for i in range(60):
        if i < 30:
            r_abs = ABSENT_RULE_IDS[i % len(ABSENT_RULE_IDS)]
            sx, sy, se, sm = _sample_single_rule_boards(rng, r_abs, 4, require_unique=True)
            qx_l, qy_l, qe_l, qm_l = [], [], [], []
            for _ in range(4):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.44))
                qx_l.append(g.nodes); qy_l.append(apply_known_rule(r_abs, g.nodes, g.edges, g.node_mask))
                qe_l.append(g.edges); qm_l.append(g.node_mask)
            abs_eps.append({
                "sx": sx, "sy": sy, "se": se, "sm": sm,
                "qx": np.stack(qx_l), "qy": np.stack(qy_l), "qe": np.stack(qe_l), "qm": np.stack(qm_l),
                "mem_idx": -1, "rule_uid": -1, "mem_kind": 0, "cond_fam": r_abs // NUM_ACTIONS, "act_fam": r_abs % NUM_ACTIONS,
            })
        else:
            # Contradictory mix of two conflicting rules (`ra` on boards 0,1 and `rb` on boards 2,3)
            for _t in range(200):
                ra = int(BASE_ATOMIC_IDS[int(rng.integers(0, len(BASE_ATOMIC_IDS)))])
                rb = int(BASE_ATOMIC_IDS[int(rng.integers(0, len(BASE_ATOMIC_IDS)))])
                if ra == rb or (ra % NUM_ACTIONS) == (rb % NUM_ACTIONS):
                    continue
                sx1, sy1, se1, sm1 = _sample_single_rule_boards(rng, ra, 2, require_unique=False)
                sx2, sy2, se2, sm2 = _sample_single_rule_boards(rng, rb, 2, require_unique=False)
                sx = np.concatenate([sx1, sx2], axis=0)
                sy = np.concatenate([sy1, sy2], axis=0)
                se = np.concatenate([se1, se2], axis=0)
                sm = np.concatenate([sm1, sm2], axis=0)
                if find_consistent_single_rules(sx, sy, se, sm):
                    continue
                abs_eps.append({
                    "sx": sx, "sy": sy, "se": se, "sm": sm,
                    "qx": sx.copy(), "qy": sx.copy(), "qe": se.copy(), "qm": sm.copy(),
                    "mem_idx": -2, "rule_uid": -2, "mem_kind": 0, "cond_fam": 0, "act_fam": 0,
                })
                break

    def _pack_bank(entries: list[dict]) -> dict[str, torch.Tensor]:
        # Pad support boards to max K=8 so one clean tensor holds all bank specs
        max_k = 8
        N = len(entries)
        sx = torch.zeros((N, max_k, MAX_ENTITIES, NUM_ATTRS), dtype=torch.long)
        sy = torch.zeros((N, max_k, MAX_ENTITIES, NUM_ATTRS), dtype=torch.long)
        se = torch.zeros((N, max_k, MAX_ENTITIES, MAX_ENTITIES), dtype=torch.long)
        sm = torch.zeros((N, max_k, MAX_ENTITIES), dtype=torch.bool)
        k_len = torch.zeros((N,), dtype=torch.long)
        for i, en in enumerate(entries):
            k = en["sx"].shape[0]
            k_len[i] = k
            sx[i, :k] = torch.from_numpy(en["sx"]).long()
            sy[i, :k] = torch.from_numpy(en["sy"]).long()
            se[i, :k] = torch.from_numpy(en["se"]).long()
            sm[i, :k] = torch.from_numpy(en["sm"]).bool()
        return {
            "sx": sx, "sy": sy, "se": se, "sm": sm, "k_len": k_len,
            "kind": torch.tensor([e["kind"] for e in entries], dtype=torch.long),
            "origin": torch.tensor([e["origin"] for e in entries], dtype=torch.long),
            "rule_uid": torch.tensor([e["rule_uid"] for e in entries], dtype=torch.long),
            "cond_fam": torch.tensor([e["cond_fam"] for e in entries], dtype=torch.long),
            "act_fam": torch.tensor([e["act_fam"] for e in entries], dtype=torch.long),
            "gt_atomic_rule": torch.tensor([e.get("gt_rule", -1) for e in entries], dtype=torch.long),
        }

    return {
        "memory_bank_spec": _pack_bank(bank_entries + dyn_entries),
        "coord_train": _pack_episodes(coord_train_eps),
        "coord_val": _pack_episodes(coord_val_eps),
        "id_mem_test": _pack_episodes(id_test_eps),
        "ood_dynamic_test": _pack_episodes(ood_test_eps),
        "chain_assoc_test": _pack_episodes(chain_eps),
        "absent_distractor_test": _pack_episodes(abs_eps),
    }


def generate_phase9_benchmark(out_dir: str | Path = "data_graph/phase9", seed: int = 9001) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    packs = _build_bank_and_episodes(seed=seed)
    for name, data in packs.items():
        p = out / f"{name}.pt"
        torch.save(data, p)
        n = int(next(iter(data.values())).shape[0])
        print(f"saved {p}: N={n}")
    print(f"[9-1] All Phase 9 splits built in {time.time() - t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data_graph/phase9")
    p.add_argument("--seed", type=int, default=9001)
    args = p.parse_args()
    generate_phase9_benchmark(args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
