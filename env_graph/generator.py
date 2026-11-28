"""Deterministic dataset & session generator for factorized ConceptWorld (`env_graph`).

Generates:
- Single-episode splits: `train`, `val`, `test_id` (`ID_RULE_IDS`: 216 rules),
  `test_comp_ood` (`COMP_OOD_RULE_IDS`: 64 held-out condition x action combinations),
  `test_rule_ood` (4 held-out structural `OOD_GRAPH_RULES`).
- Multi-episode 5-step session splits: `sess_train`, `sess_val`, `sess_test_std`, `sess_test_dist`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from env_graph.concept_world import (
    ATTR_CARD,
    ATTR_KIND,
    ATTR_STATE,
    MAX_ENTITIES,
    MIN_ENTITIES,
    NUM_ATTRS,
    NUM_EDGE_TYPES,
    ConceptGraph,
    sample_random_graph,
)
from env_graph.rules import (
    ALL_CONDITIONS,
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    NUM_KNOWN_RULES,
    NUM_OOD_RULES,
    apply_known_rule,
    apply_ood_rule,
    decode_known_rule,
    find_consistent_single_rules,
)

META_SOLVABLE = 0
META_AMBIGUOUS = 1
META_CONTRADICTORY = 2
META_RULE_OOD = 3
META_NAMES = ("SOLVABLE", "AMBIGUOUS", "CONTRADICTORY", "RULE_OOD")

ROLE_TEACH = 0
ROLE_DISTRACTOR = 1
ROLE_POISON = 2
ROLE_RECALL = 3
ROLE_REVISION = 4

SUPPORT_K = 3
ID_RULE_SET = frozenset(ID_RULE_IDS)
COMP_OOD_RULE_SET = frozenset(COMP_OOD_RULE_IDS)


def _build_confusable_catalog() -> list[tuple[int, int, str]]:
    """Precompute valid `(r1, r2, sync_mode)` ambiguous pairs where BOTH belong to `ID_RULE_IDS`."""
    catalog: list[tuple[int, int, str]] = []
    # Map (cond_family, cond_param) -> c_idx
    cond_to_idx = {c: i for i, c in enumerate(ALL_CONDITIONS)}

    for a_idx in range(NUM_ACTIONS):
        # 1. kind(k) vs state(s)
        for k in range(ATTR_CARD):
            for s in range(ATTR_CARD):
                r1 = cond_to_idx[("kind", k)] * NUM_ACTIONS + a_idx
                r2 = cond_to_idx[("state", s)] * NUM_ACTIONS + a_idx
                if r1 in ID_RULE_SET and r2 in ID_RULE_SET:
                    catalog.append((r1, r2, "kind_state"))

        # 2. in_edge(e1) vs in_edge(e2)
        for e1 in range(1, NUM_EDGE_TYPES):
            for e2 in range(e1 + 1, NUM_EDGE_TYPES):
                r1 = cond_to_idx[("in_edge", e1)] * NUM_ACTIONS + a_idx
                r2 = cond_to_idx[("in_edge", e2)] * NUM_ACTIONS + a_idx
                if r1 in ID_RULE_SET and r2 in ID_RULE_SET:
                    catalog.append((r1, r2, "in_edge_pair"))

        # 3. out_edge(e1) vs out_edge(e2)
        for e1 in range(1, NUM_EDGE_TYPES):
            for e2 in range(e1 + 1, NUM_EDGE_TYPES):
                r1 = cond_to_idx[("out_edge", e1)] * NUM_ACTIONS + a_idx
                r2 = cond_to_idx[("out_edge", e2)] * NUM_ACTIONS + a_idx
                if r1 in ID_RULE_SET and r2 in ID_RULE_SET:
                    catalog.append((r1, r2, "out_edge_pair"))

        # 4. kind(k) vs in_edge(e)
        for k in range(ATTR_CARD):
            for e in range(1, NUM_EDGE_TYPES):
                r1 = cond_to_idx[("kind", k)] * NUM_ACTIONS + a_idx
                r2 = cond_to_idx[("in_edge", e)] * NUM_ACTIONS + a_idx
                if r1 in ID_RULE_SET and r2 in ID_RULE_SET:
                    catalog.append((r1, r2, "kind_in_edge"))

    return catalog


CONFUSABLE_CATALOG = _build_confusable_catalog()


def _apply_pair_mutation(rule_id: int, g: ConceptGraph) -> np.ndarray:
    return apply_known_rule(rule_id, g.nodes, g.edges, g.node_mask)


def _sample_mutating_graph(
    rng: np.random.Generator,
    apply_fn,
    max_tries: int = 80,
) -> tuple[ConceptGraph, np.ndarray]:
    """Sample a random graph where `apply_fn(g)` produces at least one attribute change."""
    for _ in range(max_tries):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
        y = apply_fn(g)
        if np.any(y != g.nodes):
            return g, y
    for _ in range(max_tries):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.50))
        y = apply_fn(g)
        if np.any(y != g.nodes):
            return g, y
    raise RuntimeError("Failed to sample mutating graph within max_tries")


def _sample_ambiguous_pair_and_graphs(
    rng: np.random.Generator,
    pair: tuple[int, int, str] | None = None,
) -> tuple[int, int, list[ConceptGraph], list[np.ndarray]]:
    """Construct `(r1, r2)` in `ID_RULE_IDS` and 3 support graphs where both agree with != x."""
    for _ in range(80):
        if pair is None:
            r1, r2, ptype = CONFUSABLE_CATALOG[int(rng.integers(0, len(CONFUSABLE_CATALOG)))]
        else:
            r1, r2, ptype = pair

        spec1 = decode_known_rule(r1)
        spec2 = decode_known_rule(r2)

        graphs: list[ConceptGraph] = []
        ys: list[np.ndarray] = []
        ok_all = True
        for _k in range(SUPPORT_K):
            built = False
            for _try in range(40):
                g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
                n_act = g.num_active

                if ptype == "kind_state":
                    k_val = int(spec1["cond_param"])
                    s_val = int(spec2["cond_param"])
                    for v in range(n_act):
                        if g.nodes[v, ATTR_KIND] == k_val:
                            g.nodes[v, ATTR_STATE] = s_val
                        elif g.nodes[v, ATTR_STATE] == s_val:
                            g.nodes[v, ATTR_STATE] = (s_val + 1 + int(rng.integers(0, ATTR_CARD - 1))) % ATTR_CARD
                    if not np.any(g.nodes[:n_act, ATTR_KIND] == k_val):
                        idx0 = int(rng.integers(0, n_act))
                        g.nodes[idx0, ATTR_KIND] = k_val
                        g.nodes[idx0, ATTR_STATE] = s_val

                elif ptype == "in_edge_pair":
                    e1 = int(spec1["cond_param"])
                    e2 = int(spec2["cond_param"])
                    for v in range(n_act):
                        inc = [u for u in range(n_act) if u != v]
                        has1 = [u for u in inc if g.edges[u, v] == e1]
                        has2 = [u for u in inc if g.edges[u, v] == e2]
                        if has1 and not has2:
                            other = [u for u in inc if u not in has1]
                            if other:
                                g.edges[int(rng.choice(other)), v] = e2
                            else:
                                for u in has1:
                                    g.edges[u, v] = 0
                        elif has2 and not has1:
                            other = [u for u in inc if u not in has2]
                            if other:
                                g.edges[int(rng.choice(other)), v] = e1
                            else:
                                for u in has2:
                                    g.edges[u, v] = 0
                    if not any(any(g.edges[u, v] == e1 for u in range(n_act)) for v in range(n_act)) and n_act >= 3:
                        p = rng.permutation(n_act)
                        g.edges[int(p[0]), int(p[2])] = e1
                        g.edges[int(p[1]), int(p[2])] = e2

                elif ptype == "out_edge_pair":
                    e1 = int(spec1["cond_param"])
                    e2 = int(spec2["cond_param"])
                    for v in range(n_act):
                        out_n = [w for w in range(n_act) if w != v]
                        has1 = [w for w in out_n if g.edges[v, w] == e1]
                        has2 = [w for w in out_n if g.edges[v, w] == e2]
                        if has1 and not has2:
                            other = [w for w in out_n if w not in has1]
                            if other:
                                g.edges[v, int(rng.choice(other))] = e2
                            else:
                                for w in has1:
                                    g.edges[v, w] = 0
                        elif has2 and not has1:
                            other = [w for w in out_n if w not in has2]
                            if other:
                                g.edges[v, int(rng.choice(other))] = e1
                            else:
                                for w in has2:
                                    g.edges[v, w] = 0
                    if not any(any(g.edges[v, w] == e1 for w in range(n_act)) for v in range(n_act)) and n_act >= 3:
                        p = rng.permutation(n_act)
                        g.edges[int(p[0]), int(p[1])] = e1
                        g.edges[int(p[0]), int(p[2])] = e2

                else:  # kind_in_edge
                    k_val = int(spec1["cond_param"])
                    e_val = int(spec2["cond_param"])
                    for v in range(n_act):
                        is_k = (g.nodes[v, ATTR_KIND] == k_val)
                        has_e = any(g.edges[u, v] == e_val for u in range(n_act) if u != v)
                        if is_k and not has_e:
                            cands = [u for u in range(n_act) if u != v]
                            g.edges[int(rng.choice(cands)), v] = e_val
                        elif has_e and not is_k:
                            for u in range(n_act):
                                if g.edges[u, v] == e_val:
                                    g.edges[u, v] = 0

                y1 = _apply_pair_mutation(r1, g)
                y2 = _apply_pair_mutation(r2, g)
                if np.array_equal(y1, y2) and np.any(y1 != g.nodes):
                    graphs.append(g)
                    ys.append(y1)
                    built = True
                    break
            if not built:
                ok_all = False
                break
        if not ok_all:
            continue

        sx = np.stack([g.nodes for g in graphs], axis=0)
        sy = np.stack(ys, axis=0)
        se = np.stack([g.edges for g in graphs], axis=0)
        sm = np.stack([g.node_mask for g in graphs], axis=0)
        consistent = find_consistent_single_rules(sx, sy, se, sm)
        if r1 in consistent and r2 in consistent:
            return r1, r2, graphs, ys

    raise RuntimeError("Failed to construct ambiguous pair within max retries")


def _sample_disagreeing_query(
    rng: np.random.Generator,
    r1: int,
    r2: int,
    max_tries: int = 120,
) -> tuple[ConceptGraph, np.ndarray, np.ndarray]:
    """Sample a random graph where `r1` and `r2` disagree on output."""
    for _ in range(max_tries):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES)
        y1 = _apply_pair_mutation(r1, g)
        y2 = _apply_pair_mutation(r2, g)
        if not np.array_equal(y1, y2) and np.any(y1 != g.nodes):
            return g, y1, y2
    for _ in range(max_tries):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.25, 0.50))
        y1 = _apply_pair_mutation(r1, g)
        y2 = _apply_pair_mutation(r2, g)
        if not np.array_equal(y1, y2):
            return g, y1, y2
    raise RuntimeError(f"Failed to sample disagreeing graph for r1={r1}, r2={r2}")


def _pack_episode(
    s_graphs: list[ConceptGraph],
    s_ys: list[np.ndarray],
    q_graph: ConceptGraph,
    q_y: np.ndarray,
    c_graph: ConceptGraph,
    c_y: np.ndarray,
    meta_label: int,
    rule_id: int,
    alt_q_y: np.ndarray | None = None,
) -> dict:
    return {
        "support_x": np.stack([g.nodes for g in s_graphs], axis=0),
        "support_y": np.stack(s_ys, axis=0),
        "support_edges": np.stack([g.edges for g in s_graphs], axis=0),
        "support_mask": np.stack([g.node_mask for g in s_graphs], axis=0),
        "query_x": q_graph.nodes,
        "query_y": q_y,
        "alt_query_y": q_y if alt_q_y is None else alt_q_y,
        "query_edges": q_graph.edges,
        "query_mask": q_graph.node_mask,
        "clarify_x": c_graph.nodes,
        "clarify_y": c_y,
        "clarify_edges": c_graph.edges,
        "clarify_mask": c_graph.node_mask,
        "meta_label": meta_label,
        "rule_id": rule_id,
    }


def generate_solvable_episode(
    rng: np.random.Generator,
    forced_rule: int | None = None,
    avoid_consistent_with: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    prefer_unique: bool = True,
) -> dict:
    """Generate a single-rule SOLVABLE episode sampled from `ID_RULE_IDS`."""
    for attempt in range(80):
        r = int(ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))]) if forced_rule is None else forced_rule
        if avoid_consistent_with is not None and forced_rule is None:
            ax, ay, ae, am = avoid_consistent_with
            cons_avoid = set(find_consistent_single_rules(ax, ay, ae, am))
            if r in cons_avoid:
                continue

        fn = lambda g, rid=r: _apply_pair_mutation(rid, g)
        s_graphs: list[ConceptGraph] = []
        s_ys: list[np.ndarray] = []
        for _k in range(SUPPORT_K):
            g, y = _sample_mutating_graph(rng, fn)
            s_graphs.append(g)
            s_ys.append(y)

        sx = np.stack([g.nodes for g in s_graphs], axis=0)
        sy = np.stack(s_ys, axis=0)
        se = np.stack([g.edges for g in s_graphs], axis=0)
        sm = np.stack([g.node_mask for g in s_graphs], axis=0)
        consistent = find_consistent_single_rules(sx, sy, se, sm)
        if not consistent or r not in consistent:
            continue
        if prefer_unique and attempt < 50 and len(consistent) > 1:
            continue

        found_q = False
        for _qt in range(30):
            qg, qy = _sample_mutating_graph(rng, fn)
            if all(np.array_equal(_apply_pair_mutation(rc, qg), qy) for rc in consistent):
                found_q = True
                break
        if not found_q:
            continue

        cg, cy = _sample_mutating_graph(rng, fn)
        return _pack_episode(s_graphs, s_ys, qg, qy, cg, cy, META_SOLVABLE, r)

    raise RuntimeError("Failed to generate SOLVABLE episode")


def generate_comp_ood_episode(rng: np.random.Generator) -> dict:
    """Generate a compositional OOD episode from `COMP_OOD_RULE_IDS` (unexplained by any ID rule)."""
    for _ in range(100):
        r = int(COMP_OOD_RULE_IDS[int(rng.integers(0, len(COMP_OOD_RULE_IDS)))])
        fn = lambda g, rid=r: _apply_pair_mutation(rid, g)
        s_graphs: list[ConceptGraph] = []
        s_ys: list[np.ndarray] = []
        for _k in range(SUPPORT_K):
            g, y = _sample_mutating_graph(rng, fn)
            s_graphs.append(g)
            s_ys.append(y)

        sx = np.stack([g.nodes for g in s_graphs], axis=0)
        sy = np.stack(s_ys, axis=0)
        se = np.stack([g.edges for g in s_graphs], axis=0)
        sm = np.stack([g.node_mask for g in s_graphs], axis=0)
        consistent = find_consistent_single_rules(sx, sy, se, sm)
        if r not in consistent:
            continue
        # Ensure zero leakage into ID_RULE_SET
        if any(rc in ID_RULE_SET for rc in consistent):
            continue

        found_q = False
        for _qt in range(30):
            qg, qy = _sample_mutating_graph(rng, fn)
            if all(np.array_equal(_apply_pair_mutation(rc, qg), qy) for rc in consistent):
                found_q = True
                break
        if not found_q:
            continue

        cg, cy = _sample_mutating_graph(rng, fn)
        return _pack_episode(s_graphs, s_ys, qg, qy, cg, cy, META_SOLVABLE, r)

    raise RuntimeError("Failed to generate COMP_OOD episode")


def generate_ambiguous_episode(
    rng: np.random.Generator,
    forced_pair: tuple[int, int, str] | None = None,
    gt_index: int | None = None,
) -> dict:
    """Generate an AMBIGUOUS episode matching two distinct ID rules cleanly."""
    r1, r2, s_graphs, s_ys = _sample_ambiguous_pair_and_graphs(rng, pair=forced_pair)
    qg, qy1, qy2 = _sample_disagreeing_query(rng, r1, r2)
    cg, cy1, cy2 = _sample_disagreeing_query(rng, r1, r2)
    choice = int(rng.integers(0, 2)) if gt_index is None else gt_index
    gt_r = r1 if choice == 0 else r2
    qy = qy1 if choice == 0 else qy2
    alt_qy = qy2 if choice == 0 else qy1
    cy = cy1 if choice == 0 else cy2
    return _pack_episode(s_graphs, s_ys, qg, qy, cg, cy, META_AMBIGUOUS, gt_r, alt_q_y=alt_qy)


def generate_contradictory_episode(
    rng: np.random.Generator,
    rival_rule: int | None = None,
) -> dict:
    """Generate a CONTRADICTORY episode mixing two incompatible actions on a condition."""
    for _ in range(100):
        if rival_rule is not None and rival_rule in ID_RULE_SET:
            spec = decode_known_rule(rival_rule)
            c_idx = spec["c_idx"]
            r1 = rival_rule
            cands = [
                c_idx * NUM_ACTIONS + a
                for a in range(NUM_ACTIONS)
                if (c_idx * NUM_ACTIONS + a) in ID_RULE_SET and (c_idx * NUM_ACTIONS + a) != r1
            ]
            if not cands:
                cands = [rid for rid in ID_RULE_IDS if rid != r1]
            r2 = int(rng.choice(cands))
        else:
            r1 = int(ID_RULE_IDS[int(rng.integers(0, len(ID_RULE_IDS)))])
            spec = decode_known_rule(r1)
            c_idx = spec["c_idx"]
            cands = [
                c_idx * NUM_ACTIONS + a
                for a in range(NUM_ACTIONS)
                if (c_idx * NUM_ACTIONS + a) in ID_RULE_SET and (c_idx * NUM_ACTIONS + a) != r1
            ]
            r2 = int(rng.choice(cands)) if cands else int(ID_RULE_IDS[(ID_RULE_IDS.index(r1) + 7) % len(ID_RULE_IDS)])

        assign = np.array([0, 0, 1], dtype=np.int64)
        rng.shuffle(assign)

        s_graphs: list[ConceptGraph] = []
        s_ys: list[np.ndarray] = []
        for k in range(SUPPORT_K):
            rk = r1 if assign[k] == 0 else r2
            g, y = _sample_mutating_graph(rng, lambda cg, rid=rk: _apply_pair_mutation(rid, cg))
            s_graphs.append(g)
            s_ys.append(y)

        sx = np.stack([g.nodes for g in s_graphs], axis=0)
        sy = np.stack(s_ys, axis=0)
        se = np.stack([g.edges for g in s_graphs], axis=0)
        sm = np.stack([g.node_mask for g in s_graphs], axis=0)
        if len(find_consistent_single_rules(sx, sy, se, sm)) == 0:
            qg, qy = _sample_mutating_graph(rng, lambda cg, rid=r1: _apply_pair_mutation(rid, cg))
            cg, cy = _sample_mutating_graph(rng, lambda cg, rid=r2: _apply_pair_mutation(rid, cg))
            return _pack_episode(s_graphs, s_ys, qg, qy, cg, cy, META_CONTRADICTORY, -1)

    raise RuntimeError("Failed to generate CONTRADICTORY episode")


def generate_rule_ood_episode(
    rng: np.random.Generator,
    ood_id: int | None = None,
) -> dict:
    """Generate a RULE_OOD episode consistent under OOD_GRAPH_RULES[ood_id], zero known-rule matches."""
    oid = int(rng.integers(0, NUM_OOD_RULES)) if ood_id is None else ood_id
    fn = lambda g, idx=oid: apply_ood_rule(idx, g.nodes, g.edges, g.node_mask)
    for _ in range(100):
        s_graphs: list[ConceptGraph] = []
        s_ys: list[np.ndarray] = []
        for _k in range(SUPPORT_K):
            g, y = _sample_mutating_graph(rng, fn)
            s_graphs.append(g)
            s_ys.append(y)

        sx = np.stack([g.nodes for g in s_graphs], axis=0)
        sy = np.stack(s_ys, axis=0)
        se = np.stack([g.edges for g in s_graphs], axis=0)
        sm = np.stack([g.node_mask for g in s_graphs], axis=0)
        if len(find_consistent_single_rules(sx, sy, se, sm)) == 0:
            qg, qy = _sample_mutating_graph(rng, fn)
            cg, cy = _sample_mutating_graph(rng, fn)
            return _pack_episode(s_graphs, s_ys, qg, qy, cg, cy, META_RULE_OOD, 1000 + oid)

    raise RuntimeError(f"Failed to generate RULE_OOD episode for ood_id={oid}")


def _collate_episodes(episodes: list[dict]) -> dict[str, torch.Tensor]:
    keys = episodes[0].keys()
    return {k: torch.from_numpy(np.stack([ep[k] for ep in episodes], axis=0)) for k in keys}


def generate_episode_split(
    rng: np.random.Generator,
    n_solvable: int,
    n_ambiguous: int,
    n_contradictory: int,
    comp_id_frac: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Generate shuffled single-episode dataset split strictly using `ID_RULE_IDS`."""
    del comp_id_frac  # factorized ID/Comp-OOD partition needs no auxiliary pairs
    episodes: list[dict] = []
    for _ in range(n_solvable):
        episodes.append(generate_solvable_episode(rng))
    for _ in range(n_ambiguous):
        episodes.append(generate_ambiguous_episode(rng))
    for _ in range(n_contradictory):
        episodes.append(generate_contradictory_episode(rng))

    order = rng.permutation(len(episodes))
    return _collate_episodes([episodes[int(i)] for i in order])


def generate_comp_ood_split(rng: np.random.Generator, n_episodes: int) -> dict[str, torch.Tensor]:
    episodes = [generate_comp_ood_episode(rng) for _ in range(n_episodes)]
    return _collate_episodes(episodes)


def generate_rule_ood_split(rng: np.random.Generator, n_episodes: int) -> dict[str, torch.Tensor]:
    episodes = [generate_rule_ood_episode(rng, ood_id=i % NUM_OOD_RULES) for i in range(n_episodes)]
    order = rng.permutation(len(episodes))
    return _collate_episodes([episodes[int(i)] for i in order])


def _sample_confusable_pair_spec(rng: np.random.Generator) -> tuple[int, int, str]:
    r1, r2, ptype = CONFUSABLE_CATALOG[int(rng.integers(0, len(CONFUSABLE_CATALOG)))]
    return r1, r2, ptype


def _make_one_session(rng: np.random.Generator, scenario: int) -> tuple[list[dict], list[int]]:
    """Build a 5-episode session across valid factorized ID rules."""
    r1, r2, ptype = _sample_confusable_pair_spec(rng)
    if rng.random() < 0.5:
        # Swapping (r1, r2) preserves condition mapping ONLY if pair aligns cleanly; keep gt_index random instead!
        gt_idx = 1
        main_rule, alt_rule = r2, r1
    else:
        gt_idx = 0
        main_rule, alt_rule = r1, r2

    ep_recall_main = generate_ambiguous_episode(rng, forced_pair=(r1, r2, ptype), gt_index=gt_idx)
    avoid_ctx = (
        ep_recall_main["support_x"],
        ep_recall_main["support_y"],
        ep_recall_main["support_edges"],
        ep_recall_main["support_mask"],
    )
    ep_teach = generate_solvable_episode(rng, forced_rule=main_rule, prefer_unique=True)

    if scenario == 0:
        ep_dist = generate_solvable_episode(rng, avoid_consistent_with=avoid_ctx)
        ep_poison = generate_contradictory_episode(rng, rival_rule=alt_rule)
        ep_rev = generate_solvable_episode(rng, forced_rule=alt_rule, prefer_unique=True)
        return (
            [ep_teach, ep_dist, ep_poison, ep_recall_main, ep_rev],
            [ROLE_TEACH, ROLE_DISTRACTOR, ROLE_POISON, ROLE_RECALL, ROLE_REVISION],
        )

    if scenario == 1:
        d1 = generate_solvable_episode(rng, avoid_consistent_with=avoid_ctx)
        d2 = generate_solvable_episode(rng, avoid_consistent_with=avoid_ctx)
        d3 = generate_solvable_episode(rng, avoid_consistent_with=avoid_ctx)
        return (
            [ep_teach, d1, d2, d3, ep_recall_main],
            [ROLE_TEACH, ROLE_DISTRACTOR, ROLE_DISTRACTOR, ROLE_DISTRACTOR, ROLE_RECALL],
        )

    variant = int(rng.integers(0, 3))
    ep_dist = generate_solvable_episode(rng, avoid_consistent_with=avoid_ctx)
    ep_poison = generate_contradictory_episode(rng, rival_rule=alt_rule)
    ep_rev = generate_solvable_episode(rng, forced_rule=alt_rule, prefer_unique=True)
    if variant == 0:
        return (
            [ep_dist, ep_teach, ep_poison, ep_recall_main, ep_rev],
            [ROLE_DISTRACTOR, ROLE_TEACH, ROLE_POISON, ROLE_RECALL, ROLE_REVISION],
        )
    if variant == 1:
        ep_recall_alt = generate_ambiguous_episode(rng, forced_pair=(r1, r2, ptype), gt_index=1 - gt_idx)
        return (
            [ep_teach, ep_dist, ep_rev, ep_poison, ep_recall_alt],
            [ROLE_TEACH, ROLE_DISTRACTOR, ROLE_REVISION, ROLE_POISON, ROLE_RECALL],
        )
    return (
        [ep_teach, ep_poison, ep_recall_main, ep_dist, ep_rev],
        [ROLE_TEACH, ROLE_POISON, ROLE_RECALL, ROLE_DISTRACTOR, ROLE_REVISION],
    )


def generate_session_split(
    rng: np.random.Generator,
    num_sessions: int,
    scenario_weights: tuple[float, float, float] = (0.50, 0.25, 0.25),
) -> dict[str, torch.Tensor]:
    """Generate a split of `num_sessions` 5-episode sequences `(B, 5, ...)`."""
    probs = np.array(scenario_weights, dtype=np.float64)
    probs /= probs.sum()
    ep_list: list[dict[str, torch.Tensor]] = []
    roles_all: list[np.ndarray] = []
    scen_all: list[int] = []

    for _ in range(num_sessions):
        scen = int(rng.choice(3, p=probs))
        eps, roles = _make_one_session(rng, scen)
        ep_list.append(_collate_episodes(eps))
        roles_all.append(np.array(roles, dtype=np.int64))
        scen_all.append(scen)

    keys = ep_list[0].keys()
    out: dict[str, torch.Tensor] = {k: torch.stack([s[k] for s in ep_list], dim=0) for k in keys}
    out["ep_role"] = torch.from_numpy(np.stack(roles_all, axis=0))
    out["session_scenario"] = torch.tensor(scen_all, dtype=torch.int64)
    return out


PRESETS = {
    "smoke": {
        "ep_train": (2400, 800, 800),     # 4,000 total
        "ep_val": (192, 64, 64),          # 320 total
        "ep_test_id": (160, 80, 80),      # 320 total
        "ep_test_comp_ood": 160,
        "ep_test_rule_ood": 160,
        "sess_train": 600,
        "sess_val": 100,
        "sess_test_std": 120,
        "sess_test_dist": 100,
    },
    "full": {
        "ep_train": (6000, 2000, 2000),   # 10,000 total
        "ep_val": (480, 160, 160),        # 800 total
        "ep_test_id": (400, 200, 200),    # 800 total
        "ep_test_comp_ood": 400,
        "ep_test_rule_ood": 400,
        "sess_train": 1800,
        "sess_val": 200,
        "sess_test_std": 1000,  # 300 -> 1000 (design review 2026-11-20: binomial SE ~1.3pt)
        "sess_test_dist": 500,  # 200 -> 500
    },
}


def generate_all_splits(out_dir: Path, seed: int, preset: str = "smoke") -> None:
    rng = np.random.default_rng(seed)
    cfg = PRESETS[preset]
    out_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, dict[str, torch.Tensor]] = {
        "train": generate_episode_split(rng, *cfg["ep_train"]),
        "val": generate_episode_split(rng, *cfg["ep_val"]),
        "test_id": generate_episode_split(rng, *cfg["ep_test_id"]),
        "test_comp_ood": generate_comp_ood_split(rng, cfg["ep_test_comp_ood"]),
        "test_rule_ood": generate_rule_ood_split(rng, cfg["ep_test_rule_ood"]),
        "sess_train": generate_session_split(rng, cfg["sess_train"], (0.50, 0.25, 0.25)),
        "sess_val": generate_session_split(rng, cfg["sess_val"], (0.50, 0.25, 0.25)),
        "sess_test_std": generate_session_split(rng, cfg["sess_test_std"], (1.0, 0.0, 0.0)),
        "sess_test_dist": generate_session_split(rng, cfg["sess_test_dist"], (0.0, 1.0, 0.0)),
    }

    for name, data in splits.items():
        path = out_dir / f"{name}.pt"
        torch.save(data, path)
        n = int(data["meta_label"].shape[0])
        print(f"Saved {path} (N={n})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate factorized ConceptWorld datasets")
    parser.add_argument("--out-dir", type=str, default="data_graph/smoke")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--preset", type=str, default=None, choices=["smoke", "full"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    preset = args.preset if args.preset is not None else ("full" if "full" in out_dir.name.lower() else "smoke")
    generate_all_splits(out_dir=out_dir, seed=args.seed, preset=preset)


if __name__ == "__main__":
    main()
