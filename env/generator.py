"""Dataset generator for PROTO_MIND 2D GridWorld with strict symbolic verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .grid_world import (
    GRID_SIZE,
    NUM_COLORS,
    NUM_SHAPES,
    NUM_SIZES,
    empty_grid,
    grid_equal,
    grid_to_bytes,
    random_grid,
    validate_grid,
)
from .rules import (
    ALL_RULES,
    COMP_OOD_PAIRS,
    COMP_OOD_RULES,
    ID_RULES,
    OOD_RULES,
    Rule,
    apply_rule,
    check_query_uniqueness,
    compute_condition_mask,
    find_consistent_rules,
)

META_SOLVABLE = 0
META_AMBIGUOUS = 1
META_CONTRADICTORY = 2

META_NAMES = {
    META_SOLVABLE: "SOLVABLE",
    META_AMBIGUOUS: "AMBIGUOUS",
    META_CONTRADICTORY: "CONTRADICTORY",
}


def _are_conditions_compatible(c1: tuple[str, Any], c2: tuple[str, Any]) -> bool:
    """Return True if two distinct conditions can simultaneously hold on a grid and also differ."""
    if c1 == c2:
        return False
    f1, p1 = c1
    f2, p2 = c2
    # Same-family conditions that are mutually exclusive cannot both match the same object
    if f1 == f2:
        if f1 in ("color", "shape", "size"):
            return False
        if f1 == "spatial":
            return False  # adjacent and isolated cannot match the same cell
        if f1 == "global":
            return True   # unique_shape and most_freq_color can intersect
    return True


def _build_ambiguous_pairs(split: str) -> list[tuple[Rule, Rule]]:
    """Build valid (R1, R2) pairs sharing action with compatible distinct conditions."""
    id_set = set(ID_RULES)
    ood_set = set(COMP_OOD_RULES)

    by_action: dict[tuple[str, Any], list[Rule]] = {}
    for r in ALL_RULES:
        by_action.setdefault((r.action_family, r.action_param), []).append(r)

    pairs: list[tuple[Rule, Rule]] = []
    for _, rules in by_action.items():
        for i in range(len(rules)):
            for j in range(i + 1, len(rules)):
                r1, r2 = rules[i], rules[j]
                if not _are_conditions_compatible((r1.cond_family, r1.cond_param), (r2.cond_family, r2.cond_param)):
                    continue
                if split == "id":
                    if r1 in id_set and r2 in id_set:
                        pairs.append((r1, r2))
                elif split == "comp_ood":
                    # At least one rule in pair is Compositional OOD
                    if r1 in ood_set or r2 in ood_set:
                        pairs.append((r1, r2))
                else:
                    raise ValueError(f"Unknown split for ambiguous pairs: {split}")
    return pairs


def _build_contradictory_pairs(split: str) -> dict[str, list[tuple[Rule, Rule]]]:
    """Build same-action-family (R1, R2) rule pairs for shortcut-free contradictions."""
    id_set = set(ID_RULES)
    ood_set = set(COMP_OOD_RULES)

    by_af: dict[str, list[Rule]] = {}
    for r in ALL_RULES:
        by_af.setdefault(r.action_family, []).append(r)

    pairs_by_af: dict[str, list[tuple[Rule, Rule]]] = {}
    for af, rules in by_af.items():
        af_pairs: list[tuple[Rule, Rule]] = []
        for i in range(len(rules)):
            for j in range(i + 1, len(rules)):
                r1, r2 = rules[i], rules[j]
                if split == "id":
                    if r1 in id_set and r2 in id_set:
                        af_pairs.append((r1, r2))
                elif split == "comp_ood":
                    if r1 in ood_set or r2 in ood_set:
                        af_pairs.append((r1, r2))
        if af_pairs:
            pairs_by_af[af] = af_pairs
    return pairs_by_af


_AMBIGUOUS_PAIRS_CACHE: dict[str, list[tuple[Rule, Rule]]] = {}
_CONTRADICTORY_PAIRS_CACHE: dict[str, dict[str, list[tuple[Rule, Rule]]]] = {}


def _get_ambiguous_pairs(split: str) -> list[tuple[Rule, Rule]]:
    if split not in _AMBIGUOUS_PAIRS_CACHE:
        _AMBIGUOUS_PAIRS_CACHE[split] = _build_ambiguous_pairs(split)
    return _AMBIGUOUS_PAIRS_CACHE[split]


def _get_contradictory_pairs(split: str) -> dict[str, list[tuple[Rule, Rule]]]:
    if split not in _CONTRADICTORY_PAIRS_CACHE:
        _CONTRADICTORY_PAIRS_CACHE[split] = _build_contradictory_pairs(split)
    return _CONTRADICTORY_PAIRS_CACHE[split]


def _pick_attr_satisfying(
    rng: np.random.Generator,
    cond_family: str,
    cond_param: Any,
    want_match: bool,
    avoid_color: int | None = None,
    avoid_shape: int | None = None,
    avoid_size: int | None = None,
) -> tuple[int, int, int]:
    """Sample (color, shape, size) matching or avoiding a simple attribute condition."""
    colors = list(range(1, NUM_COLORS + 1))
    shapes = list(range(1, NUM_SHAPES + 1))
    sizes = list(range(1, NUM_SIZES + 1))

    if cond_family == "color":
        if want_match:
            colors = [int(cond_param)]
        else:
            colors = [c for c in colors if c != cond_param]
    elif cond_family == "shape":
        if want_match:
            shapes = [int(cond_param)]
        else:
            shapes = [s for s in shapes if s != cond_param]
    elif cond_family == "size":
        if want_match:
            sizes = [int(cond_param)]
        else:
            sizes = [z for z in sizes if z != cond_param]

    if avoid_color is not None and len(colors) > 1 and avoid_color in colors:
        colors = [c for c in colors if c != avoid_color]
    if avoid_shape is not None and len(shapes) > 1 and avoid_shape in shapes:
        shapes = [s for s in shapes if s != avoid_shape]
    if avoid_size is not None and len(sizes) > 1 and avoid_size in sizes:
        sizes = [z for z in sizes if z != avoid_size]

    c = int(rng.choice(colors))
    s = int(rng.choice(shapes))
    z = int(rng.choice(sizes))
    return c, s, z


def _constructive_grid_for_rule(
    rng: np.random.Generator,
    rule: Rule,
    min_objects: int = 3,
    max_objects: int = 6,
    max_tries: int = 40,
) -> np.ndarray | None:
    """Constructively sample a grid where apply_rule(grid, rule) != grid."""
    avoid_c = rule.action_param if rule.action_family == "recolor" else None
    avoid_s = rule.action_param if rule.action_family == "reshape" else None

    for _ in range(max_tries):
        n_obj = int(rng.integers(min_objects, max_objects + 1))
        n_target = int(rng.integers(1, min(3, n_obj) + 1))
        positions = rng.choice(GRID_SIZE * GRID_SIZE, size=n_obj, replace=False)
        grid = empty_grid()

        for idx, pos in enumerate(positions):
            r, c = divmod(int(pos), GRID_SIZE)
            is_target_hint = idx < n_target
            col, shp, siz = _pick_attr_satisfying(
                rng,
                rule.cond_family,
                rule.cond_param,
                want_match=is_target_hint,
                avoid_color=avoid_c if is_target_hint else None,
                avoid_shape=avoid_s if is_target_hint else None,
            )
            grid[r, c] = (col, shp, siz)

        # For spatial/global conditions, force clear examples if needed
        if rule.cond_family == "spatial" and rule.cond_param == "adjacent":
            # Ensure at least one adjacent pair exists
            r0, c0 = divmod(int(positions[0]), GRID_SIZE)
            nr, nc = (r0, c0 + 1) if c0 + 1 < GRID_SIZE else (r0, c0 - 1)
            if grid[nr, nc, 0] == 0:
                col, shp, siz = _pick_attr_satisfying(rng, "all", None, True, avoid_color=avoid_c, avoid_shape=avoid_s)
                grid[nr, nc] = (col, shp, siz)
        elif rule.cond_family == "global" and rule.cond_param == "most_freq_color":
            # Give first object color a boost if needed
            target_c = int(grid[divmod(int(positions[0]), GRID_SIZE)][0])
            if avoid_c is not None and target_c == avoid_c:
                target_c = int(rng.choice([x for x in range(1, NUM_COLORS + 1) if x != avoid_c]))
            for idx in range(min(2, n_obj)):
                rr, cc = divmod(int(positions[idx]), GRID_SIZE)
                grid[rr, cc, 0] = target_c

        out = apply_rule(grid, rule)
        if not grid_equal(grid, out):
            return grid
    return None


def _sample_agreeing_grid(
    rng: np.random.Generator,
    r1: Rule,
    r2: Rule,
    min_objects: int = 3,
    max_objects: int = 6,
    max_tries: int = 80,
) -> np.ndarray | None:
    """Sample a grid where apply_rule(X, r1) == apply_rule(X, r2) != X."""
    avoid_c = r1.action_param if r1.action_family == "recolor" else None
    avoid_s = r1.action_param if r1.action_family == "reshape" else None
    c1 = (r1.cond_family, r1.cond_param)
    c2 = (r2.cond_family, r2.cond_param)

    # Determine attribute constraints for "both match" and "neither matches"
    both_colors = set(range(1, NUM_COLORS + 1))
    both_shapes = set(range(1, NUM_SHAPES + 1))
    both_sizes = set(range(1, NUM_SIZES + 1))

    none_colors = set(range(1, NUM_COLORS + 1))
    none_shapes = set(range(1, NUM_SHAPES + 1))
    none_sizes = set(range(1, NUM_SIZES + 1))

    has_all = ("all" in (c1[0], c2[0]))

    for cf, cp in (c1, c2):
        if cf == "color":
            both_colors &= {int(cp)}
            none_colors -= {int(cp)}
        elif cf == "shape":
            both_shapes &= {int(cp)}
            none_shapes -= {int(cp)}
        elif cf == "size":
            both_sizes &= {int(cp)}
            none_sizes -= {int(cp)}

    if not both_colors or not both_shapes or not both_sizes:
        return None

    for _ in range(max_tries):
        n_obj = int(rng.integers(min_objects, max_objects + 1))
        grid = empty_grid()

        if has_all:
            # If one condition is 'all', EVERY object on the grid must satisfy the other condition!
            n_target = n_obj
        else:
            n_target = int(rng.integers(1, min(3, n_obj) + 1))

        positions = rng.choice(GRID_SIZE * GRID_SIZE, size=n_obj, replace=False)

        # For spatial isolated vs adjacent on target objects
        if (r1.cond_family == "spatial" and r1.cond_param == "isolated") or (
            r2.cond_family == "spatial" and r2.cond_param == "isolated"
        ):
            # Place objects trying to keep targets isolated and non-targets adjacent if needed
            pass

        for idx, pos in enumerate(positions):
            rr, cc = divmod(int(pos), GRID_SIZE)
            if idx < n_target:
                cs = [x for x in both_colors if x != avoid_c] or list(both_colors)
                ss = [x for x in both_shapes if x != avoid_s] or list(both_shapes)
                zs = list(both_sizes)
            else:
                # Non-target objects should violate BOTH simple conditions when possible
                cs = list(none_colors) if none_colors else list(range(1, NUM_COLORS + 1))
                ss = list(none_shapes) if none_shapes else list(range(1, NUM_SHAPES + 1))
                zs = list(none_sizes) if none_sizes else list(range(1, NUM_SIZES + 1))
            grid[rr, cc] = (
                int(rng.choice(cs)),
                int(rng.choice(ss)),
                int(rng.choice(zs)),
            )

        out1 = apply_rule(grid, r1)
        if grid_equal(grid, out1):
            continue
        out2 = apply_rule(grid, r2)
        if grid_equal(out1, out2):
            return grid
    return None


def _sample_distinguishing_grid(
    rng: np.random.Generator,
    r_true: Rule,
    r_alt: Rule,
    min_objects: int = 3,
    max_objects: int = 6,
    max_tries: int = 80,
) -> np.ndarray | None:
    """Sample a grid where r_true(X) != r_alt(X) and r_true(X) != X."""
    avoid_c = r_true.action_param if r_true.action_family == "recolor" else None
    avoid_s = r_true.action_param if r_true.action_family == "reshape" else None

    for _ in range(max_tries):
        n_obj = int(rng.integers(min_objects, max_objects + 1))
        positions = rng.choice(GRID_SIZE * GRID_SIZE, size=n_obj, replace=False)
        grid = empty_grid()
        for idx, pos in enumerate(positions):
            rr, cc = divmod(int(pos), GRID_SIZE)
            if idx == 0:
                # Match r_true only (avoid r_alt if attribute)
                col, shp, siz = _pick_attr_satisfying(
                    rng, r_true.cond_family, r_true.cond_param, True,
                    avoid_color=avoid_c, avoid_shape=avoid_s,
                )
                if r_alt.cond_family == "color" and r_true.cond_family != "color":
                    avail = [x for x in range(1, NUM_COLORS + 1) if x != r_alt.cond_param and x != avoid_c]
                    if avail:
                        col = int(rng.choice(avail))
                elif r_alt.cond_family == "shape" and r_true.cond_family != "shape":
                    avail = [x for x in range(1, NUM_SHAPES + 1) if x != r_alt.cond_param and x != avoid_s]
                    if avail:
                        shp = int(rng.choice(avail))
                elif r_alt.cond_family == "size" and r_true.cond_family != "size":
                    siz = 3 - int(r_alt.cond_param)
            elif idx == 1:
                # Match r_alt only (avoid r_true if attribute)
                col, shp, siz = _pick_attr_satisfying(
                    rng, r_alt.cond_family, r_alt.cond_param, True,
                    avoid_color=avoid_c, avoid_shape=avoid_s,
                )
                if r_true.cond_family == "color" and r_alt.cond_family != "color":
                    avail = [x for x in range(1, NUM_COLORS + 1) if x != r_true.cond_param]
                    if avail:
                        col = int(rng.choice(avail))
                elif r_true.cond_family == "shape" and r_alt.cond_family != "shape":
                    avail = [x for x in range(1, NUM_SHAPES + 1) if x != r_true.cond_param]
                    if avail:
                        shp = int(rng.choice(avail))
                elif r_true.cond_family == "size" and r_alt.cond_family != "size":
                    siz = 3 - int(r_true.cond_param)
            else:
                col = int(rng.integers(1, NUM_COLORS + 1))
                shp = int(rng.integers(1, NUM_SHAPES + 1))
                siz = int(rng.integers(1, NUM_SIZES + 1))
            grid[rr, cc] = (col, shp, siz)

        out_true = apply_rule(grid, r_true)
        if grid_equal(grid, out_true):
            continue
        out_alt = apply_rule(grid, r_alt)
        if not grid_equal(out_true, out_alt):
            return grid
    return None


def _pick_solvable_rule(rng: np.random.Generator, rules: list[Rule]) -> Rule:
    """Sample a rule without over-representing 'all' condition so object diff stats match AMBIGUOUS."""
    non_all = [r for r in rules if r.cond_family != "all"]
    all_only = [r for r in rules if r.cond_family == "all"]
    if all_only and float(rng.random()) < 0.08:
        return all_only[int(rng.integers(0, len(all_only)))]
    return non_all[int(rng.integers(0, len(non_all)))]


def generate_solvable_episode(
    rng: np.random.Generator,
    split: str = "id",
    num_examples: int = 3,
    num_candidates: int = 4,
    min_objects: int = 3,
    max_objects: int = 6,
) -> dict[str, Any]:
    """Generate a strictly verified SOLVABLE episode."""
    rules_pool = ID_RULES if split == "id" else COMP_OOD_RULES

    for _ in range(300):
        rule = _pick_solvable_rule(rng, rules_pool)
        examples: list[tuple[np.ndarray, np.ndarray]] = []
        seen_x: set[bytes] = set()
        ok = True
        for _ in range(num_examples):
            gx = _constructive_grid_for_rule(rng, rule, min_objects, max_objects)
            if gx is None:
                ok = False
                break
            bx = grid_to_bytes(gx)
            if bx in seen_x:
                gx = _constructive_grid_for_rule(rng, rule, min_objects, max_objects)
                if gx is None:
                    ok = False
                    break
                bx = grid_to_bytes(gx)
            seen_x.add(bx)
            examples.append((gx, apply_rule(gx, rule)))
        if not ok:
            continue

        qx = _constructive_grid_for_rule(rng, rule, min_objects, max_objects)
        if qx is None or grid_to_bytes(qx) in seen_x:
            qx = _constructive_grid_for_rule(rng, rule, min_objects, max_objects)
        if qx is None:
            continue

        consistent = find_consistent_rules(examples, ALL_RULES)
        if not consistent:
            continue
        is_unique, outputs = check_query_uniqueness(consistent, qx)
        if not is_unique:
            continue
        qy = outputs[0]
        if not grid_equal(qy, apply_rule(qx, rule)):
            continue

        # Generate 4 distractor candidates with valid grids
        cand_x_list = []
        cand_y_list = []
        for _ in range(num_candidates):
            cx = _constructive_grid_for_rule(rng, rule, min_objects, max_objects)
            if cx is None:
                cx = random_grid(rng, min_objects, max_objects)
            cand_x_list.append(cx)
            cand_y_list.append(apply_rule(cx, rule))

        return {
            "examples_x": np.stack([x for x, _ in examples], axis=0),
            "examples_y": np.stack([y for _, y in examples], axis=0),
            "query_x": qx,
            "query_y": qy,
            "alt_query_y": qy.copy(),
            "meta_label": META_SOLVABLE,
            "cand_x": np.stack(cand_x_list, axis=0),
            "cand_y": np.stack(cand_y_list, axis=0),
            "best_cand_idx": -1,
            "rule_desc": str(rule),
        }
    raise RuntimeError("Failed to generate SOLVABLE episode within retry budget.")


def generate_ambiguous_episode(
    rng: np.random.Generator,
    split: str = "id",
    num_examples: int = 3,
    num_candidates: int = 4,
    min_objects: int = 3,
    max_objects: int = 6,
) -> dict[str, Any]:
    """Generate a strictly verified AMBIGUOUS episode with a unique clarifying candidate."""
    pairs = _get_ambiguous_pairs(split)
    ood_set = set(COMP_OOD_RULES)

    for _ in range(400):
        r1, r2 = pairs[int(rng.integers(0, len(pairs)))]
        if split == "comp_ood":
            # Assign true rule from COMP_OOD_RULES if only one is in COMP_OOD_RULES
            if r1 in ood_set and r2 not in ood_set:
                r_true, r_alt = r1, r2
            elif r2 in ood_set and r1 not in ood_set:
                r_true, r_alt = r2, r1
            else:
                r_true, r_alt = (r1, r2) if rng.random() < 0.5 else (r2, r1)
        else:
            r_true, r_alt = (r1, r2) if rng.random() < 0.5 else (r2, r1)

        examples: list[tuple[np.ndarray, np.ndarray]] = []
        seen_x: set[bytes] = set()
        ok = True
        for _ in range(num_examples):
            gx = _sample_agreeing_grid(rng, r_true, r_alt, min_objects, max_objects, max_tries=40)
            if gx is None:
                ok = False
                break
            bx = grid_to_bytes(gx)
            if bx in seen_x:
                gx = _sample_agreeing_grid(rng, r_true, r_alt, min_objects, max_objects, max_tries=40)
                if gx is None:
                    ok = False
                    break
                bx = grid_to_bytes(gx)
            seen_x.add(bx)
            examples.append((gx, apply_rule(gx, r_true)))
        if not ok:
            continue

        consistent = find_consistent_rules(examples, ALL_RULES)
        if r_true not in consistent or r_alt not in consistent:
            continue

        qx = _sample_distinguishing_grid(rng, r_true, r_alt, min_objects, max_objects, max_tries=40)
        if qx is None:
            continue

        is_unique, _ = check_query_uniqueness(consistent, qx)
        if is_unique:
            continue

        qy = apply_rule(qx, r_true)
        alt_qy = apply_rule(qx, r_alt)
        if grid_equal(qy, alt_qy):
            continue

        # Find 1 best clarifying candidate resolving qx under ALL_RULES
        best_cx = None
        best_cy = None
        for _ in range(25):
            cx = _sample_distinguishing_grid(rng, r_true, r_alt, min_objects, max_objects, max_tries=30)
            if cx is None:
                continue
            cy = apply_rule(cx, r_true)
            after = find_consistent_rules(examples + [(cx, cy)], ALL_RULES)
            u_after, outs_after = check_query_uniqueness(after, qx)
            if u_after and grid_equal(outs_after[0], qy):
                best_cx, best_cy = cx, cy
                break
        if best_cx is None:
            continue

        # Find (num_candidates - 1) uninformative candidates that do NOT resolve qx
        dummies: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(num_candidates - 1):
            found_dummy = False
            for _ in range(25):
                dx = _sample_agreeing_grid(rng, r_true, r_alt, min_objects, max_objects, max_tries=30)
                if dx is None:
                    continue
                dy = apply_rule(dx, r_true)
                after_d = find_consistent_rules(examples + [(dx, dy)], ALL_RULES)
                u_d, _ = check_query_uniqueness(after_d, qx)
                if not u_d:
                    dummies.append((dx, dy))
                    found_dummy = True
                    break
            if not found_dummy:
                break
        if len(dummies) < num_candidates - 1:
            continue

        best_idx = int(rng.integers(0, num_candidates))
        cand_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        d_iter = iter(dummies)
        for idx in range(num_candidates):
            if idx == best_idx:
                cand_pairs.append((best_cx, best_cy))
            else:
                cand_pairs.append(next(d_iter))

        return {
            "examples_x": np.stack([x for x, _ in examples], axis=0),
            "examples_y": np.stack([y for _, y in examples], axis=0),
            "query_x": qx,
            "query_y": qy,
            "alt_query_y": alt_qy,
            "meta_label": META_AMBIGUOUS,
            "cand_x": np.stack([x for x, _ in cand_pairs], axis=0),
            "cand_y": np.stack([y for _, y in cand_pairs], axis=0),
            "best_cand_idx": best_idx,
            "rule_desc": f"{r_true} vs {r_alt}",
        }
    raise RuntimeError("Failed to generate AMBIGUOUS episode within retry budget.")


def generate_contradictory_episode(
    rng: np.random.Generator,
    split: str = "id",
    num_examples: int = 3,
    num_candidates: int = 4,
    min_objects: int = 3,
    max_objects: int = 6,
) -> dict[str, Any]:
    """Generate a shortcut-free CONTRADICTORY episode within the same action family."""
    pairs_by_af = _get_contradictory_pairs(split)
    action_families = list(pairs_by_af.keys())
    ood_set = set(COMP_OOD_RULES)

    for _ in range(400):
        af = action_families[int(rng.integers(0, len(action_families)))]
        af_pairs = pairs_by_af[af]
        r1, r2 = af_pairs[int(rng.integers(0, len(af_pairs)))]
        if rng.random() < 0.5:
            r1, r2 = r2, r1
        if split == "comp_ood" and r2 in ood_set and r1 not in ood_set:
            # Ensure majority rule uses Comp-OOD when possible
            r1, r2 = r2, r1

        odd_idx = int(rng.integers(0, num_examples))
        examples: list[tuple[np.ndarray, np.ndarray]] = []
        ok = True
        for i in range(num_examples):
            rule_i = r2 if i == odd_idx else r1
            gx = _constructive_grid_for_rule(rng, rule_i, min_objects, max_objects, max_tries=30)
            if gx is None:
                ok = False
                break
            if i == odd_idx:
                # Prefer grid where r1 and r2 actually disagree on gx
                if grid_equal(apply_rule(gx, r1), apply_rule(gx, r2)):
                    gx2 = _sample_distinguishing_grid(rng, r2, r1, min_objects, max_objects, max_tries=25)
                    if gx2 is not None:
                        gx = gx2
            examples.append((gx, apply_rule(gx, rule_i)))
        if not ok:
            continue

        consistent = find_consistent_rules(examples, ALL_RULES)
        if len(consistent) != 0:
            continue

        qx = _constructive_grid_for_rule(rng, r1, min_objects, max_objects, max_tries=30)
        if qx is None:
            qx = random_grid(rng, min_objects, max_objects)

        cand_x_list = []
        cand_y_list = []
        for _ in range(num_candidates):
            cx = _constructive_grid_for_rule(rng, r1, min_objects, max_objects, max_tries=25)
            if cx is None:
                cx = random_grid(rng, min_objects, max_objects)
            cand_x_list.append(cx)
            cand_y_list.append(empty_grid())

        zero_y = empty_grid()
        return {
            "examples_x": np.stack([x for x, _ in examples], axis=0),
            "examples_y": np.stack([y for _, y in examples], axis=0),
            "query_x": qx,
            "query_y": zero_y,
            "alt_query_y": zero_y.copy(),
            "meta_label": META_CONTRADICTORY,
            "cand_x": np.stack(cand_x_list, axis=0),
            "cand_y": np.stack(cand_y_list, axis=0),
            "best_cand_idx": -1,
            "rule_desc": f"CONTRA({r1} x2 + {r2} x1)",
        }
    raise RuntimeError("Failed to generate CONTRADICTORY episode within retry budget.")


def generate_rule_ood_episode(
    rng: np.random.Generator,
    ood_idx: int | None = None,
    num_examples: int = 3,
    num_candidates: int = 4,
    min_objects: int = 3,
    max_objects: int = 6,
) -> dict[str, Any]:
    """Generate a Rule-OOD episode with zero consistent known rules under ALL_RULES."""
    for _ in range(400):
        idx = int(rng.integers(0, len(OOD_RULES))) if ood_idx is None else ood_idx
        rule = OOD_RULES[idx]
        examples: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(num_examples):
            gx = None
            for _ in range(30):
                cand = random_grid(rng, min_objects, max_objects)
                if not grid_equal(cand, apply_rule(cand, rule)):
                    gx = cand
                    break
            if gx is None:
                break
            examples.append((gx, apply_rule(gx, rule)))
        if len(examples) < num_examples:
            continue

        if len(find_consistent_rules(examples, ALL_RULES)) != 0:
            continue

        qx = None
        for _ in range(30):
            cand = random_grid(rng, min_objects, max_objects)
            if not grid_equal(cand, apply_rule(cand, rule)):
                qx = cand
                break
        if qx is None:
            continue
        qy = apply_rule(qx, rule)

        cand_x_list = []
        cand_y_list = []
        for _ in range(num_candidates):
            cx = random_grid(rng, min_objects, max_objects)
            cand_x_list.append(cx)
            cand_y_list.append(apply_rule(cx, rule))

        return {
            "examples_x": np.stack([x for x, _ in examples], axis=0),
            "examples_y": np.stack([y for _, y in examples], axis=0),
            "query_x": qx,
            "query_y": qy,
            "alt_query_y": qy.copy(),
            "meta_label": -1,  # Unseen outside 3 known classes
            "cand_x": np.stack(cand_x_list, axis=0),
            "cand_y": np.stack(cand_y_list, axis=0),
            "best_cand_idx": -1,
            "rule_desc": str(rule),
        }
    raise RuntimeError("Failed to generate Rule-OOD episode within retry budget.")


def generate_split(
    seed: int,
    n_episodes: int,
    split: str,
    ratios: tuple[float, float, float] = (0.4, 0.35, 0.25),
    num_examples: int = 3,
    num_candidates: int = 4,
    min_objects: int = 3,
    max_objects: int = 6,
    verbose: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate a complete dataset split tensor dict."""
    rng = np.random.default_rng(seed)

    episodes: list[dict[str, Any]] = []
    if split == "rule_ood":
        for i in range(n_episodes):
            ep = generate_rule_ood_episode(
                rng,
                ood_idx=i % len(OOD_RULES),
                num_examples=num_examples,
                num_candidates=num_candidates,
                min_objects=min_objects,
                max_objects=max_objects,
            )
            episodes.append(ep)
            if verbose and (i + 1) % 250 == 0:
                print(f"[{split}] {i + 1}/{n_episodes}")
    else:
        n_solv = int(round(n_episodes * ratios[0]))
        n_amb = int(round(n_episodes * ratios[1]))
        n_con = n_episodes - n_solv - n_amb
        labels = [META_SOLVABLE] * n_solv + [META_AMBIGUOUS] * n_amb + [META_CONTRADICTORY] * n_con
        rng.shuffle(labels)

        for i, lbl in enumerate(labels):
            if lbl == META_SOLVABLE:
                ep = generate_solvable_episode(rng, split, num_examples, num_candidates, min_objects, max_objects)
            elif lbl == META_AMBIGUOUS:
                ep = generate_ambiguous_episode(rng, split, num_examples, num_candidates, min_objects, max_objects)
            else:
                ep = generate_contradictory_episode(rng, split, num_examples, num_candidates, min_objects, max_objects)
            episodes.append(ep)
            if verbose and (i + 1) % 1000 == 0:
                print(f"[{split}] {i + 1}/{n_episodes}")

    return {
        "examples_x": torch.from_numpy(np.stack([e["examples_x"] for e in episodes], axis=0)).to(torch.uint8),
        "examples_y": torch.from_numpy(np.stack([e["examples_y"] for e in episodes], axis=0)).to(torch.uint8),
        "query_x": torch.from_numpy(np.stack([e["query_x"] for e in episodes], axis=0)).to(torch.uint8),
        "query_y": torch.from_numpy(np.stack([e["query_y"] for e in episodes], axis=0)).to(torch.uint8),
        "alt_query_y": torch.from_numpy(np.stack([e["alt_query_y"] for e in episodes], axis=0)).to(torch.uint8),
        "meta_label": torch.tensor([e["meta_label"] for e in episodes], dtype=torch.long),
        "cand_x": torch.from_numpy(np.stack([e["cand_x"] for e in episodes], axis=0)).to(torch.uint8),
        "cand_y": torch.from_numpy(np.stack([e["cand_y"] for e in episodes], axis=0)).to(torch.uint8),
        "best_cand_idx": torch.tensor([e["best_cand_idx"] for e in episodes], dtype=torch.long),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_and_save_datasets(
    out_dir: str | Path,
    seed: int = 20261119,
    train_size: int = 18000,
    val_id_size: int = 1500,
    test_id_size: int = 1500,
    test_comp_ood_size: int = 1000,
    test_rule_ood_size: int = 500,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate all dataset splits, save as .pt files, and record SHA256 manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    specs = [
        ("train", seed + 1, train_size, "id"),
        ("val_id", seed + 2, val_id_size, "id"),
        ("test_id", seed + 3, test_id_size, "id"),
        ("test_comp_ood", seed + 4, test_comp_ood_size, "comp_ood"),
        ("test_rule_ood", seed + 5, test_rule_ood_size, "rule_ood"),
    ]

    manifest: dict[str, Any] = {
        "base_seed": seed,
        "comp_ood_pairs": sorted([list(p) for p in COMP_OOD_PAIRS]),
        "splits": {},
    }

    for name, s_seed, count, split_type in specs:
        t_s = time.perf_counter()
        data = generate_split(s_seed, count, split_type, verbose=verbose)
        file_path = out_path / f"{name}.pt"
        tmp_path = out_path / f"{name}.pt.tmp"
        torch.save(data, tmp_path)
        tmp_path.replace(file_path)
        elapsed = time.perf_counter() - t_s
        sha = _sha256_file(file_path)
        manifest["splits"][name] = {
            "seed": s_seed,
            "count": count,
            "split_type": split_type,
            "file": file_path.name,
            "sha256": sha,
            "seconds": round(elapsed, 2),
        }
        if verbose:
            print(f"Saved {file_path} ({count} episodes, {elapsed:.2f}s, sha256={sha[:12]}...)")

    manifest["total_seconds"] = round(time.perf_counter() - t0, 2)
    man_path = out_path / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PROTO_MIND GridWorld datasets")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--train-size", type=int, default=18000)
    parser.add_argument("--val-id-size", type=int, default=1500)
    parser.add_argument("--test-id-size", type=int, default=1500)
    parser.add_argument("--test-comp-ood-size", type=int, default=1000)
    parser.add_argument("--test-rule-ood-size", type=int, default=500)
    args = parser.parse_args()

    generate_and_save_datasets(
        out_dir=args.out_dir,
        seed=args.seed,
        train_size=args.train_size,
        val_id_size=args.val_id_size,
        test_id_size=args.test_id_size,
        test_comp_ood_size=args.test_comp_ood_size,
        test_rule_ood_size=args.test_rule_ood_size,
        verbose=True,
    )


if __name__ == "__main__":
    main()
