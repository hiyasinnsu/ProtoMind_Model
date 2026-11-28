"""Structural rules, compositional OOD splits, Rule-OOD operations, and exact symbolic oracle."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from .grid_world import (
    GRID_SIZE,
    NUM_COLORS,
    NUM_SHAPES,
    NUM_SIZES,
    empty_grid,
    grid_to_bytes,
    validate_grid,
)


@dataclass(frozen=True)
class Rule:
    cond_family: str
    cond_param: Any
    action_family: str
    action_param: Any

    def __str__(self) -> str:
        c_str = self.cond_family if self.cond_param is None else f"{self.cond_family}={self.cond_param}"
        a_str = self.action_family if self.action_param in (None, "toggle", "remove") else f"{self.action_family}:{self.action_param}"
        return f"IF({c_str}) -> {a_str}"


@dataclass(frozen=True)
class OODRule:
    """Unseen primitive operations used exclusively for Rule-OOD evaluation."""
    name: str
    cond_param: Any = None

    def __str__(self) -> str:
        return f"OOD({self.name})"


# Compositional OOD pairs held out completely from training and ID splits.
COMP_OOD_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("color", "reshape"),
    ("shape", "recolor"),
    ("size", "slide"),
    ("spatial", "recolor"),
    ("spatial", "delete"),
    ("global", "move"),
})

ALL_CONDITIONS: list[tuple[str, Any]] = (
    [("all", None)]
    + [("color", c) for c in range(1, NUM_COLORS + 1)]
    + [("shape", s) for s in range(1, NUM_SHAPES + 1)]
    + [("size", z) for z in range(1, NUM_SIZES + 1)]
    + [("spatial", "adjacent"), ("spatial", "isolated")]
    + [("global", "unique_shape"), ("global", "most_freq_color")]
)

ALL_ACTIONS: list[tuple[str, Any]] = (
    [("move", d) for d in ("up", "down", "left", "right")]
    + [("slide", d) for d in ("up", "down", "left", "right")]
    + [("recolor", c) for c in range(1, NUM_COLORS + 1)]
    + [("reshape", s) for s in range(1, NUM_SHAPES + 1)]
    + [("resize", "toggle")]
    + [("delete", "remove")]
    + [("mirror", "h"), ("mirror", "v")]
)

ALL_RULES: list[Rule] = [
    Rule(cf, cp, af, ap)
    for cf, cp in ALL_CONDITIONS
    for af, ap in ALL_ACTIONS
]

ID_RULES: list[Rule] = [
    r for r in ALL_RULES if (r.cond_family, r.action_family) not in COMP_OOD_PAIRS
]

COMP_OOD_RULES: list[Rule] = [
    r for r in ALL_RULES if (r.cond_family, r.action_family) in COMP_OOD_PAIRS
]

OOD_RULES: list[OODRule] = [
    OODRule("rotate_90_cw"),
    OODRule("swap_colors"),
    OODRule("duplicate_right"),
    OODRule("gravity_and_grow"),
]


_DIR_DELTAS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}

# Precomputed traversal orders for move/slide so leading objects move first.
_SCAN_ORDERS = {
    "up": [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)],
    "down": [(r, c) for r in range(GRID_SIZE - 1, -1, -1) for c in range(GRID_SIZE)],
    "left": [(r, c) for c in range(GRID_SIZE) for r in range(GRID_SIZE)],
    "right": [(r, c) for c in range(GRID_SIZE - 1, -1, -1) for r in range(GRID_SIZE)],
}


def compute_condition_mask(grid: np.ndarray, cond_family: str, cond_param: Any) -> np.ndarray:
    """Return a (5, 5) boolean mask of objects matching the condition."""
    non_empty = grid[:, :, 0] > 0
    if cond_family == "all":
        return non_empty.copy()
    if cond_family == "color":
        return grid[:, :, 0] == cond_param
    if cond_family == "shape":
        return grid[:, :, 1] == cond_param
    if cond_family == "size":
        return grid[:, :, 2] == cond_param
    if cond_family == "spatial":
        has_neighbor = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        has_neighbor[1:, :] |= non_empty[:-1, :]
        has_neighbor[:-1, :] |= non_empty[1:, :]
        has_neighbor[:, 1:] |= non_empty[:, :-1]
        has_neighbor[:, :-1] |= non_empty[:, 1:]
        if cond_param == "adjacent":
            return non_empty & has_neighbor
        if cond_param == "isolated":
            return non_empty & (~has_neighbor)
        raise ValueError(f"Unknown spatial param: {cond_param}")
    if cond_family == "global":
        if cond_param == "unique_shape":
            shapes = grid[:, :, 1][non_empty]
            counts = np.bincount(shapes, minlength=NUM_SHAPES + 1)
            unique_shapes = counts == 1
            return non_empty & unique_shapes[grid[:, :, 1]]
        if cond_param == "most_freq_color":
            colors = grid[:, :, 0][non_empty]
            if colors.size == 0:
                return np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
            counts = np.bincount(colors, minlength=NUM_COLORS + 1)
            counts[0] = 0
            max_cnt = counts.max()
            top_colors = counts == max_cnt
            return non_empty & top_colors[grid[:, :, 0]]
        raise ValueError(f"Unknown global param: {cond_param}")
    raise ValueError(f"Unknown condition family: {cond_family}")


def _compute_all_condition_masks(grid: np.ndarray) -> dict[tuple[str, Any], np.ndarray]:
    """Compute masks for all 17 known conditions once per grid."""
    non_empty = grid[:, :, 0] > 0
    masks: dict[tuple[str, Any], np.ndarray] = {("all", None): non_empty}

    c_arr = grid[:, :, 0]
    s_arr = grid[:, :, 1]
    z_arr = grid[:, :, 2]
    for c in range(1, NUM_COLORS + 1):
        masks[("color", c)] = c_arr == c
    for s in range(1, NUM_SHAPES + 1):
        masks[("shape", s)] = s_arr == s
    for z in range(1, NUM_SIZES + 1):
        masks[("size", z)] = z_arr == z

    has_neighbor = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    has_neighbor[1:, :] |= non_empty[:-1, :]
    has_neighbor[:-1, :] |= non_empty[1:, :]
    has_neighbor[:, 1:] |= non_empty[:, :-1]
    has_neighbor[:, :-1] |= non_empty[:, 1:]
    masks[("spatial", "adjacent")] = non_empty & has_neighbor
    masks[("spatial", "isolated")] = non_empty & (~has_neighbor)

    shapes = s_arr[non_empty]
    s_counts = np.bincount(shapes, minlength=NUM_SHAPES + 1)
    masks[("global", "unique_shape")] = non_empty & (s_counts == 1)[s_arr]

    colors = c_arr[non_empty]
    if colors.size == 0:
        masks[("global", "most_freq_color")] = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    else:
        c_counts = np.bincount(colors, minlength=NUM_COLORS + 1)
        c_counts[0] = 0
        masks[("global", "most_freq_color")] = non_empty & (c_counts == c_counts.max())[c_arr]
    return masks


def apply_action_with_mask(
    grid: np.ndarray,
    mask: np.ndarray,
    action_family: str,
    action_param: Any,
) -> np.ndarray:
    """Apply an action to cells selected by `mask`."""
    out = grid.copy()
    if action_family == "move":
        dr, dc = _DIR_DELTAS[action_param]
        for r, c in _SCAN_ORDERS[action_param]:
            if mask[r, c]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and out[nr, nc, 0] == 0:
                    out[nr, nc] = out[r, c]
                    out[r, c] = 0
        return out

    if action_family == "slide":
        dr, dc = _DIR_DELTAS[action_param]
        for r, c in _SCAN_ORDERS[action_param]:
            if mask[r, c]:
                cr, cc = r, c
                while True:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and out[nr, nc, 0] == 0:
                        out[nr, nc] = out[cr, cc]
                        out[cr, cc] = 0
                        cr, cc = nr, nc
                    else:
                        break
        return out

    if action_family == "recolor":
        out[mask, 0] = int(action_param)
        return out

    if action_family == "reshape":
        out[mask, 1] = int(action_param)
        return out

    if action_family == "resize":
        # Toggle 1 <-> 2
        out[mask, 2] = 3 - out[mask, 2]
        return out

    if action_family == "delete":
        out[mask] = 0
        return out

    if action_family == "mirror":
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if not mask[r, c]:
                    continue
                tr, tc = (r, GRID_SIZE - 1 - c) if action_param == "h" else (GRID_SIZE - 1 - r, c)
                if tr == r and tc == c:
                    continue
                if grid[tr, tc, 0] == 0:
                    # Target is empty in input: move there (also clears source unless another target fills source)
                    out[tr, tc] = grid[r, c]
                    if not mask[tr, tc]:
                        out[r, c] = 0
                elif mask[tr, tc]:
                    # Both cells are targeted: mutual swap
                    out[tr, tc] = grid[r, c]
                # Else target is a stationary non-target object -> stay put
        return out

    raise ValueError(f"Unknown action family: {action_family}")


def apply_rule(grid: np.ndarray, rule: Rule | OODRule) -> np.ndarray:
    """Pure function applying a known Rule or OODRule to a 5x5x3 grid."""
    if isinstance(rule, OODRule):
        return apply_ood_rule(grid, rule)
    mask = compute_condition_mask(grid, rule.cond_family, rule.cond_param)
    return apply_action_with_mask(grid, mask, rule.action_family, rule.action_param)


def apply_ood_rule(grid: np.ndarray, rule: OODRule) -> np.ndarray:
    """Apply an unseen Rule-OOD operation."""
    if rule.name == "rotate_90_cw":
        # np.rot90 with k=3 (clockwise 90 degrees) over spatial axes (0, 1)
        return np.rot90(grid, k=3, axes=(0, 1)).copy()

    if rule.name == "swap_colors":
        out = grid.copy()
        non_empty = grid[:, :, 0] > 0
        colors = sorted(set(int(v) for v in grid[:, :, 0][non_empty]))
        if len(colors) < 2:
            return out
        c1, c2 = colors[0], colors[1]
        m1 = grid[:, :, 0] == c1
        m2 = grid[:, :, 0] == c2
        out[m1, 0] = c2
        out[m2, 0] = c1
        return out

    if rule.name == "duplicate_right":
        out = grid.copy()
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE - 2, -1, -1):
                if grid[r, c, 0] > 0 and out[r, c + 1, 0] == 0:
                    out[r, c + 1] = grid[r, c]
        return out

    if rule.name == "gravity_and_grow":
        out = empty_grid()
        for c in range(GRID_SIZE):
            col_objs = []
            for r in range(GRID_SIZE - 1, -1, -1):
                if grid[r, c, 0] > 0:
                    obj = grid[r, c].copy()
                    obj[2] = 2  # grow to large
                    col_objs.append(obj)
            for idx, obj in enumerate(col_objs):
                out[GRID_SIZE - 1 - idx, c] = obj
        return out

    raise ValueError(f"Unknown OOD rule: {rule.name}")


# Fast tuple-based evaluator for symbolic oracle (verified against apply_rule in tests)
_COND_IDX = {cond: i for i, cond in enumerate(ALL_CONDITIONS)}


def _grid_invariants(grid: np.ndarray) -> tuple[int, tuple[int, ...], list[int], list[int], list[int]]:
    pos_mask = 0
    obj_count = 0
    colors = [0] * (NUM_COLORS + 1)
    shapes = [0] * (NUM_SHAPES + 1)
    sizes = [0] * (NUM_SIZES + 1)
    c_arr = grid[:, :, 0]
    s_arr = grid[:, :, 1]
    z_arr = grid[:, :, 2]
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            cv = int(c_arr[r, c])
            if cv > 0:
                pos_mask |= 1 << (r * GRID_SIZE + c)
                obj_count += 1
                colors[cv] += 1
                shapes[int(s_arr[r, c])] += 1
                sizes[int(z_arr[r, c])] += 1
    return obj_count, (pos_mask,), colors, shapes, sizes


def find_consistent_rules(
    examples: list[tuple[np.ndarray, np.ndarray]],
    candidate_rules: list[Rule] | None = None,
) -> list[Rule]:
    """Exact symbolic oracle returning all rules in candidate_rules matching every (X, Y) pair."""
    if candidate_rules is None:
        candidate_rules = ALL_RULES
    if not examples:
        return list(candidate_rules)

    # Precompute condition masks and target bytes for each example once.
    ex_data = []
    for x, y in examples:
        masks = _compute_all_condition_masks(x)
        x_inv = _grid_invariants(x)
        y_inv = _grid_invariants(y)
        same_positions = x_inv[1] == y_inv[1]
        same_count = x_inv[0] == y_inv[0]
        same_colors = x_inv[2] == y_inv[2]
        same_shapes = x_inv[3] == y_inv[3]
        same_sizes = x_inv[4] == y_inv[4]
        x_nonempty_bytes = grid_to_bytes(x)
        y_bytes = grid_to_bytes(y)
        ex_data.append((
            x, y, masks, y_bytes,
            same_positions, same_count, same_colors, same_shapes, same_sizes,
            x_nonempty_bytes == y_bytes,
        ))

    # Filter rules sequentially starting with example 0 using exact invariance checks.
    x0, y0, masks0, y0_bytes, same_pos0, same_cnt0, same_col0, same_shp0, same_siz0, x_eq_y0 = ex_data[0]
    survivors: list[Rule] = []
    for rule in candidate_rules:
        af = rule.action_family
        # Exact mathematical pre-filters (never drop a valid rule):
        if af in ("move", "slide", "mirror"):
            if not (same_cnt0 and same_col0 and same_shp0 and same_siz0):
                continue
        elif af == "recolor":
            if not (same_pos0 and same_shapes_check(same_shp0, same_siz0)):
                continue
        elif af == "reshape":
            if not (same_pos0 and same_col0 and same_siz0):
                continue
        elif af == "resize":
            if not (same_pos0 and same_col0 and same_shp0):
                continue
        elif af == "delete":
            # Delete cannot create objects or move/recolor/reshape/resize existing ones
            if x_eq_y0:
                pass
            elif ex_data[0][0][:, :, 0].sum() == 0:
                continue

        m0 = masks0[(rule.cond_family, rule.cond_param)]
        if not m0.any():
            if not x_eq_y0:
                continue
        else:
            out0 = apply_action_with_mask(x0, m0, af, rule.action_param)
            if grid_to_bytes(out0) != y0_bytes:
                continue

        # Check remaining examples
        ok = True
        for x, y, masks, y_bytes, same_pos, same_cnt, same_col, same_shp, same_siz, x_eq_y in ex_data[1:]:
            if af in ("move", "slide", "mirror"):
                if not (same_cnt and same_col and same_shp and same_siz):
                    ok = False
                    break
            elif af == "recolor":
                if not (same_pos and same_shp and same_siz):
                    ok = False
                    break
            elif af == "reshape":
                if not (same_pos and same_col and same_siz):
                    ok = False
                    break
            elif af == "resize":
                if not (same_pos and same_col and same_shp):
                    ok = False
                    break

            m = masks[(rule.cond_family, rule.cond_param)]
            if not m.any():
                if not x_eq_y:
                    ok = False
                    break
            else:
                out = apply_action_with_mask(x, m, af, rule.action_param)
                if grid_to_bytes(out) != y_bytes:
                    ok = False
                    break
        if ok:
            survivors.append(rule)
    return survivors


def same_shapes_check(same_shp: bool, same_siz: bool) -> bool:
    return same_shp and same_siz


def check_query_uniqueness(
    consistent_rules: list[Rule],
    query_x: np.ndarray,
) -> tuple[bool, list[np.ndarray]]:
    """Return (is_unique, distinct_outputs) of consistent_rules applied to query_x."""
    if not consistent_rules:
        return False, []
    seen: dict[bytes, np.ndarray] = {}
    for rule in consistent_rules:
        out = apply_rule(query_x, rule)
        key = grid_to_bytes(out)
        if key not in seen:
            seen[key] = out
    outputs = list(seen.values())
    return (len(outputs) == 1), outputs


def verify_split_coverage() -> dict[str, Any]:
    """Verify every condition family and action family appears in ID_RULES multiple times."""
    cond_counts = Counter(r.cond_family for r in ID_RULES)
    act_counts = Counter(r.action_family for r in ID_RULES)
    ood_cond_counts = Counter(r.cond_family for r in COMP_OOD_RULES)
    ood_act_counts = Counter(r.action_family for r in COMP_OOD_RULES)
    return {
        "total_rules": len(ALL_RULES),
        "id_rules": len(ID_RULES),
        "comp_ood_rules": len(COMP_OOD_RULES),
        "id_cond_families": dict(cond_counts),
        "id_action_families": dict(act_counts),
        "comp_ood_cond_families": dict(ood_cond_counts),
        "comp_ood_action_families": dict(ood_act_counts),
    }


def find_consistent_rules_bruteforce(
    examples: list[tuple[np.ndarray, np.ndarray]],
    candidate_rules: list[Rule] | None = None,
) -> list[Rule]:
    """Reference unoptimized brute-force oracle for unit testing equivalence."""
    if candidate_rules is None:
        candidate_rules = ALL_RULES
    survivors = []
    for rule in candidate_rules:
        if all(grid_to_bytes(apply_rule(x, rule)) == grid_to_bytes(y) for x, y in examples):
            survivors.append(rule)
    return survivors
