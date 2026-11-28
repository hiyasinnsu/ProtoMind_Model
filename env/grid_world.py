"""5x5 Grid World representation and invariants for PROTO_MIND."""
from __future__ import annotations

import numpy as np

GRID_SIZE = 5
NUM_COLORS = 6   # 1..6 (0 = empty)
NUM_SHAPES = 4   # 1..4 (0 = empty)
NUM_SIZES = 2    # 1..2 (0 = empty)


def empty_grid() -> np.ndarray:
    """Create an empty 5x5x3 uint8 grid."""
    return np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)


def validate_grid(grid: np.ndarray) -> bool:
    """Check shape, dtype range, and empty/non-empty cell consistency."""
    if not isinstance(grid, np.ndarray) or grid.shape != (GRID_SIZE, GRID_SIZE, 3):
        return False
    c = grid[:, :, 0]
    s = grid[:, :, 1]
    z = grid[:, :, 2]
    is_empty = (c == 0) & (s == 0) & (z == 0)
    is_valid_obj = (
        (c >= 1) & (c <= NUM_COLORS)
        & (s >= 1) & (s <= NUM_SHAPES)
        & (z >= 1) & (z <= NUM_SIZES)
    )
    return bool(np.all(is_empty | is_valid_obj))


def grid_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Check exact equality of two grids."""
    return bool(np.array_equal(a, b))


def grid_diff_count(a: np.ndarray, b: np.ndarray) -> int:
    """Count number of cells that differ between two grids."""
    return int(np.any(a != b, axis=-1).sum())


def count_objects(grid: np.ndarray) -> int:
    """Count number of non-empty objects on the grid."""
    return int((grid[:, :, 0] > 0).sum())


def grid_to_bytes(grid: np.ndarray) -> bytes:
    """Canonical byte representation for hashing/equality checks."""
    return np.asarray(grid, dtype=np.uint8).tobytes()


def place_objects(objects: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    """Construct a grid from [(row, col, color, shape, size), ...]."""
    grid = empty_grid()
    for r, c, color, shape, size in objects:
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE):
            raise ValueError(f"Out of bounds cell ({r}, {c})")
        if not (1 <= color <= NUM_COLORS and 1 <= shape <= NUM_SHAPES and 1 <= size <= NUM_SIZES):
            raise ValueError(f"Invalid object attributes {(color, shape, size)}")
        if grid[r, c, 0] != 0:
            raise ValueError(f"Duplicate object placement at ({r}, {c})")
        grid[r, c, 0] = color
        grid[r, c, 1] = shape
        grid[r, c, 2] = size
    return grid


def random_grid(
    rng: np.random.Generator,
    min_objects: int = 3,
    max_objects: int = 6,
) -> np.ndarray:
    """Generate a random valid grid with between min_objects and max_objects objects."""
    n_obj = int(rng.integers(min_objects, max_objects + 1))
    positions = rng.choice(GRID_SIZE * GRID_SIZE, size=n_obj, replace=False)
    grid = empty_grid()
    colors = rng.integers(1, NUM_COLORS + 1, size=n_obj)
    shapes = rng.integers(1, NUM_SHAPES + 1, size=n_obj)
    sizes = rng.integers(1, NUM_SIZES + 1, size=n_obj)
    for idx, pos in enumerate(positions):
        r, c = divmod(int(pos), GRID_SIZE)
        grid[r, c, 0] = colors[idx]
        grid[r, c, 1] = shapes[idx]
        grid[r, c, 2] = sizes[idx]
    return grid
