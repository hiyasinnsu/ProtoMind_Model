"""Non-grid Entity-Relation graph representation (`ConceptWorld`).

Purely symbolic & relational (NO 2D coordinates, NO spatial biases):
- Up to `MAX_ENTITIES = 8` active entities (`MIN_ENTITIES = 4..8`), padded with
  `node_mask = False` and zeroed attributes/edges.
- Each entity has `NUM_ATTRS = 4` discrete integer attributes in `0..3`:
  KIND, STATE, ENERGY, TAG.
- Directed typed edges `(8, 8)` take values in `0..4` (0 = NONE, 1..4 typed relations).
- Strictly permutation-equivariant under any permutation `pi` of entity indices.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

MIN_ENTITIES = 4
MAX_ENTITIES = 8
MAX_SUPPLIES_IN_GRAPH = MAX_ENTITIES  # backward compatibility alias

NUM_ATTRS = 4
ATTR_CARD = 4

ATTR_KIND = 0
ATTR_STATE = 1
ATTR_ENERGY = 2
ATTR_TAG = 3
ATTR_NAMES = ("KIND", "STATE", "ENERGY", "TAG")

NUM_EDGE_TYPES = 5
EDGE_NONE = 0
EDGE_TRIGGERS = 1
EDGE_FEEDS = 2
EDGE_INHIBITS = 3
EDGE_PAIRS = 4
EDGE_TYPE_NAMES = (
    "NONE",
    "TRIGGERS",
    "FEEDS",
    "INHIBITS",
    "PAIRS",
)


@dataclass
class ConceptGraph:
    """In-memory graph snapshot with padded fixed arrays `(8, 4)`, `(8, 8)`, `(8,)`."""

    nodes: np.ndarray       # int64 (MAX_ENTITIES, NUM_ATTRS) in 0..3, padded rows = 0
    edges: np.ndarray       # int64 (MAX_ENTITIES, MAX_ENTITIES) in 0..4, diag=0, padded = 0
    node_mask: np.ndarray   # bool  (MAX_ENTITIES,)

    @property
    def num_active(self) -> int:
        return int(self.node_mask.sum())

    def clone(self) -> "ConceptGraph":
        return ConceptGraph(
            nodes=self.nodes.copy(),
            edges=self.edges.copy(),
            node_mask=self.node_mask.copy(),
        )


def sample_random_graph(
    rng: np.random.Generator,
    min_entities: int = MIN_ENTITIES,
    max_entities: int = MAX_ENTITIES,
    edge_prob_range: tuple[float, float] = (0.20, 0.35),
) -> ConceptGraph:
    """Sample a random non-grid ConceptGraph with N active nodes and sparse typed edges."""
    n_active = int(rng.integers(min_entities, max_entities + 1))
    nodes = np.zeros((MAX_ENTITIES, NUM_ATTRS), dtype=np.int64)
    edges = np.zeros((MAX_ENTITIES, MAX_ENTITIES), dtype=np.int64)
    node_mask = np.zeros((MAX_ENTITIES,), dtype=bool)
    node_mask[:n_active] = True

    nodes[:n_active] = rng.integers(0, ATTR_CARD, size=(n_active, NUM_ATTRS), dtype=np.int64)

    p_edge = float(rng.uniform(edge_prob_range[0], edge_prob_range[1]))
    present = rng.random((n_active, n_active)) < p_edge
    np.fill_diagonal(present, False)
    edge_vals = rng.integers(1, NUM_EDGE_TYPES, size=(n_active, n_active), dtype=np.int64)
    edges[:n_active, :n_active] = np.where(present, edge_vals, 0)

    return ConceptGraph(nodes=nodes, edges=edges, node_mask=node_mask)


def permute_graph(
    nodes: np.ndarray,
    edges: np.ndarray,
    node_mask: np.ndarray,
    perm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Permute entity indices using permutation `perm` of length `MAX_ENTITIES`."""
    p = np.asarray(perm, dtype=np.int64)
    new_nodes = nodes[p]
    new_edges = edges[np.ix_(p, p)]
    new_mask = node_mask[p]
    return new_nodes, new_edges, new_mask
