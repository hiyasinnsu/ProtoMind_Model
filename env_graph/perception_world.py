"""Phase 10 (Task 10-1): Continuous noisy cluttered sensory world (`env_graph/perception_world.py`).

Renders discrete non-grid causal ConceptGraphs into continuous 32-D object observations and 12-D
pairwise relational vectors mixed across up to `M_MAX_SLOTS = 16` permutation-shuffled slots
containing both causal entities and independently drifting background clutter distractors.

Zero leakage:
- Raw observations `(obs_x, obs_y, rel_x, rel_y, obs_mask)` carry NO clutter indicator bits,
  NO explicit occlusion flags, NO true-slot indices, and NO rule_id metadata.
- Evaluation ground truth (`gt_x_full`, `gt_y_full`, `gt_e_full`, `gt_sal_mask`) is strictly aligned
  to the raw 16-slot layout for zero-leakage exact scoring after abstraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from env_graph.compound_logic import (
    AtomLit,
    CompoundRuleSpec,
    OP_AND,
    OP_OR,
    OP_XOR,
    REL_SELF,
    apply_compound_rule,
    is_comp_ood_spec,
)
from env_graph.concept_world import (
    ATTR_CARD,
    ATTR_NAMES,
    MAX_ENTITIES,
    MIN_ENTITIES,
    NUM_ATTRS,
    NUM_EDGE_TYPES,
    sample_random_graph,
)
from env_graph.rules import (
    ALL_CONDITIONS,
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_ACTIONS,
    apply_known_rule,
    find_consistent_single_rules,
)

M_MAX_SLOTS = 16
D_OBJ = 32
D_REL = 12


def _random_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return (q * d[None, :]).astype(np.float32)


def _sample_unit_rows(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    x = rng.standard_normal(shape)
    norm = np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-6)
    return (x / norm).astype(np.float32)


class SensorPhysics:
    """Fixed sensory projection mixing semantic prototypes, clutter, nuisance drift & occlusion."""

    def __init__(self, seed: int = 10001) -> None:
        rng = np.random.default_rng(seed)
        # 4 attributes x 4 mutually orthogonal value directions in R^4 x 2 appearance modes (norm 2.6)
        self.P_attr = np.zeros((NUM_ATTRS, ATTR_CARD, 2, 4), dtype=np.float32)
        for a in range(NUM_ATTRS):
            q4 = _random_orthogonal(rng, 4)
            for v in range(ATTR_CARD):
                base = q4[v] * 2.6
                for m_i in range(2):
                    pert = _sample_unit_rows(rng, (4,)) * 0.35
                    vec = base + pert
                    self.P_attr[a, v, m_i] = (vec / np.linalg.norm(vec).clip(min=1e-6) * 2.6).astype(np.float32)

        # Clutter distractors: share 2 plausible-looking attr blocks + 2 out-of-manifold clutter blocks (norm ~ 5.2)
        self.P_clutter = np.zeros((8, 16), dtype=np.float32)
        for c in range(8):
            a_keep = c % NUM_ATTRS
            b_keep = (c + 1) % NUM_ATTRS
            vec = np.zeros((16,), dtype=np.float32)
            for a in range(NUM_ATTRS):
                sl = slice(4 * a, 4 * (a + 1))
                if a in (a_keep, b_keep):
                    vec[sl] = self.P_attr[a, (c + a) % ATTR_CARD, c % 2]
                else:
                    # Antithetic + shifted clutter signature outside valid causal prototype cluster
                    anti = -self.P_attr[a, (c * 3 + a) % ATTR_CARD, 0] + _sample_unit_rows(rng, (4,)) * 1.4
                    vec[sl] = anti / np.linalg.norm(anti).clip(min=1e-6) * 2.6
            self.P_clutter[c] = vec

        # Fixed orthogonal mixing matrices
        self.Q_mix = _random_orthogonal(rng, 28)   # [16 semantic | 12 nuisance] -> 28D
        self.P_edge = _sample_unit_rows(rng, (NUM_EDGE_TYPES, 6)) * 2.4
        self.P_edge[0] *= 0.85  # EDGE_NONE slightly lower energy than active typed relations
        self.Q_edge = _random_orthogonal(rng, 12)  # [6 edge sem | 6 spatial prox nuisance] -> 12D

    def _encode_attrs_semantic(
        self,
        nodes: np.ndarray,
        modes: np.ndarray,
    ) -> np.ndarray:
        """`nodes (M, 4)`, `modes (M,)` -> `(M, 16)` semantic vectors."""
        M = nodes.shape[0]
        sem = np.zeros((M, 16), dtype=np.float32)
        for a in range(NUM_ATTRS):
            sem[:, 4 * a : 4 * (a + 1)] = self.P_attr[a, nodes[:, a], modes]
        return sem

    def render_scene_pair(
        self,
        x: np.ndarray,
        y: np.ndarray,
        e: np.ndarray,
        m: np.ndarray,
        rng: np.random.Generator,
        n_clutter_range: tuple[int, int] = (4, 6),
        sigma_obj: float = 0.35,
        sigma_edge: float = 0.35,
        occ_node: float = 0.08,
        occ_edge: float = 0.08,
        occ_both: bool = False,
        spurious_edge_p: float = 0.10,
        gain_range: tuple[float, float] = (1.0, 1.0),
        bias_std: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Render a single transition pair `(x, y, e, m)` with clutter, drift, noise & occlusion."""
        true_idx = np.flatnonzero(m.astype(bool))
        n_true = len(true_idx)
        max_clutter = M_MAX_SLOTS - n_true
        lo_c = min(int(n_clutter_range[0]), max_clutter)
        hi_c = min(int(n_clutter_range[1]), max_clutter)
        n_clut = int(rng.integers(lo_c, hi_c + 1)) if hi_c >= lo_c else max_clutter
        M = n_true + n_clut

        perm_slots = rng.permutation(M)
        true_slots = perm_slots[:n_true]
        clut_slots = perm_slots[n_true:]

        gt_x_full = np.zeros((M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64)
        gt_y_full = np.zeros((M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64)
        gt_e_full = np.zeros((M_MAX_SLOTS, M_MAX_SLOTS), dtype=np.int64)
        gt_sal_mask = np.zeros((M_MAX_SLOTS,), dtype=bool)
        obs_mask = np.zeros((M_MAX_SLOTS,), dtype=bool)
        obs_mask[:M] = True

        # Place causal entities into shuffled raw slots
        gt_x_full[true_slots] = x[true_idx]
        gt_y_full[true_slots] = y[true_idx]
        gt_sal_mask[true_slots] = True
        true_e_sub = e[np.ix_(true_idx, true_idx)]
        gt_e_full[np.ix_(true_slots, true_slots)] = true_e_sub

        # Semantic 16D vectors for M active slots
        sem_x = np.zeros((M, 16), dtype=np.float32)
        sem_y = np.zeros((M, 16), dtype=np.float32)
        modes_true = rng.integers(0, 2, size=(n_true,))
        sem_x[true_slots] = self._encode_attrs_semantic(x[true_idx], modes_true)
        sem_y[true_slots] = self._encode_attrs_semantic(y[true_idx], modes_true)

        # Background clutter: random prototypes with high probability of spurious x->y drift
        if n_clut > 0:
            cid_x = rng.integers(0, 8, size=(n_clut,))
            drift_mask = rng.random((n_clut,)) < 0.65
            cid_y = np.where(drift_mask, rng.integers(0, 8, size=(n_clut,)), cid_x)
            sem_x[clut_slots] = self.P_clutter[cid_x]
            sem_y[clut_slots] = self.P_clutter[cid_y]

        # Pre-Q_mix occlusion / sensory corruption
        if occ_node > 0.0:
            if occ_both:
                # Physical signal attenuation / partial occlusion on support_y & support_x BEFORE Q_mix
                occ_y_mask = rng.random((n_true, NUM_ATTRS)) < occ_node
                for ii, sl_i in enumerate(true_slots):
                    for a in range(NUM_ATTRS):
                        if occ_y_mask[ii, a]:
                            if rng.random() < 0.65:
                                sem_y[sl_i, 4 * a : 4 * (a + 1)] = (
                                    0.18 * sem_y[sl_i, 4 * a : 4 * (a + 1)]
                                    + rng.standard_normal((4,)).astype(np.float32) * 0.35
                                )
                            else:
                                sem_x[sl_i, 4 * a : 4 * (a + 1)] = (
                                    0.18 * sem_x[sl_i, 4 * a : 4 * (a + 1)]
                                    + rng.standard_normal((4,)).astype(np.float32) * 0.35
                                )
            else:
                for ii, sl_i in enumerate(true_slots):
                    for a in range(NUM_ATTRS):
                        if rng.random() < occ_node:
                            if rng.random() < 0.5:
                                sem_x[sl_i, 4 * a : 4 * (a + 1)] *= 0.25
                            else:
                                sem_y[sl_i, 4 * a : 4 * (a + 1)] *= 0.25

        # 12D drifting nuisance attributes + 4D continuous position/velocity channels
        u_x = rng.standard_normal((M, 12)).astype(np.float32)
        u_y = (0.6 * u_x + 0.8 * rng.standard_normal((M, 12))).astype(np.float32)

        obs_x = np.zeros((M_MAX_SLOTS, D_OBJ), dtype=np.float32)
        obs_y = np.zeros((M_MAX_SLOTS, D_OBJ), dtype=np.float32)

        gain = float(rng.uniform(gain_range[0], gain_range[1]))
        bias_x = rng.standard_normal((1, D_OBJ)).astype(np.float32) * bias_std
        bias_y = bias_x + rng.standard_normal((1, D_OBJ)).astype(np.float32) * (0.25 * bias_std)

        mix_x = np.concatenate([sem_x, u_x], axis=-1) @ self.Q_mix
        mix_y = np.concatenate([sem_y, u_y], axis=-1) @ self.Q_mix
        pos_x = rng.standard_normal((M, 4)).astype(np.float32)
        pos_y = (0.75 * pos_x + 0.66 * rng.standard_normal((M, 4))).astype(np.float32)

        raw_x = gain * np.concatenate([mix_x, pos_x], axis=-1) + bias_x + rng.standard_normal((M, D_OBJ)).astype(np.float32) * sigma_obj
        raw_y = gain * np.concatenate([mix_y, pos_y], axis=-1) + bias_y + rng.standard_normal((M, D_OBJ)).astype(np.float32) * sigma_obj
        obs_x[:M] = raw_x
        obs_y[:M] = raw_y

        # Render pairwise relations (12D) across all M active slots
        # Clutter entities may emit spurious proximity edges so simple edge-degree heuristics fail!
        e_obs_x_id = np.zeros((M, M), dtype=np.int64)
        e_obs_y_id = np.zeros((M, M), dtype=np.int64)
        e_obs_x_id[:M, :M] = gt_e_full[:M, :M]
        e_obs_y_id[:M, :M] = gt_e_full[:M, :M]
        if spurious_edge_p > 0.0 and M > 1:
            is_clut = ~gt_sal_mask[:M]
            inv_clut_pair = is_clut[:, None] | is_clut[None, :]
            np.fill_diagonal(inv_clut_pair, False)
            sp_x = inv_clut_pair & (rng.random((M, M)) < spurious_edge_p)
            sp_y = inv_clut_pair & (rng.random((M, M)) < spurious_edge_p)
            e_obs_x_id = np.where(sp_x, rng.integers(1, NUM_EDGE_TYPES, size=(M, M)), e_obs_x_id)
            e_obs_y_id = np.where(sp_y, rng.integers(1, NUM_EDGE_TYPES, size=(M, M)), e_obs_y_id)

        e_sem_x = self.P_edge[e_obs_x_id]  # (M, M, 6)
        e_sem_y = self.P_edge[e_obs_y_id]
        if occ_edge > 0.0 and n_true > 1:
            true_pair = gt_sal_mask[:M, None] & gt_sal_mask[None, :M]
            np.fill_diagonal(true_pair, False)
            occ_ex = true_pair & (rng.random((M, M)) < occ_edge)
            occ_ey = true_pair & (rng.random((M, M)) < occ_edge)
            e_sem_x[occ_ex] *= 0.20
            e_sem_y[occ_ey] *= 0.20

        prox_x = rng.standard_normal((M, M, 6)).astype(np.float32)
        prox_y = (0.7 * prox_x + 0.7 * rng.standard_normal((M, M, 6))).astype(np.float32)
        rel_x = np.zeros((M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32)
        rel_y = np.zeros((M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32)
        rel_x[:M, :M] = (
            gain * (np.concatenate([e_sem_x, prox_x], axis=-1) @ self.Q_edge)
            + rng.standard_normal((M, M, D_REL)).astype(np.float32) * sigma_edge
        )
        rel_y[:M, :M] = (
            gain * (np.concatenate([e_sem_y, prox_y], axis=-1) @ self.Q_edge)
            + rng.standard_normal((M, M, D_REL)).astype(np.float32) * sigma_edge
        )
        for ii in range(M):
            rel_x[ii, ii] = 0.0
            rel_y[ii, ii] = 0.0

        return {
            "obs_x": obs_x,
            "obs_y": obs_y,
            "rel_x": rel_x,
            "rel_y": rel_y,
            "obs_mask": obs_mask,
            "gt_x_full": gt_x_full,
            "gt_y_full": gt_y_full,
            "gt_e_full": gt_e_full,
            "gt_sal_mask": gt_sal_mask,
        }

    def render_single_scene(
        self,
        x: np.ndarray,
        y: np.ndarray,
        e: np.ndarray,
        m: np.ndarray,
        rng: np.random.Generator,
        n_clutter_range: tuple[int, int] = (4, 6),
        sigma_obj: float = 0.35,
        sigma_edge: float = 0.35,
        occ_node: float = 0.05,
        occ_edge: float = 0.05,
        spurious_edge_p: float = 0.10,
        gain_range: tuple[float, float] = (1.0, 1.0),
        bias_std: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Render a query scene `(x, e, m)` with `gt_y_full` aligned to query's raw slot layout."""
        r = self.render_scene_pair(
            x, y, e, m, rng,
            n_clutter_range=n_clutter_range,
            sigma_obj=sigma_obj,
            sigma_edge=sigma_edge,
            occ_node=occ_node,
            occ_edge=occ_edge,
            occ_both=False,
            spurious_edge_p=spurious_edge_p,
            gain_range=gain_range,
            bias_std=bias_std,
        )
        return {
            "obs_x": r["obs_x"],
            "rel_x": r["rel_x"],
            "obs_mask": r["obs_mask"],
            "gt_x_full": r["gt_x_full"],
            "gt_y_full": r["gt_y_full"],
            "gt_e_full": r["gt_e_full"],
            "gt_sal_mask": r["gt_sal_mask"],
        }


def _sample_id_compound_spec(rng: np.random.Generator) -> CompoundRuleSpec:
    while True:
        c1, c2 = (int(c) for c in rng.choice(range(1, 17), size=2, replace=False))
        neg1 = 0
        neg2 = int(rng.integers(0, 2))
        op = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
        if op in (OP_OR, OP_XOR):
            neg2 = 0
        a_idx = int(rng.integers(0, NUM_ACTIONS))
        spec = CompoundRuleSpec(
            lits=(AtomLit(c1, neg1, REL_SELF), AtomLit(c2, neg2, REL_SELF)),
            ops=(op,),
            a_idx=a_idx,
        )
        if not is_comp_ood_spec(spec):
            return spec


def _sample_ood_compound_spec(rng: np.random.Generator) -> CompoundRuleSpec:
    while True:
        c1, c2 = (int(c) for c in rng.choice(range(1, 20), size=2, replace=False))
        neg2 = int(rng.integers(0, 2))
        op = int(rng.choice([OP_AND, OP_OR, OP_XOR]))
        if op in (OP_OR, OP_XOR):
            neg2 = 0
        a_idx = int(rng.integers(0, NUM_ACTIONS))
        spec = CompoundRuleSpec(
            lits=(AtomLit(c1, 0, REL_SELF), AtomLit(c2, neg2, REL_SELF)),
            ops=(op,),
            a_idx=a_idx,
        )
        if is_comp_ood_spec(spec):
            return spec


def _sample_rule_episode_clean(
    rng: np.random.Generator,
    apply_fn,
    k_boards: int,
    q_boards: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sx_l, sy_l, se_l, sm_l = [], [], [], []
    qx_l, qy_l, qe_l, qm_l = [], [], [], []
    tot = k_boards + q_boards
    for _t in range(400):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
        y = apply_fn(g.nodes, g.edges, g.node_mask)
        if np.any(y != g.nodes):
            if len(sx_l) < k_boards:
                sx_l.append(g.nodes); sy_l.append(y); se_l.append(g.edges); sm_l.append(g.node_mask)
            elif len(qx_l) < q_boards:
                qx_l.append(g.nodes); qy_l.append(y); qe_l.append(g.edges); qm_l.append(g.node_mask)
            if len(sx_l) == k_boards and len(qx_l) == q_boards:
                break
    # Pad rare fallback if edge condition very strict
    while len(sx_l) < k_boards or len(qx_l) < q_boards:
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.28, 0.48))
        y = apply_fn(g.nodes, g.edges, g.node_mask)
        if len(sx_l) < k_boards:
            sx_l.append(g.nodes); sy_l.append(y); se_l.append(g.edges); sm_l.append(g.node_mask)
        else:
            qx_l.append(g.nodes); qy_l.append(y); qe_l.append(g.edges); qm_l.append(g.node_mask)
    return (
        np.stack(sx_l), np.stack(sy_l), np.stack(se_l), np.stack(sm_l),
        np.stack(qx_l), np.stack(qy_l), np.stack(qe_l), np.stack(qm_l),
    )


def _render_episodes_from_clean(
    physics: SensorPhysics,
    rng: np.random.Generator,
    sx: np.ndarray,
    sy: np.ndarray,
    se: np.ndarray,
    sm: np.ndarray,
    qx: np.ndarray,
    qy: np.ndarray,
    qe: np.ndarray,
    qm: np.ndarray,
    sup_kw: dict,
    qry_kw: dict,
) -> dict[str, torch.Tensor]:
    B, K, _, _ = sx.shape
    Q = qx.shape[1]
    out: dict[str, list] = {
        "s_obs_x": np.zeros((B, K, M_MAX_SLOTS, D_OBJ), dtype=np.float32),
        "s_obs_y": np.zeros((B, K, M_MAX_SLOTS, D_OBJ), dtype=np.float32),
        "s_rel_x": np.zeros((B, K, M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32),
        "s_rel_y": np.zeros((B, K, M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32),
        "s_obs_mask": np.zeros((B, K, M_MAX_SLOTS), dtype=bool),
        "s_gt_x_full": np.zeros((B, K, M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64),
        "s_gt_y_full": np.zeros((B, K, M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64),
        "s_gt_e_full": np.zeros((B, K, M_MAX_SLOTS, M_MAX_SLOTS), dtype=np.int64),
        "s_gt_sal_mask": np.zeros((B, K, M_MAX_SLOTS), dtype=bool),
        "q_obs_x": np.zeros((B, Q, M_MAX_SLOTS, D_OBJ), dtype=np.float32),
        "q_rel_x": np.zeros((B, Q, M_MAX_SLOTS, M_MAX_SLOTS, D_REL), dtype=np.float32),
        "q_obs_mask": np.zeros((B, Q, M_MAX_SLOTS), dtype=bool),
        "q_gt_x_full": np.zeros((B, Q, M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64),
        "q_gt_y_full": np.zeros((B, Q, M_MAX_SLOTS, NUM_ATTRS), dtype=np.int64),
        "q_gt_e_full": np.zeros((B, Q, M_MAX_SLOTS, M_MAX_SLOTS), dtype=np.int64),
        "q_gt_sal_mask": np.zeros((B, Q, M_MAX_SLOTS), dtype=bool),
    }
    for b in range(B):
        for k in range(K):
            r = physics.render_scene_pair(sx[b, k], sy[b, k], se[b, k], sm[b, k], rng, **sup_kw)
            out["s_obs_x"][b, k] = r["obs_x"]
            out["s_obs_y"][b, k] = r["obs_y"]
            out["s_rel_x"][b, k] = r["rel_x"]
            out["s_rel_y"][b, k] = r["rel_y"]
            out["s_obs_mask"][b, k] = r["obs_mask"]
            out["s_gt_x_full"][b, k] = r["gt_x_full"]
            out["s_gt_y_full"][b, k] = r["gt_y_full"]
            out["s_gt_e_full"][b, k] = r["gt_e_full"]
            out["s_gt_sal_mask"][b, k] = r["gt_sal_mask"]
        for q in range(Q):
            r = physics.render_single_scene(qx[b, q], qy[b, q], qe[b, q], qm[b, q], rng, **qry_kw)
            out["q_obs_x"][b, q] = r["obs_x"]
            out["q_rel_x"][b, q] = r["rel_x"]
            out["q_obs_mask"][b, q] = r["obs_mask"]
            out["q_gt_x_full"][b, q] = r["gt_x_full"]
            out["q_gt_y_full"][b, q] = r["gt_y_full"]
            out["q_gt_e_full"][b, q] = r["gt_e_full"]
            out["q_gt_sal_mask"][b, q] = r["gt_sal_mask"]
    return {k: torch.from_numpy(v) for k, v in out.items()}


def generate_phase10_datasets(out_dir: str | Path = "data_graph/phase10", seed: int = 10100) -> None:
    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    physics = SensorPhysics(seed=10001)

    # 1) scene_train.pt (4000 clean transition pairs for fast on-the-fly rendering)
    tr_x = np.zeros((4000, MAX_ENTITIES, NUM_ATTRS), dtype=np.int64)
    tr_y = np.zeros((4000, MAX_ENTITIES, NUM_ATTRS), dtype=np.int64)
    tr_e = np.zeros((4000, MAX_ENTITIES, MAX_ENTITIES), dtype=np.int64)
    tr_m = np.zeros((4000, MAX_ENTITIES), dtype=bool)
    non_all_id = [r for r in ID_RULE_IDS if (r // NUM_ACTIONS) >= 1]
    for i in range(4000):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
        if i < 2800:
            rid = int(rng.choice(non_all_id))
            y = apply_known_rule(rid, g.nodes, g.edges, g.node_mask)
        else:
            spec = _sample_id_compound_spec(rng)
            y = apply_compound_rule(spec, g.nodes, g.edges, g.node_mask)
        tr_x[i], tr_y[i], tr_e[i], tr_m[i] = g.nodes, y, g.edges, g.node_mask
    torch.save(
        {
            "x": torch.from_numpy(tr_x),
            "y": torch.from_numpy(tr_y),
            "e": torch.from_numpy(tr_e),
            "m": torch.from_numpy(tr_m),
        },
        out_p / "scene_train.pt",
    )

    # 2) scene_val.pt (400 fixed noisy cluttered pairs)
    val_fields: dict[str, list[np.ndarray]] = {
        k: [] for k in ("obs_x", "obs_y", "rel_x", "rel_y", "obs_mask", "gt_x_full", "gt_y_full", "gt_e_full", "gt_sal_mask")
    }
    for i in range(400):
        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
        if i < 280:
            rid = int(rng.choice(non_all_id))
            y = apply_known_rule(rid, g.nodes, g.edges, g.node_mask)
        else:
            spec = _sample_id_compound_spec(rng)
            y = apply_compound_rule(spec, g.nodes, g.edges, g.node_mask)
        r = physics.render_scene_pair(g.nodes, y, g.edges, g.node_mask, rng)
        for k in val_fields:
            val_fields[k].append(r[k])
    torch.save({k: torch.from_numpy(np.stack(v)) for k, v in val_fields.items()}, out_p / "scene_val.pt")

    # 3) id_scene_test.pt (120 ep: 80 ID atomic + 40 ID compound, K=4, Q=4)
    id_sx, id_sy, id_se, id_sm = np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 8), dtype=np.int64), np.zeros((120, 4, 8), dtype=bool)
    id_qx, id_qy, id_qe, id_qm = np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 8), dtype=np.int64), np.zeros((120, 4, 8), dtype=bool)
    for b in range(120):
        if b < 80:
            rid = int(rng.choice(non_all_id))
            fn = lambda n, e, m, r_id=rid: apply_known_rule(r_id, n, e, m)
        else:
            sp = _sample_id_compound_spec(rng)
            fn = lambda n, e, m, sp_=sp: apply_compound_rule(sp_, n, e, m)
        ep = _sample_rule_episode_clean(rng, fn, 4, 4)
        id_sx[b], id_sy[b], id_se[b], id_sm[b], id_qx[b], id_qy[b], id_qe[b], id_qm[b] = ep
    id_ds = _render_episodes_from_clean(
        physics, rng, id_sx, id_sy, id_se, id_sm, id_qx, id_qy, id_qe, id_qm,
        sup_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.08, "occ_edge": 0.08, "spurious_edge_p": 0.10},
        qry_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.0, "occ_edge": 0.0, "spurious_edge_p": 0.10},
    )
    torch.save(id_ds, out_p / "id_scene_test.pt")

    # 4) ood_shift_clutter_test.pt (120 ep: 80 COMP_OOD atomic + 40 OOD compound, heavy shift + clutter 7..8)
    ood_atomic_nontriv = [r for r in COMP_OOD_RULE_IDS if (r // NUM_ACTIONS) >= 1]
    od_sx, od_sy, od_se, od_sm = np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 8), dtype=np.int64), np.zeros((120, 4, 8), dtype=bool)
    od_qx, od_qy, od_qe, od_qm = np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 4), dtype=np.int64), np.zeros((120, 4, 8, 8), dtype=np.int64), np.zeros((120, 4, 8), dtype=bool)
    for b in range(120):
        if b < 80:
            rid = int(rng.choice(ood_atomic_nontriv))
            fn = lambda n, e, m, r_id=rid: apply_known_rule(r_id, n, e, m)
        else:
            sp = _sample_ood_compound_spec(rng)
            fn = lambda n, e, m, sp_=sp: apply_compound_rule(sp_, n, e, m)
        ep = _sample_rule_episode_clean(rng, fn, 4, 4)
        od_sx[b], od_sy[b], od_se[b], od_sm[b], od_qx[b], od_qy[b], od_qe[b], od_qm[b] = ep
    ood_sup_kw = {
        "n_clutter_range": (7, 8), "sigma_obj": 0.42, "sigma_edge": 0.40, "occ_node": 0.10,
        "occ_edge": 0.10, "spurious_edge_p": 0.18, "gain_range": (0.85, 1.15), "bias_std": 0.20,
    }
    ood_qry_kw = {
        "n_clutter_range": (7, 8), "sigma_obj": 0.42, "sigma_edge": 0.40, "occ_node": 0.0,
        "occ_edge": 0.0, "spurious_edge_p": 0.18, "gain_range": (0.85, 1.15), "bias_std": 0.20,
    }
    ood_ds = _render_episodes_from_clean(physics, rng, od_sx, od_sy, od_se, od_sm, od_qx, od_qy, od_qe, od_qm, ood_sup_kw, ood_qry_kw)
    torch.save(ood_ds, out_p / "ood_shift_clutter_test.pt")

    # 5) heavy_occlusion_test.pt (100 ep, K=5, Q=4; strong ambiguous occlusion on support_x/y, unoccluded query)
    oc_sx, oc_sy, oc_se, oc_sm = np.zeros((100, 5, 8, 4), dtype=np.int64), np.zeros((100, 5, 8, 4), dtype=np.int64), np.zeros((100, 5, 8, 8), dtype=np.int64), np.zeros((100, 5, 8), dtype=bool)
    oc_qx, oc_qy, oc_qe, oc_qm = np.zeros((100, 4, 8, 4), dtype=np.int64), np.zeros((100, 4, 8, 4), dtype=np.int64), np.zeros((100, 4, 8, 8), dtype=np.int64), np.zeros((100, 4, 8), dtype=bool)
    for b in range(100):
        if b < 60:
            rid = int(rng.choice(non_all_id))
            fn = lambda n, e, m, r_id=rid: apply_known_rule(r_id, n, e, m)
        elif b < 80:
            rid = int(rng.choice(ood_atomic_nontriv))
            fn = lambda n, e, m, r_id=rid: apply_known_rule(r_id, n, e, m)
        else:
            sp = _sample_id_compound_spec(rng)
            fn = lambda n, e, m, sp_=sp: apply_compound_rule(sp_, n, e, m)
        ep = _sample_rule_episode_clean(rng, fn, 5, 4)
        oc_sx[b], oc_sy[b], oc_se[b], oc_sm[b], oc_qx[b], oc_qy[b], oc_qe[b], oc_qm[b] = ep
    occ_ds = _render_episodes_from_clean(
        physics, rng, oc_sx, oc_sy, oc_se, oc_sm, oc_qx, oc_qy, oc_qe, oc_qm,
        sup_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.42, "sigma_edge": 0.40, "occ_node": 0.22, "occ_edge": 0.10, "occ_both": True, "spurious_edge_p": 0.12},
        qry_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.0, "occ_edge": 0.0, "spurious_edge_p": 0.10},
    )
    torch.save(occ_ds, out_p / "heavy_occlusion_test.pt")

    # 6) raw_mem_test.pt (60 ep from Phase 9 id_mem_test.pt)
    p9_id = torch.load("data_graph/phase9/id_mem_test.pt", weights_only=True)
    rm_ds = _render_episodes_from_clean(
        physics, rng,
        p9_id["support_x"][:60].numpy(), p9_id["support_y"][:60].numpy(),
        p9_id["support_edges"][:60].numpy(), p9_id["support_mask"][:60].numpy(),
        p9_id["query_x"][:60].numpy(), p9_id["query_y"][:60].numpy(),
        p9_id["query_edges"][:60].numpy(), p9_id["query_mask"][:60].numpy(),
        sup_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.08, "occ_edge": 0.08},
        qry_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.0, "occ_edge": 0.0},
    )
    rm_ds["target_mem_idx"] = p9_id["target_mem_idx"][:60]
    torch.save(rm_ds, out_p / "raw_mem_test.pt")

    # 7) raw_chain_test.pt (90 ep from Phase 9 chain_assoc_test.pt)
    p9_ch = torch.load("data_graph/phase9/chain_assoc_test.pt", weights_only=True)
    rc_ds = _render_episodes_from_clean(
        physics, rng,
        p9_ch["support_x"][:90].numpy(), p9_ch["support_y"][:90].numpy(),
        p9_ch["support_edges"][:90].numpy(), p9_ch["support_mask"][:90].numpy(),
        p9_ch["query_x"][:90].numpy(), p9_ch["query_y"][:90].numpy(),
        p9_ch["query_edges"][:90].numpy(), p9_ch["query_mask"][:90].numpy(),
        sup_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.30, "sigma_edge": 0.30, "occ_node": 0.06, "occ_edge": 0.06},
        qry_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.30, "sigma_edge": 0.30, "occ_node": 0.0, "occ_edge": 0.0},
    )
    rc_ds["target_mem_idx"] = p9_ch["target_mem_idx"][:90]
    torch.save(rc_ds, out_p / "raw_chain_test.pt")

    # 8) raw_contra_test.pt (60 ep: 30 true rule-mix contradictions + 30 absent_distractor_test from Phase 9)
    ct_sx, ct_sy, ct_se, ct_sm = np.zeros((60, 4, 8, 4), dtype=np.int64), np.zeros((60, 4, 8, 4), dtype=np.int64), np.zeros((60, 4, 8, 8), dtype=np.int64), np.zeros((60, 4, 8), dtype=bool)
    ct_qx, ct_qy, ct_qe, ct_qm = np.zeros((60, 4, 8, 4), dtype=np.int64), np.zeros((60, 4, 8, 4), dtype=np.int64), np.zeros((60, 4, 8, 8), dtype=np.int64), np.zeros((60, 4, 8), dtype=bool)
    ct_type = np.zeros((60,), dtype=np.int64)  # 0=rule contradiction, 1=absent_mem
    for b in range(30):
        # Mix 2 conflicting atomic rules whose target attributes differ on support_x
        while True:
            r1 = int(rng.choice(non_all_id))
            r2 = int(rng.choice(non_all_id))
            if (r1 % NUM_ACTIONS) // 4 != (r2 % NUM_ACTIONS) // 4:
                sx_b, sy_b, se_b, sm_b = [], [], [], []
                ok = True
                for k in range(4):
                    r_k = r1 if k < 2 else r2
                    hit = False
                    for _ in range(30):
                        g = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
                        y = apply_known_rule(r_k, g.nodes, g.edges, g.node_mask)
                        if np.any(y != g.nodes):
                            sx_b.append(g.nodes); sy_b.append(y); se_b.append(g.edges); sm_b.append(g.node_mask)
                            hit = True
                            break
                    if not hit:
                        ok = False
                        break
                if ok:
                    arr_sx, arr_sy, arr_se, arr_sm = np.stack(sx_b), np.stack(sy_b), np.stack(se_b), np.stack(sm_b)
                    if len(find_consistent_single_rules(arr_sx, arr_sy, arr_se, arr_sm)) == 0:
                        ct_sx[b], ct_sy[b], ct_se[b], ct_sm[b] = arr_sx, arr_sy, arr_se, arr_sm
                        for q in range(4):
                            gq = sample_random_graph(rng, MIN_ENTITIES, MAX_ENTITIES, edge_prob_range=(0.24, 0.42))
                            ct_qx[b, q], ct_qy[b, q], ct_qe[b, q], ct_qm[b, q] = gq.nodes, gq.nodes, gq.edges, gq.node_mask
                        break
    p9_abs = torch.load("data_graph/phase9/absent_distractor_test.pt", weights_only=True)
    ct_sx[30:60] = p9_abs["support_x"][:30].numpy()
    ct_sy[30:60] = p9_abs["support_y"][:30].numpy()
    ct_se[30:60] = p9_abs["support_edges"][:30].numpy()
    ct_sm[30:60] = p9_abs["support_mask"][:30].numpy()
    ct_qx[30:60] = p9_abs["query_x"][:30].numpy()
    ct_qy[30:60] = p9_abs["query_y"][:30].numpy()
    ct_qe[30:60] = p9_abs["query_edges"][:30].numpy()
    ct_qm[30:60] = p9_abs["query_mask"][:30].numpy()
    ct_type[30:60] = 1
    rcnt = _render_episodes_from_clean(
        physics, rng, ct_sx, ct_sy, ct_se, ct_sm, ct_qx, ct_qy, ct_qe, ct_qm,
        sup_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.08, "occ_edge": 0.08},
        qry_kw={"n_clutter_range": (4, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.0, "occ_edge": 0.0},
    )
    rcnt["ep_type"] = torch.from_numpy(ct_type)
    torch.save(rcnt, out_p / "raw_contra_test.pt")

    # 9) beyond_v2_probe.pt (60 N_causal=10 ep + 60 continuous linear energy diffusion scenes)
    n10_sx = np.zeros((60, 4, 10, 4), dtype=np.int64)
    n10_sy = np.zeros((60, 4, 10, 4), dtype=np.int64)
    n10_se = np.zeros((60, 4, 10, 10), dtype=np.int64)
    n10_sm = np.ones((60, 4, 10), dtype=bool)
    n10_qx = np.zeros((60, 2, 10, 4), dtype=np.int64)
    n10_qy = np.zeros((60, 2, 10, 4), dtype=np.int64)
    n10_qe = np.zeros((60, 2, 10, 10), dtype=np.int64)
    n10_qm = np.ones((60, 2, 10), dtype=bool)
    for b in range(60):
        rid = int(rng.choice(non_all_id))
        for k in range(4):
            for _ in range(30):
                nodes = rng.integers(0, ATTR_CARD, size=(10, 4), dtype=np.int64)
                pres = rng.random((10, 10)) < 0.30
                np.fill_diagonal(pres, False)
                edges = np.where(pres, rng.integers(1, NUM_EDGE_TYPES, size=(10, 10)), 0)
                mask = np.ones((10,), dtype=bool)
                y = apply_known_rule(rid, nodes, edges, mask)
                if np.any(y != nodes):
                    n10_sx[b, k], n10_sy[b, k], n10_se[b, k] = nodes, y, edges
                    break
        for q in range(2):
            nodes = rng.integers(0, ATTR_CARD, size=(10, 4), dtype=np.int64)
            pres = rng.random((10, 10)) < 0.30
            np.fill_diagonal(pres, False)
            edges = np.where(pres, rng.integers(1, NUM_EDGE_TYPES, size=(10, 10)), 0)
            mask = np.ones((10,), dtype=bool)
            n10_qx[b, q], n10_qy[b, q], n10_qe[b, q] = nodes, apply_known_rule(rid, nodes, edges, mask), edges
    n10_ds = _render_episodes_from_clean(
        physics, rng, n10_sx, n10_sy, n10_se, n10_sm, n10_qx, n10_qy, n10_qe, n10_qm,
        sup_kw={"n_clutter_range": (6, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.08, "occ_edge": 0.08},
        qry_kw={"n_clutter_range": (6, 6), "sigma_obj": 0.35, "sigma_edge": 0.35, "occ_node": 0.0, "occ_edge": 0.0},
    )
    # Continuous energy diffusion E_y = 0.5*E_x + 0.5*mean_nbr(E_x) vs 4-level discretization
    cont_ex = rng.uniform(0.0, 3.0, size=(60, 8)).astype(np.float32)
    cont_ey = np.zeros_like(cont_ex)
    for b in range(60):
        pres = rng.random((8, 8)) < 0.35
        np.fill_diagonal(pres, False)
        for v in range(8):
            nbrs = np.flatnonzero(pres[:, v] | pres[v, :])
            mean_nbr = float(cont_ex[b, nbrs].mean()) if len(nbrs) > 0 else float(cont_ex[b, v])
            cont_ey[b, v] = 0.5 * float(cont_ex[b, v]) + 0.5 * mean_nbr
    n10_ds["cont_ex"] = torch.from_numpy(cont_ex)
    n10_ds["cont_ey"] = torch.from_numpy(cont_ey)
    torch.save(n10_ds, out_p / "beyond_v2_probe.pt")

    print(
        f"[perception_world] Generated data_graph/phase10 in {time.time() - t0:.2f}s | "
        f"train=4000, val=400, id=120, ood=120, occ=100, mem=60, chain=90, contra=60, v3_probe=60"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data_graph/phase10")
    p.add_argument("--seed", type=int, default=10100)
    args = p.parse_args()
    generate_phase10_datasets(args.out_dir, args.seed)
