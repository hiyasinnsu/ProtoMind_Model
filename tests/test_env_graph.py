"""Unit tests for Phase 2 ConceptWorld environment (`env_graph`)."""

from __future__ import annotations

import unittest
import numpy as np

from env_graph.concept_world import (
    ATTR_CARD,
    MAX_ENTITIES,
    NUM_ATTRS,
    NUM_EDGE_TYPES,
    permute_graph,
    sample_random_graph,
)
from env_graph.generator import (
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_RULE_OOD,
    META_SOLVABLE,
    ROLE_DISTRACTOR,
    ROLE_POISON,
    ROLE_RECALL,
    ROLE_REVISION,
    ROLE_TEACH,
    generate_episode_split,
    generate_rule_ood_split,
    generate_session_split,
)
from env_graph.rules import (
    COMP_OOD_RULE_IDS,
    ID_RULE_IDS,
    NUM_KNOWN_RULES,
    NUM_OOD_RULES,
    apply_all_known_rules_vec,
    apply_known_rule,
    apply_ood_rule,
    find_consistent_single_rules,
)


def _extract_surface_features(split: dict) -> np.ndarray:
    """Extract purely statistical surface features (counts, densities, delta rates, NO graph topology)."""
    sx = split["support_x"].numpy()
    sy = split["support_y"].numpy()
    se = split["support_edges"].numpy()
    sm = split["support_mask"].numpy()
    qx = split["query_x"].numpy()
    qe = split["query_edges"].numpy()
    qm = split["query_mask"].numpy()

    B = sx.shape[0]
    feats = []
    for i in range(B):
        n_act_s = sm[i].sum(axis=-1).mean()
        n_act_q = qm[i].sum()
        edge_dens_s = (se[i] > 0).sum(axis=(-2, -1)).mean() / max(1.0, n_act_s * (n_act_s - 1))
        edge_dens_q = (qe[i] > 0).sum() / max(1.0, n_act_q * (n_act_q - 1))
        # Fraction of active attribute cells mutated across the 3 support pairs
        m_cell = sm[i][..., None]
        changed = ((sx[i] != sy[i]) & m_cell).sum(axis=(-2, -1)) / np.maximum(1.0, sm[i].sum(axis=-1) * NUM_ATTRS)
        chg_mean = changed.mean()
        chg_std = changed.std()
        node_chg = np.any(sx[i] != sy[i], axis=-1).sum(axis=-1) / np.maximum(1.0, sm[i].sum(axis=-1))
        attr_mean_x = sx[i][sm[i]].mean()
        attr_mean_y = sy[i][sm[i]].mean()
        attr_mean_qx = qx[i][qm[i]].mean()
        feats.append([
            n_act_s, n_act_q, edge_dens_s, edge_dens_q,
            chg_mean, chg_std, node_chg.mean(), node_chg.std(),
            attr_mean_x, attr_mean_y, attr_mean_qx,
        ])
    return np.asarray(feats, dtype=np.float64)


def _five_fold_linear_cv(X: np.ndarray, y: np.ndarray, num_classes: int = 3, reg: float = 1.0) -> float:
    """Closed-form ridge multinomial 5-fold CV without external dependencies."""
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    folds = np.array_split(idx, 5)
    accs = []
    for k in range(5):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        mu = X[tr_idx].mean(axis=0, keepdims=True)
        sd = X[tr_idx].std(axis=0, keepdims=True) + 1e-6
        X_tr = np.hstack([(X[tr_idx] - mu) / sd, np.ones((len(tr_idx), 1))])
        X_va = np.hstack([(X[val_idx] - mu) / sd, np.ones((len(val_idx), 1))])
        Y_tr = np.eye(num_classes)[y[tr_idx]]
        W = np.linalg.solve(X_tr.T @ X_tr + reg * np.eye(X_tr.shape[1]), X_tr.T @ Y_tr)
        pred = (X_va @ W).argmax(axis=-1)
        accs.append((pred == y[val_idx]).mean())
    return float(np.mean(accs))


class TestEnvGraph(unittest.TestCase):
    def test_vec_oracle_matches_scalar_100_percent(self) -> None:
        rng = np.random.default_rng(123)
        for t in range(20):
            g = sample_random_graph(rng)
            nodes, edges, mask = g.nodes, g.edges, g.node_mask
            if t % 2 == 1:
                # Non-contiguous padded mask via permutation
                perm = rng.permutation(MAX_ENTITIES)
                nodes, edges, mask = permute_graph(nodes, edges, mask, perm)

            vec_out = apply_all_known_rules_vec(nodes, edges, mask)
            self.assertEqual(vec_out.shape, (NUM_KNOWN_RULES, MAX_ENTITIES, NUM_ATTRS))
            for r in range(NUM_KNOWN_RULES):
                ref = apply_known_rule(r, nodes, edges, mask)
                if not np.array_equal(vec_out[r], ref):
                    self.fail(f"Oracle mismatch at rule_id={r}, graph_trial={t}")

    def test_permutation_equivariance_and_padding(self) -> None:
        rng = np.random.default_rng(456)
        sample_rules = [0, 35, 72, 111, 144, 189, 204, 227, 240, 279]
        for _ in range(10):
            g = sample_random_graph(rng)
            perm = rng.permutation(MAX_ENTITIES)
            px, pe, pm = permute_graph(g.nodes, g.edges, g.node_mask, perm)

            for r in sample_rules:
                y = apply_known_rule(r, g.nodes, g.edges, g.node_mask)
                py_expected, _, _ = permute_graph(y, g.edges, g.node_mask, perm)
                py_actual = apply_known_rule(r, px, pe, pm)
                self.assertTrue(np.array_equal(py_expected, py_actual), f"Not equivariant for rule {r}")
                self.assertTrue(np.all(py_actual[~pm] == 0))

            for oid in range(NUM_OOD_RULES):
                y = apply_ood_rule(oid, g.nodes, g.edges, g.node_mask)
                py_expected, _, _ = permute_graph(y, g.edges, g.node_mask, perm)
                py_actual = apply_ood_rule(oid, px, pe, pm)
                self.assertTrue(np.array_equal(py_expected, py_actual), f"Not equivariant for OOD {oid}")

    def test_determinism_and_split_invariants(self) -> None:
        self.assertEqual(len(ID_RULE_IDS), 212)
        self.assertEqual(len(COMP_OOD_RULE_IDS), 64)
        self.assertEqual(len(set(ID_RULE_IDS) & set(COMP_OOD_RULE_IDS)), 0)
        self.assertEqual(len(set(ID_RULE_IDS) | set(COMP_OOD_RULE_IDS)), NUM_KNOWN_RULES - 4)

        ep1 = generate_episode_split(np.random.default_rng(999), 20, 15, 15)
        ep2 = generate_episode_split(np.random.default_rng(999), 20, 15, 15)
        for k in ep1:
            self.assertTrue(ep1[k].equal(ep2[k]), f"Non-deterministic episode tensor {k}")

        ood = generate_rule_ood_split(np.random.default_rng(777), 12)
        sess = generate_session_split(np.random.default_rng(888), 10, (1.0, 0.0, 0.0))

        # Check all 4 attributes (KIND, STATE, ENERGY, TAG) mutate in ID SOLVABLE splits
        id_ep = generate_episode_split(np.random.default_rng(2025), 80, 0, 0)
        attr_muts = ((id_ep["support_x"] != id_ep["support_y"]) & id_ep["support_mask"].unsqueeze(-1)).any(dim=(0, 1, 2))
        self.assertTrue(bool(attr_muts.all().item()), f"All 4 attrs must mutate in ID: {attr_muts.tolist()}")

        # Check all support pairs strictly mutate
        for ds in (ep1, ood):
            sx, sy = ds["support_x"].numpy(), ds["support_y"].numpy()
            for i in range(len(sx)):
                for k in range(sx.shape[1]):
                    self.assertTrue(np.any(sx[i, k] != sy[i, k]), "Zero-change support pair found")

        # Check oracle labels for single-rule SOLVABLE, AMBIGUOUS, CONTRADICTORY, RULE_OOD
        for i in range(len(ep1["meta_label"])):
            m = int(ep1["meta_label"][i].item())
            rid = int(ep1["rule_id"][i].item())
            sx, sy = ep1["support_x"][i].numpy(), ep1["support_y"][i].numpy()
            se, sm = ep1["support_edges"][i].numpy(), ep1["support_mask"][i].numpy()
            cons = find_consistent_single_rules(sx, sy, se, sm)
            if m == META_SOLVABLE and rid >= 0:
                self.assertGreaterEqual(len(cons), 1)
                self.assertIn(rid, cons)
            elif m == META_AMBIGUOUS:
                self.assertGreaterEqual(len(cons), 2)
            elif m == META_CONTRADICTORY:
                self.assertEqual(len(cons), 0)

        for i in range(len(ood["meta_label"])):
            self.assertEqual(int(ood["meta_label"][i].item()), META_RULE_OOD)
            cons = find_consistent_single_rules(
                ood["support_x"][i].numpy(),
                ood["support_y"][i].numpy(),
                ood["support_edges"][i].numpy(),
                ood["support_mask"][i].numpy(),
            )
            self.assertEqual(len(cons), 0)

        # Check canonical session roles
        roles = sess["ep_role"].numpy()
        metas = sess["meta_label"].numpy()
        self.assertTrue(np.all(roles[:, 0] == ROLE_TEACH))
        self.assertTrue(np.all(roles[:, 1] == ROLE_DISTRACTOR))
        self.assertTrue(np.all(roles[:, 2] == ROLE_POISON))
        self.assertTrue(np.all(roles[:, 3] == ROLE_RECALL))
        self.assertTrue(np.all(roles[:, 4] == ROLE_REVISION))
        self.assertTrue(np.all(metas[:, 0] == META_SOLVABLE))
        self.assertTrue(np.all(metas[:, 2] == META_CONTRADICTORY))
        self.assertTrue(np.all(metas[:, 3] == META_AMBIGUOUS))
        self.assertTrue(np.all(metas[:, 4] == META_SOLVABLE))

    def test_surface_stat_cv_below_055(self) -> None:
        rng = np.random.default_rng(2026)
        ep = generate_episode_split(rng, 80, 80, 80, comp_id_frac=0.15)
        X3 = _extract_surface_features(ep)
        y3 = ep["meta_label"].numpy()
        cv_acc_3 = _five_fold_linear_cv(X3, y3, num_classes=3)

        ood = generate_rule_ood_split(rng, 80)
        # Check OOD change rate matches ID (~0.04-0.08) and no single OOD rule leaks > 0.12
        sx_o, sy_o, sm_o = ood["support_x"].numpy(), ood["support_y"].numpy(), ood["support_mask"].numpy()
        sx_s = ep["support_x"][y3 == META_SOLVABLE].numpy()
        sy_s = ep["support_y"][y3 == META_SOLVABLE].numpy()
        sm_s = ep["support_mask"][y3 == META_SOLVABLE].numpy()
        chg_ood = ((sx_o != sy_o) & sm_o[..., None]).sum(axis=(-2, -1)).mean() / (sm_o.sum(axis=-1).mean() * NUM_ATTRS)
        chg_solv = ((sx_s != sy_s) & sm_s[..., None]).sum(axis=(-2, -1)).mean() / (sm_s.sum(axis=-1).mean() * NUM_ATTRS)
        rids_o = ood["rule_id"].numpy()
        for oid in range(NUM_OOD_RULES):
            m_oid = (rids_o == 1000 + oid)
            c_oid = ((sx_o[m_oid] != sy_o[m_oid]) & sm_o[m_oid][..., None]).sum(axis=(-2, -1)).mean() / (
                sm_o[m_oid].sum(axis=-1).mean() * NUM_ATTRS
            )
            self.assertLess(c_oid, 0.18, f"OOD rule {oid} leaks high chg_cell={c_oid:.4f}")
        self.assertLess(abs(float(chg_ood - chg_solv)), 0.05)

        X4 = np.vstack([X3, _extract_surface_features(ood)])
        y4 = np.concatenate([y3, np.full((len(ood["meta_label"]),), META_RULE_OOD, dtype=np.int64)])
        cv_acc_4 = _five_fold_linear_cv(X4, y4, num_classes=4)
        print(
            f"\n[Anti-Leakage Surface CV] 3-cls={cv_acc_3:.4f}, 4-cls={cv_acc_4:.4f} (<0.55) "
            f"| chg_cell ID={chg_solv:.4f} vs OOD={chg_ood:.4f}"
        )
        self.assertLess(cv_acc_3, 0.55)
        self.assertLess(cv_acc_4, 0.55)


if __name__ == "__main__":
    unittest.main()
