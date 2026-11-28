"""Unit tests, oracle equivalence checks, and shortcut audits for PROTO_MIND env."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.generator import (
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_SOLVABLE,
    generate_ambiguous_episode,
    generate_contradictory_episode,
    generate_rule_ood_episode,
    generate_solvable_episode,
    generate_split,
)
from env.grid_world import (
    NUM_COLORS,
    NUM_SHAPES,
    NUM_SIZES,
    count_objects,
    grid_diff_count,
    grid_equal,
    random_grid,
    validate_grid,
)
from env.rules import (
    ALL_RULES,
    COMP_OOD_PAIRS,
    COMP_OOD_RULES,
    ID_RULES,
    OOD_RULES,
    apply_rule,
    check_query_uniqueness,
    find_consistent_rules,
    find_consistent_rules_bruteforce,
    verify_split_coverage,
)


def _extract_surface_features(data: dict[str, torch.Tensor]) -> np.ndarray:
    """Extract rich surface statistics per episode to test for label shortcuts."""
    ex_x = data["examples_x"].numpy().astype(np.float32)  # (N, 3, 5, 5, 3)
    ex_y = data["examples_y"].numpy().astype(np.float32)  # (N, 3, 5, 5, 3)
    qx = data["query_x"].numpy().astype(np.float32)       # (N, 5, 5, 3)
    n = ex_x.shape[0]
    feats = []

    for i in range(n):
        row = []
        obj_counts = []
        diff_counts = []
        pos_changed_counts = []
        color_changed_counts = []
        shape_changed_counts = []
        size_changed_counts = []
        obj_deletions = []

        for k in range(3):
            x = ex_x[i, k]
            y = ex_y[i, k]
            x_occ = x[:, :, 0] > 0
            y_occ = y[:, :, 0] > 0
            obj_counts.append(float(x_occ.sum()))
            diff_counts.append(float(np.any(x != y, axis=-1).sum()))
            pos_changed_counts.append(float(np.any(x_occ != y_occ)))
            obj_deletions.append(float(x_occ.sum() - y_occ.sum()))

            same_occ = x_occ & y_occ
            color_changed_counts.append(float(((x[:, :, 0] != y[:, :, 0]) & same_occ).sum()))
            shape_changed_counts.append(float(((x[:, :, 1] != y[:, :, 1]) & same_occ).sum()))
            size_changed_counts.append(float(((x[:, :, 2] != y[:, :, 2]) & same_occ).sum()))

        for arr in (obj_counts, diff_counts, pos_changed_counts, obj_deletions,
                    color_changed_counts, shape_changed_counts, size_changed_counts):
            row.extend([float(np.mean(arr)), float(np.std(arr)), float(np.min(arr)), float(np.max(arr))])

        # Query statistics
        q_occ = qx[i, :, :, 0] > 0
        row.append(float(q_occ.sum()))
        # Attribute histograms across examples_x and query_x
        all_c = ex_x[i, :, :, :, 0][ex_x[i, :, :, :, 0] > 0]
        all_s = ex_x[i, :, :, :, 1][ex_x[i, :, :, :, 0] > 0]
        all_z = ex_x[i, :, :, :, 2][ex_x[i, :, :, :, 0] > 0]
        c_hist = np.bincount(all_c.astype(np.int64), minlength=NUM_COLORS + 1)[1:]
        s_hist = np.bincount(all_s.astype(np.int64), minlength=NUM_SHAPES + 1)[1:]
        z_hist = np.bincount(all_z.astype(np.int64), minlength=NUM_SIZES + 1)[1:]
        row.extend((c_hist / max(1, c_hist.sum())).tolist())
        row.extend((s_hist / max(1, s_hist.sum())).tolist())
        row.extend((z_hist / max(1, z_hist.sum())).tolist())
        feats.append(row)

    return np.asarray(feats, dtype=np.float32)


def _cv_linear_accuracy(X: np.ndarray, y: np.ndarray, folds: int = 5) -> float:
    """Train multinomial logistic regression with L2 via PyTorch and return CV accuracy."""
    n = len(y)
    idx = np.arange(n)
    fold_size = n // folds
    correct = 0
    total = 0

    for f in range(folds):
        val_start = f * fold_size
        val_end = (f + 1) * fold_size if f < folds - 1 else n
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_start:val_end] = True
        tr_mask = ~val_mask

        mu = X[tr_mask].mean(axis=0, keepdims=True)
        sd = X[tr_mask].std(axis=0, keepdims=True) + 1e-6
        X_tr = torch.from_numpy((X[tr_mask] - mu) / sd)
        y_tr = torch.from_numpy(y[tr_mask]).long()
        X_va = torch.from_numpy((X[val_mask] - mu) / sd)
        y_va = torch.from_numpy(y[val_mask]).long()

        torch.manual_seed(1234 + f)
        clf = torch.nn.Linear(X.shape[1], 3)
        opt = torch.optim.LBFGS(clf.parameters(), lr=0.5, max_iter=60)

        def closure():
            opt.zero_grad()
            logits = clf(X_tr)
            loss = torch.nn.functional.cross_entropy(logits, y_tr) + 1e-3 * (clf.weight.square().sum())
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            preds = clf(X_va).argmax(dim=-1)
            correct += int((preds == y_va).sum().item())
            total += int(y_va.numel())
    return correct / total


class TestEnv(unittest.TestCase):
    def test_rules_valid_grids_and_coverage(self) -> None:
        rng = np.random.default_rng(77)
        for _ in range(10):
            g = random_grid(rng, 3, 6)
            self.assertTrue(validate_grid(g))
            for r in ALL_RULES:
                out = apply_rule(g, r)
                self.assertTrue(validate_grid(out), f"Invalid grid produced by {r}")
            for ood_r in OOD_RULES:
                out = apply_rule(g, ood_r)
                self.assertTrue(validate_grid(out), f"Invalid grid produced by {ood_r}")

        cov = verify_split_coverage()
        self.assertEqual(cov["total_rules"], len(ALL_RULES))
        self.assertEqual(cov["id_rules"] + cov["comp_ood_rules"], len(ALL_RULES))
        self.assertEqual(len(set(ID_RULES) & set(COMP_OOD_RULES)), 0)
        for cf in ("all", "color", "shape", "size", "spatial", "global"):
            self.assertGreaterEqual(cov["id_cond_families"].get(cf, 0), 10)
        for af in ("move", "slide", "recolor", "reshape", "resize", "delete", "mirror"):
            self.assertGreaterEqual(cov["id_action_families"].get(af, 0), 10)

    def test_fast_oracle_matches_bruteforce(self) -> None:
        rng = np.random.default_rng(999)
        for _ in range(40):
            r = ALL_RULES[int(rng.integers(0, len(ALL_RULES)))]
            exs = []
            for _ in range(3):
                gx = random_grid(rng, 3, 6)
                exs.append((gx, apply_rule(gx, r)))
            fast = find_consistent_rules(exs, ALL_RULES)
            brute = find_consistent_rules_bruteforce(exs, ALL_RULES)
            self.assertEqual(fast, brute)

        # Also check random mismatched pairs
        for _ in range(20):
            exs = [(random_grid(rng, 3, 6), random_grid(rng, 3, 6)) for _ in range(3)]
            self.assertEqual(
                find_consistent_rules(exs, ALL_RULES),
                find_consistent_rules_bruteforce(exs, ALL_RULES),
            )

    def test_determinism(self) -> None:
        d1 = generate_split(seed=101, n_episodes=30, split="id")
        d2 = generate_split(seed=101, n_episodes=30, split="id")
        for k in d1:
            self.assertTrue(torch.equal(d1[k], d2[k]), f"Mismatch on key {k}")

    def test_oracle_guarantees_across_splits(self) -> None:
        for split_name in ("id", "comp_ood"):
            data = generate_split(seed=202 if split_name == "id" else 303, n_episodes=90, split=split_name)
            n = data["meta_label"].numel()
            for i in range(n):
                exs = [
                    (data["examples_x"][i, k].numpy(), data["examples_y"][i, k].numpy())
                    for k in range(3)
                ]
                qx = data["query_x"][i].numpy()
                qy = data["query_y"][i].numpy()
                alt_qy = data["alt_query_y"][i].numpy()
                lbl = int(data["meta_label"][i].item())

                for x, y in exs:
                    self.assertTrue(validate_grid(x))
                    self.assertTrue(validate_grid(y))
                    self.assertFalse(grid_equal(x, y))
                self.assertTrue(validate_grid(qx))

                consistent = find_consistent_rules(exs, ALL_RULES)
                if lbl == META_SOLVABLE:
                    is_unique, outs = check_query_uniqueness(consistent, qx)
                    self.assertTrue(is_unique)
                    self.assertTrue(grid_equal(outs[0], qy))
                    self.assertEqual(int(data["best_cand_idx"][i].item()), -1)
                    if split_name == "comp_ood":
                        # Every consistent rule on COMP_OOD solvable must belong to COMP_OOD_RULES or agree identically
                        # Specifically verify at least one consistent rule is in COMP_OOD_RULES
                        self.assertTrue(any((r.cond_family, r.action_family) in COMP_OOD_PAIRS for r in consistent))
                elif lbl == META_AMBIGUOUS:
                    is_unique, outs = check_query_uniqueness(consistent, qx)
                    self.assertFalse(is_unique)
                    self.assertGreaterEqual(len(outs), 2)
                    self.assertFalse(grid_equal(qy, alt_qy))
                    best_idx = int(data["best_cand_idx"][i].item())
                    self.assertIn(best_idx, (0, 1, 2, 3))
                    for c_idx in range(4):
                        cx = data["cand_x"][i, c_idx].numpy()
                        cy = data["cand_y"][i, c_idx].numpy()
                        after = find_consistent_rules(exs + [(cx, cy)], ALL_RULES)
                        u_after, outs_after = check_query_uniqueness(after, qx)
                        if c_idx == best_idx:
                            self.assertTrue(u_after, "Best candidate failed to resolve ambiguity")
                            self.assertTrue(grid_equal(outs_after[0], qy))
                        else:
                            self.assertFalse(u_after, "Distractor candidate unexpectedly resolved ambiguity")
                elif lbl == META_CONTRADICTORY:
                    self.assertEqual(len(consistent), 0)
                    self.assertEqual(int(data["best_cand_idx"][i].item()), -1)

        # Rule-OOD guarantee
        ood_data = generate_split(seed=404, n_episodes=40, split="rule_ood")
        for i in range(40):
            exs = [(ood_data["examples_x"][i, k].numpy(), ood_data["examples_y"][i, k].numpy()) for k in range(3)]
            self.assertEqual(len(find_consistent_rules(exs, ALL_RULES)), 0)

    def test_shortcut_audit_and_speed(self) -> None:
        t0 = time.perf_counter()
        data = generate_split(seed=555, n_episodes=600, split="id")
        elapsed = time.perf_counter() - t0
        # 600 episodes should take well under 15s (implies 22.5k < 180s)
        per_1k = elapsed / 0.6
        print(f"\n[Speed Benchmark] 600 episodes took {elapsed:.2f}s ({per_1k:.2f}s per 1000 episodes; est 22.5k = {per_1k * 22.5:.1f}s)")
        self.assertLess(per_1k * 22.5, 180.0, f"Generation too slow: est {per_1k * 22.5:.1f}s >= 180s")

        X = _extract_surface_features(data)
        y = data["meta_label"].numpy()
        cv_acc = _cv_linear_accuracy(X, y, folds=5)
        print(f"[Shortcut Audit] 5-fold linear CV accuracy on surface stats: {cv_acc:.4f} (threshold < 0.55)")
        self.assertLess(cv_acc, 0.55, f"Surface statistical shortcut detected: CV acc={cv_acc:.4f}")


if __name__ == "__main__":
    unittest.main()
