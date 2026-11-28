"""Unit tests for evaluation metrics (Mann-Whitney U AUROC and macro-F1)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import compute_auroc, compute_meta_metrics


class TestEvalMetrics(unittest.TestCase):
    def test_auroc_exact(self) -> None:
        self.assertAlmostEqual(compute_auroc([0.1, 0.2], [0.8, 0.9]), 1.0)
        self.assertAlmostEqual(compute_auroc([0.8, 0.9], [0.1, 0.2]), 0.0)
        # Tie handling
        self.assertAlmostEqual(compute_auroc([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(compute_auroc([0.1, 0.5], [0.5, 0.9]), 0.875)

    def test_meta_metrics(self) -> None:
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 0, 2, 0])
        m = compute_meta_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["meta_acc"], 0.5)
        self.assertAlmostEqual(m["dangerous_overconfidence_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
