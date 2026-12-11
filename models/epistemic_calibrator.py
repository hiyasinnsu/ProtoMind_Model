"""Structural epistemic confidence calibrator (v2 & v3 with unknown-only / min-unrelated modes)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from models.protomind_core import (
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_REVISED,
    STATE_UNKNOWN,
    ThoughtBox,
)

EPISTEMIC_CALIBRATOR_STATES: frozenset[int] = frozenset({
    STATE_KNOWN,
    STATE_DERIVED,
    STATE_UNKNOWN,
    STATE_CONTRADICTORY,
    STATE_REVISED,
})

CALIBRATOR_KIND = "epistemic_calibrator_logreg_v2"
CALIBRATOR_KIND_V3 = "epistemic_calibrator_logreg_v3"
VALID_MODES: tuple[str, ...] = ("all_epistemic", "unknown_only", "unknown_min_unrel")
STRUCTURED_UNKNOWN_KINDS: frozenset[str] = frozenset({"missing_condition", "subtype_inquiry"})

FEATURE_NAMES: tuple[str, ...] = (
    "is_known_or_derived",
    "is_unknown",
    "is_conflict_or_revised",
    "answered_match_prob",
    "answered_is_direct",
    "unk_x_min_unrel",
    "unk_x_has_cand",
    "is_hearsay",
)

ALL_FEATURE_NAMES: tuple[str, ...] = (
    "is_known_or_derived",
    "is_unknown",
    "is_conflict_or_revised",
    "answered_match_prob",
    "answered_is_direct",
    "unk_x_min_unrel",
    "unk_x_has_cand",
    "unk_x_raw_match",
    "unk_x_structured",
    "is_hearsay",
)

UNKNOWN_FEATURE_NAMES_BASE: tuple[str, ...] = (
    "unk_x_min_unrel",
    "unk_x_has_cand",
    "unk_x_raw_match",
    "is_hearsay",
)

V3_ALL_FEATURE_NAMES_BASE: tuple[str, ...] = (
    *FEATURE_NAMES,
    "unk_x_raw_match",
)


def extract_calibrator_feature_dict(tb: ThoughtBox) -> dict[str, float]:
    """Extract all structural ThoughtBox features by name."""
    st = int(tb.epistemic_state)
    is_kd = 1.0 if st in (STATE_KNOWN, STATE_DERIVED) else 0.0
    is_unk = 1.0 if st == STATE_UNKNOWN else 0.0
    is_cr = 1.0 if st in (STATE_CONTRADICTORY, STATE_REVISED) else 0.0
    raw_m = max(0.0, min(1.0, float(tb.raw_match_confidence)))
    answered_match_prob = (1.0 - is_unk) * raw_m
    answered_is_direct = (1.0 - is_unk) * (1.0 if raw_m <= 0.0 else 0.0)
    unk_min_unrel = is_unk * max(0.0, min(1.0, float(tb.min_unrelated_prob)))
    unk_has_cand = is_unk * (1.0 if int(tb.candidate_atom_count) > 0 else 0.0)
    unk_raw_match = is_unk * raw_m
    unk_structured = is_unk * (1.0 if str(tb.unknown_kind) in STRUCTURED_UNKNOWN_KINDS else 0.0)
    is_hearsay = 1.0 if str(tb.evidence_source_frame) == "hearsay_or_draft" else 0.0
    return {
        "is_known_or_derived": is_kd,
        "is_unknown": is_unk,
        "is_conflict_or_revised": is_cr,
        "answered_match_prob": answered_match_prob,
        "answered_is_direct": answered_is_direct,
        "unk_x_min_unrel": unk_min_unrel,
        "unk_x_has_cand": unk_has_cand,
        "unk_x_raw_match": unk_raw_match,
        "unk_x_structured": unk_structured,
        "is_hearsay": is_hearsay,
    }


def extract_calibrator_features(
    tb: ThoughtBox,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> list[float]:
    """Extract ordered ThoughtBox feature values matching `feature_names` (defaults to 8 v2 features)."""
    d = extract_calibrator_feature_dict(tb)
    return [float(d[name]) for name in feature_names]


def unknown_min_unrel_confidence(tb: ThoughtBox) -> float:
    """Zero-parameter abstention confidence for STATE_UNKNOWN.

    Uses min P(UNRELATED) across memory candidates; distinguishes true empty-memory checks
    (`atomic_match_attempted=True, candidate_atom_count=0` -> 0.99) from paths where the
    atomic matcher did not run (`atomic_match_attempted=False` -> neutral 0.5).
    """
    if int(tb.candidate_atom_count) > 0:
        return round(max(0.01, min(0.99, float(tb.min_unrelated_prob))), 6)
    if bool(getattr(tb, "atomic_match_attempted", False)):
        return 0.99
    return 0.5


def apply_calibrator(cal: EpistemicCalibrator | None, tb: ThoughtBox) -> float:
    """Shared runtime & offline helper mapping ThoughtBox -> calibrated confidence (handles STATE_ACCEPT=0.5)."""
    if cal is None:
        return float(tb.confidence)
    st = int(tb.epistemic_state)
    if st in EPISTEMIC_CALIBRATOR_STATES:
        return float(cal.predict(tb))
    if st == STATE_ACCEPT:
        return 0.5
    return float(tb.confidence)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _compute_auroc(probs: Sequence[float], labels: Sequence[int]) -> float | None:
    pos = [float(p) for p, y in zip(probs, labels) if y]
    neg = [float(p) for p, y in zip(probs, labels) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def _compute_ece_10bin(probs: Sequence[float], labels: Sequence[int]) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        pts = [(float(p), int(y)) for p, y in zip(probs, labels) if (lo <= float(p) < hi) or (b == 9 and float(p) == 1.0)]
        if not pts:
            continue
        acc = sum(y for _, y in pts) / len(pts)
        conf = sum(p for p, _ in pts) / len(pts)
        ece += (len(pts) / n) * abs(acc - conf)
    return round(ece, 4)


def evaluate_calibration(probs: Sequence[float], labels: Sequence[int | bool]) -> dict[str, Any]:
    y_i = [1 if bool(y) else 0 for y in labels]
    p_f = [max(0.0, min(1.0, float(p))) for p in probs]
    n = len(p_f)
    brier = round(sum((p - y) ** 2 for p, y in zip(p_f, y_i)) / n, 4) if n else None
    return {
        "n": n,
        "brier_score": brier,
        "ece_10bin": _compute_ece_10bin(p_f, y_i) if n else None,
        "auroc": _compute_auroc(p_f, y_i),
    }


def constant_baseline_metrics(labels: Sequence[int | bool]) -> dict[str, Any]:
    """Metrics for a constant-mean baseline predictor over binary correctness labels."""
    y_i = [1 if bool(y) else 0 for y in labels]
    mean_p = (sum(y_i) / len(y_i)) if y_i else 0.5
    probs = [mean_p] * len(y_i)
    res = evaluate_calibration(probs, y_i)
    res["constant_prob"] = round(mean_p, 4)
    return res


class EpistemicCalibrator:
    """Compact structural epistemic calibrator supporting v2/v3 logistic regression and unknown-only / min-unrel modes."""

    def __init__(
        self,
        weights: Sequence[float] | None = None,
        bias: float = 0.0,
        *,
        l2: float = 1.0,
        mode: str = "all_epistemic",
        feature_names: Sequence[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported calibrator mode {mode!r}; expected one of {VALID_MODES}")
        self.mode = str(mode)
        if feature_names is not None:
            fnames = tuple(str(x) for x in feature_names)
        elif self.mode == "unknown_min_unrel":
            fnames = ()
        else:
            fnames = FEATURE_NAMES
        unknown = [f for f in fnames if f not in ALL_FEATURE_NAMES]
        if unknown:
            raise ValueError(f"Unknown calibrator feature names: {unknown}")
        if self.mode != "unknown_min_unrel" and not fnames:
            raise ValueError(f"mode={self.mode!r} requires at least one feature")
        self.feature_names = fnames

        w = list(weights) if weights is not None else [0.0] * len(self.feature_names)
        if len(w) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} weights, got {len(w)}")
        self.weights = np.asarray(w, dtype=np.float64)
        self.bias = float(bias)
        self.l2 = float(l2)
        self.extra = dict(extra or {})

    def fit(
        self,
        features: Sequence[Sequence[float]],
        labels: Sequence[int | bool],
        *,
        l2: float | None = None,
        max_iter: int = 80,
        tol: float = 1e-8,
    ) -> EpistemicCalibrator:
        if self.mode == "unknown_min_unrel":
            return self
        X = np.asarray(features, dtype=np.float64)
        y = np.asarray([1.0 if bool(v) else 0.0 for v in labels], dtype=np.float64)
        expected_d = len(self.feature_names)
        if X.ndim != 2 or X.shape[1] != expected_d:
            raise ValueError(f"Expected shape (N, {expected_d}), got {X.shape}")
        if X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("Features and labels must have same non-zero length")

        reg = float(self.l2 if l2 is None else l2)
        self.l2 = reg
        n, d = X.shape
        Xa = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
        theta = np.zeros(d + 1, dtype=np.float64)
        reg_diag = np.diag([reg] * d + [1e-6])

        for _ in range(max_iter):
            p = _sigmoid(Xa @ theta)
            grad = Xa.T @ (p - y) + reg_diag @ theta
            w = np.clip(p * (1.0 - p), 1e-6, 0.25)
            H = (Xa.T * w) @ Xa + reg_diag
            step = np.linalg.solve(H, grad)
            theta -= step
            if float(np.max(np.abs(step))) < tol:
                break

        self.weights = theta[:d]
        self.bias = float(theta[d])
        return self

    def predict_features(self, feat: Sequence[float]) -> float:
        if len(feat) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {len(feat)}")
        x = np.asarray(feat, dtype=np.float64)
        z = float(np.dot(self.weights, x) + self.bias)
        zc = max(-30.0, min(30.0, z))
        p = 1.0 / (1.0 + math.exp(-zc))
        return round(max(0.01, min(0.99, p)), 6)

    def predict_batch(self, features: Sequence[Sequence[float]]) -> list[float]:
        X = np.asarray(features, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected shape (N, {len(self.feature_names)}), got {X.shape}")
        p = _sigmoid(X @ self.weights + self.bias)
        p = np.clip(p, 0.01, 0.99)
        return [round(float(v), 6) for v in p]

    def predict(self, tb: ThoughtBox) -> float:
        st = int(tb.epistemic_state)
        if self.mode == "unknown_min_unrel":
            if st != STATE_UNKNOWN:
                return float(tb.confidence)
            return unknown_min_unrel_confidence(tb)
        if self.mode == "unknown_only":
            if st != STATE_UNKNOWN:
                return float(tb.confidence)
            return self.predict_features(extract_calibrator_features(tb, self.feature_names))
        return self.predict_features(extract_calibrator_features(tb, self.feature_names))

    def to_dict(self) -> dict[str, Any]:
        is_pure_v2 = self.mode == "all_epistemic" and tuple(self.feature_names) == FEATURE_NAMES
        if is_pure_v2:
            return {
                "kind": CALIBRATOR_KIND,
                "feature_names": list(self.feature_names),
                "weights": [float(v) for v in self.weights],
                "bias": float(self.bias),
                "l2": float(self.l2),
                "extra": self.extra,
            }
        return {
            "kind": CALIBRATOR_KIND_V3,
            "mode": self.mode,
            "feature_names": list(self.feature_names),
            "weights": [float(v) for v in self.weights],
            "bias": float(self.bias),
            "l2": float(self.l2),
            "extra": self.extra,
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EpistemicCalibrator:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        kind = doc.get("kind")
        fnames = list(doc.get("feature_names", []))
        weights = list(doc.get("weights", []))
        if kind == CALIBRATOR_KIND:
            if fnames != list(FEATURE_NAMES) or len(weights) != len(FEATURE_NAMES):
                raise ValueError(
                    f"Incompatible v2 calibrator schema in {path}: feature_names={fnames!r}"
                )
            mode = "all_epistemic"
        elif kind == CALIBRATOR_KIND_V3:
            mode = str(doc.get("mode", ""))
            if mode not in VALID_MODES:
                raise ValueError(f"Unsupported v3 calibrator mode {mode!r} in {path}")
            if mode == "unknown_min_unrel":
                if fnames or weights:
                    raise ValueError(f"unknown_min_unrel must have empty feature_names and weights in {path}")
            else:
                if not fnames or any(f not in ALL_FEATURE_NAMES for f in fnames) or len(weights) != len(fnames):
                    raise ValueError(f"Incompatible v3 calibrator features/weights in {path}: {fnames!r}")
        else:
            raise ValueError(
                f"Incompatible calibrator schema in {path}: kind={kind!r} "
                f"(expected {CALIBRATOR_KIND!r} or {CALIBRATOR_KIND_V3!r})"
            )
        return cls(
            weights=weights,
            bias=float(doc.get("bias", 0.0)),
            l2=float(doc.get("l2", 1.0)),
            mode=mode,
            feature_names=fnames,
            extra=doc.get("extra"),
        )
