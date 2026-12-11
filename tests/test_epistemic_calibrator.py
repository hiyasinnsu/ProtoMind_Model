"""Unit tests for Stage 4.5C EpistemicCalibrator v3, feature extraction, sign checks, and bootstrap CI gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from models.epistemic_calibrator import (
    CALIBRATOR_KIND_V3,
    UNKNOWN_FEATURE_NAMES_BASE,
    EpistemicCalibrator,
    apply_calibrator,
    extract_calibrator_feature_dict,
)
from models.protomind_core import (
    ACT_ASK_YN,
    STATE_ACCEPT,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ThoughtBox,
)
from scripts.train_epistemic_calibrator import (
    SW_OVERLAP_DOMAINS,
    _predict_row,
    compare_calibrator_modes,
    evaluate_unknown_structured_sign,
    parse_exclude_worlds,
)


def test_calibrator_v3_modes_and_strict_load(tmp_path: Path) -> None:
    tb_known = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_KNOWN,
        meta_class=0,
        confidence=0.91,
        raw_match_confidence=0.91,
    )
    tb_unk_cand = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_UNKNOWN,
        meta_class=2,
        confidence=0.0,
        raw_match_confidence=0.82,
        min_unrelated_prob=0.87,
        candidate_atom_count=2,
        unknown_kind="missing_condition",
    )
    tb_unk_empty_attempted = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_UNKNOWN,
        meta_class=2,
        confidence=0.0,
        raw_match_confidence=0.0,
        min_unrelated_prob=0.0,
        candidate_atom_count=0,
        atomic_match_attempted=True,
        unknown_kind="",
    )
    tb_unk_empty_unattempted = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_UNKNOWN,
        meta_class=2,
        confidence=0.0,
        raw_match_confidence=0.0,
        min_unrelated_prob=0.0,
        candidate_atom_count=0,
        atomic_match_attempted=False,
        unknown_kind="missing_condition",
    )
    tb_accept = ThoughtBox(
        speech_act=ACT_ASK_YN,
        epistemic_state=STATE_ACCEPT,
        meta_class=4,
        confidence=1.0,
    )

    fd_cand = extract_calibrator_feature_dict(tb_unk_cand)
    assert fd_cand["unk_x_structured"] == 1.0
    assert fd_cand["unk_x_raw_match"] == pytest.approx(0.82)
    fd_empty = extract_calibrator_feature_dict(tb_unk_empty_attempted)
    assert fd_empty["unk_x_structured"] == 0.0
    assert extract_calibrator_feature_dict(ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_CONTRADICTORY, meta_class=3, confidence=0.95))["is_conflict_or_revised"] == 1.0

    # 1. Zero-parameter unknown_min_unrel mode & P1-1 STATE_ACCEPT parity & P1-2 atomic_match_attempted
    cal_mu = EpistemicCalibrator(mode="unknown_min_unrel", feature_names=())
    assert apply_calibrator(cal_mu, tb_known) == pytest.approx(0.91)
    assert apply_calibrator(cal_mu, tb_unk_cand) == pytest.approx(0.87)
    assert apply_calibrator(cal_mu, tb_unk_empty_attempted) == pytest.approx(0.99)
    assert apply_calibrator(cal_mu, tb_unk_empty_unattempted) == pytest.approx(0.5)
    assert apply_calibrator(cal_mu, tb_accept) == pytest.approx(0.5)
    accept_row = {"epistemic_state": STATE_ACCEPT, "raw_conf": 1.0, "features": [0.0] * 8, "internal_ok": False}
    assert _predict_row(cal_mu, accept_row) == pytest.approx(0.5)
    p_mu = tmp_path / "cal_mu.json"
    cal_mu.save(p_mu)
    assert json.loads(p_mu.read_text(encoding="utf-8"))["kind"] == CALIBRATOR_KIND_V3
    loaded_mu = EpistemicCalibrator.load(p_mu)
    assert loaded_mu.mode == "unknown_min_unrel"
    assert loaded_mu.predict(tb_unk_cand) == pytest.approx(0.87)

    # 2. unknown_only mode leaves STATE_KNOWN/DERIVED/CONTRADICTORY unchanged
    cal_uo = EpistemicCalibrator(
        weights=[2.0, -0.5, 0.2, -0.3],
        bias=-0.2,
        mode="unknown_only",
        feature_names=UNKNOWN_FEATURE_NAMES_BASE,
    )
    assert cal_uo.predict(tb_known) == pytest.approx(0.91)
    assert cal_uo.predict(ThoughtBox(speech_act=ACT_ASK_YN, epistemic_state=STATE_DERIVED, meta_class=1, confidence=0.88)) == pytest.approx(0.88)
    assert 0.01 <= cal_uo.predict(tb_unk_cand) <= 0.99
    p_uo = tmp_path / "cal_uo.json"
    cal_uo.save(p_uo)
    assert EpistemicCalibrator.load(p_uo).predict(tb_unk_cand) == pytest.approx(cal_uo.predict(tb_unk_cand))

    # 3. Strict schema rejection
    bad_mode = tmp_path / "bad_mode.json"
    bad_mode.write_text(json.dumps({"kind": CALIBRATOR_KIND_V3, "mode": "bad", "feature_names": ["is_unknown"], "weights": [0.0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported v3"):
        EpistemicCalibrator.load(bad_mode)

    bad_feat = tmp_path / "bad_feat.json"
    bad_feat.write_text(json.dumps({"kind": CALIBRATOR_KIND_V3, "mode": "unknown_only", "feature_names": ["nonexistent"], "weights": [0.0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible v3"):
        EpistemicCalibrator.load(bad_feat)


def test_exclude_worlds_and_p03_structured_sign_check() -> None:
    excl = parse_exclude_worlds("SW_OVERLAP_DOMAINS,custom_w")
    assert SW_OVERLAP_DOMAINS.issubset(excl)
    assert "custom_w" in excl

    def _row(st: int, structured: bool, ok: bool) -> dict:
        return {
            "epistemic_state": st,
            "internal_ok": ok,
            "feature_dict": {
                "is_known_or_derived": 0.0,
                "is_unknown": 1.0,
                "is_conflict_or_revised": 0.0,
                "answered_match_prob": 0.0,
                "answered_is_direct": 0.0,
                "unk_x_min_unrel": 0.8,
                "unk_x_has_cand": 1.0,
                "unk_x_raw_match": 0.3,
                "unk_x_structured": 1.0 if structured else 0.0,
                "is_hearsay": 0.0,
            },
        }

    # Consistent positive direction across all 3 splits -> True
    diag_ok = evaluate_unknown_structured_sign({
        "sw_train_clean": [_row(STATE_UNKNOWN, True, True), _row(STATE_UNKNOWN, False, False)],
        "small_world_cal": [_row(STATE_UNKNOWN, True, True), _row(STATE_UNKNOWN, False, False)],
        "small_world_val": [_row(STATE_UNKNOWN, True, True), _row(STATE_UNKNOWN, False, False)],
    })
    assert diag_ok["sign_consistent"] is True
    assert diag_ok["include_unk_structured"] is True

    # Sign flips in small_world_val -> False (Reviewer P0-3 safeguard)
    diag_flip = evaluate_unknown_structured_sign({
        "sw_train_clean": [_row(STATE_UNKNOWN, True, True), _row(STATE_UNKNOWN, False, False)],
        "small_world_cal": [_row(STATE_UNKNOWN, True, True), _row(STATE_UNKNOWN, False, False)],
        "small_world_val": [_row(STATE_UNKNOWN, True, False), _row(STATE_UNKNOWN, False, True)],
    })
    assert diag_flip["sign_consistent"] is False
    assert diag_flip["include_unk_structured"] is False


def test_compare_calibrator_modes_three_way_bootstrap_gate() -> None:
    def _mk_rows(prefix: str, n_worlds: int) -> list[dict]:
        rows = []
        for wi in range(n_worlds):
            wid = f"{prefix}_{wi}"
            lg = "ja" if wi % 2 == 0 else "en"
            rows.append({
                "world_id": wid, "lang": lg, "epistemic_state": STATE_KNOWN, "raw_conf": 0.94,
                "raw_match_confidence": 0.94, "min_unrelated_prob": 0.0, "candidate_atom_count": 2,
                "atomic_match_attempted": True, "unknown_kind": "", "internal_ok": True,
                "feature_dict": {
                    "is_known_or_derived": 1.0, "is_unknown": 0.0, "is_conflict_or_revised": 0.0,
                    "answered_match_prob": 0.94, "answered_is_direct": 0.0,
                    "unk_x_min_unrel": 0.0, "unk_x_has_cand": 0.0, "unk_x_raw_match": 0.0,
                    "unk_x_structured": 0.0, "is_hearsay": 0.0,
                },
            })
            # UNKNOWN with min_unrel=0.92 & cand=2 -> ok=True; min_unrel=0.12 & cand=1 -> ok=False
            rows.append({
                "world_id": wid, "lang": lg, "epistemic_state": STATE_UNKNOWN, "raw_conf": 0.0,
                "raw_match_confidence": 0.15, "min_unrelated_prob": 0.92, "candidate_atom_count": 2,
                "atomic_match_attempted": True, "unknown_kind": "", "internal_ok": True,
                "feature_dict": {
                    "is_known_or_derived": 0.0, "is_unknown": 1.0, "is_conflict_or_revised": 0.0,
                    "answered_match_prob": 0.0, "answered_is_direct": 0.0,
                    "unk_x_min_unrel": 0.92, "unk_x_has_cand": 1.0, "unk_x_raw_match": 0.15,
                    "unk_x_structured": 0.0, "is_hearsay": 0.0,
                },
            })
            rows.append({
                "world_id": wid, "lang": lg, "epistemic_state": STATE_UNKNOWN, "raw_conf": 0.0,
                "raw_match_confidence": 0.85, "min_unrelated_prob": 0.12, "candidate_atom_count": 1,
                "atomic_match_attempted": True, "unknown_kind": "", "internal_ok": False,
                "feature_dict": {
                    "is_known_or_derived": 0.0, "is_unknown": 1.0, "is_conflict_or_revised": 0.0,
                    "answered_match_prob": 0.0, "answered_is_direct": 0.0,
                    "unk_x_min_unrel": 0.12, "unk_x_has_cand": 1.0, "unk_x_raw_match": 0.85,
                    "unk_x_structured": 0.0, "is_hearsay": 0.0,
                },
            })
        return rows

    cal_rows = _mk_rows("cal", 14)
    val_rows = _mk_rows("val", 6)
    selected, summary = compare_calibrator_modes(cal_rows, val_rows, l2_grid=(0.1, 1.0, 10.0), include_unk_structured=False)
    assert set(summary["candidates"]) == {"unknown_min_unrel", "unknown_only", "all_epistemic"}
    assert summary["selected_by_loo_unknown_cv"] in ("unknown_min_unrel", "unknown_only")
    assert summary["gate_passed"] is True
    assert selected is not None
    # Both unknown_min_unrel and unknown_only beat raw and cal_const strongly
    mu_rep = summary["candidates"]["unknown_min_unrel"]
    assert mu_rep["world_cluster_boot"]["vs_raw"]["ci95_brier_diff"][1] < 0.0
    assert mu_rep["world_cluster_boot"]["vs_cal_const"]["ci95_brier_diff"][1] < 0.0
    assert mu_rep["per_state_val"]["0"]["mean_conf"] == pytest.approx(0.94)
    assert set(mu_rep["by_lang_cal_val"]) == {"en", "ja"}
