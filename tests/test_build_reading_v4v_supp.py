"""Unit tests for deterministic ReadingExtractor v4v supplement builder (zero LLM, zero leaks)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.reading_extractor import PREV_SUBJ, ReadingInput, linearize_v4  # noqa: E402
from models.unified_agent import MinimalSubstitutionTokenizer  # noqa: E402
from scripts import build_reading_v4v_supp as bv  # noqa: E402
from scripts.build_reading_v4s_supp import load_unsealed_eval_refs_v4s  # noqa: E402
from scripts.build_reading_v4u_supp import TOKENIZER_PATH, _has_self_contradiction, is_dev  # noqa: E402


@pytest.fixture(scope="module")
def built_v4v(tmp_path_factory: pytest.TempPathFactory):
    d = tmp_path_factory.mktemp("v4v")
    out = d / "v4v_supp.jsonl"
    aud = d / "audit.json"
    audit = bv.build_v4v_supp(seed=20261260, out_path=out, audit_path=aud)
    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows, audit


def test_quotas_and_zero_overlap(built_v4v) -> None:
    rows, audit = built_v4v
    assert audit["passages_total"] == 320
    assert audit["train_dev_entity_overlap"] == 0
    mc = Counter((r["module"], r["lang"]) for r in rows)
    for mod, q in bv.MODULE_QUOTAS.items():
        for lg in ("ja", "en"):
            assert mc[(mod, lg)] == q
    assert all(is_dev(r["passage_id"]) == (audit["split_passages"]["dev"] > 0 and is_dev(r["passage_id"])) for r in rows)
    assert audit["split_passages"]["dev"] >= 24 and audit["split_passages"]["train"] >= 280


def test_v1_subtype_keeps_q_subject_off_parent_and_contrastive_distinct(built_v4v) -> None:
    rows, _ = built_v4v
    v1_rows = [r for r in rows if r["module"] == "V1"]
    assert v1_rows
    contrastive_checked = 0
    for r in v1_rows:
        for s in r["sentences"]:
            fs = s["facts"]
            isas = [f for f in fs if f["relation"] == "is_a"]
            qs = [f for f in fs if f["act"] == "Q"]
            if len(isas) == 1 and qs:
                assert qs[0]["subject"] in (PREV_SUBJ, isas[0]["subject"])
                assert qs[0]["subject"] != isas[0]["object"]
            if len(isas) == 2 and {f["polarity"] for f in isas} == {1, -1}:
                assert isas[0]["object"].casefold() != isas[1]["object"].casefold()
                contrastive_checked += 1
    assert contrastive_checked == len(v1_rows)


def test_v2_wh_uses_core_entity_and_reset_prev(built_v4v) -> None:
    rows, _ = built_v4v
    w_count = 0
    for r in rows:
        if r["module"] != "V2":
            continue
        for s in r["sentences"]:
            for f in s["facts"]:
                if f["act"] == "W":
                    w_count += 1
                    assert s["reset_prev"] is True
                    sub = f["subject"].lower()
                    assert "の" not in sub and " of " not in sub and "sap" not in sub and "lattice" not in sub
    assert w_count == 72 * 3


def test_v3_correction_and_pushback_clean(built_v4v) -> None:
    rows, _ = built_v4v
    n_cor = n_hs = 0
    for r in rows:
        if r["module"] != "V3":
            continue
        for s in r["sentences"]:
            assert not _has_self_contradiction(s["facts"])
            for f in s["facts"]:
                sub = f["subject"].lower()
                assert "note" not in sub and "記録" not in sub
                if f["source_frame"] == "correction":
                    n_cor += 1
                if f["source_frame"] == "hearsay_or_draft":
                    n_hs += 1
                    assert f["act"] == "A"
    assert n_cor == 80 and n_hs == 80


def test_v4_lexical_negation_and_exclusive_conditions(built_v4v) -> None:
    rows, _ = built_v4v
    tok = MinimalSubstitutionTokenizer.load(TOKENIZER_PATH)
    inp = ReadingInput(tok, max_prev=80, max_sent=128, max_out=288)
    n_exc = n_non = n_c = 0
    for r in rows:
        for s in r["sentences"]:
            if s["facts"]:
                assert len(tok.encode(linearize_v4(s["facts"]))) <= inp.max_out - 1
            for f in s["facts"]:
                assert not ("lack" in f["object"].lower() and f["polarity"] == 1)
                if r["module"] == "V4" and f["act"] == "C":
                    n_c += 1
                if r["module"] == "V4" and f["condition_text"]:
                    assert f["object"] != f["condition_text"]
                    if f["condition_exclusive"]:
                        n_exc += 1
                    else:
                        n_non += 1
    assert n_c == 80 and n_exc > 0 and n_non > 0


def test_zero_eval_name_leak(built_v4v) -> None:
    rows, _ = built_v4v
    _, eval_sw_names, _, _ = load_unsealed_eval_refs_v4s()
    for r in rows:
        for s in r["sentences"]:
            low = s["text"].casefold()
            for nm in eval_sw_names:
                if len(nm) >= 4:
                    assert nm not in low, f"leak {nm} in {s['text']}"
