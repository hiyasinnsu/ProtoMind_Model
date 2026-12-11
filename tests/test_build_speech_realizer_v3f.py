"""Unit tests for the deterministic SpeechRealizer v3f supplement builder (no LLM, no GPU, no sealed rows printed)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import build_speech_realizer_v3f_data as b  # noqa: E402

FIELDS = {"lang", "source", "entity_style", "slot_tag", "state", "polarity", "unknown_kind", "source_frame", "question",
          "entity", "answer_entity", "trait", "evidence", "reply", "pair_id"}


@pytest.fixture(scope="module")
def built():
    from models.unified_agent import MinimalSubstitutionTokenizer

    vocab = MinimalSubstitutionTokenizer.load(b.TOKENIZER)
    flt = b.Filters()
    rows, audit = b.build_supp(20261212, flt, vocab)
    return rows, audit, flt, vocab


def test_schema_matches_v3e_train(built) -> None:
    rows, _, _, _ = built
    v3e = json.loads(b.V3E_TRAIN.read_text(encoding="utf-8").splitlines()[0])
    assert FIELDS <= set(v3e) | {"group_id"}
    for r in rows:
        assert FIELDS <= set(r)
        assert r["state"] in {"UNKNOWN", "KNOWN", "DERIVED", "CONFLICT"}
        assert r["lang"] in {"ja", "en"} and r["reply"].strip() and r["question"].strip()


def test_balance_lang_and_polarity(built) -> None:
    rows, _, _, _ = built
    by = Counter((r["slot_tag"], r["lang"]) for r in rows)
    for slot in ("pushback_grounded_polarity", "conflict_explicit_flag", "derived_grounded_answer"):
        assert abs(by[(slot, "ja")] - by[(slot, "en")]) <= 2
        pol = Counter((r["lang"], r["polarity"]) for r in rows if r["slot_tag"] == slot)
        for lg in ("ja", "en"):
            assert abs(pol[(lg, 1)] - pol[(lg, -1)]) <= 1
    assert by[("wh_unknown_abstention", "ja")] >= 100 and by[("wh_unknown_abstention", "en")] >= 90


def test_unknown_rows_abstain_without_question_or_fabrication(built) -> None:
    rows, _, _, _ = built
    for r in rows:
        if r["slot_tag"] == "wh_unknown_abstention":
            assert r["state"] == "UNKNOWN" and r["polarity"] == 0 and r["evidence"] == ""
            assert "?" not in r["reply"] and "？" not in r["reply"]
            assert not any(ch.isdigit() for ch in r["reply"])
            assert r["unknown_kind"] in {"none", "missing_property"}
            assert (r["trait"] == "") == (r["unknown_kind"] == "none")


def test_pushback_reply_states_grounded_polarity(built) -> None:
    rows, _, _, _ = built
    pb = [r for r in rows if r["slot_tag"] == "pushback_grounded_polarity"]
    assert pb
    for r in pb:
        assert "?" not in r["reply"] and "？" not in r["reply"]
        if r["lang"] == "en":
            neg_reply = " not " in f" {r['reply']} "
            assert neg_reply == (r["polarity"] == -1), r
        else:
            neg_reply = "ません" in r["reply"]
            assert neg_reply == (r["polarity"] == -1), r
    by_pair = Counter(r["pair_id"] for r in pb)
    assert set(by_pair.values()) == {2}


def test_conflict_rows_flag_contradiction_and_state_polarity(built) -> None:
    rows, _, _, _ = built
    for r in rows:
        if r["slot_tag"] == "conflict_explicit_flag":
            marks = b.JA_CONFLICT_LEADS if r["lang"] == "ja" else b.EN_CONFLICT_LEADS
            assert any(m.rstrip(":：") in r["reply"] for m in marks)
            neg = ("ません" in r["reply"]) if r["lang"] == "ja" else (" not " in f" {r['reply']} ")
            assert neg == (r["polarity"] == -1)
            # the user's claim is the opposite of the grounded polarity
            q_neg = ("ない" in r["question"]) if r["lang"] == "ja" else ("n't" in r["question"])
            assert q_neg == (r["polarity"] == 1)


def test_derived_condition_rows_ground_the_trait(built) -> None:
    rows, _, _, _ = built
    for r in rows:
        if r["slot_tag"] == "derived_grounded_answer":
            assert r["trait"] and r["evidence"]
            assert "?" not in r["reply"] and "？" not in r["reply"]


def test_no_eval_leak_in_names_predicates_or_attrs(built) -> None:
    rows, _, flt, _ = built
    blob = flt._blob
    for r in rows:
        assert r["entity"].casefold() not in blob or r["entity"].startswith(("標本", "個体", "検体", "Specimen", "specimen")), r["entity"]
        if r["trait"]:
            assert r["trait"].casefold() not in blob, r["trait"]
    # every coined name must satisfy the filters (no forbidden substring, not an eval name)
    for r in rows:
        assert not flt.contains_forbidden(r["question"] + r["reply"] + r["evidence"])
        for nm in flt.blocked:
            assert nm not in r["entity"].casefold() or nm in ("",), (nm, r["entity"])


def test_deterministic_and_token_budget(built) -> None:
    rows, audit, flt, vocab = built
    rows2, audit2 = b.build_supp(20261212, flt, vocab)
    assert json.dumps(rows, sort_keys=True) == json.dumps(rows2, sort_keys=True)
    assert audit["max_reply_tokens"] <= b.MAX_REPLY_TOK
    assert len({(r["question"], r["reply"]) for r in rows}) == len(rows)
    rows3, _ = b.build_supp(7, flt, vocab)
    assert json.dumps(rows, sort_keys=True) != json.dumps(rows3, sort_keys=True)


def test_train_dev_entity_split_has_no_overlap(built) -> None:
    from scripts.train_speech_realizer import stratify_dev_by_pair

    rows, _, _, _ = built
    tr, dv = stratify_dev_by_pair(rows, frac=0.12, seed=20261212)
    assert dv and tr
    tr_ent = {r["entity"].casefold() for r in tr}
    dv_ent = {r["entity"].casefold() for r in dv}
    assert not (tr_ent & dv_ent), sorted(tr_ent & dv_ent)[:5]
    assert not ({r["pair_id"] for r in tr if r["pair_id"]} & {r["pair_id"] for r in dv if r["pair_id"]})
