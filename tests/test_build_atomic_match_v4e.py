"""Unit tests for scripts/build_atomic_match_v4e_runtime_aug.py (P0-1, P0-2, P0-3, P1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_atomic_match_v4e_runtime_aug import (  # noqa: E402
    _IndAllocator,
    _assert_v4e_integrity,
    bigram_recall,
    build_group_a_row,
    build_group_b_row,
    check_v4s_fidelity,
    purge_within_row_gold_conflicts,
    replace_exact_subject_span,
    verify_variant_is_same,
)


def test_v4e_p0_3_variant_is_same_gate() -> None:
    row_ok = {
        "atoms": {"main": ["rocking chair", "rocks gently"], "variant": ["rocking chairs", "rocks gently"]},
        "clauses": [{"field": "same_q", "gold": {"main": "same", "variant": "same"}}],
    }
    assert verify_variant_is_same(row_ok) is True

    row_sub = {
        "atoms": {"main": ["chair", "rocks gently"], "variant": ["wooden chair", "rocks gently"]},
        "clauses": [{"field": "same_q", "gold": {"main": "same", "variant": "unrelated"}}],
    }
    assert verify_variant_is_same(row_sub) is False

    row_identical = {
        "atoms": {"main": ["手こぎボート", "係留される"], "variant": ["手こぎボート", "係留される"]},
        "clauses": [{"field": "same_q", "gold": {"main": "same", "variant": "same"}}],
    }
    assert verify_variant_is_same(row_identical) is False


def test_v4e_p0_2_fidelity_gate_and_negated_exclusion() -> None:
    atoms = {
        "main": ("手こぎボート", "湖岸に何度も係留される"),
        "coarse": ("手こぎボート", "湖岸に係留される"),
        "variant": ("手漕ぎボート", "湖岸に何度も係留される"),
        "related": ("木製手こぎボート", "湖岸に何度も係留される"),
    }
    # Disallows negated_s and modified/exclusive fields even if extractor returned valid A/Q
    for disallowed_f, act_v, pol_v, txt in (
        ("detail_negated_s", "A", 1, "手こぎボートは湖岸に何度も係留されない。"),
        ("extra_detail_q", "Q", 0, "手こぎボートは赤い屋根の湖岸に何度も係留される？"),
        ("core_exclusive_q", "Q", 0, "手こぎボートは夜だけ湖岸に係留される？"),
        ("modifier_exclusive_q", "Q", 0, "手こぎボートは波がない時だけ湖岸に係留される？"),
        ("core_exclusive_s", "A", 1, "手こぎボートは昼だけ湖岸に係留される。"),
    ):
        ok_d, r_d, _, _ = check_v4s_fidelity(
            facts=[{"act": act_v, "subject": "手こぎボート", "relation": "property", "object": "湖岸に係留される", "polarity": pol_v}],
            field=disallowed_f,
            clause_text=txt,
            atoms=atoms,
            variant_is_same=True,
            lang="ja",
        )
        assert not ok_d and r_d == "disallowed_field"

    # Rejects hallucinated object not grounded in clause text
    ok_hal, r_hal, _, _ = check_v4s_fidelity(
        facts=[{"act": "Q", "subject": "手こぎボート", "relation": "property", "object": "空を飛ぶことがある", "polarity": 0}],
        field="same_q",
        clause_text="手こぎボートは湖岸に繰り返し繋がれることがある？",
        atoms=atoms,
        variant_is_same=True,
        lang="ja",
    )
    assert not ok_hal and r_hal == "low_bigram_precision"

    # Rejects truncated/modifier-dropped object failing bigram recall (>= 0.65)
    ok_trunc, r_trunc, _, _ = check_v4s_fidelity(
        facts=[{"act": "Q", "subject": "手こぎボート", "relation": "property", "object": "係留される", "polarity": 0}],
        field="same_q",
        clause_text="手こぎボートは冬の凍った湖岸に何度も係留されることがある？",
        atoms=atoms,
        variant_is_same=True,
        lang="ja",
    )
    assert not ok_trunc and r_trunc == "low_bigram_recall"

    # Rejects wrong role subject (main instead of related on related_same_q, or variant on main fields)
    ok_subj, r_subj, _, _ = check_v4s_fidelity(
        facts=[{"act": "Q", "subject": "手こぎボート", "relation": "property", "object": "湖岸に何度も係留される", "polarity": 0}],
        field="related_same_q",
        clause_text="木製手こぎボートは湖岸に何度も係留される？",
        atoms=atoms,
        variant_is_same=True,
        lang="ja",
    )
    assert not ok_subj and r_subj == "subject_mismatch"

    ok_var, r_var, _, _ = check_v4s_fidelity(
        facts=[{"act": "Q", "subject": "手漕ぎボート", "relation": "property", "object": "湖岸に何度も係留される", "polarity": 0}],
        field="same_q",
        clause_text="手漕ぎボートは湖岸に何度も係留される？",
        atoms=atoms,
        variant_is_same=True,
        lang="ja",
    )
    assert not ok_var and r_var == "subject_mismatch"

    # Accepts clean extraction matching role subject and precision/recall gates (JA and EN with "Does a ...")
    ok_good, r_good, sg, og = check_v4s_fidelity(
        facts=[{"act": "Q", "subject": "手こぎボート", "relation": "property", "object": "湖岸に繰り返し繋がれることがある", "polarity": 0}],
        field="same_q",
        clause_text="手こぎボートは湖岸に繰り返し繋がれることがある？",
        atoms=atoms,
        variant_is_same=True,
        lang="ja",
    )
    assert ok_good and r_good == "ok" and sg == "手こぎボート" and og == "湖岸に繰り返し繋がれることがある"

    en_atoms = {
        "main": ("thurnwell", "stores warmth in its core"),
        "coarse": ("thurnwell", "stores warmth"),
        "variant": ("thurnwells", "stores warmth in its core"),
        "related": ("red thurnwell", "stores warmth in its core"),
    }
    ok_en, r_en, _, _ = check_v4s_fidelity(
        facts=[{"act": "Q", "subject": "thurnwell", "relation": "property", "object": "stores warmth in its woody core", "polarity": 0}],
        field="same_q",
        clause_text="Does a thurnwell store warmth in its woody core?",
        atoms=en_atoms,
        lang="en",
    )
    assert ok_en and r_en == "ok"
    assert bigram_recall("stores warmth in core", "stores warmth in core") == 1.0


def test_v4e_within_row_conflict_purge_and_no_variant_clone() -> None:
    from collections import Counter

    stats: dict = Counter()
    purged = purge_within_row_gold_conflicts(
        [
            {"text": "x foo", "field": "same_q", "gold": {"main": "same"}},
            {"text": "x foo", "field": "entailed_q", "gold": {"main": "entailed"}},
            {"text": "x bar", "field": "same_q", "gold": {"main": "same"}},
        ],
        stats,
    )
    assert len(purged) == 1 and purged[0]["text"] == "x bar"
    assert stats["within_row_gold_conflict_purged"] == 2

    src_row = {
        "item_id": "cv4_dummy",
        "lang": "en",
        "atoms": {
            "main": ["quillbird", "hops swiftly across flat boulders"],
            "coarse": ["quillbird", "hops across boulders"],
            "variant": ["quillbirds", "hops swiftly across flat boulders"],
            "related": ["crest quillbird", "hops swiftly across flat boulders"],
        },
        "clauses": [{"text": "Does a quillbird hop swiftly?", "field": "same_q", "gold": {"main": "same", "variant": "same"}}],
    }
    ga = build_group_a_row(src_row=src_row, idx=0, extract_fn=None, stats=Counter())
    sources = {c["aug_source"] for c in ga["clauses"]}
    assert not (sources & {"det_variant", "det_ent_variant", "v4s_c3_var_clone"})


def test_v4e_exact_span_substitution_bilingual() -> None:
    # EN ASCII boundary check: does not replace inside 'pineapple'
    assert replace_exact_subject_span("Does a pineapple store sugar?", "pine", "specimen a14") is None
    assert replace_exact_subject_span("Does the rocking chair sway?", "rocking chair", "specimen a14") == "Does the specimen a14 sway?"
    # Double occurrence skipped as ambiguous
    assert replace_exact_subject_span("A pine stays near a pine.", "pine", "specimen a14") is None
    # JA unambiguous substitution
    assert replace_exact_subject_span("手こぎボートは湖岸に何度も係留される？", "手こぎボート", "個体A14") == "個体A14は湖岸に何度も係留される？"
    # P2-5: JA kanji/katakana compound-interior span must be skipped
    assert replace_exact_subject_span("木製手こぎボートは湖岸に係留される？", "手こぎボート", "個体A14") is None
    assert replace_exact_subject_span("手こぎボート小屋は湖岸にある？", "手こぎボート", "個体A14") is None


def test_v4e_diversified_ind_allocator_and_p0_1_integrity() -> None:
    from collections import Counter

    alloc = _IndAllocator(set(), seed=20261250)
    for lg in ("ja", "en"):
        for want_dev in (False, True):
            i1, i2 = alloc.alloc_pair(lg, want_dev=want_dev)
            assert i1 != i2
            # Prefix and numeric suffix must not match
            pref1 = i1.split()[0] if lg == "en" else i1[:2]
            pref2 = i2.split()[0] if lg == "en" else i2[:2]
            assert pref1 != pref2
            digits1 = "".join(ch for ch in i1 if ch.isdigit())
            digits2 = "".join(ch for ch in i2 if ch.isdigit())
            assert digits1 != digits2

    src_en = {
        "item_id": "cv4g0002_test",
        "lang": "en",
        "atoms": {
            "main": ["quillbird", "hops swiftly across flat boulders"],
            "coarse": ["quillbird", "hops across boulders"],
            "variant": ["quillbirds", "hops swiftly across flat boulders"],
            "related": ["crest quillbird", "hops swiftly across flat boulders"],
        },
        "clauses": [
            {
                "text": "Does the quillbird hop fast over flat stones?",
                "field": "same_q",
                "lang": "en",
                "gold": {"main": "same", "coarse": "unrelated", "variant": "same", "related": "unrelated"},
            }
        ],
    }
    stats: dict = Counter()
    ga = build_group_a_row(src_row=src_en, idx=0, extract_fn=None, stats=stats)
    i1, i2 = alloc.alloc_pair("en", want_dev=False)
    gb = build_group_b_row(src_row=src_en, idx=0, ind1=i1, ind2=i2, stats=stats)
    assert gb["atoms"]["main"][0] == i1 and gb["atoms"]["related"][0] == i2
    assert any(c["aug_source"] == "ind_span_sub" for c in gb["clauses"])

    audit: dict = {}
    _assert_v4e_integrity([ga, gb], audit)
    assert audit["integrity"]["within_row_gold_conflicts"] == 0
    assert audit["integrity"]["base_held_invariant"] is True
    assert audit["integrity"]["base_dev_adapt_invariant"] is True
