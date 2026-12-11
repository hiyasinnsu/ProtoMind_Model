"""Unit tests for Stage 4.2A v4n_dialogue generator, reset_prev alignment, and condition blind eval."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.reading_extractor import linearize_v4, parse_lines
from scripts import build_reading_v4n_dialogue as v4n
from scripts import eval_blind_agreement as blind
from scripts import train_reading_extractor as tre


def test_v4n_external_env_conds_and_card_validator() -> None:
    eval_sw = {"blockedbeast", "dust", "crack", "draft"}
    inv_set = {"oldcoined"}
    seen = set()
    raw_en = {
        "topic": "Roof Shingles",
        "entities": ["the slate-tile", "cedar-shake", "a clay-cap"],
        "parent": "the roofing material",
        "foil_category": "a metal sheet",
        "indiv": "the roof sample #4",
        "props": ["shed rainwater in dust", "resist frost crack", "ignore rough draft", "reflect midday glare"],
        "env_conds": [
            {"subject": "the night dew", "pred": "settle through dust"},
            {"subject": "gale wind", "pred": "sweep the ridge"},
        ],
    }
    card_en, why_en = v4n._validate_card_v4n(raw_en, "en", "real", eval_sw, inv_set, seen)
    assert card_en is not None and why_en == "ok"
    assert card_en["entities"][0] == "slate-tile"
    assert card_en["parent"] == "roofing material"
    assert card_en["foil_category"] == "metal sheet"
    assert card_en["indiv"] == "roof sample #4"
    assert card_en["env_conds"][0]["subject"] == "night dew"
    assert card_en["env_conds"][0]["text"] == "settle through dust"

    # Reject exact eval/sw collision on core_nouns & forbidden domain name anywhere
    bad_core = {**raw_en, "entities": ["dust", "cedar-shake", "clay-cap"]}
    assert v4n._validate_card_v4n(bad_core, "en", "real", eval_sw, inv_set, seen)[1] == "eval_sw_core_noun_collision"
    bad_forbid = {**raw_en, "props": ["like bexlor roots", "resist crack", "a", "b"]}
    assert v4n._validate_card_v4n(bad_forbid, "en", "real", eval_sw, inv_set, seen)[1] == "forbidden_or_unsealed_collision"

    # Reject env_cond subject matching an entity
    bad_env = {**raw_en, "env_conds": [{"subject": "slate-tile", "pred": "cool down"}, {"subject": "air", "pred": "warm"}]}
    assert v4n._validate_card_v4n(bad_env, "en", "real", eval_sw, inv_set, seen)[0] is None

    # JA card + conditional_dialogues blueprint round-trip
    raw_ja = {
        "topic": "屋根瓦の性質",
        "entities": ["クモリ瓦", "ツヤ瓦", "スミ瓦"],
        "parent": "屋根材",
        "foil_category": "金属板",
        "indiv": "北側軒下の試作品",
        "props": ["雨水を弾く", "強い日差しで変色する", "夜間に結露する", "振動音を吸収する"],
        "env_conds": [
            {"subject": "外気温", "pred": "氷点下に下がる"},
            {"subject": "潮風", "pred": "軒下へ吹き込む"},
        ],
    }
    card_ja, why_ja = v4n._validate_card_v4n(raw_ja, "ja", "invented", eval_sw, inv_set, seen)
    assert card_ja is not None and why_ja == "ok"
    bp_ja = v4n.build_turn_blueprint_v4n(card_ja, "conditional_dialogues", "conditional_obs", "ja", random.Random(42))
    c_facts = [f for t in bp_ja for f in t["facts"] if f["act"] == "C"]
    cond_facts = [f for t in bp_ja for f in t["facts"] if f["condition_text"]]
    assert {int(f["polarity"]) for f in c_facts} == {1, -1}
    assert all(f["condition_subject"] in ("外気温", "潮風") for f in cond_facts)
    for t in bp_ja:
        if t["facts"]:
            rt = parse_lines(linearize_v4(t["facts"]))
            assert len(rt) == len(t["facts"])


def test_v4n_meta_ignorance_vs_filler_and_validation() -> None:
    turns_bp = [
        {"speaker": "user", "style": "meta_ignorance", "facts": [], "reset_prev": True},
        {"speaker": "assistant", "style": "filler_check", "facts": [], "reset_prev": True},
        {
            "speaker": "user",
            "style": "cond_exclusive_external",
            "facts": [
                {
                    "act": "A",
                    "subject": "kestrel-reed",
                    "relation": "property",
                    "object": "bend toward water",
                    "polarity": 1,
                    "source_frame": "direct",
                    "explicit_uncertain": False,
                    "condition_exclusive": True,
                    "condition_subject": "night dew",
                    "condition_text": "coat leaves",
                    "is_condition_obs": False,
                }
            ],
            "reset_prev": True,
        },
    ]
    p5 = {"en": 0.85, "ja": 0.55}
    nouns = ["kestrel-reed", "night dew"]

    good = [
        "Nobody has confirmed whether night dew affects kestrel-reed right now.",
        "Hold on, let me check the entry.",
        "Kestrel-reed will bend toward water only when night dew coat leaves.",
    ]
    ok, why = v4n.validate_v4n_realization(turns_bp, good, "en", p5, card_nouns=nouns)
    assert ok, why
    assert v4n._cond_clause_from_env("night dew", "night dew coat leaves", "en") == "coat leaves"
    assert v4n._cond_clause_from_env("外気温", "外気温が氷点下に下がる", "ja") == "氷点下に下がる"

    # MODE_SCHEDULE_V4N balance: 10 JA / 10 EN and open_dialogue >= 2 calls/lang
    ja_open = [s for s in v4n.MODE_SCHEDULE_V4N if s[0] == "open_dialogue" and s[2] == "ja"]
    en_open = [s for s in v4n.MODE_SCHEDULE_V4N if s[0] == "open_dialogue" and s[2] == "en"]
    assert len(ja_open) == 2 and len(en_open) == 2

    # filler_check leaking domain noun MUST fail; declarative with '?' MUST fail
    bad_filler = list(good)
    bad_filler[1] = "Let me check kestrel-reed right now."
    ok_bf, why_bf = v4n.validate_v4n_realization(turns_bp, bad_filler, "en", p5, card_nouns=nouns)
    assert not ok_bf and why_bf.startswith("filler_leaked_entity")

    bad_q = list(good)
    bad_q[2] = "Does kestrel-reed bend toward water when night dew coat leaves?"
    ok_bq, why_bq = v4n.validate_v4n_realization(turns_bp, bad_q, "en", p5, card_nouns=nouns)
    assert not ok_bq and why_bq.startswith("declarative_has_q")


def test_reset_prev_alignment_across_loader_and_blind_eval(tmp_path: Path) -> None:
    row = {
        "passage_id": "rv4n_t_0001_1",
        "lang": "en",
        "mode": "grounded_corrections",
        "world_archetype": "epistemic",
        "sentences": [
            {
                "text": "Draft note claimed kora-stone floats in brine.",
                "style": "draft_hearsay",
                "reset_prev": True,
                "facts": [
                    {
                        "act": "A",
                        "subject": "kora-stone",
                        "relation": "property",
                        "object": "float in brine",
                        "polarity": 1,
                        "source_frame": "hearsay_or_draft",
                    }
                ],
            },
            {
                "text": "Wait, let me revise the earlier log entry for kora-stone.",
                "style": "preamble_neutral",
                "reset_prev": True,
                "facts": [],
            },
            {
                "text": "Actually kora-stone does not float in brine.",
                "style": "followup_correction",
                "reset_prev": False,
                "facts": [
                    {
                        "act": "A",
                        "subject": "kora-stone",
                        "relation": "property",
                        "object": "float in brine",
                        "polarity": -1,
                        "source_frame": "correction",
                    }
                ],
            },
        ],
    }
    p = tmp_path / "sample.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")

    tr, dv = tre.load_examples([p])
    blind_exs = blind._load_all_examples_from_file(p)
    assert len(tr) == 3 and not dv and len(blind_exs) == 3

    # Turn 1 had reset_prev=True -> MUST NOT receive sentence 0 as prev
    assert tr[1]["prev"] == "" and blind_exs[1]["prev"] == ""
    # Turn 2 had reset_prev=False -> MUST receive sentence 1 as prev
    assert tr[2]["prev"] == row["sentences"][1]["text"]
    assert blind_exs[2]["prev"] == row["sentences"][1]["text"]


def test_blind_eval_condition_metrics_and_isa_ratio() -> None:
    # Check 10 JA / 10 EN balance in MODE_SCHEDULE_V4N
    assert sum(1 for m in v4n.MODE_SCHEDULE_V4N if m[2] == "ja") == 10
    assert sum(1 for m in v4n.MODE_SCHEDULE_V4N if m[2] == "en") == 10

    exs = [
        {
            "lang": "ja",
            "prev": "",
            "text": "アオナは外気温が氷点下に下がるときだけ葉を閉じる。",
            "facts": [
                {
                    "act": "A",
                    "subject": "アオナ",
                    "relation": "property",
                    "object": "葉を閉じる",
                    "polarity": 1,
                    "source_frame": "direct",
                    "explicit_uncertain": False,
                    "condition_exclusive": True,
                    "condition_subject": "外気温",
                    "condition_text": "氷点下に下がる",
                    "is_condition_obs": False,
                }
            ],
        },
        {
            "lang": "en",
            "prev": "",
            "text": "Moss-slate sinks in water when gale wind sweeps the ridge.",
            "facts": [
                {
                    "act": "A",
                    "subject": "moss-slate",
                    "relation": "property",
                    "object": "sink in water",
                    "polarity": 1,
                    "source_frame": "direct",
                    "explicit_uncertain": False,
                    "condition_exclusive": False,
                    "condition_subject": "gale wind",
                    "condition_text": "sweep the ridge",
                    "is_condition_obs": False,
                }
            ],
        },
    ]
    pred_map = {
        (exs[0]["text"], ""): [dict(exs[0]["facts"][0])],
        (exs[1]["text"], ""): [
            {
                **exs[1]["facts"][0],
                "condition_text": "blow over the sea",  # text mismatch
                "condition_exclusive": True,  # mismatch on exclusive flag
            }
        ],
    }
    cm = blind.compute_condition_agreement(exs, pred_map)
    assert cm["n_cond_facts"] == 2
    assert cm["cond_subject_acc"] == 1.0
    assert cm["cond_text_lcs_acc"] == 0.5
    assert cm["cond_exclusive_acc"] == 0.5
    assert cm["cond_all_acc"] == 0.5
    assert blind.compute_isa_sent_ratio(exs) == 0.0


def test_v4n_p0_draft_hearsay_polarity_notes_and_quote_stripping() -> None:
    eval_sw = {"dust"}
    inv_set = set()
    raw_ja = {
        "topic": "「試作標本」",
        "entities": ["「クモリ石」", "「ツヤ石」", "スミ石"],
        "parent": "「鉱物標本」",
        "foil_category": "金属片",
        "indiv": "「北棚の試作品」",
        "props": ["水に沈む", "光を反射する", "熱で割れる", "磁石に付く"],
        "env_conds": [
            {"subject": "「外気温」", "pred": "氷点下に下がる"},
            {"subject": "室内湿度", "pred": "基準を超える"},
        ],
    }
    card_ja, why = v4n._validate_card_v4n(raw_ja, "ja", "invented", eval_sw, inv_set, set())
    assert card_ja is not None and why == "ok"
    assert card_ja["topic"] == "試作標本"
    assert card_ja["entities"][0] == "クモリ石"
    assert card_ja["indiv"] == "北棚の試作品"
    assert card_ja["env_conds"][0]["subject"] == "外気温"
    assert v4n._strip_outer_quotes("'bench unit'") == "bench unit"

    saw_pos = saw_neg = False
    for sd in range(1, 30):
        bp = v4n.build_turn_blueprint_v4n(card_ja, "grounded_corrections", "epistemic", "ja", random.Random(sd))
        for t in bp:
            if t.get("style") == "draft_hearsay":
                pol = int(t["facts"][0]["polarity"])
                note = t.get("note", "")
                if pol == 1:
                    saw_pos = True
                    assert "〜ない" not in note and "does not" not in note and "not" not in note.lower()
                else:
                    saw_neg = True
                    assert "NEGATIVE" in note or "〜ない" in note
    assert saw_pos and saw_neg
