"""Unit tests and strict data-quality / leak gates for Stage 2B `build_reading_v4u_supp.py`."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer
from models.reading_extractor import (
    PREV_SUBJ,
    ReadingInput,
    _has_self_contradiction,
    _norm_fact_v4,
    linearize_v4,
    parse_lines,
)
from scripts import build_reading_v4u_supp as v4u
from scripts.build_atomic_match_data import contains_forbidden
from scripts.build_reading_v4s_supp import load_unsealed_eval_refs_v4s
from scripts.check_template_overlap import _is_common_span, delexicalize, lcs_match
from scripts.train_reading_extractor import _is_contrastive_isa, load_examples

_OLD_PART_TERMS = (
    "outer seam", "inner grain", "upper ridge", "lower stem", "hollow core", "basal hinge", "central vein", "rim layer",
    "外縁の膜", "内側の層", "中央の筋", "基部の接合部", "先端の突起", "表層の結晶", "裏側の組織", "軸の芯",
)


def test_v4u_unit_helpers() -> None:
    assert v4u.inflect_en_vp_3sg("push new shoots") == "pushes new shoots"
    assert v4u.inflect_en_vp_3sg("carry sap") == "carries sap"
    assert v4u.inflect_en_vp_3sg("stay damp") == "stays damp"
    assert v4u.inflect_en_vp_3sg("have thick rind") == "has thick rind"
    assert v4u.realize_en_be("be deep violet", plural=True, neg=True) == "are not deep violet"
    assert v4u.en_indef("amber marigold") == "an amber marigold"
    assert v4u.en_indef("utensil") == "a utensil"
    assert v4u.cap_first("drums rest") == "Drums rest"
    assert v4u._clean_en_vp("absorb morning mist") == "absorb morning mist"
    assert v4u._clean_en_vp("does not glow") is None
    assert v4u._clean_en_vp("lacks sap") is None
    assert v4u._clean_en_vp("flex handle when scrape skin") is None
    assert v4u._clean_en_vp("be stored in shed") is None
    assert v4u.is_dev(v4u.pick_pid("rv4u_test", want_dev=True)) is True
    assert v4u.is_dev(v4u.pick_pid("rv4u_test", want_dev=False)) is False


def test_v4u_supp_output_gates() -> None:
    out_p = v4u.OUT_DEFAULT
    audit_p = v4u.AUDIT_DEFAULT
    if not out_p.exists() or not audit_p.exists():
        pytest.skip("reading_extract_v4u_supp.jsonl not built yet")

    rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 240
    assert Counter(r["lang"] for r in rows) == {"ja": 120, "en": 120}
    assert Counter(r["module"] for r in rows) == {"U1": 40, "U2": 42, "U3": 42, "U4": 40, "U5": 36, "U6": 40}

    tok = MinimalSubstitutionTokenizer.load(v4u.TOKENIZER_PATH)
    inp_v4 = ReadingInput(tok, max_prev=80, max_sent=128, max_out=288)
    dev_surfaces = v4u.collect_existing_dev_surfaces()
    unsealed_texts, eval_sw_names, _, common_blobs = load_unsealed_eval_refs_v4s()
    err_ngrams = v4u.load_error_trace_ngrams(common_blobs=common_blobs)

    train_ents: set[str] = set()
    dev_ents: set[str] = set()
    train_cats: set[str] = set()
    dev_cats: set[str] = set()
    u1_one_sent_q = {"ja": 0, "en": 0}
    u2_w_count = {"ja": 0, "en": 0}
    u3_c_pols = {"ja": set(), "en": set()}
    u3_fronted_en = 0
    u3_uncond_ctrl = 0
    u3_non_exc_ckind_q = 0
    u5_total = 0
    u5_compound = 0
    u6_pb_qmark = 0
    u6_corr_pols = set()
    script_div_count = 0

    en_bad_a_re = re.compile(r"\b[Aa]\s+(?!uni|use|usu|eur|one|once|utensil|ukelele)[aeiou]\w+")
    en_bad_an_re = re.compile(r"\b[Aa]n\s+(?!honest|honor|hour|heir)[bcdfghjklmnpqrstvwxyz]\w+")
    en_yet_bare_re = re.compile(r",\s+yet\s+(?!(?:a|an|the|it|they|this|that)\b)[a-z]")

    for r in rows:
        lg = r["lang"]
        mod = r["module"]
        dv_flag = v4u.is_dev(r["passage_id"])
        if r.get("name_kind") == "script_diversity":
            script_div_count += 1
        loc_names: list[str] = []
        for s_idx, s in enumerate(r["sentences"]):
            txt = s["text"]
            assert not contains_forbidden(txt), f"Forbidden hit in {r['passage_id']}: {txt}"
            low = txt.casefold()
            for nm in eval_sw_names:
                if len(nm) >= 4:
                    assert nm not in low, f"Eval name {nm!r} leaked in {r['passage_id']}: {txt}"
            assert v4u.hits_error_trace_ngram(txt, lg, err_ngrams) is None, (
                f"Error-trace n-gram hit in {r['passage_id']}: {txt}"
            )
            if lg == "en":
                assert not (txt[0].isascii() and txt[0].islower()), f"Lowercase EN start in {r['passage_id']}: {txt}"
                assert not en_bad_a_re.search(txt), f"Bad `a` article in {r['passage_id']}: {txt}"
                assert not en_bad_an_re.search(txt), f"Bad `an` article in {r['passage_id']}: {txt}"
                assert not en_yet_bare_re.search(txt), f"Missing determiner after `, yet` in {r['passage_id']}: {txt}"

            facts = s["facts"]
            if facts:
                lin = linearize_v4(facts)
                assert len(tok.encode(lin)) <= inp_v4.max_out - 1, f"Truncated target in {r['passage_id']}"
                assert len(parse_lines(lin)) == len(facts), f"Roundtrip failed in {r['passage_id']}"
                assert not _has_self_contradiction(facts), f"Self-contradiction in {r['passage_id']}"
                if mod == "U1":
                    acts = [f["act"] for f in facts]
                    rels = [f["relation"] for f in facts]
                    if "A" in acts and "Q" in acts and "is_a" in rels and "property" in rels:
                        u1_one_sent_q[lg] += 1
                        if lg == "ja":
                            q_fs = [f for f in facts if f["act"] == "Q"]
                            if any(f["subject"] == PREV_SUBJ for f in q_fs):
                                assert ("それ" in txt or "これ" in txt), f"U1 JA @prev without overt pronoun: {txt}"
                if mod == "U2":
                    for f in facts:
                        if f["act"] == "W":
                            assert f["relation"] == "none" and f["subject"]
                            assert not any(pt in txt for pt in _OLD_PART_TERMS), f"Old possessive-part term in W: {txt}"
                            assert "'s " not in txt and " of a " not in txt, f"Possessive part phrase in W: {txt}"
                            u2_w_count[lg] += 1
                if mod == "U3":
                    if lg == "en" and txt.startswith("Only "):
                        u3_fronted_en += 1
                    if "whenever " in txt or "ときには" in txt:
                        assert any(f.get("condition_text") and not f.get("condition_exclusive") for f in facts), (
                            f"Dropped non-exclusive condition clause in {r['passage_id']}: {txt}"
                        )
                        u3_non_exc_ckind_q += 1
                    if not any(f.get("condition_text") for f in facts) and ("だけでなく" in txt or "Not only" in txt or "generally manage" in txt):
                        u3_uncond_ctrl += 1
                    for f in facts:
                        if f["act"] == "C":
                            u3_c_pols[lg].add(int(f["polarity"]))
                if mod == "U6":
                    for f in facts:
                        if f["source_frame"] == "hearsay_or_draft" and txt.endswith(("?", "？")):
                            assert f["act"] == "A"
                            u6_pb_qmark += 1
                        if f["source_frame"] == "correction":
                            u6_corr_pols.add(int(f["polarity"]))
                for f in facts:
                    fn = _norm_fact_v4(f)
                    assert "fungu " not in fn["subject"] and not fn["subject"].endswith("fungu"), f"Corrupt -us stem: {fn['subject']}"
                    assert fn["subject"].casefold() not in v4u.META_NOUNS, f"Meta subject {fn['subject']}"
                    if fn["condition_subject"] and fn["condition_text"]:
                        assert fn["condition_subject"].casefold() not in fn["condition_text"].casefold()
                        assert fn["condition_text"].casefold() not in fn["condition_subject"].casefold()
                    if fn["relation"] == "property" and fn["object"]:
                        if lg == "en":
                            assert not v4u._EN_EMBED_CLAUSE_RE.search(fn["object"]), f"Embedded clause in EN obj: {fn['object']}"
                        else:
                            assert not v4u._JA_COND_CLAUSE_RE.search(fn["object"]), f"Conditional clause in JA obj: {fn['object']}"
                    if fn["condition_exclusive"]:
                        assert fn["condition_subject"] and fn["condition_text"]
                        assert fn["object"] != fn["condition_text"]
                    if not dv_flag and r.get("name_kind") != "script_diversity":
                        for kf in ("subject", "object", "condition_subject", "condition_text"):
                            kv = fn[kf].casefold()
                            if kv and kv not in ("-", v4u.PREV_SUBJ):
                                assert kv not in dev_surfaces, f"Harvested dev surface leaked: {kv}"
                    if fn["act"] == "A" and fn["relation"] == "is_a" and fn["subject"] != PREV_SUBJ:
                        loc_names.append(fn["subject"])
                        (dev_ents if dv_flag else train_ents).add(v4u._stem_ent(fn["subject"]))
                    if fn["relation"] == "is_a" and fn["object"]:
                        loc_names.append(fn["object"])
                        if mod in ("U2", "U4") and fn["subject"] != PREV_SUBJ and int(fn["polarity"]) == 1:
                            is_sub_ex = (mod == "U4" and s_idx >= 2)
                            if not is_sub_ex:
                                (dev_cats if dv_flag else train_cats).add(fn["object"].casefold())
                        if (
                            mod == "U5"
                            and int(fn["polarity"]) == 1
                            and fn["subject"] != PREV_SUBJ
                            and not fn["subject"].startswith(v4u.JA_SPECIMENS + v4u.EN_SPECIMENS + v4u.JA_SPECIMENS_DEV + v4u.EN_SPECIMENS_DEV)
                        ):
                            u5_total += 1
                            if (lg == "ja" and fn["subject"].endswith(fn["object"])) or (lg == "en" and " " in fn["subject"]):
                                u5_compound += 1
            dtxt = delexicalize(txt, loc_names)
            for by_lg in unsealed_texts.values():
                for rtxt in by_lg.get(lg, []):
                    ratio, span = lcs_match(dtxt, rtxt, lg)
                    assert ratio <= 0.78 or _is_common_span(span, lg, common_blobs, min_passages=3)

    assert len(train_ents & dev_ents) == 0, f"Cross-split entity leak: {train_ents & dev_ents}"
    assert len(train_cats & dev_cats) == 0, f"Cross-split super-cat leak: {train_cats & dev_cats}"
    assert u1_one_sent_q["ja"] >= 18 and u1_one_sent_q["en"] >= 18
    assert u2_w_count["ja"] >= 40 and u2_w_count["en"] >= 40
    assert u3_c_pols["ja"] == {1, -1} and u3_c_pols["en"] == {1, -1}
    assert u3_fronted_en >= 10 and u3_uncond_ctrl >= 16 and u3_non_exc_ckind_q >= 16
    assert u5_total >= 30 and (u5_compound / max(1, u5_total)) >= 0.65
    assert u6_pb_qmark >= 30 and u6_corr_pols == {1, -1}
    assert script_div_count >= 4

    tr_examples, dv_examples = load_examples([out_p], canonicalize_prev=True)
    assert len(tr_examples) > 900 and len(dv_examples) >= 80
    assert sum(1 for e in tr_examples if _is_contrastive_isa(e)) >= 30
