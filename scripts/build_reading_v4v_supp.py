"""Build ReadingExtractor v4v targeted training supplement (deterministic, zero-LLM).

Synthesizes 320 cohesive bilingual passages (160 JA + 160 EN; ~90% train / 10% dev disjoint at entity & supercat level)
fixing the verified extraction/attribution gaps observed in `v4s_c3` and the regressions seen in rejected `v4u`:
  * V1 (88p): Turn-0 `is_a`+`Q` keeping `Q` subject on `@prev`/`ind1` (NEVER parent `<X>`) + Turn-1 contrastive `is_a` (+/- distinct `<Sub> != <X>`).
  * V2 (72p): WH-question `W` core entity extraction (mapping compound part/attribute WH questions to introduced core `<X>`, `prev=""`).
  * V3 (80p): Correction attribution (`subject=<X>`, preserving full JA object arguments) & skeptical pushback/tag questions as single `hearsay_or_draft` (`-1`/`+1`).
  * V4 (80p): Lexical negation (`lack`/`欠く` -> `have` with `-1`, NEVER `+1`) + exclusive conditional rules (`!`, `cs:ct`) + Turn-1 observations `C` aligned to `<CS>`.

Zero external LLM calls. Reuses clean harvested pools & strict leak exclusion (including silent `sw_val3` names) from
`build_reading_v4u_supp.py`. Emits `data_jpn_v2/reading_extract_v4v_supp.jsonl` and `runs/reading_extractor_v4v/v4v_supp_audit.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.reading_extractor import PREV_SUBJ, ReadingInput, linearize_v4, parse_lines  # noqa: E402
from scripts.build_atomic_match_data import contains_forbidden  # noqa: E402
from scripts.build_reading_v4k_dialogue_data import DATA_DIR, TOKENIZER_PATH, _len_bucket  # noqa: E402
from scripts.build_reading_v4m_blueprint import _mk_fact  # noqa: E402
from scripts.build_reading_v4s_supp import load_unsealed_eval_refs_v4s  # noqa: E402
from scripts.build_reading_v4u_supp import (  # noqa: E402
    CATEGORY_TO_SUPERCAT,
    EN_SPECIMENS,
    EN_SPECIMENS_DEV,
    JA_SPECIMENS,
    JA_SPECIMENS_DEV,
    PRIORITY_HARVEST_FILES,
    SECONDARY_HARVEST_FILES,
    _en_affirm_stmt,
    _en_cond_clause,
    _has_cjk,
    _has_self_contradiction,
    _ja_affirm_stmt,
    _mk_compound_subtype,
    _norm_fact_v4,
    _stem_ent,
    cap_first,
    collect_existing_dev_surfaces,
    en_indef,
    harvest_clean_resources,
    inflect_en_vp_3sg,
    is_dev,
    load_error_trace_ngrams,
    pick_pid,
    realize_en_be,
    validate_passage,
)

OUT_DEFAULT = DATA_DIR / "reading_extract_v4v_supp.jsonl"
AUDIT_DEFAULT = ROOT / "runs" / "reading_extractor_v4v" / "v4v_supp_audit.json"

MODULE_QUOTAS: dict[str, int] = {"V1": 44, "V2": 36, "V3": 40, "V4": 40}  # per language -> 160 * 2 = 320 total
MODULE_NAMES = {
    "V1": "v4v_subtype_inquiry_contrastive_isa",
    "V2": "v4v_wh_core_entity",
    "V3": "v4v_correction_and_pushback_hearsay",
    "V4": "v4v_lexical_neg_and_exclusive_cond",
}

# Part nouns used in V2 compound WH questions -> always map `W` subject to core entity `<X>`
JA_PARTS: tuple[tuple[str, str], ...] = (
    ("外皮", "厚みは何ミリメートルですか？"),
    ("樹液", "融点は摂氏何度くらいですか？"),
    ("殻", "硬さの数値はどのくらいですか？"),
    ("繊維", "張力はおよそ何ニュートンですか？"),
    ("断面", "幅は何センチメートルありますか？"),
    ("芯", "内部の温度は何度ほどですか？"),
    ("表面", "振動周波数は何ヘルツですか？"),
    ("根茎", "地中何メートルまで伸びますか？"),
)
EN_PARTS: tuple[tuple[str, str], ...] = (
    ("outer crust", "How many millimeters thick is the {NP} of {indef_p}?"),
    ("sap", "What is the freezing temperature of the sap inside {indef_p}?"),
    ("inner mesh", "How many crossbars per square meter does the inner mesh of {indef_p} contain?"),
    ("shell", "What is the exact weight in grams of the {NP} of {indef_p}?"),
    ("core fiber", "How many minutes does it take for the {NP} of {indef_p} to cool?"),
    ("surface rind", "How many ridges line the {NP} of a typical {parent}?"),
    ("root tip", "How many centimeters deep does the {NP} of {indef_p} grow?"),
    ("stem sap", "At what Celsius degree does the {NP} of {indef_p} solidify?"),
)

# Nouns used for lexical negation (`lack <N>` / `<N>を欠く`) in V4a (train & dev pools stay card-disjoint)
JA_ABSENT_TRAITS: tuple[tuple[str, str], ...] = (
    ("保護膜", "保護膜を持つ"),
    ("粘液層", "粘液層を持つ"),
    ("芳香成分", "芳香成分を含む"),
    ("発光組織", "発光組織を持つ"),
    ("断熱層", "断熱層を備える"),
    ("色素粒", "色素粒を含む"),
    ("硬化殻", "硬化殻を持つ"),
    ("反射膜", "反射膜を備える"),
)
EN_ABSENT_TRAITS: tuple[tuple[str, str], ...] = (
    ("constant heat", "have constant heat"),
    ("acrid milk", "have acrid milk"),
    ("outer wax", "have outer wax"),
    ("inner sheen", "have inner sheen"),
    ("dense core", "have dense core"),
    ("sticky resin", "have sticky resin"),
    ("silver dust", "have silver dust"),
    ("sharp scent", "have sharp scent"),
)

# JA indirect object verbs for V3b (preserving `<Obj>に<Verb>` in corrections)
JA_IOBJ_VERBS: tuple[tuple[str, str, str], ...] = (
    ("乾燥", "防ぐ", "防ぎません"),
    ("熱", "伝える", "伝えません"),
    ("湿気", "吸収する", "吸収しません"),
    ("外敵", "遠ざける", "遠ざけません"),
    ("虫", "引き寄せる", "引き寄せません"),
    ("光", "反射する", "反射しません"),
)
JA_DATIVE_VERBS: tuple[tuple[str, str, str], ...] = (
    ("家畜", "害を与える", "害を与えません"),
    ("土壌", "養分を与える", "養分を与えません"),
    ("金属", "腐食を起こす", "腐食を起こしません"),
    ("周囲", "冷気を広げる", "冷気を広げません"),
)


def _singular_en(parent: str) -> str:
    p = parent.strip()
    if p.isascii() and len(p) >= 4 and p.lower().endswith("s") and not p.lower().endswith(("ss", "us", "is")):
        return p[:-1]
    return p


def _pred_to_ja_neg_polite(pred: str) -> str:
    if pred.endswith("ある"):
        return pred[:-1] + "りません"
    if pred.endswith("ている") or pred.endswith(("える", "れる", "ける", "てる", "せる", "でる", "ねる", "びる", "みる")):
        return pred[:-1] + "ません"
    if pred.endswith(("る", "く", "ぐ", "む", "ぶ", "つ", "う", "ぬ", "す")):
        stem = {"る": "り", "く": "き", "ぐ": "ぎ", "む": "み", "ぶ": "び", "つ": "ち", "う": "い", "ぬ": "に", "す": "し"}[pred[-1]]
        return pred[:-1] + stem + "ません" if not pred.endswith("する") else pred[:-2] + "しません"
    if pred.endswith("ない"):
        return pred[:-2] + "ません"
    return pred + "ことはありません"


def _pred_to_ja_pos_polite(pred: str) -> str:
    if pred.endswith("ある"):
        return pred[:-1] + "ります"
    if pred.endswith("している"):
        return pred[:-1] + "ます"
    if pred.endswith("ている") or pred.endswith(("える", "れる", "ける", "てる", "せる", "でる", "ねる", "びる", "みる")):
        return pred[:-1] + "ます"
    if pred.endswith("する"):
        return pred[:-2] + "します"
    if pred.endswith(("る", "く", "ぐ", "む", "ぶ", "つ", "う", "ぬ", "す")):
        stem = {"る": "り", "く": "き", "ぐ": "ぎ", "む": "み", "ぶ": "び", "つ": "ち", "う": "い", "ぬ": "に", "す": "し"}[pred[-1]]
        return pred[:-1] + stem + "ます"
    return pred + "のです"


def _build_v1(dom: dict[str, Any], lang: str, idx: int) -> list[dict[str, Any]]:
    parent, plural, sub, p0, p1 = dom["parent"], dom["plural"], dom["subtype"], dom["p0"], dom["p1"]
    ind1, ind2 = dom["ind1"], dom["ind2"]
    sents: list[dict[str, Any]] = []
    if lang == "ja":
        sents.append({"text": _ja_affirm_stmt(parent, p0, idx % 4), "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=parent, relation="property", object=p0, polarity=1)]})
        sents.append({"text": f"{sub}は{parent}から分かれた亜種であり、{_pred_to_ja_neg_polite(p0)}。", "reset_prev": False,
                      "facts": [_mk_fact(act="A", subject=sub, relation="is_a", object=parent, polarity=1),
                                _mk_fact(act="A", subject=sub, relation="property", object=p0, polarity=-1)]})
        # V1a: Turn-0 subtype inquiry keeping Q subject on `@prev`/`ind1` (NEVER parent `<X>`!)
        if idx % 3 == 0:
            t0 = f"眼前の{ind1}は{parent}に分類されますが、それは{_pred_to_ja_pos_polite(p0)}か？"
            qs = PREV_SUBJ
            eu = False
        elif idx % 3 == 1:
            t0 = f"{ind1}は{parent}の系統に属しており、当の{ind1}は{_pred_to_ja_pos_polite(p0)}か？"
            qs = ind1
            eu = False
        else:
            sents.append({"text": f"{ind1}は{parent}に属するものの、どの下位系統に当たるか未特定です。", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind1, relation="is_a", object=parent, polarity=1, explicit_uncertain=True)]})
            sents.append({"text": f"その{ind1}は{_pred_to_ja_pos_polite(p0)}か？", "reset_prev": False,
                          "facts": [_mk_fact(act="Q", subject=ind1, relation="property", object=p0, polarity=0)]})
            t0 = ""
        if t0:
            sents.append({"text": t0, "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind1, relation="is_a", object=parent, polarity=1, explicit_uncertain=eu),
                                    _mk_fact(act="Q", subject=qs, relation="property", object=p0, polarity=0)]})
        # V1b: Contrastive Turn-1 disambiguation (`not sub, ordinary parent` -> distinct `is_a -1` and `is_a +1`)
        if idx % 2 == 0:
            sents.append({"text": f"{ind2}は{sub}には該当せず、標準型の{parent}と判明しました。", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind2, relation="is_a", object=sub, polarity=-1),
                                    _mk_fact(act="A", subject=ind2, relation="is_a", object=parent, polarity=1)]})
        else:
            sents.append({"text": f"追補報告です。{ind2}は{sub}ではなく典型的な{parent}でした。", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind2, relation="is_a", object=sub, polarity=-1),
                                    _mk_fact(act="A", subject=ind2, relation="is_a", object=parent, polarity=1)]})
        sents.append({"text": f"したがって{ind2}は{_pred_to_ja_pos_polite(p1)}か？", "reset_prev": False,
                      "facts": [_mk_fact(act="Q", subject=ind2, relation="property", object=p1, polarity=0)]})
    else:
        sing = _singular_en(parent)
        indef_p = en_indef(sing)
        sents.append({"text": _en_affirm_stmt(plural, p0, idx % 4), "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=plural, relation="property", object=p0, polarity=1)]})
        sents.append({"text": cap_first(f"{en_indef(sub)} is a variety of {sing}, though it does not {p0}.") if not p0.startswith("be ")
                      else cap_first(f"{en_indef(sub)} is a variety of {sing}, though it {realize_en_be(p0, neg=True)}."),
                      "reset_prev": False,
                      "facts": [_mk_fact(act="A", subject=sub, relation="is_a", object=sing, polarity=1),
                                _mk_fact(act="A", subject=sub, relation="property", object=p0, polarity=-1)]})
        q_part = f"does it {p0}?" if not p0.startswith("be ") else f"is it {p0[3:]}?"
        if idx % 3 == 0:
            sents.append({"text": f"{ind1} is {indef_p} I found; {q_part}", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind1, relation="is_a", object=sing, polarity=1),
                                    _mk_fact(act="Q", subject=PREV_SUBJ, relation="property", object=p0, polarity=0)]})
        elif idx % 3 == 1:
            sents.append({"text": f"{ind1} is a kind of {sing}, so {q_part}", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind1, relation="is_a", object=sing, polarity=1),
                                    _mk_fact(act="Q", subject=PREV_SUBJ, relation="property", object=p0, polarity=0)]})
        else:
            sents.append({"text": f"{ind1} is {indef_p}, though its exact kind is not stated.", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind1, relation="is_a", object=sing, polarity=1, explicit_uncertain=True)]})
            q_ex = f"Does {ind1} {p0}?" if not p0.startswith("be ") else f"Is {ind1} {p0[3:]}?"
            sents.append({"text": q_ex, "reset_prev": False,
                          "facts": [_mk_fact(act="Q", subject=ind1, relation="property", object=p0, polarity=0)]})
        # V1b contrastive `is_a`
        if idx % 2 == 0:
            sents.append({"text": f"{ind2} is an ordinary {sing}, not {en_indef(sub)}.", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind2, relation="is_a", object=sing, polarity=1),
                                    _mk_fact(act="A", subject=ind2, relation="is_a", object=sub, polarity=-1)]})
        else:
            sents.append({"text": f"It turns out {ind2} is not {en_indef(sub)} but a regular {sing}.", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=ind2, relation="is_a", object=sub, polarity=-1),
                                    _mk_fact(act="A", subject=ind2, relation="is_a", object=sing, polarity=1)]})
        q1 = f"Does {ind2} {p1}?" if not p1.startswith("be ") else f"Is {ind2} {p1[3:]}?"
        sents.append({"text": q1, "reset_prev": False, "facts": [_mk_fact(act="Q", subject=ind2, relation="property", object=p1, polarity=0)]})
    return sents


def _build_v2(dom: dict[str, Any], lang: str, idx: int) -> list[dict[str, Any]]:
    """WH questions about compound parts/attributes of `<X>` -> `W | <X> | - | - | 0` (with `reset_prev=True`)."""
    parent, plural, p0 = dom["parent"], dom["plural"], dom["p0"]
    sents: list[dict[str, Any]] = []
    if lang == "ja":
        sents.append({"text": _ja_affirm_stmt(parent, p0, idx % 4), "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=parent, relation="property", object=p0, polarity=1)]})
        for off in (0, 1, 2):
            part, q_tail = JA_PARTS[(idx + off) % len(JA_PARTS)]
            txt = f"{parent}の{part}の{q_tail}" if off == 0 else (f"{parent}の{part}について、{q_tail}" if off == 1 else f"{parent}における{part}の{q_tail}")
            sents.append({"text": txt, "reset_prev": True,
                          "facts": [_mk_fact(act="W", subject=parent, relation="none", object="", polarity=0)]})
    else:
        sing = _singular_en(parent)
        indef_p = en_indef(sing)
        sents.append({"text": _en_affirm_stmt(plural, p0, idx % 4), "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=plural, relation="property", object=p0, polarity=1)]})
        for off in (0, 1, 2):
            np_part, tmpl = EN_PARTS[(idx + off) % len(EN_PARTS)]
            txt = cap_first(tmpl.format(NP=np_part, indef_p=indef_p, parent=sing))
            sents.append({"text": txt, "reset_prev": True,
                          "facts": [_mk_fact(act="W", subject=sing, relation="none", object="", polarity=0)]})
    return sents


def _build_v3(dom: dict[str, Any], lang: str, idx: int) -> list[dict[str, Any]]:
    """Correction attribution + full argument + single clean pushback `hearsay_or_draft`."""
    parent, plural, p0, p1 = dom["parent"], dom["plural"], dom["p0"], dom["p1"]
    sents: list[dict[str, Any]] = []
    if lang == "ja":
        obj_n, v_dict, v_neg = JA_DATIVE_VERBS[idx % len(JA_DATIVE_VERBS)] if idx % 2 == 0 else JA_IOBJ_VERBS[idx % len(JA_IOBJ_VERBS)]
        joiner = "に" if idx % 2 == 0 else "を"
        full_pred = f"{obj_n}{joiner}{v_dict}"
        # V3b correction (2 sentences AND 1 sentence, alternating +1 / -1)
        if idx % 2 == 0:
            sents.append({"text": "訂正します。", "reset_prev": True, "facts": []})
            sents.append({"text": f"元文献の記載は正確でなく、実は{parent}は{obj_n}{joiner}{v_neg}。", "reset_prev": False,
                          "facts": [_mk_fact(act="A", subject=parent, relation="property", object=full_pred, polarity=-1, source_frame="correction")]})
        else:
            sents.append({"text": f"先行のメモに誤記があり、本当は{parent}は{p0}と確かめられました。", "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=parent, relation="property", object=p0, polarity=1, source_frame="correction")]})
        # V3c skeptical pushback -> single hearsay_or_draft (never `Q`)
        sents.append({"text": "本当でしょうか？", "reset_prev": True, "facts": []})
        if idx % 2 == 0:
            sents.append({"text": f"噂では{parent}は{_pred_to_ja_neg_polite(p1)}と言われているのですが。", "reset_prev": False,
                          "facts": [_mk_fact(act="A", subject=parent, relation="property", object=p1, polarity=-1, source_frame="hearsay_or_draft")]})
        else:
            sents.append({"text": f"話によれば{parent}も{p1}そうですよ。", "reset_prev": False,
                          "facts": [_mk_fact(act="A", subject=parent, relation="property", object=p1, polarity=1, source_frame="hearsay_or_draft")]})
    else:
        sing = _singular_en(parent)
        p0_clean = p0
        p1_clean = p1
        # V3a correction: subject must be entity `<sing>`/`<plural>`, never "old field note"
        if idx % 2 == 0:
            txt_c = (f"Correction: an earlier catalog memo erred, so {plural} do not {p0_clean}."
                     if not p0_clean.startswith("be ") else f"Correction: an earlier catalog memo erred, so {plural} {realize_en_be(p0_clean, plural=True, neg=True)}.")
            pol_c = -1
        else:
            txt_c = (f"An older sketch record proved inaccurate — {plural} indeed {p0_clean}."
                     if not p0_clean.startswith("be ") else f"An older sketch record proved inaccurate — {plural} {realize_en_be(p0_clean, plural=True)}.")
            pol_c = 1
        sents.append({"text": cap_first(txt_c), "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=plural, relation="property", object=p0_clean, polarity=pol_c, source_frame="correction")]})
        # V3c tag-question pushback -> SINGLE `hearsay_or_draft` assertion (never contradictory pair!)
        if p1_clean.startswith("be "):
            pb_neg = f"I really doubt it — {en_indef(sing)} {realize_en_be(p1_clean, plural=False, neg=True)}, is it?"
            pb_pos = f"Wait — {en_indef(sing)} {realize_en_be(p1_clean, plural=False)}, isn't it?"
        else:
            pb_neg = f"I really doubt it — {en_indef(sing)} doesn't {p1_clean}, does it?"
            pb_pos = f"I thought I heard that {plural} {p1_clean}, right?"
        if idx % 2 == 0:
            sents.append({"text": cap_first(pb_neg), "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=sing, relation="property", object=p1_clean, polarity=-1, source_frame="hearsay_or_draft")]})
        else:
            sents.append({"text": cap_first(pb_pos), "reset_prev": True,
                          "facts": [_mk_fact(act="A", subject=plural if not p1_clean.startswith("be ") else sing,
                                             relation="property", object=p1_clean, polarity=1,
                                             source_frame="hearsay_or_draft")]})
    return sents


def _build_v4(dom: dict[str, Any], lang: str, idx: int) -> list[dict[str, Any]]:
    """V4a lexical negation (`lack` -> `have` pol=-1) + V4b exclusive condition & matching `C` observation."""
    parent, plural, sub, p0, p1 = dom["parent"], dom["plural"], dom["subtype"], dom["p0"], dom["p1"]
    cs, ct = dom["cond_subj"], dom["cond_text"]
    sents: list[dict[str, Any]] = []
    if lang == "ja":
        noun_a, prop_a = JA_ABSENT_TRAITS[idx % len(JA_ABSENT_TRAITS)]
        sents.append({"text": f"{sub}は{parent}の一変種ですが、{noun_a}は持ちません。", "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=sub, relation="is_a", object=parent, polarity=1),
                                _mk_fact(act="A", subject=sub, relation="property", object=prop_a, polarity=-1)]})
        excl = (idx % 4 != 3)
        if excl:
            txt_r = f"{parent}は、{cs}が{ct}という状況に限って、{p0}。"
        else:
            txt_r = f"{cs}が{ct}と、いつでも{parent}は{p0}。"
        sents.append({"text": txt_r, "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=parent, relation="property", object=p0, polarity=1,
                                         condition_exclusive=excl, condition_subject=cs, condition_text=ct)]})
        # Turn-1 observation `C` aligned to `<CS>`
        if idx % 2 == 0:
            sents.append({"text": f"追加情報です。今のところ{cs}は{_pred_to_ja_neg_polite(ct)}。", "reset_prev": True,
                          "facts": [_mk_fact(act="C", subject=cs, relation="none", object=ct, polarity=-1, is_condition_obs=True)]})
        else:
            sents.append({"text": f"ちょうど{cs}が{ct}状況になりました。", "reset_prev": True,
                          "facts": [_mk_fact(act="C", subject=cs, relation="none", object=ct, polarity=1, is_condition_obs=True)]})
        sents.append({"text": f"では今{parent}は{_pred_to_ja_pos_polite(p0)}か？", "reset_prev": False,
                      "facts": [_mk_fact(act="Q", subject=parent, relation="property", object=p0, polarity=0)]})
    else:
        sing = _singular_en(parent)
        noun_a, prop_a = EN_ABSENT_TRAITS[idx % len(EN_ABSENT_TRAITS)]
        # V4a lexical negation (`lacks <N>` -> `have <N>` pol=-1)
        if idx % 2 == 0:
            txt_a = f"{en_indef(sub)} is a variety of {sing}, though it lacks {noun_a} entirely."
        else:
            txt_a = f"{en_indef(sub)} is a kind of {sing}, except it has no {noun_a} at all."
        sents.append({"text": cap_first(txt_a), "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=sub, relation="is_a", object=sing, polarity=1),
                                _mk_fact(act="A", subject=sub, relation="property", object=prop_a, polarity=-1)]})
        # V4b exclusive condition (`!`) vs non-exclusive (`?`)
        excl = (idx % 4 != 3)
        cond_cl = _en_cond_clause(cs, ct)
        main_cl = f"{sing} {inflect_en_vp_3sg(p0)}" if not p0.startswith("be ") else f"{sing} {realize_en_be(p0, plural=False)}"
        if excl:
            txt_r = f"{cap_first(en_indef(main_cl).lstrip('a ').lstrip('an ')) if False else cap_first(main_cl)} only when {cond_cl}."
        else:
            txt_r = f"Whenever {cond_cl}, {main_cl}."
        sents.append({"text": txt_r, "reset_prev": True,
                      "facts": [_mk_fact(act="A", subject=sing, relation="property", object=p0, polarity=1,
                                         condition_exclusive=excl, condition_subject=cs, condition_text=ct)]})
        # Turn-1 observation `C` with subject `<CS>`
        if idx % 2 == 0:
            obs_s = (f"Right now {cs} {realize_en_be(ct, plural=False, neg=True)}." if ct.startswith("be ")
                     else f"Right now {cs} has failed to {ct}.")
            obs_p = -1
        else:
            obs_s = f"At the moment {cond_cl}."
            obs_p = 1
        sents.append({"text": obs_s, "reset_prev": True,
                      "facts": [_mk_fact(act="C", subject=cs, relation="none", object=ct, polarity=obs_p, is_condition_obs=True)]})
        q_p0 = f"So is {indef_or_it(sing)} {p0[3:]} now?" if p0.startswith("be ") else f"So does {en_indef(sing)} {p0} now?"
        sents.append({"text": q_p0, "reset_prev": False,
                      "facts": [_mk_fact(act="Q", subject=sing, relation="property", object=p0, polarity=0)]})
    return sents


def indef_or_it(s: str) -> str:
    return en_indef(s)


def _v4v_extra_check(mod: str, row: dict[str, Any]) -> tuple[bool, str]:
    """Module-specific structural invariants beyond `validate_passage`."""
    for s in row["sentences"]:
        txt = s["text"]
        fs = s["facts"]
        if mod == "V1":
            for f in fs:
                if f.get("act") == "Q" and f.get("relation") == "property":
                    pass
        if mod == "V2" and fs and fs[0].get("act") == "W":
            sub = fs[0].get("subject", "").lower()
            if "の" in sub or " of " in sub or "sap" in sub or "lattice" in sub:
                return False, f"v2_compound_w_subj:{sub}"
        if mod == "V3":
            for f in fs:
                sub = f.get("subject", "").lower()
                if "note" in sub or "記録" in sub or "観察" in sub:
                    return False, f"v3_meta_subj:{sub}"
        if mod == "V4":
            for f in fs:
                if "lack" in str(f.get("object", "")).lower() and int(f.get("polarity", 0)) == 1:
                    return False, "v4_lack_pol1"
    return True, "ok"


def build_v4v_supp(seed: int = 20261260, out_path: Path = OUT_DEFAULT, audit_path: Path = AUDIT_DEFAULT) -> dict[str, Any]:
    rng = random.Random(seed)
    tok = MinimalSubstitutionTokenizer.load(TOKENIZER_PATH)
    inp_v4 = ReadingInput(tok, max_prev=80, max_sent=128, max_out=288)
    dev_surfaces = collect_existing_dev_surfaces()
    unsealed_texts, eval_sw_names, _, common_blobs = load_unsealed_eval_refs_v4s()
    err_ngrams = load_error_trace_ngrams(common_blobs=common_blobs)
    resources = harvest_clean_resources(dev_surfaces, eval_sw_names)

    passages: list[dict[str, Any]] = []
    train_entities: set[str] = set()
    dev_entities: set[str] = set()
    rejects: Counter[str] = Counter()
    mod_lang_counts: Counter[tuple[str, str]] = Counter()
    split_counts: Counter[str] = Counter()

    for lang in ("ja", "en"):
        cards = list(resources["cards"][lang])
        u3_bs = list(resources["u3_bundles"][lang])
        props_by_cat = resources["props_by_cat"][lang]
        rng.shuffle(cards)
        rng.shuffle(u3_bs)
        # Partition cards & u3_bundles disjointly BEFORE synthesis
        dev_cards = cards[: max(14, len(cards) // 9)]
        train_cards = cards[max(14, len(cards) // 9) :]
        tr_names = {_stem_ent(c["parent"]) for c in train_cards}
        dev_cards = [c for c in dev_cards if _stem_ent(c["parent"]) not in tr_names]

        dev_u3 = u3_bs[: max(8, len(u3_bs) // 7)]
        train_u3 = u3_bs[max(8, len(u3_bs) // 7) :]
        tr_u3_names = {_stem_ent(c["parent"]) for c in train_u3}
        dev_u3 = [c for c in dev_u3 if _stem_ent(c["parent"]) not in tr_u3_names]

        tasks = []
        for mod, q in MODULE_QUOTAS.items():
            n_dv = max(3, round(q * 0.10))
            n_tr = q - n_dv
            tasks.extend((mod, False, k) for k in range(n_tr))
            tasks.extend((mod, True, k) for k in range(n_dv))

        tr_idx = dv_idx = u3_tr_idx = u3_dv_idx = 0
        specs_tr = JA_SPECIMENS if lang == "ja" else EN_SPECIMENS
        specs_dv = JA_SPECIMENS_DEV if lang == "ja" else EN_SPECIMENS_DEV

        for seq_i, (mod, want_dev, local_k) in enumerate(tasks):
            specs = specs_dv if want_dev else specs_tr
            pool_src = (dev_u3 if want_dev else train_u3) if mod == "V4" else (dev_cards if want_dev else train_cards)
            built = False
            for attempt in range(60):
                if mod == "V4":
                    if want_dev:
                        c = pool_src[(u3_dv_idx + attempt) % len(pool_src)]
                        u3_dv_idx += 1
                    else:
                        c = pool_src[(u3_tr_idx + attempt) % len(pool_src)]
                        u3_tr_idx += 1
                else:
                    if want_dev:
                        c = pool_src[(dv_idx + attempt) % len(pool_src)]
                        dv_idx += 1
                    else:
                        c = pool_src[(tr_idx + attempt) % len(pool_src)]
                        tr_idx += 1
                parent = c["parent"]
                if "@" in parent or parent.strip() in ("-", "?", PREV_SUBJ):
                    continue
                plural = c["plural"]
                src_cat = c["src_cat"]
                cat_pool = props_by_cat.get(src_cat, [])
                own = c["own_props"]
                p0 = own[0]
                alt = [p for p in own[1:] + cat_pool if p != p0]
                if not alt:
                    continue
                p1 = alt[(seq_i + attempt) % len(alt)]
                subtype = _mk_compound_subtype(parent, lang, rng, eval_sw_names | dev_surfaces, dev_surfaces)
                if not subtype or "@" in subtype or subtype.strip() == _singular_en(parent):
                    continue
                ind1 = specs[(seq_i + attempt) % len(specs)]
                ind2 = specs[(seq_i + attempt + 1) % len(specs)]
                if ind1 == ind2:
                    continue
                ent_stems = {_stem_ent(parent), _stem_ent(plural), _stem_ent(subtype), _stem_ent(ind1), _stem_ent(ind2)}
                if ent_stems & (dev_entities if not want_dev else train_entities):
                    continue
                dom = {
                    "parent": parent, "plural": plural, "subtype": subtype, "p0": p0, "p1": p1,
                    "cond_subj": c.get("cond_subj", ""), "cond_text": c.get("cond_text", ""),
                    "ind1": ind1, "ind2": ind2,
                }
                if mod == "V1":
                    raw = _build_v1(dom, lang, seq_i + attempt)
                elif mod == "V2":
                    raw = _build_v2(dom, lang, seq_i + attempt)
                elif mod == "V3":
                    raw = _build_v3(dom, lang, seq_i + attempt)
                else:
                    raw = _build_v4(dom, lang, seq_i + attempt)
                sents_out = [
                    {
                        "text": s["text"], "len_bucket": _len_bucket(tok, s["text"]), "facts": s["facts"],
                        "speaker": "user", "style": "dialogue", "reset_prev": bool(s.get("reset_prev", True)),
                    }
                    for s in raw
                ]
                pid = pick_pid(f"rv4v_{mod.lower()}_{lang}_{local_k:02d}", want_dev=want_dev)
                row = {
                    "passage_id": pid, "lang": lang, "mode": MODULE_NAMES[mod], "module": mod,
                    "world_archetype": "taxonomy" if mod == "V1" else ("conditional_obs" if mod == "V4" else "epistemic"),
                    "name_kind": "corpus_harvested", "category": src_cat, "sentences": sents_out,
                }
                loc_names = [parent, plural, subtype, ind1, ind2, c.get("cond_subj", "")]
                ok, why = validate_passage(row, tok, inp_v4, err_ngrams, unsealed_texts, common_blobs, eval_sw_names, loc_names, dev_surfaces=dev_surfaces)
                if ok:
                    ok2, why2 = _v4v_extra_check(mod, row)
                    if not ok2:
                        ok, why = False, why2
                if ok:
                    passages.append(row)
                    mod_lang_counts[(mod, lang)] += 1
                    split_counts["dev" if want_dev else "train"] += 1
                    (dev_entities if want_dev else train_entities).update(ent_stems)
                    built = True
                    break
                rejects[why] += 1
            if not built:
                raise RuntimeError(f"Failed {mod}/{lang}/{local_k} (dev={want_dev}); rejects={rejects.most_common(8)}")

    passages.sort(key=lambda r: r["passage_id"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in passages:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    from scripts.train_reading_extractor import load_examples

    v4s_9 = [DATA_DIR / fn for fn in (SECONDARY_HARVEST_FILES + PRIORITY_HARVEST_FILES)]
    tr_new, dv_new = load_examples(v4s_9 + [out_path], canonicalize_prev=True)
    pid_to_mod = {r["passage_id"]: r["module"] for r in passages}
    mod_sents = Counter(pid_to_mod[e["pid"]] for e in tr_new if e["src"] == out_path.stem)
    audit = {
        "seed": seed, "passages_total": len(passages), "sentences_total": sum(len(r["sentences"]) for r in passages),
        "split_passages": dict(split_counts),
        "module_lang_passages": {f"{m}_{lg}": int(c) for (m, lg), c in sorted(mod_lang_counts.items())},
        "train_dev_entity_overlap": len(train_entities & dev_entities),
        "dev_surfaces_excluded": len(dev_surfaces),
        "rejects": dict(rejects),
        "v4v_raw_train_sents": sum(mod_sents.values()),
        "v4v_raw_dev_sents": sum(1 for e in dv_new if e["src"] == out_path.stem),
        "v4v_module_train_sents": dict(sorted(mod_sents.items())),
        "tr_new_total": len(tr_new),
        "dv_new_total": len(dv_new),
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return audit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261260)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--audit", type=Path, default=AUDIT_DEFAULT)
    a = ap.parse_args()
    build_v4v_supp(seed=a.seed, out_path=a.out, audit_path=a.audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
