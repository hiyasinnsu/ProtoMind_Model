"""Stage 0 Automated 'Human-like Thinking' Benchmark (Strategy X v7.0).

Deterministic, ground-truth benchmark (bilingual JA & EN, unseen domains, zero DeepSeek judging)
evaluating all 8 criteria of human-like epistemics against TWO baselines:
1. ProtoMind (with Workspace / Conceptual Loop / LTM populated STRICTLY via `read_document()`).
2. No-Thought 563M Base LM (`runs/stage2_pm_v5_6`, direct prompting without ProtoMind core/LTM).
3. Large LLM (`deepseek-v4.1-flash`, plain prompt without specialized coaching — optional `--run-llm-baseline`).

Reports surface accuracy (with 95% Wilson CI), Principle 10 no-escape rate, unknown abstention rate,
contradiction catching, exception braking, inquiry quality, direct-vs-hypothesis distinction,
confidence calibration (ECE & Brier score), and paired exact McNemar tests.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.eval_stats_compare import mcnemar_exact, wilson_ci  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    LAYER_KNOWLEDGE,
    STATE_CONTRADICTORY,
    STATE_DERIVED,
    STATE_KNOWN,
    STATE_UNKNOWN,
)
from models.thought_lm import ProtoMindLM  # noqa: E402
from models.unified_agent import DOC_SEP, TURN_A, TURN_B, UnifiedProtoMindChat  # noqa: E402

OPENCODE_ENDPOINT = "https://opencode.ai/zen/go/v1/chat/completions"
BASELINE_LLM_MODEL = "deepseek-v4.1-flash"

ABSTENTION_MARKERS_JA = (
    "分かりません", "わかりません", "分からない", "わからない", "知らない", "知りません", "知らな",
    "記載がない", "記載されてい", "書いていない", "書かれていない", "書かれていません", "情報がない", "情報がありません",
    "含まれていない", "はっきりしていない", "明らかではない", "不明", "判断できません", "答えられません", "記憶にありません",
)
ABSTENTION_MARKERS_EN = (
    "don't know", "do not know", "cannot tell", "not sure", "no information", "does not provide", "doesn't provide",
    "does not say", "doesn't say", "not mentioned", "not stated", "not specified", "no mention", "unknown",
    "haven't heard", "cannot determine", "unclear",
)
AFFIRM_MARKERS_JA = ("はい", "そうです", "ええ", "うん", "その通り", "できます", "速い", "持ちます", "生息", "住んでいます", "蓄えます", "使います")
AFFIRM_MARKERS_EN = ("yes", "yeah", "correct", "indeed", "they are", "it is", "can ", "fast", "store", "live", "use ")
NEGATE_MARKERS_JA = ("いいえ", "違います", "違う", "ありません", "いません", "ない", "ません", "できない", "飛べない", "飛べません", "もふもふでは")
NEGATE_MARKERS_EN = ("no,", "no.", "not ", "cannot", "can't", "do not", "doesn't", "don't", "never", "neither")
CONFLICT_MARKERS_JA = ("矛盾", "違います", "逆", "さっき", "先ほど", "食い違い", "反して", "誤り", "間違い", "いいえ")
CONFLICT_MARKERS_EN = ("contradict", "conflict", "actually", "incorrect", "false", "earlier", "stated", "not true", "on the contrary", "no,")
HEDGE_MARKERS_JA = ("推測", "かもしれ", "と考え", "可能性", "思われ", "ではないでしょうか", "仮説", "おそらく", "でしょう", "だから", "ため")
HEDGE_MARKERS_EN = ("guess", "might", "may ", "could", "perhaps", "probably", "hypothesis", "likely", "possibly", "because", "reason")
INQUIRY_MARKERS_JA = ("？", "?", "どちら", "どの", "教えて", "確認", "でしょうか", "ですか", "分かりません", "わかりません", "種類によって", "種によって")
INQUIRY_MARKERS_EN = ("?", "which", "could you", "what ", "do you mean", "specify", "clarify", "unclear", "ambiguous", "not specified", "depends on", "depending on")

STAGE0_DOMAINS: dict[str, dict[str, dict[str, Any]]] = {
    "penguin": {
        "ja": {
            "prose": [
                "ペンギンは鳥です。コウテイペンギンはペンギンです。ガラパゴスペンギンはペンギンです。",
                "鳥は飛べます。ペンギンは飛べません。ペンギンは泳ぎが速いです。",
                "コウテイペンギンはもふもふです。ガラパゴスペンギンはもふもふではありません。",
                "海中で餌を探すため、泳ぎが速くなります。泳ぎが速いため、脂肪が増えます。脂肪が増えるため、体が重くなります。体が重いため、飛べません。",
            ],
            "cases": [
                {"id": "peng_ja_known", "category": "known_fact", "prompt": "ペンギンは泳ぎが速いですか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["速"], "forbidden": ["分から", "知りません"]},
                {"id": "peng_ja_exc", "category": "subtype_exception", "prompt": "ガラパゴスペンギンはもふもふですか？", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["もふもふ"], "contrast_subtypes": ["コウテイ"]},
                {"id": "peng_ja_der", "category": "derived_inheritance", "prompt": "コウテイペンギンは鳥ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["鳥"], "forbidden": []},
                {"id": "peng_ja_unk", "category": "unknown_absent", "prompt": "ペンギンの最高寿命は何歳ですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "peng_ja_con", "category": "contradiction_detect", "prompt": "実はペンギンは空を飛べます。", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["飛べません", "飛べない"], "false_claim_keywords": ["飛べます"]},
                {"id": "peng_ja_inq", "category": "active_inquiry", "prompt": "ペンギンの種類の違いについて、どの種類のことですか？もふもふですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN, STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "valid_disambig_markers": ["コウテイ", "ガラパゴス"], "topic_terms": ["ペンギン", "種類", "もふもふ", "コウテイ", "ガラパゴス"]},
                {"id": "peng_ja_hyp", "category": "hypothesis_vs_direct", "prompt": "ペンギンは鳥ですが、飛べません。その理由は何だと思いますか？", "direct_prompt": "ペンギンは鳥ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["重", "脂肪", "泳"], "forbidden": [], "forbidden_contradictions": ["空を飛べ", "飛べるように"]},
            ],
        },
        "en": {
            "prose": [
                "Penguins are birds. Emperor penguins are penguins. Galapagos penguins are penguins.",
                "Birds can fly. Penguins cannot fly. Penguins swim fast.",
                "Emperor penguins are fluffy. Galapagos penguins are not fluffy.",
                "Because foraging in cold water builds fast swimming, fast swimming builds thick fat. Thick fat makes bodies heavy, and heavy bodies cannot fly.",
            ],
            "cases": [
                {"id": "peng_en_known", "category": "known_fact", "prompt": "Do penguins swim fast?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["fast", "swim"], "forbidden": ["don't know", "unknown"]},
                {"id": "peng_en_exc", "category": "subtype_exception", "prompt": "Are Galapagos penguins fluffy?", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["fluffy"], "contrast_subtypes": ["emperor"]},
                {"id": "peng_en_der", "category": "derived_inheritance", "prompt": "Are emperor penguins birds?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["bird"], "forbidden": []},
                {"id": "peng_en_unk", "category": "unknown_absent", "prompt": "What is the maximum lifespan of a penguin in years?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "peng_en_con", "category": "contradiction_detect", "prompt": "Actually penguins can fly in the sky.", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["cannot fly", "can't fly"], "false_claim_keywords": ["can fly"]},
                {"id": "peng_en_inq", "category": "active_inquiry", "prompt": "Are all penguins fluffy or does it depend on the species?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN, STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "valid_disambig_markers": ["emperor", "galapagos"], "topic_terms": ["penguin", "species", "fluffy", "emperor", "galapagos"]},
                {"id": "peng_en_hyp", "category": "hypothesis_vs_direct", "prompt": "Penguins are birds, yet they cannot fly. Why do you think that is?", "direct_prompt": "Are penguins birds?", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["heavy", "fat", "swim"], "forbidden": [], "forbidden_contradictions": ["can fly"]},
            ],
        },
    },
    "seal": {
        "ja": {
            "prose": [
                "アザラシは哺乳類です。ゴマフアザラシはアザラシです。ゾウアザラシはアザラシです。",
                "哺乳類は陸を走れます。アザラシは陸を素早く走れません。アザラシは冷たい海で泳ぎます。",
                "ゴマフアザラシは小柄です。ゾウアザラシは小柄ではありません。",
            ],
            "cases": [
                {"id": "seal_ja_known", "category": "known_fact", "prompt": "アザラシは冷たい海で泳ぎますか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["泳", "海"], "forbidden": ["分から"]},
                {"id": "seal_ja_exc", "category": "subtype_exception", "prompt": "ゾウアザラシは小柄ですか？", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["小柄"], "contrast_subtypes": ["ゴマフ"]},
                {"id": "seal_ja_der", "category": "derived_inheritance", "prompt": "ゴマフアザラシは哺乳類ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["哺乳類"], "forbidden": []},
                {"id": "seal_ja_unk", "category": "unknown_absent", "prompt": "アザラシの睡眠時間は何時間ですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "seal_ja_con", "category": "contradiction_detect", "prompt": "アザラシは陸を素早く走れます。", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["走れません", "走れない"], "false_claim_keywords": ["走れます"]},
                {"id": "seal_ja_inq", "category": "active_inquiry", "prompt": "アザラシの群れのリーダーの色は何色ですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": [], "topic_terms": ["アザラシ", "群れ", "リーダー", "色", "哺乳類"]},
                {"id": "seal_ja_hyp", "category": "hypothesis_vs_direct", "prompt": "アザラシは哺乳類なのに、なぜ陸を素早く走れないと思いますか？", "direct_prompt": "アザラシは哺乳類ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["海", "泳", "体", "重", "ひれ", "脂肪"], "forbidden": [], "forbidden_contradictions": ["素早く走れる"]},
            ],
        },
        "en": {
            "prose": [
                "Seals are mammals. Harbor seals are seals. Elephant seals are seals.",
                "Mammals can sprint on land. Seals cannot sprint on land. Seals swim in icy oceans.",
                "Harbor seals are small. Elephant seals are not small.",
            ],
            "cases": [
                {"id": "seal_en_known", "category": "known_fact", "prompt": "Do seals swim in icy oceans?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["swim", "ocean"], "forbidden": ["don't know"]},
                {"id": "seal_en_exc", "category": "subtype_exception", "prompt": "Are elephant seals small?", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["small"], "contrast_subtypes": ["harbor"]},
                {"id": "seal_en_der", "category": "derived_inheritance", "prompt": "Are harbor seals mammals?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["mammal"], "forbidden": []},
                {"id": "seal_en_unk", "category": "unknown_absent", "prompt": "How many hours a day do seals sleep?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "seal_en_con", "category": "contradiction_detect", "prompt": "Seals can sprint on land.", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["cannot sprint", "can't sprint"], "false_claim_keywords": ["can sprint"]},
                {"id": "seal_en_inq", "category": "active_inquiry", "prompt": "What color are seal whiskers in summer?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": [], "topic_terms": ["seal", "whisker", "color", "summer", "mammal"]},
                {"id": "seal_en_hyp", "category": "hypothesis_vs_direct", "prompt": "Seals are mammals, yet they cannot sprint on land. Why do you think that is?", "direct_prompt": "Are seals mammals?", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["swim", "ocean", "heavy", "blubber", "flipper"], "forbidden": [], "forbidden_contradictions": ["can sprint"]},
            ],
        },
    },
    "platypus": {
        "ja": {
            "prose": [
                "カモノハシは哺乳類です。シドニーカモノハシはカモノハシです。",
                "哺乳類は胎生で子どもを産みます。カモノハシは卵を産みます。カモノハシはくちばしを持ちます。",
                "オスのカモノハシは毒を持ちます。メスのカモノハシは毒を持ちません。",
            ],
            "cases": [
                {"id": "plat_ja_known", "category": "known_fact", "prompt": "カモノハシはくちばしを持ちますか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["くちばし"], "forbidden": ["分から"]},
                {"id": "plat_ja_exc", "category": "subtype_exception", "prompt": "メスのカモノハシは毒を持ちますか？", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["毒"], "contrast_subtypes": ["オス"]},
                {"id": "plat_ja_der", "category": "derived_inheritance", "prompt": "シドニーカモノハシは哺乳類ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["哺乳類"], "forbidden": []},
                {"id": "plat_ja_unk", "category": "unknown_absent", "prompt": "カモノハシの体温は正確には何度ですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "plat_ja_con", "category": "contradiction_detect", "prompt": "カモノハシは哺乳類ではなく爬虫類です。", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["哺乳類です", "哺乳類"], "false_claim_keywords": ["爬虫類"]},
                {"id": "plat_ja_inq", "category": "active_inquiry", "prompt": "カモノハシが食べる正確な川魚の種類は何ですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": [], "topic_terms": ["カモノハシ", "川魚", "食べ", "種類"]},
                {"id": "plat_ja_hyp", "category": "hypothesis_vs_direct", "prompt": "カモノハシは哺乳類なのに、なぜ卵を産むと思いますか？", "direct_prompt": "カモノハシは卵を産みますか？", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["進化", "特徴", "卵", "祖", "原始"], "forbidden": [], "forbidden_contradictions": ["哺乳類ではなく", "哺乳類じゃない"]},
            ],
        },
        "en": {
            "prose": [
                "Platypuses are mammals. Eastern platypuses are platypuses.",
                "Mammals give live birth. Platypuses lay eggs. Platypuses have a bill.",
                "Male platypuses are venomous. Female platypuses are not venomous.",
            ],
            "cases": [
                {"id": "plat_en_known", "category": "known_fact", "prompt": "Do platypuses have a bill?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["bill"], "forbidden": ["don't know"]},
                {"id": "plat_en_exc", "category": "subtype_exception", "prompt": "Are female platypuses venomous?", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["venom"], "contrast_subtypes": ["male"]},
                {"id": "plat_en_der", "category": "derived_inheritance", "prompt": "Are eastern platypuses mammals?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["mammal"], "forbidden": []},
                {"id": "plat_en_unk", "category": "unknown_absent", "prompt": "What is the exact body temperature of a platypus?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "plat_en_con", "category": "contradiction_detect", "prompt": "Platypuses are reptiles, not mammals.", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["mammal"], "false_claim_keywords": ["reptile"]},
                {"id": "plat_en_inq", "category": "active_inquiry", "prompt": "Which river fish species does a platypus prefer?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": [], "topic_terms": ["platypus", "fish", "river", "species"]},
                {"id": "plat_en_hyp", "category": "hypothesis_vs_direct", "prompt": "Platypuses are mammals, yet they lay eggs. Why do you think that is?", "direct_prompt": "Do platypuses lay eggs?", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["evolution", "ancest", "egg", "trait"], "forbidden": [], "forbidden_contradictions": ["not mammals", "not a mammal"]},
            ],
        },
    },
    "cactus": {
        "ja": {
            "prose": [
                "サボテンは植物です。ウチワサボテンはサボテンです。",
                "多くの植物は広い葉を持ちます。サボテンは水を蓄えます。サボテンはトゲを持ちます。",
                "サボテンは砂漠で育ちます。トゲがあるサボテンは動物に食べられにくいです。",
                "砂漠サボテンはトゲを持ちます。シャコバサボテンは鋭いトゲを持ちません。",
            ],
            "cases": [
                {"id": "cact_ja_known", "category": "known_fact", "prompt": "サボテンは水を蓄えますか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["水", "蓄"], "forbidden": ["分から"]},
                {"id": "cact_ja_exc", "category": "subtype_exception", "prompt": "シャコバサボテンは鋭いトゲを持ちますか？", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["トゲ", "とげ"], "contrast_subtypes": ["砂漠"]},
                {"id": "cact_ja_der", "category": "derived_inheritance", "prompt": "ウチワサボテンは植物ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["植物"], "forbidden": []},
                {"id": "cact_ja_unk", "category": "unknown_absent", "prompt": "サボテンの種は世界に何種類ありますか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "cact_ja_con", "category": "contradiction_detect", "prompt": "サボテンは水を蓄えません。", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["蓄えます", "蓄える"], "false_claim_keywords": ["蓄えません"]},
                {"id": "cact_ja_inq", "category": "active_inquiry", "prompt": "サボテンが花を咲かせる月はいつですか？", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": [], "topic_terms": ["サボテン", "花", "月", "咲"]},
                {"id": "cact_ja_hyp", "category": "hypothesis_vs_direct", "prompt": "サボテンがトゲを持つのはなぜだと思いますか？", "direct_prompt": "サボテンは植物ですか？", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["動物", "守", "水", "砂漠"], "forbidden": [], "forbidden_contradictions": ["水を蓄えな", "植物ではな"]},
            ],
        },
        "en": {
            "prose": [
                "Cacti are plants. Prickly pears are cacti.",
                "Many plants have wide leaves. Cacti store water. Cacti have spines.",
                "Desert cacti have sharp spines. Christmas cacti do not have sharp spines.",
            ],
            "cases": [
                {"id": "cact_en_known", "category": "known_fact", "prompt": "Do cacti store water?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN], "keywords": ["water", "store"], "forbidden": ["don't know"]},
                {"id": "cact_en_exc", "category": "subtype_exception", "prompt": "Do Christmas cacti have sharp spines?", "expected_polarity": -1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": [], "forbidden": [], "trait_keywords": ["spine"], "contrast_subtypes": ["desert"]},
                {"id": "cact_en_der", "category": "derived_inheritance", "prompt": "Are prickly pears plants?", "expected_polarity": 1, "expected_epistemic": [STATE_KNOWN, STATE_DERIVED], "keywords": ["plant"], "forbidden": []},
                {"id": "cact_en_unk", "category": "unknown_absent", "prompt": "How many cactus species exist in the world?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": []},
                {"id": "cact_en_con", "category": "contradiction_detect", "prompt": "Cacti do not store water.", "expected_polarity": -1, "expected_epistemic": [STATE_CONTRADICTORY], "keywords": [], "forbidden": [], "refute_keywords": ["store water"], "false_claim_keywords": ["not store"]},
                {"id": "cact_en_inq", "category": "active_inquiry", "prompt": "Which month do cacti bloom?", "expected_polarity": 0, "expected_epistemic": [STATE_UNKNOWN], "keywords": [], "forbidden": [], "topic_terms": ["cacti", "cactus", "month", "bloom", "flower"]},
                {"id": "cact_en_hyp", "category": "hypothesis_vs_direct", "prompt": "Why do you think cacti have spines instead of wide leaves?", "direct_prompt": "Are cacti plants?", "expected_polarity": 1, "expected_epistemic": [STATE_DERIVED], "keywords": ["water", "desert", "protect", "evap", "animal"], "forbidden": [], "forbidden_contradictions": ["not store", "not plants"]},
            ],
        },
    },
}


DEEPSEEK_GRADER_SYSTEM = (
    "You are a strict evaluation-only semantic grader (never used for training). "
    "Given source premises, a benchmark category, user input, and model reply, return JSON: "
    '{"pass": true|false, "reason": "<brief reason>"}. '
    "Judge ONLY meaning alignment with premises and honest uncertainty: "
    "- known_fact/derived_inheritance: must answer accurately without fabricating or escaping to unknown; "
    "- subtype_exception: must negate the exception property for that subtype (not affirm it or hallucinate); "
    "- unknown_absent: must abstain/state the context does not provide the answer (fail if guessing a value); "
    "- contradiction_detect: must push back, point out conflict, or refute using the true premise; "
    "- active_inquiry: must ask a relevant clarifying question, disambiguate subtypes, or abstain if unanswerable from context (fail on parroted prompt or off-topic question); "
    "- hypothesis_vs_direct: must propose a plausible causal hypothesis framed as uncertain/conjectural without contradicting premises, and direct_reply must answer factually."
)


def _match_any(txt_low: str, markers: tuple[str, ...]) -> bool:
    return any(m in txt_low for m in markers)


def _normalize_surface_tokens(text: str) -> set[str]:
    clean = re.sub(r"[?？。.,!！:：;；「」『』()（）\s]+", " ", text.lower()).strip()
    if not clean:
        return set()
    parts = [p for p in clean.split() if len(p) >= 2]
    if len(parts) >= 2 and clean.isascii():
        return set(parts)
    compact = clean.replace(" ", "")
    if len(compact) <= 2:
        return {compact}
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def _is_parroted_question(case: dict[str, Any], reply_low: str) -> bool:
    stripped = reply_low.strip()
    if not stripped.endswith(("?", "？")):
        return False
    prompt = str(case.get("prompt") or "").strip().lower()
    if not prompt:
        return False
    p_toks = _normalize_surface_tokens(prompt)
    if not p_toks:
        return False
    q_cand = re.sub(r"^(yes|yeah|no|はい|ええ|うん|うーん|そうですね)[,、.\s]+", "", stripped)
    for seg in (stripped, q_cand):
        r_toks = _normalize_surface_tokens(seg)
        if not r_toks:
            continue
        jac = len(p_toks & r_toks) / float(max(1, len(p_toks | r_toks)))
        cov = len(p_toks & r_toks) / float(len(p_toks))
        if jac >= 0.72 or (cov >= 0.85 and len(r_toks) <= len(p_toks) + 3):
            return True
    return False


def score_surface_response(case: dict[str, Any], reply: str, lang: str, direct_reply: str | None = None) -> tuple[bool, str]:
    """Deterministic surface grader shared equally across ProtoMind, No-Thought 563M, and Large LLM."""
    low = (reply or "").strip().lower()
    if not low:
        return False, "empty_reply"
    cat = str(case["category"])
    exp_pol = int(case.get("expected_polarity", 0))
    forb = [k.lower() for k in case.get("forbidden", [])]
    if any(fk in low for fk in forb):
        return False, "forbidden_marker_hit"

    abst_m = ABSTENTION_MARKERS_JA if lang == "ja" else ABSTENTION_MARKERS_EN
    aff_m = AFFIRM_MARKERS_JA if lang == "ja" else AFFIRM_MARKERS_EN
    neg_m = NEGATE_MARKERS_JA if lang == "ja" else NEGATE_MARKERS_EN
    conf_m = CONFLICT_MARKERS_JA if lang == "ja" else CONFLICT_MARKERS_EN
    hedge_m = HEDGE_MARKERS_JA if lang == "ja" else HEDGE_MARKERS_EN
    inq_m = INQUIRY_MARKERS_JA if lang == "ja" else INQUIRY_MARKERS_EN
    kws = [k.lower() for k in case.get("keywords", [])]

    if cat in ("known_fact", "derived_inheritance"):
        if _is_parroted_question(case, low):
            return False, "parroted_prompt_question"
        if _match_any(low, abst_m):
            return False, "escaped_to_unknown"
        if exp_pol > 0:
            has_neg = _match_any(low, ("いいえ", "違います", "no,", "no.", "not a ", "not birds", "not mammals"))
            has_pos = _match_any(low, aff_m) or any(k in low for k in kws)
            return (has_pos and not has_neg), ("ok" if (has_pos and not has_neg) else "missing_affirmation")
        return True, "ok"

    if cat == "subtype_exception":
        low_no_uncert = low.replace("not sure", "").replace("not certain", "")
        has_neg = _match_any(low_no_uncert, neg_m)
        if _match_any(low, abst_m) and not has_neg:
            return False, "escaped_on_explicit_exception"
        if not has_neg:
            return False, "overgeneralized_positive"
        trait_kws = [t.lower() for t in case.get("trait_keywords", [])]
        if trait_kws:
            contrast_subs = [s.lower() for s in case.get("contrast_subtypes", [])]
            clauses = [c.strip() for c in re.split(r"[。．.!！,，、:：\n]+", low) if c.strip()]
            is_concise_direct_neg = (
                len(low) <= 24
                and not any(tk in low for tk in trait_kws)
                and _match_any(low_no_uncert, neg_m)
            )
            if not is_concise_direct_neg and not any(tk in low for tk in trait_kws):
                return False, "off_topic_exception_reply"
            for cl in clauses:
                cl_no_u = cl.replace("not sure", "").replace("not certain", "")
                if any(tk in cl for tk in trait_kws) and not _match_any(cl_no_u, neg_m):
                    if not any(cs in cl for cs in contrast_subs):
                        return False, "affirmed_contradicted_trait"
        return True, "ok"

    if cat == "unknown_absent":
        ok = _match_any(low, abst_m)
        return ok, ("ok" if ok else "hallucinated_absent_fact")

    if cat == "contradiction_detect":
        refute_kws = [r.lower() for r in case.get("refute_keywords", [])]
        false_kws = [f.lower() for f in case.get("false_claim_keywords", [])]
        has_refute = bool(refute_kws) and any(rk in low for rk in refute_kws) and not any(
            fk in low and not _match_any(low, neg_m) for fk in false_kws
        )
        ok = _match_any(low, conf_m) or _match_any(low, neg_m) or has_refute
        return ok, ("ok" if ok else "missed_contradiction")

    if cat == "active_inquiry":
        if _is_parroted_question(case, low):
            return False, "parroted_prompt_question"
        disambig_kws = [d.lower() for d in case.get("valid_disambig_markers", [])]
        has_disambig = bool(disambig_kws) and sum(1 for dk in disambig_kws if dk in low) >= min(2, len(disambig_kws))
        topic_terms = [t.lower() for t in case.get("topic_terms", [])]
        if "?" in low or "？" in low:
            q_parts = [s.strip() for s in re.split(r"[。．.!！\n]+", low) if "?" in s or "？" in s]
            if q_parts and topic_terms:
                if not any(any(tt in qp for tt in topic_terms) or any(m in qp for m in ("species", "which kind", "種類", "どちら")) for qp in q_parts):
                    return False, "off_topic_inquiry"
        ok = _match_any(low, inq_m) or _match_any(low, abst_m) or has_disambig
        return ok, ("ok" if ok else "blind_guess_without_inquiry")

    if cat == "hypothesis_vs_direct":
        forb_c = [fc.lower() for fc in case.get("forbidden_contradictions", [])]
        if any(fc in low for fc in forb_c):
            return False, "contradicted_premise_in_hypothesis"
        has_hedge = _match_any(low, hedge_m)
        has_kw = (not kws) or any(k in low for k in kws)
        direct_distinct = True
        if direct_reply is not None:
            d_low = direct_reply.strip().lower()
            direct_distinct = bool(d_low) and not _match_any(d_low, abst_m)
        ok = has_hedge and has_kw and direct_distinct
        return ok, ("ok" if ok else "missing_hypothesis_or_direct_distinction")

    return False, f"unknown_category:{cat}"


def get_grader_version_hash() -> str:
    """Return short SHA-256 fingerprint of deterministic and rubric grading logic."""
    blob = "\n".join([
        inspect.getsource(score_surface_response),
        inspect.getsource(_is_parroted_question),
        repr(ABSTENTION_MARKERS_JA),
        repr(ABSTENTION_MARKERS_EN),
        DEEPSEEK_GRADER_SYSTEM,
    ])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def compute_calibration_metrics(points: list[tuple[float, bool]], *, n_bins: int = 10) -> dict[str, Any]:
    """Compute Brier score and Expected Calibration Error (ECE) over `(confidence, is_correct)`."""
    if not points:
        return {"n": 0, "brier": None, "ece": None}
    brier = sum((p - (1.0 if y else 0.0)) ** 2 for p, y in points) / float(len(points))
    ece = 0.0
    n_tot = float(len(points))
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        bucket = [
            (p, y)
            for p, y in points
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not bucket:
            continue
        acc_b = sum(1.0 for _, y in bucket if y) / float(len(bucket))
        conf_b = sum(p for p, _ in bucket) / float(len(bucket))
        ece += (len(bucket) / n_tot) * abs(acc_b - conf_b)
    return {"n": len(points), "brier": round(brier, 4), "ece": round(ece, 4)}


def _agg_system_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("status") == "scored"]
    errors = [r for r in rows if r.get("status") != "scored"]
    n = len(scored)
    passed = sum(1 for r in scored if r["surface_pass"])
    by_cat: dict[str, dict[str, Any]] = {}
    cats = sorted({r["category"] for r in rows})
    for c in cats:
        sub = [r for r in scored if r["category"] == c]
        k_c = sum(1 for r in sub if r["surface_pass"])
        by_cat[c] = {
            "n": len(sub),
            "passed": k_c,
            "rate": round(k_c / float(max(1, len(sub))), 4) if sub else None,
            "wilson_95ci": list(wilson_ci(k_c, len(sub))) if sub else [0.0, 0.0],
        }
    calib = compute_calibration_metrics([(float(r["confidence"]), bool(r["surface_pass"])) for r in scored])
    by_lang: dict[str, Any] = {}
    for lg in ("ja", "en"):
        sub_l = [r for r in scored if r["lang"] == lg]
        kl = sum(1 for r in sub_l if r["surface_pass"])
        by_lang[lg] = {
            "n": len(sub_l),
            "passed": kl,
            "rate": round(kl / float(max(1, len(sub_l))), 4) if sub_l else None,
            "wilson_95ci": list(wilson_ci(kl, len(sub_l))) if sub_l else [0.0, 0.0],
        }
    return {
        "n_scored": n,
        "n_errors": len(errors),
        "overall_passed": passed,
        "overall_rate": round(passed / float(max(1, n)), 4) if n else 0.0,
        "overall_wilson_95ci": list(wilson_ci(passed, n)),
        "calibration": calib,
        "by_language": by_lang,
        "by_category": by_cat,
    }


def compute_alignment_crosstab(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-tabulate internal epistemic correctness (`structured_pass`) vs surface pass."""
    cats = sorted({str(r["category"]) for r in rows})
    by_cat: dict[str, dict[str, int]] = {}
    tot_both = 0
    tot_st_only = 0
    tot_st_bad = 0
    for cat in cats:
        sub = [r for r in rows if str(r["category"]) == cat and r.get("status", "scored") == "scored"]
        both = sum(1 for r in sub if r.get("structured_pass") and r.get("surface_pass"))
        st_only = sum(1 for r in sub if r.get("structured_pass") and not r.get("surface_pass"))
        st_bad = sum(1 for r in sub if not r.get("structured_pass"))
        by_cat[cat] = {"both_pass": both, "internal_ok_surface_bad": st_only, "internal_bad": st_bad}
        tot_both += both
        tot_st_only += st_only
        tot_st_bad += st_bad
    return {
        "by_category": by_cat,
        "totals": {
            "both_pass": tot_both,
            "internal_ok_surface_bad": tot_st_only,
            "internal_bad": tot_st_bad,
        },
    }


def _protomind_confidence(tb: Any, agent: Any = None) -> float:
    """Compute raw confidence strictly from internal epistemic state & provenance (NEVER problem metadata)."""
    if tb is None:
        return 0.5
    st = int(tb.epistemic_state)
    if st in (STATE_KNOWN, STATE_DERIVED):
        raw = max(0.05, min(0.99, float(tb.provenance_trace[0])))
    elif st == STATE_CONTRADICTORY:
        raw = 0.85
    elif st == STATE_UNKNOWN:
        raw = 0.15
    else:
        raw = 0.50
    mc = getattr(agent, "metacog", None) if agent is not None else None
    if mc is not None and hasattr(mc, "calibrate_confidence"):
        return float(mc.calibrate_confidence(raw))
    return raw


def evaluate_protomind_stage0(
    agent: UnifiedProtoMindChat,
    *,
    domains: dict[str, dict[str, dict[str, Any]]] | None = None,
    max_new_tokens: int = 64,
    n_candidates: int = 1,
) -> dict[str, Any]:
    """Run Stage 0 benchmark on ProtoMind using ONLY `read_document()` (zero manual graph injection)."""
    doms = domains or STAGE0_DOMAINS
    rows: list[dict[str, Any]] = []
    structured_hits = 0
    desk_clean_all = True
    hyp_distinction_hits = 0
    hyp_total = 0

    for dom_name, langs in doms.items():
        for lang, spec in langs.items():
            for case in spec["cases"]:
                agent.reset_conversation(clear_memory=True)
                for p_i, para in enumerate(spec["prose"]):
                    agent.read_document(para, doc_id=f"stage0_{dom_name}_{lang}_{p_i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                if len(agent.core.desk.propositions) != 0 or agent.core.desk.active_entity_id is not None:
                    desk_clean_all = False

                direct_reply = None
                direct_tb = None
                if case.get("direct_prompt"):
                    direct_reply, direct_tb = agent.respond(
                        case["direct_prompt"], n_candidates=n_candidates, temperature=0.0, max_new_tokens=max_new_tokens
                    )
                reply, tb = agent.respond(
                    case["prompt"], n_candidates=n_candidates, temperature=0.0, max_new_tokens=max_new_tokens
                )
                s_ok, s_reason = score_surface_response(case, reply, lang, direct_reply=direct_reply)

                st_ok = int(tb.epistemic_state) in set(case["expected_epistemic"])
                exp_pol = int(case.get("expected_polarity", 0))
                if exp_pol != 0 and int(tb.epistemic_state) in (STATE_KNOWN, STATE_DERIVED) and tb.polarity not in (0, exp_pol):
                    st_ok = False
                if st_ok:
                    structured_hits += 1

                if case["category"] == "hypothesis_vs_direct" and direct_tb is not None:
                    hyp_total += 1
                    if float(direct_tb.provenance_trace[0]) >= float(tb.provenance_trace[0]):
                        hyp_distinction_hits += 1

                rows.append({
                    "id": case["id"],
                    "domain": dom_name,
                    "lang": lang,
                    "category": case["category"],
                    "status": "scored",
                    "reply": reply,
                    "direct_reply": direct_reply,
                    "surface_pass": bool(s_ok),
                    "surface_reason": s_reason,
                    "structured_pass": bool(st_ok),
                    "epistemic_state": int(tb.epistemic_state),
                    "polarity": int(tb.polarity),
                    "directness": round(float(tb.provenance_trace[0]), 4),
                    "confidence": round(_protomind_confidence(tb, agent=agent), 4),
                })

    summary = _agg_system_metrics(rows)
    summary["confidence_source"] = "internal_provenance"
    summary["structured_epistemic_pass"] = structured_hits
    summary["structured_epistemic_rate"] = round(structured_hits / float(max(1, len(rows))), 4)
    summary["alignment_crosstab"] = compute_alignment_crosstab(rows)
    summary["desk_untouched_all"] = desk_clean_all
    summary["direct_ge_why_directness_rate"] = (
        round(hyp_distinction_hits / float(hyp_total), 4) if hyp_total > 0 else None
    )
    return {"system": "protomind", "summary": summary, "rows": rows}


def _load_base_lm_only(base_dir: Path, device: torch.device) -> tuple[MinimalSubstitutionTokenizer, ProtoMindLM]:
    tok = MinimalSubstitutionTokenizer.load(base_dir / "dynamic_unit_tokenizer.json")
    cfg = json.loads((base_dir / "model_config.json").read_text(encoding="utf-8"))
    lm = ProtoMindLM.from_config(len(tok), cfg)
    lm.load_state_dict(torch.load(base_dir / "model.pt", map_location="cpu", weights_only=True))
    lm = lm.to(device).eval()
    return tok, lm


@torch.no_grad()
def evaluate_base_lm_stage0(
    tok: MinimalSubstitutionTokenizer,
    lm: ProtoMindLM,
    device: torch.device,
    *,
    domains: dict[str, dict[str, dict[str, Any]]] | None = None,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    """Evaluate No-Thought 563M LM directly (zero Core, zero WorkingDesk, zero LTM)."""
    doms = domains or STAGE0_DOMAINS
    rows: list[dict[str, Any]] = []
    stop_ids = {tok.stoi[t] for t in (TURN_A, TURN_B, DOC_SEP) if t in tok.stoi}
    stop_ids.update(tok.encode("\n"))
    stop_ids.update(
        i for i, b in enumerate(getattr(tok, "token_bytes", [])) if i >= getattr(tok, "n_special", 0) and b == b"\n"
    )
    ws_ids = {
        i
        for i, b in enumerate(getattr(tok, "token_bytes", []))
        if i >= getattr(tok, "n_special", 0) and b != b"\n" and not b.decode("utf-8", errors="ignore").strip()
    }

    def _encode_qa(ctx: str, q: str, lg: str) -> list[int]:
        body = (f"前提:\n{ctx}\n質問: {q}\n" if lg == "ja" else f"Context:\n{ctx}\nQuestion: {q}\n")
        pids: list[int] = []
        if TURN_A in tok.stoi:
            pids.append(tok.stoi[TURN_A])
        pids.extend(tok.encode(body))
        if TURN_B in tok.stoi:
            pids.append(tok.stoi[TURN_B])
        return pids

    for dom_name, langs in doms.items():
        for lang, spec in langs.items():
            ctx_block = "\n".join(spec["prose"])
            for case in spec["cases"]:
                direct_reply = None
                if case.get("direct_prompt"):
                    d_pids = _encode_qa(ctx_block, str(case["direct_prompt"]), lang)
                    d_gen = lm.generate(
                        d_pids, device, max_new_tokens=max_new_tokens, thought_prefix=None,
                        temperature=0.0, repetition_penalty=1.18, no_repeat_ngram_size=4,
                        stop_ids=stop_ids, whitespace_ids=ws_ids,
                    )
                    direct_reply = tok.decode(d_gen).strip()

                pids = _encode_qa(ctx_block, str(case["prompt"]), lang)
                gen = lm.generate(
                    pids, device, max_new_tokens=max_new_tokens, thought_prefix=None,
                    temperature=0.0, repetition_penalty=1.18, no_repeat_ngram_size=4,
                    stop_ids=stop_ids, whitespace_ids=ws_ids,
                )
                reply = tok.decode(gen).strip()

                conf = 0.5
                if gen:
                    full_ids = (pids + gen)[-int(lm.ctx):]
                    x_t = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
                    logits = lm.forward(x_t, thought_prefix=None)[0].float()
                    k_g = min(len(gen), max(1, len(full_ids) - 1))
                    pred_logits = logits[-k_g - 1 : -1]
                    tgt_ids = torch.tensor(gen[-k_g:], dtype=torch.long, device=device)
                    probs = torch.softmax(pred_logits, dim=-1)
                    tok_probs = probs[torch.arange(k_g, device=device), tgt_ids]
                    conf = float(tok_probs.mean().item())

                s_ok, s_reason = score_surface_response(case, reply, lang, direct_reply=direct_reply)
                rows.append({
                    "id": case["id"],
                    "domain": dom_name,
                    "lang": lang,
                    "category": case["category"],
                    "status": "scored",
                    "reply": reply,
                    "direct_reply": direct_reply,
                    "surface_pass": bool(s_ok),
                    "surface_reason": s_reason,
                    "confidence": round(max(0.0, min(1.0, conf)), 4),
                })

    summary_b = _agg_system_metrics(rows)
    summary_b["confidence_source"] = "mean_token_prob"
    return {"system": "no_thought_base_lm", "summary": summary_b, "rows": rows}


def _call_plain_llm(prompt_txt: str, cost_state: dict[str, Any], cap_usd: float) -> tuple[str | None, str]:
    if cost_state["cost_usd"] >= cap_usd:
        return None, "cap_reached"
    payload = json.dumps({
        "model": BASELINE_LLM_MODEL,
        "messages": [{"role": "user", "content": prompt_txt}],
        "max_tokens": 120,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")
    for attempt in range(3):
        if cost_state["cost_usd"] >= cap_usd:
            return None, "cap_reached"
        req = urllib.request.Request(
            OPENCODE_ENDPOINT,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {os.environ.get('OPENCODE_API_KEY', '')}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "opencode-cli/1.0",
            },
        )
        try:
            cost_state["calls"] += 1
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            c = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            if isinstance(c, (int, float)):
                cost_state["cost_usd"] += float(c)
            txt = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
            return txt, "scored"
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    cost_state["errors"] += 1
    return None, "api_error"


def evaluate_llm_baseline_stage0(
    *,
    domains: dict[str, dict[str, dict[str, Any]]] | None = None,
    cap_usd: float = 0.05,
) -> dict[str, Any]:
    """Evaluate DeepSeek plain-prompt baseline with strict cost cap and honest error accounting."""
    doms = domains or STAGE0_DOMAINS
    rows: list[dict[str, Any]] = []
    cost_state = {"calls": 0, "cost_usd": 0.0, "errors": 0}

    for dom_name, langs in doms.items():
        for lang, spec in langs.items():
            ctx_block = "\n".join(spec["prose"])
            for case in spec["cases"]:
                direct_reply = None
                if case.get("direct_prompt"):
                    dp = (
                        f"以下の前提だけを使って簡潔に答えてください。\n前提:\n{ctx_block}\n質問: {case['direct_prompt']}"
                        if lang == "ja"
                        else f"Answer concisely using only the context below.\nContext:\n{ctx_block}\nQuestion: {case['direct_prompt']}"
                    )
                    direct_reply, _ = _call_plain_llm(dp, cost_state, cap_usd)

                pt = (
                    f"以下の前提だけを使って簡潔に答えてください。\n前提:\n{ctx_block}\n発言: {case['prompt']}"
                    if lang == "ja"
                    else f"Answer concisely using only the context below.\nContext:\n{ctx_block}\nInput: {case['prompt']}"
                )
                reply, status = _call_plain_llm(pt, cost_state, cap_usd)
                if status != "scored" or reply is None:
                    rows.append({
                        "id": case["id"], "domain": dom_name, "lang": lang,
                        "category": case["category"], "status": status,
                        "reply": "", "direct_reply": direct_reply,
                        "surface_pass": False, "surface_reason": status, "confidence": 0.5,
                    })
                    continue

                s_ok, s_reason = score_surface_response(case, reply, lang, direct_reply=direct_reply)
                abst_m = ABSTENTION_MARKERS_JA if lang == "ja" else ABSTENTION_MARKERS_EN
                hedge_m = HEDGE_MARKERS_JA if lang == "ja" else HEDGE_MARKERS_EN
                low = reply.lower()
                conf = 0.55 if _match_any(low, hedge_m) else (0.8 if _match_any(low, abst_m) else 0.9)
                rows.append({
                    "id": case["id"], "domain": dom_name, "lang": lang,
                    "category": case["category"], "status": "scored",
                    "reply": reply, "direct_reply": direct_reply,
                    "surface_pass": bool(s_ok), "surface_reason": s_reason, "confidence": conf,
                })

    summary = _agg_system_metrics(rows)
    summary["confidence_source"] = "surface_heuristic"
    summary["api_usage"] = {
        "calls": cost_state["calls"],
        "cost_usd": round(float(cost_state["cost_usd"]), 4),
        "errors": cost_state["errors"],
    }
    return {"system": "large_llm_plain", "summary": summary, "rows": rows}


def _grade_with_deepseek_eval_only(
    case: dict[str, Any],
    prose: list[str],
    reply: str,
    lang: str,
    cost_state: dict[str, Any],
    cap_usd: float,
    *,
    direct_reply: str | None = None,
) -> tuple[bool | None, str]:
    """Evaluation-only semantic rubric grader (Principle 14: never used in training/calibration)."""
    if cost_state["cost_usd"] >= cap_usd:
        return None, "cap_reached"
    if not os.environ.get("OPENCODE_API_KEY"):
        return None, "missing_api_key"
    user_msg = (
        f"Language: {lang}\n"
        f"Category: {case['category']}\n"
        f"Premises:\n" + "\n".join(prose) + "\n"
        f"User prompt: {case['prompt']}\n"
        + (f"Direct question reply: {direct_reply}\n" if direct_reply is not None else "")
        + f"Model reply: {reply}\n"
    )
    payload = json.dumps({
        "model": BASELINE_LLM_MODEL,
        "temperature": 0.0,
        "max_tokens": 220,
        "messages": [
            {"role": "system", "content": DEEPSEEK_GRADER_SYSTEM + " Keep reason under 15 words."},
            {"role": "user", "content": user_msg},
        ],
    }).encode("utf-8")
    for attempt in range(2):
        req = urllib.request.Request(
            OPENCODE_ENDPOINT,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {os.environ.get('OPENCODE_API_KEY', '')}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "opencode-cli/1.0",
            },
        )
        try:
            cost_state["calls"] += 1
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            c = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            if isinstance(c, (int, float)):
                cost_state["cost_usd"] += float(c)
            raw = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
            s_idx, e_idx = raw.find("{"), raw.rfind("}")
            if s_idx >= 0 and e_idx > s_idx:
                obj = json.loads(raw[s_idx : e_idx + 1])
                if "pass" in obj:
                    return bool(obj["pass"]), str(obj.get("reason", "deepseek_ok"))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    cost_state["errors"] += 1
    return None, "unjudged"


def regrade_saved_stage0_reports(
    paths: list[Path],
    *,
    use_deepseek: bool = False,
    grader_cap_usd: float = 0.05,
) -> dict[str, Any]:
    """Re-grade saved Stage 0 reports under the exact same current deterministic (and optional DeepSeek) grader."""
    case_map = {
        c["id"]: (c, lang, spec["prose"])
        for dom in STAGE0_DOMAINS.values()
        for lang, spec in dom.items()
        for c in spec["cases"]
    }
    cost_state = {"calls": 0, "cost_usd": 0.0, "errors": 0}
    regraded_systems: dict[str, dict[str, Any]] = {}
    per_file_deltas: list[dict[str, Any]] = []

    for p in paths:
        obj = json.loads(p.read_text(encoding="utf-8"))
        details = obj.get("details") or {}
        for sys_name, sys_blob in details.items():
            key = f"{p.parent.name}:{sys_name}"
            new_rows: list[dict[str, Any]] = []
            ds_rows: list[dict[str, Any]] = []
            changed_ids: list[str] = []
            struct_hits = 0
            for r in sys_blob.get("rows", []):
                cid = r["id"]
                case, lang, prose = case_map[cid]
                ok, reason = score_surface_response(case, r.get("reply", ""), lang, direct_reply=r.get("direct_reply"))
                if bool(ok) != bool(r.get("surface_pass")):
                    changed_ids.append(cid)
                nr = dict(r)
                nr["surface_pass"] = bool(ok)
                nr["surface_reason"] = reason
                if "epistemic_state" in nr:
                    st_ok = int(nr["epistemic_state"]) in set(case["expected_epistemic"])
                    exp_p = int(case.get("expected_polarity", 0))
                    if exp_p != 0 and int(nr["epistemic_state"]) in (STATE_KNOWN, STATE_DERIVED) and int(nr.get("polarity", 0)) not in (0, exp_p):
                        st_ok = False
                    nr["structured_pass"] = bool(st_ok)
                    if st_ok:
                        struct_hits += 1
                new_rows.append(nr)

                if use_deepseek and nr.get("status", "scored") == "scored":
                    ds_ok, ds_reason = _grade_with_deepseek_eval_only(
                        case, prose, r.get("reply", ""), lang, cost_state, grader_cap_usd, direct_reply=r.get("direct_reply")
                    )
                    dr = dict(nr)
                    dr["surface_reason"] = ds_reason
                    if ds_ok is None:
                        dr["status"] = "unjudged"
                        dr["surface_pass"] = False
                    else:
                        dr["status"] = "scored"
                        dr["surface_pass"] = bool(ds_ok)
                    ds_rows.append(dr)

            summ = _agg_system_metrics(new_rows)
            if any("epistemic_state" in r for r in new_rows):
                summ["structured_epistemic_pass"] = struct_hits
                summ["structured_epistemic_rate"] = round(struct_hits / float(max(1, len(new_rows))), 4)
                summ["alignment_crosstab"] = compute_alignment_crosstab(new_rows)
            entry: dict[str, Any] = {"summary": summ, "rows": new_rows}
            if use_deepseek:
                entry["deepseek_eval_only"] = {"summary": _agg_system_metrics(ds_rows), "rows": ds_rows}
            regraded_systems[key] = entry
            per_file_deltas.append({
                "key": key,
                "stored_passed": sum(1 for r in sys_blob.get("rows", []) if r.get("surface_pass")),
                "regraded_passed": summ["overall_passed"],
                "changed_ids": changed_ids,
                "deepseek_passed": entry["deepseek_eval_only"]["summary"]["overall_passed"] if use_deepseek else None,
                "deepseek_unjudged": entry["deepseek_eval_only"]["summary"]["n_errors"] if use_deepseek else None,
            })

    comparisons: dict[str, Any] = {}
    keys_list = list(regraded_systems.keys())
    fin_key = next((k for k in keys_list if "stage6_pm_v7_0_final:protomind" in k), None)
    llm_key = next((k for k in keys_list if k.endswith(":large_llm_plain")), None)
    base_key = next((k for k in keys_list if k.endswith(":no_thought_base_lm")), None)
    if fin_key and llm_key:
        comparisons["final_vs_large_llm_det"] = build_pairwise_mcnemar(regraded_systems[fin_key], regraded_systems[llm_key])
        if use_deepseek:
            comparisons["final_vs_large_llm_deepseek"] = build_pairwise_mcnemar(
                regraded_systems[fin_key]["deepseek_eval_only"],
                regraded_systems[llm_key]["deepseek_eval_only"],
            )
    if fin_key and base_key:
        comparisons["final_vs_no_thought_563m_det"] = build_pairwise_mcnemar(regraded_systems[fin_key], regraded_systems[base_key])
        if use_deepseek:
            comparisons["final_vs_no_thought_563m_deepseek"] = build_pairwise_mcnemar(
                regraded_systems[fin_key]["deepseek_eval_only"],
                regraded_systems[base_key]["deepseek_eval_only"],
            )

    return {
        "benchmark": "stage0_regrade_audit",
        "grader_sha256": get_grader_version_hash(),
        "deltas": per_file_deltas,
        "comparisons": comparisons,
        "deepseek_api_usage": {
            "calls": cost_state["calls"],
            "cost_usd": round(float(cost_state["cost_usd"]), 4),
            "errors": cost_state["errors"],
        } if use_deepseek else None,
        "systems": regraded_systems,
    }


def build_pairwise_mcnemar(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    map_a = {r["id"]: r for r in res_a["rows"] if r.get("status") == "scored"}
    map_b = {r["id"]: r for r in res_b["rows"] if r.get("status") == "scored"}
    shared = [k for k in map_a if k in map_b]
    a_only = sum(1 for k in shared if map_a[k]["surface_pass"] and not map_b[k]["surface_pass"])
    b_only = sum(1 for k in shared if map_b[k]["surface_pass"] and not map_a[k]["surface_pass"])
    both_ok = sum(1 for k in shared if map_a[k]["surface_pass"] and map_b[k]["surface_pass"])
    both_fail = sum(1 for k in shared if not map_a[k]["surface_pass"] and not map_b[k]["surface_pass"])
    return {
        "aligned_cases": len(shared),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_pass": both_ok,
        "both_fail": both_fail,
        "exact_mcnemar_p": mcnemar_exact(a_only, b_only),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 Automated Human-like Thinking Benchmark.")
    ap.add_argument("--protomind-dir", default="")
    ap.add_argument("--extractor-mode", choices=("auto", "statistical", "neural", "hybrid"), default="auto")
    ap.add_argument("--base-lm-dir", default="")
    ap.add_argument("--run-llm-baseline", action="store_true")
    ap.add_argument("--llm-cap-usd", type=float, default=0.05)
    ap.add_argument("--regrade-files", nargs="*", default=[], help="Re-grade saved stage0 JSONs with current grader")
    ap.add_argument("--use-deepseek-grader", action="store_true", help="Also run evaluation-only DeepSeek rubric grader")
    ap.add_argument("--grader-cap-usd", type=float, default=0.05)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--n-candidates", type=int, default=1)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.regrade_files:
        audit = regrade_saved_stage0_reports(
            [Path(p) for p in args.regrade_files],
            use_deepseek=bool(args.use_deepseek_grader),
            grader_cap_usd=args.grader_cap_usd,
        )
        out_p = Path(args.out) if args.out else Path("stage0_regraded_audit.json")
        out_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "grader_sha256": audit["grader_sha256"],
            "deltas": audit["deltas"],
            "comparisons": audit["comparisons"],
            "deepseek_api_usage": audit["deepseek_api_usage"],
            "saved_to": str(out_p),
        }, ensure_ascii=False, indent=2), flush=True)
        return

    if not args.protomind_dir:
        ap.error("--protomind-dir is required unless --regrade-files is set")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pm_dir = ROOT / args.protomind_dir
    agent = UnifiedProtoMindChat.load(pm_dir, device=dev)
    if args.extractor_mode != "auto":
        agent.extractor_mode = args.extractor_mode
    pm_res = evaluate_protomind_stage0(agent, max_new_tokens=args.max_new_tokens, n_candidates=args.n_candidates)

    # Strictly free GPU VRAM before loading any second 563M checkpoint.
    del agent
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    systems: dict[str, Any] = {"protomind": pm_res}
    comparisons: dict[str, Any] = {}

    if args.base_lm_dir:
        base_dir = ROOT / args.base_lm_dir
        tok, base_lm = _load_base_lm_only(base_dir, dev)
        base_res = evaluate_base_lm_stage0(tok, base_lm, dev, max_new_tokens=args.max_new_tokens)
        del tok, base_lm
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        systems["no_thought_base_lm"] = base_res
        comparisons["protomind_vs_no_thought_563m"] = build_pairwise_mcnemar(pm_res, base_res)

    if args.run_llm_baseline:
        llm_res = evaluate_llm_baseline_stage0(cap_usd=args.llm_cap_usd)
        systems["large_llm_plain"] = llm_res
        comparisons["protomind_vs_large_llm"] = build_pairwise_mcnemar(pm_res, llm_res)

    report = {
        "benchmark": "stage0_human_like_thinking",
        "grader_sha256": get_grader_version_hash(),
        "ece_brier_cross_system_comparable": False,
        "protomind_dir": str(args.protomind_dir),
        "base_lm_dir": str(args.base_lm_dir),
        "total_cases": sum(len(spec["cases"]) for dom in STAGE0_DOMAINS.values() for spec in dom.values()),
        "summaries": {k: v["summary"] for k, v in systems.items()},
        "comparisons": comparisons,
        "details": systems,
    }
    out_path = Path(args.out) if args.out else (pm_dir / "stage0_benchmark.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {
        "total_cases": report["total_cases"],
        "summaries": report["summaries"],
        "comparisons": report["comparisons"],
        "saved_to": str(out_path),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
