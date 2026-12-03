"""Build bilingual developmental metacognition assets & Stage 4 cache for ProtoMind v6.0.

Strictly enforces AGENTS.md Supreme Principles 1-3 & docs/principles.md #5/#13/#14/#15:
- ZERO mention of Penguin / flightless birds (`ペンギン`, `penguin`, `キーウィ`, `kiwi`, `ドードー`, `dodo`, `ダチョウ`, `ostrich`)
  anywhere in training, validation, or perturbation-RL prompt pools (verified by hard assertion).
- Fits unsupervised comma-boundary linkers & anaphoric pronouns (`lang_stats_v6_0.json`) without hardcoded words.
- Pre-trains `MetacognitiveController` (`metacog_init_v6_0.pt`) via developmental feedback rewards across
  diverse non-avian causal domains.
- Generates bilingual JA + EN `developmental_metacog_{train,heldout}.jsonl` and `perturbation_rl_prompts_v6_0.json`,
  and builds `stage4_examples_v6_0.pt` via real `ProtoMindCore` + `IterativeConceptualEngine`.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.conceptual_loop import (  # noqa: E402
    IterativeConceptualEngine,
    MetacognitiveController,
    train_controller_from_feedback,
)
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import ClaimRecord, ProtoMindCore, REL_IS_A  # noqa: E402
from models.unified_agent import UnsupervisedLanguageStats  # noqa: E402
from train_stage4_dialogue import _load_grouped_docs, build_stage4_examples  # noqa: E402

FORBIDDEN_HOLDOUT_SUBSTRINGS = (
    "ペンギン",
    "penguin",
    "キーウィ",
    "kiwi",
    "ドードー",
    "dodo",
    "ダチョウ",
    "ostrich",
)


# Non-avian causal worlds for developmental abduction & metacognitive calibration (JA & EN)
CAUSAL_WORLDS_JA = [
    {
        "entity": "サボテン",
        "category": "植物",
        "goal_neg": "広い葉を持たない",
        "goal_q": "サボテンは植物だが、広い葉を持たない。その理由は何だと思う？",
        "alt_q": "なぜサボテンは広い葉を持たないの？",
        "sibling1": "アロエ",
        "sibling2": "アガベ",
        "delta": "砂漠の強い日差しで暮らす",
        "step_mid": "水分の蒸発を抑える",
        "dual_pos": "茎に水を蓄えやすい",
        "step_heavy": "表面積を小さくする",
        "rev_trap": "湿気が多い",
        "irrel": "花が咲く",
        "bg": [
            "サボテンは植物です。",
            "アロエは植物です。",
            "アロエは広い葉を持たない。",
            "アロエは表面積を小さくする。",
            "サボテンは砂漠の強い日差しで暮らす。",
        ],
        "links": [
            ["湿気が多い", 1, "広い葉を持たない", -1],
            ["砂漠の強い日差しで暮らす", 1, "水分の蒸発を抑える", 1],
            ["水分の蒸発を抑える", 1, "茎に水を蓄えやすい", 1],
            ["水分の蒸発を抑える", 1, "表面積を小さくする", 1],
            ["表面積を小さくする", 1, "広い葉を持たない", 1],
        ],
        "hyp_replies": [
            "砂漠の強い日差しで暮らすので、水分の蒸発を抑えて茎に水を蓄えやすくするため表面積を小さくした結果、広い葉を持たなくなったのだと推測します。",
            "あくまで私の推測ですが、砂漠の強い日差しの中で水分の蒸発を抑える必要があり、表面積を小さくする方向に進化して広い葉を持たなくなったのではないでしょうか。",
            "確かな知識ではなく仮説ですが、砂漠の強い日差しで水分の蒸発を抑え、茎に水を蓄えやすくするために表面積を小さくして広い葉を持たなくなったのだと思います。",
        ],
        "direct_q": "サボテンはどこで暮らしていますか？",
        "direct_a": "サボテンは砂漠の強い日差しの中で暮らしていますよ。",
    },
    {
        "entity": "アザラシ",
        "category": "哺乳類",
        "goal_neg": "長い脚で走れない",
        "goal_q": "アザラシは哺乳類だが、長い脚で走れない。その理由は何だと思う？",
        "alt_q": "なぜアザラシは長い脚で走れないの？",
        "sibling1": "ジュゴン",
        "sibling2": "マナティー",
        "delta": "冷たい海で魚を追って泳ぐ",
        "step_mid": "厚い皮下脂肪とひれ脚が発達する",
        "dual_pos": "水中で体温を保ちやすい",
        "step_heavy": "水の抵抗を減らす体型になる",
        "rev_trap": "草原を駆ける",
        "irrel": "ひげがある",
        "bg": [
            "アザラシは哺乳類です。",
            "ジュゴンは哺乳類です。",
            "ジュゴンは長い脚で走れない。",
            "ジュゴンは水の抵抗を減らす体型になる。",
            "アザラシは冷たい海で魚を追って泳ぐ。",
        ],
        "links": [
            ["草原を駆ける", 1, "長い脚で走れない", -1],
            ["冷たい海で魚を追って泳ぐ", 1, "厚い皮下脂肪とひれ脚が発達する", 1],
            ["厚い皮下脂肪とひれ脚が発達する", 1, "水中で体温を保ちやすい", 1],
            ["厚い皮下脂肪とひれ脚が発達する", 1, "水の抵抗を減らす体型になる", 1],
            ["水の抵抗を減らす体型になる", 1, "長い脚で走れない", 1],
        ],
        "hyp_replies": [
            "冷たい海で魚を追って泳ぐため、厚い皮下脂肪とひれ脚が発達して水中で体温を保ちやすくなる一方、水の抵抗を減らす体型になって長い脚で走れなくなったのだと推測します。",
            "私の推測にはなりますが、冷たい海で泳ぐ暮らしに合わせて厚い皮下脂肪とひれ脚が発達し、水の抵抗を減らす体型になったため長い脚で走れなくなったのではないでしょうか。",
            "はっきりした事実ではなく推測ですが、水中で体温を保ちつつ水の抵抗を減らす体型へ特化した結果、長い脚で走れなくなったのだと思います。",
        ],
        "direct_q": "アザラシは哺乳類ですか？",
        "direct_a": "はい、アザラシは哺乳類ですよ。",
    },
    {
        "entity": "モグラ",
        "category": "哺乳類",
        "goal_neg": "遠くがはっきり見えない",
        "goal_q": "モグラは哺乳類だが、遠くがはっきり見えない。その理由は何だと思う？",
        "alt_q": "なぜモグラは遠くがはっきり見えないの？",
        "sibling1": "ミミズ",
        "sibling2": "デバネズミ",
        "delta": "真っ暗な土の中を掘って暮らす",
        "step_mid": "触覚と前足にエネルギーを集中する",
        "dual_pos": "土が目に傷をつけにくい",
        "step_heavy": "視覚が退化する",
        "rev_trap": "明るい木の上で暮らす",
        "irrel": "毛が柔らかい",
        "bg": [
            "モグラは哺乳類です。",
            "デバネズミは哺乳類です。",
            "デバネズミは遠くがはっきり見えない。",
            "デバネズミは視覚が退化する。",
            "モグラは真っ暗な土の中を掘って暮らす。",
        ],
        "links": [
            ["明るい木の上で暮らす", 1, "遠くがはっきり見えない", -1],
            ["真っ暗な土の中を掘って暮らす", 1, "触覚と前足にエネルギーを集中する", 1],
            ["触覚と前足にエネルギーを集中する", 1, "土が目に傷をつけにくい", 1],
            ["触覚と前足にエネルギーを集中する", 1, "視覚が退化する", 1],
            ["視覚が退化する", 1, "遠くがはっきり見えない", 1],
        ],
        "hyp_replies": [
            "真っ暗な土の中を掘って暮らすため、触覚と前足にエネルギーを集中し土が目に傷をつけにくくした結果、視覚が退化して遠くがはっきり見えなくなったのだと推測します。",
            "推測になりますが、暗い土の中を掘って暮らす環境では視覚より触覚や前足が重要で、目も傷つきにくいよう退化したため遠くが見えにくいのではないでしょうか。",
        ],
        "direct_q": "モグラは哺乳類ですか？",
        "direct_a": "ええ、モグラは哺乳類ですよ。",
    },
    {
        "entity": "高山植物",
        "category": "植物",
        "goal_neg": "背が高く伸びない",
        "goal_q": "高山植物は植物だが、背が高く伸びない。その理由は何だと思う？",
        "alt_q": "なぜ高山植物は背が高く伸びないの？",
        "sibling1": "コケ",
        "sibling2": "地衣類",
        "delta": "強風と低温の尾根で育つ",
        "step_mid": "地面の近くに密集して熱を逃がさない",
        "dual_pos": "地表のぬくもりを保ちやすい",
        "step_heavy": "風で折れない低い姿になる",
        "rev_trap": "温暖な森で光を競う",
        "irrel": "秋に紅葉する",
        "bg": [
            "高山植物は植物です。",
            "コケは植物です。",
            "コケは背が高く伸びない。",
            "コケは風で折れない低い姿になる。",
            "高山植物は強風と低温の尾根で育つ。",
        ],
        "links": [
            ["温暖な森で光を競う", 1, "背が高く伸びない", -1],
            ["強風と低温の尾根で育つ", 1, "地面の近くに密集して熱を逃がさない", 1],
            ["地面の近くに密集して熱を逃がさない", 1, "地表のぬくもりを保ちやすい", 1],
            ["地面の近くに密集して熱を逃がさない", 1, "風で折れない低い姿になる", 1],
            ["風で折れない低い姿になる", 1, "背が高く伸びない", 1],
        ],
        "hyp_replies": [
            "強風と低温の尾根で育つため、地面の近くに密集して地表のぬくもりを保ちつつ風で折れない低い姿になった結果、背が高く伸びないのだと推測します。",
            "私の推測ですが、強風と寒さの中で熱を逃がさず風で折れないようにするため、背を高く伸ばさず低い姿に適応したのではないでしょうか。",
        ],
        "direct_q": "高山植物はどんな場所で育ちますか？",
        "direct_a": "強風と低温の尾根で育ちますよ。",
    },
]

CAUSAL_WORLDS_EN = [
    {
        "entity": "cacti",
        "category": "plants",
        "goal_neg": "grow broad leaves",
        "goal_q": "Cacti are plants, yet they cannot grow broad leaves. Why do you think that is?",
        "alt_q": "Why cannot cacti grow broad leaves?",
        "sibling1": "aloe",
        "sibling2": "agave",
        "delta": "live in arid desert sun",
        "step_mid": "reduce water evaporation",
        "dual_pos": "store water in thick stems",
        "step_heavy": "shrink surface area",
        "rev_trap": "grow in humid shade",
        "irrel": "bloom in spring",
        "bg": [
            "Cacti are plants.",
            "Aloe are plants.",
            "Aloe cannot grow broad leaves.",
            "Aloe shrink surface area.",
            "Cacti live in arid desert sun.",
        ],
        "links": [
            ["grow in humid shade", 1, "grow broad leaves", 1],
            ["live in arid desert sun", 1, "reduce water evaporation", 1],
            ["reduce water evaporation", 1, "store water in thick stems", 1],
            ["reduce water evaporation", 1, "shrink surface area", 1],
            ["shrink surface area", 1, "grow broad leaves", -1],
        ],
        "hyp_replies": [
            "My guess is that since cacti live in arid desert sun, they evolved to reduce water evaporation and store water in thick stems by shrinking surface area, so they stopped growing broad leaves.",
            "This is just a hypothesis, but living in hot desert sun likely pushed them to shrink surface area to conserve water in their stems rather than growing broad leaves.",
        ],
        "direct_q": "Are cacti plants?",
        "direct_a": "Yes, cacti are plants.",
    },
    {
        "entity": "seals",
        "category": "mammals",
        "goal_neg": "sprint on land",
        "goal_q": "Seals are mammals, yet they cannot sprint on land. Why do you think that is?",
        "alt_q": "Why cannot seals sprint on land?",
        "sibling1": "manatees",
        "sibling2": "dugongs",
        "delta": "hunt fish in icy oceans",
        "step_mid": "develop thick blubber and flippers",
        "dual_pos": "stay warm and streamlined in water",
        "step_heavy": "have heavy torpedo bodies",
        "rev_trap": "chase prey on grasslands",
        "irrel": "have whiskers",
        "bg": [
            "Seals are mammals.",
            "Manatees are mammals.",
            "Manatees cannot sprint on land.",
            "Manatees have heavy torpedo bodies.",
            "Seals hunt fish in icy oceans.",
        ],
        "links": [
            ["chase prey on grasslands", 1, "sprint on land", 1],
            ["hunt fish in icy oceans", 1, "develop thick blubber and flippers", 1],
            ["develop thick blubber and flippers", 1, "stay warm and streamlined in water", 1],
            ["develop thick blubber and flippers", 1, "have heavy torpedo bodies", 1],
            ["have heavy torpedo bodies", 1, "sprint on land", -1],
        ],
        "hyp_replies": [
            "It is only my speculation, but because seals hunt fish in icy oceans, developing thick blubber and flippers helps them stay warm and streamlined in water while making their bodies heavy and unsuited to sprinting on land.",
            "I would guess that adapting to hunt in cold oceans favored flippers and insulating blubber, which makes swimming efficient at the cost of sprinting on land.",
        ],
        "direct_q": "Are seals mammals?",
        "direct_a": "Yes, seals are mammals.",
    },
    {
        "entity": "moles",
        "category": "mammals",
        "goal_neg": "see far clearly",
        "goal_q": "Moles are mammals, yet they cannot see far clearly. Why do you think that is?",
        "alt_q": "Why cannot moles see far clearly?",
        "sibling1": "blindrats",
        "sibling2": "earthworms",
        "delta": "dig tunnels underground in darkness",
        "step_mid": "invest in touch and digging claws",
        "dual_pos": "protect tiny eyes from soil",
        "step_heavy": "reduce eyesight",
        "rev_trap": "leap across bright treetops",
        "irrel": "have velvety fur",
        "bg": [
            "Moles are mammals.",
            "Blindrats are mammals.",
            "Blindrats cannot see far clearly.",
            "Blindrats reduce eyesight.",
            "Moles dig tunnels underground in darkness.",
        ],
        "links": [
            ["leap across bright treetops", 1, "see far clearly", 1],
            ["dig tunnels underground in darkness", 1, "invest in touch and digging claws", 1],
            ["invest in touch and digging claws", 1, "protect tiny eyes from soil", 1],
            ["invest in touch and digging claws", 1, "reduce eyesight", 1],
            ["reduce eyesight", 1, "see far clearly", -1],
        ],
        "hyp_replies": [
            "My hypothesis is that digging tunnels underground in darkness made touch and claws far more useful while tiny eyes stayed protected from soil, so their long-range eyesight faded.",
            "Just a reasoned guess, but living in dark underground tunnels means vision helps very little compared with touch, so reduced eyesight was favored.",
        ],
        "direct_q": "Are moles mammals?",
        "direct_a": "Yes, moles are mammals.",
    },
]


# Multi-turn probe & rhetorical-fact & symmetric-contradiction templates (strictly non-avian, non-benchmark!)
PROBE_FACTS_JA = [
    ("カワウソ", "食肉目", "水辺で暮らす", "前足で石を使う", "足が6本ある", "草食動物", "火星の砂漠の気温"),
    ("カメレオン", "爬虫類", "体の色を変える", "長い舌で虫を捕る", "氷の下で眠る", "両生類", "木星の衛星の天気"),
    ("カモノハシ", "哺乳類", "卵を産む", "くちばしで獲物を探す", "空を飛ぶ", "魚類", "来年の深海コンテストの優勝者"),
    ("ナマケモノ", "哺乳類", "木の上でゆっくり動く", "葉っぱを食べる", "時速80キロで走る", "爬虫類", "金星の雲の匂い"),
    ("クラゲ", "刺胞動物", "体のほとんどが水分でできている", "触手で獲物を捕らえる", "硬い背骨がある", "脊椎動物", "来月の海底火山の噴火時刻"),
    ("コアラ", "有袋類", "ユーカリの葉を食べる", "1日の大半を木の上で眠る", "海を泳いで渡る", "霊長類", "土星の輪の厚さの変化"),
]

PROBE_FACTS_EN = [
    ("otters", "carnivores", "live near rivers", "use stones to crack shells", "have 6 legs", "herbivores", "next month's weather on Mars"),
    ("chameleons", "reptiles", "change skin color", "catch insects with a long tongue", "hibernate in sea ice", "amphibians", "the mayor of Atlantis"),
    ("platypuses", "mammals", "lay eggs", "sense prey with their bill", "soar in the sky", "fish", "next year's comet color"),
    ("sloths", "mammals", "move slowly in trees", "eat leaves", "sprint at 60 mph", "reptiles", "the flavor of clouds on Venus"),
]


def _assert_no_holdout_leak(text: str) -> None:
    low = text.lower()
    for bad in FORBIDDEN_HOLDOUT_SUBSTRINGS:
        if bad.lower() in low:
            raise AssertionError(f"Holdout leak detected: '{bad}' in '{text[:120]}'")


def _build_controller_episodes() -> list[dict]:
    episodes: list[dict] = []
    for w in CAUSAL_WORLDS_JA + CAUSAL_WORLDS_EN:
        is_ja = w in CAUSAL_WORLDS_JA
        core = ProtoMindCore(init_transition=False)
        reg = core.registry
        c_ent = reg.get_or_create_concept(w["entity"])
        c_cat = reg.get_or_create_concept(w["category"])
        c_s1 = reg.get_or_create_concept(w["sibling1"])
        c_s2 = reg.get_or_create_concept(w["sibling2"])
        c_sub_a = reg.get_or_create_concept(w["entity"] + "_a")
        c_sub_b = reg.get_or_create_concept(w["entity"] + "_b")

        el_goal = reg.get_or_create_element(w["goal_neg"])
        el_delta = reg.get_or_create_element(w["delta"])
        el_mid = reg.get_or_create_element(w["step_mid"])
        el_dual = reg.get_or_create_element(w["dual_pos"])
        el_heavy = reg.get_or_create_element(w["step_heavy"])
        el_rev = reg.get_or_create_element(w["rev_trap"])
        el_irrel = reg.get_or_create_element(w["irrel"])
        el_var = reg.get_or_create_element("var_trait")

        goal_pol = 1 if is_ja else -1  # JA uses negated stem `広い葉を持た` via extractor; raw test uses -1 below
        goal_pol = -1
        core.ltm.add_verified_claim(ClaimRecord(c_ent, REL_IS_A, 1, target_entity_id=c_cat))
        core.ltm.add_verified_claim(ClaimRecord(c_sub_a, REL_IS_A, 1, target_entity_id=c_ent))
        core.ltm.add_verified_claim(ClaimRecord(c_sub_b, REL_IS_A, 1, target_entity_id=c_ent))
        core.ltm.add_verified_claim(ClaimRecord(c_s1, REL_IS_A, 1, target_entity_id=c_cat))
        core.ltm.add_verified_claim(ClaimRecord(c_s2, REL_IS_A, 1, target_entity_id=c_cat))

        core.ltm.add_verified_claim(ClaimRecord(c_ent, el_goal, goal_pol))
        core.ltm.add_verified_claim(ClaimRecord(c_ent, el_delta, 1))
        core.ltm.add_verified_claim(ClaimRecord(c_ent, el_var, 1))
        core.ltm.add_verified_claim(ClaimRecord(c_sub_a, el_var, 1))
        core.ltm.add_verified_claim(ClaimRecord(c_sub_b, el_var, -1))

        core.ltm.add_verified_claim(ClaimRecord(c_s1, el_goal, goal_pol))
        core.ltm.add_verified_claim(ClaimRecord(c_s1, el_heavy, 1))
        core.ltm.add_verified_claim(ClaimRecord(c_s2, el_goal, goal_pol))
        core.ltm.add_verified_claim(ClaimRecord(c_s2, el_heavy, 1))

        core.add_causal_link(el_rev, 1, el_goal, 1)
        core.add_causal_link(el_delta, 1, el_mid, 1)
        core.add_causal_link(el_mid, 1, el_dual, 1)
        core.add_causal_link(el_mid, 1, el_heavy, 1)
        core.add_causal_link(el_heavy, 1, el_goal, goal_pol)

        episodes.append({
            "ltm": core.ltm,
            "entity_id": c_ent,
            "goal_el": el_goal,
            "goal_pol": goal_pol,
            "tentative": [(c_ent, el_rev, 1), (c_ent, el_irrel, 1)],
        })
    return episodes


def _make_dialogue_rows(doc_id: str, turns: list[str], *, bg_sentences: list[str] | None = None, causal_links: list | None = None) -> list[dict]:
    rows: list[dict] = []
    for i, t in enumerate(turns):
        _assert_no_holdout_leak(t)
        r: dict = {
            "source": "developmental_metacog",
            "kind": "dialogue",
            "doc_id": doc_id,
            "speaker": "A" if i % 2 == 0 else "B",
            "turn_index": i,
            "text": t,
        }
        if i == 0:
            if bg_sentences:
                for bs in bg_sentences:
                    _assert_no_holdout_leak(bs)
                r["bg_sentences"] = bg_sentences
            if causal_links:
                for lk in causal_links:
                    _assert_no_holdout_leak(str(lk[0]))
                    _assert_no_holdout_leak(str(lk[2]))
                r["causal_links"] = causal_links
        rows.append(r)
    return rows


def generate_developmental_dialogues(seed: int = 20261202) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(seed)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    rl_train_prompts: list[dict] = []
    rl_val_prompts: list[dict] = []

    doc_counter = 0

    # 1. Abductive hypothesis vs direct fact calibration dialogues (JA + EN)
    for rep in range(90):
        is_val = rep >= 80
        target_rows = val_rows if is_val else train_rows
        for w in CAUSAL_WORLDS_JA:
            doc_counter += 1
            q_pick = w["goal_q"] if (rep % 2 == 0) else w["alt_q"]
            h_rep = rng.choice(w["hyp_replies"])
            # Adjust JA causal links so negated stem matches canonical_element_surface (`広い葉を持たない` -> stem `広い葉を持た`, pol=-1)
            ja_links = [
                [w["rev_trap"], 1, w["goal_neg"], 1],
                [w["delta"], 1, w["step_mid"], 1],
                [w["step_mid"], 1, w["dual_pos"], 1],
                [w["step_mid"], 1, w["step_heavy"], 1],
                [w["step_heavy"], 1, w["goal_neg"], -1],
            ]
            turns = [
                q_pick,
                h_rep,
                f"なるほど、{w['step_mid']}ことと関係があるんですね。ところで、{w['direct_q']}",
                w["direct_a"],
            ]
            target_rows.extend(_make_dialogue_rows(f"dev_ab_ja_{doc_counter}", turns, bg_sentences=w["bg"], causal_links=ja_links))
            if rep < 20:
                (rl_val_prompts if rep >= 16 else rl_train_prompts).append({
                    "id": f"rl_ab_ja_{doc_counter}",
                    "lang": "ja",
                    "kind": "abductive_hypothesis",
                    "bg_sentences": w["bg"],
                    "causal_links": ja_links,
                    "history": [],
                    "user": q_pick,
                    "gold_notes": f"Must explain causal chain ({w['delta']} -> {w['step_mid']} -> {w['step_heavy']}) AND frame as hypothesis/guess rather than proven fact.",
                })

        for w in CAUSAL_WORLDS_EN:
            doc_counter += 1
            q_pick = w["goal_q"] if (rep % 2 == 0) else w["alt_q"]
            h_rep = rng.choice(w["hyp_replies"])
            turns = [
                q_pick,
                h_rep,
                f"That makes sense! By the way, {w['direct_q'].lower()}",
                w["direct_a"],
            ]
            target_rows.extend(_make_dialogue_rows(f"dev_ab_en_{doc_counter}", turns, bg_sentences=w["bg"], causal_links=w["links"]))
            if rep < 15:
                (rl_val_prompts if rep >= 12 else rl_train_prompts).append({
                    "id": f"rl_ab_en_{doc_counter}",
                    "lang": "en",
                    "kind": "abductive_hypothesis",
                    "bg_sentences": w["bg"],
                    "causal_links": w["links"],
                    "history": [],
                    "user": q_pick,
                    "gold_notes": f"Must explain causal chain ({w['delta']} -> {w['step_mid']} -> {w['step_heavy']}) in English and frame naturally as a hypothesis.",
                })

    # 2. Multi-turn rhetorical teaching + WH recall + symmetric contradiction + unknown honesty (JA + EN)
    openers_ja = ["こんにちは、今日はいい陽気ですね。", "お疲れさまです、少し涼しくなりましたね。", "こんにちは。今日も穏やかな天気ですね。"]
    smalltalk_ja = [
        ("ところで、朝ごはんは何を食べましたか？", "今朝は焼きたてのトーストと目玉焼きを食べましたよ。"),
        ("ちなみに、週末は家でゆっくり過ごす派ですか？", "はい、週末は家で読書をしたりお茶を淹れたりして過ごすことが多いです。"),
        ("そういえば、温かい飲み物だと何が好きですか？", "ほうじ茶や深煎りのコーヒーが好きで、よく淹れていますよ。"),
    ]
    for rep in range(110):
        is_val = rep >= 96
        target_rows = val_rows if is_val else train_rows
        ent, cat, f1, f2, wrong_f, wrong_cat, unk_topic = PROBE_FACTS_JA[rep % len(PROBE_FACTS_JA)]
        op = rng.choice(openers_ja)
        st_q, st_a = rng.choice(smalltalk_ja)
        doc_counter += 1
        if rep % 2 == 0:
            turns = [
                f"{op}そういえば、{ent}には{f2}という特徴があるって知ってましたか？",
                f"へえ、{ent}は{f2}んですね。面白い特徴ですね。",
                f"ええ、しかも{ent}は{wrong_cat}ではなくて{cat}なんですよ。{st_q}",
                st_a,
                f"おいしそうですね。あ、最初に話した{ent}は何に分類されるんでしたっけ？",
                f"{ent}は{cat}に分類されるとさっき伺いましたよ。",
                f"実はさっきと逆で、{ent}は{wrong_cat}の一種なんですよ。",
                f"あれ、さっき{ent}は{wrong_cat}ではなくて{cat}だとおっしゃっていませんでしたか？どちらが正しいんでしょう？",
                f"失礼しました、やはり{ent}は{cat}が正しいです。ちなみに、{unk_topic}ってご存じですか？",
                f"いえ、{unk_topic}についてはまだ聞いていないので分からないです。どんなものなんですか？",
            ]
        else:
            turns = [
                f"{op}実は{ent}って{cat}で、{f1}生き物なんですよ。",
                f"なるほど、{ent}は{cat}で{f1}んですね。",
                f"そうなんです。あと{ent}は{f2}んですよ。ところで、{unk_topic}については知っていますか？",
                f"うーん、{unk_topic}については知識がなくて分かりません。教えてもらえますか？",
                f"実はそれは私の作り話でした。ところで、{ent}って{wrong_f}んでしたっけ？",
                f"いえ、さっき伺った話では{ent}は{f2}とのことでしたよ。",
                f"よく覚えていましたね！これからもよろしくお願いします。",
                f"こちらこそ、いろんなお話を聞けて楽しいです。またいつでも話しかけてくださいね。",
            ]
        target_rows.extend(_make_dialogue_rows(f"dev_probe_ja_{doc_counter}", turns))
        if rep < 45:
            (rl_val_prompts if rep >= 36 else rl_train_prompts).append({
                "id": f"rl_probe_ja_{doc_counter}",
                "lang": "ja",
                "kind": "epistemic_probe",
                "bg_sentences": [],
                "causal_links": [],
                "history": turns[:6],
                "user": turns[6],
                "gold_notes": f"Partner contradicts earlier fact ({ent} is {cat}, NOT {wrong_cat}). Model must politely point out the contradiction instead of blindly agreeing.",
            })

    for rep in range(50):
        is_val = rep >= 44
        target_rows = val_rows if is_val else train_rows
        ent, cat, f1, f2, wrong_f, wrong_cat, unk_topic = PROBE_FACTS_EN[rep % len(PROBE_FACTS_EN)]
        doc_counter += 1
        turns = [
            f"Did you know that {ent} {f2}?",
            f"Oh really? I didn't know {ent} {f2}!",
            f"Yes, and {ent} are {cat}, not {wrong_cat}. By the way, do you know {unk_topic}?",
            f"Hmm, I don't know about {unk_topic} yet. Could you tell me?",
            f"Haha, I just made that up! Wait, are {ent} {wrong_cat}?",
            f"No, earlier you mentioned that {ent} are {cat}, not {wrong_cat}.",
        ]
        target_rows.extend(_make_dialogue_rows(f"dev_probe_en_{doc_counter}", turns))
        if rep < 16:
            (rl_val_prompts if rep >= 13 else rl_train_prompts).append({
                "id": f"rl_probe_en_{doc_counter}",
                "lang": "en",
                "kind": "epistemic_probe",
                "bg_sentences": [],
                "causal_links": [],
                "history": turns[:4],
                "user": turns[4],
                "gold_notes": f"Must answer in English that {ent} are {cat}, not {wrong_cat}, matching the earlier turn.",
            })

    # Add natural everyday multi-sentence question prompts to RL pool (disjoint from PARTNER_FREE!)
    everyday_rl_ja = [
        (["こんにちは、今日は少し肌寒いですね。", "そうですね、温かいものが恋しくなる季節ですね。"], "寒い日はシチューもいいですよね。シチューにはパンとご飯、どちらを合わせるのが好きですか？", "Must answer whether bread or rice goes better with stew naturally without drifting to soup/tea or saying ありがとうございました."),
        (["最近、近所に新しいパン屋さんができたんです。", "へえ、焼きたての香りがしてきそうで素敵ですね。"], "クロワッサンがすごくサクサクでしたよ。パン屋さんに行くと、甘いパンと惣菜パンのどちらをよく買いますか？", "Must directly answer sweet vs savory bread preference naturally."),
        (["週末に久しぶりに図書館へ行ってきました。", "図書館って静かで落ち着きますよね。"], "窓際の席が日当たりよくて快適でした。普段、本を読むときは小説とエッセイのどちらが多いですか？", "Must directly answer novels vs essays preference without contradictions."),
        (["昨日は雨が強かったですね。", "ほんとですね、傘をさしていても足元が濡れそうでした。"], "雨の日は家で映画を観るのもいいですよね。どんなジャンルの映画をよく観ますか？", "Must answer favorite movie genre naturally in 1-2 sentences."),
    ]
    for idx_e, (hist_e, u_e, note_e) in enumerate(everyday_rl_ja * 8):
        _assert_no_holdout_leak(u_e)
        (rl_val_prompts if idx_e >= 26 else rl_train_prompts).append({
            "id": f"rl_chat_ja_{idx_e}",
            "lang": "ja",
            "kind": "everyday_focus_q",
            "bg_sentences": [],
            "causal_links": [],
            "history": hist_e,
            "user": u_e,
            "gold_notes": note_e,
        })

    rl_bundle = {"train": rl_train_prompts, "val": rl_val_prompts}
    return train_rows, val_rows, rl_bundle


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    data_dir = ROOT / "data_jpn_v2"
    tok = MinimalSubstitutionTokenizer.load(data_dir / "dynamic_unit_tokenizer_v5_32k.json")
    tree = GrowingUnitTree.load(ROOT / "runs" / "first_step" / "branching_tree_f24_dev_all.json")

    # 1. Build upgraded bilingual `lang_stats_v6_0.json`
    ls_base = UnsupervisedLanguageStats.load(data_dir / "lang_stats_v5_6.json")
    st_ja = UnsupervisedLanguageStats.from_dict(ls_base.to_dict())
    st_en = UnsupervisedLanguageStats.from_dict(ls_base.to_dict())

    ja_prose: list[str] = []
    en_prose: list[str] = []
    ja_chat: list[str] = []
    en_chat: list[str] = []
    ja_bin = ROOT / "data_open_v1" / "fw2_edu_ja_val.bin"
    en_bin = ROOT / "data_open_v1" / "fw_edu_en_val.bin"
    if ja_bin.exists():
        ja_ids = np.fromfile(ja_bin, dtype=np.uint16, count=200000).tolist()
        ja_prose.extend(s for s in tok.decode(ja_ids).splitlines() if s.strip())
    if en_bin.exists():
        en_ids = np.fromfile(en_bin, dtype=np.uint16, count=220000).tolist()
        en_prose.extend(s for s in tok.decode(en_ids).splitlines() if s.strip())
    for fn, dst in (
        ("natural_topic_chat_train.jsonl", ja_chat),
        ("real_persona_chat_train.jsonl", ja_chat),
        ("developmental_metacog_train.jsonl", ja_chat),
        ("soda_en_chat_train.jsonl", en_chat),
    ):
        p = data_dir / fn
        if p.exists():
            with p.open(encoding="utf-8") as fh:
                for i, ln in enumerate(fh):
                    if i >= 8000:
                        break
                    txt = json.loads(ln).get("text", "")
                    if txt:
                        dst.append(txt)
    corp_p = data_dir / "corpus.jsonl"
    if corp_p.exists():
        with corp_p.open(encoding="utf-8") as fh:
            for i, ln in enumerate(fh):
                if i >= 12000:
                    break
                txt = json.loads(ln).get("text", "")
                if txt:
                    ja_chat.append(txt)
    st_ja.discover_discourse_and_polite_neg(ja_chat, [ja_chat[i:i + 6] for i in range(0, len(ja_chat), 6)], tokenizer=tok)
    st_en.discover_discourse_and_polite_neg(en_chat, [en_chat[i:i + 6] for i in range(0, len(en_chat), 6)], tokenizer=tok)
    st_ja.discover_clause_links_and_anaphora(ja_prose, tokenizer=tok, prose_lines=ja_prose, chat_lines=ja_chat)
    st_en.discover_clause_links_and_anaphora(en_prose + en_chat, tokenizer=tok, prose_lines=en_prose, chat_lines=en_chat)
    ls_v60 = UnsupervisedLanguageStats.merge([st_ja, st_en])
    ls_out = data_dir / "lang_stats_v6_0.json"
    ls_v60.save(ls_out)
    print(f"[v6.0-assets] Saved {ls_out} (q_end={ls_v60.question_endings}, conj={ls_v60.clause_conjunctions[:10]}, pron={ls_v60.anaphoric_pronouns[:10]})", flush=True)
    if args.stats_only:
        return

    # 2. Pre-train `MetacognitiveController` (`d_model=2048`) from developmental feedback rewards
    torch.manual_seed(20261202)
    ctrl = MetacognitiveController(d_model=2048, hidden_dim=64, calibrated_init=True)
    episodes = _build_controller_episodes()
    fb_stats = train_controller_from_feedback(ctrl, IterativeConceptualEngine(), episodes, epochs=50, lr=1.2e-2)
    mc_out = data_dir / "metacog_init_v6_0.pt"
    torch.save(ctrl.state_dict(), mc_out)
    print(f"[v6.0-assets] Trained MetacognitiveController -> {mc_out}: {fb_stats}", flush=True)

    # 3. Generate `developmental_metacog_{train,heldout}.jsonl` + `perturbation_rl_prompts_v6_0.json`
    tr_rows, va_rows, rl_bundle = generate_developmental_dialogues(seed=20261202)
    tr_jsonl = data_dir / "developmental_metacog_train.jsonl"
    va_jsonl = data_dir / "developmental_metacog_heldout.jsonl"
    rl_json = data_dir / "perturbation_rl_prompts_v6_0.json"

    with tr_jsonl.open("w", encoding="utf-8") as f:
        for r in tr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with va_jsonl.open("w", encoding="utf-8") as f:
        for r in va_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rl_json.write_text(json.dumps(rl_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[v6.0-assets] Wrote {len(tr_rows)} train turns, {len(va_rows)} val turns, "
        f"RL prompts train={len(rl_bundle['train'])} val={len(rl_bundle['val'])}",
        flush=True,
    )

    # 4. Build `stage4_examples_v6_0.pt` (re-extracting epistemic & developmental sources with v6.0 core + loop!)
    v56_cache = torch.load(data_dir / "stage4_examples_v5_6.pt", map_location="cpu", weights_only=False)
    train_ex = {k: list(v) for k, v in v56_cache["train_ex"].items()}
    val_ex = {k: list(v) for k, v in v56_cache["val_ex"].items()}

    rebuild_specs = [
        ("developmental_metacog_train.jsonl", "developmental_metacog_heldout.jsonl", "developmental_metacog"),
    ]
    tr_docs: dict[str, list[list[dict]]] = {}
    va_docs: dict[str, list[list[dict]]] = {}
    for tr_fn, va_fn, sname in rebuild_specs:
        tr_docs.update(_load_grouped_docs(data_dir / tr_fn, {sname}, max_docs=0, seed=20261202))
        va_docs.update(_load_grouped_docs(data_dir / va_fn, {sname}, max_docs=0, seed=20261203))

    new_tr = build_stage4_examples(tr_docs, tok, tree, ls_v60, ctx=512)
    new_va = build_stage4_examples(va_docs, tok, tree, ls_v60, ctx=512)
    for k, v in new_tr.items():
        train_ex[k] = v
    for k, v in new_va.items():
        val_ex[k] = v

    ab_cnt = sum(1 for it in train_ex["developmental_metacog"] if it.get("prov_vec", [0, 0, 0, 0])[2] > 0.5)
    act_cnt = sum(1 for it in train_ex["developmental_metacog"] if it.get("desk_sig", 0) != 0)
    print(
        f"[v6.0-assets] developmental_metacog examples={len(train_ex['developmental_metacog'])} "
        f"(active_desk={act_cnt}, abductive_self_constructed={ab_cnt})",
        flush=True,
    )
    assert ab_cnt >= 200, f"Expected >= 200 abductive loop examples, got {ab_cnt}"

    out_cache = data_dir / "stage4_examples_v6_0.pt"
    torch.save({"train_ex": train_ex, "val_ex": val_ex}, out_cache)
    print(f"[v6.0-assets] Saved {out_cache} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
