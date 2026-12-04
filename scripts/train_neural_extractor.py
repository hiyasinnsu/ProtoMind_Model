"""Stage 1 Trainer for NeuralWorkspaceExtractor & ConceptJEPA (Strategy X v7.1, Principle-7 Clean).

Trains ONLY lightweight extractor/JEPA heads (~5.7M params total) over cached hidden states
of our own frozen 563M ProtoMindLM (zero manual negation labels, zero holdout leakage):
1. Self-bootstrap clauses & polarity from Stage 4 corpus via our own unsupervised frozen
   `WorkspaceExtractor` (distributional `UnsupervisedLanguageStats.neg_units`, zero external teacher).
2. Disjoint domain positives, `IS_A`, positive causality, and natural punctuation (`?`/`？` vs `.`/`。`)
   with counterfactual slot-flip regularization (Principle 7: NEVER assign manual `-1` negation templates).
3. Self-supervised ConceptJEPA InfoNCE + cosine prediction over paraphrase & causal pairs.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.concept_jepa import ConceptJEPA  # noqa: E402
from models.neural_extractor import (  # noqa: E402
    N_REL_TYPES,
    N_SPAN_TAGS,
    POL_VAL_TO_IDX,
    REL_TYPE_ATTR,
    REL_TYPE_CAUSAL_NEG,
    REL_TYPE_CAUSAL_POS,
    REL_TYPE_IS_A,
    NeuralWorkspaceExtractor,
    align_substrings_to_bio_tags,
)
from models.protomind_core import ACT_ASK_WH, ACT_ASK_YN, ACT_ASSERT, ACT_SOCIAL, N_ACTS, REL_IS_A  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402

HOLDOUT_FORBIDDEN = (
    "penguin", "seal", "platypus", "cactus", "cacti", "kiwi", "dodo", "ostrich",
    "ペンギン", "アザラシ", "カモノハシ", "サボテン", "キーウィ", "ドードー", "ダチョウ",
)

TRAIN_DOMAINS: list[dict[str, Any]] = [
    {"ja_sub": "ワシ", "ja_sup": "猛禽類", "ja_sub2": "イヌワシ", "en_sub": "Eagles", "en_sup": "birds", "en_sub2": "Golden eagles", "ja_pos": ("空を飛べ", "羽を持", "魚を捕らえ"), "ja_neg": ("泳げ", "角を持", "夜行性"), "en_pos": ("fly high", "have sharp talons", "hunt fish"), "en_neg": ("swim underwater", "hibernate", "breathe underwater"), "ja_c": ("翼が大きく広がる", "視力が鋭い", "風をとらえる"), "ja_e": ("長く滑空でき", "獲物を見つけ", "高く舞い上が"), "ja_neg_e": ("狭所を抜け", "地面を掘"), "en_c": ("strong broad wings", "keen eyesight", "rising warm air"), "en_e": ("gliding far", "spotting prey", "soaring high"), "en_neg_e": ("digging burrows", "squeezing into holes")},
    {"ja_sub": "クジラ", "ja_sup": "哺乳類", "ja_sub2": "シロナガスクジラ", "en_sub": "Whales", "en_sup": "mammals", "en_sub2": "Blue whales", "ja_pos": ("泳ぎが速い", "肺で呼吸し", "脂肪が厚い"), "ja_neg": ("えらを持", "陸を歩け", "卵を産み"), "en_pos": ("swim fast", "breathe air", "have thick blubber"), "en_neg": ("have gills", "walk on land", "lay eggs"), "ja_c": ("冷たい海で暮らす", "厚い脂肪が増える", "体が大きい"), "ja_e": ("体温を保て", "遠くへ泳げ", "脂肪が増え"), "ja_neg_e": ("素早く陸を走", "空を飛べ"), "en_c": ("living in cold oceans", "thick blubber grows", "massive body weight"), "en_e": ("staying warm", "diving deep", "storing energy"), "en_neg_e": ("climbing trees", "running on land")},
    {"ja_sub": "イルカ", "ja_sup": "哺乳類", "ja_sub2": "ハンドウイルカ", "en_sub": "Dolphins", "en_sup": "mammals", "en_sub2": "Bottlenose dolphins", "ja_pos": ("知能が高い", "音波を使", "群れで泳ぐ"), "ja_neg": ("冷血動物", "羽毛を持", "鱗を持"), "en_pos": ("use echolocation", "swim in pods", "breathe air"), "en_neg": ("have feathers", "lay eggs", "have scales"), "ja_c": ("音で反響を聴く", "流線型の体を持", "群れで協力する"), "ja_e": ("獲物の位置が分かり", "水の抵抗が減り", "狩りが成功し"), "ja_neg_e": ("砂漠で生き", "羽ばたいて飛"), "en_c": ("using sound waves", "streamlined bodies", "pod teamwork"), "en_e": ("locating fish", "swimming effortlessly", "catching prey"), "en_neg_e": ("living in dry deserts", "flying in clouds")},
    {"ja_sub": "サケ", "ja_sup": "魚類", "ja_sub2": "ベニザケ", "en_sub": "Salmon", "en_sup": "fish", "en_sub2": "Sockeye salmon", "ja_pos": ("川を遡上し", "えらで呼吸し", "うろこを持"), "ja_neg": ("肺で呼吸し", "空を飛べ", "毛皮を持"), "en_pos": ("swim upstream", "breathe with gills", "have fins"), "en_neg": ("have lungs", "have fur", "walk on land"), "ja_c": ("強い尾ひれを持", "流れに逆らう", "塩分に適応する"), "ja_e": ("急流を登れ", "川へ戻れ", "海で成長し"), "ja_neg_e": ("乾いた陸に留ま", "枝に止ま"), "en_c": ("strong tail muscles", "cold clean rivers", "navigating scents"), "en_e": ("leaping waterfalls", "finding spawning grounds", "surviving rapids"), "en_neg_e": ("surviving dry land", "perching on branches")},
    {"ja_sub": "コウモリ", "ja_sup": "哺乳類", "ja_sub2": "オオコウモリ", "en_sub": "Bats", "en_sup": "mammals", "en_sub2": "Fruit bats", "ja_pos": ("夜に飛べ", "音波を出", "翼を持"), "ja_neg": ("鳥類", "羽毛を持", "くちばしを持"), "en_pos": ("fly at night", "have wings", "use sound echoes"), "en_neg": ("have feathers", "lay eggs", "have beaks"), "ja_c": ("薄い翼膜を持", "暗闇で音を出す", "洞窟で休む"), "ja_e": ("夜に飛び回れ", "障害物を避け", "涼しく過ごせ"), "ja_neg_e": ("昼の強い光を好", "水中を泳ぎ"), "en_c": ("thin wing membranes", "emitting ultrasonic clicks", "roosting in caves"), "en_e": ("flying in darkness", "detecting insects", "avoiding obstacles"), "en_neg_e": ("swimming underwater", "running fast")},
    {"ja_sub": "カエル", "ja_sup": "両生類", "ja_sub2": "アマガエル", "en_sub": "Frogs", "en_sup": "amphibians", "en_sub2": "Tree frogs", "ja_pos": ("水辺に住み", "高く跳べ", "皮膚が湿って"), "ja_neg": ("爬虫類", "乾いた鱗を持", "空を飛べ"), "en_pos": ("jump high", "live near water", "have moist skin"), "en_neg": ("have dry scales", "fly high", "have feathers"), "ja_c": ("後ろ足が長い", "湿った皮膚を保つ", "水かきを持"), "ja_e": ("遠くへ跳べ", "水中で呼吸でき", "よく泳げ"), "ja_neg_e": ("砂漠に長居し", "凍った地面を好"), "en_c": ("long hind legs", "wet permeable skin", "webbed toes"), "en_e": ("leaping far", "absorbing oxygen", "swimming smoothly"), "en_neg_e": ("surviving dry deserts", "enduring freezing air")},
    {"ja_sub": "キツネ", "ja_sup": "哺乳類", "ja_sub2": "ホッキョクギツネ", "en_sub": "Foxes", "en_sup": "mammals", "en_sub2": "Arctic foxes", "ja_pos": ("耳が大き", "素早く走れ", "毛皮が厚い"), "ja_neg": ("水中動物", "えらを持", "空を飛べ"), "en_pos": ("run swiftly", "have thick fur", "hear faint sounds"), "en_neg": ("have gills", "fly high", "live underwater"), "ja_c": ("厚い冬の毛を持", "聴覚が鋭い", "雪上で足が広い"), "ja_e": ("寒さに耐えられ", "雪の下の獲物を聞", "雪に沈みにくい"), "ja_neg_e": ("熱帯で涼しくし", "海で暮らせ"), "en_c": ("dense winter fur", "sharp hearing", "furred wide paws"), "en_e": ("withstanding freezing winds", "locating hidden prey", "walking on snow"), "en_neg_e": ("cooling in heat", "diving in oceans")},
    {"ja_sub": "フクロウ", "ja_sup": "鳥類", "ja_sub2": "メンフクロウ", "en_sub": "Owls", "en_sup": "birds", "en_sub2": "Barn owls", "ja_pos": ("夜行性", "静かに飛べ", "首が回る"), "ja_neg": ("泳ぎが得意", "歯を持", "爬虫類"), "en_pos": ("fly silently", "hunt at night", "have soft feathers"), "en_neg": ("have teeth", "swim underwater", "are reptiles"), "ja_c": ("柔らかな羽の縁を持", "目が大きい", "夜の音に敏感"), "ja_e": ("羽音が消え", "暗い森で見え", "獲物に気づかれにくい"), "ja_neg_e": ("真昼に群れで泳", "水中を潜水"), "en_c": ("fringed soft feathers", "large dark eyes", "asymmetrical ears"), "en_e": ("gliding silently", "gathering dim light", "pinpointing rustles"), "en_neg_e": ("swimming deep", "galloping on plains")},
    {"ja_sub": "鉄", "ja_sup": "金属", "ja_sub2": "鋳鉄", "en_sub": "Iron", "en_sup": "metals", "en_sub2": "Cast iron", "ja_pos": ("磁石につき", "電気を通し", "硬く強い"), "ja_neg": ("透明", "木製", "プラスチック"), "en_pos": ("conducts electricity", "is magnetic", "is dense and strong"), "en_neg": ("is transparent", "floats lightly", "grows like plants"), "ja_c": ("水と空気に触れ", "炭素を多く含", "熱を加える"), "ja_e": ("表面が錆び", "脆くなり", "形が変えられ"), "ja_neg_e": ("光をそのまま通し", "水面に浮き"), "en_c": ("moisture and oxygen", "high carbon content", "intense heat"), "en_e": ("forming rust", "becoming brittle", "softening for shaping"), "en_neg_e": ("passing clear light", "floating on water")},
    {"ja_sub": "銅", "ja_sup": "金属", "ja_sub2": "純銅", "en_sub": "Copper", "en_sup": "metals", "en_sub2": "Pure copper", "ja_pos": ("電気がよく通り", "熱を伝えやす", "赤みがかった色"), "ja_neg": ("磁石に強くつ", "透明", "燃えやすい木材"), "en_pos": ("conducts heat well", "conducts electricity easily", "is reddish"), "en_neg": ("is transparent", "attracts magnets strongly", "burns like paper"), "ja_c": ("自由電子が多い", "電線に使われ", "空気に長く晒"), "ja_e": ("電流が流れやす", "発熱が少なく済", "緑青が出"), "ja_neg_e": ("電流を遮断し", "磁石に張り付き"), "en_c": ("free electrons", "low electrical resistance", "long exposure to damp air"), "en_e": ("carrying current cleanly", "reducing energy loss", "turning greenish"), "en_neg_e": ("blocking electric charge", "sticking to magnets")},
    {"ja_sub": "ガラス", "ja_sup": "固体", "ja_sub2": "強化ガラス", "en_sub": "Glass", "en_sup": "solids", "en_sub2": "Tempered glass", "ja_pos": ("光を通し", "水を通さず", "硬くて滑らか"), "ja_neg": ("金属", "電気をよく通", "しなやかに曲がる"), "en_pos": ("is transparent", "blocks water", "has a smooth surface"), "en_neg": ("is metallic", "bends like rubber", "conducts electricity"), "ja_c": ("結晶が規則並ばない", "強い衝撃を受け", "表面が平滑"), "ja_e": ("光が通り抜け", "割れやすくなり", "清潔に保て"), "ja_neg_e": ("鉄のように曲がり", "磁石につき"), "en_c": ("amorphous structure", "sharp sudden impact", "nonporous smooth surface"), "en_e": ("letting light pass", "shattering quickly", "resisting stains"), "en_neg_e": ("bending cleanly", "conducting electric current")},
    {"ja_sub": "竹", "ja_sup": "植物", "ja_sub2": "モウソウチク", "en_sub": "Bamboo", "en_sup": "plants", "en_sub2": "Moso bamboo", "ja_pos": ("成長が速い", "中が空洞", "節を持"), "ja_neg": ("金属", "動物", "花だけで育つ"), "en_pos": ("grows rapidly", "has hollow stems", "has jointed nodes"), "en_neg": ("is a metal", "walks around", "contains steel"), "ja_c": ("地下茎が広が", "節ごとに壁がある", "水分を吸い上げ"), "ja_e": ("春に急成長し", "風にしなやかに耐え", "緑が濃くなり"), "ja_neg_e": ("冬に金属化し", "石のように沈み"), "en_c": ("extensive underground rhizomes", "hollow segmented culms", "rapid cell elongation"), "en_e": ("shooting upward fast", "flexing without snapping", "forming dense groves"), "en_neg_e": ("sinking like iron", "rusting in rain")},
    {"ja_sub": "モグラ", "ja_sup": "哺乳類", "ja_sub2": "アズマモグラ", "en_sub": "Moles", "en_sup": "mammals", "en_sub2": "Eastern moles", "ja_pos": ("土を掘れ", "前足が大きい", "触覚が鋭い"), "ja_neg": ("目がよく見え", "空を飛べ", "木に登り"), "en_pos": ("dig tunnels", "have large forepaws", "have sensitive snouts"), "en_neg": ("see sharply", "fly high", "live in treetops"), "ja_c": ("暗い土の中で暮らす", "前足に力を集中する", "光をあまり浴びない"), "ja_e": ("視覚が退化し", "硬い土を掘れ", "触覚が発達し"), "ja_neg_e": ("遠くがはっきり見え", "速く飛び回れ"), "en_c": ("living underground in darkness", "digging heavy soil", "focusing on touch"), "en_e": ("weak eyesight develops", "excavating tunnels fast", "sensitive whiskers grow"), "en_neg_e": ("spotting distant hawks", "gliding through clouds")},
    {"ja_sub": "カメ", "ja_sup": "爬虫類", "ja_sub2": "ウミガメ", "en_sub": "Turtles", "en_sup": "reptiles", "en_sub2": "Sea turtles", "ja_pos": ("硬い甲羅を持", "長寿な種が多", "卵を産む"), "ja_neg": ("羽毛を持", "哺乳類", "毛皮を持"), "en_pos": ("have hard shells", "lay eggs", "are cold-blooded"), "en_neg": ("have fur", "give live birth", "are warm-blooded"), "ja_c": ("硬い甲羅を背負う", "重たい甲羅を持", "太陽で体を温め"), "ja_e": ("外敵から身を守れ", "動くのがゆっくり", "活動でき"), "ja_neg_e": ("陸上を全力疾走し", "寒冷地で活動"), "en_c": ("carrying heavy armor shells", "absorbing sunlight", "retracting inside shells"), "en_e": ("protecting soft bodies", "warming blood slowly", "walking slowly on land"), "en_neg_e": ("sprinting like cheetahs", "staying warm in blizzards")},
]

DEV_DOMAINS: list[dict[str, Any]] = [
    {"ja_sub": "チーター", "ja_sup": "哺乳類", "ja_sub2": "キングチーター", "en_sub": "Cheetahs", "en_sup": "mammals", "en_sub2": "King cheetahs", "ja_pos": ("非常に速く走れ", "斑点模様を持", "昼に狩りをす"), "ja_neg": ("木登りが大得意", "夜中に飛べ", "海に住み"), "en_pos": ("sprint extremely fast", "have spotted coats", "hunt by day"), "en_neg": ("fly through clouds", "swim deep underwater", "hibernate all winter"), "ja_c": ("背骨が柔らかくしなる", "脚が細長い", "爪が引っ込まない"), "ja_e": ("歩幅が大きく伸び", "加速が速くなり", "地面を強く蹴れ"), "ja_neg_e": ("水中で長時間息が続", "枝に鋭く引っ掛か"), "en_c": ("flexible curved spine", "long slender legs", "non-retractable claws"), "en_e": ("striding wide distances", "accelerating rapidly", "gripping soil tightly"), "en_neg_e": ("gliding across oceans", "perching effortlessly on twigs")},
    {"ja_sub": "ウサギ", "ja_sup": "哺乳類", "ja_sub2": "ノウサギ", "en_sub": "Rabbits", "en_sup": "mammals", "en_sub2": "Snowshoe hares", "ja_pos": ("長い耳を持", "草を食べ", "跳ねて移動す"), "ja_neg": ("肉食の猛獣", "空を飛べ", "鱗を持"), "en_pos": ("have long ears", "eat grasses", "hop swiftly"), "en_neg": ("are carnivores", "have fish scales", "fly at night"), "ja_c": ("大きな耳が立ってい", "後ろ足が発達してい", "警戒心が高い"), "ja_e": ("周囲の音を拾え", "急発進で逃げ", "危険を早く察知し"), "ja_neg_e": ("重い獲物を引きず", "海中で呼吸"), "en_c": ("tall mobile ears", "powerful hind legs", "alert wide vision"), "en_e": ("catching faint sounds", "leaping quickly away", "spotting approaching predators"), "en_neg_e": ("hunting big lions", "diving below coral reefs")},
    {"ja_sub": "カエデ", "ja_sup": "植物", "ja_sub2": "イロハモミジ", "en_sub": "Maples", "en_sup": "trees", "en_sub2": "Sugar maples", "ja_pos": ("秋に紅葉し", "手のひら状の葉", "種子がプロペラ状"), "ja_neg": ("動物", "金属", "海底に生え"), "en_pos": ("turn red in autumn", "have winged seeds", "produce sweet sap"), "en_neg": ("swim underwater", "are made of metal", "walk on legs"), "ja_c": ("秋に気温が下がる", "翼のある種子を持", "日光が葉に当た"), "ja_e": ("葉が赤く色づき", "風に運ばれて散らば", "糖分が作られ"), "ja_neg_e": ("冬でも青い葉を保", "鉄のように錆び"), "en_c": ("cool autumn nights", "winged samara seeds", "sunny summer leaves"), "en_e": ("turning bright red", "spinning widely in wind", "making sugary sap"), "en_neg_e": ("staying green in blizzards", "rusting like iron")},
]


def _check_no_holdout_leak(items: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> None:
    for ex in items:
        low = ex["text"].lower()
        for fw in HOLDOUT_FORBIDDEN:
            assert fw not in low, f"Holdout leak ({fw!r}) in training example: {ex}"
    for a, b in pairs:
        la, lb = a.lower(), b.lower()
        for fw in HOLDOUT_FORBIDDEN:
            assert fw not in la and fw not in lb, f"Holdout leak ({fw!r}) in JEPA pair: {(a, b)}"


def _build_domain_examples(domains: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    examples: list[dict[str, Any]] = []
    jepa_pairs: list[tuple[str, str]] = []

    def _add(text: str, act: int, pol: int, rel: int, ent: str, el: str = "", tgt: str = "") -> None:
        examples.append({
            "text": text, "act": act, "pol": pol, "rel": rel,
            "ent": ent, "el": el, "tgt": tgt,
        })

    for d in domains:
        js, jsup, js2 = d["ja_sub"], d["ja_sup"], d["ja_sub2"]
        es, esup, es2 = d["en_sub"], d["en_sup"], d["en_sub2"]

        # IS_A taxonomy (JA & EN)
        _add(f"{js}は{jsup}です。", ACT_ASSERT, 1, REL_TYPE_IS_A, js, "", jsup)
        _add(f"{js2}は{js}です。", ACT_ASSERT, 1, REL_TYPE_IS_A, js2, "", js)
        _add(f"{js}は{jsup}の一種です。", ACT_ASSERT, 1, REL_TYPE_IS_A, js, "", jsup)
        _add(f"{es} are {esup}.", ACT_ASSERT, 1, REL_TYPE_IS_A, es, "", esup)
        _add(f"{es2} are {es.lower()}.", ACT_ASSERT, 1, REL_TYPE_IS_A, es2, "", es.lower())
        _add(f"{js}は{jsup}ですか？", ACT_ASK_YN, 0, REL_TYPE_IS_A, js, "", jsup)
        _add(f"Are {es.lower()} {esup}?", ACT_ASK_YN, 0, REL_TYPE_IS_A, es.lower(), "", esup)
        jepa_pairs.append((f"{js2}は{js}です。", f"{js}は{jsup}です。"))
        jepa_pairs.append((f"{es2} are {es.lower()}.", f"{es} are {esup}."))

        # Positive attributes + paraphrases
        for p in d["ja_pos"]:
            _add(f"{js}は{p}。", ACT_ASSERT, 1, REL_TYPE_ATTR, js, p)
            _add(f"{js}は{p}です。", ACT_ASSERT, 1, REL_TYPE_ATTR, js, p)
            _add(f"実は{js}は{p}です。", ACT_ASSERT, 1, REL_TYPE_ATTR, js, p)
            _add(f"{js}は{p}ですか？", ACT_ASK_YN, 0, REL_TYPE_ATTR, js, p)
            jepa_pairs.append((f"{js}は{p}。", f"{js}は{p}という特徴があります。"))
        for p in d["en_pos"]:
            pl = p.lower()
            _add(f"{es} {pl}.", ACT_ASSERT, 1, REL_TYPE_ATTR, es, pl)
            _add(f"Actually {es.lower()} {pl}.", ACT_ASSERT, 1, REL_TYPE_ATTR, es.lower(), pl)
            if pl.startswith("have "):
                _add(f"Do {es.lower()} {pl}?", ACT_ASK_YN, 0, REL_TYPE_ATTR, es.lower(), pl)
            elif pl.startswith("is ") or pl.startswith("are "):
                _add(f"Are {es.lower()} {pl.split(' ', 1)[1]}?", ACT_ASK_YN, 0, REL_TYPE_ATTR, es.lower(), pl.split(' ', 1)[1])
            else:
                _add(f"Do {es.lower()} {pl}?", ACT_ASK_YN, 0, REL_TYPE_ATTR, es.lower(), pl)
            jepa_pairs.append((f"{es} {pl}.", f"In general, {es.lower()} {pl}."))

        # Positive Causality ONLY (ENT=cause, EL=effect); polarity -1 is NEVER hand-labeled (Principle 7)
        for c_j, e_j in zip(d["ja_c"], d["ja_e"]):
            _add(f"{c_j}ため、{e_j}。", ACT_ASSERT, 1, REL_TYPE_CAUSAL_POS, c_j, e_j)
            _add(f"{c_j}ので、{e_j}ます。", ACT_ASSERT, 1, REL_TYPE_CAUSAL_POS, c_j, e_j)
            _add(f"{c_j}と、{e_j}。", ACT_ASSERT, 1, REL_TYPE_CAUSAL_POS, c_j, e_j)
            jepa_pairs.append((c_j, e_j))

        for c_e, e_e in zip(d["en_c"], d["en_e"]):
            _add(f"Because {c_e}, {e_e}.", ACT_ASSERT, 1, REL_TYPE_CAUSAL_POS, c_e, e_e)
            _add(f"{c_e} leads to {e_e}.", ACT_ASSERT, 1, REL_TYPE_CAUSAL_POS, c_e, e_e)
            _add(f"{c_e} causes {e_e}.", ACT_ASSERT, 1, REL_TYPE_CAUSAL_POS, c_e, e_e)
            jepa_pairs.append((c_e, e_e))

        # WH questions & Social (natural punctuation cues only)
        _add(f"{js}の特徴は何ですか？", ACT_ASK_WH, 0, REL_TYPE_ATTR, js, "特徴")
        _add(f"{js}がなぜそうなると思いますか？", ACT_ASK_WH, 0, REL_TYPE_ATTR, js, "なぜそうなる")
        _add(f"Why do {es.lower()} have that trait?", ACT_ASK_WH, 0, REL_TYPE_ATTR, es.lower(), "have that trait")
        _add(f"What is {es2.lower()}?", ACT_ASK_WH, 0, REL_TYPE_IS_A, es2.lower(), "")

    for soc in (
        "おはようございます。", "こんにちは！", "ありがとうございます。", "そうですね。",
        "Good morning!", "Hello there!", "Thank you very much.", "Sounds nice!",
    ):
        _add(soc, ACT_SOCIAL, 0, REL_TYPE_ATTR, "", "")

    return examples, jepa_pairs


def _mine_bootstrap_examples(
    agent: UnifiedProtoMindChat,
    limit: int = 650,
    *,
    tr_dict: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Mine balanced JA/EN propositions purely from our own unsupervised `WorkspaceExtractor`."""
    if tr_dict is None:
        cache_p = ROOT / "data_jpn_v2" / "stage4_examples_v6_1.pt"
        if not cache_p.exists():
            return []
        data = torch.load(cache_p, map_location="cpu", weights_only=False)
        tr_dict = data.get("train_ex") if isinstance(data, dict) else None
    if not isinstance(tr_dict, dict):
        return []
    sources = (
        "epistemic_synth",
        "grounded_epistemic",
        "diverse_epistemic",
        "natural_epistemic",
        "soda_en_chat",
        "multiturn_epistemic_v61",
        "natural_topic_chat",
    )
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    reg = agent.core.registry
    bucket_caps = {
        ("ja", 1): int(limit * 0.28),
        ("ja", -1): int(limit * 0.25),
        ("ja", 0): int(limit * 0.12),
        ("en", 1): int(limit * 0.17),
        ("en", -1): int(limit * 0.10),
        ("en", 0): int(limit * 0.08),
    }
    bucket_counts: dict[tuple[str, int], int] = {k: 0 for k in bucket_caps}
    for src in sources:
        if len(out) >= limit:
            break
        items = tr_dict.get(src) or []
        max_scan = 1200 if src in ("soda_en_chat", "diverse_epistemic", "natural_epistemic") else 450
        for ex in items[:max_scan]:
            if len(out) >= limit:
                break
            if not isinstance(ex, dict) or not ex.get("u_ids"):
                continue
            txt = agent.vocab.decode(ex["u_ids"]).strip()
            if not txt or len(txt) < 4 or len(txt) > 100 or txt in seen:
                continue
            lang = "en" if txt.isascii() else "ja"
            if all(bucket_counts[(lang, pv)] >= bucket_caps[(lang, pv)] for pv in (1, -1, 0)):
                continue
            low = txt.lower()
            if any(fw in low for fw in HOLDOUT_FORBIDDEN):
                continue
            ps = agent.extractor.extract_propositions(txt, speaker_id=0, turn_id=1, doc_id="boot")
            if len(ps) != 1:
                continue
            p = ps[0]
            pol_v = int(p.polarity) if int(p.speech_act) == ACT_ASSERT else 0
            bkey = (lang, pol_v)
            if bkey not in bucket_caps or bucket_counts[bkey] >= bucket_caps[bkey]:
                continue
            if p.speech_act == ACT_SOCIAL:
                seen.add(txt)
                out.append({"text": txt, "act": ACT_SOCIAL, "pol": 0, "rel": REL_TYPE_ATTR, "ent": "", "el": "", "tgt": ""})
                bucket_counts[bkey] += 1
            elif p.entity_id is not None:
                ent_s = reg.concept_name(p.entity_id)
                if not ent_s or ent_s == "?" or ent_s.lower() not in low:
                    continue
                if p.element_id == REL_IS_A:
                    if p.target_entity_id is None:
                        continue
                    tgt_s = reg.concept_name(p.target_entity_id)
                    if tgt_s and tgt_s != "?" and tgt_s.lower() in low:
                        seen.add(txt)
                        out.append({"text": txt, "act": int(p.speech_act), "pol": int(p.polarity), "rel": REL_TYPE_IS_A, "ent": ent_s, "el": "", "tgt": tgt_s})
                        bucket_counts[bkey] += 1
                else:
                    el_s = (p.surface_element or reg.element_surface(p.element_id) or "").strip()
                    if el_s and el_s.lower() in low:
                        seen.add(txt)
                        out.append({"text": txt, "act": int(p.speech_act), "pol": int(p.polarity), "rel": REL_TYPE_ATTR, "ent": ent_s, "el": el_s, "tgt": ""})
                        bucket_counts[bkey] += 1
    return out


@torch.no_grad()
def _cache_lm_hidden(
    texts: list[str],
    vocab: Any,
    lm: torch.nn.Module,
    dev: torch.device,
    *,
    max_len: int = 80,
    batch_size: int = 16,
) -> tuple[list[list[int]], torch.Tensor, torch.Tensor]:
    """Encode `texts` using frozen `lm.encode_hidden` and store CPU fp16 hidden states."""
    pad_id = int(getattr(vocab, "stoi", {}).get("<pad>", 0))
    id_lists = [vocab.encode(t)[:max_len] or [pad_id] for t in texts]
    L_max = max(len(ids) for ids in id_lists)
    N = len(texts)
    H_cpu = torch.zeros((N, L_max, int(lm.d_model)), dtype=torch.float16)
    M_cpu = torch.zeros((N, L_max), dtype=torch.bool)
    for start in range(0, N, batch_size):
        chunk = id_lists[start : start + batch_size]
        b_len = max(len(c) for c in chunk)
        x = torch.full((len(chunk), b_len), pad_id, dtype=torch.long, device=dev)
        m = torch.zeros((len(chunk), b_len), dtype=torch.bool, device=dev)
        for bi, ids in enumerate(chunk):
            x[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            m[bi, : len(ids)] = True
        h = lm.encode_hidden(x)
        H_cpu[start : start + len(chunk), :b_len, :].copy_(h.detach().to(device="cpu", dtype=torch.float16))
        M_cpu[start : start + len(chunk), :b_len].copy_(m.detach().cpu())
    return id_lists, H_cpu, M_cpu


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1: Train NeuralWorkspaceExtractor & ConceptJEPA.")
    ap.add_argument("--init-from", default="runs/stage5_pm_v6_1_es_af")
    ap.add_argument("--out", default="runs/stage6_pm_v7_0_s1")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hidden-dim", type=int, default=384)
    ap.add_argument("--d-jepa", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_dir = ROOT / args.init_from
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = UnifiedProtoMindChat.load(init_dir, device=dev)
    d_model = int(agent.lm.d_model)
    vocab = agent.vocab

    train_ex, train_jepa = _build_domain_examples(TRAIN_DOMAINS)
    dev_ex, dev_jepa = _build_domain_examples(DEV_DOMAINS)
    boot_ex: list[dict[str, Any]] = []
    boot_dev_ex: list[dict[str, Any]] = []
    cache_p = ROOT / "data_jpn_v2" / "stage4_examples_v6_1.pt"
    if cache_p.exists():
        print("[Stage1] loading stage4_examples_v6_1.pt once for unsupervised bootstrap...", flush=True)
        cached = torch.load(cache_p, map_location="cpu", weights_only=False)
        boot_ex = _mine_bootstrap_examples(agent, limit=650, tr_dict=cached.get("train_ex"))
        boot_dev_ex = _mine_bootstrap_examples(agent, limit=150, tr_dict=cached.get("val_ex"))
        del cached
    train_ex.extend(boot_ex)
    dev_ex.extend(boot_dev_ex)

    _check_no_holdout_leak(train_ex, train_jepa)
    _check_no_holdout_leak(dev_ex, dev_jepa)

    print(
        f"[Stage1] dataset: train={len(train_ex)} (boot={len(boot_ex)}), "
        f"dev={len(dev_ex)} (disjoint domains), jepa_train={len(train_jepa)}, jepa_dev={len(dev_jepa)}",
        flush=True,
    )

    # Encode all sequences using frozen 563M LM (fp32 on CUDA -> never lm.half() on 2048-d)
    tr_ids, tr_H, tr_M = _cache_lm_hidden([e["text"] for e in train_ex], vocab, agent.lm, dev)
    dv_ids, dv_H, dv_M = _cache_lm_hidden([e["text"] for e in dev_ex], vocab, agent.lm, dev)
    _, j_tr_aH, j_tr_aM = _cache_lm_hidden([p[0] for p in train_jepa], vocab, agent.lm, dev)
    _, j_tr_bH, j_tr_bM = _cache_lm_hidden([p[1] for p in train_jepa], vocab, agent.lm, dev)
    _, j_dv_aH, j_dv_aM = _cache_lm_hidden([p[0] for p in dev_jepa], vocab, agent.lm, dev)
    _, j_dv_bH, j_dv_bM = _cache_lm_hidden([p[1] for p in dev_jepa], vocab, agent.lm, dev)

    # Copy base weights & artifacts to out_dir and free 563M LM VRAM before head training!
    for item in init_dir.iterdir():
        if item.name in ("neural_extractor.pt", "neural_extractor_config.json", "concept_jepa.pt", "concept_jepa_config.json"):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    del agent
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def _build_tensors(exs: list[dict[str, Any]], id_lists: list[list[int]], max_len: int) -> dict[str, torch.Tensor]:
        N = len(exs)
        acts = torch.tensor([int(e["act"]) for e in exs], dtype=torch.long)
        pols = torch.tensor([POL_VAL_TO_IDX.get(int(e["pol"]), 1) for e in exs], dtype=torch.long)
        rels = torch.tensor([int(e["rel"]) for e in exs], dtype=torch.long)
        spans = torch.full((N, max_len), -100, dtype=torch.long)
        for i, (e, ids) in enumerate(zip(exs, id_lists)):
            tags = align_substrings_to_bio_tags(
                ids, vocab, e["text"], ent_text=e["ent"], el_text=e["el"], tgt_text=e["tgt"]
            )
            spans[i, : len(tags)] = torch.tensor(tags, dtype=torch.long)
        return {"act": acts, "pol": pols, "rel": rels, "span": spans}

    tr_lbl = _build_tensors(train_ex, tr_ids, tr_H.size(1))
    dv_lbl = _build_tensors(dev_ex, dv_ids, dv_H.size(1))

    extractor = NeuralWorkspaceExtractor(d_model=d_model, hidden_dim=args.hidden_dim, d_jepa=args.d_jepa).to(dev)
    jepa = ConceptJEPA(d_model=d_model, d_jepa=args.d_jepa).to(dev)
    opt = torch.optim.AdamW(
        list(extractor.parameters()) + [p for p in jepa.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    N_tr = len(train_ex)
    N_j = len(train_jepa)
    best_score = -1.0
    best_ne_state: dict[str, torch.Tensor] | None = None
    best_cj_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}

    for ep in range(1, args.epochs + 1):
        extractor.train()
        jepa.train()
        perm = torch.randperm(N_tr)
        j_perm = torch.randperm(N_j)
        tot_loss = 0.0
        n_steps = 0

        for step_i, start in enumerate(range(0, N_tr, args.batch_size)):
            idx = perm[start : start + args.batch_size]
            hb = tr_H[idx].to(dev, dtype=torch.float32)
            mb = tr_M[idx].to(dev)
            yb_act = tr_lbl["act"][idx].to(dev)
            yb_pol = tr_lbl["pol"][idx].to(dev)
            yb_rel = tr_lbl["rel"][idx].to(dev)
            yb_span = tr_lbl["span"][idx].to(dev)

            out = extractor(hb, mb)
            l_act = F.cross_entropy(out["act_logits"], yb_act)
            l_pol = F.cross_entropy(out["pol_logits"], yb_pol)
            l_rel = F.cross_entropy(out["rel_logits"], yb_rel)
            l_span = F.cross_entropy(out["span_logits"].view(-1, N_SPAN_TAGS), yb_span.view(-1), ignore_index=-100)
            l_cf, _ = NeuralWorkspaceExtractor.counterfactual_flip_loss(out, yb_pol)
            with torch.no_grad():
                tgt_lat = jepa.encode_target(hb, mb)
            l_recon = (1.0 - (out["recon_latent"] * tgt_lat).sum(dim=-1)).mean()

            # Paired ConceptJEPA batch
            j_s = (step_i * args.batch_size) % max(1, N_j - args.batch_size)
            j_idx = j_perm[j_s : j_s + min(args.batch_size, N_j)]
            ha = j_tr_aH[j_idx].to(dev, dtype=torch.float32)
            ma = j_tr_aM[j_idx].to(dev)
            hb_j = j_tr_bH[j_idx].to(dev, dtype=torch.float32)
            mb_j = j_tr_bM[j_idx].to(dev)
            l_jepa, _ = jepa.jepa_loss(ha, ma, hb_j, mb_j)

            loss = l_act + 1.5 * l_pol + 1.5 * l_rel + 2.0 * l_span + 0.6 * l_cf + 0.5 * l_recon + 0.6 * l_jepa
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(extractor.parameters()) + [p for p in jepa.parameters() if p.requires_grad], 1.0)
            opt.step()
            jepa.update_ema(0.99)
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        # Disjoint-domain dev evaluation
        extractor.eval()
        jepa.eval()
        with torch.no_grad():
            d_out = extractor(dv_H.to(dev, dtype=torch.float32), dv_M.to(dev))
            d_act = float((d_out["act_logits"].argmax(-1) == dv_lbl["act"].to(dev)).float().mean().item())
            d_pol = float((d_out["pol_logits"].argmax(-1) == dv_lbl["pol"].to(dev)).float().mean().item())
            d_rel = float((d_out["rel_logits"].argmax(-1) == dv_lbl["rel"].to(dev)).float().mean().item())
            d_sp_t = dv_lbl["span"].to(dev)
            sp_mask = d_sp_t != -100
            d_span = float((d_out["span_logits"].argmax(-1)[sp_mask] == d_sp_t[sp_mask]).float().mean().item())
            _, cf_m = NeuralWorkspaceExtractor.counterfactual_flip_loss(d_out, dv_lbl["pol"].to(dev))
            _, j_m = jepa.jepa_loss(
                j_dv_aH.to(dev, dtype=torch.float32), j_dv_aM.to(dev),
                j_dv_bH.to(dev, dtype=torch.float32), j_dv_bM.to(dev),
            )
            comp = 0.25 * d_act + 0.25 * d_pol + 0.25 * d_rel + 0.25 * d_span
            if comp > best_score:
                best_score = comp
                best_ne_state = {k: v.detach().cpu().clone() for k, v in extractor.state_dict().items()}
                best_cj_state = {k: v.detach().cpu().clone() for k, v in jepa.state_dict().items()}
                best_metrics = {
                    "epoch": ep,
                    "dev_act_acc": round(d_act, 4),
                    "dev_pol_acc": round(d_pol, 4),
                    "dev_rel_acc": round(d_rel, 4),
                    "dev_span_tok_acc": round(d_span, 4),
                    "counterfactual_pol_flip_rate": round(cf_m["cf_flip_acc"], 4),
                    "jepa_dev_top1": round(j_m["jepa_top1"], 4),
                    "jepa_dev_cos_align": round(j_m["jepa_cos_align"], 4),
                }
        if ep in (1, 10, 20, 30, args.epochs):
            print(
                f"[Stage1] ep={ep}/{args.epochs} loss={tot_loss / max(1, n_steps):.4f} "
                f"dev(act={d_act:.3f}, pol={d_pol:.3f}, rel={d_rel:.3f}, span={d_span:.3f}, "
                f"cf_flip={cf_m['cf_flip_acc']:.3f}, jepa_top1={j_m['jepa_top1']:.3f})",
                flush=True,
            )

    assert best_ne_state is not None and best_cj_state is not None
    torch.save(best_ne_state, out_dir / "neural_extractor.pt")
    (out_dir / "neural_extractor_config.json").write_text(json.dumps(extractor.config(), indent=1), encoding="utf-8")
    torch.save(best_cj_state, out_dir / "concept_jepa.pt")
    (out_dir / "concept_jepa_config.json").write_text(json.dumps(jepa.config(), indent=1), encoding="utf-8")

    report = {
        "stage": "strategy_x_stage1_principle7",
        "principle7_no_manual_negation_labels": True,
        "init_from": str(args.init_from),
        "out_dir": str(args.out),
        "train_examples": len(train_ex),
        "bootstrap_examples": len(boot_ex),
        "dev_examples_disjoint": len(dev_ex),
        "bootstrap_dev_examples": len(boot_dev_ex),
        "jepa_train_pairs": len(train_jepa),
        "jepa_dev_pairs": len(dev_jepa),
        "holdout_leakage_checked": True,
        "best_dev_metrics": best_metrics,
        "sec": round(time.time() - t0, 1),
    }
    (out_dir / "stage1_train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE Stage 1 Training:", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
