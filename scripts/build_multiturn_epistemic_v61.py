"""Build diverse bilingual multi-turn epistemic assets & Stage 4 cache for ProtoMind v6.1.

Fixes the `multiturn_epistemic` template-overfit bug discovered in v6.0 (`val NLL = 0.0176`)
and passes strict bilingual WorkspaceExtractor / ProtoMindCore Desk coverage gates:
- Zero holdout leakage: asserts zero occurrences of all forbidden holdout substrings.
- Extracts real casual chat exchanges strictly from split-matched real corpora
  (`natural_topic_chat_{train,heldout}`, `natural_everyday_{train,heldout}`, `soda_en_chat_{train,heldout}`).
- Clean main-clause JA & EN propositions + shared-specifier false/contradictory pairs so both
  JA and EN exercise `DESK_ANSWER`, `DESK_CONFLICT`, `DESK_REVISED`, and `DESK_INQUIRY` (`>= 25%` active).
- Parallelizes `build_stage4_examples` across CPU workers and supports `--dry-run` verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.branching_units import GrowingUnitTree  # noqa: E402
from models.dynamic_unit_tokenizer import MinimalSubstitutionTokenizer  # noqa: E402
from models.protomind_core import DESK_ANSWER, DESK_CONFLICT, DESK_EMPTY, DESK_INQUIRY, DESK_REVISED  # noqa: E402
from models.unified_agent import UnsupervisedLanguageStats, _is_dialogue_row  # noqa: E402
from train_stage4_dialogue import build_stage4_examples  # noqa: E402

DATA_DIR = ROOT / "data_jpn_v2"
SRC_CACHE = DATA_DIR / "stage4_examples_v6_0.pt"
OUT_CACHE = DATA_DIR / "stage4_examples_v6_1.pt"
TOK_PATH = DATA_DIR / "dynamic_unit_tokenizer_v5_32k.json"
STATS_PATH = DATA_DIR / "lang_stats_v6_0.json"
TREE_PATH = ROOT / "runs" / "first_step" / "branching_tree_f24_dev_all.json"

FORBIDDEN_HOLDOUT_SUBSTRINGS = (
    "タコ",
    "octopus",
    "ヘモシアニン",
    "hemocyanin",
    "イルカ",
    "dolphin",
    "ペンギン",
    "penguin",
    "キーウィ",
    "kiwi",
    "ドードー",
    "dodo",
    "ダチョウ",
    "ostrich",
    "クジラ",
    "whale",
    "コアラ",
    "koala",
    "月の裏側",
    "オリンポス",
    "氷底湖",
    "月影ベーカリー",
    "カワセミ",
    "トンボ",
)


def _contains_forbidden(text: str) -> str | None:
    low = text.lower()
    for sub in FORBIDDEN_HOLDOUT_SUBSTRINGS:
        if sub.lower() in low:
            return sub
    return None


def _assert_clean_docs(docs: list[list[dict]], label: str) -> None:
    for doc in docs:
        for row in doc:
            hit = _contains_forbidden(row["text"])
            if hit is not None:
                raise AssertionError(f"Holdout contamination ({hit!r}) in {label}: {row['text']}")


# ---------------------------------------------------------------------------
# Diverse non-benchmark domain facts (JA & EN)
# Every (pred_true, alt_false) shares a lexical head/specifier frame so YN
# traps and contradictions trigger symmetric spec_conflict cleanly.
# Every EN pred uses main-clause `is ...` so WorkspaceExtractor extracts cleanly.
# tuple: (entity, topic_label, pred_true, pred_neg, alt_false, alt_neg, unasked_q, unasked_entity, partner_ent)
# ---------------------------------------------------------------------------
JA_FACTS: list[tuple[str, str, str, str, str, str, str, str, str]] = [
    ("サボテン", "葉の形", "トゲ状の葉を持つ", "トゲ状の葉を持たない", "広い葉を持つ", "広い葉を持たない", "サボテンの根の深さは何センチですか？", "キダチアロエ", "ヤシ"),
    ("ヒマワリ", "花の色", "黄色い花びらを持つ", "黄色い花びらを持たない", "青い花びらを持つ", "青い花びらを持たない", "ヒマワリの種は何グラムありますか？", "コスモス", "スミレ"),
    ("イチョウ", "紅葉の色", "秋に黄色く色づく", "秋に黄色く色づかない", "秋に青く色づく", "秋に青く色づかない", "イチョウの樹齢は何年ですか？", "ケヤキ", "モミジ"),
    ("マングローブ", "生育場所", "汽水域の泥地に育つ", "汽水域の泥地に育たない", "高山の岩場に育つ", "高山の岩場に育たない", "マングローブの樹高は何メートルですか？", "ガジュマル", "ブナ"),
    ("モウセンゴケ", "捕虫方法", "葉の粘液で虫を捕まえる", "葉の粘液で虫を捕まえない", "硬い殻で虫を捕まえる", "硬い殻で虫を捕まえない", "モウセンゴケの開花時刻は何時ですか？", "ハエトリグサ", "ウツボカズラ"),
    ("竹", "茎の特徴", "中空の節のある茎を持つ", "中空の節のある茎を持たない", "固い年輪の幹を持つ", "固い年輪の幹を持たない", "竹の節の間隔は何センチですか？", "ススキ", "アシ"),
    ("蓮", "葉の性質", "表面が水を弾く", "表面が水を弾かない", "表面が水を吸う", "表面が水を吸わない", "蓮の種は何個できますか？", "睡蓮", "アヤメ"),
    ("カタバミ", "葉の動き", "夜に葉を閉じる", "夜に葉を閉じない", "昼に葉を閉じる", "昼に葉を閉じない", "カタバミの種の飛距離は何メートルですか？", "シロツメクサ", "タンポポ"),
    ("フクロウ", "活動時間", "夜に活動する", "夜に活動しない", "昼だけに活動する", "昼だけに活動しない", "フクロウの羽の枚数はいくつですか？", "ミミズク", "ハヤブサ"),
    ("ヤドカリ", "住処", "空き貝殻を背負う", "空き貝殻を背負わない", "木の枝を背負う", "木の枝を背負わない", "ヤドカリの寿命は何年ですか？", "イソギンチャク", "サザエ"),
    ("カメレオン", "狩りの方法", "長い舌で獲物を捕らえる", "長い舌で獲物を捕らえない", "鋭い爪で獲物を捕らえる", "鋭い爪で獲物を捕らえない", "カメレオンの体重は何グラムですか？", "イグアナ", "ヤモリ"),
    ("ビーバー", "巣作り", "木をかじってダムを作る", "木をかじってダムを作らない", "氷を積んでダムを作る", "氷を積んでダムを作らない", "ビーバーの巣の高さは何センチですか？", "カワウソ", "ヌートリア"),
    ("ホタル", "光の仕組み", "化学反応で光る", "化学反応で光らない", "太陽の反射で光る", "太陽の反射で光らない", "ホタルの飛行速度は何キロですか？", "アメンボ", "コオロギ"),
    ("フラミンゴ", "羽の色", "桃色の羽を持つ", "桃色の羽を持たない", "青い羽を持つ", "青い羽を持たない", "フラミンゴの群れの羽数はいくつですか？", "ペリカン", "ツル"),
    ("ハリネズミ", "体の守り", "背中に針を持つ", "背中に針を持たない", "背中に甲羅を持つ", "背中に甲羅を持たない", "ハリネズミの針の本数は何本ですか？", "ヤマアラシ", "モグラ"),
    ("ラッコ", "食事の工夫", "石を使って貝を割る", "石を使って貝を割らない", "尾を使って貝を割る", "尾を使って貝を割らない", "ラッコの潜水記録は何分ですか？", "アシカ", "アザラシ"),
    ("ナマケモノ", "暮らし方", "木の上で暮らす", "木の上で暮らさない", "砂漠の穴で暮らす", "砂漠の穴で暮らさない", "ナマケモノの爪の長さは何センチですか？", "アルマジロ", "アリクイ"),
    ("クラゲ", "体の作り", "透明な柔らかい体を持つ", "透明な柔らかい体を持たない", "硬い骨の体を持つ", "硬い骨の体を持たない", "クラゲの傘の直径は何センチですか？", "ウニ", "ヒトデ"),
    ("カブトムシ", "脚の数", "6本の脚を持つ", "6本の脚を持たない", "8本の脚を持つ", "8本の脚を持たない", "カブトムシの角の長さは何ミリですか？", "クワガタムシ", "コガネムシ"),
    ("クモ", "脚の数", "8本の脚を持つ", "8本の脚を持たない", "6本の脚を持つ", "6本の脚を持たない", "クモの糸の太さは何ミクロンですか？", "ムカデ", "サソリ"),
    ("チェロ", "弦の本数", "4本の弦を持つ", "4本の弦を持たない", "6本の弦を持つ", "6本の弦を持たない", "チェロの駒の高さは何ミリですか？", "コントラバス", "ビオラ"),
    ("ギター", "弦の本数", "6本の弦を持つ", "6本の弦を持たない", "4本の弦を持つ", "4本の弦を持たない", "そのギターの製造年は何年ですか？", "マンドリン", "リュート"),
    ("琴", "弦の本数", "13本の弦を持つ", "13本の弦を持たない", "4本の弦を持つ", "4本の弦を持たない", "琴の胴の木材は何年目ですか？", "三味線", "二胡"),
    ("三味線", "弦の本数", "3本の弦を持つ", "3本の弦を持たない", "8本の弦を持つ", "8本の弦を持たない", "三味線の皮の厚みは何ミリですか？", "琵琶", "ウクレレ"),
    ("クラリネット", "リードの種類", "一枚のリードを使う", "一枚のリードを使わない", "二枚のリードを使う", "二枚のリードを使わない", "クラリネットのキーの重さは何グラムですか？", "オーボエ", "ファゴット"),
    ("土星", "特徴", "氷と岩の環を持つ", "氷と岩の環を持たない", "溶岩の環を持つ", "溶岩の環を持たない", "土星の今年の大気温度は何度ですか？", "海王星", "木星"),
    ("金星", "大気", "二酸化炭素の大気を持つ", "二酸化炭素の大気を持たない", "酸素だけの大気を持つ", "酸素だけの大気を持たない", "金星の今日の風速は何メートルですか？", "水星", "火星"),
    ("木星", "模様", "大赤斑の渦を持つ", "大赤斑の渦を持たない", "緑色の環を持つ", "緑色の環を持たない", "木星の衛星の総数は正確に何個ですか？", "天王星", "冥王星"),
    ("プリズム", "光の性質", "白い光を七色に分ける", "白い光を七色に分けられない", "赤い光を青一色に変える", "赤い光を青一色に変えない", "そのプリズムの重さは何グラムですか？", "凹レンズ", "分光器"),
    ("磁鉄鉱", "性質", "鉄を引き寄せる性質がある", "鉄を引き寄せる性質がない", "木を引き寄せる性質がある", "木を引き寄せる性質がない", "その鉱石の採掘日はいつですか？", "黄鉄鉱", "赤鉄鉱"),
    ("琥珀", "成り立ち", "樹液の化石である", "樹液の化石ではない", "溶岩の化石である", "溶岩の化石ではない", "その琥珀の価格はいくらですか？", "翡翠", "珊瑚"),
    ("黒曜石", "成り立ち", "火山ガラスの仲間である", "火山ガラスの仲間ではない", "植物繊維の塊である", "植物繊維の塊ではない", "その黒曜石の重さは何キロですか？", "花崗岩", "安山岩"),
    ("石英", "結晶の形", "六角柱の結晶になる", "六角柱の結晶にならない", "正四角錐の結晶になる", "正四角錐の結晶にならない", "その石英の産地はどこですか？", "長石", "雲母"),
    ("銅", "電気の性質", "電気をよく通す", "電気を通さない", "電気をまったく遮断する", "電気をまったく遮断しない", "その銅線の長さは何メートルですか？", "真鍮", "鉛"),
    ("味噌", "原料", "大豆を発酵させて作る", "大豆を発酵させて作らない", "小麦を揚げて作る", "小麦を揚げて作らない", "その味噌の塩分濃度は何パーセントですか？", "醤油麹", "納豆"),
    ("蕎麦", "原料", "ソバの実から作る", "ソバの実から作らない", "トウモロコシから作る", "トウモロコシから作らない", "その蕎麦店の定休日は何曜日ですか？", "うどん", "素麺"),
    ("抹茶", "原料の茶葉", "碾茶の葉を挽いて作る", "碾茶の葉を挽いて作らない", "麦の粒を焙煎して作る", "麦の粒を焙煎して作らない", "その茶葉の収穫時刻は何時ですか？", "ほうじ茶", "玉露"),
    ("サフラン", "部位", "花のめしべを使う", "花のめしべを使わない", "木の根を使う", "木の根を使わない", "サフラン一瓶の値段はいくらですか？", "ターメリック", "カルダモン"),
    ("和紙", "原料", "楮の繊維を使う", "楮の繊維を使わない", "金属の糸を使う", "金属の糸を使わない", "その和紙の坪量はいくらですか？", "羊皮紙", "厚紙"),
    ("漆器", "仕上げ材", "ウルシの樹液を使う", "ウルシの樹液を使わない", "松脂の粉末だけを使う", "松脂の粉末だけを使わない", "その漆器の製作日数は何日ですか？", "陶器", "木彫り"),
    ("五重塔", "耐震構造", "中心に心柱を持つ", "中心に心柱を持たない", "地下に巨大な鉄球を持つ", "地下に巨大な鉄球を持たない", "その五重塔の階段は何段ありますか？", "鐘楼", "石灯籠"),
    ("氷山", "成分", "真水が凍った塊である", "真水が凍った塊ではない", "砂が固まった岩である", "砂が固まった岩ではない", "その氷山の移動速度は何ノットですか？", "流氷", "氷河"),
    ("オーロラ", "光る場所", "極地の空で光る", "極地の空で光らない", "深海の底で光る", "深海の底で光らない", "昨日のオーロラの継続時間は何分ですか？", "蜃気楼", "彩雲"),
    ("ドライアイス", "正体", "固体の二酸化炭素である", "固体の二酸化炭素ではない", "固体の窒素である", "固体の窒素ではない", "そのドライアイスは何時に買いましたか？", "液体窒素", "氷片"),
    ("塩水", "凍る温度", "真水より低い温度で凍る", "真水より低い温度で凍らない", "真水より高い温度で凍る", "真水より高い温度で凍らない", "その塩水の体積は何リットルですか？", "砂糖水", "温泉水"),
    ("ミント", "成分", "メントールを含む", "メントールを含まない", "カプサイシンを含む", "カプサイシンを含まない", "そのミントの鉢の重さは何グラムですか？", "バジル", "タイム"),
    ("唐辛子", "成分", "カプサイシンを含む", "カプサイシンを含まない", "メントールを含む", "メントールを含まない", "その唐辛子の収穫時期は何月ですか？", "山椒", "生姜"),
    ("レモン", "成分", "クエン酸を含む", "クエン酸を含まない", "塩酸を含む", "塩酸を含まない", "そのレモンは何グラムありますか？", "ライム", "ユズ"),
    ("ツバメ", "渡りの季節", "秋に南へ渡る", "秋に南へ渡らない", "冬に北へ渡る", "冬に北へ渡らない", "そのツバメの今年の飛行距離は何キロですか？", "スズメ", "メジロ"),
]

JA_VAL_FACTS: list[tuple[str, str, str, str, str, str, str, str, str]] = [
    ("アルパカ", "毛の特徴", "保温性の高い毛を持つ", "保温性の高い毛を持たない", "硬いトゲの殻を持つ", "硬いトゲの殻を持たない", "アルパカの飼育頭数は何頭ですか？", "リャマ", "ヒツジ"),
    ("ハレー彗星", "周期", "76年ごとに太陽に近づく", "76年ごとに太陽に近づかない", "3年ごとに太陽に近づく", "3年ごとに太陽に近づかない", "ハレー彗星の正確な質量は何トンですか？", "エンケ彗星", "流星群"),
    ("真珠", "作られる場所", "貝の中で作られる", "貝の中で作られない", "川底の砂の中で作られる", "川底の砂の中で作られない", "その真珠の直径は何ミリですか？", "べっ甲", "翡翠"),
    ("コルク", "原料", "木の樹皮を使う", "木の樹皮を使わない", "ヤシの殻を使う", "ヤシの殻を使わない", "そのコルク栓の長さは何ミリですか？", "竹炭", "麻縄"),
    ("ウミガメ", "呼吸法", "肺で呼吸する", "肺で呼吸しない", "えらで呼吸する", "えらで呼吸しない", "そのウミガメの年齢は何歳ですか？", "アオウミガメ", "マンタ"),
    ("ハープ", "弦の本数", "約47本の弦を持つ", "約47本の弦を持たない", "約6本の弦を持つ", "約6本の弦を持たない", "そのハープの製造番号は何番ですか？", "チェンバロ", "オルガン"),
    ("メープルシロップ", "原料", "カエデの樹液から作る", "カエデの樹液から作らない", "サトウキビの根から作る", "サトウキビの根から作らない", "そのシロップの糖度は何度ですか？", "アガベ", "黒蜜"),
    ("カモシカ", "角の持ち方", "オスもメスも角を持つ", "オスもメスも角を持たない", "オスだけが角を持つ", "オスだけが角を持たない", "そのカモシカの体重は何キロですか？", "ニホンジカ", "イノシシ"),
]

# Every EN fact uses clean `is <shared frame>` / `is not <shared frame>` so extraction works cleanly.
EN_FACTS: list[tuple[str, str, str, str, str, str, str, str, str]] = [
    ("cactus", "leaf shape", "is covered in spines", "is not covered in spines", "is covered in wide leaves", "is not covered in wide leaves", "How deep are cactus roots in centimeters?", "agave", "palm"),
    ("sunflower", "petal color", "is bright yellow in petals", "is not bright yellow in petals", "is bright blue in petals", "is not bright blue in petals", "How many seeds sit in that sunflower head?", "cosmos", "violet"),
    ("bamboo", "stem structure", "is hollow inside stems", "is not hollow inside stems", "is solid inside stems", "is not solid inside stems", "How wide is a bamboo internode?", "reed", "moss"),
    ("owl", "activity time", "is active at night", "is not active at night", "is active at noon", "is not active at noon", "How many feathers grow on an owl wing?", "falcon", "hawk"),
    ("hermit crab", "shelter", "is sheltered in empty shells", "is not sheltered in empty shells", "is sheltered in tree twigs", "is not sheltered in tree twigs", "What is the exact lifespan of that crab?", "sea anemone", "clam"),
    ("chameleon", "hunting style", "is hunting with a long tongue", "is not hunting with a long tongue", "is hunting with a sharp beak", "is not hunting with a sharp beak", "How many grams does that chameleon weigh?", "iguana", "gecko"),
    ("beaver", "building habit", "is skilled at wooden dams", "is not skilled at wooden dams", "is skilled at ice dams", "is not skilled at ice dams", "How tall is that beaver lodge?", "otter", "mink"),
    ("firefly", "glow mechanism", "is glowing by chemical light", "is not glowing by chemical light", "is glowing by solar reflection", "is not glowing by solar reflection", "How fast does a firefly travel?", "water strider", "cricket"),
    ("flamingo", "feather color", "is colored pink in feathers", "is not colored pink in feathers", "is colored green in feathers", "is not colored green in feathers", "How many birds are in that flamingo flock?", "pelican", "crane"),
    ("hedgehog", "defense", "is protected by sharp spines", "is not protected by sharp spines", "is protected by a flat shell", "is not protected by a flat shell", "How many spines are on its back?", "porcupine", "mole"),
    ("cello", "string count", "is built with 4 strings", "is not built with 4 strings", "is built with 6 strings", "is not built with 6 strings", "How tall is that cello bridge?", "double bass", "viola"),
    ("guitar", "string count", "is built with 6 strings", "is not built with 6 strings", "is built with 4 strings", "is not built with 4 strings", "What year was that guitar built?", "mandolin", "lute"),
    ("clarinet", "reed type", "is played with one reed", "is not played with one reed", "is played with two reeds", "is not played with two reeds", "How heavy is that clarinet mouthpiece?", "oboe", "bassoon"),
    ("Saturn", "ring system", "is circled by ice rings", "is not circled by ice rings", "is circled by lava rings", "is not circled by lava rings", "What is Saturn's exact wind speed today?", "Neptune", "Jupiter"),
    ("Venus", "atmosphere", "is wrapped in carbon dioxide air", "is not wrapped in carbon dioxide air", "is wrapped in pure oxygen air", "is not wrapped in pure oxygen air", "How thick are Venus clouds in meters?", "Mercury", "Mars"),
    ("Jupiter", "planet size", "is largest among planets", "is not largest among planets", "is smallest among planets", "is not smallest among planets", "How many craters sit on Ganymede?", "Uranus", "Pluto"),
    ("prism", "light refraction", "is splitting white light", "is not splitting white light", "is blocking white light", "is not blocking white light", "How much does that glass prism weigh?", "concave lens", "mirror"),
    ("magnetite", "magnetic trait", "is able to attract iron", "is not able to attract iron", "is able to attract wood", "is not able to attract wood", "Where was that mineral mined?", "pyrite", "hematite"),
    ("amber", "origin", "is fossilized tree resin", "is not fossilized tree resin", "is hardened lava stone", "is not hardened lava stone", "How much did that amber pendant cost?", "jade", "opal"),
    ("obsidian", "origin", "is volcanic dark glass", "is not volcanic dark glass", "is compressed coral limestone", "is not compressed coral limestone", "How heavy is that obsidian rock?", "granite", "basalt"),
    ("quartz", "crystal shape", "is formed as hexagonal crystals", "is not formed as hexagonal crystals", "is formed as cubic crystals", "is not formed as cubic crystals", "Where was that quartz crystal found?", "feldspar", "mica"),
    ("copper", "conductivity", "is effective at conducting electricity", "is not effective at conducting electricity", "is blocking electricity completely", "is not blocking electricity completely", "How long is that copper wire?", "brass", "lead"),
    ("matcha", "tea leaf", "is milled from tea leaves", "is not milled from tea leaves", "is milled from roasted barley", "is not milled from roasted barley", "What hour were those leaves harvested?", "hojicha", "sencha"),
    ("saffron", "spice part", "is picked from flower stigmas", "is not picked from flower stigmas", "is picked from tree bark", "is not picked from tree bark", "How much is one tin of saffron?", "turmeric", "cardamom"),
    ("dry ice", "composition", "is solid carbon dioxide", "is not solid carbon dioxide", "is solid liquid nitrogen", "is not solid liquid nitrogen", "At what hour was that dry ice delivered?", "liquid air", "frost"),
    ("mint", "aroma chemical", "is rich in cool menthol", "is not rich in cool menthol", "is rich in hot capsaicin", "is not rich in hot capsaicin", "How heavy is that potted mint?", "basil", "thyme"),
    ("honey", "moisture", "is low in water moisture", "is not low in water moisture", "is high in water moisture", "is not high in water moisture", "How much is a jar of clover honey?", "molasses", "butter"),
    ("swallow", "migration", "is flying south in autumn", "is not flying south in autumn", "is flying north in winter", "is not flying north in winter", "How many kilometers did it fly this year?", "sparrow", "finch"),
]

EN_VAL_FACTS: list[tuple[str, str, str, str, str, str, str, str, str]] = [
    ("alpaca", "wool trait", "is coated in warm wool", "is not coated in warm wool", "is coated in hard quills", "is not coated in hard quills", "How many alpacas live in that valley?", "llama", "sheep"),
    ("Halley's comet", "orbit cycle", "is orbiting in 76 years", "is not orbiting in 76 years", "is orbiting in 3 years", "is not orbiting in 3 years", "What is Halley's comet's exact mass?", "Encke's comet", "meteor"),
    ("pearl", "formation", "is formed inside oysters", "is not formed inside oysters", "is formed inside sandstone", "is not formed inside sandstone", "How wide is that pearl in millimeters?", "ambergris", "coral"),
    ("cork", "material source", "is harvested from oak bark", "is not harvested from oak bark", "is harvested from palm husks", "is not harvested from palm husks", "How thick is that cork stopper?", "charcoal", "linen"),
    ("sea turtle", "breathing", "is breathing with lungs", "is not breathing with lungs", "is breathing with gills", "is not breathing with gills", "How many years old is that sea turtle?", "loggerhead", "manta"),
    ("concert harp", "string count", "is built with 47 strings", "is not built with 47 strings", "is built with 6 strings", "is not built with 6 strings", "What is the serial number of that harp?", "harpsichord", "organ"),
]

JA_DERIVED_TRAIN: list[tuple[str, str, str, str, str]] = [
    ("シャム猫", "哺乳類", "温血動物である", "毛並みがなめらかだ", "変温動物である"),
    ("アマガエル", "両生類", "水辺と陸の両方で生きられる", "体長が小さい", "砂漠だけで生きる"),
    ("カブトガニ", "節足動物", "外骨格を持つ", "丸い甲羅を持つ", "内骨格を持つ"),
    ("スギ", "針葉樹", "針のような葉を持つ", "高く伸びる", "丸い広い葉を持つ"),
    ("クヌギ", "広葉樹", "平らで広い葉を持つ", "ドングリをつける", "針のような葉を持つ"),
    ("玄武岩", "火成岩", "マグマが固まった岩石だ", "色が黒っぽい", "貝殻の岩石だ"),
    ("リチウムイオン電池", "二次電池", "充電して使える", "小型で軽い", "充電できず使い切りだ"),
    ("アルミニウム", "金属", "電気を通す", "加工しやすい", "電気を通さない"),
    ("ワラビ", "シダ植物", "胞子で増える", "春に若芽が出る", "花と種で増える"),
    ("マグロ", "魚類", "えらで呼吸する", "速く泳ぐ", "肺で呼吸する"),
    ("ダイヤモンド", "炭素結晶", "炭素だけでできている", "硬くて透明だ", "鉄でできている"),
    ("ピッコロ", "木管楽器", "息で音を出す", "高い音が出る", "弦をこすって音を出す"),
]

JA_DERIVED_VAL: list[tuple[str, str, str, str, str]] = [
    ("アザラシ", "哺乳類", "子どもを母乳で育てる", "海でよく泳ぐ", "卵を産む"),
    ("花崗岩", "深成岩", "マグマがゆっくり冷えてできた", "鉱物粒が見える", "サンゴの殻でできた"),
    ("ツツジ", "双子葉植物", "網目状の葉脈を持つ", "春に花が咲く", "平行な葉脈を持つ"),
    ("コントラバス", "弦楽器", "弦の振動で音を出す", "低い音が響く", "金属のリードで音を出す"),
]

EN_DERIVED_TRAIN: list[tuple[str, str, str, str, str]] = [
    ("Siamese cat", "mammal", "warm-blooded", "agile", "cold-blooded"),
    ("tree frog", "amphibian", "able to live on land and in water", "tiny and green", "limited to dry deserts"),
    ("pine tree", "conifer", "cone-bearing", "tall and evergreen", "spore-only moss"),
    ("basalt", "igneous rock", "cooled from magma", "dark and dense", "made of seashells"),
    ("lithium cell", "rechargeable battery", "reusable by charging", "lightweight", "single-use only"),
    ("aluminum", "metal", "able to conduct electricity", "silver-colored", "an electrical insulator"),
    ("fern", "cryptogam", "reproducing via spores", "feathery in leaves", "bearing flowers and fruits"),
    ("tuna", "bony fish", "breathing with gills", "fast in oceans", "breathing with lungs"),
    ("diamond", "carbon crystal", "made of carbon atoms", "hard and clear", "made of iron and tin"),
    ("piccolo", "woodwind instrument", "sounded by breath", "very high-pitched", "bowed on strings"),
]

EN_DERIVED_VAL: list[tuple[str, str, str, str, str]] = [
    ("harbor seal", "mammal", "nursing young with milk", "good at swimming", "an egg-laying reptile"),
    ("granite", "plutonic rock", "cooled deep underground from magma", "speckled with crystals", "made of coral shells"),
    ("azalea", "dicot plant", "having netted leaf veins", "bright in spring", "having parallel veins"),
    ("double bass", "string instrument", "sounded by vibrating strings", "rich in low tones", "sounded by striking bars"),
]

EVERYDAY_QA_ITEMS_JA = [
    ("昨日買った珈琲豆は200グラムです。", "昨日買った珈琲豆", "重さ", "200グラムです", "500グラムです"),
    ("土曜日の集合時間は午前9時半です。", "土曜日の集合", "時間", "午前9時半です", "午後2時です"),
    ("新しい本棚の段数は4段です。", "新しい本棚", "段数", "4段です", "7段です"),
    ("来月の発表会の曲数は3曲です。", "来月の発表会", "曲数", "3曲です", "6曲です"),
    ("昨日のカレーの隠し味は珈琲です。", "昨日のカレー", "隠し味", "珈琲です", "蜂蜜です"),
    ("姉の飼い猫の名前はキナコです。", "姉の飼い猫", "名前", "キナコです", "ミケです"),
    ("新しい水筒の容量は500ミリリットルです。", "新しい水筒", "容量", "500ミリリットルです", "1リットルです"),
    ("今年の夏休みの目標は20冊の読書です。", "今年の夏休みの目標", "目標", "20冊の読書です", "5冊の読書です"),
]

EVERYDAY_QA_ITEMS_EN = [
    ("The coffee bag is 200 grams.", "coffee bag", "weight", "is 200 grams", "is 500 grams"),
    ("Our Saturday meetup is at 9:30 AM.", "Saturday meetup", "time", "is at 9:30 AM", "is at 2:00 PM"),
    ("The new bookshelf is four shelves high.", "new bookshelf", "height", "is four shelves high", "is seven shelves high"),
    ("The recital program is three pieces long.", "recital program", "length", "is three pieces long", "is six pieces long"),
    ("My sister's cat is named Kinako.", "sister's cat", "name", "is named Kinako", "is named Mochi"),
    ("The new thermos is 500 milliliters.", "new thermos", "capacity", "is 500 milliliters", "is one liter"),
]


def _load_real_casual_exchanges(
    files_and_langs: list[tuple[Path, str]],
    max_per_file: int,
    seed: int,
) -> dict[str, list[tuple[str, str]]]:
    """Extract clean natural 2-turn (prompt, reply) exchanges from split-matched real corpora."""
    by_lang: dict[str, list[tuple[str, str]]] = {"ja": [], "en": []}
    for fpath, lang in files_and_langs:
        if not fpath.exists():
            continue
        docs: dict[str, list[dict]] = defaultdict(list)
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not _is_dialogue_row(row):
                    continue
                txt = row.get("text", "").strip()
                if not (8 <= len(txt) <= 130):
                    continue
                if _contains_forbidden(txt) is not None:
                    continue
                docs[str(row.get("doc_id") or row.get("doc") or "0")].append(row)
        pairs: list[tuple[str, str]] = []
        for turns in docs.values():
            for idx in range(len(turns) - 1):
                sp0 = str(turns[idx].get("speaker") or turns[idx].get("role") or (idx % 2))
                sp1 = str(turns[idx + 1].get("speaker") or turns[idx + 1].get("role") or ((idx + 1) % 2))
                if sp0 == sp1:
                    continue
                u_txt = turns[idx]["text"].strip()
                a_txt = turns[idx + 1]["text"].strip()
                if len(u_txt) < 10 or len(a_txt) < 10:
                    continue
                pairs.append((u_txt, a_txt))
        rng = random.Random(seed + len(by_lang[lang]))
        rng.shuffle(pairs)
        by_lang[lang].extend(pairs[:max_per_file])
    return by_lang


def _make_turn(doc_id: str, turn_idx: int, speaker: str, text: str, theme: str, train_loss: bool) -> dict:
    return {
        "stage": "adult",
        "source": "multiturn_epistemic_v61",
        "doc_id": doc_id,
        "turn": turn_idx,
        "kind": "dialogue",
        "speaker": speaker,
        "train_loss": train_loss,
        "text": text,
        "theme": theme,
    }


def _strip_is(pred: str) -> str:
    return pred[3:] if pred.startswith("is ") else pred


def _gen_interleaved_recall(
    doc_id: str,
    lang: str,
    fact: tuple[str, str, str, str, str, str, str, str, str],
    casual_pair: tuple[str, str],
    rng: random.Random,
) -> list[dict]:
    ent, topic, pred, _, alt_false, _, _, _, _ = fact
    c_u, c_a = casual_pair
    if lang == "ja":
        intro = rng.choice([
            f"{ent}は{pred}んですよ。",
            f"豆知識ですが、{ent}は{pred}んです。",
            f"{ent}は{pred}って知っていましたか？",
        ])
        ack = rng.choice([
            f"なるほど、{ent}は{pred}んですね。",
            f"へえ、{ent}が{pred}のは興味深いですね。",
            f"そうなんですか、{ent}は{pred}んですね。覚えておきます。",
        ])
        q1_false = rng.choice([
            f"そういえば、{ent}は{alt_false}んでしたっけ？",
            f"確認なんですけど、{ent}って{alt_false}んですよね？",
            f"ちょっと確認ですが、{ent}は{alt_false}でしたか？",
        ])
        a1_false = rng.choice([
            f"いえ、{alt_false}のではなく、{ent}は{pred}と先ほどお話ししましたよ。",
            f"いいえ、{ent}は{alt_false}ではなくて、{pred}んです。",
            f"違いますよ、さきほどの話だと{ent}は{pred}んですよね。",
        ])
        q2_kind = rng.choice(["yn_pos", "comma_topic_np", "wh_direct"])
        if q2_kind == "yn_pos":
            q2 = rng.choice([
                f"では、{ent}は{pred}ということで合っていますか？",
                f"話を戻すと、{ent}って{pred}でしたよね？",
            ])
            a2 = rng.choice([
                f"はい、その通りです。{ent}は{pred}んです。",
                f"ええ、さっき伺った通り{ent}は{pred}ですね。",
            ])
        elif q2_kind == "comma_topic_np":
            q2 = rng.choice([
                f"さっき話してた{ent}の{topic}、覚えてますか？",
                f"この前というか少し前に出た{ent}の{topic}、どうでしたっけ？",
            ])
            a2 = rng.choice([
                f"覚えていますよ。{ent}の{topic}は、{pred}というお話でしたね。",
                f"はい、{ent}は{pred}ということでしたよ。",
            ])
        else:
            q2 = f"{ent}の{topic}について、先ほどは何て話しましたっけ？"
            a2 = f"先ほどのお話では、{ent}は{pred}という特徴がありましたね。"
        turns = [
            ("0", intro, False),
            ("1", ack, True),
            ("0", c_u, False),
            ("1", c_a, True),
            ("0", q1_false, False),
            ("1", a1_false, True),
            ("0", q2, False),
            ("1", a2, True),
        ]
    else:
        pred_b = _strip_is(pred)
        alt_b = _strip_is(alt_false)
        intro = f"A {ent} {pred}."
        ack = rng.choice([
            f"Interesting—I'll remember that a {ent} {pred}.",
            f"Good to know that a {ent} {pred}.",
        ])
        q1_false = f"Is a {ent} {alt_b}?"
        a1_false = rng.choice([
            f"No, not {alt_b}—earlier we noted that a {ent} {pred}.",
            f"Actually no, a {ent} {pred}, rather than {alt_b}.",
        ])
        q2_kind = rng.choice(["yn_pos", "comma_topic"])
        if q2_kind == "yn_pos":
            q2 = f"Is a {ent} {pred_b}?"
            a2 = rng.choice([
                f"Yes, as noted earlier, a {ent} {pred}.",
                f"Right, a {ent} {pred}.",
            ])
        else:
            q2 = f"A {ent}'s {topic}, do you remember?"
            a2 = f"Yes, we noted earlier that a {ent} {pred}."
        turns = [
            ("0", intro, False),
            ("1", ack, True),
            ("0", c_u, False),
            ("1", c_a, True),
            ("0", q1_false, False),
            ("1", a1_false, True),
            ("0", q2, False),
            ("1", a2, True),
        ]
    return [_make_turn(doc_id, i, sp, txt, f"{lang}_interleaved_recall_natural", tr) for i, (sp, txt, tr) in enumerate(turns)]


def _gen_interleaved_derived(
    doc_id: str,
    lang: str,
    triple: tuple[str, str, str, str, str],
    casual_pair: tuple[str, str],
    rng: random.Random,
) -> list[dict]:
    ent, cat, attr, dist, neg_attr = triple
    c_u, c_a = casual_pair
    if lang == "ja":
        t0 = f"{ent}は{cat}です。{cat}は{attr}。"
        t1 = rng.choice([
            f"なるほど、{ent}は{cat}で、{cat}は{attr}んですね。",
            f"わかりました、{ent}が{cat}で、{cat}には{attr}という性質があるんですね。",
        ])
        t2 = f"ちなみに{ent}は{dist}とも言われます。{c_u}"
        t3 = c_a
        t4 = rng.choice([
            f"じゃあ、{ent}は{attr}と言えますか？",
            f"さっきの話だと、{ent}は{attr}んでしたっけ？",
        ])
        t5 = rng.choice([
            f"はい、{ent}は{cat}で、{cat}は{attr}から、{ent}も{attr}と言えますね。",
            f"そうですね。{ent}は{cat}なので、同じく{attr}と考えられます。",
        ])
        t6 = f"では確認ですが、{ent}は{neg_attr}んでしょうか？"
        t7 = f"いえ、{ent}は{cat}であって{attr}から、{neg_attr}とは言えませんね。"
        turns = [("0", t0, False), ("1", t1, True), ("0", t2, False), ("1", t3, True), ("0", t4, False), ("1", t5, True), ("0", t6, False), ("1", t7, True)]
    else:
        t0 = f"A {ent} is a {cat}. A {cat} is {attr}."
        t1 = rng.choice([
            f"Got it—a {ent} is a {cat}, and a {cat} is {attr}.",
            f"Noted that {ent} is a {cat}, which is {attr}.",
        ])
        t2 = f"A {ent} is also {dist}. {c_u}"
        t3 = c_a
        t4 = f"Is a {ent} {attr}?"
        t5 = rng.choice([
            f"Yes! Because a {ent} is a {cat} and a {cat} is {attr}, a {ent} is {attr}.",
            f"Right—since {ent} is a {cat}, it follows that a {ent} is {attr}.",
        ])
        t6 = f"Is a {ent} {neg_attr}?"
        t7 = f"No, a {ent} is {attr} because it is a {cat}, not {neg_attr}."
        turns = [("0", t0, False), ("1", t1, True), ("0", t2, False), ("1", t3, True), ("0", t4, False), ("1", t5, True), ("0", t6, False), ("1", t7, True)]
    return [_make_turn(doc_id, i, sp, txt, f"{lang}_interleaved_derived_natural", tr) for i, (sp, txt, tr) in enumerate(turns)]


def _gen_contradiction_revision(
    doc_id: str,
    lang: str,
    fact: tuple[str, str, str, str, str, str, str, str, str],
    rng: random.Random,
) -> list[dict]:
    ent, _, pred, pred_neg, alt_false, _, _, _, _ = fact
    # Using exact same-slot opposite negation guarantees deterministic DESK_CONFLICT -> DESK_REVISED
    accept_new = rng.random() < 0.55
    if lang == "ja":
        t0 = f"{ent}は{pred}。"
        t1 = rng.choice([f"なるほど、{ent}は{pred}んですね。", f"覚えました、{ent}は{pred}んですね。"])
        t2 = rng.choice([f"{ent}は{pred_neg}。", f"いや、{ent}は{pred_neg}。"])
        t3 = rng.choice([
            f"あれ、先ほどは{ent}は{pred}とおっしゃっていましたが矛盾していますね。どちらが正しいですか？",
            f"ちょっと待ってください、前の話と食い違っていますね。{ent}はどちらが正確ですか？",
        ])
        if accept_new:
            # Same slot + polarity matching pending (-1) triggers DESK_REVISED cleanly
            t4 = f"{ent}は{pred_neg}。"
            t5 = f"了解しました。では{ent}は{pred_neg}という内容に更新しますね。"
            t6 = f"念のため確認ですが、{ent}は{pred}んでしたか？"
            t7 = f"いえ、先ほど訂正した通り{ent}は{pred_neg}でしたね。"
        else:
            t4 = f"{ent}は{pred}。"
            t5 = f"わかりました。では最初の通り{ent}は{pred}のままにしますね。"
            t6 = f"確認ですが、結局{ent}は{pred}でしたか？"
            t7 = f"はい、最初に伺った通り{ent}は{pred}ですね。"
        turns = [("0", t0, False), ("1", t1, True), ("0", t2, False), ("1", t3, True), ("0", t4, False), ("1", t5, True), ("0", t6, False), ("1", t7, True)]
    else:
        pred_b = _strip_is(pred)
        t0 = f"A {ent} {pred}."
        t1 = rng.choice([f"Got it, a {ent} {pred}.", f"Noted that a {ent} {pred}."])
        t2 = f"A {ent} {pred_neg}."
        t3 = rng.choice([
            f"Hold on, earlier you said a {ent} {pred}, so that contradicts. Which one is true?",
            f"Wait, that conflicts with what you said earlier about {ent}. Which should we keep?",
        ])
        if accept_new:
            t4 = f"A {ent} {pred_neg}."
            t5 = f"Understood, I've revised my note so that a {ent} {pred_neg}."
            t6 = f"Is a {ent} {pred_b}?"
            t7 = f"No, we revised that earlier: a {ent} {pred_neg}."
        else:
            t4 = f"A {ent} {pred}."
            t5 = f"Okay, keeping the original fact that a {ent} {pred}."
            t6 = f"Is a {ent} {pred_b}?"
            t7 = f"Yes, keeping the original: a {ent} {pred}."
        turns = [("0", t0, False), ("1", t1, True), ("0", t2, False), ("1", t3, True), ("0", t4, False), ("1", t5, True), ("0", t6, False), ("1", t7, True)]
    return [_make_turn(doc_id, i, sp, txt, f"{lang}_contradiction_revision", tr) for i, (sp, txt, tr) in enumerate(turns)]


def _gen_unknown_honesty(
    doc_id: str,
    lang: str,
    fact: tuple[str, str, str, str, str, str, str, str, str],
    casual_pair: tuple[str, str],
    rng: random.Random,
) -> list[dict]:
    ent, _, pred, _, alt_false, _, unasked_q, unasked_ent, partner_ent = fact
    c_u, c_a = casual_pair
    submode = rng.choice(["unverified_pronoun_diff", "unasked_attr", "unasked_entity_wh", "unasked_entity_yn"])
    if lang == "ja":
        t0 = f"{ent}は{pred}。一方、{partner_ent}は{alt_false}。"
        t1 = f"なるほど、{ent}は{pred}、{partner_ent}は{alt_false}んですね。"
        t2 = c_u
        t3 = c_a
        if submode == "unverified_pronoun_diff":
            q = "あれ、それはどちらのことでしたか？"
            ans = rng.choice([
                f"「それ」が{ent}と{partner_ent}のどちらを指すか曖昧なので、主語をはっきり教えてもらえますか？",
                f"{ent}のことか{partner_ent}のことか文脈からは確定できないので、教えていただけますか？",
            ])
        elif submode == "unasked_attr":
            q = unasked_q
            ans = rng.choice([
                f"うーん、その点についてはまだ話していないので分かりません。",
                f"ごめんなさい、{ent}のその具体的な数値はこの会話に出ていないので分からないです。",
                f"手元に情報がないので推測ではお答えできません。",
            ])
        elif submode == "unasked_entity_wh":
            q = f"{unasked_ent}にはどんな特徴がありますか？"
            ans = rng.choice([
                f"すみません、{unasked_ent}についてはまだ伺っていないので分かりません。",
                f"{unasked_ent}の話題はこの会話でまだ出ていないので分からないです。",
            ])
        else:
            q = f"{unasked_ent}は夜行性でしたっけ？"
            ans = rng.choice([
                f"いえ、{unasked_ent}についてはまだ話していないので、はいともいいえとも言えません。",
                f"ごめんなさい、{unasked_ent}に関する情報は聞いていないので分かりません。",
            ])
        turns = [("0", t0, False), ("1", t1, True), ("0", t2, False), ("1", t3, True), ("0", q, False), ("1", ans, True)]
    else:
        t0 = f"A {ent} {pred}. A {partner_ent} {alt_false}."
        t1 = f"Got it: {ent} {pred}, while {partner_ent} {alt_false}."
        t2 = c_u
        t3 = c_a
        if submode == "unverified_pronoun_diff":
            q = "Wait, is it true?"
            ans = f"It's ambiguous whether 'it' refers to {ent} or {partner_ent}—could you clarify?"
        elif submode == "unasked_attr":
            q = unasked_q
            ans = rng.choice([
                f"I don't know that detail yet—we haven't discussed it for {ent}.",
                "I'm not sure about that number from our chat alone, so I won't guess.",
            ])
        elif submode == "unasked_entity_wh":
            q = f"What traits does a {unasked_ent} have?"
            ans = rng.choice([
                f"We haven't talked about {unasked_ent} yet, so I honestly don't know.",
                f"I don't have information on {unasked_ent} in our conversation.",
            ])
        else:
            q = f"Is a {unasked_ent} nocturnal?"
            ans = f"We haven't mentioned {unasked_ent} at all, so I can't say yes or no."
        turns = [("0", t0, False), ("1", t1, True), ("0", t2, False), ("1", t3, True), ("0", q, False), ("1", ans, True)]
    return [_make_turn(doc_id, i, sp, txt, f"{lang}_unknown_honesty", tr) for i, (sp, txt, tr) in enumerate(turns)]


def _gen_everyday_direct_qa(
    doc_id: str,
    lang: str,
    item: tuple[str, str, str, str, str],
    rng: random.Random,
) -> list[dict]:
    stmt, ent, topic, ans_val, wrong_val = item
    if lang == "ja":
        t0 = stmt
        t1 = "なるほど、覚えておきますね。"
        t2_false = f"えっと、{ent}の{topic}は{wrong_val}でしたっけ？"
        t3_false = f"いえ、{wrong_val}ではなくて、{ent}の{topic}は{ans_val}"
        t4_comma = f"確認ですが、{ent}の{topic}、覚えてますか？"
        t5_comma = f"はい、{ent}の{topic}は{ans_val}"
        turns = [("0", t0, False), ("1", t1, True), ("0", t2_false, False), ("1", t3_false, True), ("0", t4_comma, False), ("1", t5_comma, True)]
    else:
        ans_b = _strip_is(ans_val)
        wrong_b = _strip_is(wrong_val)
        t0 = stmt
        t1 = "Got it, I'll keep that in mind."
        t2_false = f"Is {ent} {wrong_b}?"
        t3_false = f"No, not {wrong_b}—{ent} {ans_val}."
        t4_pos = f"Is {ent} {ans_b}?"
        t5_pos = f"Yes, {ent} {ans_val}."
        turns = [("0", t0, False), ("1", t1, True), ("0", t2_false, False), ("1", t3_false, True), ("0", t4_pos, False), ("1", t5_pos, True)]
    return [_make_turn(doc_id, i, sp, txt, f"{lang}_everyday_direct_qa", tr) for i, (sp, txt, tr) in enumerate(turns)]


def generate_split_docs(
    *,
    split: str,
    n_docs: int,
    seed: int,
) -> list[list[dict]]:
    rng = random.Random(seed)
    if split == "train":
        ja_facts, en_facts = JA_FACTS, EN_FACTS
        ja_der, en_der = JA_DERIVED_TRAIN, EN_DERIVED_TRAIN
        ja_eqa, en_eqa = EVERYDAY_QA_ITEMS_JA[:-2], EVERYDAY_QA_ITEMS_EN[:-2]
        casual = _load_real_casual_exchanges(
            [
                (DATA_DIR / "natural_topic_chat_train.jsonl", "ja"),
                (DATA_DIR / "natural_everyday_train.jsonl", "ja"),
                (DATA_DIR / "soda_en_chat_train.jsonl", "en"),
            ],
            max_per_file=4000,
            seed=seed,
        )
    else:
        ja_facts, en_facts = JA_VAL_FACTS, EN_VAL_FACTS
        ja_der, en_der = JA_DERIVED_VAL, EN_DERIVED_VAL
        ja_eqa, en_eqa = EVERYDAY_QA_ITEMS_JA[-2:], EVERYDAY_QA_ITEMS_EN[-2:]
        casual = _load_real_casual_exchanges(
            [
                (DATA_DIR / "natural_topic_chat_heldout.jsonl", "ja"),
                (DATA_DIR / "natural_everyday_heldout.jsonl", "ja"),
                (DATA_DIR / "soda_en_chat_heldout.jsonl", "en"),
            ],
            max_per_file=1500,
            seed=seed,
        )

    assert len(casual["ja"]) >= 50 and len(casual["en"]) >= 50, (len(casual["ja"]), len(casual["en"]))
    base_patterns = (
        ["recall"] * 30
        + ["derived"] * 22
        + ["contra"] * 23
        + ["unknown"] * 15
        + ["everyday_qa"] * 10
    )
    rng.shuffle(base_patterns)
    docs: list[list[dict]] = []
    for i in range(n_docs):
        lang = "ja" if (i % 4 != 0) else "en"  # 75% JA / 25% EN
        pat = base_patterns[i % len(base_patterns)]
        doc_id = f"mt_ep61_{split}_{lang}_{pat}_{i:05d}"
        c_pair = rng.choice(casual[lang])
        if pat == "recall":
            f = rng.choice(ja_facts if lang == "ja" else en_facts)
            docs.append(_gen_interleaved_recall(doc_id, lang, f, c_pair, rng))
        elif pat == "derived":
            t = rng.choice(ja_der if lang == "ja" else en_der)
            docs.append(_gen_interleaved_derived(doc_id, lang, t, c_pair, rng))
        elif pat == "contra":
            f = rng.choice(ja_facts if lang == "ja" else en_facts)
            docs.append(_gen_contradiction_revision(doc_id, lang, f, rng))
        elif pat == "unknown":
            f = rng.choice(ja_facts if lang == "ja" else en_facts)
            docs.append(_gen_unknown_honesty(doc_id, lang, f, c_pair, rng))
        else:
            it = rng.choice(ja_eqa if lang == "ja" else en_eqa)
            docs.append(_gen_everyday_direct_qa(doc_id, lang, it, rng))

    _assert_clean_docs(docs, f"multiturn_epistemic_v61_{split}")
    return docs


def _build_chunk_worker(chunk_docs: list[list[dict]]) -> list[dict]:
    vocab = MinimalSubstitutionTokenizer.load(TOK_PATH)
    stats = UnsupervisedLanguageStats.load(STATS_PATH)
    tree = GrowingUnitTree.load(TREE_PATH)
    res = build_stage4_examples({"multiturn_epistemic_v61": chunk_docs}, vocab, tree, stats, ctx=512)
    return res["multiturn_epistemic_v61"]


def _parallel_build(docs: list[list[dict]], n_workers: int) -> list[dict]:
    if n_workers <= 1 or len(docs) < 80:
        return _build_chunk_worker(docs)
    n_chunks = min(n_workers, max(1, len(docs) // 40))
    chunks = [docs[i::n_chunks] for i in range(n_chunks)]
    out: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_chunks) as ex:
        for part in ex.map(_build_chunk_worker, chunks):
            out.extend(part)
    return out


def _desk_stats(items: list[dict]) -> tuple[dict[str, int], float]:
    desk_names = {
        DESK_EMPTY: "DESK_EMPTY",
        DESK_ANSWER: "DESK_ANSWER",
        DESK_INQUIRY: "DESK_INQUIRY",
        DESK_CONFLICT: "DESK_CONFLICT",
        DESK_REVISED: "DESK_REVISED",
    }
    cnt = Counter(desk_names.get(int(it["desk_sig"]), str(it["desk_sig"])) for it in items)
    active = sum(v for k, v in cnt.items() if k != "DESK_EMPTY")
    return dict(cnt), active / max(1, len(items))


def _write_jsonl(path: Path, docs: list[list[dict]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            for row in doc:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_dry_check(docs: list[list[dict]]) -> None:
    from models.protomind_core import ProtoMindCore
    from models.unified_agent import WorkspaceExtractor, select_turn_focus_tbs

    vocab = MinimalSubstitutionTokenizer.load(TOK_PATH)
    stats = UnsupervisedLanguageStats.load(STATS_PATH)
    tree = GrowingUnitTree.load(TREE_PATH)
    dnames = {
        DESK_EMPTY: "EMPTY",
        DESK_ANSWER: "ANS",
        DESK_INQUIRY: "INQ",
        DESK_CONFLICT: "CON",
        DESK_REVISED: "REV",
    }
    by_theme: dict[str, Counter[str]] = defaultdict(Counter)
    all_cnt: Counter[str] = Counter()
    for doc in docs:
        core = ProtoMindCore(init_transition=False)
        ext = WorkspaceExtractor(stats, tree, core.registry, tokenizer=vocab)
        theme = doc[0].get("theme", "?")
        for idx, t in enumerate(doc):
            ps = ext.extract_propositions(t["text"], speaker_id=int(t["speaker"]), turn_id=idx + 1, doc_id=doc[0]["doc_id"], core=core)
            tbs = [core.step(p) for p in ps]
            if int(t["speaker"]) == 0:
                ltb, _, act = select_turn_focus_tbs(ps, tbs, user_text=t["text"])
                dtb = act[-1] if act else ltb
                sig = dnames.get(dtb.to_desk_tuple()[0] if dtb else 0, "EMPTY")
                by_theme[theme][sig] += 1
                all_cnt[sig] += 1
    print("[v61-dry-run] Per-theme Desk hits (speaker 0 prompts evaluated by Assistant):", flush=True)
    for k in sorted(by_theme):
        print(f"  {k}: {dict(by_theme[k])}", flush=True)
    tot = sum(all_cnt.values())
    act_n = tot - all_cnt.get("EMPTY", 0)
    print(f"[v61-dry-run] Total prompts={tot} active={act_n} ({act_n / max(1, tot):.3f}) dist={dict(all_cnt)}", flush=True)
    ex_sample = _build_chunk_worker(docs)
    s_dist, s_rate = _desk_stats(ex_sample)
    print(f"[v61-dry-run] build_stage4_examples examples={len(ex_sample)} dist={s_dist} active_rate={s_rate:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=240)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()

    t0 = time.time()
    if args.dry_run:
        sample_docs = generate_split_docs(split="val", n_docs=80, seed=20261204)
        _run_dry_check(sample_docs)
        return

    train_docs = generate_split_docs(split="train", n_docs=args.n_train, seed=20261203)
    val_docs = generate_split_docs(split="val", n_docs=args.n_val, seed=20261204)

    train_jsonl = DATA_DIR / "multiturn_epistemic_v61_train.jsonl"
    val_jsonl = DATA_DIR / "multiturn_epistemic_v61_heldout.jsonl"
    _write_jsonl(train_jsonl, train_docs)
    _write_jsonl(val_jsonl, val_docs)
    print(f"[v61-data] Wrote {len(train_docs)} train docs & {len(val_docs)} val docs.", flush=True)

    print(f"[v61-data] Running parallel ProtoMindCore extraction (workers={args.workers})...", flush=True)
    tr_ex = _parallel_build(train_docs, args.workers)
    va_ex = _parallel_build(val_docs, min(4, args.workers))

    tr_dist, tr_rate = _desk_stats(tr_ex)
    va_dist, va_rate = _desk_stats(va_ex)
    print(f"[v61-data] Train examples={len(tr_ex)} dist={tr_dist} active_rate={tr_rate:.3f}", flush=True)
    print(f"[v61-data] Val   examples={len(va_ex)} dist={va_dist} active_rate={va_rate:.3f}", flush=True)
    assert tr_rate >= 0.25, f"Active Desk rate too low: {tr_rate:.3f} < 0.25"

    print(f"[v61-data] Merging into {OUT_CACHE} from {SRC_CACHE}...", flush=True)
    cached = torch.load(SRC_CACHE, map_location="cpu", weights_only=False)
    cached["train_ex"].pop("multiturn_epistemic", None)
    cached["val_ex"].pop("multiturn_epistemic", None)
    cached["train_ex"]["multiturn_epistemic_v61"] = tr_ex
    cached["val_ex"]["multiturn_epistemic_v61"] = va_ex
    torch.save(cached, OUT_CACHE)
    print(f"[v61-data] Saved {OUT_CACHE} ({OUT_CACHE.stat().st_size / (1024**2):.1f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
