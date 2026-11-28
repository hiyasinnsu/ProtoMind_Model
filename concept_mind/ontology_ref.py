"""Structured non-verbal feature ontology, seed concepts, independent taxonomic GT,
and held-out concept/novel-word splits for Phase 11 (`ProtoMind-Concept`).

NOTE ON KNOWLEDGE BOUNDARY (Audit Recommendation #1 / Critical #2):
- `SEED_CONCEPT_SPECS` encodes 72 everyday basic concepts across 56 hand-authored
  non-verbal experiential/semantic axes (representing pre-conversational human basics).
- `INDEPENDENT_TAXONOMY_GT` defines domain/subgroup taxonomic shared & discriminating
  properties independently from any schema-merging algorithm.
- `HELDOUT_UNSEEN_CONCEPTS`, `NOVEL_CONCEPT_SPECS`, `DEV_NOVEL_WORDS`,
  `TEST_11C_NOVEL_WORDS`, and `TEST_11D_NOVEL_WORDS` are strictly excluded from initial
  seed concepts and lexicon links.
"""

from __future__ import annotations

FEATURE_NAMES: tuple[str, ...] = (
    # 0..7: Ontology / Biological
    "living",            # 0: 生物である
    "plant_origin",      # 1: 植物由来
    "animal_origin",     # 2: 動物由来
    "human_made",        # 3: 人工物
    "natural_form",      # 4: 自然現象・地形
    "abstract_org",      # 5: 組織・社会制度・抽象概念
    "edible",            # 6: 食べられる・飲める
    "liquid",            # 7: 液体である
    # 8..15: Physical shape / Size / Material
    "round_shape",       # 8: 丸い・球形に近い
    "elongated_shape",   # 9: 細長い・棒状・平たい帯状
    "small_handheld",    # 10: 手のひら〜片手で持てる大きさ
    "large_scale",       # 11: 人間より大きい・巨大
    "metallic",          # 12: 金属製
    "wooden_paper",      # 13: 木・紙・繊維由来
    "hard_rigid",        # 14: 硬い
    "soft_flexible",     # 15: 柔らかい・しなやか
    # 16..23: Sensory (Color / Texture / Taste)
    "color_red",         # 16: 赤系
    "color_yellow_warm", # 17: 黄・茶・暖色系
    "color_green",       # 18: 緑系
    "color_blue_white",  # 19: 青・白・無色透明系
    "sweet_taste",       # 20: 甘い
    "sour_bitter_savory",# 21: 酸味・苦味・旨味・塩味
    "crisp_juicy",       # 22: シャキシャキ・みずみずしい
    "aromatic_fragrant", # 23: 香りがある
    # 24..31: Biological / Ecological / Preparation
    "grows_on_tree",     # 24: 木になる・樹木
    "grows_in_ground",   # 25: 土・蔓・地面で育つ
    "peel_before_eat",   # 26: 食べる前に皮をむく
    "has_seeds_core",    # 27: 種・芯がある
    "four_legged",       # 28: 四足歩行
    "has_wings_flies",   # 29: 翼・飛翔能力がある
    "aquatic",           # 30: 水生・水辺・水に関連
    "wild_animal",       # 31: 野生（非家畜）
    # 32..39: Mechanical / Locomotion / Artifact function
    "motorized_powered", # 32: 動力・電気・エンジンで動く
    "has_wheels",        # 33: 車輪がある
    "moves_people",      # 34: 人や荷物を運ぶ・移動手段
    "on_rails",          # 35: 線路・軌道上を走る
    "in_air",            # 36: 空にある・空を飛ぶ
    "cuts_slices",       # 37: 切る・刻む道具
    "for_eating",        # 38: 食事・料理に使う
    "for_writing_info",  # 39: 書く・記録・情報通信・計算に使う
    # 40..47: Role / Environment / Habitat
    "electronic_digital",# 40: 電子機器・IT・デジタル
    "wearable",          # 41: 身につける・衣服
    "indoor_household",  # 42: 室内・家庭でよく使う
    "outdoor_urban",     # 43: 屋外・街・交通インフラ
    "commercial_entity", # 44: 企業・商業・金融サービス
    "weather_phenom",    # 45: 天気・気象現象
    "falls_from_sky",    # 46: 空から降る
    "body_part_assoc",   # 47: 身体部位（髪・手など）に関連
    # 48..55: Misc distinctive qualities
    "seasonal_autumn",   # 48: 秋・紅葉など季節性が高い
    "fragile_breakable", # 49: 壊れやすい・割れやすい
    "warm_hot",          # 50: 温かい・熱い
    "cold_cool",         # 51: 冷たい・涼しい
    "shiny_lustrous",    # 52: 光沢・つやがある
    "paired_set",        # 53: 2本1組・対で使われやすい
    "high_value_asset",  # 54: 金銭・資産・高価
    "poisonous_hazard",  # 55: 毒・危険・噛む/刺す恐れ
)

NUM_FEATURES = len(FEATURE_NAMES)
FEAT_IDX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Register vector indices: [lang_ja, lang_en, script_kana, script_kata, script_kanji, script_alpha, style_casual, style_formal, style_literary]
REGISTER_NAMES: tuple[str, ...] = (
    "lang_ja",
    "lang_en",
    "script_kana",
    "script_kata",
    "script_kanji",
    "script_alpha",
    "style_casual",
    "style_formal",
    "style_literary",
)


def make_reg(
    *,
    ja: float = 1.0,
    en: float = 0.0,
    kana: float = 0.0,
    kata: float = 0.0,
    kanji: float = 0.0,
    alpha: float = 0.0,
    casual: float = 0.0,
    formal: float = 0.0,
    literary: float = 0.0,
) -> list[float]:
    return [ja, en, kana, kata, kanji, alpha, casual, formal, literary]


REG_JA_CASUAL = make_reg(ja=1.0, kana=1.0, casual=1.0)
REG_JA_CATALOG = make_reg(ja=1.0, kata=1.0, formal=1.0)
REG_JA_LITERARY = make_reg(ja=1.0, kanji=1.0, literary=1.0)
REG_JA_MIXED = make_reg(ja=1.0, kana=0.5, kanji=0.5, casual=0.6, formal=0.4)
REG_EN_STD = make_reg(ja=0.0, en=1.0, alpha=1.0, formal=0.7, casual=0.3)

# Helper to define compact sparse signed feature dicts -> resolved against FEATURE_NAMES
# Every concept specifies positive features (+1), explicit negatives (-1); unspecified = 0 (unobserved/neutral).


def _f(pos: tuple[str, ...], neg: tuple[str, ...]) -> dict[str, float]:
    d: dict[str, float] = {}
    for k in pos:
        assert k in FEAT_IDX, f"Unknown feature {k}"
        d[k] = 1.0
    for k in neg:
        assert k in FEAT_IDX, f"Unknown feature {k}"
        assert d.get(k) != 1.0, f"Feature {k} in both pos and neg"
        d[k] = -1.0
    return d


# Group negative baselines so concepts naturally carry authentic explicit exclusions
_NEG_PLANT_FOOD = ("human_made", "metallic", "motorized_powered", "electronic_digital", "commercial_entity", "animal_origin")
_NEG_VEHICLE = ("living", "edible", "plant_origin", "animal_origin", "soft_flexible", "sweet_taste")
_NEG_ANIMAL = ("human_made", "metallic", "motorized_powered", "electronic_digital", "plant_origin")
_NEG_TOOL = ("living", "edible", "plant_origin", "animal_origin", "weather_phenom", "sweet_taste")
_NEG_ORG = ("edible", "plant_origin", "round_shape", "metallic", "four_legged", "weather_phenom")


# 72 Seed Concepts (conceptual IDs c_00 .. c_71)
# Polysemy pairs are explicitly constructed with disjoint feature signatures!
SEED_CONCEPT_SPECS: list[dict] = [
    # --- Domain: Fruit (tree & ground fruits: c_00 .. c_11) ---
    {
        "id": "c_apple_fruit",
        "domain": "fruit",
        "subgroup": "tree_pome_fruit",
        "surfaces": [
            ("りんご", REG_JA_CASUAL),
            ("リンゴ", REG_JA_CATALOG),
            ("林檎", REG_JA_LITERARY),
            ("apple", REG_EN_STD),
            ("アップル", REG_JA_CATALOG),
        ],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_red", "sweet_taste", "sour_bitter_savory", "crisp_juicy", "grows_on_tree", "peel_before_eat", "has_seeds_core", "aromatic_fragrant"),
            _NEG_PLANT_FOOD + ("liquid", "large_scale", "aquatic", "has_wings_flies"),
        ),
        "relations": [("IS_A", "c_fruit_cat"), ("USED_FOR", "c_eating_act")],
    },
    {
        "id": "c_pear_fruit",
        "domain": "fruit",
        "subgroup": "tree_pome_fruit",
        "surfaces": [
            ("梨", REG_JA_LITERARY),
            ("なし", REG_JA_CASUAL),
            ("ナシ", REG_JA_CATALOG),
            ("pear", REG_EN_STD),
        ],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sweet_taste", "crisp_juicy", "grows_on_tree", "peel_before_eat", "has_seeds_core", "seasonal_autumn"),
            _NEG_PLANT_FOOD + ("color_red", "liquid", "large_scale"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_persimmon",
        "domain": "fruit",
        "subgroup": "tree_fruit",
        "surfaces": [
            ("柿", REG_JA_LITERARY),
            ("かき", REG_JA_CASUAL),  # Polysemous with oyster!
            ("カキ", REG_JA_CATALOG),  # Polysemous with oyster!
            ("persimmon", REG_EN_STD),
        ],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sweet_taste", "grows_on_tree", "peel_before_eat", "has_seeds_core", "seasonal_autumn"),
            _NEG_PLANT_FOOD + ("aquatic", "liquid", "color_blue_white"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_peach",
        "domain": "fruit",
        "subgroup": "tree_stone_fruit",
        "surfaces": [("桃", REG_JA_LITERARY), ("もも", REG_JA_CASUAL), ("モモ", REG_JA_CATALOG), ("peach", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "soft_flexible", "color_red", "sweet_taste", "crisp_juicy", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
            _NEG_PLANT_FOOD + ("hard_rigid", "liquid"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_orange",
        "domain": "fruit",
        "subgroup": "citrus_fruit",
        "surfaces": [("みかん", REG_JA_CASUAL), ("ミカン", REG_JA_CATALOG), ("蜜柑", REG_JA_LITERARY), ("orange", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sweet_taste", "sour_bitter_savory", "crisp_juicy", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
            _NEG_PLANT_FOOD + ("liquid", "large_scale"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_lemon",
        "domain": "fruit",
        "subgroup": "citrus_fruit",
        "surfaces": [("レモン", REG_JA_CATALOG), ("檸檬", REG_JA_LITERARY), ("lemon", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sour_bitter_savory", "crisp_juicy", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
            _NEG_PLANT_FOOD + ("sweet_taste", "liquid"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_banana",
        "domain": "fruit",
        "subgroup": "tropical_fruit",
        "surfaces": [("バナナ", REG_JA_CATALOG), ("banana", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "elongated_shape", "small_handheld", "soft_flexible", "color_yellow_warm", "sweet_taste", "aromatic_fragrant", "grows_on_tree", "peel_before_eat"),
            _NEG_PLANT_FOOD + ("round_shape", "crisp_juicy", "liquid"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_strawberry",
        "domain": "fruit",
        "subgroup": "berry_fruit",
        "surfaces": [("いちご", REG_JA_CASUAL), ("イチゴ", REG_JA_CATALOG), ("苺", REG_JA_LITERARY), ("strawberry", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "small_handheld", "soft_flexible", "color_red", "sweet_taste", "sour_bitter_savory", "crisp_juicy", "aromatic_fragrant", "grows_in_ground"),
            _NEG_PLANT_FOOD + ("peel_before_eat", "grows_on_tree", "large_scale"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_grape",
        "domain": "fruit",
        "subgroup": "vine_fruit",
        "surfaces": [("ぶどう", REG_JA_CASUAL), ("ブドウ", REG_JA_CATALOG), ("葡萄", REG_JA_LITERARY), ("grape", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "soft_flexible", "sweet_taste", "crisp_juicy", "grows_in_ground", "has_seeds_core", "seasonal_autumn"),
            _NEG_PLANT_FOOD + ("liquid", "large_scale"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_watermelon",
        "domain": "fruit",
        "subgroup": "ground_fruit",
        "surfaces": [("すいか", REG_JA_CASUAL), ("スイカ", REG_JA_CATALOG), ("西瓜", REG_JA_LITERARY), ("watermelon", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "color_green", "color_red", "sweet_taste", "crisp_juicy", "grows_in_ground", "peel_before_eat", "has_seeds_core", "hard_rigid"),
            _NEG_PLANT_FOOD + ("small_handheld", "grows_on_tree"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_kiwi",
        "domain": "fruit",
        "subgroup": "vine_fruit",
        "surfaces": [("キウイ", REG_JA_CATALOG), ("kiwi", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_green", "color_yellow_warm", "sweet_taste", "sour_bitter_savory", "crisp_juicy", "peel_before_eat"),
            _NEG_PLANT_FOOD + ("liquid", "large_scale"),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },
    {
        "id": "c_mango",
        "domain": "fruit",
        "subgroup": "tropical_fruit",
        "surfaces": [("マンゴー", REG_JA_CATALOG), ("mango", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "soft_flexible", "color_yellow_warm", "sweet_taste", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
            _NEG_PLANT_FOOD + ("liquid",),
        ),
        "relations": [("IS_A", "c_fruit_cat")],
    },

    # --- Domain: Vehicles (road, rail, air, water: c_12 .. c_21) ---
    {
        "id": "c_car",
        "domain": "vehicle",
        "subgroup": "road_vehicle",
        "surfaces": [("車", REG_JA_LITERARY), ("くるま", REG_JA_CASUAL), ("自動車", REG_JA_CATALOG), ("car", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "outdoor_urban", "high_value_asset"),
            _NEG_VEHICLE + ("on_rails", "in_air", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_bus",
        "domain": "vehicle",
        "subgroup": "road_vehicle",
        "surfaces": [("バス", REG_JA_CATALOG), ("乗合バス", REG_JA_LITERARY), ("bus", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "outdoor_urban", "high_value_asset"),
            _NEG_VEHICLE + ("on_rails", "in_air", "aquatic", "small_handheld"),
        ),
        "relations": [],
    },
    {
        "id": "c_truck",
        "domain": "vehicle",
        "subgroup": "road_vehicle",
        "surfaces": [("トラック", REG_JA_CATALOG), ("貨物車", REG_JA_LITERARY), ("truck", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "outdoor_urban"),
            _NEG_VEHICLE + ("on_rails", "in_air", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_bicycle",
        "domain": "vehicle",
        "subgroup": "light_road_vehicle",
        "surfaces": [("自転車", REG_JA_LITERARY), ("じてんしゃ", REG_JA_CASUAL), ("チャリ", REG_JA_CASUAL), ("bicycle", REG_EN_STD)],
        "feats": _f(
            ("human_made", "metallic", "hard_rigid", "has_wheels", "moves_people", "outdoor_urban"),
            _NEG_VEHICLE + ("motorized_powered", "on_rails", "in_air", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_motorcycle",
        "domain": "vehicle",
        "subgroup": "light_road_vehicle",
        "surfaces": [("バイク", REG_JA_CATALOG), ("オートバイ", REG_JA_CATALOG), ("motorcycle", REG_EN_STD)],
        "feats": _f(
            ("human_made", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "outdoor_urban"),
            _NEG_VEHICLE + ("on_rails", "in_air", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_train",
        "domain": "vehicle",
        "subgroup": "rail_vehicle",
        "surfaces": [("電車", REG_JA_LITERARY), ("でんしゃ", REG_JA_CASUAL), ("train", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "on_rails", "outdoor_urban", "elongated_shape"),
            _NEG_VEHICLE + ("in_air", "aquatic", "small_handheld"),
        ),
        "relations": [],
    },
    {
        "id": "c_shinkansen",
        "domain": "vehicle",
        "subgroup": "rail_vehicle",
        "surfaces": [("新幹線", REG_JA_LITERARY), ("しんかんせん", REG_JA_CASUAL), ("bullet_train", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "on_rails", "outdoor_urban", "elongated_shape", "high_value_asset"),
            _NEG_VEHICLE + ("in_air", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_airplane",
        "domain": "vehicle",
        "subgroup": "air_vehicle",
        "surfaces": [("飛行機", REG_JA_LITERARY), ("ひこうき", REG_JA_CASUAL), ("airplane", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "has_wings_flies", "motorized_powered", "moves_people", "in_air", "high_value_asset"),
            _NEG_VEHICLE + ("on_rails", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_ship",
        "domain": "vehicle",
        "subgroup": "water_vehicle",
        "surfaces": [("船", REG_JA_LITERARY), ("ふね", REG_JA_CASUAL), ("ship", REG_EN_STD)],
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "moves_people", "aquatic", "high_value_asset"),
            _NEG_VEHICLE + ("has_wheels", "on_rails", "in_air"),
        ),
        "relations": [],
    },
    {
        "id": "c_boat",
        "domain": "vehicle",
        "subgroup": "water_vehicle",
        "surfaces": [("ボート", REG_JA_CATALOG), ("小舟", REG_JA_LITERARY), ("boat", REG_EN_STD)],
        "feats": _f(
            ("human_made", "wooden_paper", "hard_rigid", "moves_people", "aquatic"),
            _NEG_VEHICLE + ("has_wheels", "on_rails", "in_air", "large_scale"),
        ),
        "relations": [],
    },

    # --- Domain: Animals (mammals, birds, marine, insects: c_22 .. c_34) ---
    {
        "id": "c_dog",
        "domain": "animal",
        "subgroup": "domestic_mammal",
        "surfaces": [("犬", REG_JA_LITERARY), ("いぬ", REG_JA_CASUAL), ("イヌ", REG_JA_CATALOG), ("dog", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "four_legged", "soft_flexible", "indoor_household", "outdoor_urban"),
            _NEG_ANIMAL + ("wild_animal", "has_wings_flies", "aquatic", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_cat",
        "domain": "animal",
        "subgroup": "domestic_mammal",
        "surfaces": [("猫", REG_JA_LITERARY), ("ねこ", REG_JA_CASUAL), ("ネコ", REG_JA_CATALOG), ("cat", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "small_handheld", "four_legged", "soft_flexible", "indoor_household"),
            _NEG_ANIMAL + ("wild_animal", "has_wings_flies", "aquatic", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_lion",
        "domain": "animal",
        "subgroup": "wild_mammal",
        "surfaces": [("ライオン", REG_JA_CATALOG), ("獅子", REG_JA_LITERARY), ("lion", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "large_scale", "four_legged", "wild_animal", "color_yellow_warm", "poisonous_hazard"),
            _NEG_ANIMAL + ("indoor_household", "has_wings_flies", "aquatic", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_elephant",
        "domain": "animal",
        "subgroup": "wild_mammal",
        "surfaces": [("象", REG_JA_LITERARY), ("ぞう", REG_JA_CASUAL), ("ゾウ", REG_JA_CATALOG), ("elephant", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "large_scale", "four_legged", "wild_animal"),
            _NEG_ANIMAL + ("small_handheld", "indoor_household", "has_wings_flies", "aquatic", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_rabbit",
        "domain": "animal",
        "subgroup": "small_mammal",
        "surfaces": [("うさぎ", REG_JA_CASUAL), ("ウサギ", REG_JA_CATALOG), ("兎", REG_JA_LITERARY), ("rabbit", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "small_handheld", "four_legged", "soft_flexible", "color_blue_white"),
            _NEG_ANIMAL + ("large_scale", "has_wings_flies", "aquatic", "poisonous_hazard"),
        ),
        "relations": [],
    },
    {
        "id": "c_sparrow",
        "domain": "animal",
        "subgroup": "bird",
        "surfaces": [("すずめ", REG_JA_CASUAL), ("スズメ", REG_JA_CATALOG), ("雀", REG_JA_LITERARY), ("sparrow", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "small_handheld", "has_wings_flies", "in_air", "wild_animal", "color_yellow_warm"),
            _NEG_ANIMAL + ("four_legged", "aquatic", "large_scale"),
        ),
        "relations": [],
    },
    {
        "id": "c_eagle",
        "domain": "animal",
        "subgroup": "bird",
        "surfaces": [("わし", REG_JA_CASUAL), ("鷲", REG_JA_LITERARY), ("eagle", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "has_wings_flies", "in_air", "wild_animal", "poisonous_hazard"),
            _NEG_ANIMAL + ("four_legged", "aquatic", "indoor_household"),
        ),
        "relations": [],
    },
    {
        "id": "c_penguin",
        "domain": "animal",
        "subgroup": "aquatic_bird",
        "surfaces": [("ペンギン", REG_JA_CATALOG), ("penguin", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "aquatic", "wild_animal", "cold_cool", "color_blue_white"),
            _NEG_ANIMAL + ("has_wings_flies", "four_legged", "in_air"),
        ),
        "relations": [],
    },
    {
        "id": "c_salmon",
        "domain": "animal",
        "subgroup": "marine_edible",
        "surfaces": [("さけ", REG_JA_CASUAL), ("サケ", REG_JA_CATALOG), ("鮭", REG_JA_LITERARY), ("salmon", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "edible", "aquatic", "wild_animal", "color_red", "cold_cool"),
            _NEG_ANIMAL + ("four_legged", "has_wings_flies", "indoor_household"),
        ),
        "relations": [],
    },
    {
        "id": "c_oyster",
        "domain": "animal",
        "subgroup": "marine_edible",
        "surfaces": [
            ("牡蠣", REG_JA_LITERARY),
            ("かき", REG_JA_CASUAL),   # Polysemous with persimmon!
            ("カキ", REG_JA_CATALOG),   # Polysemous with persimmon!
            ("oyster", REG_EN_STD),
        ],
        "feats": _f(
            ("living", "animal_origin", "edible", "small_handheld", "hard_rigid", "aquatic", "sour_bitter_savory", "crisp_juicy", "cold_cool"),
            _NEG_ANIMAL + ("grows_on_tree", "sweet_taste", "four_legged", "has_wings_flies"),
        ),
        "relations": [],
    },
    {
        "id": "c_dolphin",
        "domain": "animal",
        "subgroup": "marine_mammal",
        "surfaces": [("イルカ", REG_JA_CATALOG), ("海豚", REG_JA_LITERARY), ("dolphin", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "large_scale", "aquatic", "wild_animal", "color_blue_white"),
            _NEG_ANIMAL + ("four_legged", "has_wings_flies", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_spider",
        "domain": "animal",
        "subgroup": "arthropod",
        "surfaces": [
            ("蜘蛛", REG_JA_LITERARY),
            ("くも", REG_JA_CASUAL),   # Polysemous with cloud!
            ("クモ", REG_JA_CATALOG),   # Polysemous with cloud!
            ("spider", REG_EN_STD),
        ],
        "feats": _f(
            ("living", "animal_origin", "small_handheld", "wild_animal", "indoor_household", "outdoor_urban", "poisonous_hazard"),
            _NEG_ANIMAL + ("in_air", "weather_phenom", "has_wings_flies", "four_legged", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_bee",
        "domain": "animal",
        "subgroup": "flying_insect",
        "surfaces": [("蜂", REG_JA_LITERARY), ("はち", REG_JA_CASUAL), ("ハチ", REG_JA_CATALOG), ("bee", REG_EN_STD)],
        "feats": _f(
            ("living", "animal_origin", "small_handheld", "has_wings_flies", "in_air", "wild_animal", "color_yellow_warm", "poisonous_hazard"),
            _NEG_ANIMAL + ("four_legged", "aquatic", "large_scale"),
        ),
        "relations": [],
    },

    # --- Domain: Tools & Household Artifacts (c_35 .. c_47) ---
    {
        "id": "c_knife",
        "domain": "tool",
        "subgroup": "cutting_tool",
        "surfaces": [("包丁", REG_JA_LITERARY), ("ナイフ", REG_JA_CATALOG), ("knife", REG_EN_STD)],
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "metallic", "hard_rigid", "cuts_slices", "for_eating", "indoor_household", "shiny_lustrous", "poisonous_hazard"),
            _NEG_TOOL + ("motorized_powered", "electronic_digital", "paired_set"),
        ),
        "relations": [],
    },
    {
        "id": "c_scissors",
        "domain": "tool",
        "subgroup": "cutting_tool",
        "surfaces": [("はさみ", REG_JA_CASUAL), ("ハサミ", REG_JA_CATALOG), ("鋏", REG_JA_LITERARY), ("scissors", REG_EN_STD)],
        "feats": _f(
            ("human_made", "small_handheld", "metallic", "hard_rigid", "cuts_slices", "indoor_household", "for_writing_info", "shiny_lustrous", "paired_set"),
            _NEG_TOOL + ("motorized_powered", "electronic_digital", "for_eating"),
        ),
        "relations": [],
    },
    {
        "id": "c_chopsticks",
        "domain": "tool",
        "subgroup": "eating_utensil",
        "surfaces": [
            ("箸", REG_JA_LITERARY),
            ("お箸", REG_JA_CASUAL),
            ("はし", REG_JA_CASUAL),   # Polysemous with bridge!
            ("ハシ", REG_JA_CATALOG),
            ("chopsticks", REG_EN_STD),
        ],
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "wooden_paper", "hard_rigid", "for_eating", "indoor_household", "paired_set"),
            _NEG_TOOL + ("large_scale", "outdoor_urban", "moves_people", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_fork",
        "domain": "tool",
        "subgroup": "eating_utensil",
        "surfaces": [("フォーク", REG_JA_CATALOG), ("fork", REG_EN_STD)],
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "metallic", "hard_rigid", "for_eating", "indoor_household", "shiny_lustrous"),
            _NEG_TOOL + ("cuts_slices", "paired_set", "large_scale"),
        ),
        "relations": [],
    },
    {
        "id": "c_pen",
        "domain": "tool",
        "subgroup": "writing_tool",
        "surfaces": [("ペン", REG_JA_CATALOG), ("ボールペン", REG_JA_CATALOG), ("pen", REG_EN_STD)],
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "hard_rigid", "for_writing_info", "indoor_household"),
            _NEG_TOOL + ("electronic_digital", "for_eating", "large_scale"),
        ),
        "relations": [],
    },
    {
        "id": "c_pencil",
        "domain": "tool",
        "subgroup": "writing_tool",
        "surfaces": [("鉛筆", REG_JA_LITERARY), ("えんぴつ", REG_JA_CASUAL), ("pencil", REG_EN_STD)],
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "wooden_paper", "hard_rigid", "for_writing_info", "indoor_household"),
            _NEG_TOOL + ("electronic_digital", "metallic", "for_eating"),
        ),
        "relations": [],
    },
    {
        "id": "c_paper",
        "domain": "tool",
        "subgroup": "stationery",
        "surfaces": [
            ("紙", REG_JA_LITERARY),
            ("かみ", REG_JA_CASUAL),   # Polysemous with hair!
            ("カミ", REG_JA_CATALOG),
            ("paper", REG_EN_STD),
        ],
        "feats": _f(
            ("human_made", "small_handheld", "wooden_paper", "soft_flexible", "color_blue_white", "for_writing_info", "indoor_household"),
            _NEG_TOOL + ("body_part_assoc", "metallic", "hard_rigid", "living"),
        ),
        "relations": [],
    },
    {
        "id": "c_notebook",
        "domain": "tool",
        "subgroup": "stationery",
        "surfaces": [("ノート", REG_JA_CATALOG), ("手帳", REG_JA_LITERARY), ("notebook", REG_EN_STD)],
        "feats": _f(
            ("human_made", "small_handheld", "wooden_paper", "soft_flexible", "for_writing_info", "indoor_household"),
            _NEG_TOOL + ("electronic_digital", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_smartphone",
        "domain": "tool",
        "subgroup": "digital_device",
        "surfaces": [("スマホ", REG_JA_CASUAL), ("スマートフォン", REG_JA_CATALOG), ("smartphone", REG_EN_STD)],
        "feats": _f(
            ("human_made", "small_handheld", "metallic", "hard_rigid", "motorized_powered", "for_writing_info", "electronic_digital", "indoor_household", "high_value_asset", "fragile_breakable"),
            _NEG_TOOL + ("wooden_paper", "for_eating", "large_scale"),
        ),
        "relations": [],
    },
    {
        "id": "c_laptop",
        "domain": "tool",
        "subgroup": "digital_device",
        "surfaces": [("パソコン", REG_JA_CASUAL), ("ノートPC", REG_JA_CATALOG), ("laptop", REG_EN_STD)],
        "feats": _f(
            ("human_made", "metallic", "hard_rigid", "motorized_powered", "for_writing_info", "electronic_digital", "indoor_household", "high_value_asset", "fragile_breakable"),
            _NEG_TOOL + ("wooden_paper", "for_eating", "small_handheld"),
        ),
        "relations": [],
    },
    {
        "id": "c_glass_cup",
        "domain": "tool",
        "subgroup": "tableware",
        "surfaces": [("コップ", REG_JA_CASUAL), ("グラス", REG_JA_CATALOG), ("glass", REG_EN_STD)],
        "feats": _f(
            ("human_made", "small_handheld", "hard_rigid", "for_eating", "indoor_household", "fragile_breakable", "color_blue_white"),
            _NEG_TOOL + ("metallic", "cuts_slices", "motorized_powered"),
        ),
        "relations": [],
    },
    {
        "id": "c_ceramic_plate",
        "domain": "tool",
        "subgroup": "tableware",
        "surfaces": [("皿", REG_JA_LITERARY), ("お皿", REG_JA_CASUAL), ("plate", REG_EN_STD)],
        "feats": _f(
            ("human_made", "round_shape", "small_handheld", "hard_rigid", "for_eating", "indoor_household", "fragile_breakable", "color_blue_white"),
            _NEG_TOOL + ("cuts_slices", "motorized_powered"),
        ),
        "relations": [],
    },
    {
        "id": "c_chair",
        "domain": "tool",
        "subgroup": "furniture",
        "surfaces": [("椅子", REG_JA_LITERARY), ("いす", REG_JA_CASUAL), ("イス", REG_JA_CATALOG), ("chair", REG_EN_STD)],
        "feats": _f(
            ("human_made", "wooden_paper", "hard_rigid", "indoor_household"),
            _NEG_TOOL + ("small_handheld", "for_eating", "electronic_digital", "fragile_breakable"),
        ),
        "relations": [],
    },

    # --- Domain: Org / Place / Infrastructure & Polysemy Anchors (c_48 .. c_56) ---
    {
        "id": "c_apple_corp",
        "domain": "org_place",
        "subgroup": "tech_corp",
        "surfaces": [
            ("Apple", REG_EN_STD),
            ("アップル", REG_JA_CATALOG),  # Polysemous with fruit!
            ("Apple社", REG_JA_MIXED),
        ],
        "feats": _f(
            ("abstract_org", "commercial_entity", "electronic_digital", "for_writing_info", "high_value_asset"),
            _NEG_ORG + ("living", "grows_on_tree", "sweet_taste", "crisp_juicy", "peel_before_eat", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_amazon_corp",
        "domain": "org_place",
        "subgroup": "tech_corp",
        "surfaces": [
            ("Amazon", REG_EN_STD),
            ("アマゾン", REG_JA_CATALOG),  # Polysemous with river!
            ("Amazon社", REG_JA_MIXED),
        ],
        "feats": _f(
            ("abstract_org", "commercial_entity", "electronic_digital", "for_writing_info", "high_value_asset"),
            _NEG_ORG + ("natural_form", "aquatic", "liquid", "living"),
        ),
        "relations": [],
    },
    {
        "id": "c_bank_finance",
        "domain": "org_place",
        "subgroup": "finance_org",
        "surfaces": [
            ("銀行", REG_JA_LITERARY),
            ("ぎんこう", REG_JA_CASUAL),
            ("bank", REG_EN_STD),        # Polysemous with riverbank!
        ],
        "feats": _f(
            ("abstract_org", "commercial_entity", "outdoor_urban", "high_value_asset", "human_made"),
            _NEG_ORG + ("natural_form", "aquatic", "liquid", "living"),
        ),
        "relations": [],
    },
    {
        "id": "c_bridge",
        "domain": "org_place",
        "subgroup": "infrastructure",
        "surfaces": [
            ("橋", REG_JA_LITERARY),
            ("はし", REG_JA_CASUAL),     # Polysemous with chopsticks!
            ("bridge", REG_EN_STD),
        ],
        "feats": _f(
            ("human_made", "elongated_shape", "large_scale", "hard_rigid", "outdoor_urban", "moves_people", "aquatic"),
            ("living", "edible", "small_handheld", "for_eating", "paired_set", "indoor_household"),
        ),
        "relations": [],
    },
    {
        "id": "c_school",
        "domain": "org_place",
        "subgroup": "public_building",
        "surfaces": [("学校", REG_JA_LITERARY), ("がっこう", REG_JA_CASUAL), ("school", REG_EN_STD)],
        "feats": _f(
            ("abstract_org", "human_made", "large_scale", "outdoor_urban", "for_writing_info"),
            _NEG_ORG + ("aquatic", "electronic_digital"),
        ),
        "relations": [],
    },
    {
        "id": "c_hospital",
        "domain": "org_place",
        "subgroup": "public_building",
        "surfaces": [("病院", REG_JA_LITERARY), ("びょういん", REG_JA_CASUAL), ("hospital", REG_EN_STD)],
        "feats": _f(
            ("abstract_org", "human_made", "large_scale", "outdoor_urban"),
            _NEG_ORG + ("aquatic", "commercial_entity"),
        ),
        "relations": [],
    },
    {
        "id": "c_library",
        "domain": "org_place",
        "subgroup": "public_building",
        "surfaces": [("図書館", REG_JA_LITERARY), ("としょかん", REG_JA_CASUAL), ("library", REG_EN_STD)],
        "feats": _f(
            ("abstract_org", "human_made", "large_scale", "outdoor_urban", "wooden_paper", "for_writing_info"),
            _NEG_ORG + ("aquatic", "commercial_entity"),
        ),
        "relations": [],
    },
    {
        "id": "c_supermarket",
        "domain": "org_place",
        "subgroup": "commercial_place",
        "surfaces": [("スーパー", REG_JA_CASUAL), ("スーパーマーケット", REG_JA_CATALOG), ("supermarket", REG_EN_STD)],
        "feats": _f(
            ("abstract_org", "human_made", "large_scale", "commercial_entity", "outdoor_urban"),
            ("living", "natural_form", "aquatic", "weather_phenom"),
        ),
        "relations": [],
    },
    {
        "id": "c_train_station",
        "domain": "org_place",
        "subgroup": "infrastructure",
        "surfaces": [("駅", REG_JA_LITERARY), ("えき", REG_JA_CASUAL), ("station", REG_EN_STD)],
        "feats": _f(
            ("abstract_org", "human_made", "large_scale", "outdoor_urban", "moves_people", "on_rails"),
            _NEG_ORG + ("natural_form", "aquatic"),
        ),
        "relations": [],
    },

    # --- Domain: Nature / Weather (c_57 .. c_63) ---
    {
        "id": "c_rain",
        "domain": "nature",
        "subgroup": "precipitation",
        "surfaces": [
            ("雨", REG_JA_LITERARY),
            ("あめ", REG_JA_CASUAL),     # Polysemous with candy!
            ("アメ", REG_JA_CATALOG),     # Polysemous with candy!
            ("rain", REG_EN_STD),
        ],
        "feats": _f(
            ("natural_form", "liquid", "color_blue_white", "aquatic", "weather_phenom", "falls_from_sky", "cold_cool", "in_air"),
            ("human_made", "edible", "sweet_taste", "hard_rigid", "small_handheld", "living", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_snow",
        "domain": "nature",
        "subgroup": "precipitation",
        "surfaces": [("雪", REG_JA_LITERARY), ("ゆき", REG_JA_CASUAL), ("snow", REG_EN_STD)],
        "feats": _f(
            ("natural_form", "soft_flexible", "color_blue_white", "aquatic", "weather_phenom", "falls_from_sky", "cold_cool", "in_air"),
            ("human_made", "sweet_taste", "warm_hot", "living", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_cloud",
        "domain": "nature",
        "subgroup": "sky_phenom",
        "surfaces": [
            ("雲", REG_JA_LITERARY),
            ("くも", REG_JA_CASUAL),     # Polysemous with spider!
            ("クモ", REG_JA_CATALOG),     # Polysemous with spider!
            ("cloud", REG_EN_STD),
        ],
        "feats": _f(
            ("natural_form", "large_scale", "soft_flexible", "color_blue_white", "in_air", "weather_phenom", "aquatic"),
            ("living", "animal_origin", "poisonous_hazard", "indoor_household", "small_handheld", "metallic", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_amazon_river",
        "domain": "nature",
        "subgroup": "waterway",
        "surfaces": [
            ("アマゾン川", REG_JA_MIXED),
            ("アマゾン", REG_JA_CATALOG),  # Polysemous with Amazon corp!
            ("Amazon_River", REG_EN_STD),
        ],
        "feats": _f(
            ("natural_form", "elongated_shape", "large_scale", "liquid", "aquatic", "color_blue_white"),
            ("human_made", "abstract_org", "commercial_entity", "electronic_digital", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_riverbank",
        "domain": "nature",
        "subgroup": "waterway",
        "surfaces": [
            ("川岸", REG_JA_LITERARY),
            ("かわぎし", REG_JA_CASUAL),
            ("bank", REG_EN_STD),         # Polysemous with financial bank!
        ],
        "feats": _f(
            ("natural_form", "elongated_shape", "large_scale", "aquatic", "color_green"),
            ("abstract_org", "commercial_entity", "human_made", "high_value_asset", "electronic_digital"),
        ),
        "relations": [],
    },
    {
        "id": "c_mountain",
        "domain": "nature",
        "subgroup": "landform",
        "surfaces": [("山", REG_JA_LITERARY), ("やま", REG_JA_CASUAL), ("mountain", REG_EN_STD)],
        "feats": _f(
            ("natural_form", "large_scale", "hard_rigid", "color_green", "seasonal_autumn"),
            ("human_made", "small_handheld", "liquid", "electronic_digital"),
        ),
        "relations": [],
    },
    {
        "id": "c_ocean",
        "domain": "nature",
        "subgroup": "waterway",
        "surfaces": [("海", REG_JA_LITERARY), ("うみ", REG_JA_CASUAL), ("ocean", REG_EN_STD)],
        "feats": _f(
            ("natural_form", "large_scale", "liquid", "aquatic", "color_blue_white", "sour_bitter_savory"),
            ("human_made", "small_handheld", "dry_ground", ) if False else ("human_made", "small_handheld", "electronic_digital"),
        ),
        "relations": [],
    },

    # --- Domain: Food / Drink / Body / Clothing (c_64 .. c_71) ---
    {
        "id": "c_candy",
        "domain": "food_drink",
        "subgroup": "sweet_confection",
        "surfaces": [
            ("飴", REG_JA_LITERARY),
            ("あめ", REG_JA_CASUAL),     # Polysemous with rain!
            ("アメ", REG_JA_CATALOG),     # Polysemous with rain!
            ("candy", REG_EN_STD),
        ],
        "feats": _f(
            ("human_made", "edible", "round_shape", "small_handheld", "hard_rigid", "sweet_taste", "aromatic_fragrant", "color_red"),
            ("natural_form", "liquid", "weather_phenom", "falls_from_sky", "large_scale", "living"),
        ),
        "relations": [],
    },
    {
        "id": "c_chocolate",
        "domain": "food_drink",
        "subgroup": "sweet_confection",
        "surfaces": [("チョコ", REG_JA_CASUAL), ("チョコレート", REG_JA_CATALOG), ("chocolate", REG_EN_STD)],
        "feats": _f(
            ("human_made", "edible", "small_handheld", "color_yellow_warm", "sweet_taste", "aromatic_fragrant"),
            ("natural_form", "liquid", "weather_phenom", "living", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_coffee",
        "domain": "food_drink",
        "subgroup": "hot_drink",
        "surfaces": [("コーヒー", REG_JA_CATALOG), ("珈琲", REG_JA_LITERARY), ("coffee", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "liquid", "color_yellow_warm", "sour_bitter_savory", "aromatic_fragrant", "warm_hot"),
            ("hard_rigid", "solid_fruit", ) if False else ("hard_rigid", "sweet_taste", "living", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_green_tea",
        "domain": "food_drink",
        "subgroup": "hot_drink",
        "surfaces": [("お茶", REG_JA_CASUAL), ("緑茶", REG_JA_LITERARY), ("green_tea", REG_EN_STD)],
        "feats": _f(
            ("plant_origin", "edible", "liquid", "color_green", "sour_bitter_savory", "aromatic_fragrant", "warm_hot"),
            ("hard_rigid", "sweet_taste", "living", "metallic"),
        ),
        "relations": [],
    },
    {
        "id": "c_bread",
        "domain": "food_drink",
        "subgroup": "staple_food",
        "surfaces": [("パン", REG_JA_CATALOG), ("bread", REG_EN_STD)],
        "feats": _f(
            ("human_made", "plant_origin", "edible", "soft_flexible", "color_yellow_warm", "aromatic_fragrant", "warm_hot"),
            ("liquid", "metallic", "living", "aquatic"),
        ),
        "relations": [],
    },
    {
        "id": "c_hair",
        "domain": "clothing",
        "subgroup": "body_part",
        "surfaces": [
            ("髪", REG_JA_LITERARY),
            ("髪の毛", REG_JA_CASUAL),
            ("かみ", REG_JA_CASUAL),     # Polysemous with paper!
            ("hair", REG_EN_STD),
        ],
        "feats": _f(
            ("animal_origin", "elongated_shape", "soft_flexible", "body_part_assoc"),
            ("human_made", "wooden_paper", "for_writing_info", "metallic", "edible"),
        ),
        "relations": [],
    },
    {
        "id": "c_coat",
        "domain": "clothing",
        "subgroup": "outerwear",
        "surfaces": [("コート", REG_JA_CATALOG), ("上着", REG_JA_LITERARY), ("coat", REG_EN_STD)],
        "feats": _f(
            ("human_made", "soft_flexible", "wearable", "warm_hot", "indoor_household", "outdoor_urban"),
            ("edible", "metallic", "living", "motorized_powered"),
        ),
        "relations": [],
    },
    {
        "id": "c_umbrella",
        "domain": "tool",
        "subgroup": "rain_gear",
        "surfaces": [("傘", REG_JA_LITERARY), ("かさ", REG_JA_CASUAL), ("umbrella", REG_EN_STD)],
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "metallic", "outdoor_urban"),
            ("edible", "living", "motorized_powered", "electronic_digital"),
        ),
        "relations": [],
    },
    {
        "id": "c_gold_coin",
        "domain": "tool",
        "subgroup": "currency",
        "surfaces": [("硬貨", REG_JA_LITERARY), ("コイン", REG_JA_CATALOG), ("coin", REG_EN_STD)],
        "feats": _f(
            ("human_made", "round_shape", "small_handheld", "metallic", "hard_rigid", "shiny_lustrous", "high_value_asset"),
            ("living", "edible", "soft_flexible", "plant_origin", "liquid"),
        ),
        "relations": [],
    },
]

assert len(SEED_CONCEPT_SPECS) == 73, f"Expected 73 seed concepts, got {len(SEED_CONCEPT_SPECS)}"
SEED_CONCEPT_BY_ID: dict[str, dict] = {c["id"]: c for c in SEED_CONCEPT_SPECS}


# ---------------------------------------------------------------------------
# Independent Taxonomic Reference GT (NOT derived by executing ConceptHubSpace)
# Defines the canonical domain/subgroup shared properties and discriminating diffs.
# ---------------------------------------------------------------------------
INDEPENDENT_TAXONOMY_GT: dict[str, dict] = {
    "tree_fruit_pair": {
        "desc": "木になる丸い果実（りんご・梨・柿・桃・みかん等）",
        "core_shared_pos": ("plant_origin", "edible", "round_shape", "small_handheld", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
        "core_shared_neg": ("human_made", "metallic", "motorized_powered", "electronic_digital", "commercial_entity", "animal_origin"),
    },
    "citrus_pair": {
        "desc": "柑橘系の丸い果実（みかん・レモン）",
        "core_shared_pos": ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sour_bitter_savory", "crisp_juicy", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
        "core_shared_neg": ("human_made", "metallic", "motorized_powered", "electronic_digital", "liquid"),
    },
    "road_motor_vehicle_pair": {
        "desc": "道路を走る大型自動車（車・バス・トラック）",
        "core_shared_pos": ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "outdoor_urban"),
        "core_shared_neg": ("living", "edible", "plant_origin", "animal_origin", "on_rails", "in_air", "aquatic"),
    },
    "rail_vehicle_pair": {
        "desc": "軌道上を走る鉄道車両（電車・新幹線）",
        "core_shared_pos": ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "on_rails", "outdoor_urban", "elongated_shape"),
        "core_shared_neg": ("living", "edible", "in_air", "aquatic"),
    },
    "domestic_mammal_pair": {
        "desc": "室内で飼われる四足哺乳類（犬・猫）",
        "core_shared_pos": ("living", "animal_origin", "four_legged", "soft_flexible", "indoor_household"),
        "core_shared_neg": ("human_made", "metallic", "wild_animal", "has_wings_flies", "aquatic", "edible"),
    },
    "wild_mammal_pair": {
        "desc": "大型の野生四足哺乳類（ライオン・象）",
        "core_shared_pos": ("living", "animal_origin", "large_scale", "four_legged", "wild_animal"),
        "core_shared_neg": ("human_made", "metallic", "indoor_household", "has_wings_flies", "aquatic", "edible"),
    },
    "flying_bird_pair": {
        "desc": "空を飛ぶ野生の鳥類（すずめ・わし）",
        "core_shared_pos": ("living", "animal_origin", "has_wings_flies", "in_air", "wild_animal"),
        "core_shared_neg": ("human_made", "four_legged", "aquatic", "indoor_household"),
    },
    "cutting_tool_pair": {
        "desc": "刃物系の手道具（包丁・はさみ）",
        "core_shared_pos": ("human_made", "small_handheld", "metallic", "hard_rigid", "cuts_slices", "indoor_household", "shiny_lustrous"),
        "core_shared_neg": ("living", "edible", "motorized_powered", "electronic_digital"),
    },
    "writing_tool_pair": {
        "desc": "細長い筆記具（ペン・鉛筆）",
        "core_shared_pos": ("human_made", "elongated_shape", "small_handheld", "hard_rigid", "for_writing_info", "indoor_household"),
        "core_shared_neg": ("living", "edible", "electronic_digital", "for_eating"),
    },
    "digital_device_pair": {
        "desc": "電子デジタル情報機器（スマホ・ノートPC）",
        "core_shared_pos": ("human_made", "metallic", "hard_rigid", "motorized_powered", "for_writing_info", "electronic_digital", "indoor_household", "high_value_asset", "fragile_breakable"),
        "core_shared_neg": ("living", "edible", "wooden_paper", "for_eating"),
    },
    "tech_corp_pair": {
        "desc": "商業IT企業（Apple社・Amazon社）",
        "core_shared_pos": ("abstract_org", "commercial_entity", "electronic_digital", "for_writing_info", "high_value_asset"),
        "core_shared_neg": ("living", "edible", "natural_form", "aquatic", "metallic"),
    },
    "hot_drink_pair": {
        "desc": "植物由来の温かい飲み物（コーヒー・緑茶）",
        "core_shared_pos": ("plant_origin", "edible", "liquid", "sour_bitter_savory", "aromatic_fragrant", "warm_hot"),
        "core_shared_neg": ("hard_rigid", "sweet_taste", "living", "metallic"),
    },
    "precipitation_pair": {
        "desc": "空から降る冷たい気象現象（雨・雪）",
        "core_shared_pos": ("natural_form", "color_blue_white", "aquatic", "weather_phenom", "falls_from_sky", "cold_cool", "in_air"),
        "core_shared_neg": ("human_made", "sweet_taste", "living", "metallic"),
    },
    "sweet_pair": {
        "desc": "甘い一口サイズの菓子（飴・チョコ）",
        "core_shared_pos": ("human_made", "edible", "small_handheld", "sweet_taste", "aromatic_fragrant"),
        "core_shared_neg": ("natural_form", "liquid", "weather_phenom", "living"),
    },
}

# Unseen held-out concepts (NOT in SEED_CONCEPT_SPECS) for 11A generalization & 11C/11D novel-concept split
HELDOUT_UNSEEN_CONCEPTS: list[dict] = [
    {
        "id": "u_plum",
        "label_ja": "すもも",
        "domain": "fruit",
        "tax_group": "tree_fruit_pair",
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_red", "sweet_taste", "sour_bitter_savory", "crisp_juicy", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
            _NEG_PLANT_FOOD + ("liquid", "large_scale"),
        ),
    },
    {
        "id": "u_apricot",
        "label_ja": "あんず",
        "domain": "fruit",
        "tax_group": "tree_fruit_pair",
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sweet_taste", "sour_bitter_savory", "grows_on_tree", "peel_before_eat", "has_seeds_core", "aromatic_fragrant"),
            _NEG_PLANT_FOOD + ("liquid", "large_scale"),
        ),
    },
    {
        "id": "u_grapefruit",
        "label_ja": "グレープフルーツ",
        "domain": "fruit",
        "tax_group": "citrus_pair",
        "feats": _f(
            ("plant_origin", "edible", "round_shape", "small_handheld", "color_yellow_warm", "sour_bitter_savory", "crisp_juicy", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "has_seeds_core"),
            _NEG_PLANT_FOOD + ("liquid",),
        ),
    },
    {
        "id": "u_taxi",
        "label_ja": "タクシー",
        "domain": "vehicle",
        "tax_group": "road_motor_vehicle_pair",
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "outdoor_urban", "high_value_asset"),
            _NEG_VEHICLE + ("on_rails", "in_air", "aquatic"),
        ),
    },
    {
        "id": "u_tram",
        "label_ja": "路面電車",
        "domain": "vehicle",
        "tax_group": "rail_vehicle_pair",
        "feats": _f(
            ("human_made", "large_scale", "metallic", "hard_rigid", "motorized_powered", "has_wheels", "moves_people", "on_rails", "outdoor_urban", "elongated_shape"),
            _NEG_VEHICLE + ("in_air", "aquatic"),
        ),
    },
    {
        "id": "u_wolf",
        "label_ja": "おおかみ",
        "domain": "animal",
        "tax_group": "wild_mammal_pair",
        "feats": _f(
            ("living", "animal_origin", "large_scale", "four_legged", "wild_animal", "poisonous_hazard"),
            _NEG_ANIMAL + ("indoor_household", "has_wings_flies", "aquatic", "edible"),
        ),
    },
    {
        "id": "u_owl",
        "label_ja": "ふくろう",
        "domain": "animal",
        "tax_group": "flying_bird_pair",
        "feats": _f(
            ("living", "animal_origin", "small_handheld", "has_wings_flies", "in_air", "wild_animal", "color_yellow_warm"),
            _NEG_ANIMAL + ("four_legged", "aquatic", "indoor_household"),
        ),
    },
    {
        "id": "u_utility_knife",
        "label_ja": "カッター",
        "domain": "tool",
        "tax_group": "cutting_tool_pair",
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "metallic", "hard_rigid", "cuts_slices", "indoor_household", "shiny_lustrous", "for_writing_info"),
            _NEG_TOOL + ("motorized_powered", "electronic_digital"),
        ),
    },
    {
        "id": "u_marker",
        "label_ja": "マーカー",
        "domain": "tool",
        "tax_group": "writing_tool_pair",
        "feats": _f(
            ("human_made", "elongated_shape", "small_handheld", "hard_rigid", "for_writing_info", "indoor_household"),
            _NEG_TOOL + ("electronic_digital", "for_eating"),
        ),
    },
    {
        "id": "u_tablet",
        "label_ja": "タブレット",
        "domain": "tool",
        "tax_group": "digital_device_pair",
        "feats": _f(
            ("human_made", "small_handheld", "metallic", "hard_rigid", "motorized_powered", "for_writing_info", "electronic_digital", "indoor_household", "high_value_asset", "fragile_breakable"),
            _NEG_TOOL + ("wooden_paper", "for_eating"),
        ),
    },
    {
        "id": "u_cocoa",
        "label_ja": "ココア",
        "domain": "food_drink",
        "tax_group": "hot_drink_pair",
        "feats": _f(
            ("plant_origin", "edible", "liquid", "color_yellow_warm", "sour_bitter_savory", "aromatic_fragrant", "warm_hot"),
            ("hard_rigid", "sweet_taste", "living", "metallic"),
        ),
        # intentional clean alignment to hot_drink_pair
    },
    {
        "id": "u_hail",
        "label_ja": "ひょう",
        "domain": "nature",
        "tax_group": "precipitation_pair",
        "feats": _f(
            ("natural_form", "round_shape", "small_handheld", "hard_rigid", "color_blue_white", "aquatic", "weather_phenom", "falls_from_sky", "cold_cool", "in_air"),
            ("human_made", "sweet_taste", "living", "metallic"),
        ),
    },
]

# Genuinely novel concepts absent from SEED_CONCEPT_SPECS (used as NOVEL concept targets in 11C/11D)
# These have distinct non-trivial combinations that conflict (>= 2.0) with EVERY known seed hub!
NOVEL_CONCEPT_SPECS: list[dict] = [
    {"id": "n_durian", "desc_ja": "トゲだらけで悪臭がするがクリーム状の大型熱帯果実", "near_seed": "c_banana",
     "feats": _f(("plant_origin", "edible", "large_scale", "hard_rigid", "color_green", "sweet_taste", "aromatic_fragrant", "grows_on_tree", "peel_before_eat", "poisonous_hazard"),
                 _NEG_PLANT_FOOD + ("small_handheld", "crisp_juicy", "soft_flexible", "color_red", "color_yellow_warm", "aquatic", "liquid", "natural_form", "weather_phenom", "in_air", "for_writing_info", "for_eating", "indoor_household", "outdoor_urban", "high_value_asset", "cold_cool", "seasonal_autumn"))},
    {"id": "n_hovercraft", "desc_ja": "柔らかいゴムスカートで空中に浮き水上も陸上も滑走する動力艇", "near_seed": "c_ship",
     "feats": _f(("human_made", "large_scale", "soft_flexible", "motorized_powered", "moves_people", "aquatic", "outdoor_urban", "in_air"),
                 ("living", "edible", "plant_origin", "animal_origin", "sweet_taste", "has_wheels", "on_rails", "has_wings_flies", "elongated_shape", "hard_rigid", "small_handheld", "natural_form", "weather_phenom", "falls_from_sky", "for_writing_info", "for_eating", "indoor_household", "liquid", "wooden_paper", "color_red", "color_green", "commercial_entity", "abstract_org"))},
    {"id": "n_platypus", "desc_ja": "くちばしがあり卵を産み水辺に棲む毒のある哺乳類", "near_seed": "c_spider",
     "feats": _f(("living", "animal_origin", "small_handheld", "four_legged", "aquatic", "wild_animal", "poisonous_hazard", "color_yellow_warm"),
                 _NEG_ANIMAL + ("large_scale", "has_wings_flies", "color_blue_white", "edible", "indoor_household", "outdoor_urban", "in_air", "weather_phenom", "natural_form", "liquid", "for_writing_info", "for_eating", "cold_cool", "color_red", "color_green", "body_part_assoc", "elongated_shape", "soft_flexible"))},
    {"id": "n_drone", "desc_ja": "プロペラで空を飛ぶ無人制御の小型電動ロボット", "near_seed": "c_airplane",
     "feats": _f(("human_made", "small_handheld", "metallic", "hard_rigid", "has_wings_flies", "motorized_powered", "electronic_digital", "in_air", "outdoor_urban"),
                 _NEG_VEHICLE + ("large_scale", "moves_people", "has_wheels", "on_rails", "aquatic", "wooden_paper", "for_writing_info", "for_eating", "indoor_household", "natural_form", "weather_phenom", "falls_from_sky", "liquid", "round_shape", "high_value_asset", "commercial_entity", "abstract_org"))},
    {"id": "n_aurora", "desc_ja": "極地の夜空に光る赤色の帯状の自然気象現象", "near_seed": "c_cloud",
     "feats": _f(("natural_form", "elongated_shape", "large_scale", "color_red", "in_air", "weather_phenom", "cold_cool", "shiny_lustrous"),
                 ("human_made", "living", "plant_origin", "animal_origin", "abstract_org", "aquatic", "falls_from_sky", "soft_flexible", "hard_rigid", "edible", "metallic", "liquid", "small_handheld", "outdoor_urban", "indoor_household", "for_eating", "for_writing_info", "moves_people", "motorized_powered", "electronic_digital", "wooden_paper", "round_shape", "color_green", "color_yellow_warm", "high_value_asset", "seasonal_autumn"))},
    {"id": "n_blender", "desc_ja": "食材を高速の刃で切り刻んで混ぜる電動調理家電", "near_seed": "c_knife",
     "feats": _f(("human_made", "small_handheld", "metallic", "hard_rigid", "motorized_powered", "electronic_digital", "cuts_slices", "for_eating", "indoor_household", "shiny_lustrous"),
                 _NEG_TOOL + ("elongated_shape", "wooden_paper", "for_writing_info", "paired_set", "large_scale", "outdoor_urban", "natural_form", "aquatic", "liquid", "weather_phenom", "in_air", "moves_people", "has_wheels", "on_rails", "round_shape", "high_value_asset"))},
    {"id": "n_truffle", "desc_ja": "森の地中で育ち強い芳香を持つ高価な食用キノコ", "near_seed": "c_lemon",
     "feats": _f(("plant_origin", "edible", "round_shape", "small_handheld", "hard_rigid", "sour_bitter_savory", "aromatic_fragrant", "grows_in_ground", "high_value_asset", "seasonal_autumn"),
                 _NEG_PLANT_FOOD + ("sweet_taste", "color_red", "color_yellow_warm", "color_green", "soft_flexible", "crisp_juicy", "grows_on_tree", "natural_form", "aquatic", "liquid", "weather_phenom", "in_air", "indoor_household", "for_writing_info", "for_eating", "outdoor_urban"))},
    {"id": "n_meteorite", "desc_ja": "空から降ってくる硬い天然の金属の塊", "near_seed": "c_mountain",
     "feats": _f(("natural_form", "small_handheld", "metallic", "hard_rigid", "falls_from_sky", "in_air", "warm_hot", "shiny_lustrous"),
                 ("human_made", "living", "plant_origin", "animal_origin", "edible", "liquid", "aquatic", "soft_flexible", "large_scale", "weather_phenom", "sweet_taste", "for_eating", "for_writing_info", "wooden_paper", "electronic_digital", "motorized_powered", "indoor_household", "outdoor_urban", "elongated_shape", "high_value_asset", "round_shape"))},
]

# Strictly disjoint synthetic unknown-word lexicons across splits (0% overlap!)
DEV_NOVEL_WORDS: tuple[str, ...] = tuple(f"デヴ語{i:02d}" for i in range(1, 25))
TEST_11C_NOVEL_WORDS: tuple[str, ...] = (
    "ポム", "ソルベ", "カルナ", "ルミア", "タロン", "ヴェガ", "ミロク", "クオリア",
    "パステ", "ロンド", "ゼフィ", "ノヴァ", "アルゴ", "フェイ", "リリス", "カノン",
    "トピカ", "メルク", "グリム", "ソラリ", "ユミル", "ネビュ", "オメガ", "シグマ",
)
TEST_11D_NOVEL_WORDS: tuple[str, ...] = (
    "コルネ", "ミラノ", "ヴァル", "セレス", "トリノ", "レガロ", "バルト", "ピリカ",
    "ザイル", "モーダ", "ラピス", "オルカ", "テトラ", "ヘリオ", "シエル", "ブラン",
)

assert set(DEV_NOVEL_WORDS).isdisjoint(TEST_11C_NOVEL_WORDS)
assert set(DEV_NOVEL_WORDS).isdisjoint(TEST_11D_NOVEL_WORDS)
assert set(TEST_11C_NOVEL_WORDS).isdisjoint(TEST_11D_NOVEL_WORDS)
