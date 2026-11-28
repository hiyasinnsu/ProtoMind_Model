"""Generate 1,200 open-vocabulary diverse epistemic dialogues via DeepSeek-v4.1-flash.

Replaces closed-world `grounded_epistemic` (20 nouns x 12 adjectives) with 200+ entities,
40+ categories, and 80+ predicates across 6 balanced epistemic arcs, specifically including
`unknown_honest_after_known` so the model learns to answer UNKNOWN honestly even when prior
turns contain unrelated facts in LongTermMemory.

Strict cost cap: CAP_USD = 0.60 saved to `runs/judge/diverse_epistemic_usage.json`.
Output (neutral schema: source, doc_id, turn, kind, speaker, train_loss, text):
  - data_jpn_v2/diverse_epistemic_train.jsonl (1,080 docs)
  - data_jpn_v2/diverse_epistemic_heldout.jsonl (120 docs)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402

DATA_V2 = ROOT / "data_jpn_v2"
USAGE_PATH = ROOT / "runs" / "judge" / "diverse_epistemic_usage.json"
RAW_CACHE = ROOT / "runs" / "judge" / "diverse_epistemic_raw.jsonl"
MODEL = "deepseek-v4.1-flash"
CAP_USD = 0.60

# Zero overlap with legacy closed-world entity names (コロロ/ピリカ/ルル/マロン/テルミ/ポコ/ミント/ララ/ノア/ソラ)
ENTITIES = [
    # 生き物・動物 (40)
    "カワウソ", "レッサーパンダ", "アルパカ", "カピバラ", "フラミンゴ", "フクロウ", "カワセミ", "ハリネズミ",
    "モモンガ", "アザラシ", "オットセイ", "ジュゴン", "シャチ", "エイ", "マンボウ", "クラゲ",
    "ヤドカリ", "カメレオン", "イグアナ", "サンショウウオ", "ホタル", "トンボ", "テントウムシ", "ミツバチ",
    "シマウマ", "キリン", "カバ", "サイ", "コアラ", "カンガルー", "ウォンバット", "ハシビロコウ",
    "ライチョウ", "ツバメ", "メジロ", "リス", "タヌキ", "キツネ", "ヤマアラシ", "ミーアキャット",
    # 果物・野菜・食べ物 (45)
    "イチジク", "ザクロ", "びわ", "あんず", "すもも", "ゆず", "すだち", "ライム",
    "パパイヤ", "マンゴー", "キウイ", "ブルーベリー", "ラズベリー", "さくらんぼ", "かき", "くり",
    "アボカド", "アスパラガス", "ブロッコリー", "カリフラワー", "オクラ", "みょうが", "れんこん", "ごぼう",
    "かぼちゃ", "さつまいも", "里芋", "ズッキーニ", "パプリカ", "セロリ", "ほうれん草", "チンゲンサイ",
    "クロワッサン", "ベーグル", "スコーン", "カヌレ", "マドレーヌ", "わらび餅", "ようかん", "せんべい",
    "ほうじ茶", "ジャスミン茶", "麦茶", "ココア", "エスプレッソ",
    # 植物・花・木 (25)
    "あじさい", "ひまわり", "コスモス", "すいれん", "つつじ", "つばき", "さざんか", "きんもくせい",
    "すずらん", "ラベンダー", "ローズマリー", "バジル", "たんぽぽ", "すみれ", "あやめ", "かきつばた",
    "もみじ", "いちょう", "けやき", "くすのき", "竹", "シダ", "こけ", "サボテン", "オリーブ",
    # 道具・日用品・楽器・乗り物・場所・自然 (50)
    "万年筆", "ガラスペン", "コンパス", "ルーペ", "砂時計", "日時計", "風鈴", "土鍋",
    "急須", "鉄瓶", "せいろ", "すり鉢", "めん棒", "計量カップ", "魔法瓶", "ランプ",
    "ランタン", "懐中電灯", "双眼鏡", "望遠鏡", "チェロ", "ビオラ", "クラリネット", "オーボエ",
    "フルート", "マリンバ", "ハープ", "アコーディオン", "ウクレレ", "カホン", "ヨット", "カヌー",
    "ロープウェイ", "路面電車", "フェリー", "灯台", "天文台", "温室", "石橋", "水車",
    "珊瑚礁", "干潟", "湿原", "鍾乳洞", "氷河", "間欠泉", "流氷", "オーロラ", "流星", "彗星",
    # 架空・未知の固有名詞・事象 (45 — no overlap with コロロ/ピリカ/ルル/マロン/テルミ/ポコ/ミント/ララ/ノア/ソラ)
    "カトレ", "シルフ", "ベリル", "セレス", "オルカ", "ネブラ", "レグル", "タリス",
    "アウラ", "イリス", "クオーツ", "サフィア", "トパー", "オパール", "ガーネ", "ペリド",
    "メルク", "ヴァル", "フェリ", "ゼフィ", "ノヴァ", "リオネ", "リベル", "シエル",
    "フロラ", "パルム", "ソレイ", "ルナリ", "テトラ", "ヘリオ", "アクア", "クレア",
    "ミュウ", "アルト", "カルマ", "シオン", "ミレイ", "セリナ", "ロゼ", "アネモ",
    "ユリカ", "ハルカ", "サクラ", "フウガ", "ホノカ",
]

CATEGORIES = [
    "ほにゅうるい", "鳥類", "さかな", "両生類", "こんちゅう", "甲殻類",
    "くだもの", "やさい", "かんきつ類", "根菜", "ハーブ", "発酵食品", "和菓子", "焼き菓子", "お茶",
    "山野草", "常緑樹", "落葉樹", "多肉植物", "楽器", "木管楽器", "弦楽器", "打楽器",
    "文房具", "調理器具", "茶器", "船", "公共交通", "天体", "気象現象", "地形", "鉱物",
    "夜行性の動物", "水辺の生き物", "高山植物", "熱帯の果実",
    "ベスタ類", "アウラ族", "セレス種", "リオネ系",
]

# 84 (positive, negative) predicate pairs across colors, tastes, temps, properties, materials, abilities
PREDICATES = [
    ("あかい", "あかくない"), ("あおい", "あおくない"), ("きいろい", "きいろくない"), ("みどりだ", "みどりじゃない"),
    ("しろい", "しろくない"), ("くろい", "くろくない"), ("むらさきだ", "むらさきじゃない"), ("ピンクだ", "ピンクじゃない"),
    ("透明だ", "透明じゃない"), ("光沢がある", "光沢がない"), ("縞模様がある", "縞模様がない"), ("斑点がある", "斑点がない"),
    ("あまい", "あまくない"), ("すっぱい", "すっぱくない"), ("にがい", "にがくない"), ("からい", "からくない"),
    ("しょっぱい", "しょっぱくない"), ("渋い", "渋くない"), ("まろやかだ", "まろやかじゃない"), ("香ばしい", "香ばしくない"),
    ("あたたかい", "あたたかくない"), ("つめたい", "つめたくない"), ("すずしい", "すずしくない"), ("ぬるい", "ぬるくない"),
    ("おおきい", "おおきくない"), ("ちいさい", "ちいさくない"), ("おもい", "おもくない"), ("かるい", "かるくない"),
    ("ながい", "ながくない"), ("みじかい", "みじかくない"), ("ぶあつい", "ぶあつくない"), ("うすい", "うすくない"),
    ("かたい", "かたくない"), ("やわらかい", "やわらかくない"), ("もちもちだ", "もちもちじゃない"), ("しゃきしゃきだ", "しゃきしゃきじゃない"),
    ("みずみずしい", "みずみずしくない"), ("ねばねばだ", "ねばねばじゃない"), ("さらさらだ", "さらさらじゃない"), ("ざらざらだ", "ざらざらじゃない"),
    ("はやい", "はやくない"), ("おそい", "おそくない"), ("たかい", "たかくない"), ("ひくい", "ひくくない"),
    ("あかるい", "あかるくない"), ("くらい", "くらくない"), ("しずかだ", "しずかじゃない"), ("にぎやかだ", "にぎやかじゃない"),
    ("丈夫だ", "丈夫じゃない"), ("もろい", "もろくない"), ("しなやかだ", "しなやかじゃない"), ("弾力がある", "弾力がない"),
    ("とぶ", "とばない"), ("およぐ", "およがない"), ("もぐる", "もぐらない"), ("走る", "走らない"),
    ("光る", "光らない"), ("浮かぶ", "浮かばない"), ("沈む", "沈まない"), ("鳴く", "鳴かない"),
    ("育つ", "育たない"), ("枯れる", "枯れない"), ("溶ける", "溶けない"), ("凍る", "凍らない"),
    ("木製だ", "木製じゃない"), ("金属製だ", "金属製じゃない"), ("ガラス製だ", "ガラス製じゃない"), ("陶器だ", "陶器じゃない"),
    ("夜行性だ", "夜行性じゃない"), ("群れで暮らす", "群れで暮らさない"), ("海に住んでいる", "海に住んでいない"), ("森に住んでいる", "森に住んでいない"),
    ("冬眠する", "冬眠しない"), ("渡りをする", "渡りをしない"), ("花を咲かせる", "花を咲かせない"), ("実をつける", "実をつけない"),
    ("香りがある", "香りがない"), ("トゲがある", "トゲがない"), ("殻がある", "殻がない"), ("翼がある", "翼がない"),
    ("食べられる", "食べられない"), ("持ち運べる", "持ち運べない"), ("折りたためる", "折りたためない"), ("電気を使う", "電気を使わない"),
]

# Clean single-clause adjective/nominal pairs (zero internal connectors like `が`/`で`/`を`)
CLEAN_SINGLE_PREDICATES = [
    p for p in PREDICATES
    if (p[0].endswith("い") or p[0].endswith("だ"))
    and not any(ch in p[0] for ch in ("が", "で", "を", "に", "の"))
]

SYSTEM_PROMPT = (
    "あなたは日本語の論理的かつ自然な日常会話データを作成する作家です。\n"
    "指示された2つの会話シナリオについて、それぞれ4〜6ターンの明瞭で自然な1対1の日本語会話を2本作成してください。\n"
    "【厳守事項】\n"
    "1) 質問や確認に直結する主語（生き物・食べ物・道具・架空名）と述語は、省略せず表記を揃えて自然に使うこと。\n"
    "   （例：「カワウソは夜行性だよ。」→「カワウソは夜行性？」→「うん、カワウソは夜行性だよ。」）\n"
    "2) 架空の法則や常識外の前提（例：「りんごはあかくない」）でも、会話内で教えた事実・推論・未聴取に100%忠実に答えること。\n"
    "3) 「UNKNOWN」「KNOWN」「DERIVED」「CONTRADICTORY」などのラベル語や「＊」等の装飾記号は一切入れない。\n"
    "4) 出力は純粋なJSON配列（要素数2）のみ：\n"
    '[{"turns": [{"speaker": "0", "text": "..."}, {"speaker": "1", "text": "..."}, ...]}, '
    '{"turns": [{"speaker": "0", "text": "..."}, ...]}]'
)


def _extract_json_array(raw: str) -> list[dict]:
    m = re.search(r"\[.*\]", raw.strip(), flags=re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def _valid_turns(turns: list) -> list[dict] | None:
    if not isinstance(turns, list) or not (4 <= len(turns) <= 8):
        return None
    cleaned: list[dict] = []
    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            return None
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 150:
            return None
        if any(bad in txt for bad in ("＊", "UNKNOWN", "KNOWN", "DERIVED", "CONTRADICTORY")):
            return None
        sp_raw = str(t.get("speaker", "")).strip()
        sp = "0" if sp_raw in ("0", "A") else ("1" if sp_raw in ("1", "B") else ("0" if idx % 2 == 0 else "1"))
        cleaned.append({"speaker": sp, "text": txt})
    return cleaned if len(cleaned) >= 4 else None


def _build_scenario(arc: str, rng: random.Random) -> str:
    ent = rng.choice(ENTITIES)
    ent2 = rng.choice([e for e in ENTITIES if e != ent])
    cat = rng.choice(CATEGORIES)
    pred_pool = CLEAN_SINGLE_PREDICATES if arc in ("derived_pos_neg", "contradiction_check", "revision_confirm") and CLEAN_SINGLE_PREDICATES else PREDICATES
    pos, neg = rng.choice(pred_pool)
    pos2, neg2 = rng.choice([p for p in pred_pool if p[0] != pos])

    def _q(p: str) -> str:
        return p[:-1] if p.endswith("だ") else p

    if arc == "known_pos":
        return (
            f"シナリオ=known_pos: speaker0が「{ent}は{pos}よ。」と特徴を教える→speaker1が短く受け止める→"
            f"speaker0が「{ent}は{_q(pos)}？」と聞く→speaker1が「うん、{ent}は{pos}よ。」と主語と特徴を含めて自然に肯定で答える（4〜5ターン）。"
        )
    if arc == "known_neg":
        return (
            f"シナリオ=known_neg: speaker0が「{ent}は{neg}よ。」と否定で教える（常識と逆でもそのまま覚える）→"
            f"speaker1が受け止める→speaker0が「{ent}は{_q(pos)}？」と聞く→speaker1が「ううん、{ent}は{neg}よ。」と主語を含めて自然に否定で答える（4〜5ターン）。"
        )
    if arc == "derived_pos_neg":
        is_neg = rng.random() < 0.45
        p_stmt = f"{cat}は{neg}よ。" if is_neg else f"{cat}は{pos}よ。"
        b_ans = f"ううん、{cat}は{neg}から、{ent}も{neg}よ。" if is_neg else f"うん、{cat}は{pos}から、{ent}も{pos}よ。"
        return (
            f"シナリオ=derived_pos_neg: speaker0が「{ent}は{cat}だよ。」と分類を教える→speaker1が受け止める→"
            f"speaker0が「{p_stmt}」と分類の性質を教える→speaker1が受け止める→"
            f"speaker0が「{ent}は{_q(pos)}？」と質問→speaker1が「{b_ans}」と推論して答える（6ターン）。"
        )
    if arc == "unknown_honest_after_known":
        ans_a = f"ううん、{ent2}は{neg2}よ。" if rng.random() < 0.35 else f"うん、{ent2}は{pos2}よ。"
        stmt_a = f"{ent2}は{neg2}よ。" if ans_a.startswith("ううん") else f"{ent2}は{pos2}よ。"
        unk_phrasings = [
            f"うーん、{ent}が{_q(pos)}かどうかはまだ聞いていないからわからないな。教えてくれる？",
            f"さあ、どうなんだろう。{ent}が{_q(pos)}かは初めて聞いたから知らないんだよね。",
            f"ごめん、{ent}についてはまだ聞いていないからわからないよ。",
        ]
        ex_u = rng.choice(unk_phrasings)
        return (
            f"シナリオ=unknown_honest_after_known: まず別の話題としてspeaker0が「{stmt_a}」と教え、speaker1が覚え、"
            f"speaker0「{ent2}は{_q(pos2)}？」→speaker1「{ans_a}」と答えたあとで、"
            f"speaker0が会話で一度も出ていない別のものについて「{ent}は{_q(pos)}？」と質問する→"
            f"speaker1が前の{ent2}の話と絶対に混ぜず、主語を{ent}のまま「{ex_u}」のように正直にわからないと答える（6ターン）。"
        )
    if arc == "contradiction_check":
        first_neg = rng.random() < 0.4
        s1_body = f"{ent}は{neg}" if first_neg else f"{ent}は{pos}"
        s2_body = f"{ent}は{pos}" if first_neg else f"{ent}は{neg}"
        return (
            f"シナリオ=contradiction_check: speaker0が「{s1_body}よ。」と教える→speaker1が覚える→"
            f"少し後でspeaker0が正反対の「{s2_body}よ。」と言う→"
            f"speaker1が「あれ、さっきは{s1_body}って言っていなかった？どっちが本当なの？」と食い違いを確認する（4〜5ターン）。"
        )
    # revision_confirm
    first_neg = rng.random() < 0.4
    s1_body = f"{ent}は{neg}" if first_neg else f"{ent}は{pos}"
    s2_body = f"{ent}は{pos}" if first_neg else f"{ent}は{neg}"
    return (
        f"シナリオ=revision_confirm: speaker0が「{s1_body}よ。」と教える→speaker1が覚える→speaker0が「{s2_body}よ。」と言う→"
        f"speaker1が「さっきと違うけど本当？」と確認→speaker0が「うん、本当は{s2_body}よ。」と訂正→"
        f"speaker1が「そっか、じゃあ{_q(s2_body)}なんだね、覚え直したよ」と更新して答える（6ターン）。"
    )


def _call_deepseek(prompt: str, usage: dict, lock: threading.Lock) -> list[dict]:
    with lock:
        if usage["list_cost_usd"] >= CAP_USD:
            return []
    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 900,
        "temperature": 0.80,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")
    for attempt in range(4):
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
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            with lock:
                usage["calls"] += 1
                if isinstance(cost, (int, float)):
                    usage["list_cost_usd"] += float(cost)
            content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", ""))
            return _extract_json_array(content)
        except Exception:
            with lock:
                usage["api_error"] += 1
            time.sleep(2 * (attempt + 1))
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--arcs", default="", help="Optional comma-separated subset of arcs for top-up")
    args = ap.parse_args()

    validate_caregiver_model(MODEL)
    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")

    DATA_V2.mkdir(parents=True, exist_ok=True)
    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    usage = json.loads(USAGE_PATH.read_text(encoding="utf-8")) if USAGE_PATH.exists() else {
        "calls": 0, "api_error": 0, "list_cost_usd": 0.0, "cap_usd": CAP_USD
    }
    existing_docs: list[dict] = []
    if RAW_CACHE.exists():
        with open(RAW_CACHE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing_docs.append(json.loads(line))

    all_arcs = [
        "known_pos",
        "known_neg",
        "derived_pos_neg",
        "unknown_honest_after_known",
        "contradiction_check",
        "revision_confirm",
    ]
    arcs = [a.strip() for a in args.arcs.split(",") if a.strip() in all_arcs] if args.arcs else all_arcs
    rng = random.Random(args.seed + len(existing_docs))
    lock = threading.Lock()
    needed = max(0, args.target - len(existing_docs))
    print(f"Existing diverse_epistemic docs: {len(existing_docs)}, need: {needed}, arcs={arcs}, cost=${usage['list_cost_usd']:.4f}/{CAP_USD}", flush=True)

    if needed > 0 and usage["list_cost_usd"] < CAP_USD:
        n_batches = int(needed * 0.85) + 60
        tasks = []
        base = len(existing_docs)
        for b in range(n_batches):
            a1 = arcs[(base + 2 * b) % len(arcs)]
            a2 = arcs[(base + 2 * b + 1) % len(arcs)]
            p1 = _build_scenario(a1, rng)
            p2 = _build_scenario(a2, rng)
            prompt = f"会話1:\n{p1}\n\n会話2:\n{p2}\nそれぞれ自然な日本語で4〜6ターンで作ってください。"
            tasks.append(((a1, a2), prompt))

        t0 = time.time()
        with open(RAW_CACHE, "a", encoding="utf-8") as cache_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(_call_deepseek, p, usage, lock): meta for meta, p in tasks}
                for fut in as_completed(futs):
                    meta = futs[fut]
                    arr = fut.result()
                    if not arr:
                        continue
                    with lock:
                        for item_idx, item in enumerate(arr[:2]):
                            if len(existing_docs) >= args.target:
                                break
                            turns = _valid_turns(item.get("turns") if isinstance(item, dict) else None)
                            if turns is None:
                                continue
                            doc_obj = {
                                "doc_id": f"div_ep:{len(existing_docs):04d}",
                                "theme": meta[item_idx % len(meta)],
                                "turns": turns,
                            }
                            existing_docs.append(doc_obj)
                            cache_f.write(json.dumps(doc_obj, ensure_ascii=False) + "\n")
                        cache_f.flush()
                        USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
                        if len(existing_docs) % 100 == 0 or len(existing_docs) >= args.target:
                            print(f"  docs={len(existing_docs)}/{args.target} cost=${usage['list_cost_usd']:.4f} {time.time() - t0:.1f}s", flush=True)
                        if len(existing_docs) >= args.target or usage["list_cost_usd"] >= CAP_USD:
                            for pending in futs:
                                pending.cancel()
                            break

    USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
    docs = existing_docs[:args.target]
    rng_split = random.Random(args.seed)
    idxs = list(range(len(docs)))
    rng_split.shuffle(idxs)
    n_held = min(120, max(1, len(docs) // 10))
    held_set = set(idxs[:n_held])

    train_docs = [docs[i] for i in range(len(docs)) if i not in held_set]
    held_docs = [docs[i] for i in range(len(docs)) if i in held_set]

    def _write_flat(path: Path, doc_list: list[dict]) -> int:
        row_i = 0
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for d in doc_list:
                for t_idx, tr in enumerate(d["turns"]):
                    rec = {
                        "stage": "adult",
                        "source": "diverse_epistemic",
                        "doc_id": d["doc_id"],
                        "turn": t_idx,
                        "kind": "dialogue",
                        "speaker": tr["speaker"],
                        "train_loss": True,
                        "text": tr["text"],
                        "theme": d["theme"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    row_i += 1
        return row_i

    tr_rows = _write_flat(DATA_V2 / "diverse_epistemic_train.jsonl", train_docs)
    ho_rows = _write_flat(DATA_V2 / "diverse_epistemic_heldout.jsonl", held_docs)
    print(f"DONE: train_docs={len(train_docs)} ({tr_rows} turns), heldout_docs={len(held_docs)} ({ho_rows} turns), cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
