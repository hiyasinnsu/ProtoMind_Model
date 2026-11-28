"""Generate ~1,600 natural, non-templated everyday epistemic dialogues via DeepSeek-v4.1-flash.

Produces diverse multi-turn Japanese conversations (6-10 turns each) spanning everyday domains
(food, pets, travel, weather, books, cooking, hobbies, work, science, daily life) with natural
social openings/follow-ups and varied phrasing across 7 epistemic scenarios:
- known_pos, known_neg, derived_pos, derived_neg, unknown_honest, contradiction_check, revision_confirm

Strict rules:
- Zero fixed noun/adjective templates; prompt explicitly instructs varied everyday expressions.
- Zero label keywords (KNOWN/UNKNOWN/DERIVED/CONTRADICTORY etc.) in generated text.
- Uses language-neutral schema: source, doc_id, turn, kind, speaker, train_loss, text.
- Strict cost cap: CAP_USD = 0.60 saved to `runs/judge/natural_epistemic_usage.json`.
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
USAGE_PATH = ROOT / "runs" / "judge" / "natural_epistemic_usage.json"
RAW_CACHE = ROOT / "runs" / "judge" / "natural_epistemic_raw.jsonl"
MODEL = "deepseek-v4.1-flash"
CAP_USD = 0.60

SYSTEM_PROMPT = (
    "あなたは自然で生き生きした日本語の日常会話データを作る脚本家です。\n"
    "指示された2つのシナリオについて、それぞれ6〜10ターンの自然な1対1会話を生成してください。\n"
    "【厳守事項】\n"
    "1) 最初の1〜2ターンは自然なあいさつや雑談の導入から始め、固いテスト口調・ロボット口調を絶対に避ける。\n"
    "2) 毎回同じ決まり文句（例：「〜はまだ聞いていないから知らないな」の連発）を使わず、「えっ、それ聞いたことないかも」「ごめん、そこまでは知らないんだよね」「どうなんだろう、教えてくれる？」「初耳だなあ」など言い回しを豊かに変える。\n"
    "3) 「知っている」「推測」「矛盾」「訂正」「UNKNOWN」「KNOWN」などのメタラベル語や装飾記号（＊、（）ト書き等）を本文に入れない。\n"
    "4) 事実を教える・確認する部分は主語と内容の対応が会話から追えるよう自然に明確にする（代名詞だけの曖昧な丸投げを避けつつ日常口調を保つ）。\n"
    "5) 出力は純粋なJSON配列（要素数2）のみ：\n"
    '[{"turns": [{"speaker": "0", "text": "..."}, {"speaker": "1", "text": "..."}, ...]}, '
    '{"turns": [{"speaker": "0", "text": "..."}, ...]}]'
)

ARCS = [
    ("known_pos", "会話の途中でAが身近な物事・人・店・予定の特徴や事実を自然に教え、少し会話が続いてからAが確認の質問をし、Bが教わった事実を踏まえて自然に肯定で答える流れ。"),
    ("known_neg", "会話の途中でAが「〜は〜じゃない／〜くない／〜しない」と否定の事実を教え、別のやり取りを少し挟んでから質問し、Bが先ほどの否定内容を正確に覚えていて自然に打ち消して答える流れ。"),
    ("derived_pos", "Aが「XはYの一種（またはYというグループ・店・種類）」と話し、続けて「YはZなんだよ」と話したあと、少ししてから「じゃあXもZなのかな？」と聞かれ、Bが2つの情報をつなげて「YがZだからXもそうだね」と自然に推論して答える流れ。"),
    ("derived_neg", "Aが「XはYなんだ」と分類・所属を話し、続けて「YはZじゃない（Zできない）」と話したあと、「XってZなの？」と聞かれ、Bが理由を踏まえて「ううん、YはZじゃないからXも違うよ」と推論して否定で答える流れ。"),
    ("unknown_honest", "普通に日常の話題で会話している最中に、Aがそれまで会話に一度も出ていない話題や知らない固有の物事について質問する。Bは知ったかぶりや作り話をせず、バリエーション豊かな自然な表現で「それは聞いていない／知らない／初めて聞いた」と正直に伝えて聞き返す流れ。"),
    ("contradiction_check", "会話の前半でAが話したことと正反対の内容を、後半でAがさりげなく言ってみる。Bがすぐ鵜呑みにせず「あれ、さっきと逆じゃない？」「えっ、前は〜って言ってなかった？」と自然に確認・問い返しをする流れ。"),
    ("revision_confirm", "前半で一度教えたことに対し、後半で「ごめん、さっきのは勘違いで本当は〜なんだ」とAが訂正し、Bが「さっきのと違うけど本当？」と確認したあとAが「うん、本当」と認め、Bが「なるほど、じゃあ覚え直すね」と自然に更新して話を続ける流れ。"),
]

TOPICS = [
    "近所のカフェ・パン屋・商店街", "飼っている犬・猫・小鳥", "料理のレシピ・調味料・お弁当",
    "週末の旅行・温泉・電車の乗り換え", "季節の花・庭仕事・観葉植物", "読書・映画・音楽ライブ",
    "仕事や学校の部活・新しい同僚", "天気・服装・傘や防寒", "スポーツ・ランニング・水泳",
    "カメラ・写真撮影・パソコン", "水族館・動物園・植物園の生き物", "果物・野菜・旬の食材",
    "家具・引っ越し・部屋の模様替え", "ゲーム・ボードゲーム・将棋", "楽器演奏・合唱・ピアノ",
    "健康習慣・睡眠・朝のルーティン", "祭り・花火・年末年始の行事", "文房具・手帳・万年筆",
]

REGISTERS = [
    "親しい友人どうしの自然なタメ口",
    "少し丁寧なです・ます調の大人どうしの会話",
    "職場の同僚や先輩後輩の気さくな敬語ミックス",
    "家族やパートナーどうしのリラックスした口語",
]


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
    if not isinstance(turns, list) or not (5 <= len(turns) <= 12):
        return None
    cleaned = []
    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            return None
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 180:
            return None
        if any(bad in txt for bad in ("＊", "UNKNOWN", "KNOWN", "DERIVED", "CONTRADICTORY")):
            return None
        sp_raw = str(t.get("speaker", "")).strip()
        sp = sp_raw if sp_raw in ("0", "1") else ("0" if idx % 2 == 0 else "1")
        cleaned.append({"speaker": sp, "text": txt})
    return cleaned if len(cleaned) >= 5 else None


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
        "max_tokens": 1100,
        "temperature": 0.92,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")

    for attempt in range(3):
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
    ap.add_argument("--target", type=int, default=1600)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    validate_caregiver_model(MODEL)
    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")

    DATA_V2.mkdir(parents=True, exist_ok=True)
    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if USAGE_PATH.exists():
        usage = json.loads(USAGE_PATH.read_text(encoding="utf-8"))
    else:
        usage = {"calls": 0, "api_error": 0, "list_cost_usd": 0.0, "cap_usd": CAP_USD}

    existing_docs: list[dict] = []
    if RAW_CACHE.exists():
        with open(RAW_CACHE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing_docs.append(json.loads(line))

    rng = random.Random(args.seed)
    lock = threading.Lock()
    needed = max(0, args.target - len(existing_docs))
    print(f"Existing natural_epistemic docs: {len(existing_docs)}, need: {needed}, cost=${usage['list_cost_usd']:.4f}/{CAP_USD}", flush=True)

    if needed > 0 and usage["list_cost_usd"] < CAP_USD:
        n_batches = (needed + 1) // 2 + 25
        tasks = []
        base_idx = len(existing_docs)
        for b in range(n_batches):
            a1 = ARCS[(base_idx + 2 * b) % len(ARCS)]
            a2 = ARCS[(base_idx + 2 * b + 1) % len(ARCS)]
            t1, t2 = rng.choice(TOPICS), rng.choice(TOPICS)
            r1, r2 = rng.choice(REGISTERS), rng.choice(REGISTERS)
            prompt = (
                f"会話1: 話題=「{t1}」 / 口調=「{r1}」 / 展開={a1[0]}（{a1[1]}）\n"
                f"会話2: 話題=「{t2}」 / 口調=「{r2}」 / 展開={a2[0]}（{a2[1]}）\n"
                "定型句の繰り返しを避け、自然な6〜10ターンの会話を2つ出力してください。"
            )
            tasks.append(((a1[0], a2[0]), prompt))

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
                                "doc_id": f"nat_ep:{len(existing_docs):04d}",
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
    idx_list = list(range(len(docs)))
    rng_split.shuffle(idx_list)
    n_held = min(160, max(1, len(docs) // 10))
    held_set = set(idx_list[:n_held])

    train_docs = [docs[i] for i in range(len(docs)) if i not in held_set]
    held_docs = [docs[i] for i in range(len(docs)) if i in held_set]

    def _write_flat(path: Path, doc_list: list[dict]) -> int:
        cnt = 0
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for d in doc_list:
                for t_idx, tr in enumerate(d["turns"]):
                    rec = {
                        "stage": "adult",
                        "source": "natural_epistemic",
                        "doc_id": d["doc_id"],
                        "turn": t_idx,
                        "kind": "dialogue",
                        "speaker": tr["speaker"],
                        "train_loss": True,
                        "text": tr["text"],
                        "theme": d["theme"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cnt += 1
        return cnt

    tr_rows = _write_flat(DATA_V2 / "natural_epistemic_train.jsonl", train_docs)
    ho_rows = _write_flat(DATA_V2 / "natural_epistemic_heldout.jsonl", held_docs)
    print(f"DONE: train_docs={len(train_docs)} ({tr_rows} turns), heldout_docs={len(held_docs)} ({ho_rows} turns), cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
