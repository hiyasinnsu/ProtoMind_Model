"""Generate ~5,000 natural, diverse everyday Japanese multi-turn dialogues via DeepSeek-v4.1-flash.

Targets clean question-responsive conversational flow without epistemic quizzes or templates:
- 50+ everyday life topics × 6 natural registers × 6 conversational dynamics.
- 8–12 turns per dialogue (2 dialogues per API call).
- Strict opening deduplication (<= 2 identical opening turns), length/cleanliness validation,
  zero meta-quizzes / stage directions, and disjoint doc_id train/heldout split (~4,800 / 200).
- Cost cap: CAP_USD = 2.20 saved to `runs/judge/natural_everyday_usage.json`.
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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402

DATA_V2 = ROOT / "data_jpn_v2"
USAGE_PATH = ROOT / "runs" / "judge" / "natural_everyday_usage.json"
RAW_CACHE = ROOT / "runs" / "judge" / "natural_everyday_raw.jsonl"
MODEL = "deepseek-v4.1-flash"
CAP_USD = 2.20

SYSTEM_PROMPT = (
    "あなたは自然な日本語の日常会話を書く脚本家です。\n"
    "指定された2つの条件について、それぞれ8〜12ターンの生き生きとした1対1の日常会話を2本作成してください。\n"
    "【厳守事項】\n"
    "1) 相手の直前の質問や話題を正面からしっかり受け止めて答えてから、自然に話を広げること（質問をはぐらかしたり無関係な話題へ唐突に飛ばない）。\n"
    "2) 毎回同じ挨拶や相槌ばかりにならぬよう、切り出し方・相槌・文の長さ（テンポの良い1文の返事と2文の返事の混ぜ方）に変化をつけること。\n"
    "3) 「さっきと言ったことが違う」「覚えているかテスト」「思い当たらない」「UNKNOWN」「KNOWN」などの記憶クイズや不自然なメタ発言、ト書き記号（＊・（）内説明など）は絶対に入れないこと。\n"
    "4) 出力は純粋なJSON配列（要素数2）のみ：\n"
    '[{"turns": [{"speaker": "0", "text": "..."}, {"speaker": "1", "text": "..."}, ...]}, '
    '{"turns": [{"speaker": "0", "text": "..."}, ...]}]'
)

TOPICS = [
    "近所のカフェ・喫茶店", "パン屋と焼き立てパン", "ラーメン・うどん・お蕎麦", "お弁当や自炊の工夫",
    "季節のフルーツや和菓子", "旬の野菜と夕飯の献立", "朝のコーヒー・紅茶・日本茶", "天気や気温と服装選び",
    "梅雨や雨の日の過ごし方", "紅葉や桜など季節の風景", "休日の散歩・公園めぐり", "飼っている犬・猫・小鳥",
    "水族館や動物園の生き物", "観葉植物やベランダ園芸", "最近観た映画やドラマ", "お気に入りの小説・漫画・本屋",
    "よく聴く音楽・ラジオ・ライブ", "ランニングや筋トレ・ヨガ", "水泳・サイクリング・ハイキング", "温泉旅行や日帰りドライブ",
    "電車の乗り換えや地元のお店", "商店街や週末のマルシェ", "部屋の模様替えや収納アイデア", "引っ越しやインテリア雑貨",
    "睡眠習慣や朝のルーティン", "仕事終わりのリラックス法", "写真撮影やスマホのカメラ", "ボードゲームやカードゲーム・将棋",
    "楽器の練習や好きな演奏", "手芸・工作・DIY", "文房具・手帳・お気に入りのペン", "地元の名物や実家の話",
    "夏祭り・花火大会・地域行事", "年末年始や季節のイベント", "友だちへのプレゼント選び", "図書館や静かなカフェでの作業",
    "家電やパソコンの便利機能", "スーパーやコンビニの新商品", "美術館・博物館めぐり", "お弁当箱や水筒など日用品",
    "休日の昼寝やのんびり時間", "得意料理や失敗した料理の思い出", "家族との何気ない会話", "職場の同僚や先輩後輩との雑談",
    "学生時代の部活や思い出", "最近始めた新しい趣味", "気になってる習い事", "夜空の星や夕焼けの景色",
    "体調管理やストレッチ", "好きなパンのお供や調味料", "駅前開発や新しいお店", "週末の予定と待ち合わせ",
]

REGISTERS = [
    "親しい友人どうしの自然なタメ口（くだけた話し言葉）",
    "丁寧すぎない落ち着いた大人どうしの会話（です・ます調）",
    "仲の良い職場の同僚・先輩後輩の気さくな敬語ミックス",
    "家族やパートナーどうしの肩の力が抜けた会話",
    "ご近所さん・顔見知りどうしの柔らかい敬語",
    "趣味仲間どうしの話が弾む自然な口語",
]

DYNAMICS = [
    "近況報告から自然に質問し合い、次の話題へつながる雑談",
    "一方がおすすめのお店や体験を話し、もう一方が具体的に質問して興味を示す流れ",
    "会話の後半で「今度一緒に行ってみよう」と日時や場所を自然に相談して決める流れ",
    "お互いの好みや普段の習慣を比べながら気さくに意見交換する流れ",
    "最近あったちょっとした出来事を語り、相手が共感やフォローの質問を返す流れ",
    "週末の過ごし方ややってみたいことについて、いくつか選択肢を挙げて相談する流れ",
]

BANNED_SNIPPETS = ("＊", "UNKNOWN", "KNOWN", "DERIVED", "CONTRADICTORY", "記憶テスト", "さっきの勘違い", "覚えてる？")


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
    if not isinstance(turns, list) or not (6 <= len(turns) <= 14):
        return None
    cleaned: list[dict] = []
    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            return None
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 200:
            return None
        if any(bad in txt for bad in BANNED_SNIPPETS):
            return None
        sp_raw = str(t.get("speaker", "")).strip()
        sp = sp_raw if sp_raw in ("0", "1") else ("0" if idx % 2 == 0 else "1")
        cleaned.append({"speaker": sp, "text": txt})
    return cleaned if len(cleaned) >= 6 else None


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
        "max_tokens": 1350,
        "temperature": 0.92,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")

    for attempt in range(5):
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
            with urllib.request.urlopen(req, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            with lock:
                usage["calls"] += 1
                if isinstance(cost, (int, float)):
                    usage["list_cost_usd"] += float(cost)
            content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", ""))
            return _extract_json_array(content)
        except Exception as exc:
            with lock:
                usage["api_error"] += 1
                if usage["api_error"] <= 5 or usage["api_error"] % 50 == 0:
                    print(f"  [warn] api_error={usage['api_error']} ({type(exc).__name__}: {exc})", flush=True)
            time.sleep(min(15.0, (1.5 ** attempt) + random.random()))
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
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
    opening_counts: Counter = Counter()
    if RAW_CACHE.exists():
        with open(RAW_CACHE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    existing_docs.append(d)
                    if d.get("turns"):
                        opening_counts[d["turns"][0]["text"].strip()] += 1

    rng = random.Random(args.seed)
    lock = threading.Lock()
    needed = max(0, args.target - len(existing_docs))
    print(f"Existing natural_everyday docs: {len(existing_docs)}, need: {needed}, cost=${usage['list_cost_usd']:.4f}/{CAP_USD}", flush=True)

    if needed > 0 and usage["list_cost_usd"] < CAP_USD:
        n_batches = (needed + 1) // 2 + 120
        tasks = []
        for _ in range(n_batches):
            t1, t2 = rng.choice(TOPICS), rng.choice(TOPICS)
            r1, r2 = rng.choice(REGISTERS), rng.choice(REGISTERS)
            d1, d2 = rng.choice(DYNAMICS), rng.choice(DYNAMICS)
            prompt = (
                f"会話1: 話題=「{t1}」 / 口調=「{r1}」 / 流れ=「{d1}」\n"
                f"会話2: 話題=「{t2}」 / 口調=「{r2}」 / 流れ=「{d2}」\n"
                "相手の質問や話にしっかり噛み合わせて答える、自然な8〜12ターンの日常会話を2本出力してください。"
            )
            tasks.append(prompt)

        t0 = time.time()
        with open(RAW_CACHE, "a", encoding="utf-8") as cache_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_call_deepseek, p, usage, lock) for p in tasks]
                for fut in as_completed(futs):
                    arr = fut.result()
                    if not arr:
                        continue
                    with lock:
                        for item in arr[:2]:
                            if len(existing_docs) >= args.target:
                                break
                            turns = _valid_turns(item.get("turns") if isinstance(item, dict) else None)
                            if turns is None:
                                continue
                            open_txt = turns[0]["text"].strip()
                            if opening_counts[open_txt] >= 2:
                                continue
                            opening_counts[open_txt] += 1
                            doc_obj = {
                                "doc_id": f"nat_day:{len(existing_docs):04d}",
                                "turns": turns,
                            }
                            existing_docs.append(doc_obj)
                            cache_f.write(json.dumps(doc_obj, ensure_ascii=False) + "\n")
                        cache_f.flush()
                        USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
                        if len(existing_docs) % 250 == 0 or len(existing_docs) >= args.target:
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
    n_held = min(200, max(1, len(docs) // 25))
    held_set = set(idx_list[:n_held])

    train_docs = [docs[i] for i in range(len(docs)) if i not in held_set]
    held_docs = [docs[i] for i in range(len(docs)) if i in held_set]
    assert not ({d["doc_id"] for d in train_docs} & {d["doc_id"] for d in held_docs})

    def _write_flat(path: Path, doc_list: list[dict]) -> int:
        cnt = 0
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for d in doc_list:
                for t_idx, tr in enumerate(d["turns"]):
                    rec = {
                        "stage": "adult",
                        "source": "natural_everyday",
                        "doc_id": d["doc_id"],
                        "turn": t_idx,
                        "kind": "dialogue",
                        "speaker": tr["speaker"],
                        "train_loss": True,
                        "text": tr["text"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cnt += 1
        return cnt

    tr_rows = _write_flat(DATA_V2 / "natural_everyday_train.jsonl", train_docs)
    ho_rows = _write_flat(DATA_V2 / "natural_everyday_heldout.jsonl", held_docs)
    print(f"DONE: train_docs={len(train_docs)} ({tr_rows} turns), heldout_docs={len(held_docs)} ({ho_rows} turns), cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
