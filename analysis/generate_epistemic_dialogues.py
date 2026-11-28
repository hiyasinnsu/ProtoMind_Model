"""Generate 1,000 natural 5-8 turn epistemic + everyday Japanese conversations via DeepSeek-v4.1-flash.

Produces grounded training dialogues across 6 themes (unknown admission, contradiction & revision,
inherited inference, negation Q&A, zero-anaphora follow-ups, casual social chat) for Stage 4
integration without teaching label keywords or robotic phrasing.

Strict cost cap: CAP_USD = 0.45 saved to `runs/judge/epistemic_gen_usage.json`.
Output schema matches `data_jpn_llm_g3/corpus.jsonl` (`i, stage, source, doc, turn, speaker, role, text, theme`).
Splits deterministically into:
  - data_jpn_llm_g3/epistemic_train.jsonl (900 docs)
  - data_jpn_llm_g3/epistemic_heldout.jsonl (100 docs)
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

DATA = ROOT / "data_jpn_llm_g3"
USAGE_PATH = ROOT / "runs" / "judge" / "epistemic_gen_usage.json"
RAW_CACHE = ROOT / "runs" / "judge" / "epistemic_raw_docs.jsonl"
MODEL = "deepseek-v4.1-flash"
CAP_USD = 0.45

THEMES = [
    (
        "unknown_admission",
        "片方がまだ知らない事物や相手が教えていない事実を質問し、もう片方が知ったかぶりをせず「それはまだ知らない」「聞いたことがないな」「どんなものなの？」と自然に正直に答えて聞き返す会話。",
    ),
    (
        "contradiction_revision",
        "さっき話したことと反対の事実や訂正が後から出てきて、「あれ、さっきは〜って言っていなかった？」「ほんとう？じゃあ〜のほうだね」と一度確認してから自然に考えを改める会話。",
    ),
    (
        "inherited_inference",
        "「AはBの一種なんだよ。Bは〜なんだ」という話のあとで、「じゃあAも〜なのかな？」「うん、Bだからきっとそうだね」と自然に類推・理由づけする会話。",
    ),
    (
        "negation_qa",
        "「〜なの？」「ううん、〜じゃないよ／〜くないよ」「じゃあ〜なの？」のように、肯定と否定（ない・じゃない・ません等）を自然な日常口調でやり取りする質疑会話。",
    ),
    (
        "zero_anaphora_topic",
        "話題に出た対象の名前を2ターン目以降で省略しながら（「大きいの？」「どこに住んでるの？」「甘いよ」など）自然な流れで会話が続くやり取り。",
    ),
    (
        "casual_social",
        "あいさつ、天気、好きな食べ物、最近の出来事、遊びの誘いなど、知識テストではない普通の気さくな日本語の日常会話。",
    ),
]

TOPICS = [
    "りんご・みかん・いちご", "クジラ・イルカ・ペンギン", "カラス・スズメ・フクロウ", "犬・猫・うさぎ",
    "電車・バス・自転車", "雨・雪・雷・虹", "春・夏・秋・冬", "桜・ひまわり・もみじ",
    "ピアノ・ギター・太鼓", "カレー・ラーメン・おにぎり", "山・海・川・湖", "時計・傘・眼鏡",
    "図書館・公園・動物園", "月・星・太陽", "カブトムシ・ちょう・トンボ", "サッカー・水泳・散歩",
    "お茶・コーヒー・牛乳", "ノート・鉛筆・消しゴム", "トマト・きゅうり・にんじん", "富士山・京都・沖縄",
    "亀・金魚・かえる", "パン・ケーキ・プリン", "スマートフォン・カメラ・ラジオ", "風邪・睡眠・運動",
]

REGISTERS = [
    "親しい友達どうしの自然なタメ口（漢字とひらがなを普通に混ぜる）",
    "礼儀正しい丁寧語（です・ます調、自然な日本語表記）",
    "先生や年上の人と話す落ち着いた会話（カタカナ語や漢字を適度に混ぜる）",
    "家族どうしのくだけた日常会話",
]

SYSTEM_PROMPT = (
    "あなたは日本語の自然な日常会話コーパスを作成するライターです。"
    "指示された2つのテーマと話題について、それぞれ5〜8ターンの短い自然な日本語会話を生成してください。"
    "機械的なラベル語（UNKNOWN・確認待ち・受け入れ等）や記号（＊・＜笑い＞等）は絶対に使わないでください。"
    "出力は必ず純粋なJSON配列（要素数2）のみで、他の説明文を書かないでください:\n"
    '[{"turns": [{"speaker": "A", "text": "..."}, {"speaker": "B", "text": "..."}, ...]}, '
    '{"turns": [{"speaker": "A", "text": "..."}, ...]}]'
)


def _extract_json_array(raw: str) -> list[dict]:
    raw = raw.strip()
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def _valid_turns(turns: list) -> list[dict] | None:
    if not isinstance(turns, list) or not (4 <= len(turns) <= 10):
        return None
    cleaned = []
    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            return None
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 180 or "＊" in txt or "UNKNOWN" in txt:
            return None
        sp = "A" if idx % 2 == 0 else "B"
        if str(t.get("speaker", "")).strip() in ("A", "B"):
            sp = str(t["speaker"]).strip()
        cleaned.append({"speaker": sp, "text": txt})
    return cleaned if len(cleaned) >= 4 else None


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
        "temperature": 0.9,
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
            arr = _extract_json_array(content)
            return arr
        except Exception:
            with lock:
                usage["api_error"] += 1
            time.sleep(2 * (attempt + 1))
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    validate_caregiver_model(MODEL)
    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")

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
    print(f"Existing cached docs: {len(existing_docs)}, need: {needed}, used_cost: ${usage['list_cost_usd']:.4f}/{CAP_USD}", flush=True)

    if needed > 0 and usage["list_cost_usd"] < CAP_USD:
        n_batches = (needed + 1) // 2 + 15   # small buffer for malformed JSON retries
        tasks = []
        base_idx = len(existing_docs)
        for b in range(n_batches):
            t1 = THEMES[(base_idx + 2 * b) % len(THEMES)]
            t2 = THEMES[(base_idx + 2 * b + 1) % len(THEMES)]
            top1 = rng.choice(TOPICS)
            top2 = rng.choice(TOPICS)
            reg1 = rng.choice(REGISTERS)
            reg2 = rng.choice(REGISTERS)
            prompt = (
                f"会話1: テーマ={t1[0]}（{t1[1]}） / 話題={top1} / 口調={reg1}\n"
                f"会話2: テーマ={t2[0]}（{t2[1]}） / 話題={top2} / 口調={reg2}\n"
                "それぞれ自然な5〜8ターンで作ってください。"
            )
            tasks.append(((t1[0], t2[0]), prompt))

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
                                "doc": f"epistemic:{len(existing_docs):04d}",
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
    n_held = min(100, max(1, len(docs) // 10))
    held_set = set(idx_list[:n_held])

    train_docs = [docs[i] for i in range(len(docs)) if i not in held_set]
    held_docs = [docs[i] for i in range(len(docs)) if i in held_set]

    def _write_flat(path: Path, doc_list: list[dict]) -> int:
        row_i = 0
        with open(path, "w", encoding="utf-8") as f:
            for d in doc_list:
                for t_idx, tr in enumerate(d["turns"]):
                    rec = {
                        "i": row_i,
                        "stage": "adult",
                        "source": "epistemic_synth",
                        "doc": d["doc"],
                        "turn": t_idx,
                        "speaker": tr["speaker"],
                        "role": "大人",
                        "text": tr["text"],
                        "theme": d["theme"],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    row_i += 1
        return row_i

    tr_rows = _write_flat(DATA / "epistemic_train.jsonl", train_docs)
    ho_rows = _write_flat(DATA / "epistemic_heldout.jsonl", held_docs)
    print(f"DONE: train_docs={len(train_docs)} ({tr_rows} turns), heldout_docs={len(held_docs)} ({ho_rows} turns), cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
