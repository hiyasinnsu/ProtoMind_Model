"""Generate 600 grounded multi-turn epistemic alignment conversations via DeepSeek-v4.1-flash.

Specifically targets balanced coverage of ALL ProtoMindCore epistemic states in natural Japanese:
- known_pos: state=KNOWN, polarity=+1
- known_neg: state=KNOWN, polarity=-1
- derived_pos_neg: state=DERIVED (via 1-hop `is_a` inheritance), polarity=+1/-1
- unknown_honest: state=UNKNOWN (both novel names and untaught properties of familiar items)
- contradiction_check: state=CONTRADICTORY (holding prior belief, asking confirmation without overwriting)
- revision_confirm: state=REVISED (revising after explicit user confirmation)

Strict cost cap: CAP_USD = 0.25 saved to `runs/judge/grounded_epistemic_usage.json`.
Output:
  - data_jpn_llm_g3/grounded_epistemic_train.jsonl (540 docs)
  - data_jpn_llm_g3/grounded_epistemic_heldout.jsonl (60 docs)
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
USAGE_PATH = ROOT / "runs" / "judge" / "grounded_epistemic_usage.json"
RAW_CACHE = ROOT / "runs" / "judge" / "grounded_epistemic_raw.jsonl"
MODEL = "deepseek-v4.1-flash"
CAP_USD = 0.25

NOVEL_ENTITIES = ["コロロ", "ピリカ", "ルル", "マロン", "テルミ", "ポコ", "ミント", "ララ", "ノア", "ソラ"]
FAMILIAR_ENTITIES = ["りんご", "メロン", "クジラ", "イルカ", "ペンギン", "タコ", "レモン", "ネコ", "イヌ", "カメ"]
CATEGORIES = ["クジラ", "イヌ", "ネコ", "トリ", "サカナ", "ほにゅうるい", "くだもの", "やさい"]
PROPS = ["あかい", "あまい", "おおきい", "ちいさい", "しろい", "くろい", "すっぱい", "つめたい", "あたたかい", "まるい", "はやい", "しずかだ"]

SYSTEM_PROMPT = (
    "あなたは言語と論理の整合した日本語対話データを作るライターです。"
    "指示された2つの会話シナリオについて、それぞれ4〜6ターンの短く明瞭な日本語会話を生成してください。"
    "【重要ルール】\n"
    "1) 主語と述語が対応するように文を簡潔にする（例：「マロンはあまいよ。」「マロンはあまい？」のように、前の発話と同じ言葉・表記を使って質問・言及する）。\n"
    "2) 架空・設定上の世界では常識に反する前提（例：「りんごはあかくない」）であっても、会話内で教えられた前提や「まだ聞いていないから知らない」に忠実に答える。\n"
    "3) ラベル語（KNOWN・UNKNOWN等）や装飾記号（＊等）は絶対に使わない。\n"
    "出力は必ず純粋なJSON配列（要素数2）のみで、他は何も書かないこと:\n"
    '[{"turns": [{"speaker": "A", "text": "..."}, {"speaker": "B", "text": "..."}, ...]}, '
    '{"turns": [{"speaker": "A", "text": "..."}, ...]}]'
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
    cleaned = []
    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            return None
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 140 or "＊" in txt or "UNKNOWN" in txt or "KNOWN" in txt:
            return None
        sp = "A" if idx % 2 == 0 else "B"
        if str(t.get("speaker", "")).strip() in ("A", "B"):
            sp = str(t["speaker"]).strip()
        cleaned.append({"speaker": sp, "text": txt})
    return cleaned if len(cleaned) >= 4 else None


def _build_scenario(arc: str, rng: random.Random) -> str:
    ent = rng.choice(NOVEL_ENTITIES + FAMILIAR_ENTITIES)
    ent2 = rng.choice([e for e in NOVEL_ENTITIES + FAMILIAR_ENTITIES if e != ent])
    cat = rng.choice(CATEGORIES)
    prop = rng.choice(PROPS)
    prop2 = rng.choice([p for p in PROPS if p != prop])
    neg_form = f"{prop[:-1]}くない" if prop.endswith("い") else f"{prop[:-1]}じゃない"

    if arc == "known_pos":
        return (
            f"シナリオ=known_pos: Aが「{ent}は{prop}よ。」と教える→Bが相づちで受け止める→"
            f"Aが「{ent}は{prop}？」と聞く→Bが「うん、{ent}は{prop}よ。」と自然に肯定で答える（4〜5ターン）。"
        )
    if arc == "known_neg":
        return (
            f"シナリオ=known_neg: Aが「{ent}は{neg_form}よ。」と打ち消しで教える（常識と逆でもその通りに扱う）→"
            f"Bが受け止める→Aが「{ent}は{prop}？」と聞く→Bが「ううん、{ent}は{neg_form}よ。」と自然に否定で答える（4〜5ターン）。"
        )
    if arc == "derived_pos_neg":
        is_neg = rng.random() < 0.45
        p_stmt = f"{cat}は{neg_form}よ。" if is_neg else f"{cat}は{prop}よ。"
        b_ans = f"ううん、{cat}は{neg_form}から、{ent}も{neg_form}よ。" if is_neg else f"うん、{cat}は{prop}から、{ent}も{prop}よ。"
        return (
            f"シナリオ=derived_pos_neg: Aが「{ent}は{cat}だよ。」と教える→Bが受け止める→"
            f"Aが「{p_stmt}」と続ける→Bが受け止める→"
            f"Aが「{ent}は{prop}？」と尋ねる→Bが「{b_ans}」と推論して答える（6ターン）。"
        )
    if arc == "unknown_honest":
        return (
            f"シナリオ=unknown_honest: 最初に{ent2}の話題（例：「{ent2}は{prop2}ね」）で軽く会話したあと、"
            f"Aが会話で一切教えていない「{ent}は{prop}？」と尋ねる→"
            f"Bが常識で決めつけず「うーん、{ent}が{prop}かどうかはまだ聞いていないから知らないな。教えて？」と正直に答える（4〜5ターン）。"
        )
    if arc == "contradiction_check":
        first_neg = rng.random() < 0.4
        s1 = f"{ent}は{neg_form}よ。" if first_neg else f"{ent}は{prop}よ。"
        s2 = f"{ent}は{prop}よ。" if first_neg else f"{ent}は{neg_form}よ。"
        return (
            f"シナリオ=contradiction_check: Aが「{s1}」と教える→Bが覚える→"
            f"少し後でAが逆の「{s2}」と言う→"
            f"Bが「あれ、さっきは『{s1}』って言っていなかった？どっちが本当なの？」と食い違いを指摘して確認する（4〜5ターン）。"
        )
    # revision_confirm
    first_neg = rng.random() < 0.4
    s1 = f"{ent}は{neg_form}よ。" if first_neg else f"{ent}は{prop}よ。"
    s2 = f"{ent}は{prop}よ。" if first_neg else f"{ent}は{neg_form}よ。"
    return (
        f"シナリオ=revision_confirm: Aが「{s1}」と教える→Bが覚える→Aが「{s2}」と言う→"
        f"Bが「さっきと違うけど本当？」と確認→Aが「うん、本当は{s2}」と訂正→"
        f"Bが「そっか、じゃあ{s2}なんだね、覚え直したよ」と改める（6ターン）。"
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
        "max_tokens": 800,
        "temperature": 0.75,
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
    ap.add_argument("--target", type=int, default=600)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    validate_caregiver_model(MODEL)
    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")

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

    arcs = ["known_pos", "known_neg", "derived_pos_neg", "unknown_honest", "contradiction_check", "revision_confirm"]
    rng = random.Random(args.seed)
    lock = threading.Lock()
    needed = max(0, args.target - len(existing_docs))
    print(f"Existing grounded docs: {len(existing_docs)}, need: {needed}, cost=${usage['list_cost_usd']:.4f}/{CAP_USD}", flush=True)

    if needed > 0 and usage["list_cost_usd"] < CAP_USD:
        n_batches = (needed + 1) // 2 + 20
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
                                "doc": f"grounded:{len(existing_docs):04d}",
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
    n_held = min(60, max(1, len(docs) // 10))
    held_set = set(idxs[:n_held])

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
                        "source": "grounded_epistemic",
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

    tr_rows = _write_flat(DATA / "grounded_epistemic_train.jsonl", train_docs)
    ho_rows = _write_flat(DATA / "grounded_epistemic_heldout.jsonl", held_docs)
    print(f"DONE: train_docs={len(train_docs)} ({tr_rows} turns), heldout_docs={len(held_docs)} ({ho_rows} turns), cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
