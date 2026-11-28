"""Generate ~6,000 pure sustained-topic, zero-cliché Japanese everyday dialogues via DeepSeek-v4.1-flash.

Targets the exact conversational nuances needed for >=80% natural coherence:
- Direct stance-consistent answers to preferences / A-or-B / 'other than X' questions.
- Concrete 'how / why / what kind' elaboration across 8–12 turns on the same topic.
- Programmatic rejection of weekend meetup / station clichés ('土曜', '駅前', '改札', '待ち合わせ', '楽しみにして').
- Disjoint doc_id split (5,750 train / 250 heldout) in language-neutral schema.
- Cost cap: CAP_USD = 2.60 saved to `runs/judge/natural_topic_chat_usage.json`.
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
USAGE_PATH = ROOT / "runs" / "judge" / "natural_topic_chat_usage.json"
RAW_CACHE = ROOT / "runs" / "judge" / "natural_topic_chat_raw.jsonl"
MODEL = "deepseek-v4.1-flash"
CAP_USD = 2.60

SYSTEM_PROMPT = (
    "あなたは自然な日本語の日常会話を書く熟練の脚本家です。\n"
    "指定された2つの条件について、それぞれ8〜12ターンの生き生きとした1対1の雑談を2本作成してください。\n"
    "【厳守事項】\n"
    "1) 相手の直前の質問（特に「〜以外」「どっち派」「どうやって」「どんな味・内容」）を正確に受け止め、矛盾なく正面から答えた上で自然に話を広げること。\n"
    "2) 「今度一緒に行こう」「土曜」「駅前」「改札」「待ち合わせ」「十時」「10時」「楽しみにして」といった予定調整・別れの定型パターンを**一切使わない**こと。最後まで純粋にその話題そのものを掘り下げて終えること。\n"
    "3) 毎回同じ挨拶や相槌ばかりにせず、短い1文のテンポ良い応答と少し詳しい2文の応答を自然に混ぜること。\n"
    "4) 記憶クイズ・不自然な訂正ごっこ（「さっきの勘違い」「思い当たらない」「UNKNOWN」「KNOWN」等）やト書き記号（＊・（）内説明など）は絶対に入れないこと。\n"
    "5) 出力は純粋なJSON配列（要素数2）のみ：\n"
    '[{"turns": [{"speaker": "0", "text": "..."}, {"speaker": "1", "text": "..."}, ...]}, '
    '{"turns": [{"speaker": "0", "text": "..."}, ...]}]'
)

TOPICS = [
    "家庭料理の工夫と隠し味", "お気に入りの焼き菓子やパン", "麺類（うどん・蕎麦・パスタ）の好み", "お弁当のおかずと冷凍活用",
    "旬の果物や珍しい野菜", "季節のスープや煮込み料理", "家で淹れるコーヒー・紅茶・日本茶", "朝晩の気温差と服装の工夫",
    "雨の日の過ごし方と雨具", "春の花・桜・新緑の記憶", "夏の風物詩・夕立・涼み方", "秋の紅葉・銀杏・読書時間",
    "冬の防寒・鍋料理・湯たんぽ", "飼っている犬・猫・鳥の癖", "動物園や水族館で見た生き物", "ベランダ園芸や観葉植物の手入れ",
    "最近観た映画（邦画・洋画・アニメ）の感想", "短編小説と長編小説の読み分け", "漫画やエッセイ・ノンフィクション", "音楽ライブ・ラジオ・通勤中の曲",
    "ランニング・水泳・ストレッチのコツ", "山歩きや公園散歩の景色", "印象に残っている旅先の風景や食べ物", "温泉や銭湯・サウナのリラックス感",
    "部屋の片付けや収納の便利グッズ", "文房具・手帳・万年筆やノート", "クラフトパンチ・折り紙・手芸や工作", "写真撮影やスマホカメラの構図",
    "ボードゲームやカードゲーム・将棋の面白さ", "楽器の練習（ピアノ・ギター等）", "地元の郷土料理や子どもの頃の思い出", "スーパーや商店街の気になる食材",
    "睡眠リズムと朝の目覚め方", "夜更かし対策や寝る前の習慣", "家電やパソコン・便利ツールの小技", "美術館・博物館・プラネタリウム",
    "図書館での過ごし方と本選び", "喫茶店の雰囲気とメニュー選び", "友人・同僚との仕事終わりの雑談", "学生時代の部活や放課後の思い出",
    "最近始めた小さな習慣や習い事", "街の小さな商店（花屋・古本屋・パン屋）", "夕焼けや星空・季節の風の匂い", "贈り物選びで工夫したこと",
    "失敗した料理から学んだこと", "水筒やマグカップ・普段使いの道具", "休日の昼寝とスローな過ごし方", "地域の季節行事や屋台の思い出",
    "お茶請けの和菓子（羊羹・大福・煎餅）", "柑橘類（レモン・ゆず・みかん）の楽しみ方", "野菜の下ごしらえと保存方法", "電車の車窓から眺める景色",
    "近所の公園で見かける野鳥や虫", "体調管理と季節の変わり目の養生", "休日にじっくり作りたい手間暇料理", "雨上がりの散歩道の空気",
    "古い映画館やミニシアターの良さ", "懐かしいおやつや駄菓子の思い出", "朝のニュースや天気予報の見方", "お気に入りの靴やカバンの手入れ",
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
    "「〜以外だと何が好き？」「AとBどっち派？」のような選択・条件付きの質問に一貫性を保って直接答え、理由を掘り下げる流れ",
    "料理の手順・本の内容・道具の使い方など具体的な「どうやって・どんな感じ」を尋ね合い、実用的な感想を交わす流れ",
    "予定調整や待ち合わせの話に一切逃げず、同じテーマの細部（味・雰囲気・過去の体験・別の種類）を最後まで8〜10ターン深掘りして自然に締めくくる流れ",
    "お互いの好みや習慣の違いを比較しながら「なるほど、そういう選び方もあるね」と相手の言葉を受けて広げ合う流れ",
    "最近あったちょっとした出来事や発見を語り、相手が的確な相槌と関連質問を返して話を発展させる流れ",
    "普段の小さな工夫や失敗談を共有し、相手が共感しつつ自分のやり方を紹介し合う流れ",
]

BANNED_SUBSTRINGS = (
    "土曜", "駅前", "改札", "待ち合わせ", "楽しみにして",
    "＊", "UNKNOWN", "KNOWN", "DERIVED", "CONTRADICTORY",
    "記憶テスト", "さっきの勘違い", "覚えてる？",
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
    if not isinstance(turns, list) or not (6 <= len(turns) <= 14):
        return None
    cleaned: list[dict] = []
    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            return None
        txt = str(t.get("text", "")).strip()
        if not txt or len(txt) > 200:
            return None
        if any(bad in txt for bad in BANNED_SUBSTRINGS):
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
        "temperature": 0.90,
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
    ap.add_argument("--target", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261128)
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
    print(f"Existing natural_topic_chat docs: {len(existing_docs)}, need: {needed}, cost=${usage['list_cost_usd']:.4f}/{CAP_USD}", flush=True)

    if needed > 0 and usage["list_cost_usd"] < CAP_USD:
        n_batches = (needed + 1) // 2 + 250
        tasks = []
        for _ in range(n_batches):
            t1, t2 = rng.choice(TOPICS), rng.choice(TOPICS)
            r1, r2 = rng.choice(REGISTERS), rng.choice(REGISTERS)
            d1, d2 = rng.choice(DYNAMICS), rng.choice(DYNAMICS)
            prompt = (
                f"会話1: 話題=「{t1}」 / 口調=「{r1}」 / 流れ=「{d1}」\n"
                f"会話2: 話題=「{t2}」 / 口調=「{r2}」 / 流れ=「{d2}」\n"
                "予定合わせ・駅前・土曜などの定型展開は使わず、最後まで話題そのものを楽しむ8〜12ターンの日常会話を2本出力してください。"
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
                                "doc_id": f"nat_top:{len(existing_docs):04d}",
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
    n_held = min(250, max(1, len(docs) // 24))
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
                        "source": "natural_topic_chat",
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

    tr_rows = _write_flat(DATA_V2 / "natural_topic_chat_train.jsonl", train_docs)
    ho_rows = _write_flat(DATA_V2 / "natural_topic_chat_heldout.jsonl", held_docs)
    print(f"DONE: train_docs={len(train_docs)} ({tr_rows} turns), heldout_docs={len(held_docs)} ({ho_rows} turns), cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
