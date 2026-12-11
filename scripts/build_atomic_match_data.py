"""Build TRAINING-ONLY material for the 1-to-1 atomic proposition matcher (Principle #7 ②, 2026-12-04).

The parent role (DeepSeek) writes, for one simple fact `(subject, predicate)`, natural clauses whose relation to
that fact is fixed by HOW they were requested (paraphrase / negation / incompatible alternative / unrelated).
The relation label belongs to the PAIR and comes from the request, never from string rules on words such as
"not" / "ません" (Principle #7), and never from a grader (Principle #14).

Separation from evaluation (Principle #5 / #15): every item mentioning a name from the practice set, the diverse
prose set, the internal hold-out set or the synthetic diagnosis set is dropped (`FORBIDDEN_SUBSTRINGS`).

Allocation (Maximum principle 3, fixed before generation and not tuned afterwards):
- language JA 50% / EN 50% (calls alternate), cross-language pairs inside every item
- subject names: real everyday things 50% / invented names 50% (invented names force reliance on structure)
- per fact: SAME 5 (fact restated, 2 paraphrased questions, 1 paraphrased statement, 1 cross-language question),
  NEGATED 3 (2 statements, 1 cross-language), EXCLUSIVE 2 (question, statement), UNRELATED 6 (2 other properties
  of the same subject, 1 same property of an unrelated subject, 3 same property of a name-sharing related subject:
  question / statement / denial) + 2 sampled at training time from other facts. UNRELATED is the largest share on
  purpose: at run time one clause is compared with every remembered atom, so a single false "same" settles it.
- the request does not list the paraphrase types used by the synthetic diagnosis variants (so variant C measures
  generalisation to unseen paraphrase types).

Usage:
  python scripts/build_atomic_match_data.py --dry-run           # prints prompts and the cost estimate, no API call
  python scripts/build_atomic_match_data.py --run --cap-usd 0.40 # needs OPENCODE_API_KEY and the user's approval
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

OUT_RAW = ROOT / "data_jpn_v2" / "atomic_match_raw.jsonl"
USAGE_PATH = ROOT / "runs" / "judge" / "atomic_match_usage.json"
MODEL = "deepseek-v4.1-flash"

# Practice set, diverse prose set, internal hold-out set (JA/EN names) and the synthetic diagnosis set.
FORBIDDEN_SUBSTRINGS = (
    "penguin", "seal", "platypus", "cactus", "cacti", "kiwi", "dodo", "ostrich",
    "ペンギン", "アザラシ", "カモノハシ", "サボテン", "キーウィ", "ドードー", "ダチョウ",
    "narwhal", "baobab", "otter", "gecko", "horseshoe", "monarch",
    "イッカク", "バオバブ", "ラッコ", "ヤモリ", "カブトガニ", "オオカバマダラ",
    "lumina", "zephyr", "vortex", "mist tree", "misttree", "solari", "nebul", "coraldrake", "amberfung",
    "ルミナ", "ゼファー", "ヴォルテックス", "ミスト樹", "ソラリス", "ネビュラ", "コーラル竜", "アンバー菌",
    "シラユキルミナ", "クロガネルミナ", "アオゼファー", "アカゼファー",
    "velbrin", "corran", "lantern moss", "lanternmoss", "ミズハリ", "コランセキ", "ランタンゴケ",
    "dravel", "pellix", "quorna", "ホシガイ", "トビカエル", "ツルクサ",
    # pcc_eval_v73 (paraphrase / complex / contradiction development set)
    "kelvaroo", "torvine", "glassalt", "ombrel", "sculliper", "tamberwood",
    "ケルバルー", "トルビン", "グラスアルト", "オンブレル", "スカリパー", "タンバー材",
    # cer_eval_v74 (complex sentence / exception / memory registration development set, 2026-12-05)
    "brindlemok", "drossle", "kestrine", "tolvane", "sollet", "wenlow",
    "ブリンドルモク", "ドロッスル", "ケストライン", "トルベイン", "ソレット", "ウェンロウ",
    # cma_eval_v75 (asymmetric entailment / name-sharing subtype development set, 2026-12-06; subtype names contain these)
    "pelthrin", "dovmire", "zarrick", "orvekite", "brevvin", "hollicap",
    "ペルスリン", "ドヴマイア", "ザリック", "オルベカイト", "ブレヴィン", "ホリキャップ",
    # meta_eval_v1 (5-axis metacognition benchmark held-out + dev + alt, 2026-12-07)
    "vornak", "thessil", "keltrox", "mardrix", "calveth", "nyvorn",
    "ヴォルナク", "テッシル", "ケルトロクス", "マードリクス", "カルヴェス", "ナイヴォルン",
    "bexlor", "sornite", "faldren",
    "ベクスロア", "ソーナイト", "ファルドレン",
    "dralen", "pelnor", "zavrik",
    "ドラレン", "ペルノル", "ザヴリク",
)

CATEGORIES = (
    "animals", "birds", "sea creatures", "insects", "plants and trees", "flowers", "fungi and moss",
    "fruits and vegetables", "dishes and snacks", "drinks", "kitchen tools", "household items", "furniture",
    "clothing", "materials", "rocks and minerals", "metals", "vehicles", "machines and devices",
    "musical instruments", "toys and games", "sports equipment", "buildings", "places in a town",
    "landforms", "weather and sky", "rivers and lakes", "jobs and roles", "school things", "medicines and remedies",
)

FIELDS = {
    "same_q": "same", "same_s": "same", "cross_same_q": "same",
    "negated_s": "negated", "cross_negated_s": "negated",
    "exclusive_q": "exclusive", "exclusive_s": "exclusive",
    "unrelated_q": "unrelated", "other_subject_q": "unrelated",
    # A subject that shares part of the name (subtype / sibling / broader kind) is still another subject:
    # carrying a parent's property to a child is ProtoMind's inheritance step, never the matcher's.
    "related_subject_q": "unrelated", "related_subject_s": "unrelated", "related_subject_neg_s": "unrelated",
}
FIELD_COUNTS = {
    "same_q": 2, "same_s": 1, "cross_same_q": 1,
    "negated_s": 2, "cross_negated_s": 1,
    "exclusive_q": 1, "exclusive_s": 1,
    "unrelated_q": 2, "other_subject_q": 1,
    "related_subject_q": 1, "related_subject_s": 1, "related_subject_neg_s": 1,
}

SYSTEM_PROMPT = (
    "You write varied, natural teaching material for a small language learner. "
    "Output ONLY a JSON array, no commentary."
)

LANG_NAME = {"ja": "Japanese", "en": "English"}


def build_prompt(lang: str, category: str, name_kind: str, k: int) -> str:
    other = "en" if lang == "ja" else "ja"
    names = (
        "common real-world things a child might know"
        if name_kind == "real"
        else "INVENTED names that do not exist (made-up species, products or places; plausible but new)"
    )
    return f"""Write {k} different simple facts about {category}. Subjects: {names}. Each fact has ONE subject and ONE property.

Write everything in {LANG_NAME[lang]}, except the two "cross_" fields which are in {LANG_NAME[other]}.

For each fact output an object with these keys:
- "subject": the subject noun phrase exactly as written in the fact.
- "predicate": the property part of the fact without the subject, short, plain form (examples of the FORMAT only: "have long ears", "melt in the sun", "長い耳を持つ", "日なたで溶ける").
- "fact": one plain sentence stating that the subject has the property.
- "same_q": 2 yes/no questions asking whether the SAME fact holds, worded differently from the fact and from each other (different words and a different sentence shape). At least one must share almost no content words with the predicate.
- "same_s": 1 statement asserting the SAME fact in clearly different words.
- "negated_s": 2 statements asserting that the fact does NOT hold, worded differently from each other and from the fact (natural, varied ways of denying).
- "exclusive_q": 1 yes/no question about an INCOMPATIBLE alternative value of the same property (it cannot hold together with the fact, e.g. a different color, the opposite size, another way of reproducing) - not a plain negation.
- "exclusive_s": 1 statement asserting a (possibly different) incompatible alternative.
- "unrelated_q": 2 yes/no questions about the same subject but a DIFFERENT property that the fact does not settle at all.
- "other_subject_q": 1 yes/no question asking the same property about a DIFFERENT, unrelated subject.
- "related_subject_q": 1 yes/no question asking the same property about a closely related but DIFFERENT subject whose name shares a word with this subject (a subtype, a sibling kind, or the broader kind).
- "related_subject_s": 1 statement saying that related subject has the same property.
- "related_subject_neg_s": 1 statement saying that related subject does NOT have the same property.
- "cross_same_q": 1 yes/no question in {LANG_NAME[other]} asking whether the same fact holds (natural, not a word-by-word translation).
- "cross_negated_s": 1 statement in {LANG_NAME[other]} asserting the fact does not hold.

Every list value is a JSON array of strings. Use natural everyday wording, mixed politeness and casual speech. Do not number the sentences."""


def contains_forbidden(text: str) -> str | None:
    low = text.lower()
    for fw in FORBIDDEN_SUBSTRINGS:
        if fw.lower() in low:
            return fw
    return None


def normalize_item(obj: dict) -> dict:
    """Format only: a one-sentence field may come back as a bare string instead of a one-element list."""
    if isinstance(obj, dict):
        for f in FIELD_COUNTS:
            if isinstance(obj.get(f), str):
                obj[f] = [obj[f]]
    return obj


def validate_item(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return False
    for key in ("subject", "predicate", "fact"):
        if not isinstance(obj.get(key), str) or not obj[key].strip():
            return False
    for f, n in FIELD_COUNTS.items():
        v = obj.get(f)
        if not isinstance(v, list) or len(v) < n or not all(isinstance(x, str) and x.strip() for x in v[:n]):
            return False
    return True


def _extract_json_array(content: str) -> list:
    m = re.search(r"\[.*\]", content, flags=re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return arr if isinstance(arr, list) else []


def _call(prompt: str, usage: dict, lock: threading.Lock, cap: float, max_tokens: int = 2600, *,
          system_prompt: str = SYSTEM_PROMPT, max_attempts: int = 4) -> list:
    with lock:
        if usage["list_cost_usd"] >= cap:
            return []
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.9,
        "thinking": {"type": "disabled"},
    }).encode("utf-8")
    from baby_mind.caregiver_env import OPENCODE_ENDPOINT

    for attempt in range(max_attempts):
        req = urllib.request.Request(
            OPENCODE_ENDPOINT, data=payload, method="POST",
            headers={
                "Authorization": f"Bearer {os.environ.get('OPENCODE_API_KEY', '')}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "opencode-cli/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            with lock:
                usage["calls"] += 1
                usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
                if isinstance(cost, (int, float)):
                    usage["list_cost_usd"] += float(cost)
            content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", ""))
            return _extract_json_array(content)
        except Exception:
            with lock:
                usage["api_error"] += 1
            if attempt + 1 < max_attempts:
                time.sleep(2 * (attempt + 1))
    return []


def plan_calls(n_calls: int, k: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    plans = []
    for i in range(n_calls):
        plans.append({
            "call_id": i,
            "lang": "ja" if i % 2 == 0 else "en",
            "name_kind": "real" if (i // 2) % 2 == 0 else "invented",
            "category": CATEGORIES[rng.randrange(len(CATEGORIES))],
            "k": k,
        })
    return plans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=180)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, default=0.40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    plans = plan_calls(args.calls, args.k, args.seed)
    if args.dry_run or not args.run:
        for p in plans[:2]:
            print(f"--- call {p['call_id']} lang={p['lang']} names={p['name_kind']} category={p['category']}")
            print(build_prompt(p["lang"], p["category"], p["name_kind"], p["k"]))
        n_items = args.calls * args.k
        n_pairs = n_items * (sum(FIELD_COUNTS.values()) + 1)
        print(f"\nplan: calls={args.calls} items={n_items} labelled pairs~{n_pairs} (+{2 * n_items} sampled unrelated)")
        print(f"cap=${args.cap_usd:.2f} (estimate ~${0.0014 * args.calls:.2f} at ~1,900 output tokens/call)")
        return

    from baby_mind.caregiver_env import validate_caregiver_model

    validate_caregiver_model(MODEL)
    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    usage = {"calls": 0, "api_error": 0, "prompt_tokens": 0, "completion_tokens": 0, "list_cost_usd": 0.0, "cap_usd": args.cap_usd}
    if USAGE_PATH.exists():
        usage.update(json.loads(USAGE_PATH.read_text(encoding="utf-8")))
        usage["cap_usd"] = args.cap_usd
    done_calls: set[int] = set()
    if OUT_RAW.exists():
        for line in OUT_RAW.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_calls.add(int(json.loads(line)["call_id"]))
    todo = [p for p in plans if p["call_id"] not in done_calls]
    lock = threading.Lock()
    kept = dropped_forbidden = dropped_invalid = 0
    t0 = time.time()
    with OUT_RAW.open("a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_call, build_prompt(p["lang"], p["category"], p["name_kind"], p["k"]), usage, lock, args.cap_usd): p for p in todo}
        for fut in as_completed(futs):
            p = futs[fut]
            arr = fut.result()
            if not arr:
                continue
            for j, obj in enumerate(arr):
                obj = normalize_item(obj)
                if not validate_item(obj):
                    dropped_invalid += 1
                    continue
                blob = json.dumps(obj, ensure_ascii=False)
                if contains_forbidden(blob):
                    dropped_forbidden += 1
                    continue
                row = {"call_id": p["call_id"], "item_id": f"am{p['call_id']:04d}_{j}", "lang": p["lang"],
                       "name_kind": p["name_kind"], "category": p["category"], **{k: obj[k] for k in ("subject", "predicate", "fact")},
                       **{f: [x.strip() for x in obj[f][:n]] for f, n in FIELD_COUNTS.items()}}
                with lock:
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fo.flush()
                    kept += 1
            with lock:
                USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
                print(f"  kept={kept} invalid={dropped_invalid} forbidden={dropped_forbidden} cost=${usage['list_cost_usd']:.4f} {time.time() - t0:.0f}s", flush=True)
    USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
    print(f"DONE kept={kept} invalid={dropped_invalid} forbidden={dropped_forbidden} cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
