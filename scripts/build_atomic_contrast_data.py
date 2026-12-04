"""Iteration 4 TRAINING-ONLY material: same-fact contrast pairs (paraphrase vs incompatible alternative).

For every existing fact in `data_jpn_v2/atomic_match_raw.jsonl` the parent role (DeepSeek) writes clauses in
matched pairs: a paraphrase of the SAME fact and, with the same sentence shape, an INCOMPATIBLE alternative value
(cannot hold together with the fact). The pair members differ only in the property value, so the matcher can no
longer tell them apart from the sentence shape; it must compare the content with the remembered atom.
Labels come from how the clauses were requested (Principle #7 (2)), never from rules on words, never from a grader.

Allocation (fixed before generation): per fact 3 same + 3 exclusive in the fact's language, plus 1 same + 1 exclusive
in the other language (cross-language). Items keep their original `item_id`, so the train/dev split by item does
not change. Evaluation-domain names are filtered with the same list as the first material.

Usage:
  python scripts/build_atomic_contrast_data.py --dry-run
  python scripts/build_atomic_contrast_data.py --run --cap-usd 0.30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_atomic_match_data import (  # noqa: E402
    LANG_NAME,
    MODEL,
    OUT_RAW,
    _call,
    contains_forbidden,
)

OUT_CONTRAST = ROOT / "data_jpn_v2" / "atomic_match_contrast_raw.jsonl"
USAGE_PATH = ROOT / "runs" / "judge" / "atomic_match_contrast_usage.json"
CONTRAST_COUNTS = {"contrast_same": 3, "contrast_exclusive": 3, "cross_contrast_same": 1, "cross_contrast_exclusive": 1}
CONTRAST_FIELDS = {
    "contrast_same": "same", "cross_contrast_same": "same",
    "contrast_exclusive": "exclusive", "cross_contrast_exclusive": "exclusive",
}


def build_prompt(facts: list[dict], lang: str) -> str:
    other = "en" if lang == "ja" else "ja"
    listing = "\n".join(f'{i + 1}. subject="{f["subject"]}" fact="{f["fact"]}"' for i, f in enumerate(facts))
    return f"""Below are {len(facts)} simple facts written in {LANG_NAME[lang]}.

{listing}

For EACH fact write matched pairs of sentences. Output a JSON array with one object per fact, in the same order, with keys:
- "n": the fact number.
- "contrast_same": 3 sentences in {LANG_NAME[lang]} (mix yes/no questions and statements) that say or ask the SAME fact in different words and different sentence shapes.
- "contrast_exclusive": 3 sentences in {LANG_NAME[lang]}. Sentence k must have the SAME shape and wording as contrast_same[k], except that the property is replaced by an INCOMPATIBLE alternative value (one that cannot be true together with the fact: another color, the opposite size or speed, another place or time, another way of doing it). Do not just add a negation.
- "cross_contrast_same": 1 sentence in {LANG_NAME[other]} that asks or says the same fact.
- "cross_contrast_exclusive": 1 sentence in {LANG_NAME[other]} with the same shape as cross_contrast_same but an incompatible alternative value.

Keep the subject the same in every sentence. Every list value is a JSON array of strings. Output ONLY the JSON array."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-call", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, default=0.30)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    items = [json.loads(line) for line in OUT_RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_lang: dict[str, list[dict]] = {"ja": [], "en": []}
    for it in items:
        by_lang[it["lang"]].append(it)
    batches: list[tuple[str, list[dict]]] = []
    for lang, its in by_lang.items():
        for i in range(0, len(its), args.per_call):
            batches.append((lang, its[i : i + args.per_call]))
    if args.dry_run or not args.run:
        print(build_prompt(batches[0][1], batches[0][0]))
        print(f"\nfacts={len(items)} calls={len(batches)} cap=${args.cap_usd:.2f} (estimate ~${0.0016 * len(batches):.2f})")
        return

    from baby_mind.caregiver_env import validate_caregiver_model

    validate_caregiver_model(MODEL)
    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")
    done: set[str] = set()
    if OUT_CONTRAST.exists():
        done = {json.loads(line)["item_id"] for line in OUT_CONTRAST.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [(lg, [f for f in fs if f["item_id"] not in done]) for lg, fs in batches]
    todo = [(lg, fs) for lg, fs in todo if fs]
    usage = {"calls": 0, "api_error": 0, "prompt_tokens": 0, "completion_tokens": 0, "list_cost_usd": 0.0, "cap_usd": args.cap_usd}
    if USAGE_PATH.exists():
        usage.update(json.loads(USAGE_PATH.read_text(encoding="utf-8")))
        usage["cap_usd"] = args.cap_usd
    lock = threading.Lock()
    kept = invalid = forbidden = 0
    t0 = time.time()
    with OUT_CONTRAST.open("a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_call, build_prompt(fs, lg), usage, lock, args.cap_usd): (lg, fs) for lg, fs in todo}
        for fut in as_completed(futs):
            lg, fs = futs[fut]
            for obj in fut.result() or []:
                if not isinstance(obj, dict):
                    invalid += 1
                    continue
                try:
                    f = fs[int(obj.get("n", 0)) - 1]
                except (ValueError, IndexError):
                    invalid += 1
                    continue
                row = {"item_id": f["item_id"], "lang": lg}
                ok = True
                for key, n in CONTRAST_COUNTS.items():
                    v = obj.get(key)
                    if isinstance(v, str):
                        v = [v]
                    if not isinstance(v, list) or len(v) < n or not all(isinstance(x, str) and x.strip() for x in v[:n]):
                        ok = False
                        break
                    row[key] = [x.strip() for x in v[:n]]
                if not ok:
                    invalid += 1
                    continue
                if contains_forbidden(json.dumps(row, ensure_ascii=False)):
                    forbidden += 1
                    continue
                with lock:
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fo.flush()
                    kept += 1
            with lock:
                USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
                print(f"  kept={kept} invalid={invalid} forbidden={forbidden} cost=${usage['list_cost_usd']:.4f} {time.time() - t0:.0f}s", flush=True)
    USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
    print(f"DONE kept={kept} invalid={invalid} forbidden={forbidden} cost=${usage['list_cost_usd']:.4f}")


if __name__ == "__main__":
    main()
