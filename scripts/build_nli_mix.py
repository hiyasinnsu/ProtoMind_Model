"""Build the public multilingual NLI mix for the cross-encoder matcher (training-only; Principles #5 / #7 (3)).

Sources (downloaded into data_jpn_v2/nli_raw/, never committed; Principle #28):
  - EN: MultiNLI (nyu-mll/multi_nli) train / validation_matched
  - JA: JSNLI 1.1 (Kyoto Univ., machine-translated SNLI, CC BY-SA 4.0) train_w_filtering / dev
  - JA: JNLI v1.1 (JGLUE, Yahoo Japan, natively written, CC BY-SA 4.0) train / valid

Allocation (Maximum principle 3; fixed before building, not tuned afterwards):
  - train: EN 40,000 (MultiNLI) : JA 40,000 (JSNLI 30,000 + JNLI 10,000) = 50 : 50; each source label-balanced as far
    as the source allows (JNLI has only 2,876 entailment pairs; all are kept, the rest split between the other labels)
  - dev:   EN 2,000 (MultiNLI validation_matched) : JA 2,000 (JSNLI dev 1,000 + JNLI valid 1,000), label-balanced
  - JSNLI is distributed word-segmented by the corpus builders; those researcher-inserted spaces are removed
    (Principle #19: annotation spaces are not language the user types). Spaces between two ASCII characters stay.
  - Every pair mentioning a name of any evaluation / practice / diagnosis set is dropped, then the output is
    re-scanned and must have leak_hits == 0 (audit written next to the data).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_atomic_match_data import FORBIDDEN_SUBSTRINGS, contains_forbidden  # noqa: E402

RAW = ROOT / "data_jpn_v2" / "nli_raw"
OUT = ROOT / "data_jpn_v2" / "nli_mix_v1.jsonl"
AUDIT = ROOT / "runs" / "nli_mix_v1_audit.json"
LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
MNLI_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


def strip_segmentation_spaces(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        if ch == " ":
            prev = text[i - 1] if i > 0 else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if prev and nxt and prev.isascii() and nxt.isascii():
                out.append(ch)
            continue
        out.append(ch)
    return "".join(out).strip()


def balanced(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    by: dict[str, list[dict]] = {k: [] for k in LABELS}
    for r in rows:
        by[r["label"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    take: dict[str, int] = {k: 0 for k in LABELS}
    remaining = n
    labels = sorted(LABELS, key=lambda k: len(by[k]))
    for i, k in enumerate(labels):
        share = remaining // (len(labels) - i)
        take[k] = min(share, len(by[k]))
        remaining -= take[k]
    out = [r for k in LABELS for r in by[k][: take[k]]]
    rng.shuffle(out)
    return out


def clean(rows: list[dict]) -> tuple[list[dict], int]:
    kept, dropped = [], 0
    for r in rows:
        if not r["premise"] or not r["hypothesis"] or r["label"] not in LABELS:
            continue
        if contains_forbidden(r["premise"] + " " + r["hypothesis"]):
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--version", default="v1", choices=("v1", "v2"))
    args = ap.parse_args()
    global OUT, AUDIT
    if args.version == "v2":
        # v2 (iteration 2, 2026-12-05): the cross-encoder showed NLI train 0.81 vs dev 0.67 (generalisation gap), so
        # the training share grows 3x with the same 50:50 EN:JA split; the dev rows are the v1 dev rows unchanged.
        OUT = ROOT / "data_jpn_v2" / "nli_mix_v2.jsonl"
        AUDIT = ROOT / "runs" / "nli_mix_v2_audit.json"
    rng = random.Random(args.seed)
    audit: dict = {"dropped_forbidden": {}, "counts": {}}

    def mnli(split: str) -> list[dict]:
        d = pd.read_parquet(RAW / "mnli" / "data" / f"{split}-00000-of-00001.parquet")
        return [{"src": "mnli", "lang": "en", "premise": p.strip(), "hypothesis": h.strip(), "label": MNLI_LABELS.get(int(lb), "")}
                for p, h, lb in zip(d["premise"], d["hypothesis"], d["label"]) if int(lb) in MNLI_LABELS]

    def jsnli(fn: str) -> list[dict]:
        rows = []
        for line in (RAW / "jsnli" / "x" / "jsnli_1.1" / fn).read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            rows.append({"src": "jsnli", "lang": "ja", "premise": strip_segmentation_spaces(parts[1]),
                         "hypothesis": strip_segmentation_spaces(parts[2]), "label": parts[0].strip()})
        return rows

    def jnli(fn: str) -> list[dict]:
        rows = []
        for line in (RAW / "jnli" / fn).read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                rows.append({"src": "jnli", "lang": "ja", "premise": o["sentence1"].strip(), "hypothesis": o["sentence2"].strip(), "label": o["label"]})
        return rows

    if args.version == "v1":
        plan = [
            ("train", "mnli", mnli("train"), 40000),
            ("train", "jsnli", jsnli("train_w_filtering.tsv"), 30000),
            ("train", "jnli", jnli("train-v1.1.json"), 10000),
            ("dev", "mnli", mnli("validation_matched"), 2000),
            ("dev", "jsnli", jsnli("dev.tsv"), 1000),
            ("dev", "jnli", jnli("valid-v1.1.json"), 1000),
        ]
    else:
        jn = jnli("train-v1.1.json")
        n_jnli = len(clean(jn)[0])  # JNLI is small: all of it (label balance as far as the source allows)
        plan = [
            ("train", "mnli", mnli("train"), 120000),
            ("train", "jsnli", jsnli("train_w_filtering.tsv"), 120000 - n_jnli),
            ("train", "jnli", jn, n_jnli),
        ]
    out_rows: list[dict] = []
    for split, src, rows, n in plan:
        rows, dropped = clean(rows)
        picked = balanced(rows, n, rng)
        for r in picked:
            r["split"] = split
        out_rows.extend(picked)
        audit["dropped_forbidden"][f"{split}/{src}"] = dropped
        audit["counts"][f"{split}/{src}"] = {"n": len(picked), "labels": dict(Counter(r["label"] for r in picked))}
    if args.version == "v2":
        v1 = [json.loads(x) for x in (ROOT / "data_jpn_v2" / "nli_mix_v1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        out_rows.extend(r for r in v1 if r["split"] == "dev")
        audit["counts"]["dev"] = "same rows as nli_mix_v1 dev"
    leak = sum(1 for r in out_rows if contains_forbidden(r["premise"] + " " + r["hypothesis"]))
    audit["leak_hits"] = leak
    audit["n_forbidden_terms"] = len(FORBIDDEN_SUBSTRINGS)
    audit["lang_mix"] = {s: dict(Counter(r["lang"] for r in out_rows if r["split"] == s)) for s in ("train", "dev")}
    if leak:
        raise SystemExit(f"leak_hits={leak}")
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
