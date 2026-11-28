"""Caregiver utterances from JPN_LLM's processed CHILDES (read only; Phase 12 v3 stage 5).

- Source: F:\\GLM_PROJECT\\JPN_LLM\\data\\processed\\stage1 (Hamasaki, NINJAL-Okubo, Noji, Ogawa,
  Okayama, Yokoyama) and childes_extra_v1 stage1 (MiiPro, Miyata). JPN_LLM's train / validation /
  test split is kept: train for learning, validation + test for held-out checks.
- Only the caregiver voice (roles: "caregiver") is used; child turns are dropped (user instruction).
- The text stays in JPN_LLM's katakana transcription: NOT converted to hiragana (user decision).
- Utterances are cut at intonation marks (<FALL>, <RISE>) and turn changes; special tokens are removed.
- Records are ordered by child age (youngest first); conversations without an age go last.
"""

from __future__ import annotations

import json
from pathlib import Path

JPN = Path(r"F:\GLM_PROJECT\JPN_LLM\data\processed")
FILES = {
    "train": [JPN / "stage1" / "train.jsonl", JPN / "childes_extra_v1" / "stage1_train.jsonl"],
    "heldout": [JPN / "stage1" / "validation.jsonl", JPN / "stage1" / "test.jsonl",
                JPN / "childes_extra_v1" / "stage1_validation.jsonl", JPN / "childes_extra_v1" / "stage1_test.jsonl"],
}
BREAKS = {"<FALL>", "<RISE>", "<TURN>", "<EOS>"}


def caregiver_utterances(record: dict) -> list[str]:
    roles = record.get("roles") or {}
    care = {v for v, r in roles.items() if r == "caregiver"}
    out, cur, voice = [], [], None
    for t in record["tokens"]:
        if t.startswith("<V") and t.endswith(">") and t[2:-1].isdigit():  # any voice token, not only V0 / V1
            if cur and voice in care:
                out.append("".join(cur))
            cur, voice = [], t
            continue
        if t in BREAKS:
            if cur and voice in care:
                out.append("".join(cur))
            cur = []
            continue
        if t.startswith("<"):
            continue  # <BOS>, <UNK>, ...
        cur.append(t)
    if cur and voice in care:
        out.append("".join(cur))
    return [u for u in out if len(u) >= 2]


def load(split: str, limit: int | None = None) -> list[dict]:
    if limit is not None and limit <= 0:
        return []
    recs = []
    missing = [str(f) for f in FILES[split] if not f.exists()]
    if len(missing) == len(FILES[split]):
        raise FileNotFoundError(f"no CHILDES file found for split {split!r}: {missing}")
    for f in FILES[split]:
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            recs.append(r)
    recs.sort(key=lambda r: (r.get("child_age_months") is None, r.get("child_age_months") or 0, r["id"]))
    out = []
    for r in recs:
        for u in caregiver_utterances(r):
            out.append({"text": u, "age": r.get("child_age_months"), "corpus": r.get("corpus"), "conv": r.get("conversation_id")})
            if limit is not None and len(out) >= limit:
                return out
    return out
