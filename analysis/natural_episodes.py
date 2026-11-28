"""Held-out conversations in natural wording: DeepSeek rewrites each held-out episode
(analysis/dialogue_episodes.py, test split) into natural infant-directed hiragana without changing what is
said (same names, same properties, same yes/no, a question stays a question). Used only for evaluation.

Run:  python analysis/natural_episodes.py --n 70
Outputs: runs/protomind_dialogue/natural_episodes.json, runs/judge/gen_usage.json (cost, kept apart from the
judge's own usage file so that two processes never write the same file)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.dialogue_episodes import episodes  # noqa: E402
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402

MODEL = "deepseek-v4.1-flash"
CACHE = ROOT / "runs" / "judge" / "gen_cache.json"
USAGE = ROOT / "runs" / "judge" / "gen_usage.json"
OUT = ROOT / "runs" / "protomind_dialogue" / "natural_episodes.json"
CAP_USD = 1.0

SYSTEM = ("あなたは幼児に話しかける保育者です。渡された文を、意味を変えずに、自然な話しかけの言い方に書き直してください。"
          "守ること: ひらがなだけで書く（漢字・カタカナ・空白なし）。名前は一字も変えない。性質の言葉（あかい、とぶ など）は、同じ言葉を使い、"
          "活用だけ自然に変えてよい。打ち消しは打ち消しのまま、問いは問いのまま（最後は「？」）。新しい事実を足さない。"
          "語尾や言い回しは、文ごとに変えてよい（〜だよ、〜なんだって、〜でしょ、〜なのよ、〜みたい、〜ね など）。"
          'JSON だけを出力: {"文": ["書き直した文", ...]}（渡した順に、同じ数）')


def ask(system: str, user: str, usage: dict, cache: dict) -> dict | None:
    k = hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()
    if k in cache:
        return cache[k]
    if usage["list_cost_usd"] >= CAP_USD:
        raise RuntimeError("generation cost cap reached")
    payload = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                          "max_tokens": 800, "temperature": 0.7, "thinking": {"type": "disabled"},
                          "response_format": {"type": "json_object"}}).encode("utf-8")
    for attempt in range(3):
        req = urllib.request.Request(OPENCODE_ENDPOINT, data=payload, method="POST", headers={
            "Authorization": f"Bearer {os.environ.get('OPENCODE_API_KEY', '')}", "Content-Type": "application/json",
            "x-opencode-session": str(uuid.uuid4()), "User-Agent": "opencode-cli/1.0"})
        try:
            usage["calls"] += 1
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            if isinstance(cost, (int, float)):
                usage["list_cost_usd"] += float(cost)
            out = json.loads(((body.get("choices") or [{}])[0].get("message") or {}).get("content", ""))
            cache[k] = out
            return out
        except Exception:
            usage["api_error"] += 1
            time.sleep(3 * (attempt + 1))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=70)
    ap.add_argument("--seed", type=int, default=4242)
    args = ap.parse_args()
    validate_caregiver_model(MODEL)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    usage = json.loads(USAGE.read_text(encoding="utf-8")) if USAGE.exists() else {"calls": 0, "list_cost_usd": 0.0, "api_error": 0}
    eps = episodes(args.n, "test", args.seed)
    out, dropped = [], 0
    for ep in eps:
        src = ep["conversation"] + [ep["last"]]
        r = ask(SYSTEM, json.dumps({"文": src}, ensure_ascii=False), usage, cache)
        new = (r or {}).get("文")
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        USAGE.write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
        if not isinstance(new, list) or len(new) != len(src) or (ep["last"].endswith("？") != str(new[-1]).rstrip().endswith(("？", "?"))):
            dropped += 1
            continue
        out.append({**ep, "conversation": [str(x) for x in new[:-1]], "last": str(new[-1]), "source": src})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out), "kept,", dropped, "dropped; cost", round(usage["list_cost_usd"], 4))
    for e in out[:10]:
        print(e["kind"], "|", " / ".join(e["conversation"]), "|", e["last"])


if __name__ == "__main__":
    main()
