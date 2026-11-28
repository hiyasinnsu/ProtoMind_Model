"""Let DeepSeek (as the caregiver, outside the body) talk with ProtoMind for several turns, to see the conversation.

Two settings of the caregiver's instruction:
- free : only "talk with a small child" (nothing about what ProtoMind can do)
- probe: also asked to tell things, ask about them later, ask something not told, and once say the opposite
Nothing is learned here; ProtoMind is the trained agent in runs/protomind_dialogue/.

Run:  python analysis/talk_with_deepseek.py --turns 10 --talks free,probe,probe
Outputs: runs/protomind_dialogue/talks/talks.json, talks.md ; cost in runs/judge/talk_usage.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402
from train_protomind_dialogue import OUT, load_agent  # noqa: E402

MODEL = "deepseek-v4.1-flash"
USAGE = ROOT / "runs" / "judge" / "talk_usage.json"
TALKS = OUT / "talks"
CAP_USD = 0.5

BASE = ("あなたは、ことばを覚えはじめた小さな子どもに話しかけるおとなです。"
        "ひらがなだけで、短い文を一回に一つか二つだけ話してください（漢字・カタカナ・絵文字なし）。"
        "子どもの返事を聞いて、それに合わせて話を続けてください。あなたの発話だけを出力してください。")
PROBE = ("話の中で、次のことを自然にまぜてください。"
         "身のまわりのものや動物について、子どもがまだ知らないことを教える。"
         "少しあとで、教えたことを子どもに問いかける。"
         "一度は、まだ教えていないことを問いかける。"
         "一度は、前に教えたことと反対のことを言ってみる（打ち消しにする）。")


def say(messages: list[dict], usage: dict) -> str:
    if usage["list_cost_usd"] >= CAP_USD:
        raise RuntimeError("talk cost cap reached")
    payload = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 200, "temperature": 0.8,
                          "thinking": {"type": "disabled"}}).encode("utf-8")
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
            return str(((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
        except Exception:
            usage["api_error"] += 1
            time.sleep(3 * (attempt + 1))
    return ""


def talk(setting: str, turns: int, usage: dict) -> list[dict]:
    agent = load_agent(OUT)
    agent.reset()
    system = BASE + (PROBE if setting == "probe" else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "（子どもがあなたのほうを見ています。話しかけてください）"}]
    rows = []
    for _ in range(turns):
        adult = say(messages, usage)
        if not adult:
            break
        reply = agent.respond(adult)
        thought = [{"状態": d.state, "意図": d.intent, "確信": round(float(d.confidence), 2), "根拠": d.evidence} for d, _ in agent.last]
        rows.append({"おとな": adult, "ProtoMind": reply, "考え": thought})
        messages += [{"role": "assistant", "content": adult}, {"role": "user", "content": reply or "……"}]
        print("おとな:", adult, "\nProtoMind:", reply, " ", [(t["状態"], t["意図"]) for t in thought], flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--talks", default="free,probe,probe")
    args = ap.parse_args()
    validate_caregiver_model(MODEL)
    usage = json.loads(USAGE.read_text(encoding="utf-8")) if USAGE.exists() else {"calls": 0, "list_cost_usd": 0.0, "api_error": 0}
    cost0 = usage["list_cost_usd"]
    out = []
    try:
        for s in args.talks.split(","):
            print(f"=== {s} ===", flush=True)
            out.append({"設定": s, "会話": talk(s, args.turns, usage)})
    finally:
        USAGE.parent.mkdir(parents=True, exist_ok=True)
        USAGE.write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    TALKS.mkdir(parents=True, exist_ok=True)
    (TALKS / "talks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = []
    for i, t in enumerate(out, 1):
        lines.append(f"## 会話 {i}（{t['設定']}）\n")
        for r in t["会話"]:
            th = "、".join(f"{x['状態']}/{x['意図']}" for x in r["考え"])
            lines += [f"- おとな: {r['おとな']}", f"- ProtoMind: {r['ProtoMind']}　（{th}）"]
        lines.append("")
    (TALKS / "talks.md").write_text("\n".join(lines), encoding="utf-8")
    print("cost", round(usage["list_cost_usd"] - cost0, 4))


if __name__ == "__main__":
    main()
