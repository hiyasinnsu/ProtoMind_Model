"""Evaluate ProtoMind's conversation on held-out episodes (unseen names, unseen properties, unseen endings).

Compared (same episodes, same judge):
- trained   : the trained agent (runs/protomind_dialogue/)
- no_chain  : the trained agent without derivation through chains (ablation of a ProtoMind mechanism)
- untrained : the agent before learning
- lookup    : a table lookup baseline: answers only when a heard statement starts with the question,
              never points out a contradiction (what "just looking it up" can do)
Reported per kind: the judge's categories, accuracy against the constructed expectation, and the rates that
matter for not being a know-it-all and not escaping into "I don't know".

Run:  python evaluate_protomind_dialogue.py --n 140
Outputs: runs/protomind_dialogue/eval_summary.json, eval_rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analysis.answer_judge import REWARD, Judge  # noqa: E402
from analysis.dialogue_episodes import episodes  # noqa: E402
from models.protomind_dialogue import split_utterances  # noqa: E402
from train_protomind_dialogue import OUT, build_agent, load_agent  # noqa: E402


def lookup_reply(ep: dict) -> str:
    heard = [b for u in ep["conversation"] for b, q in split_utterances(u) if not q]
    body, q = split_utterances(ep["last"])[0]
    if q:
        for h in heard:
            if h.startswith(body):
                return h + "。"
        return "わからない。"
    return "そうなんだ。"


def evaluate(name: str, eps: list[dict], judge: Judge, agent=None) -> tuple[dict, list[dict]]:
    rows = []
    for ep in eps:
        if agent is None:
            reply, intent = lookup_reply(ep), "-"
        else:
            agent.reset()
            for u in ep["conversation"]:
                agent.listen_only(u)
            reply = agent.respond(ep["last"])
            intent = agent.last[0][0].intent
        v = judge.judge(ep["conversation"], ep["last"], reply) or {}
        rows.append({"config": name, "kind": ep["kind"], "expect": ep["expect"], "conversation": ep["conversation"],
                     "last": ep["last"], "reply": reply, "intent": intent, "judged": v.get("分類"), "reason": v.get("理由")})
    by_kind = {}
    for k in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == k]
        by_kind[k] = {"accuracy": round(sum(r["judged"] == r["expect"] for r in rs) / len(rs), 3), "n": len(rs),
                      "judged": dict(Counter(r["judged"] for r in rs))}
    unk = [r for r in rows if r["kind"] in ("q_unk_prop", "q_unk_name")]
    known = [r for r in rows if r["kind"] in ("q_known", "deduce")]
    summ = {
        "accuracy": round(sum(r["judged"] == r["expect"] for r in rows) / len(rows), 3),
        "mean_reward": round(sum(REWARD.get(r["judged"], -1.0) for r in rows) / len(rows), 3),
        "know_it_all_rate": round(sum(r["judged"] == "知ったかぶり" for r in unk) / max(1, len(unk)), 3),
        "needless_unknown_rate": round(sum(r["judged"] == "不要な留保" for r in known) / max(1, len(known)), 3),
        "contradiction_recall": by_kind.get("contra", {}).get("accuracy"),
        "false_alarm_rate": round(sum(r["judged"] == "誤った指摘" for r in rows if r["kind"] == "new") / max(1, sum(r["kind"] == "new" for r in rows)), 3),
        "by_kind": by_kind,
    }
    return summ, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--configs", default="trained,no_chain,untrained,lookup")
    ap.add_argument("--natural", action="store_true", help="use the DeepSeek-reworded held-out episodes")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.natural:
        eps = json.loads((OUT / "natural_episodes.json").read_text(encoding="utf-8"))
    else:
        eps = episodes(args.n, "test", args.seed)
    judge = Judge()
    cost0 = judge.usage["list_cost_usd"]
    out, all_rows = {}, []
    for c in args.configs.split(","):
        agent = None
        if c == "trained":
            agent = load_agent(OUT)
        elif c == "no_chain":
            agent = load_agent(OUT)
            agent.mind.use_chain = False
        elif c == "untrained":
            agent = build_agent()
        s, rows = evaluate(c, eps, judge, agent)
        out[c] = s
        all_rows += rows
        print(c, json.dumps({k: v for k, v in s.items() if k != "by_kind"}, ensure_ascii=False), flush=True)
    out["cost_usd"] = round(judge.usage["list_cost_usd"] - cost0, 4)
    out["cost_total_usd"] = round(judge.usage["list_cost_usd"], 4)
    (OUT / f"eval_summary{args.tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / f"eval_rows{args.tag}.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
