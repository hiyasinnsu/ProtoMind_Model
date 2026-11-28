"""Train ProtoMind's conversation by the judge's reward (docs/designs/unified_protomind_plan.md §8.1).

Each episode: the agent hears the adult's statements, replies to the last utterance, the DeepSeek judge
(analysis/answer_judge.py) classifies the reply using only that conversation, and the reward trains
(a) the region model (same / opposite / different part) through what the verdict implies about the relation
the decision rested on, and (b) the speaker's choice of form and heard piece.

Run:  python train_protomind_dialogue.py --episodes 600
Outputs: runs/protomind_dialogue/{region_model.pt, speaker.json, train_log.jsonl, train_summary.json}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analysis.answer_judge import REWARD, Judge  # noqa: E402
from analysis.dialogue_episodes import episodes  # noqa: E402
from models.protomind_dialogue import ProtoMindChat, ProtoMindDialogue, RegionModel, SpeakerPolicy, heard_pieces, set_heard_text  # noqa: E402

OUT = ROOT / "runs" / "protomind_dialogue"


def caregiver_sentences() -> list[str]:
    seg = json.loads((ROOT / "data_phase12_v3" / "seg_dev.json").read_text(encoding="utf-8"))
    return seg["train"]   # JPN_LLM pilot_v1 adult turns (parents' speech only), train split


def build_agent(n_pieces: int = 20) -> ProtoMindChat:
    set_heard_text(caregiver_sentences())
    return ProtoMindChat(ProtoMindDialogue(RegionModel()), SpeakerPolicy(heard_pieces(caregiver_sentences(), n_pieces)))


def save_agent(agent: ProtoMindChat, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save(agent.mind.rm.state_dict(), out / "region_model.pt")
    stats = [[k[0], k[1], k[2], v[0], v[1]] for k, v in agent.speaker.stats.items()]
    (out / "speaker.json").write_text(json.dumps({"pieces": agent.speaker.pieces, "stats": stats}, ensure_ascii=False), encoding="utf-8")


def load_agent(out: Path = OUT) -> ProtoMindChat:
    set_heard_text(caregiver_sentences())
    sp = json.loads((out / "speaker.json").read_text(encoding="utf-8"))
    rm = RegionModel()
    rm.load_state_dict(torch.load(out / "region_model.pt"))
    speaker = SpeakerPolicy(sp["pieces"])
    for intent, fi, piece, n, s in sp["stats"]:
        speaker.stats[(intent, fi, piece)] = [n, s]
    return ProtoMindChat(ProtoMindDialogue(rm), speaker)


def act(agent: ProtoMindChat, ep: dict, *, explore: float, rng: random.Random) -> tuple:
    agent.reset()
    for u in ep["conversation"]:
        agent.listen_only(u)
    reply = agent.respond(ep["last"], explore=explore, rng=rng)
    d, opt = agent.last[0]
    return reply, d, opt


def run_episode(agent: ProtoMindChat, ep: dict, judge: Judge, *, explore: float, rng: random.Random, learn: bool,
                acted: tuple | None = None, verdict: dict | None = None) -> dict:
    reply, d, opt = acted if acted is not None else act(agent, ep, explore=explore, rng=rng)
    if verdict is None:
        verdict = judge.judge(ep["conversation"], ep["last"], reply)
    cat = (verdict or {}).get("分類")
    r = REWARD.get(cat)
    if learn and r is not None:
        agent.mind.learn(d, cat, bare=(opt[1] == ""), evidence=str((verdict or {}).get("根拠") or ""))
        agent.speaker.learn(d.intent, opt, r)
    return {"kind": ep["kind"], "expect": ep["expect"], "conversation": ep["conversation"], "last": ep["last"],
            "reply": reply, "intent": d.intent, "state": d.state, "form": list(opt), "judged": cat, "reward": r,
            "reason": (verdict or {}).get("理由")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--resume", action="store_true", help="continue from the saved agent (same conditions, more episodes)")
    ap.add_argument("--explore-start", type=float, default=0.5)
    ap.add_argument("--log", default="train_log.jsonl")
    ap.add_argument("--region-from", default="", help="start the region model from this saved state")
    ap.add_argument("--pieces", type=int, default=0, help="widen the speaker's heard pieces to the top K (keeps what was learned)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    agent = load_agent(OUT) if args.resume else build_agent()
    if args.region_from:
        agent.mind.rm.load_state_dict(torch.load(args.region_from))
    if args.pieces:
        agent.speaker.pieces = heard_pieces(caregiver_sentences(), args.pieces)
    judge = Judge()
    cost0 = judge.usage["list_cost_usd"]
    rng = random.Random(args.seed)
    eps = episodes(args.episodes, "train", args.seed)
    log = []
    t0 = time.time()
    with open(OUT / args.log, "w", encoding="utf-8") as f:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=8)
        B = 8   # judge 8 replies in parallel, then learn from them in order
        for b0 in range(0, len(eps), B):
            batch = eps[b0:b0 + B]
            explore = max(0.1, args.explore_start * (1 - b0 / max(1, len(eps))))
            acted = [act(agent, ep, explore=explore, rng=rng) for ep in batch]
            verdicts = list(pool.map(lambda t: judge.judge(t[0]["conversation"], t[0]["last"], t[1][0]), zip(batch, acted)))
            for j, (ep, a, v) in enumerate(zip(batch, acted, verdicts)):
                row = run_episode(agent, ep, judge, explore=explore, rng=rng, learn=True, acted=a, verdict=v)
                row["i"] = b0 + j
                log.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (b0 // B + 1) % 12 == 0:
                save_agent(agent, OUT)   # keep what was learned even if the run is cut
                recent = log[-96:]
                mr = sum((x["reward"] or 0) for x in recent) / len(recent)
                print(f"{len(log)} 直近96の平均報酬 {mr:.3f}  費用 {judge.usage['list_cost_usd'] - cost0:.3f}  {time.time() - t0:.0f}s", flush=True)
    save_agent(agent, OUT)
    by_kind = {}
    for k in sorted({x["kind"] for x in log}):
        rows = [x for x in log if x["kind"] == k]
        last = rows[len(rows) // 2:]
        by_kind[k] = {"n": len(rows), "late_mean_reward": round(sum((x["reward"] or 0) for x in last) / max(1, len(last)), 3),
                      "late_judged": dict(Counter(x["judged"] for x in last))}
    summary = {"episodes": len(log), "cost_usd": round(judge.usage["list_cost_usd"] - cost0, 4),
               "cost_total_usd": round(judge.usage["list_cost_usd"], 4), "by_kind": by_kind, "sec": round(time.time() - t0)}
    (OUT / args.log.replace("log", "summary").replace(".jsonl", ".json")).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
