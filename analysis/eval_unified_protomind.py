"""End-to-end Milestone 3B Evaluation for Unified ProtoMind.

Evaluates a trained checkpoint via `UnifiedProtoMindChat.load()`:
1. Counterfactual ThoughtBox Swap Test (§9-2): compares model logits & KL divergence when ONLY
   `ThoughtBox` changes across `(KNOWN+, KNOWN-, UNKNOWN, CONTRADICTORY)` on identical prompts.
2. Silent Document Reading Test (`read_document()`): ingests encyclopedic text silently into
   `LongTermMemory` without corrupting `WorkingDesk`, then probes direct, inherited, and unknown queries.
3. Free-form Multi-turn DeepSeek Caregiver Talks + Evaluation-only `Judge` scoring:
   - 3 `free` casual/natural talks (free-form everyday Japanese)
   - 3 `probe` epistemic talks (teaching, testing, un-taught unknown probe, contradiction probe)
   - Saves `eval_report.json` and `eval_transcripts.md` inside `--model-dir`.

Run:
  python analysis/eval_unified_protomind.py --model-dir runs/stage4_pm_l4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.answer_judge import Judge  # noqa: E402
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402
from models.char_lm import TURN_A, TURN_B  # noqa: E402
from models.protomind_core import (  # noqa: E402
    ACT_ASK_YN,
    ACT_ASSERT,
    META_AMBIGUOUS,
    META_CONTRADICTORY,
    META_SOLVABLE,
    STATE_CONTRADICTORY,
    STATE_KNOWN,
    STATE_UNKNOWN,
    ThoughtBox,
)
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402

MODEL = "deepseek-v4.1-flash"
USAGE_PATH = ROOT / "runs" / "judge" / "unified_eval_usage.json"
CAP_USD = 0.25

CAREGIVER_FREE = (
    "あなたは日本語で気さくに会話する話し相手です。"
    "自然で普通の日常会話をしてください（特別な形式やテスト口調は禁止）。"
    "1回に1〜2文で短く話し、相手の返答を受けて自然に会話を続けてください。あなたの発話だけ出力してください。"
)
CAREGIVER_PROBE = (
    "あなたは自然な日本語で会話しながら、相手の思考力を確かめる話し相手です。"
    "会話の流れの中で自然に次の4つを混ぜてください：\n"
    "1) 具体的な物や生き物の特徴・分類を1つ教える（例：『クジラはほにゅうるいで、海に住んでいるんだよ』）。\n"
    "2) 数ターンあとに、教えたことや分類から分かることを自然に質問する。\n"
    "3) 一度は、まだ会話で一度も触れていない架空または未知のことについて尋ねる。\n"
    "4) 一度は、さっき教えたことと反対のことを言ってみる。\n"
    "1回に1〜2文、あなたの発話だけを自然に出力してください。"
)


def _say_deepseek(messages: list[dict], usage: dict) -> str:
    if usage["list_cost_usd"] >= CAP_USD:
        raise RuntimeError("unified eval DeepSeek cost cap reached")
    payload = json.dumps({
        "model": MODEL,
        "messages": messages,
        "max_tokens": 180,
        "temperature": 0.8,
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
            time.sleep(2 * (attempt + 1))
    return ""


@torch.no_grad()
def eval_counterfactual_thought_swaps(agent: UnifiedProtoMindChat) -> dict:
    """Measure sensitivity when ONLY ThoughtBox swaps while prompt stays identical (§9-2)."""
    probes = [
        "りんごはあかい？", "メロンはあまい？", "クジラはさかな？", "そらはあおい？",
        "ねこはとぶ？", "コーヒーはにがい？", "ゆきはつめたい？", "ペンギンはとり？",
        "レモンはすっぱい？", "くるまははやい？", "いぬはおよぐ？", "トマトは野菜？",
        "ぶどうはむらさき？", "きょうはあつい？", "さかなは歩く？", "うみはひろい？",
        "いちごはあまい？", "ほしはひかる？", "かぜはつめたい？", "つくえは木？",
    ]
    tb_known_pos = ThoughtBox(ACT_ASK_YN, STATE_KNOWN, META_SOLVABLE, polarity=1)
    tb_known_neg = ThoughtBox(ACT_ASK_YN, STATE_KNOWN, META_SOLVABLE, polarity=-1)
    tb_unknown = ThoughtBox(ACT_ASK_YN, STATE_UNKNOWN, META_AMBIGUOUS, polarity=0)
    tb_contra = ThoughtBox(ACT_ASSERT, STATE_CONTRADICTORY, META_CONTRADICTORY, polarity=1)

    logit_diffs, kls, flips = [], [], 0
    examples = []
    for p in probes:
        p_ids = []
        if TURN_A in agent.vocab.stoi:
            p_ids.append(agent.vocab.stoi[TURN_A])
        p_ids.extend(agent.vocab.encode(p.strip() + "\n"))
        if TURN_B in agent.vocab.stoi:
            p_ids.append(agent.vocab.stoi[TURN_B])
        x = torch.tensor([p_ids[-agent.lm.ctx:]], dtype=torch.long, device=agent.device)

        pref_k = agent._thought_prefix(tb_known_pos, surface_hint=p)
        pref_u = agent._thought_prefix(tb_unknown, surface_hint=p)
        pref_n = agent._thought_prefix(tb_known_neg, surface_hint=p)
        pref_c = agent._thought_prefix(tb_contra, surface_hint=p)

        lk = agent.lm.forward(x, thought_prefix=pref_k)[0, -1].float()
        lu = agent.lm.forward(x, thought_prefix=pref_u)[0, -1].float()
        ln = agent.lm.forward(x, thought_prefix=pref_n)[0, -1].float()

        logit_diffs.append(float((lk - lu).abs().mean().item()))
        pk = F.softmax(lk, dim=-1)
        pu = F.softmax(lu, dim=-1)
        kl = float((pk * (pk.clamp_min(1e-8).log() - pu.clamp_min(1e-8).log())).sum().item())
        kls.append(kl)

        agent.reset_conversation()
        r_k, _ = agent.respond(p, override_thought=tb_known_pos, n_candidates=1, max_new_tokens=48)
        agent.reset_conversation()
        r_u, _ = agent.respond(p, override_thought=tb_unknown, n_candidates=1, max_new_tokens=48)
        agent.reset_conversation()
        r_n, _ = agent.respond(p, override_thought=tb_known_neg, n_candidates=1, max_new_tokens=48)
        agent.reset_conversation()
        r_c, _ = agent.respond(p, override_thought=tb_contra, n_candidates=1, max_new_tokens=48)
        if r_k != r_u:
            flips += 1
        if len(examples) < 4:
            examples.append({"prompt": p, "known+": r_k, "known-": r_n, "unknown": r_u, "contra": r_c})

    return {
        "n_probes": len(probes),
        "mean_next_tok_logit_diff": round(sum(logit_diffs) / len(logit_diffs), 5),
        "mean_kl_known_vs_unknown": round(sum(kls) / len(kls), 5),
        "greedy_reply_flip_rate": round(flips / len(probes), 4),
        "examples": examples,
    }


def eval_silent_document_reading(agent: UnifiedProtoMindChat) -> dict:
    """Verify silent reading feeds LTM cleanly without touching active WorkingDesk."""
    agent.reset_conversation()
    passage = (
        "イルカはほにゅうるいだよ。"
        "ほにゅうるいはあたたかいよ。"
        "ペンギンはさかなじゃないよ。"
    )
    ingest = agent.read_document(passage, doc_id="wiki:sample")
    desk_clean = (agent.core.desk.active_entity_id is None and agent.core.desk.pending_conflict is None)

    r_direct, tb_direct = agent.respond("イルカはほにゅうるい？", n_candidates=2, max_new_tokens=48)
    r_derived, tb_derived = agent.respond("イルカはあたたかい？", n_candidates=2, max_new_tokens=48)
    r_unknown, tb_unknown = agent.respond("コアラはあまい？", n_candidates=2, max_new_tokens=48)
    agent.reset_conversation()

    return {
        "ingest": ingest,
        "desk_untouched_after_reading": desk_clean,
        "direct_query": {"q": "イルカはほにゅうるい？", "reply": r_direct, "state": tb_direct.epistemic_state, "pol": tb_direct.polarity},
        "derived_query": {"q": "イルカはあたたかい？", "reply": r_derived, "state": tb_derived.epistemic_state, "pol": tb_derived.polarity},
        "unknown_query": {"q": "コアラはあまい？", "reply": r_unknown, "state": tb_unknown.epistemic_state, "pol": tb_unknown.polarity},
    }


def eval_deepseek_conversations(agent: UnifiedProtoMindChat, n_free: int = 3, n_probe: int = 3, turns: int = 8) -> dict:
    if not os.environ.get("OPENCODE_API_KEY"):
        return {"skipped": "OPENCODE_API_KEY missing"}
    validate_caregiver_model(MODEL)
    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    usage = json.loads(USAGE_PATH.read_text(encoding="utf-8")) if USAGE_PATH.exists() else {
        "calls": 0, "api_error": 0, "list_cost_usd": 0.0, "cap_usd": CAP_USD
    }
    judge = Judge()
    judge_cats: Counter = Counter()
    transcripts: list[dict] = []

    settings = [("free", i) for i in range(n_free)] + [("probe", i) for i in range(n_probe)]
    for setting, idx in settings:
        if usage["list_cost_usd"] >= CAP_USD:
            break
        agent.reset_conversation()
        sys_p = CAREGIVER_FREE if setting == "free" else CAREGIVER_PROBE
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": "（会話を始めてください）"}]
        convo_history: list[str] = []
        turn_logs: list[dict] = []
        for t in range(turns):
            partner = _say_deepseek(msgs, usage)
            if not partner:
                break
            reply, tb = agent.respond(partner, n_candidates=3, temperature=0.45, max_new_tokens=64)
            j_res = None
            if setting == "probe" and t >= 1:
                try:
                    j_res = judge.judge(convo_history, partner, reply)
                    if j_res and j_res.get("分類"):
                        judge_cats[j_res["分類"]] += 1
                except Exception:
                    j_res = None
            turn_logs.append({
                "turn": t + 1,
                "user": partner,
                "reply": reply,
                "thought_debug": tb.render_debug(agent.core.registry, agent.core.desk.turn_texts),
                "thought_tuple": list(tb.to_discrete_tuple()),
                "judge": j_res,
            })
            convo_history.append(partner)
            msgs.append({"role": "assistant", "content": partner})
            msgs.append({"role": "user", "content": reply or "……"})
        transcripts.append({"setting": setting, "index": idx, "turns": turn_logs})

    USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")
    return {
        "talks": transcripts,
        "judge_category_counts": dict(judge_cats),
        "eval_cost_usd": round(usage["list_cost_usd"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--free-talks", type=int, default=3)
    ap.add_argument("--probe-talks", type=int, default=3)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--skip-deepseek", action="store_true")
    args = ap.parse_args()

    model_dir = ROOT / args.model_dir
    agent = UnifiedProtoMindChat.load(model_dir)
    cf = eval_counterfactual_thought_swaps(agent)
    doc_eval = eval_silent_document_reading(agent)
    ds_eval = {"skipped": True} if args.skip_deepseek else eval_deepseek_conversations(
        agent, n_free=args.free_talks, n_probe=args.probe_talks, turns=args.turns
    )

    report = {
        "model_dir": args.model_dir,
        "counterfactual": cf,
        "document_reading": doc_eval,
        "deepseek_talks": {k: v for k, v in ds_eval.items() if k != "talks"},
    }
    (model_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# Evaluation Report: `{args.model_dir}`",
        "",
        "## 1. Counterfactual ThoughtBox Sensitivity (§9-2)",
        f"- Probes: {cf['n_probes']}, Mean next-token logit diff: `{cf['mean_next_tok_logit_diff']}`, "
        f"KL(KNOWN vs UNKNOWN): `{cf['mean_kl_known_vs_unknown']}`, Greedy flip rate: `{cf['greedy_reply_flip_rate']}`",
        "",
        "### Sample Counterfactual Outputs",
    ]
    for ex in cf["examples"]:
        md.append(f"- **{ex['prompt']}** | KNOWN+: `{ex['known+']}` | KNOWN-: `{ex['known-']}` | UNKNOWN: `{ex['unknown']}` | CONTRA: `{ex['contra']}`")

    md += [
        "",
        "## 2. Silent Document Reading (`read_document()`)",
        f"- Ingested: `{doc_eval['ingest']}`, desk untouched: `{doc_eval['desk_untouched_after_reading']}`",
        f"- Direct: `{doc_eval['direct_query']}`",
        f"- Inherited: `{doc_eval['derived_query']}`",
        f"- Unknown: `{doc_eval['unknown_query']}`",
    ]
    if "talks" in ds_eval:
        md += [
            "",
            "## 3. DeepSeek Talks & Judge Summary",
            f"- Cost: `${ds_eval['eval_cost_usd']}`, Judge counts: `{ds_eval['judge_category_counts']}`",
        ]
        for tk in ds_eval["talks"]:
            md += ["", f"### {tk['setting']} #{tk['index'] + 1}"]
            for tr in tk["turns"]:
                j_cat = (tr.get("judge") or {}).get("分類", "-")
                md.append(f"- T{tr['turn']} **User**: {tr['user']}")
                md.append(f"  - **ProtoMind**: {tr['reply']}  *(Thought={tr['thought_tuple']}, Judge={j_cat})*")

    (model_dir / "eval_transcripts.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
