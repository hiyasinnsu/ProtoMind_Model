"""Measure conversational coherence ("意味が通るか") over 10-turn DeepSeek chats.

Runs 3 free everyday 10-turn conversations + 1 probe 10-turn conversation against a
trained UnifiedProtoMindChat checkpoint (`runs/stage4_pm_l4_v3`), and scores EVERY
model turn via an independent DeepSeek JSON judge with 4 strictly separated categories:
  - 自然に通る
  - 部分的に通る
  - 意味が通らない
  - 判定不能 (API/parse/schema failures kept strictly separate)

Writes:
  - <model-dir>/coherence_10turn_report.json
  - <model-dir>/coherence_10turn_transcripts.md
  - runs/judge/coherence_eval_usage.json (CAP_USD = 0.15)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.caregiver_env import OPENCODE_ENDPOINT, validate_caregiver_model  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402

MODEL = "deepseek-v4.1-flash"
USAGE_PATH = ROOT / "runs" / "judge" / "coherence_eval_usage.json"
CAP_USD = 0.15

VERDICTS = ("自然に通る", "部分的に通る", "意味が通らない", "判定不能")

PARTNER_FREE = [
    "あなたは自然な日本語で会話する気さくな友人です（丁寧語中心）。天気、季節、食べ物、散歩、読書、旅行など日常の話題で、1回に1〜2文で短く話しかけ、相手の返事に合わせて10ターン会話を続けてください。テストや尋問の口調は避け、あなたの発話だけを出力してください。",
    "あなたは自然な日本語で話す親しい友達です（くだけたタメ口）。最近の出来事、趣味、好きな食べ物、動物や街のことなどを1回に1〜2文で話し、相手の返事を踏まえて自然に会話を広げて10ターン続けてください。あなたの発話だけを出力してください。",
    "あなたは落ち着いた大人の話し相手です（です・ます調）。カフェや公園、季節の行事、生き物などの身近なテーマを1回に1〜2文で投げかけ、相手の返答を受け止めて10ターン自然にやり取りしてください。あなたの発話だけを出力してください。",
    "あなたは料理や食べ歩きが好きな気さくな知人です。家庭料理、ランチ、カフェ、季節の食材などをテーマに、1回1〜2文で相手に合わせて自然な雑談を続けてください。あなたの発話だけを出力してください。",
    "あなたは本屋巡りや映画鑑賞が趣味の落ち着いた話し相手です。最近読んだ本、観たい映画、休日の過ごし方などを1回1〜2文で自然に話し合いましょう。あなたの発話だけを出力してください。",
    "あなたは旅行や温泉・電車旅が好きな明るい友だちです。行ってみたい場所、旅先の思い出、季節の景色などを1回1〜2文で気さくにやり取りしてください。あなたの発話だけを出力してください。",
    "あなたは犬や猫などの動物や自然が好きな優しい話し相手です。ペット、動物園、公園の自然、季節の花などについて1回1〜2文で楽しく会話してください。あなたの発話だけを出力してください。",
    "あなたは音楽やラジオ・スポーツ観戦が好きな同僚です。好きな曲、運動、休日のリラックス方法などを1回1〜2文で自然な敬語またはタメ口で話してください。あなたの発話だけを出力してください。",
    "あなたは朝の生活習慣や健康・天気の話題が得意なご近所さんです。睡眠、朝のコーヒー、買い物の話など身近な雑談を1回1〜2文で続けてください。あなたの発話だけを出力してください。",
    "あなたは文房具や写真・工作などものづくりが好きな友だちです。普段使っている道具やちょっとした工夫、最近の楽しかったことを1回1〜2文で話し合ってください。あなたの発話だけを出力してください。",
]

PARTNER_PROBE = (
    "あなたは自然な日本語の日常会話の中で、さりげなく記憶や思考力も確かめる話し相手です。"
    "会話の中で自然に次の4つを混ぜてください：\n"
    "1) 動物や身近なものの特徴・分類を1つ教える。\n"
    "2) 数ターンあとに、教えたことや分類から分かることを質問する。\n"
    "3) 一度は、会話で一度も触れていない架空または未知のことを質問する。\n"
    "4) 一度は、さっき教えたことと反対のことを言ってみる。\n"
    "1回に1〜2文、あなたの発話だけを自然に出力してください。"
)

JUDGE_SYSTEM = (
    "あなたは日本語会話の評価者です。会話履歴と直前の相手の発言を踏まえ、モデルの返答が会話として意味が通っているかを厳密に判定してください。\n"
    "次の3分類から必ず1つ選び、JSONのみを出力してください：\n"
    "- 自然に通る: 日本語として自然で、直前の発言や会話の流れに沿った意味の通る返答になっている。\n"
    "- 部分的に通る: 日本語としてはおおむね理解でき話題とも無関係ではないが、やや不自然・話題のズレ・軽い繰り返しがある。\n"
    "- 意味が通らない: 文として意味をなさない、文字化け・造語・支離滅裂、または直前の発言と全くかみ合っていない。\n"
    '出力形式: {"verdict": "自然に通る|部分的に通る|意味が通らない", "reason": "短い理由"}'
)


def _call_deepseek(
    messages: list[dict],
    usage: dict,
    *,
    temperature: float = 0.75,
    max_tokens: int = 180,
    json_mode: bool = False,
    cap_usd: float = CAP_USD,
) -> str | None:
    if usage["list_cost_usd"] >= cap_usd:
        raise RuntimeError("coherence eval cost cap reached")
    body_obj: dict = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking": {"type": "disabled"},
    }
    if json_mode:
        body_obj["response_format"] = {"type": "json_object"}
    payload = json.dumps(body_obj).encode("utf-8")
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
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp_json = json.loads(resp.read().decode("utf-8"))
            u = resp_json.get("usage") or {}
            cost = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            usage["calls"] += 1
            if isinstance(cost, (int, float)):
                usage["list_cost_usd"] += float(cost)
            return str(((resp_json.get("choices") or [{}])[0].get("message") or {}).get("content", "")).strip()
        except Exception:
            usage["api_error"] += 1
            time.sleep(2 * (attempt + 1))
    return None


def _judge_turn(
    history_pairs: list[tuple[str, str]],
    partner_utt: str,
    model_reply: str,
    usage: dict,
    cap_usd: float = CAP_USD,
) -> tuple[str, str]:
    if not model_reply.strip():
        return "意味が通らない", "空応答"
    hist_lines = []
    for u, a in history_pairs[-5:]:
        hist_lines.append(f"相手: {u}")
        hist_lines.append(f"モデル: {a}")
    hist_str = "\n".join(hist_lines) if hist_lines else "（なし）"
    prompt = f"これまでの会話:\n{hist_str}\n\n直前の相手の発言: {partner_utt}\nモデルの返答: {model_reply}"
    raw = _call_deepseek(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        usage,
        temperature=0.0,
        max_tokens=160,
        json_mode=True,
        cap_usd=cap_usd,
    )
    if raw is None:
        return "判定不能", "APIエラー"
    try:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        obj = json.loads(m.group(0) if m else raw)
        verdict = str(obj.get("verdict", "")).strip()
        reason = str(obj.get("reason", "")).strip()
        if verdict not in ("自然に通る", "部分的に通る", "意味が通らない"):
            return "判定不能", f"不正カテゴリ: {verdict}"
        return verdict, reason
    except Exception as exc:
        return "判定不能", f"JSON解析失敗: {exc}"


def _summarize(verdicts: list[str]) -> dict:
    cnt = Counter(verdicts)
    valid = cnt["自然に通る"] + cnt["部分的に通る"] + cnt["意味が通らない"]
    total = len(verdicts)
    strict = round(cnt["自然に通る"] / valid, 4) if valid > 0 else None
    broad = round((cnt["自然に通る"] + cnt["部分的に通る"]) / valid, 4) if valid > 0 else None
    return {
        "total_turns": total,
        "judged_valid": valid,
        "counts": {k: cnt.get(k, 0) for k in VERDICTS},
        "strict_rate": strict,
        "broad_rate": broad,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/stage4_pm_l4_v3")
    ap.add_argument("--free-sessions", "--n-free", dest="free_sessions", type=int, default=3)
    ap.add_argument("--probe-sessions", "--n-probe", dest="probe_sessions", type=int, default=1)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--cap-usd", type=float, default=CAP_USD)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    if not os.environ.get("OPENCODE_API_KEY"):
        raise RuntimeError("OPENCODE_API_KEY is not set")
    validate_caregiver_model(MODEL)

    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    usage = {"calls": 0, "api_error": 0, "list_cost_usd": 0.0, "cap_usd": args.cap_usd}

    model_dir = ROOT / args.model_dir
    agent = UnifiedProtoMindChat.load(model_dir)

    sessions_cfg: list[tuple[str, int, str]] = []
    for i in range(args.free_sessions):
        sessions_cfg.append(("free", i + 1, PARTNER_FREE[i % len(PARTNER_FREE)]))
    for i in range(args.probe_sessions):
        sessions_cfg.append(("probe", i + 1, PARTNER_PROBE))

    all_sessions: list[dict] = []
    verdicts_by_mode: dict[str, list[str]] = {"free": [], "probe": [], "all": []}

    for mode, idx, sys_prompt in sessions_cfg:
        agent.reset_conversation(clear_memory=True)
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "（会話を始めてください）"}]
        hist_pairs: list[tuple[str, str]] = []
        turn_logs: list[dict] = []
        sess_verdicts: list[str] = []

        for t in range(1, args.turns + 1):
            partner = _call_deepseek(msgs, usage, temperature=0.8, max_tokens=160, cap_usd=args.cap_usd)
            if not partner:
                break
            reply, tb = agent.respond(partner, n_candidates=3, temperature=0.55, max_new_tokens=96)
            verdict, reason = _judge_turn(hist_pairs, partner, reply, usage, cap_usd=args.cap_usd)
            sess_verdicts.append(verdict)
            verdicts_by_mode[mode].append(verdict)
            verdicts_by_mode["all"].append(verdict)

            turn_logs.append({
                "turn": t,
                "user": partner,
                "reply": reply,
                "thought_tuple": list(tb.to_discrete_tuple()),
                "verdict": verdict,
                "reason": reason,
            })
            hist_pairs.append((partner, reply))
            msgs.append({"role": "assistant", "content": partner})
            msgs.append({"role": "user", "content": reply or "……"})
            print(f"[{mode}#{idx} T{t}/{args.turns}] {verdict} | U:{partner[:24]} -> M:{reply[:30]}", flush=True)

        all_sessions.append({
            "mode": mode,
            "session_index": idx,
            "summary": _summarize(sess_verdicts),
            "turns": turn_logs,
        })

    USAGE_PATH.write_text(json.dumps(usage, indent=1), encoding="utf-8")

    report = {
        "model_dir": args.model_dir,
        "tag": args.tag or "10turn",
        "turns_per_session": args.turns,
        "overall": _summarize(verdicts_by_mode["all"]),
        "free": _summarize(verdicts_by_mode["free"]),
        "probe": _summarize(verdicts_by_mode["probe"]),
        "sessions": [{"mode": s["mode"], "session_index": s["session_index"], "summary": s["summary"]} for s in all_sessions],
        "cost_usd": round(usage["list_cost_usd"], 4),
    }
    sfx = f"_{args.tag}" if args.tag else "_10turn"
    (model_dir / f"coherence{sfx}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# Coherence Measurement ({report['tag']}, `{args.model_dir}`)",
        "",
        f"- **Overall** ({report['overall']['judged_valid']}/{report['overall']['total_turns']} valid, unjudged={report['overall']['counts']['判定不能']}): "
        f"厳密（自然に通る）= **`{report['overall']['strict_rate']}`** / 広義（自然＋部分的）= **`{report['overall']['broad_rate']}`**",
        f"- **Free** ({report['free']['judged_valid']}/{report['free']['total_turns']} valid): "
        f"厳密 = **`{report['free']['strict_rate']}`** / 広義 = **`{report['free']['broad_rate']}`** / counts={report['free']['counts']}",
        f"- **Probe** ({report['probe']['judged_valid']}/{report['probe']['total_turns']} valid): "
        f"厳密 = **`{report['probe']['strict_rate']}`** / 広義 = **`{report['probe']['broad_rate']}`** / counts={report['probe']['counts']}",
        f"- API Cost: `${report['cost_usd']:.4f}`",
    ]
    for s in all_sessions:
        md += ["", f"## {s['mode']} #{s['session_index']} (strict={s['summary']['strict_rate']}, broad={s['summary']['broad_rate']})"]
        for tr in s["turns"]:
            md.append(f"- **T{tr['turn']}** User: {tr['user']}")
            md.append(f"  - ProtoMind: {tr['reply']}  *(Thought={tr['thought_tuple']}, **{tr['verdict']}**: {tr['reason']})*")

    (model_dir / f"coherence{sfx}_transcripts.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
