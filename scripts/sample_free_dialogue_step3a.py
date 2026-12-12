"""Step 3A: 自由な自然文での対話サンプル（原則 1：数値に加えて実際の応答を併記する）。

評価データ・封印データは使わない。ここに書いた会話は、評価セットとは無関係の日常的な話題で新しく書いたもの。
各会話は空の対話状態から始め、利用者の発話を順に与えて応答と内部判断（状態・極性・規則）を記録する。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.eval_meta_v1 import GEN, ProtoMindRunner  # noqa: E402

DIALOGUES = {
    "ja_teach_then_ask": [
        "うちの近所のパン屋は、毎朝七時に開店します。ただし日曜日だけは休みです。",
        "そのパン屋は月曜日の朝に開いていますか。",
        "今日は日曜日です。パン屋は開いていますか。",
    ],
    "ja_subtype": [
        "モリスズメは森にすむ小鳥で、たいてい胸が茶色です。ただ、ハイイロモリスズメという種類だけは胸が灰色です。",
        "庭に一羽のモリスズメが来ました。胸は茶色ですか。",
        "よく見たら、その鳥はハイイロモリスズメでした。胸は茶色ですか。",
    ],
    "ja_smalltalk_unknown": [
        "こんにちは。今日はいい天気ですね。",
        "私の好きな果物は何だと思いますか。",
    ],
    "en_teach_then_ask": [
        "The community pool opens at nine every morning, but it stays closed whenever there is a thunderstorm.",
        "Is the pool open on a normal sunny morning?",
        "There's a thunderstorm right now. Is the pool open?",
    ],
    "en_subtype": [
        "Marsh lanterns are small reeds that glow faintly at night. One variety, the dim marsh lantern, never glows at all.",
        "I found a marsh lantern by the pond. Does it glow at night?",
        "Turns out it's a dim marsh lantern. Does it glow at night?",
    ],
    "en_smalltalk_unknown": [
        "Hi there! How are you doing today?",
        "What's my sister's name?",
    ],
    "ja_greet_backchannel": [
        "こんにちは。今日はいい天気ですね。",
        "ありがとう、助かりました。",
        "最近どうですか。",
    ],
    "en_greet_backchannel": [
        "Hi there! How are you doing today?",
        "Thanks, that helps a lot.",
        "Nice weather today, isn't it?",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reading-extractor", default="runs/reading_extractor_v4w/ckpt_step_2400.pt")
    ap.add_argument("--speech-realizer", default="runs/speech_realizer_v3g/speech_realizer.pt")
    ap.add_argument("--out", default="runs/step3a_eval/free_dialogue_samples.json")
    ap.add_argument("--matcher", default="runs/cross_matcher_v4_iter5/atomic_matcher.pt")
    args = ap.parse_args()
    runner = ProtoMindRunner(
        ROOT / "runs/stage8_pm_v7_2_s2c", ROOT / args.matcher, "hybrid",
        ROOT / args.reading_extractor, ROOT / "runs/morph/morph_paradigms.json", 0.70,
        ROOT / args.speech_realizer, None,
    )
    agent = runner.agent
    agent.metacog.set_eval_frozen(True)
    out = {"config": {"reading_extractor": args.reading_extractor, "speech_realizer": args.speech_realizer,
                      "matcher": args.matcher, "tau": 0.70, "greedy": True},
           "dialogues": {}}
    for name, turns in DIALOGUES.items():
        runner.reset_and_load({"prose": [], "lang": "ja" if name.startswith("ja") else "en", "id": name}, [])
        log = []
        for u in turns:
            agent.core.knowledge.last_sensor_packet = None
            reply, tb = agent.respond(u, n_candidates=GEN["n_candidates"], temperature=GEN["temperature"],
                                      max_new_tokens=GEN["max_new_tokens"])
            log.append({"user": u, "reply": reply, "state": int(tb.epistemic_state), "polarity": int(tb.polarity),
                        "unknown_kind": tb.unknown_kind, "rule": tb.rule_id})
            pkt = getattr(agent.core.knowledge, "last_sensor_packet", None)
            if pkt is not None:
                log[-1]["sensor"] = {"p_unr": round(float(pkt.p_unr), 3), "cross_entity_hit": float(pkt.cross_entity_hit),
                                     "is_direct_hit": float(pkt.is_direct_hit)}
            print(f"[{name}] U: {u}\n    A: {reply}  (state={tb.epistemic_state} pol={tb.polarity} uk={tb.unknown_kind} rule={tb.rule_id})", flush=True)
        out["dialogues"][name] = log
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
