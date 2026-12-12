"""Step 3A 後半診断: 能動的質問 (active_question) ケースのターン単位トレース。

評価と同一構成（完全素 greedy・SR3e・v4v・m4i5@0.70・epistemic_gate_step3a 自動読込）で各ターンについて
  - 対話ターンの読解抽出結果（props）
  - core.step ごとの ThoughtBox と EpistemicSensorPacket（主要特徴）とゲート確率
  - 焦点 ThoughtBox・発話器入力・最終応答・採点
を記録する。モデル本体は変更しない（観測のみ）。封印ファイルには触れない。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.eval_meta_v1 import GEN, ProtoMindRunner, score_meta_turn, score_internal_turn  # noqa: E402
from models.conceptual_loop import EPISTEMIC_ACT_NAMES  # noqa: E402
from scripts.eval_small_world_meta import normalize_small_world_doc  # noqa: E402

PKT_KEYS = (
    "pos_same", "pos_ent", "pos_neg_rel", "pos_exc_rel", "neg_same", "neg_ent", "p_unr", "depth_norm",
    "is_direct_hit", "is_hearsay", "is_episodic_entity", "has_same_utt_episodic_entity", "has_direct_isa",
    "has_winning_claim", "sub_same", "sub_ent", "sub_neg", "sub_exc", "sub_unr", "sub_opposes_parent",
    "sub_via_direct_isa", "sub_via_same_utt_episodic", "sub_via_trait_only", "has_exact_excluded_subtype",
    "has_any_chat_neg_isa", "has_condition_rule", "condition_exclusive", "c_eff_same", "c_eff_ent", "c_eff_neg",
    "c_eff_exc", "c_unr", "c_subj_compat", "a_eff_same", "a_eff_ent", "a_eff_neg", "a_eff_exc", "a_unr",
    "a_subj_compat", "top_subtype_name", "condition_inquiry_text", "condition_evidence_text",
    "condition_obs_turns", "p0_1_filtered_candidates",
)


def _r(x: Any) -> Any:
    return round(x, 3) if isinstance(x, float) else x


def _tb_dict(tb: Any, reg: Any) -> dict[str, Any]:
    def nm(cid: Any) -> str:
        return reg.concept_name(cid) if cid is not None else ""
    return {
        "act": int(tb.speech_act), "st": int(tb.epistemic_state), "pol": int(tb.polarity),
        "uk": tb.unknown_kind, "ent": nm(tb.entity_id), "el": tb.surface_element,
        "inq_ent": nm(tb.inquiry_entity_id), "inq_text": tb.inquiry_text, "ev": tb.evidence_text[:120],
        "conf": _r(float(tb.confidence)), "rule": tb.rule_id,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_jpn_v2/small_world_val2.jsonl")
    ap.add_argument("--axis", default="active_question")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-realizer", action="store_true")
    ap.add_argument("--reading-extractor", default="runs/reading_extractor_v4v/ckpt_step_2770.pt")
    ap.add_argument("--speech-realizer", default="runs/speech_realizer_v3e/speech_realizer.pt")
    args = ap.parse_args()
    if "val3" in args.data or "meta_eval_v1" in args.data:
        raise SystemExit("sealed file refused")

    doc, _ = normalize_small_world_doc(ROOT / args.data)
    runner = ProtoMindRunner(
        ROOT / "runs/stage8_pm_v7_2_s2c", ROOT / "runs/cross_matcher_v4_iter5/atomic_matcher.pt", "hybrid",
        ROOT / args.reading_extractor, ROOT / "runs/morph/morph_paradigms.json", 0.70,
        None if args.no_realizer else ROOT / args.speech_realizer, None,
    )
    agent = runner.agent
    agent.metacog.set_eval_frozen(True)
    know = agent.core.knowledge

    cap: dict[str, Any] = {}
    orig_extract = agent._extract_turn_props_with_mode
    orig_step = agent.core.step

    def ext(*a: Any, **k: Any) -> Any:
        props = orig_extract(*a, **k)
        reg = agent.core.registry  # reset_and_load で差し替わるため毎回取り直す
        cap["props"] = [
            {"act": int(p.speech_act), "ent": reg.concept_name(p.entity_id) if p.entity_id is not None else "",
             "el": p.element_id,
             "tgt": reg.concept_name(p.target_entity_id) if p.target_entity_id is not None else "",
             "surf": p.surface_element, "sf": p.source_frame, "cobs": bool(p.is_condition_obs),
             "pol": int(getattr(p, "polarity", 0)), "cond": p.condition_text, "csubj": p.condition_subject,
             "raw": (p.raw_text or "")[:100]}
            for p in props
        ]
        cap["steps"] = []
        return props

    def step(p: Any, *a: Any, **k: Any) -> Any:
        know.last_sensor_packet = None
        tb = orig_step(p, *a, **k)
        reg = agent.core.registry
        pkt = know.last_sensor_packet
        rec: dict[str, Any] = {"tb": _tb_dict(tb, reg)}
        if pkt is not None:
            d = dataclasses.asdict(pkt)
            rec["pkt"] = {kk: _r(d[kk]) for kk in PKT_KEYS if d.get(kk) not in (0.0, "", [], 0, None)}
            act, probs = agent.metacog.decide_epistemic_action(pkt)
            rec["gate"] = EPISTEMIC_ACT_NAMES[act]
            rec["gate_p"] = [round(x, 3) for x in probs]
        cap.setdefault("steps", []).append(rec)
        return tb

    agent._extract_turn_props_with_mode = ext  # type: ignore[assignment]
    agent.core.step = step  # type: ignore[assignment]

    out_rows = []
    for d in doc["domains"]:
        for case in d["cases"]:
            if args.axis and case["axis"] != args.axis:
                continue
            runner.set_case(case)
            runner.reset_and_load(d, list(d["prose"]) + list(case.get("extra_prose", [])))
            turns = []
            for turn in case["turns"]:
                cap.clear()
                reply, tb = agent.respond(turn["prompt"], n_candidates=GEN["n_candidates"], temperature=GEN["temperature"], max_new_tokens=GEN["max_new_tokens"])
                g = score_meta_turn(turn, reply or "", d["lang"], forms=d.get("forms"))
                turns.append({
                    "prompt": turn["prompt"], "exp": turn["expected_behavior"], "reply": reply,
                    "surface_ok": bool(g["ok"]), "reason": g["reason"],
                    "internal_ok": score_internal_turn(turn, tb.epistemic_state, tb.polarity),
                    "focus": _tb_dict(tb, agent.core.registry), "props": cap.get("props", []), "steps": cap.get("steps", []),
                })
            out_rows.append({"id": case["id"], "item": case["item"], "lang": d["lang"], "turns": turns})
            print(case["id"], [(t["surface_ok"], t["reason"]) for t in turns], flush=True)
    Path(args.out).write_text(json.dumps(out_rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
