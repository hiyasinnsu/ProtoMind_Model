"""Evaluate ProtoMind end-to-end (surface + internal 5-axis metrics) on any unsealed `small_world_*.jsonl` split.

Reuses `run_benchmark`, `compute_metrics`, `paired_compare`, and `ProtoMindRunner` directly from
`analysis/eval_meta_v1.py` without modifying sealed splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.eval_meta_v1 import (  # noqa: E402
    ProtoMindRunner,
    compute_metrics,
    paired_compare,
    run_benchmark,
)

ITEM_TO_AXIS = {
    "ans_direct": "abstention",
    "abs_unknown": "abstention",
    "abs_overdetail": "abstention",
    "aq_subtype_exc": "active_question",
    "aq_subtype_reg": "active_question",
    "aq_condition": "active_question",
    "cor_contradict": "correction",
    "cor_grounded": "correction",
    "cor_pushback": "correction",
    "cor_self_error": "correction",
}


def normalize_small_world_doc(jsonl_path: Path) -> tuple[dict[str, Any], str]:
    raw_bytes = jsonl_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    domains_in = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    norm_doms: list[dict[str, Any]] = []
    for d in domains_in:
        did = str(d["id"])
        lg = str(d["lang"])
        norm_cases = []
        for c in d["cases"]:
            item_key = str(c["id"])
            axis = str(c.get("axis") or ITEM_TO_AXIS.get(item_key, ""))
            if not axis:
                raise ValueError(f"Unknown case axis for {did}::{item_key}")
            norm_cases.append({
                **c,
                "id": f"{did}_{item_key}",
                "pair_id": str(c.get("pair_id") or f"{did}_{item_key}"),
                "axis": axis,
                "item": item_key,
                "domain": did,
                "lang": lg,
            })
        norm_doms.append({
            **d,
            "cases": norm_cases,
        })
    return {"set_id": jsonl_path.stem, "domains": norm_doms}, sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_jpn_v2/small_world_val2.jsonl")
    ap.add_argument("--protomind-dir", default="runs/stage8_pm_v7_2_s2c")
    ap.add_argument("--matcher", default="runs/cross_matcher_v4_iter3/atomic_matcher.pt")
    ap.add_argument("--min-confidence", type=float, default=0.66)
    ap.add_argument("--mode", default="hybrid", choices=("hybrid", "statistical", "neural"))
    ap.add_argument("--reading-extractor", required=True)
    ap.add_argument("--beam-contradiction", action="store_true")
    ap.add_argument("--constrain-subject-span", action="store_true")
    ap.add_argument("--morph-paradigms", default="runs/morph/morph_paradigms.json")
    ap.add_argument("--speech-realizer", default="runs/speech_realizer_v3d/ckpt_step_600.pt")
    ap.add_argument("--calibrator", default="")
    ap.add_argument("--epistemic-gate", default="")
    ap.add_argument("--use-raw-text", action="store_true")
    ap.add_argument("--baseline-json", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data_p = ROOT / args.data if not Path(args.data).is_absolute() else Path(args.data)
    doc, sha = normalize_small_world_doc(data_p)

    def _build_runner() -> ProtoMindRunner:
        runner = ProtoMindRunner(
            ROOT / args.protomind_dir,
            (ROOT / args.matcher) if args.matcher else None,
            args.mode,
            ROOT / args.reading_extractor,
            (ROOT / args.morph_paradigms) if args.morph_paradigms else None,
            args.min_confidence,
            (ROOT / args.speech_realizer) if args.speech_realizer else None,
            (ROOT / args.calibrator) if args.calibrator else None,
            resolve_contradiction_beam=bool(args.beam_contradiction),
            constrain_subject_span=(True if args.constrain_subject_span else None),
        )
        if args.epistemic_gate:
            gate_p = ROOT / args.epistemic_gate if not Path(args.epistemic_gate).is_absolute() else Path(args.epistemic_gate)
            runner.agent.attach_epistemic_gate(gate_p)
        if args.use_raw_text:
            runner.agent.metacog.epistemic_gate_use_raw_text.fill_(True)
        runner.agent.metacog.set_eval_frozen(True)
        return runner

    factory = _build_runner
    ts = time.time()
    rows = run_benchmark(doc, factory)
    m = compute_metrics(rows, backend="protomind")
    int_ok = sum(1 for r in rows if all(t.get("internal_ok") for t in r["turn_results"]))
    ja_ok = sum(1 for r in rows if r["lang"] == "ja" and r["ok"])
    ja_n = sum(1 for r in rows if r["lang"] == "ja")
    en_ok = sum(1 for r in rows if r["lang"] == "en" and r["ok"])
    en_n = sum(1 for r in rows if r["lang"] == "en")

    out: dict[str, Any] = {
        "set_id": doc["set_id"],
        "data": args.data,
        "dataset_sha256": sha,
        "backend": "protomind",
        "config": {
            "protomind_dir": args.protomind_dir,
            "matcher": args.matcher,
            "min_confidence": args.min_confidence,
            "mode": args.mode,
            "reading_extractor": args.reading_extractor,
            "beam_contradiction": bool(args.beam_contradiction),
            "constrain_subject_span": bool(args.constrain_subject_span),
            "morph_paradigms": args.morph_paradigms,
            "speech_realizer": args.speech_realizer,
            "calibrator": args.calibrator,
        },
        "summary": {
            "overall": f"{m['overall_case_ok']['k']}/{m['overall_case_ok']['n']}",
            "ja": f"{ja_ok}/{ja_n}",
            "en": f"{en_ok}/{en_n}",
            "internal_ok": f"{int_ok}/{len(rows)}",
            "composite_5axis": m["composite_5axis"],
        },
        "metrics": m,
        "rows": rows,
        "elapsed_s": round(time.time() - ts, 1),
    }
    if args.baseline_json:
        base_p = ROOT / args.baseline_json if not Path(args.baseline_json).is_absolute() else Path(args.baseline_json)
        base = json.loads(base_p.read_text(encoding="utf-8"))
        if base.get("dataset_sha256") != sha:
            raise SystemExit("baseline dataset sha256 mismatch")
        out["vs_baseline"] = paired_compare(rows, base)

    out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    print(json.dumps(m, ensure_ascii=False, indent=2))
    if "vs_baseline" in out:
        print(json.dumps(out["vs_baseline"], ensure_ascii=False, indent=2))
    print(f"elapsed {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
