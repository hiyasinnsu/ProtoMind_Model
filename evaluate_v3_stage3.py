"""Phase 12 v3 stage 3 (+4 nested, report only) evaluation: concepts and knowledge from text alone."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.text_concepts import TextConceptMind  # noqa: E402

V3 = ROOT / "data_phase12_v3"
OUT = ROOT / "runs" / "p12v3_stage3_summary.json"


def build_mind(seg_train: list[str], concept_train: list[dict]) -> TextConceptMind:
    m = TextConceptMind()
    for t in seg_train:
        m.hear(t)
    for s in concept_train:
        m.hear(s["text"])
    m.consolidate()  # re-read memory so that words found late also get their earlier frames
    return m


def evaluate(m: TextConceptMind, probes: list[dict], spec: dict) -> dict:
    per = defaultdict(Counter)
    examples = defaultdict(list)
    for p in probes:
        j = m.judge(p["text"])
        per[p["kind"]][j["verdict"]] += 1
        if j["verdict"] != p["expect"] and len(examples[p["kind"]]) < 3:
            examples[p["kind"]].append({"text": p["text"], "got": j["verdict"], "word": j.get("word"), "reason": j.get("reason")})
    acc = {k: v[next(p["expect"] for p in probes if p["kind"] == k)] / sum(v.values()) for k, v in per.items()}
    false_contra = sum(per[k]["contradiction"] for k in ("KNOWN_SAME", "INFER_SAME", "UNKNOWN"))
    n_fc = sum(sum(per[k].values()) for k in ("KNOWN_SAME", "INFER_SAME", "UNKNOWN"))
    infer = [p for p in probes if p["kind"] in ("INFER_SAME", "INFER_OPPOSITE")]
    infer_acc = sum(1 for p in infer if m.judge(p["text"])["verdict"] == p["expect"]) / max(1, len(infer))
    majority = sum(1 for p in infer if p["expect"] == "consistent") / max(1, len(infer))  # MAJORITY baseline
    # alias: partner should be the nearest invented word
    invented = [w for w in list(spec["invented"]) + [w for a in spec["aliases"] for w in a["words"]] if w in m.frames]
    hits = tot = 0
    for a in spec["aliases"]:
        x, y = a["words"]
        if x in m.frames and y in m.frames:
            tot += 1
            nb = m.neighbors(x, k=1, pool=invented)
            hits += int(bool(nb) and nb[0][0] == y)
    return {"per_kind": {k: dict(v) for k, v in per.items()}, "accuracy": acc, "false_contradiction_rate": false_contra / max(1, n_fc),
            "infer_accuracy": infer_acc, "infer_majority_baseline": majority,
            "alias_nearest": hits / max(1, tot), "alias_pairs_evaluable": tot, "errors": dict(examples)}


def speed(seg_train: list[str]) -> dict:
    m = TextConceptMind()
    stream = (seg_train * 3)[:16000]
    marks = {}
    t0 = time.time()
    for i, t in enumerate(stream, 1):
        if i in (900, 15900):
            marks[i] = time.time()
        if i in (1000, 16000):
            marks[i] = time.time()
        m.hear(t)
    per_1k = (marks[1000] - marks[900]) / 100
    per_16k = (marks[16000] - marks[15900]) / 100
    return {"sec_per_utt_at_1000": per_1k, "sec_per_utt_at_16000": per_16k, "ratio": per_16k / max(1e-9, per_1k), "total_sec": time.time() - t0}


def main() -> None:
    t0 = time.time()
    seg = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    text = json.loads((V3 / "concept_text.json").read_text(encoding="utf-8"))
    spec = json.loads((V3 / "concept_spec.json").read_text(encoding="utf-8"))
    probes = json.loads((V3 / "concept_probes.json").read_text(encoding="utf-8"))["probes"]
    gates = json.loads((V3 / "gates_v3.json").read_text(encoding="utf-8"))["stage3_concepts"]["gates"]
    m = build_mind(seg["train"], text["train"])
    main_probes = [p for p in probes if not p["kind"].startswith("NESTED")]
    nested = [p for p in probes if p["kind"].startswith("NESTED")]
    r = evaluate(m, main_probes, spec)
    rn = evaluate(m, nested, spec)
    res = {"stage3": r, "stage4_nested_report_only": {"per_kind": rn["per_kind"], "accuracy": rn["accuracy"], "errors": rn["errors"]},
           "n_concepts": len(m.concepts()), "marker": m.alt.negative_marker(), "seg_stats": None}
    print("概念の数", res["n_concepts"], "否定の印", res["marker"], flush=True)
    for k, v in sorted(r["accuracy"].items()):
        print(f"  {k:16s} 正答率 {v:.3f}  {r['per_kind'][k]}", flush=True)
    print(f"  誤った矛盾 {r['false_contradiction_rate']:.3f}  推し {r['infer_accuracy']:.3f}（いちばん多い答え {r['infer_majority_baseline']:.3f}）  別名 {r['alias_nearest']:.3f} ({r['alias_pairs_evaluable']}組)", flush=True)
    print("  入れ子（報告のみ）", {k: round(v, 3) for k, v in rn["accuracy"].items()}, flush=True)
    for k, v in r["errors"].items():
        print("   誤り", k, v[:2], flush=True)
    sp = speed(seg["train"])
    res["speed"] = sp
    print(f"  速さ: 1000文目 {sp['sec_per_utt_at_1000']*1000:.1f}ms/文, 16000文目 {sp['sec_per_utt_at_16000']*1000:.1f}ms/文, 比 {sp['ratio']:.2f}", flush=True)
    acc = r["accuracy"]
    res["gate_pass"] = bool(acc.get("KNOWN_SAME", 0) >= gates["KNOWN_SAME_consistent"] and acc.get("KNOWN_OPPOSITE", 0) >= gates["KNOWN_OPPOSITE_contradiction"]
                            and acc.get("UNKNOWN", 0) >= gates["UNKNOWN_unknown"] and r["false_contradiction_rate"] <= gates["false_contradiction_on_KNOWN_SAME_INFER_SAME_UNKNOWN_max"]
                            and r["infer_accuracy"] >= r["infer_majority_baseline"] + gates["INFER_accuracy_over_majority_baseline_min_margin"]
                            and r["alias_nearest"] >= gates["ALIAS_partner_is_nearest_invented_word"] and sp["ratio"] <= 2.0)
    res["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("gate_pass", res["gate_pass"], res["wall_sec"], "s")


if __name__ == "__main__":
    main()
