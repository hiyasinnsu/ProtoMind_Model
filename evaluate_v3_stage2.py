"""Phase 12 v3 stage 2 evaluation: character-level alternations and exclusivity (raw text only)."""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.char_alternation import AlternationLearner  # noqa: E402

V3 = ROOT / "data_phase12_v3"
OUT = ROOT / "runs" / "p12v3_stage2_summary.json"


def score(L, cases, judge) -> dict:
    per = defaultdict(lambda: [0, 0])
    for c in cases:
        per[c["kind"]][0] += int(judge(c)); per[c["kind"]][1] += 1
    return {k: {"pred_contra": a, "n": b, "rate": a / b} for k, (a, b) in sorted(per.items())}


def gate_view(per: dict, g: dict) -> dict:
    tp = sum(per[k]["pred_contra"] for k in g["contra_recall_gate"]["kinds"]); n = sum(per[k]["n"] for k in g["contra_recall_gate"]["kinds"])
    fp = sum(per[k]["pred_contra"] for k in g["control_fpr_gate"]["kinds"]); m = sum(per[k]["n"] for k in g["control_fpr_gate"]["kinds"])
    return {"contra_recall": tp / n, "control_fpr": fp / m,
            "unseen_verb": per["CONTRA_UNSEEN_VERB"]["rate"], "unseen_adj_noun": per["CONTRA_UNSEEN_ADJ_NOUN"]["rate"]}


def one_region(a: str, b: str) -> bool:
    return len(AlternationLearner().regions(a, b)) == 1


def main() -> None:
    t0 = time.time()
    gates = json.loads((V3 / "gates_v3.json").read_text(encoding="utf-8"))["stage2_morphology"]
    morph = json.loads((V3 / "morph.json").read_text(encoding="utf-8"))
    seg = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    res: dict = {"note": "design choices of char_alternation.py were revised while looking at morph.json test errors "
                         "(2026-11-26); independent checks: data_phase12_negation, natural seg_dev val, user demo"}
    judge = lambda L: (lambda c: L.contradicts(c["events"][0]["text"], c["events"][1]["text"]))  # noqa: E731
    # learning curve on morph
    L = AlternationLearner(); done = 0; curve = {}
    for cp in (400, 800, 1200, 1600):
        for u in morph["train"][done:cp]:
            L.observe(u["text"])
        done = cp
        per = score(L, morph["test"], judge(L))
        curve[cp] = {**gate_view(per, gates), "per_kind": per, "marker": L.negative_marker()}
        v = curve[cp]
        print(f"語形 {cp}文: 矛盾={v['contra_recall']:.3f} 対照の誤検出={v['control_fpr']:.3f} 未学習動詞={v['unseen_verb']:.3f} 未学習形容詞名詞={v['unseen_adj_noun']:.3f} 印={v['marker']}", flush=True)
    res["morph_curve"] = curve
    final = curve[1600]
    recalls = [curve[c]["contra_recall"] for c in (400, 800, 1200, 1600)]
    first = next((i for i, r in enumerate(recalls) if r >= 0.85), None)
    stab = (max(recalls[first:]) - min(recalls[first:])) if first is not None else None
    res["stability_spread_after_reaching_085"] = stab
    res["baseline_one_region"] = gate_view(score(None, morph["test"], lambda c: one_region(clean(c, 0), clean(c, 1))), gates)
    # independent frozen benchmark (different world, 2026-11-26 negation set)
    neg = json.loads((ROOT / "data_phase12_negation" / "test_negation.json").read_text(encoding="utf-8"))
    Ln = AlternationLearner()
    for u in neg["train"]:
        Ln.observe(u["text"])
    per_n = score(Ln, neg["test"], judge(Ln))
    pos = [k for k in per_n if k.startswith("CONTRA") or k.startswith("UNSEEN")]
    ctl = [k for k in per_n if k.startswith("CTRL")]
    res["independent_negation_set"] = {"per_kind": per_n,
        "contra_recall": sum(per_n[k]["pred_contra"] for k in pos) / sum(per_n[k]["n"] for k in pos),
        "control_fpr": sum(per_n[k]["pred_contra"] for k in ctl) / sum(per_n[k]["n"] for k in ctl), "marker": Ln.negative_marker()}
    print("独立の否定評価:", {k: f"{v['pred_contra']}/{v['n']}" for k, v in per_n.items()}, flush=True)
    # natural false alarm: parents' speech + morph world, then held-out parents' utterances
    Lf = AlternationLearner()
    for t in seg["train"]:
        Lf.observe(t)
    for u in morph["train"]:
        Lf.observe(u["text"])
    flagged = []
    for t in seg["val"]:
        hits = Lf.find_contradictions(t)
        if hits:
            flagged.append({"text": t, "against": hits[:2]})
    res["natural_false_alarm"] = {"n": len(seg["val"]), "flagged": len(flagged), "rate": len(flagged) / len(seg["val"]),
                                  "examples": flagged[:10], "marker": Lf.negative_marker()}
    print(f"自然な発話の誤検出: {len(flagged)}/{len(seg['val'])} 印={Lf.negative_marker()}", flush=True)
    for f in flagged[:6]:
        print("   ", f)
    # user demo
    demo = {}
    for name, sents in (("4文", ["りんごはあかいよ", "りんごはあおくないよ", "ばななはきいろだよ", "ばななはあかくないよ"]),
                        ("8文", ["りんごはあかいよ", "りんごはあおくないよ", "ばななはきいろだよ", "ばななはあかくないよ",
                                "いちごはあかいよ", "いちごはきいろくないよ", "れもんはきいろだよ", "れもんはあおくないよ"])):
        Ld = AlternationLearner()
        for t in sents:
            Ld.observe(t)
        demo[name] = {"marker": Ld.negative_marker(),
                      "りんごはあかいよ/りんごはあかくないよ": Ld.compare("りんごはあかいよ", "りんごはあかくないよ")["verdict"],
                      "りんごはあかいよ/ばななはあかいよ": Ld.compare("りんごはあかいよ", "ばななはあかいよ")["verdict"]}
    res["user_demo"] = demo
    print("実演:", demo, flush=True)
    res["gate_pass"] = bool(final["contra_recall"] >= 0.85 and final["control_fpr"] <= 0.05 and final["unseen_verb"] >= 0.70
                            and final["unseen_adj_noun"] >= 0.70 and stab is not None and stab <= 0.05
                            and res["natural_false_alarm"]["rate"] <= 0.02)
    res["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("gate_pass", res["gate_pass"], "stability_spread", stab, res["wall_sec"], "s")


def clean(c, i):
    return c["events"][i]["text"]


if __name__ == "__main__":
    main()
