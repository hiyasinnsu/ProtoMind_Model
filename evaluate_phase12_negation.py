"""Text-only negation (opposition) evaluation (`evaluate_phase12_negation.py`, 2026-11-26).

Benchmark: data_phase12_negation/ (generated and hashed BEFORE the learner existed).
Conditions:
  A. tokens given  : OppositionLearner trained on gold-tokenised train utterances (GATED)
  B. raw text      : BabyMind (segmenter in the loop) hears the raw train texts; test texts are
                     segmented by the trained segmenter, then judged by the mind's learner (report only)
  C. baselines     : ONE_SPAN_DIFF (any one-span difference = contradiction), EXACT (never)
  D. demo          : the user's 4 sentences / 8 sentences, and the dialogue-trained brain (report only)
No polarity labels, conflict signals or gold slots are given to any learner.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.developmental_mind import BabyMind  # noqa: E402
from baby_mind.opposition_learner import OppositionLearner, single_span_diff  # noqa: E402

DATA = ROOT / "data_phase12_negation"
BRAIN = ROOT / "runs" / "p12_baby_dialogue_brain.json"
OUT = ROOT / "runs" / "p12_negation_summary.json"


def _verify_manifest() -> bool:
    ok = True
    for line in (DATA / "manifest.sha256").read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        ok &= hashlib.sha256((DATA / name).read_bytes()).hexdigest() == h
    return ok


def _score(cases: list[dict], judge) -> dict:
    per = defaultdict(lambda: [0, 0])
    for c in cases:
        pred = bool(judge(c))
        per[c["kind"]][0] += int(pred)
        per[c["kind"]][1] += 1
    return {k: {"pred_contra": a, "n": b, "rate": a / b} for k, (a, b) in sorted(per.items())}


def _summ(per: dict, gates: dict) -> dict:
    tp = sum(per[k]["pred_contra"] for k in gates["contra_kinds"])
    npos = sum(per[k]["n"] for k in gates["contra_kinds"])
    fp = sum(per[k]["pred_contra"] for k in gates["control_kinds"])
    nneg = sum(per[k]["n"] for k in gates["control_kinds"])
    rec, fpr = tp / npos, fp / nneg
    prec = tp / max(1, tp + fp)
    se = math.sqrt(rec * (1 - rec) / npos)
    return {"recall": rec, "recall_ci95": [max(0.0, rec - 1.96 * se), min(1.0, rec + 1.96 * se)],
            "fpr": fpr, "precision": prec, "n_contra": npos, "n_control": nneg}


def _supplement(train: list[dict], n: int = 60) -> list[dict]:
    import random
    rng = random.Random(7)
    subs = sorted({u["subject"] for u in train})
    props = sorted({(u["prop"], u["kind"]) for u in train})
    ends = {"adj": {1: ["いよ", "いね"], -1: ["くないよ", "くないね"]}, "noun": {1: ["だよ", "だね"], -1: ["じゃないよ", "じゃないね"]}}
    U = lambda s_, p_, k_, pol, e=None: {"tokens": [s_, "は", p_, e or rng.choice(ends[k_][pol])]}  # noqa: E731
    out = []
    for _ in range(n):
        s1, s2 = rng.sample(subs, 2); p_, k_ = rng.choice(props); pol = rng.choice([1, -1])
        out.append({"kind": "SUP_CTRL_DIFF_SUBJ_SAME_POL", "gt_is_contra": False, "events": [U(s1, p_, k_, pol), U(s2, p_, k_, pol)]})
    for _ in range(n):
        s_ = rng.choice(subs); k_ = rng.choice(["adj", "noun"]); pol = rng.choice([1, -1])
        (p1, _), (p2, _) = rng.sample([x for x in props if x[1] == k_], 2); e = rng.choice(ends[k_][pol])
        out.append({"kind": "SUP_CTRL_DIFF_PROP_SAME_POL", "gt_is_contra": False, "events": [U(s_, p1, k_, pol, e), U(s_, p2, k_, pol, e)]})
    for _ in range(n):
        s_ = rng.choice(subs); p_, k_ = rng.choice(props); pol = rng.choice([1, -1])
        out.append({"kind": "SUP_CONTRA_SEEN_SUBJ", "gt_is_contra": True, "events": [U(s_, p_, k_, pol), U(s_, p_, k_, -pol)]})
    return out


def main() -> None:
    t0 = time.time()
    gates = json.loads((DATA / "gates_negation.json").read_text(encoding="utf-8"))
    main_d = json.loads((DATA / "test_negation.json").read_text(encoding="utf-8"))
    res: dict = {"manifest_ok": _verify_manifest(), "gates": gates}

    # A. tokens given
    L = OppositionLearner()
    for u in main_d["train"]:
        L.observe(u["tokens"])
    per_a = _score(main_d["test"], lambda c: L.contradicts(c["events"][0]["tokens"], c["events"][1]["tokens"]))
    res["A_tokens_given"] = {"per_kind": per_a, **_summ(per_a, gates), "learner": L.summary(8)}

    # A2. SUPPLEMENT added AFTER the first run (2026-11-26, external-audit advice): the frozen controls use
    # unseen subjects, so several control kinds cannot fail by construction. These extra pairs use SEEN
    # subjects/properties from the train split. Not part of the frozen manifest; reported, not gated.
    sup = _supplement(main_d["train"])
    per_sup = _score(sup, lambda c: L.contradicts(c["events"][0]["tokens"], c["events"][1]["tokens"]))
    res["A2_supplement_seen_vocab"] = {"per_kind": per_sup, "note": "added after the first run; seen vocabulary; not gated"}

    # C. baselines (same tokens)
    per_one = _score(main_d["test"], lambda c: single_span_diff(c["events"][0]["tokens"], c["events"][1]["tokens"]) is not None)
    res["C_baseline_one_span_diff"] = {"per_kind": per_one, **_summ(per_one, gates)}
    per_exact = _score(main_d["test"], lambda c: False)
    res["C_baseline_exact"] = {"per_kind": per_exact, **_summ(per_exact, gates)}

    # B. raw text with the segmenter in the loop
    mind = BabyMind()
    for u in main_d["train"]:
        mind.hear(u["text"], speaker_id="caregiver")
    seg = lambda txt: mind.segmenter.segment(txt, allow_refresh=False)  # noqa: E731
    per_b = _score(main_d["test"], lambda c: mind.opposition.contradicts(seg(c["events"][0]["text"]), seg(c["events"][1]["text"])))
    res["B_raw_text"] = {
        "per_kind": per_b, **_summ(per_b, gates), "learner": mind.opposition.summary(8),
        "segmentation_examples": [seg(c["events"][i]["text"]) for c in main_d["test"][:3] for i in (0, 1)],
    }

    # D. demos (report only)
    four = [["りんご", "は", "あか", "いよ"], ["りんご", "は", "あお", "くないよ"], ["ばなな", "は", "きいろ", "だよ"], ["ばなな", "は", "あか", "くないよ"]]
    demo = {}
    L4 = OppositionLearner()
    for t in four:
        L4.observe(t)
    demo["four_sentences"] = L4.summary(8)
    if BRAIN.exists():
        brain = BabyMind.load_brain(BRAIN)
        probes = ["りんごはあかいよ", "りんごはあかくないよ", "ばななはきいろだよ", "ばななはきいろじゃないよ",
                  "さかなはおよぐよ", "いぬはかわいいね"]
        rows = []
        for txt in probes:
            r = brain.hear(txt, speaker_id="user")
            rows.append({"text": txt, "tokens": r.tokens, "polarity": r.polarity, "reply": r.utterance,
                         "contradicts": ["".join(e.raw_tokens) for e in r.contradictions][:3]})
        # false-alarm check: 40 consistent recombinations of learned words, judged by the learner alone
        import itertools
        import random
        subs = ["りんご", "ばなな", "いぬ", "くるま", "さかな", "でんしゃ", "こっぷ", "はさみ"]
        preds = ["あかいよ", "あまいよ", "きいろだよ", "まるいね", "およぐよ", "かわいいね", "くだものだよ", "じぶんでうごくよ", "はしるよ", "おいしいね"]
        sents = [f"{a}は{b}" for a, b in random.Random(0).sample(list(itertools.product(subs, preds)), 40)]
        fresh = BabyMind.load_brain(BRAIN)
        hits = 0
        for txt in sents:
            tk = fresh.segmenter.segment(txt, allow_refresh=False)
            hits += int(any(fresh.opposition.contradicts(e.raw_tokens, tk) for e in fresh.memory.events))
        demo["dialogue_brain_false_alarm_learner_only"] = {"n": len(sents), "flagged": hits}
        demo["dialogue_brain"] = {"learner": brain.opposition.summary(12), "probes": rows,
                                  "negative_event_count": sum(1 for e in brain.memory.events if e.polarity < 0)}
    res["D_demo"] = demo

    a = res["A_tokens_given"]
    res["gate_pass"] = bool(res["manifest_ok"] and a["recall"] >= gates["gate_contra_recall_min"] and a["fpr"] <= gates["gate_control_fpr_max"])
    res["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("manifest_ok", "gate_pass", "wall_sec")}, ensure_ascii=False))
    print("A2_supplement", {k: f"{v['pred_contra']}/{v['n']}" for k, v in res["A2_supplement_seen_vocab"]["per_kind"].items()})
    print("dialogue_brain_false_alarm", res["D_demo"].get("dialogue_brain_false_alarm_learner_only"), "marker", res["D_demo"].get("dialogue_brain", {}).get("learner", {}).get("negative_marker"))
    for key in ("A_tokens_given", "B_raw_text", "C_baseline_one_span_diff", "C_baseline_exact"):
        r = res[key]
        print(key, f"recall={r['recall']:.3f} fpr={r['fpr']:.3f} precision={r['precision']:.3f}",
              {k: f"{v['pred_contra']}/{v['n']}" for k, v in r["per_kind"].items()})


if __name__ == "__main__":
    main()
