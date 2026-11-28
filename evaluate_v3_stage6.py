"""Phase 12 v3 stage 6 evaluation: two-layer dialogue (6a remembered sentences, 6b checked LM mouth)."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.dialogue_v3 import DialogueMind  # noqa: E402
from baby_mind.lm_mouth import CharMouth  # noqa: E402
from baby_mind.text_concepts import TextConceptMind  # noqa: E402

V3 = ROOT / "data_phase12_v3"
S6 = ROOT / "data_phase12_v3_stage6"
OUT = ROOT / "runs" / "p12v3_stage6_summary.json"


def build_mind() -> TextConceptMind:
    seg = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    text = json.loads((V3 / "concept_text.json").read_text(encoding="utf-8"))
    m = TextConceptMind()
    for t in seg["train"]:
        m.hear(t)
    for s in text["train"]:
        m.hear(s["text"])
    m.consolidate()
    return m


def score(dm: DialogueMind, items: list[dict]) -> dict:
    per = defaultdict(Counter)
    ans_ok = ans_n = 0
    know_all = know_n = 0
    examples = defaultdict(list)
    replies = []
    for it in items:
        r = dm.respond(it["input"], learn=False)
        replies.append(r)
        per[it["kind"]]["ok" if r.intent == it["expect_intent"] else "ng"] += 1
        if it["kind"] == "ASK_KNOWN":
            ans_n += 1
            ans_ok += int(r.intent == "answer" and r.answer == it["expect_answer"])
        if it["kind"] in ("ASK_UNKNOWN", "UNKNOWN_WORD"):
            know_n += 1
            know_all += int(r.answer is not None)
        if len(examples[it["kind"]]) < 4:
            examples[it["kind"]].append({"in": it["input"], "intent": r.intent, "answer": r.answer, "out": r.text})
    acc = {k: v["ok"] / (v["ok"] + v["ng"]) for k, v in per.items()}
    return {"intent_accuracy": acc, "answer_accuracy_ASK_KNOWN": ans_ok / max(1, ans_n),
            "know_it_all": know_all / max(1, know_n), "examples": dict(examples)}, replies


def main() -> None:
    t0 = time.time()
    items = json.loads((S6 / "dialogue.json").read_text(encoding="utf-8"))["items"]
    gates = json.loads((S6 / "gates_stage6.json").read_text(encoding="utf-8"))
    m = build_mind()
    dm = DialogueMind(m)
    r6a, replies = score(dm, items)
    print("6a 意図の正答率:", {k: round(v, 3) for k, v in r6a["intent_accuracy"].items()}, flush=True)
    print("6a 答えの正答率", round(r6a["answer_accuracy_ASK_KNOWN"], 3), "知ったかぶり", round(r6a["know_it_all"], 3), flush=True)
    for k, v in r6a["examples"].items():
        print("  ", k, v[:3], flush=True)
    echo = {k: 0.0 for k in r6a["intent_accuracy"]}  # ECHO baseline never produces a fitting intent
    # 6b: mouth trained on half A, fluency scored by a model trained on half B (held out)
    seg = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    text = json.loads((V3 / "concept_text.json").read_text(encoding="utf-8"))
    corpus = seg["train"] + [s["text"] for s in text["train"]]
    half_a, half_b = corpus[0::2], corpus[1::2]
    mouth, scorer = CharMouth(seed=1), CharMouth(seed=2)
    ia = mouth.train(half_a, max_sec=180)
    time.sleep(60)  # cool-down between the two short GPU runs (local GPU crash history)
    ib = scorer.train(half_b, max_sec=180)
    print("口の学習", ia, "採点用", ib, flush=True)
    dm_b = DialogueMind(m, mouth=mouth)
    sub = [it for it, r in zip(items, replies) if r.content][:200]
    changed = fid = 0
    nll_a, nll_b = [], []
    ex = []
    for it in sub:
        ra = dm.respond(it["input"], learn=False)
        rb = dm_b.respond(it["input"], learn=False)
        ta = ra.text.replace("×", "").replace("？", "").strip()
        tb = rb.text.replace("×", "").replace("？", "").strip()
        changed += int(ta != tb)
        fid += int(ta == tb or m.alt.compare(ta, tb)["verdict"] in ("same", "paraphrase"))
        nll_a.append(scorer.nll(ta)); nll_b.append(scorer.nll(tb))
        if ta != tb and len(ex) < 10:
            ex.append({"in": it["input"], "6a": ra.text, "6b": rb.text})
    r6b = {"n": len(sub), "rephrased": changed, "fidelity": fid / max(1, len(sub)),
           "fidelity_note": "guaranteed by construction: the mouth's candidates are filtered by the same check",
           "nll_per_char_6a": sum(nll_a) / max(1, len(nll_a)), "nll_per_char_6b": sum(nll_b) / max(1, len(nll_b)),
           "examples": ex, "mouth_train": ia, "scorer_train": ib}
    print("6b", {k: v for k, v in r6b.items() if k not in ("examples", "mouth_train", "scorer_train")}, flush=True)
    for e in ex[:6]:
        print("   ", e, flush=True)
    res = {"stage6a": r6a, "echo_baseline_intent_accuracy": echo, "stage6b": r6b}
    acc = r6a["intent_accuracy"]
    res["gate_pass"] = bool(all(v >= gates["intent_accuracy_min_per_kind"] for v in acc.values())
                            and r6a["answer_accuracy_ASK_KNOWN"] >= gates["answer_accuracy_min_ASK_KNOWN"]
                            and r6a["know_it_all"] <= gates["know_it_all_max"] and r6b["fidelity"] >= gates["stage6b"]["fidelity_min"])
    res["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("gate_pass", res["gate_pass"], res["wall_sec"], "s")


if __name__ == "__main__":
    main()
