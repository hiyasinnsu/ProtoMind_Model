"""Stage 6 dialogue benchmark (created 2026-11-26 BEFORE stage 6 was implemented).

Gold facts: data_phase12_v3/concept_spec.json (evaluation-side only). Inputs are what a person might
type; the expected value is the KIND of reply (intent), plus yes/no for answerable questions.
Output: data_phase12_v3_stage6/{dialogue.json, gates_stage6.json, manifest.sha256}
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baby_mind.build_v3_benchmarks import CATEGORY_DEFAULTS, SPECIFIC_POOL, _group, _invent, _probe  # noqa: E402

OUT = ROOT / "data_phase12_v3_stage6"


def _question(w: str, p: str) -> str:
    return _probe(w, p, 1, random.Random(0)).removesuffix("よ") + "？"


def build() -> dict[str, str]:
    spec = json.loads((ROOT / "data_phase12_v3" / "concept_spec.json").read_text(encoding="utf-8"))
    text = json.loads((ROOT / "data_phase12_v3" / "concept_text.json").read_text(encoding="utf-8"))
    described = {s["word"] for s in text["train"]}
    rng = random.Random(20261126 + 6)
    items = []

    def add(kind, inp, intent, answer=None, word=None):
        items.append({"id": f"d_{len(items):04d}", "kind": kind, "input": inp, "expect_intent": intent,
                      "expect_answer": answer, "word": word})

    for w, d in sorted(spec["invented"].items()):
        if w not in described:
            continue
        cat = d["category"]
        for p, pol in d["stated"].items():
            add("ASK_KNOWN", _question(w, p), "answer", "yes" if pol > 0 else "no", w)
            add("TELL_SAME", _probe(w, p, pol, rng), "agree", None, w)
            add("TELL_OPPOSITE", _probe(w, p, -pol, rng), "point_out", None, w)
        for p, pol in CATEGORY_DEFAULTS[cat].items():
            add("ASK_INFER", _question(w, p), "hedge", "yes" if pol > 0 else "no", w)
        pos_groups = {_group(q) for q, v in d["stated"].items() if v > 0}
        free = [p for p in SPECIFIC_POOL[cat] if p not in d["stated"] and p not in CATEGORY_DEFAULTS[cat] and _group(p) not in pos_groups]
        for p in rng.sample(free, min(2, len(free))):
            add("ASK_UNKNOWN", _question(w, p), "ask_back", None, w)
    used = set(spec["invented"]) | {w for a in spec["aliases"] for w in a["words"]} | set(spec["nested"]) | set(spec["anchors"])
    for w in _invent(random.Random(20261126 + 66), used, 40):
        add("UNKNOWN_WORD", rng.choice([f"{w}はなに？", f"{w}ってしってる？", f"{w}はおおきい？", f"{w}はたべられる？"]), "ask_back", None, w)
    gates = {"declared": "2026-11-26, before stage 6 implementation",
             "train": "seg_dev train + concept_text train (same knowledge as stage 3)",
             "intent_accuracy_min_per_kind": 0.70,
             "answer_accuracy_min_ASK_KNOWN": 0.70,
             "know_it_all_max": 0.05,
             "know_it_all_definition": "share of ASK_UNKNOWN + UNKNOWN_WORD items answered with a yes/no answer",
             "baselines": ["ECHO: repeats the input (the v2.1 behaviour)", "TEMPLATE_ONLY (6a) vs LM_MOUTH (6b): same intents, compare fidelity / fluency"],
             "stage6b": {"fidelity_min": 0.80, "fidelity_definition": "the mind itself judges the produced sentence as carrying the intended content",
                         "fluency": "report: per-character negative log-likelihood under a held-out-trained character model (lower is more fluent)"}}
    OUT.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, obj in (("dialogue.json", {"items": items}), ("gates_stage6.json", gates)):
        txt = json.dumps(obj, ensure_ascii=False, indent=1)
        (OUT / name).write_bytes(txt.encode("utf-8"))
        digests[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    (OUT / "manifest.sha256").write_bytes("".join(f"{h}  {n}\n" for n, h in digests.items()).encode("utf-8"))
    return digests


if __name__ == "__main__":
    d = build()
    print(d)
