"""Phase 12 v3 stage 5: learning from parents' infant-directed speech (text only).

Order (gates_v3.json): pilot_v1 parents' speech (hiragana) first, then raw CHILDES caregiver lines in
JPN_LLM's katakana transcription (NOT converted), youngest child first. Because of memory, only the
first N_CHILDES caregiver utterances in age order are used (recorded in the summary).
Checks: natural false alarm on held-out parents' speech, learned negative marker, concepts formed
from text, katakana / hiragana pairs (report only; the hiragana form is computed here, on the
evaluation side, never inside the mind).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind import childes_caregiver as C  # noqa: E402
from baby_mind.text_concepts import TextConceptMind  # noqa: E402

V3 = ROOT / "data_phase12_v3"
OUT = ROOT / "runs" / "p12v3_stage5_summary.json"
N_CHILDES = 10000  # 30000 used >5.5 GB of RAM on 2026-11-26 and was stopped (machine with a crash history)


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def build(n_childes: int = N_CHILDES) -> tuple[TextConceptMind, dict]:
    seg = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    ch = C.load("train", limit=n_childes)
    m = TextConceptMind()
    t0 = time.time()
    for t in seg["train"]:
        m.hear(t)
    t1 = time.time()
    for u in ch:
        m.hear(u["text"])
    t2 = time.time()
    m.consolidate()
    info = {"pilot_v1_sentences": len(seg["train"]), "childes_sentences": len(ch),
            "childes_age_range_months": [ch[0]["age"], ch[-1]["age"]], "sec_pilot": round(t1 - t0, 1),
            "sec_childes": round(t2 - t1, 1), "sec_consolidate": round(time.time() - t2, 1)}
    return m, info


def main() -> None:
    t0 = time.time()
    m, info = build()
    seg = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    held = C.load("heldout")
    rng = random.Random(20261126)
    held_sample = [u["text"] for u in rng.sample(held, min(400, len(held)))]
    probes = seg["val"] + held_sample
    flagged = []
    for t in probes:
        j = m.judge(t)
        if j["verdict"] == "contradiction":
            flagged.append({"text": t, "word": j.get("word")})
    marker = m.alt.negative_marker()
    concepts = m.concepts()
    rich = [w for w in concepts if len(m.frames[w]) >= 3]
    # katakana / hiragana pairs (report only)
    cset = set(concepts)
    pairs = [(k, kata_to_hira(k)) for k in concepts if any("ァ" <= c <= "ヶ" for c in k) and kata_to_hira(k) in cset and kata_to_hira(k) != k]
    nn_hits = 0
    for k, h in pairs:
        nb = m.neighbors(k, k=1)
        nn_hits += int(bool(nb) and nb[0][0] == h)
    res = {"info": info, "natural_false_alarm": {"n": len(probes), "flagged": len(flagged), "rate": len(flagged) / len(probes), "examples": flagged[:12]},
           "negative_marker": marker, "n_concepts": len(concepts), "n_concepts_ge3_frames": len(rich),
           "katakana_hiragana_pairs": {"n_pairs": len(pairs), "nearest_is_partner": nn_hits, "examples": pairs[:15]},
           "examples_concepts": sorted(rich, key=lambda w: -len(m.frames[w]))[:30],
           "wall_sec": round(time.time() - t0, 1)}
    g = json.loads((V3 / "gates_v3.json").read_text(encoding="utf-8"))["stage5_infant"]["gates"]
    res["gate_pass"] = bool(res["natural_false_alarm"]["rate"] <= g["natural_false_alarm_max"] and marker is not None
                            and g["negative_marker_contains"] in kata_to_hira(marker) and len(rich) >= 20)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("examples_concepts",)}, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
