"""Phase 12 v3 stage 1 evaluation: whole-history Bayesian segmenter vs the v2.1 windowed segmenter.

Gates (data_phase12_v3/gates_v3.json, fixed before implementation):
  stability >= 0.90 (seg_dev val segmented identically at consecutive checkpoints from 1000 on)
  12A accuracy (data_phase12/test_12a_seg.json protocol) F1 mean >= 0.822
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from baby_mind.segmentation import StatisticalSegmenter, boundary_prf  # noqa: E402
from baby_mind.segmentation_bayes import BayesSegmenter  # noqa: E402

V3 = ROOT / "data_phase12_v3"
OUT = ROOT / "runs" / "p12v3_stage1_summary.json"


def stability(make, train: list[str], val: list[str], checkpoints: list[int]) -> dict:
    seg = make()
    snaps, done = {}, 0
    t0 = time.time()
    for cp in checkpoints:
        for txt in train[done:cp]:
            seg.observe_utterance(txt)
        done = cp
        snaps[cp] = [tuple(seg.segment(v, allow_refresh=False)) for v in val]
    keys = [c for c in checkpoints if c >= 1000]
    pairs = []
    for a, b in zip(keys, keys[1:]):
        same = sum(x == y for x, y in zip(snaps[a], snaps[b])) / len(val)
        pairs.append({"from": a, "to": b, "identical_share": same})
    return {"pairs": pairs, "mean": statistics.mean(p["identical_share"] for p in pairs),
            "examples_last": ["|".join(t) for t in snaps[checkpoints[-1]][:12]], "sec": round(time.time() - t0, 1)}


def acc_12a(make) -> dict:
    t12a = json.loads((ROOT / "data_phase12" / "test_12a_seg.json").read_text(encoding="utf-8"))
    f1s, ps, rs = [], [], []
    for curr in t12a["curricula"]:
        seg = make()
        for u in curr["utterances"]:
            seg.observe_utterance(u["text"])
        ev = curr["utterances"][-100:]
        r = boundary_prf([seg.segment(u["text"]) for u in ev], [u["gold_tokens"] for u in ev])
        f1s.append(r["f1"]); ps.append(r["precision"]); rs.append(r["recall"])
    return {"f1": f1s, "f1_mean": statistics.mean(f1s), "precision_mean": statistics.mean(ps), "recall_mean": statistics.mean(rs),
            "f1_sd_ddof1": statistics.stdev(f1s)}


def main() -> None:
    seg_dev = json.loads((V3 / "seg_dev.json").read_text(encoding="utf-8"))
    train, val = seg_dev["train"], seg_dev["val"]
    cps = [500, 1000, 2000, 4000, len(train)]
    res = {}
    for name, make in (("bayes_v3", BayesSegmenter), ("windowed_v21", StatisticalSegmenter)):
        st = stability(make, train, val, cps)
        ac = acc_12a(make)
        res[name] = {"stability": st, "acc_12a": ac}
        print(f"{name}: 安定性={st['mean']:.3f} {[round(p['identical_share'], 3) for p in st['pairs']]} "
              f"12A F1={ac['f1_mean']:.3f} (P={ac['precision_mean']:.3f} R={ac['recall_mean']:.3f}) 時間={st['sec']}s", flush=True)
        print("   例:", st["examples_last"][:6], flush=True)
    b = res["bayes_v3"]
    res["gate_pass"] = bool(b["stability"]["mean"] >= 0.90 and b["acc_12a"]["f1_mean"] >= 0.822)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("gate_pass", res["gate_pass"])


if __name__ == "__main__":
    main()
