"""Read-only diagnostic: side-by-side ReadingExtractor outputs of two checkpoints on the prose + case turns of chosen domains.

Mirrors `UnifiedProtoMindChat` reading: sentence split, previous sentence as context, `resolve_prev_subjects`. Pure greedy.
Usage: python scripts/diag_extractor_pair_traces.py --domains sw2_en_01 sw2_ja_03 --out runs/meta_v1/xxx.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def sentences_of(text: str) -> list[str]:
    from models.unified_agent import _split_sentences_keep_punct

    return _split_sentences_keep_punct(text) or [text.strip()]


def trace_text(ext: Any, text: str, prev0: str = "") -> list[dict[str, Any]]:
    from models.reading_extractor import resolve_prev_subjects

    out: list[dict[str, Any]] = []
    prev = prev0
    last_subj: str | None = None
    for sent in sentences_of(text):
        raw = ext.extract(sent, prev)
        facts, last_subj = resolve_prev_subjects(raw, last_subj)
        out.append({"sent": sent, "prev": prev, "facts": json.loads(json.dumps(facts, ensure_ascii=True, default=str))})
        prev = sent
    return out


def main() -> None:
    import torch

    from models.unified_agent import UnifiedProtoMindChat
    from scripts._cluster_worker import load_suite_domains

    ap = argparse.ArgumentParser()
    ap.add_argument("--exts", nargs=2, default=["runs/reading_extractor_v4s_c3/ckpt_step_2799.pt", "runs/reading_extractor_v4u/ckpt_step_3069.pt"])
    ap.add_argument("--suite", default="sw_val2")
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doms = [d for d in load_suite_domains(ROOT, a.suite) if d["id"] in a.domains]
    agent = UnifiedProtoMindChat.load(ROOT / "runs/stage8_pm_v7_2_s2c", device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    agent.attach_atomic_matcher(ROOT / "runs/cross_matcher_v4_iter4/atomic_matcher.pt", min_confidence=0.72)
    agent.attach_morph_paradigms(ROOT / "runs/morph/morph_paradigms.json")
    res: dict[str, Any] = {"exts": a.exts, "domains": {}}
    for ei, ck in enumerate(a.exts):
        agent.attach_reading_extractor(ROOT / ck)
        ext = agent.reading_extractor
        for d in doms:
            dd = res["domains"].setdefault(d["id"], {"lang": d["lang"], "prose": {}, "turns": {}})
            dd["prose"].setdefault("trace", {})[f"e{ei}"] = trace_text(ext, "".join(d["prose"]) if d["lang"] == "ja" else " ".join(d["prose"]))
            for c in d["cases"]:
                for ti, t in enumerate(c["turns"]):
                    dd["turns"].setdefault(f"{c['id']}#{ti}", {"prompt": t["prompt"], "exp": t["expected_behavior"]}).setdefault("trace", {})[f"e{ei}"] = trace_text(ext, t["prompt"])
                for pi, ep in enumerate(c.get("extra_prose", []) or []):
                    dd["turns"].setdefault(f"{c['id']}#extra{pi}", {"prompt": ep, "exp": "extra_prose"}).setdefault("trace", {})[f"e{ei}"] = trace_text(ext, ep)
    out = ROOT / a.out
    out.write_text(json.dumps(res, ensure_ascii=True, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
