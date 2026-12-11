"""Diagnose a cross-encoder atomic matcher on dev only (analysis; nothing here is adopted into the runtime).

1. NLI train-sample vs NLI dev accuracy (generalisation gap vs under-fitting), dev per source; 4-way train-sample fit.
2. Confidence floor sweep: how the 1-to-many false-settle / other-fact-wins rates and the 1-to-1 same / exclusive
   recalls move if a settling relation needed probability >= tau (the selected checkpoint uses plain argmax).
The 1-to-many pool / clause subsample are built exactly as scripts/train_cross_matcher.one_vs_many_ce.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from models.atomic_matcher import MATCH_NAMES, CrossEncoderInput, load_cross_encoder  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402
from scripts.build_atomic_contrast_data import CONTRAST_FIELDS  # noqa: E402
from scripts.train_cross_matcher import (CONTRAST, NLI_IDS, RAW, _is_dev, build_pairs, extractor_forms,  # noqa: E402
                                         load_items, load_nli, macro_report, predict)

UNREL = 3
SIGN = {0: 1, 1: -1, 2: -1, 4: 1}  # 4 = entailed (5-way heads only); argmax runs over each row's own width


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/stage8_pm_v7_2_s2c")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--nli-mix", default="data_jpn_v2/nli_mix_v2.jsonl")
    ap.add_argument("--max-premise", type=int, default=192)
    ap.add_argument("--ovm-clauses", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out", required=True)
    ap.add_argument("--taus", default="0,0.5,0.6,0.7,0.8,0.9,0.95", help="confidence floors to sweep")
    ap.add_argument("--sweep-only", action="store_true", help="skip the NLI / train-sample fit and only sweep the floors")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(ROOT / args.model_dir, device=dev)
    lm = agent.lm.eval()
    inp = CrossEncoderInput(agent.vocab, max_premise=args.max_premise)
    nli_tr, nli_dev = load_nli(ROOT / args.nli_mix)
    rng = random.Random(0)
    nli_tr_s = rng.sample(nli_tr, 2000)
    items = load_items(RAW)
    extra = {r["item_id"]: r for r in load_items(CONTRAST)}
    for it in items:
        for f in CONTRAST_FIELDS:
            it[f] = extra.get(it["item_id"], {}).get(f, [])
    ext_forms = extractor_forms(agent, items)  # same surface forms as the training script's dev
    pairs = build_pairs(items, ext_forms, args.seed)
    atom_tr = rng.sample([p for p in pairs if not _is_dev(p["item_id"], 10)], 2000)
    devset = [p for p in pairs if _is_dev(p["item_id"], 10)]
    dev_orig = [p for p in devset if p["field"] not in CONTRAST_FIELDS]
    dev_items = [it for it in items if _is_dev(it["item_id"], 10)]
    forms = {it["item_id"]: [(it["subject"].strip(), it["predicate"].strip())] + ([ext_forms[it["item_id"]]] if it["item_id"] in ext_forms else [])
             for it in items}
    report: dict = {}
    for ck in args.checkpoints:
        m = load_cross_encoder(torch.load(ROOT / ck, map_location=dev, weights_only=True), lm, agent.vocab, dev)
        out: dict = {}
        for name, rows in (() if args.sweep_only else (("nli_train_sample", nli_tr_s), ("nli_dev", nli_dev))):
            pr = predict(lm, m.adapter, m.heads, [inp.nli(r["premise"], r["hypothesis"]) for r in rows], dev, "nli")
            pred = [max(range(3), key=lambda k: p[k]) for p in pr]
            out[name] = round(sum(int(pred[i] == NLI_IDS[r["label"]]) for i, r in enumerate(rows)) / len(rows), 4)
            for key in ("src", "lang"):
                for v in sorted({r[key] for r in rows}):
                    ix = [i for i, r in enumerate(rows) if r[key] == v]
                    out[f"{name}_{v}"] = round(sum(int(pred[i] == NLI_IDS[rows[i]["label"]]) for i in ix) / len(ix), 4)
        if not args.sweep_only:
            pr = predict(lm, m.adapter, m.heads, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in atom_tr], dev, "atomic")
            rep = macro_report([p["label"] for p in atom_tr], [max(range(len(p)), key=lambda k: p[k]) for p in pr], MATCH_NAMES)
            out["atomic_train_sample"] = {"accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "recall": rep["recall"]}
        out["confidence_sweep"] = sweep(lm, m, inp, dev, dev_items, dev_orig, devset, forms, args)
        report[ck] = out
        print(ck, json.dumps({k: v for k, v in out.items() if k != "confidence_sweep"}, ensure_ascii=False), flush=True)
        for row in out["confidence_sweep"]:
            print("  ", json.dumps(row), flush=True)
    (ROOT / args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def sweep(lm, m, inp, dev, dev_items, dev_orig, devset, forms, args) -> list[dict]:
    rng = random.Random(args.seed)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for it in dev_items:
        by_lang[it["lang"]].append(it)
    pools: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for lang, its in by_lang.items():
        for it in its:
            for s_, p_ in forms[it["item_id"]]:
                pools[lang].append((it["item_id"], s_, p_))
            others = [o for o in its if o["item_id"] != it["item_id"]]
            for o in rng.sample(others, min(2, len(others))):
                pools[lang].append(("", o["subject"].strip(), it["predicate"].strip()))
    cands = [p for p in dev_orig if p["field"] != "sampled_other_fact"]
    cands = rng.sample(cands, min(args.ovm_clauses, len(cands)))
    best: list[tuple[dict, str, int, float]] = []  # (clause, best item id, relation, confidence)
    for p in cands:
        pool = pools[p["lang"]]
        probs = predict(lm, m.adapter, m.heads, [inp.atomic(p["clause"], s_, q_) for _, s_, q_ in pool], dev, "atomic")
        bi, bc, br = -1, -1.0, UNREL
        for i, pr in enumerate(probs):
            r = max(range(len(pr)), key=lambda k: pr[k])
            if r != UNREL and pr[r] > bc:
                bi, bc, br = i, pr[r], r
        best.append((p, pool[bi][0] if bi >= 0 else "", br, bc))
    one = {}
    for name, rows in (("orig", dev_orig), ("contrast", devset)):
        one[name] = (rows, predict(lm, m.adapter, m.heads, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in rows], dev, "atomic"))
    out = []
    for tau in [float(x) for x in args.taus.split(",") if x.strip()]:
        n_set = n_un = other = false = wrong_pol = 0
        other_kind: dict[str, int] = defaultdict(int)
        for p, iid, r, c in best:
            settled = c >= tau and c >= 0
            if p["label"] == UNREL:
                n_un += 1
                false += int(settled)
                continue
            n_set += 1
            if settled and iid != p["item_id"]:
                other += 1
                other_kind["subject_swapped_distractor" if iid == "" else "real_other_fact"] += 1
            elif settled and SIGN.get(r) != SIGN.get(p["label"]):
                wrong_pol += 1
        row = {"tau": tau, "other_wins": round(other / max(1, n_set), 4), "false_settle": round(false / max(1, n_un), 4),
               "wrong_polarity": round(wrong_pol / max(1, n_set), 4), "other_kind": dict(other_kind)}
        for name, (rows, probs) in one.items():
            pred = []
            for pr in probs:
                r = max(range(len(pr)), key=lambda k: pr[k])
                pred.append(r if r == UNREL or pr[r] >= tau else UNREL)
            rep = macro_report([p["label"] for p in rows], pred, MATCH_NAMES)
            row[f"{name}_f1"] = rep["macro_f1"]
            row[f"{name}_same"] = rep["recall"]["same"]
            row[f"{name}_excl"] = rep["recall"]["exclusive"]
        out.append(row)
    return out


if __name__ == "__main__":
    main()
