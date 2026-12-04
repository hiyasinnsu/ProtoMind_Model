"""Compare trained atomic matchers on the SAME dev split (development selection only; no evaluation set used).

dev = items whose id hashes to the dev bucket. Two views: `orig` (first material only) and `with_contrast`
(+ iteration 4 same/exclusive contrast clauses). Reports 1-to-1 metrics and the run-time-like 1-to-many view.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from models.atomic_matcher import AtomicMatcherHead  # noqa: E402
from scripts.build_atomic_contrast_data import CONTRAST_FIELDS  # noqa: E402
from scripts.train_atomic_matcher import (  # noqa: E402
    RAW, _is_dev, build_pairs, cache_states, evaluate, extractor_forms, load_items, one_vs_many,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/stage8_pm_v7_2_s2c")
    ap.add_argument("--matchers", nargs="+", required=True)
    ap.add_argument("--contrast-raw", default="data_jpn_v2/atomic_match_contrast_raw.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--ovm-clauses", type=int, default=240, help="same clause subsample for every matcher (0 = all, head-only)")
    args = ap.parse_args()
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(Path(args.model_dir), device=dev)
    items = [it for it in load_items(RAW) if _is_dev(it["item_id"], 10)]
    extra = {r["item_id"]: r for r in load_items(Path(args.contrast_raw))}
    ext_forms = extractor_forms(agent, items)
    forms = {it["item_id"]: [(it["subject"].strip(), it["predicate"].strip())] + ([ext_forms[it["item_id"]]] if it["item_id"] in ext_forms else []) for it in items}
    views = {}
    views["orig"] = build_pairs(items, ext_forms, args.seed)
    items_c = [dict(it, **{f: extra.get(it["item_id"], {}).get(f, []) for f in CONTRAST_FIELDS}) for it in items]
    views["with_contrast"] = build_pairs(items_c, ext_forms, args.seed)
    texts = {p[k] for v in views.values() for p in v for k in ("subject", "predicate", "clause")}
    texts |= {t for fl in forms.values() for sp in fl for t in sp}
    texts |= {it[k].strip() for it in items for k in ("subject", "predicate")}
    cache = cache_states(agent.lm, agent.vocab, dev, texts)
    agent_lm, agent_vocab = agent.lm, agent.vocab
    for p_ in agent_lm.parameters():
        p_.requires_grad_(False)
    del agent
    import random as _random

    from models.atomic_matcher import CrossEncoderInput, load_cross_encoder
    from scripts.train_cross_matcher import eval_atomic, one_vs_many_ce

    lm, vocab = agent_lm, agent_vocab
    # The same fixed subsample of clauses for the 1-to-many view of every matcher (the cross-encoder needs one LM
    # pass per (clause, atom) pair, so the full 1,224 x ~130 grid is too slow locally).
    def _subset(pairs: list[dict]) -> list[dict]:
        cands = [p for p in pairs if p["field"] != "sampled_other_fact"]
        return _random.Random(args.seed).sample(cands, min(args.ovm_clauses, len(cands)))

    out = {}
    for mp in args.matchers:
        blob = torch.load(mp, map_location=dev, weights_only=True)
        out[mp] = {}
        if blob.get("kind") == "cross_encoder_lora":
            ce = load_cross_encoder(blob, lm, vocab, dev)
            inp = CrossEncoderInput(vocab)
            for name, pairs in views.items():
                ev = eval_atomic(lm, ce.adapter, ce.heads, inp, pairs, dev)
                sub = _subset(pairs)
                ovm = one_vs_many_ce(lm, ce.adapter, ce.heads, inp, items, sub, forms, dev, len(sub), args.seed)
                out[mp][name] = {
                    "macro_f1": ev["macro_f1"], "accuracy": ev["accuracy"], "by_lang": {"en": ev["acc_en"], "ja": ev["acc_ja"]},
                    "recall": ev["recall"], "other_wins": ovm["other_wins_rate_on_settling_clauses"],
                    "false_settle": ovm["false_settle_rate_on_unrelated_clauses"],
                    "wrong_polarity": ovm["wrong_polarity_rate_on_settling_clauses"], "ovm_clauses": len(sub),
                }
                print(mp, name, json.dumps(out[mp][name], ensure_ascii=False), flush=True)
            continue
        head = AtomicMatcherHead(**blob["config"]).to(dev)
        head.load_state_dict(blob["state_dict"])
        head.eval()
        for name, pairs in views.items():
            ev = evaluate(head, pairs, cache, dev)
            ovm = one_vs_many(head, items, _subset(pairs) if args.ovm_clauses else pairs, cache, dev, forms=forms, seed=args.seed)
            out[mp][name] = {
                "macro_f1": ev["macro_f1"], "accuracy": ev["accuracy"], "by_lang": ev["by_lang"],
                "recall": {k: v["recall"] for k, v in ev["per_class"].items()},
                "other_wins": ovm["other_wins_rate_on_settling_clauses"],
                "false_settle": ovm["false_settle_rate_on_unrelated_clauses"],
                "wrong_polarity": ovm["wrong_polarity_rate_on_settling_clauses"],
                "runtime_correct": ovm["runtime_correct_rate"],
            }
            print(mp, name, json.dumps(out[mp][name], ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
