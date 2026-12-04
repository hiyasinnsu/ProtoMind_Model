"""Train the cross-encoder atomic matcher: our own frozen ProtoMindLM + detachable LoRA + NLI / atomic heads.

Stage A: public multilingual NLI (data_jpn_v2/nli_mix_v1.jsonl, EN:JA = 50:50), 3-way entail/neutral/contradict.
Stage B: atomic material (atomic_match_raw + atomic_match_contrast_raw) with run-time-like contrastive negatives,
         4-way same/negated/exclusive/unrelated + settle-vs-unrelated + listwise, NLI mixed in to keep Stage A.
         Optional (iteration 3): hard negatives mined on the fly by the current matcher from a run-time-like pool of
         the training facts (`--hard-neg-k`), and `--init-from` to continue from a saved checkpoint.
Model selection uses dev splits only (NLI dev, atomic dev). The evaluation sets are never read here.

Usage:
  python scripts/train_cross_matcher.py --measure-speed
  python scripts/train_cross_matcher.py --out-dir runs/cross_matcher_v1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.atomic_matcher import (  # noqa: E402
    MATCH_IDS,
    MATCH_NAMES,
    NLI_NAMES,
    CrossEncoderHeads,
    CrossEncoderInput,
    LoRAAdapter,
    run_cross_encoder,
    save_cross_encoder,
)
from models.protomind_core import N_MATCH  # noqa: E402
from scripts.build_atomic_contrast_data import CONTRAST_FIELDS  # noqa: E402
from scripts.train_atomic_matcher import (  # noqa: E402
    RAW,
    _is_dev,
    build_pairs,
    contrastive_negatives,
    extractor_forms,
    load_items,
)

NLI_MIX = ROOT / "data_jpn_v2" / "nli_mix_v1.jsonl"
CONTRAST = ROOT / "data_jpn_v2" / "atomic_match_contrast_raw.jsonl"
NLI_IDS = {n: i for i, n in enumerate(NLI_NAMES)}


def load_nli(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in (path or NLI_MIX).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "dev"]


def macro_report(gold: list[int], pred: list[int], names: tuple[str, ...] | dict) -> dict[str, Any]:
    n = len(names)
    conf = [[0] * n for _ in range(n)]
    for g, p in zip(gold, pred):
        conf[g][p] += 1
    rec, f1s = {}, []
    for c in range(n):
        tp = conf[c][c]
        fp = sum(conf[g][c] for g in range(n)) - tp
        fn = sum(conf[c]) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        rec[names[c]] = round(rc, 4)
    return {"accuracy": round(sum(int(g == p) for g, p in zip(gold, pred)) / max(1, len(gold)), 4),
            "macro_f1": round(sum(f1s) / n, 4), "recall": rec,
            "confusion": {names[g]: {names[c]: conf[g][c] for c in range(n)} for g in range(n)}}


@torch.no_grad()
def predict(lm, adapter, heads, seqs: list[list[int]], device, which: str, bs: int = 64) -> list[list[float]]:
    adapter.eval()
    heads.eval()
    out: list[list[float]] = []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    res: dict[int, list[float]] = {}
    for i in range(0, len(order), bs):
        idx = order[i : i + bs]
        a, nl = run_cross_encoder(lm, adapter, heads, [seqs[j] for j in idx], device)
        probs = F.softmax((a if which == "atomic" else nl).float(), dim=-1).cpu().tolist()
        for j, p in zip(idx, probs):
            res[j] = p
    out = [res[i] for i in range(len(seqs))]
    return out


def eval_nli(lm, adapter, heads, inp, dev_rows, device) -> dict[str, Any]:
    seqs = [inp.nli(r["premise"], r["hypothesis"]) for r in dev_rows]
    probs = predict(lm, adapter, heads, seqs, device, "nli")
    pred = [max(range(3), key=lambda k: p[k]) for p in probs]
    gold = [NLI_IDS[r["label"]] for r in dev_rows]
    rep = macro_report(gold, pred, NLI_NAMES)
    for lg in ("en", "ja"):
        ix = [i for i, r in enumerate(dev_rows) if r["lang"] == lg]
        rep[f"acc_{lg}"] = round(sum(int(gold[i] == pred[i]) for i in ix) / max(1, len(ix)), 4)
    rep["lang_gap"] = round(abs(rep["acc_en"] - rep["acc_ja"]), 4)
    return rep


def eval_atomic(lm, adapter, heads, inp, pairs, device) -> dict[str, Any]:
    seqs = [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in pairs]
    probs = predict(lm, adapter, heads, seqs, device, "atomic")
    pred = [max(range(N_MATCH), key=lambda k: p[k]) for p in probs]
    gold = [p["label"] for p in pairs]
    rep = macro_report(gold, pred, MATCH_NAMES)
    for lg in ("en", "ja"):
        ix = [i for i, p in enumerate(pairs) if p["lang"] == lg]
        rep[f"acc_{lg}"] = round(sum(int(gold[i] == pred[i]) for i in ix) / max(1, len(ix)), 4)
    rep["lang_gap"] = round(abs(rep["acc_en"] - rep["acc_ja"]), 4)
    rep["same_plus_exclusive_recall"] = round(rep["recall"]["same"] + rep["recall"]["exclusive"], 4)
    return rep


def one_vs_many_ce(lm, adapter, heads, inp, items, devset, forms, device, n_clauses: int, seed: int) -> dict[str, Any]:
    """Run-time-like 1-to-many on a fixed random subsample of dev clauses (pool = all dev facts in all surface
    forms + 2 subject-swapped atoms per fact, as in the head-only matcher's dev)."""
    rng = random.Random(seed)
    unrel = MATCH_IDS["unrelated"]
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_lang[it["lang"]].append(it)
    pools: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for lang, its in by_lang.items():
        for it in its:
            for s_, p_ in forms.get(it["item_id"]) or [(it["subject"].strip(), it["predicate"].strip())]:
                pools[lang].append((it["item_id"], s_, p_))
            others = [o for o in its if o["item_id"] != it["item_id"]]
            for o in rng.sample(others, min(2, len(others))):
                pools[lang].append(("", o["subject"].strip(), it["predicate"].strip()))
    cands = [p for p in devset if p["field"] != "sampled_other_fact"]
    cands = rng.sample(cands, min(n_clauses, len(cands)))
    sign = {MATCH_IDS["same"]: 1, MATCH_IDS["negated"]: -1, MATCH_IDS["exclusive"]: -1}
    outc: dict[str, Counter] = defaultdict(Counter)
    wrong_pol = 0
    for p in cands:
        pool = pools[p["lang"]]
        probs = predict(lm, adapter, heads, [inp.atomic(p["clause"], s_, q_) for _, s_, q_ in pool], device, "atomic")
        best_i, best_c = -1, -1.0
        for i, pr in enumerate(probs):
            r = max(range(N_MATCH), key=lambda k: pr[k])
            if r != unrel and pr[r] > best_c:
                best_i, best_c = i, pr[r]
        if best_i < 0:
            o = "none"
        elif pool[best_i][0] != p["item_id"]:
            o = "other"
        else:
            r = max(range(N_MATCH), key=lambda k: probs[best_i][k])
            o = "own" if r == p["label"] else "wrong_rel"
            if p["label"] != unrel and sign.get(r) != sign.get(p["label"]):
                wrong_pol += 1
        outc["gold_" + MATCH_NAMES[p["label"]]][o] += 1
    res: dict[str, Any] = {k: dict(v) for k, v in outc.items()}
    sg = [k for k in res if k != "gold_unrelated"]
    n_set = sum(sum(res[k].values()) for k in sg)
    n_un = sum(res.get("gold_unrelated", {}).values())
    res["n_clauses"] = len(cands)
    res["pool_size"] = {k: len(v) for k, v in pools.items()}
    res["other_wins_rate_on_settling_clauses"] = round(sum(res[k].get("other", 0) for k in sg) / max(1, n_set), 4)
    res["false_settle_rate_on_unrelated_clauses"] = round((n_un - res.get("gold_unrelated", {}).get("none", 0)) / max(1, n_un), 4)
    res["wrong_polarity_rate_on_settling_clauses"] = round(wrong_pol / max(1, n_set), 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/stage8_pm_v7_2_s2c")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--layers", default="7,8,9,10")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--stage-a-steps", type=int, default=3000)
    ap.add_argument("--stage-b-epochs", type=int, default=2)
    ap.add_argument("--nli-mix-b", type=float, default=0.25, help="share of Stage B steps that are NLI steps")
    ap.add_argument("--n-random-neg", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ovm-clauses", type=int, default=240)
    ap.add_argument("--ovm-select-clauses", type=int, default=80, help="1-to-many clauses used inside model selection")
    ap.add_argument("--lr-b", type=float, default=0.0, help="Stage B peak learning rate (default: --lr)")
    ap.add_argument("--nli-mix", default=str(NLI_MIX))
    ap.add_argument("--max-premise", type=int, default=96, help="NLI premise cap in units (EN MultiNLI: 21%% exceed 96)")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--measure-speed", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast (for bf16-capable GPUs such as L4)")
    ap.add_argument("--fp16", action="store_true", help="fp16 autocast + loss scaling (for tensor-core GPUs without bf16, e.g. T4)")
    ap.add_argument("--max-b-steps", type=int, default=0, help="smoke runs only: cap Stage B steps")
    ap.add_argument("--dev-limit", type=int, default=0, help="smoke runs only: cap dev sizes")
    ap.add_argument("--eval-only", default="", help="evaluate a saved cross-encoder checkpoint on all dev views and exit")
    ap.add_argument("--init-from", default="", help="start from a saved cross-encoder checkpoint (same layers / rank)")
    ap.add_argument("--hard-neg-k", type=int, default=0,
                    help="Stage B: add the k wrong run-time-pool candidates the CURRENT matcher settles most strongly")
    ap.add_argument("--hard-neg-pool", type=int, default=48, help="candidates drawn from the run-time-like pool per clause")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if args.bf16 or args.fp16:
        import models.atomic_matcher as _am

        _am.CROSS_AMP_DTYPE = torch.bfloat16 if args.bf16 else torch.float16
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    agent = UnifiedProtoMindChat.load(Path(args.model_dir), device=dev)
    lm = agent.lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    adapter = LoRAAdapter(lm, layers, r=args.r, alpha=args.alpha, dropout=0.05).to(dev)
    heads = CrossEncoderHeads(d_model=int(lm.d_model)).to(dev)
    inp = CrossEncoderInput(agent.vocab, max_premise=args.max_premise)
    if args.init_from:
        blob0 = torch.load(args.init_from, map_location=dev, weights_only=True)
        ac = blob0["adapter_config"]
        if list(ac["layers"]) != layers or int(ac["r"]) != args.r:
            raise SystemExit(f"--init-from has layers={ac['layers']} r={ac['r']}, run asks layers={layers} r={args.r}")
        adapter.load_state_dict(blob0["adapter_state"])
        heads.load_state_dict(blob0["heads_state"])
        print(f"initialised from {args.init_from} extra={blob0.get('extra')}", flush=True)
    n_train = sum(p.numel() for p in adapter.parameters()) + sum(p.numel() for p in heads.parameters())
    print(f"trainable params {n_train:,} layers={layers} ({time.time() - t0:.0f}s)", flush=True)

    if args.measure_speed:
        nli_tr, _ = load_nli()
        seqs = [inp.nli(r["premise"], r["hypothesis"]) for r in nli_tr[: args.batch]]
        print("mean NLI len", sum(map(len, seqs)) / len(seqs))
        opt = torch.optim.AdamW(list(adapter.parameters()) + list(heads.parameters()), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=bool(args.fp16))
        adapter.train(); heads.train()
        for i in range(6):
            torch.cuda.synchronize(); ts = time.time()
            _, nl = run_cross_encoder(lm, adapter, heads, seqs, dev)
            loss = F.cross_entropy(nl.float(), torch.tensor([NLI_IDS[r["label"]] for r in nli_tr[: args.batch]], device=dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            torch.cuda.synchronize(); print(f"train step {i}: {time.time() - ts:.3f}s mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
        atoms = [("ombrels", "eat pine needles")] * 120
        with torch.no_grad():
            for bs in (48, 120):
                torch.cuda.synchronize(); ts = time.time()
                for i in range(0, 120, bs):
                    run_cross_encoder(lm, adapter, heads, [inp.atomic("Are pine needles part of an ombrel's diet?", s, p) for s, p in atoms[i:i + bs]], dev)
                torch.cuda.synchronize(); print(f"inference 120 atoms bs={bs}: {time.time() - ts:.3f}s", flush=True)
        return

    nli_tr, nli_dev = load_nli(Path(args.nli_mix))
    items = load_items(RAW)
    extra = {r["item_id"]: r for r in load_items(CONTRAST)}
    for it in items:
        for f in CONTRAST_FIELDS:
            it[f] = extra.get(it["item_id"], {}).get(f, [])
    ext_forms = extractor_forms(agent, items)
    pairs = build_pairs(items, ext_forms, args.seed)
    train = [p for p in pairs if not _is_dev(p["item_id"], 10)]
    devset = [p for p in pairs if _is_dev(p["item_id"], 10)]
    dev_orig = [p for p in devset if p["field"] not in CONTRAST_FIELDS]
    dev_items = [it for it in items if _is_dev(it["item_id"], 10)]
    forms = {it["item_id"]: [(it["subject"].strip(), it["predicate"].strip())] + ([ext_forms[it["item_id"]]] if it["item_id"] in ext_forms else []) for it in items}
    train_by_lang: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if not _is_dev(it["item_id"], 10):
            train_by_lang[it["lang"]].append(it)
    # Run-time-like candidate pool over the TRAINING facts, built exactly like the dev 1-to-many pool: every fact in all
    # its surface forms + its predicate under 2 other subjects. Hard negatives for a clause are drawn from this pool
    # minus the clause's own fact (iteration 3: the run-time pool has 117-142 candidates, the listwise group only ~8).
    pool_rng = random.Random(args.seed + 1)
    train_pool: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for lang, its in train_by_lang.items():
        for it in its:
            for s_, q_ in forms[it["item_id"]]:
                train_pool[lang].append((it["item_id"], s_, q_))
            others = [o for o in its if o["item_id"] != it["item_id"]]
            for o in pool_rng.sample(others, min(2, len(others))):
                train_pool[lang].append(("", o["subject"].strip(), it["predicate"].strip()))
    if args.dev_limit:
        nli_dev = nli_dev[: args.dev_limit]
        dev_orig = dev_orig[: args.dev_limit]
        devset = devset[: args.dev_limit]
    del agent  # LM stays referenced by `lm`
    print(f"nli train={len(nli_tr)} dev={len(nli_dev)} | atomic train={len(train)} dev={len(devset)} (orig {len(dev_orig)}) "
          f"mix={dict(Counter(MATCH_NAMES[p['label']] for p in train))} ({time.time() - t0:.0f}s)", flush=True)

    if args.eval_only:
        from models.atomic_matcher import load_cross_encoder

        blob = torch.load(args.eval_only, map_location=dev, weights_only=True)
        sel = load_cross_encoder(blob, lm, inp.vocab, dev)
        rep = {"checkpoint": args.eval_only, "extra": blob.get("extra"),
               "nli_dev": eval_nli(lm, sel.adapter, sel.heads, inp, nli_dev, dev),
               "atomic_orig": eval_atomic(lm, sel.adapter, sel.heads, inp, dev_orig, dev),
               "atomic_with_contrast": eval_atomic(lm, sel.adapter, sel.heads, inp, devset, dev),
               "one_vs_many_orig": one_vs_many_ce(lm, sel.adapter, sel.heads, inp, dev_items, dev_orig, forms, dev, args.ovm_clauses, args.seed)}
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "eval_selected.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: rep[k] for k in ("extra", "one_vs_many_orig")}, ensure_ascii=False), flush=True)
        return
    lab_cnt = Counter(p["label"] for p in train)
    cls_w = torch.tensor([len(train) / (N_MATCH * max(1, lab_cnt[c])) for c in range(N_MATCH)], dtype=torch.float32, device=dev)
    params = list(adapter.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.fp16))
    steps_b = args.stage_b_epochs * ((len(train) + args.batch - 1) // args.batch)
    n_nli_b = int(steps_b * args.nli_mix_b / max(1e-9, 1 - args.nli_mix_b))
    # One learning-rate cycle PER STAGE (iteration 1 used one cycle across both stages, so Stage B, where the 4-way
    # head is first trained, started at ~16% of the peak learning rate and only decayed from there).
    sched_box: dict[str, Any] = {}

    def new_cycle(n_steps: int, max_lr: float) -> None:
        for g in opt.param_groups:
            g["lr"] = max_lr / 25.0
        sched_box["sched"] = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=max(1, n_steps), pct_start=0.05)
        sched_box["total"] = max(1, n_steps)

    new_cycle(args.stage_a_steps, args.lr)
    run_loss: list[float] = []
    history: list[dict] = []
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def step(loss: torch.Tensor) -> None:
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        run_loss.append(float(loss.detach().float().item()))
        # NLI steps in Stage B are drawn at random, so the planned total can be exceeded by a few steps:
        # hold the final (lowest) learning rate instead of crashing (2026-12-05, iteration 1 crashed at 5,345/5,344).
        sc = sched_box["sched"]
        if sc.last_epoch + 1 < sched_box["total"]:
            sc.step()

    def nli_batch() -> torch.Tensor:
        b = rng.sample(nli_tr, args.batch)
        _, nl = run_cross_encoder(lm, adapter, heads, [inp.nli(r["premise"], r["hypothesis"]) for r in b], dev)
        return F.cross_entropy(nl.float(), torch.tensor([NLI_IDS[r["label"]] for r in b], device=dev), label_smoothing=0.05)

    def evaluate(tag: str, with_ovm: bool, ovm_clauses: int | None = None) -> dict:
        ev = {"tag": tag, "train_loss_mean": round(sum(run_loss) / max(1, len(run_loss)), 4),
              "lr": opt.param_groups[0]["lr"], "nli_dev": eval_nli(lm, adapter, heads, inp, nli_dev, dev),
              "atomic_orig": eval_atomic(lm, adapter, heads, inp, dev_orig, dev),
              "atomic_with_contrast": eval_atomic(lm, adapter, heads, inp, devset, dev)}
        if with_ovm:
            ev["one_vs_many_orig"] = one_vs_many_ce(lm, adapter, heads, inp, dev_items, dev_orig, forms, dev, ovm_clauses or args.ovm_clauses, args.seed)
        run_loss.clear()
        adapter.train(); heads.train()
        o, c = ev["atomic_orig"], ev["atomic_with_contrast"]
        print(f"[{tag}] loss={ev['train_loss_mean']} lr={ev['lr']:.2e} nli acc={ev['nli_dev']['accuracy']} en={ev['nli_dev']['acc_en']} ja={ev['nli_dev']['acc_ja']} | "
              f"orig F1={o['macro_f1']} same={o['recall']['same']} excl={o['recall']['exclusive']} sum={o['same_plus_exclusive_recall']} gap={o['lang_gap']} | "
              f"contrast F1={c['macro_f1']} same={c['recall']['same']} excl={c['recall']['exclusive']}"
              + (f" | ovm other={ev['one_vs_many_orig']['other_wins_rate_on_settling_clauses']} false={ev['one_vs_many_orig']['false_settle_rate_on_unrelated_clauses']} wrongpol={ev['one_vs_many_orig']['wrong_polarity_rate_on_settling_clauses']}" if with_ovm else ""),
              flush=True)
        history.append(ev)
        (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")
        return ev

    def score(ev: dict) -> float:
        o, c = ev["atomic_orig"], ev["atomic_with_contrast"]
        sc = o["macro_f1"] + c["macro_f1"] + min(o["recall"]["same"], o["recall"]["exclusive"]) + min(c["recall"]["same"], c["recall"]["exclusive"])
        ovm = ev.get("one_vs_many_orig")
        if ovm:  # run-time view: other-fact wins, false settles on unrelated clauses, wrong polarity all cost
            sc += 2.0 - ovm["other_wins_rate_on_settling_clauses"] - ovm["false_settle_rate_on_unrelated_clauses"] - ovm["wrong_polarity_rate_on_settling_clauses"]
        return sc

    def mine_hard(batch: list[dict]) -> list[list[tuple[str, str]]]:
        """For each clause: the k pool candidates (other facts) the current matcher settles most strongly."""
        if args.hard_neg_k <= 0:
            return [[] for _ in batch]
        cand_lists, seqs = [], []
        for p in batch:
            pool = [c for c in train_pool[p["lang"]] if c[0] != p["item_id"]]
            cands = rng.sample(pool, min(args.hard_neg_pool, len(pool)))
            cand_lists.append(cands)
            seqs.extend(inp.atomic(p["clause"], s_, q_) for _, s_, q_ in cands)
        settle_p: list[float] = []
        with torch.no_grad():
            for i in range(0, len(seqs), 192):
                lg, _ = run_cross_encoder(lm, adapter, heads, seqs[i : i + 192], dev)
                settle_p.extend((1.0 - F.softmax(lg.float(), dim=-1)[:, MATCH_IDS["unrelated"]]).tolist())
        out_h, k = [], 0
        for cands in cand_lists:
            sc = settle_p[k : k + len(cands)]
            k += len(cands)
            top = sorted(range(len(cands)), key=lambda j: -sc[j])[: args.hard_neg_k]
            out_h.append([(cands[j][1], cands[j][2]) for j in top])
        return out_h

    adapter.train(); heads.train()
    # ---- Stage A: NLI ----
    for s in range(1, args.stage_a_steps + 1):
        step(nli_batch())
        if s % args.eval_every == 0 or s == args.stage_a_steps:
            evaluate(f"A{s}", with_ovm=False)
            save_cross_encoder(out / "stage_a.pt", adapter, heads, extra={"stage": "A", "step": s})
    # ---- Stage B: atomic (+ NLI mix) ----
    new_cycle(steps_b + int(n_nli_b * 1.1) + 50, args.lr_b or args.lr)
    best, best_ev = -1.0, None
    unrel = MATCH_IDS["unrelated"]
    gstep = 0
    for ep in range(args.stage_b_epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            batch = [train[j] for j in order[i : i + args.batch]]
            flat, labels, own_idx, groups = [], [], [], []
            hard = mine_hard(batch)
            for p, hard_p in zip(batch, hard):
                swapped, rand = contrastive_negatives(p, train_by_lang, forms, rng, args.n_random_neg)
                start = len(flat)
                own_idx.append(start)
                flat.append(inp.atomic(p["clause"], p["subject"], p["predicate"]))
                labels.append(p["label"])
                for s_, q_ in swapped + rand + hard_p:
                    flat.append(inp.atomic(p["clause"], s_, q_))
                    labels.append(unrel)
                if p["label"] != unrel:
                    groups.append((start, len(flat) - start))
            logits, _ = run_cross_encoder(lm, adapter, heads, flat, dev)
            logits = logits.float()
            y = torch.tensor(labels, dtype=torch.long, device=dev)
            own = torch.tensor(own_idx, dtype=torch.long, device=dev)
            y_own = y[own]
            loss = F.cross_entropy(logits[own], y_own, weight=cls_w, label_smoothing=0.05)
            settle = torch.logsumexp(torch.cat([logits[:, :unrel], logits[:, unrel + 1 :]], dim=-1), dim=-1) - logits[:, unrel]
            tgt = (y != unrel).float()
            bce = F.binary_cross_entropy_with_logits(settle, tgt, reduction="none")
            pos, neg = tgt > 0.5, tgt < 0.5
            loss = loss + 0.5 * ((bce[pos].mean() if pos.any() else 0.0) + (bce[neg].mean() if neg.any() else 0.0))
            sm = y_own != unrel
            if sm.any():
                loss = loss + F.cross_entropy(logits[own][sm][:, :unrel], y_own[sm], weight=cls_w[:unrel], label_smoothing=0.05)
            if groups:
                loss = loss + torch.stack([F.cross_entropy(settle[a : a + n].unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev)) for a, n in groups]).mean()
            step(loss)
            gstep += 1
            if args.max_b_steps and gstep >= args.max_b_steps:
                break
            if args.nli_mix_b > 0 and rng.random() < args.nli_mix_b / (1 - args.nli_mix_b):
                step(nli_batch())
            if gstep % args.eval_every == 0:
                ev = evaluate(f"B{ep + 1}.{gstep}", with_ovm=True, ovm_clauses=args.ovm_select_clauses)
                sc = score(ev)
                if sc > best:
                    best, best_ev = sc, ev
                    save_cross_encoder(out / "atomic_matcher.pt", adapter, heads, extra={"stage": "B", "step": gstep, "score": sc})
        ev = evaluate(f"B{ep + 1}.end", with_ovm=True, ovm_clauses=args.ovm_select_clauses)
        sc = score(ev)
        if sc > best:
            best, best_ev = sc, ev
            save_cross_encoder(out / "atomic_matcher.pt", adapter, heads, extra={"stage": "B", "step": gstep, "score": sc})
    # final run-time-like 1-to-many for the selected checkpoint
    from models.atomic_matcher import load_cross_encoder

    blob = torch.load(out / "atomic_matcher.pt", map_location=dev, weights_only=True)
    sel = load_cross_encoder(blob, lm, inp.vocab, dev)
    sel_ev = {"tag": "selected", "extra": blob.get("extra"), "nli_dev": eval_nli(lm, sel.adapter, sel.heads, inp, nli_dev, dev),
              "atomic_orig": eval_atomic(lm, sel.adapter, sel.heads, inp, dev_orig, dev),
              "atomic_with_contrast": eval_atomic(lm, sel.adapter, sel.heads, inp, devset, dev),
              "one_vs_many_orig": one_vs_many_ce(lm, sel.adapter, sel.heads, inp, dev_items, dev_orig, forms, dev, args.ovm_clauses, args.seed)}
    report = {"args": vars(args), "trainable_params": n_train, "selected": sel_ev, "elapsed_s": round(time.time() - t0, 1)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: sel_ev[k] for k in ("extra", "nli_dev", "one_vs_many_orig")}, ensure_ascii=False)[:3000], flush=True)


if __name__ == "__main__":
    main()
