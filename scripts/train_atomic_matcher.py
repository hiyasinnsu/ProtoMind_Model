"""Train the 1-to-1 atomic proposition matcher head on frozen ProtoMindLM states (Principles #4 / #5 / #7).

Input: `data_jpn_v2/atomic_match_raw.jsonl` (training-only material written by the parent role, see
`scripts/build_atomic_match_data.py`). Model selection uses a dev split carved out of that material by item
(never the internal hold-out, the practice set or the diverse prose set).

Memory side: half of the pairs use the parent's clean `(subject, predicate)`; the other half use what OUR OWN
extractor stores for the fact sentence when it yields exactly one positive property claim, so the matcher sees the
noisy slot surfaces it meets at run time (no rule on words; the structural condition is "one claim from one fact").

Usage:
  python scripts/train_atomic_matcher.py --model-dir runs/stage8_pm_v7_2_s2c --out-dir runs/atomic_matcher_v1
"""

from __future__ import annotations

import argparse
import hashlib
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
    AtomicMatcherHead,
    build_memory_side,
    pad_states,
    save_atomic_matcher,
)
from models.protomind_core import N_MATCH, REL_IS_A  # noqa: E402
from scripts.build_atomic_contrast_data import CONTRAST_FIELDS  # noqa: E402
from scripts.build_atomic_match_data import FIELD_COUNTS, FIELDS, contains_forbidden  # noqa: E402

RAW = ROOT / "data_jpn_v2" / "atomic_match_raw.jsonl"
N_SAMPLED_UNRELATED = 2


def _is_dev(item_id: str, dev_mod: int) -> bool:
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest(), 16) % dev_mod == 0


def load_items(path: Path) -> list[dict[str, Any]]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if contains_forbidden(json.dumps(row, ensure_ascii=False)):
            raise RuntimeError(f"forbidden evaluation-domain word in training material: {row['item_id']}")
        items.append(row)
    return items


def extractor_forms(agent: Any, items: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """`item_id -> (subject, predicate)` as our own hybrid extractor stores the fact (only when unambiguous)."""
    out: dict[str, tuple[str, str]] = {}
    agent.extractor_mode = "hybrid"
    reg = agent.core.registry
    for it in items:
        try:
            props = agent._extract_turn_props_with_mode(it["fact"], speaker_id=2, turn_id=1, doc_id="aug")
        except Exception:
            continue
        cands = {
            (p.entity_id, p.element_id)
            for p in props
            if p.entity_id is not None and p.element_id is not None and p.element_id != REL_IS_A
            and p.polarity > 0 and p.target_entity_id is None
        }
        if len(cands) != 1:
            continue
        ent, el = next(iter(cands))
        subj = (reg.concept_name(ent) or "").strip()
        pred = (reg.element_surface(el) or reg.element_name(el) or "").strip()
        if subj and pred and subj != "?":
            out[it["item_id"]] = (subj, pred)
    return out


def build_pairs(items: list[dict[str, Any]], ext_forms: dict[str, tuple[str, str]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_lang[it["lang"]].append(it)
    pairs: list[dict[str, Any]] = []
    for it in items:
        clean = (it["subject"].strip(), it["predicate"].strip())
        ext = ext_forms.get(it["item_id"])

        def _form() -> tuple[tuple[str, str], str]:
            if ext is not None and rng.random() < 0.5:
                return ext, "extracted"
            return clean, "clean"

        clauses: list[tuple[str, str, str]] = [(it["fact"].strip(), "same", "fact")]
        for f, n in FIELD_COUNTS.items():
            for c in it[f][:n]:
                clauses.append((c.strip(), FIELDS[f], f))
        # Iteration 4 contrast material (same-shape paraphrase vs incompatible alternative of the same fact)
        for f, rel in CONTRAST_FIELDS.items():
            for c in it.get(f, []):
                clauses.append((c.strip(), rel, f))
        others = [o for o in by_lang[it["lang"]] if o["subject"].strip().lower() != it["subject"].strip().lower()]
        for o in rng.sample(others, min(N_SAMPLED_UNRELATED, len(others))):
            pool = [o["fact"]] + [c for f in ("same_q", "same_s", "negated_s", "unrelated_q") for c in o[f]]
            clauses.append((rng.choice(pool).strip(), "unrelated", "sampled_other_fact"))
        for text, rel, field in clauses:
            (subj, pred), form = _form()
            pairs.append({
                "item_id": it["item_id"], "lang": it["lang"], "name_kind": it.get("name_kind", ""),
                "subject": subj, "predicate": pred, "clause": text,
                "label": MATCH_IDS[rel], "field": field, "form": form,
            })
    return pairs


@torch.no_grad()
def cache_states(lm: Any, vocab: Any, device: torch.device, texts: set[str]) -> dict[str, torch.Tensor]:
    cache: dict[str, torch.Tensor] = {}
    ctx = int(getattr(lm, "ctx", 512))
    for i, t in enumerate(sorted(texts)):
        ids = vocab.encode(t.strip()) if t.strip() else []
        if not ids:
            cache[t] = torch.zeros(0, int(lm.d_model), dtype=torch.float16)
            continue
        x = torch.tensor(ids[:ctx], dtype=torch.long, device=device).unsqueeze(0)
        cache[t] = lm.encode_hidden(x).squeeze(0).to(dtype=torch.float16, device="cpu")
        if (i + 1) % 2000 == 0:
            print(f"  cached {i + 1}/{len(texts)}", flush=True)
    return cache


def batch_logits(head: AtomicMatcherHead, batch: list[dict[str, Any]], cache: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    mem_h, mem_seg, mem_mask = build_memory_side(
        [cache[p["subject"]] for p in batch], [cache[p["predicate"]] for p in batch], device
    )
    cl_h, cl_mask = pad_states([cache[p["clause"]] for p in batch], device)
    return head(mem_h, mem_seg, mem_mask, cl_h, cl_mask)


def evaluate(head: AtomicMatcherHead, pairs: list[dict[str, Any]], cache: dict[str, torch.Tensor], device: torch.device) -> dict[str, Any]:
    head.eval()
    preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(pairs), 256):
            preds.extend(batch_logits(head, pairs[i : i + 256], cache, device).argmax(dim=-1).tolist())
    gold = [p["label"] for p in pairs]
    conf = [[0] * N_MATCH for _ in range(N_MATCH)]
    for g, pr in zip(gold, preds):
        conf[g][pr] += 1
    per_class = {}
    f1s = []
    for c in range(N_MATCH):
        tp = conf[c][c]
        fp = sum(conf[g][c] for g in range(N_MATCH)) - tp
        fn = sum(conf[c]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per_class[MATCH_NAMES[c]] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "n": sum(conf[c])}

    def _acc(key: str) -> dict[str, str]:
        groups: dict[str, list[int]] = defaultdict(list)
        for p, pr in zip(pairs, preds):
            groups[str(p[key])].append(int(pr == p["label"]))
        return {k: f"{sum(v)}/{len(v)} ({sum(v) / len(v):.3f})" for k, v in sorted(groups.items())}

    # Settling errors that would turn into a wrong answer (not just an escape to "unknown")
    settle_wrong = sum(
        1 for g, pr in zip(gold, preds)
        if g != pr and pr != MATCH_IDS["unrelated"] and not ({g, pr} == {MATCH_IDS["negated"], MATCH_IDS["exclusive"]})
    )
    return {
        "n": len(pairs),
        "accuracy": round(sum(int(g == p) for g, p in zip(gold, preds)) / max(1, len(pairs)), 4),
        "macro_f1": round(sum(f1s) / N_MATCH, 4),
        "per_class": per_class,
        "by_lang": _acc("lang"),
        "by_field": _acc("field"),
        "by_form": _acc("form"),
        "by_name_kind": _acc("name_kind"),
        "confusion_gold_rows_pred_cols": {MATCH_NAMES[g]: {MATCH_NAMES[c]: conf[g][c] for c in range(N_MATCH)} for g in range(N_MATCH)},
        "wrong_settling_errors": settle_wrong,
    }


def one_vs_many(
    head: AtomicMatcherHead,
    items: list[dict[str, Any]],
    devset: list[dict[str, Any]],
    cache: dict[str, torch.Tensor],
    device: torch.device,
    forms: dict[str, list[tuple[str, str]]] | None = None,
    n_swapped_per_fact: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    """Run-time view: each dev clause against a memory pool of its language, the most confident settling atom wins.

    The pool mimics run time: every dev fact in all its surface forms (clean and our extractor's), plus, per fact,
    `n_swapped_per_fact` atoms carrying its predicate under another dev subject (the shape of inherited atoms).
    Outcomes per clause: `own` (one of its own fact's atoms settles it with the gold relation), `other` (any other
    atom settles it), `wrong_rel` (own fact settles with a wrong relation), `none` (nothing settles).
    For clauses whose gold relation is `unrelated`, the right outcome is `none`.
    """
    head.eval()
    unrelated = MATCH_IDS["unrelated"]
    rng = random.Random(seed)
    pools: dict[str, list[tuple[str, str, str]]] = defaultdict(list)  # lang -> (item_id or "", subject, predicate)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_lang[it["lang"]].append(it)
    for lang, its in by_lang.items():
        for it in its:
            fl = (forms or {}).get(it["item_id"]) or [(it["subject"].strip(), it["predicate"].strip())]
            for s_, p_ in fl:
                pools[lang].append((it["item_id"], s_, p_))
            others = [o for o in its if o["item_id"] != it["item_id"]]
            for o in rng.sample(others, min(n_swapped_per_fact, len(others))):
                pools[lang].append(("", o["subject"].strip(), it["predicate"].strip()))
    sign = {MATCH_IDS["same"]: 1, MATCH_IDS["negated"]: -1, MATCH_IDS["exclusive"]: -1}
    outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    wrong_pol = 0
    for p in devset:
        if p["field"] == "sampled_other_fact":
            continue
        pool = pools[p["lang"]]
        with torch.no_grad():
            probs_all = []
            for i in range(0, len(pool), 256):
                chunk = pool[i : i + 256]
                batch = [{"subject": s_, "predicate": p_, "clause": p["clause"]} for _, s_, p_ in chunk]
                probs_all.append(F.softmax(batch_logits(head, batch, cache, device), dim=-1).cpu())
            probs = torch.cat(probs_all, dim=0)
        conf, rel = probs.max(dim=-1)
        best_i, best_c = -1, -1.0
        for i, (r, c) in enumerate(zip(rel.tolist(), conf.tolist())):
            if r != unrelated and c > best_c:
                best_i, best_c = i, c
        if best_i < 0:
            out = "none"
        elif pool[best_i][0] != p["item_id"]:
            out = "other"
        else:
            out = "own" if int(rel[best_i]) == p["label"] else "wrong_rel"
            if p["label"] != unrelated and sign.get(int(rel[best_i])) != sign.get(p["label"]):
                wrong_pol += 1
        outcomes["gold_" + MATCH_NAMES[p["label"]]][out] += 1
        outcomes["lang_" + p["lang"]][out] += 1
    res: dict[str, Any] = {k: dict(v) for k, v in sorted(outcomes.items())}
    settled_gold = [k for k in res if k.startswith("gold_") and k != "gold_unrelated"]
    n_set = sum(sum(res[k].values()) for k in settled_gold)
    res["pool_size"] = {lg: len(v) for lg, v in pools.items()}
    res["other_wins_rate_on_settling_clauses"] = round(sum(res[k].get("other", 0) for k in settled_gold) / max(1, n_set), 4)
    n_un = sum(res.get("gold_unrelated", {}).values())
    res["false_settle_rate_on_unrelated_clauses"] = round(
        (n_un - res.get("gold_unrelated", {}).get("none", 0)) / max(1, n_un), 4
    )
    res["wrong_polarity_rate_on_settling_clauses"] = round(wrong_pol / max(1, n_set), 4)
    ok = sum(res.get(k, {}).get("own", 0) for k in settled_gold) + res.get("gold_unrelated", {}).get("none", 0)
    res["runtime_correct_rate"] = round(ok / max(1, n_set + n_un), 4)
    return res


def contrastive_negatives(
    p: dict[str, Any],
    by_lang: dict[str, list[dict[str, Any]]],
    forms: dict[str, list[tuple[str, str]]],
    rng: random.Random,
    n_random: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Claims that must NOT settle `p['clause']`: the same predicate under another subject, the same subject with
    another fact's predicate (both recombined, so the label is fixed by construction), and other facts' claims."""
    others = [o for o in by_lang[p["lang"]] if o["item_id"] != p["item_id"]]
    o1, o2 = rng.sample(others, 2)
    s_other = rng.choice(forms[o1["item_id"]])[0]
    p_other = rng.choice(forms[o2["item_id"]])[1]
    swapped = [(s_other, p["predicate"]), (p["subject"], p_other)]
    rand = [rng.choice(forms[o["item_id"]]) for o in rng.sample(others, min(n_random, len(others)))]
    return swapped, rand


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-hid", type=int, default=256)
    ap.add_argument("--dev-mod", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--no-extractor-forms", action="store_true")
    ap.add_argument("--contrastive", action="store_true",
                    help="pair every clause also with recombined/other claims (unrelated) and add a listwise loss")
    ap.add_argument("--n-random-neg", type=int, default=6)
    ap.add_argument("--select", choices=("macro_f1", "runtime", "combined"), default="macro_f1")
    ap.add_argument("--loss", choices=("joint", "split"), default="joint",
                    help="split: weighted 4-way loss on the own pairs + settle/unrelated binary and listwise losses on the "
                         "contrastive pool + same/negated/exclusive discrimination on settling pairs")
    ap.add_argument("--n-self-layers", type=int, default=0)
    ap.add_argument("--contrast-raw", default="", help="iteration 4 contrast material (jsonl keyed by item_id)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    agent = UnifiedProtoMindChat.load(Path(args.model_dir), device=dev)
    items = load_items(Path(args.raw))
    if args.contrast_raw:
        extra = {r["item_id"]: r for r in load_items(Path(args.contrast_raw))}
        for it in items:
            for f in CONTRAST_FIELDS:
                if it["item_id"] in extra:
                    it[f] = extra[it["item_id"]].get(f, [])
        print(f"contrast material for {sum(1 for it in items if it['item_id'] in extra)} items", flush=True)
    ext_forms = {} if args.no_extractor_forms else extractor_forms(agent, items)
    print(f"items={len(items)} extractor_forms={len(ext_forms)} ({time.time() - t0:.0f}s)", flush=True)
    pairs = build_pairs(items, ext_forms, args.seed)
    train = [p for p in pairs if not _is_dev(p["item_id"], args.dev_mod)]
    devset = [p for p in pairs if _is_dev(p["item_id"], args.dev_mod)]
    texts = {p[k] for p in pairs for k in ("subject", "predicate", "clause")}
    texts |= {it[k].strip() for it in items for k in ("subject", "predicate")}
    texts |= {t for sp in ext_forms.values() for t in sp}
    forms: dict[str, list[tuple[str, str]]] = {
        it["item_id"]: [(it["subject"].strip(), it["predicate"].strip())] + ([ext_forms[it["item_id"]]] if it["item_id"] in ext_forms else [])
        for it in items
    }
    train_items_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        if not _is_dev(it["item_id"], args.dev_mod):
            train_items_by_lang[it["lang"]].append(it)
    dev_items = [it for it in items if _is_dev(it["item_id"], args.dev_mod)]
    cache = cache_states(agent.lm, agent.vocab, dev, texts)
    d_model = int(agent.lm.d_model)
    del agent
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"pairs train={len(train)} dev={len(devset)} texts={len(texts)} label_mix={dict(Counter(MATCH_NAMES[p['label']] for p in train))} ({time.time() - t0:.0f}s)", flush=True)

    head = AtomicMatcherHead(d_model=d_model, d_hid=args.d_hid, n_self_layers=args.n_self_layers).to(dev)
    lab_cnt = Counter(p["label"] for p in train)
    cls_w = torch.tensor([len(train) / (N_MATCH * max(1, lab_cnt[c])) for c in range(N_MATCH)], dtype=torch.float32, device=dev)
    print(f"class weights {[round(float(w), 3) for w in cls_w]}", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, total_steps), pct_start=0.1)
    rng = random.Random(args.seed)
    best: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    history = []
    for ep in range(args.epochs):
        head.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        tot = 0.0
        for i in range(0, len(order), args.batch):
            batch = [train[j] for j in order[i : i + args.batch]]
            if not args.contrastive:
                logits = batch_logits(head, batch, cache, dev)
                y = torch.tensor([p["label"] for p in batch], dtype=torch.long, device=dev)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            else:
                unrel = MATCH_IDS["unrelated"]
                flat: list[dict[str, Any]] = []
                labels: list[int] = []
                groups: list[tuple[int, int]] = []  # (start, size) of listwise groups (own first)
                own_idx: list[int] = []
                for p in batch:
                    swapped, rand = contrastive_negatives(p, train_items_by_lang, forms, rng, args.n_random_neg)
                    start = len(flat)
                    own_idx.append(start)
                    flat.append(p)
                    labels.append(p["label"])
                    for s_, p_ in swapped + rand:
                        flat.append({"subject": s_, "predicate": p_, "clause": p["clause"]})
                        labels.append(unrel)
                    if p["label"] != unrel:
                        groups.append((start, len(flat) - start))
                logits = batch_logits(head, flat, cache, dev)
                y = torch.tensor(labels, dtype=torch.long, device=dev)
                settle = torch.logsumexp(torch.cat([logits[:, :unrel], logits[:, unrel + 1 :]], dim=-1), dim=-1) - logits[:, unrel]
                if args.loss == "joint":
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                else:
                    own_rows = torch.tensor(own_idx, dtype=torch.long, device=dev)
                    y_own = y[own_rows]
                    # (i) 4-way classification on the original pairs only, inverse-frequency class weights
                    loss = F.cross_entropy(logits[own_rows], y_own, weight=cls_w, label_smoothing=0.05)
                    # (ii) settle vs unrelated on the whole contrastive pool, positives and negatives balanced
                    tgt = (y != unrel).float()
                    bce = F.binary_cross_entropy_with_logits(settle, tgt, reduction="none")
                    pos, neg = tgt > 0.5, tgt < 0.5
                    l_bin = (bce[pos].mean() if pos.any() else 0.0) + (bce[neg].mean() if neg.any() else 0.0)
                    loss = loss + 0.5 * l_bin
                    # (iii) same / negated / exclusive among settling pairs only
                    set_mask = y_own != unrel
                    if set_mask.any():
                        loss = loss + F.cross_entropy(
                            logits[own_rows][set_mask][:, :unrel], y_own[set_mask], weight=cls_w[:unrel], label_smoothing=0.05
                        )
                if groups:
                    lw = torch.stack([F.cross_entropy(settle[s0 : s0 + n].unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev)) for s0, n in groups])
                    loss = loss + lw.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item()) * len(batch)
        ev = evaluate(head, devset, cache, dev)
        if args.select in ("runtime", "combined"):
            ev["one_vs_many"] = one_vs_many(head, dev_items, devset, cache, dev, forms=forms, seed=args.seed)
            ovm = ev["one_vs_many"]
            ev["select_score"] = (
                ovm["runtime_correct_rate"] if args.select == "runtime"
                else round(ovm["runtime_correct_rate"] + ev["macro_f1"] - ovm["wrong_polarity_rate_on_settling_clauses"], 4)
            )
        else:
            ev["select_score"] = ev["macro_f1"]
        history.append({"epoch": ep + 1, "train_loss": round(tot / max(1, len(train)), 4), "dev_acc": ev["accuracy"], "dev_macro_f1": ev["macro_f1"], "select_score": ev["select_score"]})
        ovm_s = ev.get("one_vs_many", {})
        print(f"ep{ep + 1} loss={tot / max(1, len(train)):.4f} dev_acc={ev['accuracy']} dev_f1={ev['macro_f1']} "
              f"excl_rec={ev['per_class']['exclusive']['recall']} select={ev['select_score']} "
              f"other={ovm_s.get('other_wins_rate_on_settling_clauses')} false_settle={ovm_s.get('false_settle_rate_on_unrelated_clauses')} "
              f"wrong_pol={ovm_s.get('wrong_polarity_rate_on_settling_clauses')} by_lang={ev['by_lang']}", flush=True)
        if best is None or ev["select_score"] > best["select_score"]:
            best = {**ev, "epoch": ep + 1}
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    assert best is not None and best_state is not None
    head.load_state_dict(best_state)
    best["one_vs_many"] = one_vs_many(head, dev_items, devset, cache, dev, forms=forms, seed=args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_atomic_matcher(out / "atomic_matcher.pt", head, extra={"model_dir": args.model_dir, "best_epoch": best["epoch"]})
    report = {
        "model_dir": args.model_dir, "raw": args.raw, "n_items": len(items), "n_extractor_forms": len(ext_forms),
        "n_train": len(train), "n_dev": len(devset),
        "train_label_mix": dict(Counter(MATCH_NAMES[p["label"]] for p in train)),
        "train_lang_mix": dict(Counter(p["lang"] for p in train)),
        "config": head.config(), "args": vars(args), "history": history, "best_dev": best,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "atomic_matcher_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(best, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
