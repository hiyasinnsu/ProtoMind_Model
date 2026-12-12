"""Train the cross-encoder atomic matcher: our own frozen ProtoMindLM + detachable LoRA + NLI / atomic heads.

Stage A: public multilingual NLI (data_jpn_v2/nli_mix_v1.jsonl, EN:JA = 50:50), 3-way entail/neutral/contradict.
Stage B: atomic material (atomic_match_raw + atomic_match_contrast_raw) with run-time-like contrastive negatives,
         4-way same/negated/exclusive/unrelated + settle-vs-unrelated + listwise, NLI mixed in to keep Stage A.
         Optional (iteration 3): hard negatives mined on the fly by the current matcher from a run-time-like pool of
         the training facts (`--hard-neg-k`), and `--init-from` to continue from a saved checkpoint.
Model selection uses dev splits only (NLI dev, atomic dev). The evaluation sets are never read here.

cross_matcher_v4 (2026-12-06). With the default arguments every step below is off and the run is the v3 run (same
data, same split, same random draws, 4-way head):
- `--n-match 5` adds the asymmetric ENTAILED relation; `--init-from` a 4-way checkpoint then copies rows 0..3 of the
  relation head and initialises the ENTAILED row fresh (layers / rank must match, a clear error otherwise).
- `--old-review-ratio R` (0 <= R < 1): with v4 families, each epoch mixes ALL new pairs with a fresh random sample of
  the earlier pairs so that the earlier ones are R of the epoch (review against forgetting / small-data over-fit).
- `--export-frozen-dev F` writes the dev pairs and the 1-to-many pools / clause subsamples exactly as this run would
  build them (sha256 in `F.sha256`); `--frozen-dev F` evaluates / selects on that file instead (hash checked) and keeps
  every item / family in it out of training, so v3 and v4 are compared on the same pairs.
- 1-to-many and hard negatives are family aware: an atom of another item of the clause's family is not a negative.
- Model selection adds the adaptation dev (`ADAPT_SCORE_TERMS`, fixed below) when v4 families are present.

Usage:
  python scripts/train_cross_matcher.py --measure-speed
  python scripts/train_cross_matcher.py --out-dir runs/cross_matcher_v1
  python scripts/train_cross_matcher.py --eval-only runs/cross_matcher_v3/atomic_matcher.pt \
      --frozen-dev runs/cross_matcher_v4/frozen_orig_dev.json --out-dir runs/cross_matcher_v4/eval_v3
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
    LEGACY_N_MATCH,
    MATCH_IDS,
    MATCH_NAMES,
    NLI_NAMES,
    CrossEncoderHeads,
    CrossEncoderInput,
    LoRAAdapter,
    init_cross_encoder_from,
    run_cross_encoder,
    save_cross_encoder,
)
from models.protomind_core import atomic_verdict_polarity  # noqa: E402
from scripts.build_atomic_contrast_data import CONTRAST_FIELDS  # noqa: E402
from scripts.build_cross_v4_data import ENTAILED_FIELDS, RELATED_FIELDS, SAME_FIELDS, text_key  # noqa: E402
from scripts.train_atomic_matcher import (  # noqa: E402
    RAW,
    _is_dev,
    argmax_floor,
    assign_families,
    atomic_contrast_loss,
    build_ovm_pools,
    build_pairs,
    clause_sources,
    contrastive_negatives,
    extractor_forms,
    family_of,
    load_extra_raw,
    load_items,
    load_v3b_forms,
    ovm_clauses,
    ovm_pool_for,
    ovm_score,
    protect_known_answers,
    require_atomic_classes,
    safe_negative,
    sync_pair_families,
    v4_items_and_pairs,
)

NLI_MIX = ROOT / "data_jpn_v2" / "nli_mix_v1.jsonl"
CONTRAST = ROOT / "data_jpn_v2" / "atomic_match_contrast_raw.jsonl"
NLI_IDS = {n: i for i, n in enumerate(NLI_NAMES)}
UNREL = MATCH_IDS["unrelated"]

# Adaptation dev of the v4 families, part of the model selection score (fixed before training, each term in [0, 1],
# weight 1). `field@role` = clause field and the memory atom it is paired with (roles: main = the detailed fact,
# coarse = the fact without its modifier, variant = the main fact under another surface form of the subject,
# related = the detailed fact under a name-sharing related subject).
ADAPT_SCORE_TERMS = (
    # modifier omitted: the detailed memory implies the coarser clause -> entailed
    ("entailed_recall", lambda f, r: f in ENTAILED_FIELDS and r in ("main", "variant"), "recall", "entailed"),
    # reverse direction: the coarse memory does not settle the detailed clause -> unrelated
    ("overdetail_unrelated", lambda f, r: f in SAME_FIELDS and r == "coarse", "unsettled", "unrelated"),
    # name-sharing parent / child subject: never settles the other subject's clause -> unrelated
    ("related_unrelated", lambda f, r: (f in RELATED_FIELDS) != (r == "related"), "unsettled", "unrelated"),
    # another surface form of the same subject (number, spelling, script) -> same
    ("variant_same", lambda f, r: f in SAME_FIELDS and r == "variant", "recall", "same"),
)
ADAPT_EXTRA_TERMS = (
    # another independent property of the same subject -> unrelated to main-fact clauses (present on short_other)
    ("other_prop_unrelated", lambda f, r: r == "other_prop" and f != "other_prop_q", "unsettled", "unrelated"),
)


def eval_score(ev: dict) -> float:
    o, c = ev["atomic_orig"], ev["atomic_with_contrast"]
    sc = o["macro_f1"] + c["macro_f1"] + min(o["recall"]["same"], o["recall"]["exclusive"]) + min(c["recall"]["same"], c["recall"]["exclusive"])
    for key in ("one_vs_many_orig", "one_vs_many_adapt"):
        ovm = ev.get(key)
        if ovm:
            sc += 2.0 - ovm["other_wins_rate_on_settling_clauses"] - ovm["false_settle_rate_on_unrelated_clauses"] - ovm["wrong_polarity_rate_on_settling_clauses"]
    if "adapt" in ev:
        sc += sum(v["value"] for v in ev["adapt"].values() if v["value"] is not None)
    return round(sc, 4)


def passes_gate(ev: dict) -> bool:
    o, c = ev["atomic_orig"], ev["atomic_with_contrast"]
    if o["macro_f1"] < 0.79 or c["macro_f1"] < 0.75:
        return False
    adapt = ev.get("adapt")
    if not adapt:
        return True
    mins = {
        "entailed_recall": 0.65,
        "overdetail_unrelated": 0.70,
        "related_unrelated": 0.75,
        "other_prop_unrelated": 0.80,
    }
    for k, req in mins.items():
        v = (adapt.get(k) or {}).get("value")
        if v is not None and v < req:
            return False
    return True


def selection_key(ev: dict) -> tuple[bool, float]:
    return (passes_gate(ev), eval_score(ev))


def relation_names(n: int) -> dict[int, str]:
    return {i: MATCH_NAMES[i] for i in range(n)}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_nli(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in (path or NLI_MIX).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "dev"]


def macro_report(gold: list[int], pred: list[int], names: tuple[str, ...] | dict,
                 pred_names: tuple[str, ...] | dict | None = None) -> dict[str, Any]:
    pred_names = names if pred_names is None else pred_names
    counts = Counter(zip(gold, pred))
    support, predicted = Counter(gold), Counter(pred)
    rec, f1s = {}, []
    for c in range(len(names)):
        tp = counts[c, c]
        pr = tp / predicted[c] if predicted[c] else 0.0
        rc = tp / support[c] if support[c] else 0.0
        if support[c]:
            f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        rec[names[c]] = round(rc, 4)
    return {"accuracy": round(sum(int(g == p) for g, p in zip(gold, pred)) / max(1, len(gold)), 4),
            "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4), "recall": rec,
            "confusion": {names[g]: {pred_names[c]: counts[g, c] for c in range(len(pred_names))}
                          for g in range(len(names))}}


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


def eval_nli(lm, adapter, heads, inp, dev_rows, device, bs: int = 64) -> dict[str, Any]:
    seqs = [inp.nli(r["premise"], r["hypothesis"]) for r in dev_rows]
    probs = predict(lm, adapter, heads, seqs, device, "nli", bs)
    pred = [max(range(3), key=lambda k: p[k]) for p in probs]
    gold = [NLI_IDS[r["label"]] for r in dev_rows]
    rep = macro_report(gold, pred, NLI_NAMES)
    for lg in ("en", "ja"):
        ix = [i for i, r in enumerate(dev_rows) if r["lang"] == lg]
        rep[f"acc_{lg}"] = round(sum(int(gold[i] == pred[i]) for i in ix) / max(1, len(ix)), 4)
    rep["lang_gap"] = round(abs(rep["acc_en"] - rep["acc_ja"]), 4)
    return rep


def atomic_report(pairs: list[dict], probs: list[list[float]], n: int, tau: float = 0.0) -> dict[str, Any]:
    pred = [argmax_floor(p, tau) for p in probs]
    gold = [p["label"] for p in pairs]
    n_gold = max(LEGACY_N_MATCH, max(gold, default=-1) + 1)
    rep = macro_report(gold, pred, relation_names(n_gold), relation_names(n))
    for lg in ("en", "ja"):
        ix = [i for i, p in enumerate(pairs) if p["lang"] == lg]
        rep[f"acc_{lg}"] = round(sum(int(gold[i] == pred[i]) for i in ix) / max(1, len(ix)), 4)
    rep["lang_gap"] = round(abs(rep["acc_en"] - rep["acc_ja"]), 4)
    rep["same_plus_exclusive_recall"] = round(rep["recall"]["same"] + rep["recall"]["exclusive"], 4)
    # Verdict agreement: does the predicted relation give the same answer as the gold one, for a remembered +1 and a
    # remembered -1 claim? (A 5-way head answering ENTAILED for a gold SAME is right for +1 and safe-unknown for -1.)
    for mem in (1, -1):
        agree = sum(int(atomic_verdict_polarity(g, mem) == atomic_verdict_polarity(q, mem)) for g, q in zip(gold, pred))
        rep[f"verdict_agree_mem{'+' if mem > 0 else '-'}1"] = round(agree / max(1, len(gold)), 4)
    return rep


def eval_atomic(lm, adapter, heads, inp, pairs, device, tau: float = 0.0, bs: int = 64) -> dict[str, Any]:
    seqs = [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in pairs]
    probs = predict(lm, adapter, heads, seqs, device, "atomic", bs)
    return atomic_report(pairs, probs, int(heads.n_match), tau)


def adapt_report(pairs: list[dict], probs: list[list[float]], tau: float = 0.0) -> dict[str, Any]:
    """`ADAPT_SCORE_TERMS` (plus optional `ADAPT_EXTRA_TERMS` when present) on the v4 dev pairs (`field@role`)."""
    out: dict[str, Any] = {}
    for name, sel, _, rel in ADAPT_SCORE_TERMS:
        ix = [i for i, p in enumerate(pairs) if p["label"] == MATCH_IDS[rel]
              and sel(p["field"].split("@")[0], p.get("role", ""))]
        correct = sum(argmax_floor(probs[i], tau) == MATCH_IDS[rel] for i in ix)
        out[name] = {"value": round(correct / len(ix), 4) if ix else None, "n": len(ix)}
    for name, sel, _, rel in ADAPT_EXTRA_TERMS:
        ix = [i for i, p in enumerate(pairs) if p["label"] == MATCH_IDS[rel]
              and sel(p["field"].split("@")[0], p.get("role", ""))]
        if ix:
            correct = sum(argmax_floor(probs[i], tau) == MATCH_IDS[rel] for i in ix)
            out[name] = {"value": round(correct / len(ix), 4), "n": len(ix)}
    return out


def ovm_probs(lm, adapter, heads, inp, cands, pools, fam_of, device, bs: int = 64,
              log_prefix: str = "", log_every: int = 0) -> tuple[list[list[tuple]], list[list[list[float]]]]:
    pools_for = [ovm_pool_for(p, pools.get(p["lang"], []), fam_of) for p in cands]
    probs_for: list[list[list[float]]] = []
    for i, (p, pl) in enumerate(zip(cands, pools_for), 1):
        probs_for.append(predict(lm, adapter, heads, [inp.atomic(p["clause"], e[1], e[2]) for e in pl], device, "atomic", bs))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if log_every > 0 and (i % log_every == 0 or i == len(cands)):
            print(f"[eval] {log_prefix} {i}/{len(cands)}", flush=True)
    return pools_for, probs_for


def one_vs_many_ce(lm, adapter, heads, inp, items, devset, forms, device, n_clauses: int, seed: int,
                   frozen: dict | None = None, tau: float = 0.0, bs: int = 64) -> dict[str, Any]:
    """Run-time-like 1-to-many on a fixed random subsample of dev clauses (pool = all dev facts in all surface
    forms + 2 subject-swapped atoms per fact, as in the head-only matcher's dev). `frozen`: pools and clause
    subsamples read from a frozen dev file instead of being rebuilt."""
    if frozen is not None:
        pools, cands, fam_of = frozen_ovm(frozen, n_clauses)
    else:
        rng = random.Random(seed)
        pools = build_ovm_pools(items, forms, rng)
        cands = ovm_clauses(devset, rng, n_clauses)
        fam_of = {it["item_id"]: family_of(it) for it in items}
    pools_for, probs_for = ovm_probs(lm, adapter, heads, inp, cands, pools, fam_of, device, bs=bs)
    res = ovm_score(cands, pools_for, probs_for, tau)
    res["pool_size"] = {k: len(v) for k, v in pools.items()}
    return res


# ---- frozen dev (the same pairs / pools for every checkpoint) --------------------------------------------------------
PAIR_KEYS = ("item_id", "family_id", "lang", "name_kind", "subject", "predicate", "clause", "label", "field", "form")


def _pair_out(p: dict) -> dict:
    d = {k: p.get(k, "") for k in PAIR_KEYS}
    d["label"] = MATCH_NAMES[p["label"]]
    for k in ("clause_item_id", "clause_family_id", "clause_subjects", "clause_lang", "atoms_by_role", "atom_polarities"):
        if k in p:
            d[k] = p[k]
    if p.get("gold_atoms"):
        d["gold_atoms"] = {k: MATCH_NAMES[v] for k, v in p["gold_atoms"].items()}
        d["role"] = p.get("role", "")
    return d


def _pair_in(d: dict) -> dict:
    p = dict(d)
    p["label"] = MATCH_IDS[d["label"]]
    if d.get("gold_atoms"):
        p["gold_atoms"] = {k: MATCH_IDS[v] for k, v in d["gold_atoms"].items()}
    return p


def export_frozen_dev(path: Path, dev_orig: list[dict], devset: list[dict], items: list[dict], forms: dict, seed: int,
                      clause_counts: tuple[int, ...], meta: dict) -> str:
    """Write the dev pairs and, per 1-to-many clause count, the pool and the clause subsample exactly as
    `one_vs_many_ce(..., n_clauses, seed)` builds them. Returns the sha256 (also written to `path.sha256`)."""
    idx = {id(p): i for i, p in enumerate(dev_orig)}
    ovm: dict[str, Any] = {}
    for n in clause_counts:
        rng = random.Random(seed)
        pools = build_ovm_pools(items, forms, rng)
        cands = ovm_clauses(dev_orig, rng, n)
        ovm[str(n)] = {"pools": {lg: [list(e) for e in v] for lg, v in pools.items()}, "clauses": [idx[id(p)] for p in cands]}
    doc = {"format": "frozen_cross_dev_v1", "meta": meta, "seed": seed,
           "dev_orig": [_pair_out(p) for p in dev_orig], "dev_with_contrast": [_pair_out(p) for p in devset],
           "family_of": {it["item_id"]: family_of(it) for it in items}, "ovm": ovm}
    data = (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=0) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    sha = sha256_bytes(data)
    Path(str(path) + ".sha256").write_bytes(f"{sha}  {path.name}\n".encode("utf-8"))
    return sha


def load_frozen_dev(path: Path, expect_sha: str = "") -> dict:
    data = path.read_bytes()
    sha = sha256_bytes(data)
    side = Path(str(path) + ".sha256")
    want = expect_sha or (side.read_text(encoding="utf-8").split()[0] if side.exists() else "")
    if not want:
        raise SystemExit(f"--frozen-dev {path}: no sha256 to check against ({side} missing, --frozen-dev-sha256 empty)")
    if sha != want:
        raise SystemExit(f"--frozen-dev {path}: sha256 {sha} != expected {want}")
    doc = json.loads(data.decode("utf-8"))
    doc["sha256"] = sha
    doc["dev_orig"] = [_pair_in(d) for d in doc["dev_orig"]]
    doc["dev_with_contrast"] = [_pair_in(d) for d in doc["dev_with_contrast"]]
    return doc


def frozen_ovm(frozen: dict, n_clauses: int) -> tuple[dict, list[dict], dict]:
    key = str(n_clauses)
    if key not in frozen["ovm"]:
        raise SystemExit(f"frozen dev has 1-to-many clause counts {sorted(frozen['ovm'])}, asked {n_clauses}")
    o = frozen["ovm"][key]
    pools = {lg: [tuple(e) for e in v] for lg, v in o["pools"].items()}
    return pools, [frozen["dev_orig"][i] for i in o["clauses"]], frozen["family_of"]


def hard_negative_pool(pool: list[tuple], p: dict, fam_of: dict[str, str]) -> list[tuple]:
    return [cand for cand in pool if cand[0] and safe_negative(p, cand, fam_of)]


def frozen_item_ids(frozen: dict, sources: dict[str, set[str]]) -> set[str]:
    """Resolve clause provenance for both current exports and earlier frozen files."""
    ids = set(frozen["family_of"]) | set(frozen["family_of"].values())
    for p in frozen["dev_orig"] + frozen["dev_with_contrast"]:
        ids.update(i for i in (p["item_id"], p["family_id"], p.get("clause_item_id"), p.get("clause_family_id")) if i)
        origins = sources.get(text_key(p["clause"]), set())
        if p["field"] == "sampled_other_fact" and not (p.get("clause_item_id") or origins):
            raise SystemExit(f"cannot resolve frozen clause provenance: {p['clause']!r}")
        ids.update(origins)
    for view in frozen["ovm"].values():
        for pool in view["pools"].values():
            for e in pool:
                ids.update(i for i in (e[0], *e[5:]) if i)
    return ids


def frozen_families(frozen: dict, items: list[dict], sources: dict[str, set[str]]) -> set[str]:
    ids = frozen_item_ids(frozen, sources)
    return {family_of(it) for it in items if it["item_id"] in ids or family_of(it) in ids}


def export_v3b_forms(agent: Any, reader_path: str, items: list[dict], out_path: Path) -> dict[str, Any]:
    """Memory forms of each fact as the reading extractor writes them: the positive property line of the fact sentence
    (structural condition only, as `extractor_forms`: kept when the reader writes exactly one)."""
    agent.attach_reading_extractor(reader_path)
    forms: dict[str, list[list[str]]] = {}
    for it in items:
        facts = agent.reading_extractor.extract(it["fact"])
        props = [f for f in facts if f["relation"] == "property" and int(f["polarity"]) > 0]
        if len(props) == 1:
            forms[it["item_id"]] = [[props[0]["subject"], props[0]["object"]]]
    doc = {"reader": reader_path, "n_items": len(items), "n_forms": len(forms), "forms": forms}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"n_items": len(items), "n_forms": len(forms)}


def partition_adapt_dev(
    dev_adapt_all: list[dict],
    adapt_items_all: list[dict],
    prefixes: tuple[str, ...] | list[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split adaptation dev pairs by item_id prefix so Stage 4.5+ keeps frozen `dev_adapt` selection."""
    prefs = tuple(pf.strip() for pf in prefixes if pf.strip())
    if not prefs:
        return list(dev_adapt_all), list(adapt_items_all), []

    def _matches(item_id: Any) -> bool:
        s = str(item_id or "")
        return any(s.startswith(pf) for pf in prefs)

    dev_adapt = [p for p in dev_adapt_all if _matches(p.get("item_id"))]
    dev_adapt_new = [p for p in dev_adapt_all if not _matches(p.get("item_id"))]
    adapt_items = [it for it in adapt_items_all if (not it.get("v4")) or _matches(it.get("item_id"))]
    return dev_adapt, adapt_items, dev_adapt_new


def verdict_matrix(n_match: int, device) -> dict[int, torch.Tensor]:
    """For atom polarity +1 / -1: the verdict each relation gives (+1 / -1 / 0), exactly as ProtoMind's core reads it."""
    return {pol: torch.tensor([float(atomic_verdict_polarity(r, pol)) for r in range(n_match)], device=device)
            for pol in (1, -1)}


def load_bags(path: str, limit: int, seed: int, errors_only: bool, dev_domains: set[str]) -> tuple[list[dict], list[dict]]:
    """Dialogue-experience bags (scripts/collect_dialogue_error_experience.py). Bags of the dev worlds are held out;
    `limit` training bags are drawn with a fixed seed (nested: a larger limit contains every smaller one)."""
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [r for r in rows if r.get("instances")]
    def _dom(r: dict) -> str:
        # the world a bag came from: stored explicitly; older rows fall back to the episode-id prefix
        return str(r.get("dom") or next((d for d in dev_domains if str(r["ep"]).startswith(d + "_")), ""))

    dev_b = [r for r in rows if _dom(r) in dev_domains and int(r.get("k", 0)) == 0]
    tr = [r for r in rows if _dom(r) not in dev_domains and (r.get("error") or not errors_only)]
    random.Random(seed).shuffle(tr)
    return (tr[:limit] if limit > 0 else tr), dev_b


def bag_loss(probs: torch.Tensor, bag: dict, vm: dict[int, torch.Tensor]) -> torch.Tensor:
    """Multiple-instance loss from what the partner said (no instance is labelled by anyone).
    truth +1/-1: at least one (atom, clause) instance should make the clause's answer `truth` (noisy-OR).
    truth 0 (the answer is not in memory): no instance should settle the clause."""
    pols = torch.tensor([1 if int(x[3]) > 0 else -1 for x in bag["instances"]], device=probs.device)
    verd = torch.stack([vm[1] if int(p) > 0 else vm[-1] for p in pols.tolist()])  # (n_inst, n_match)
    t = int(bag["truth"])
    eps = 1e-6
    if t != 0:
        c = (probs * (verd == float(t)).float()).sum(-1).clamp(eps, 1 - eps)
        p_bag = 1.0 - torch.exp(torch.log1p(-c).sum())
        return -torch.log(p_bag.clamp_min(eps))
    d = (probs * (verd != 0).float()).sum(-1).clamp(eps, 1 - eps)
    return -torch.log1p(-d).mean()


def bag_report(bags: list[dict], probs_list: list[torch.Tensor], vm: dict[int, torch.Tensor], tau: float) -> dict[str, Any]:
    """Run-time-like reading of each dev bag: the most confident settling instance decides (no precedence rules)."""
    n_ok = n_t = n_settle0 = n_0 = n_miss = n_wrong = 0
    for bag, pr in zip(bags, probs_list):
        best_p, best_v = 0.0, 0
        for inst, row in zip(bag["instances"], pr.tolist()):
            r = max(range(len(row)), key=lambda j: row[j])
            if row[r] < tau:
                continue
            v = int(vm[1 if int(inst[3]) > 0 else -1][r].item())
            if v != 0 and row[r] > best_p:
                best_p, best_v = row[r], v
        t = int(bag["truth"])
        n_ok += int(best_v == t)
        if t == 0:
            n_0 += 1
            n_settle0 += int(best_v != 0)
        else:
            n_t += 1
            n_miss += int(best_v == 0)
            n_wrong += int(best_v == -t)
    n = len(bags)
    return {"n": n, "acc": round(n_ok / max(1, n), 4), "n_answerable": n_t, "miss_rate": round(n_miss / max(1, n_t), 4),
            "wrong_pol_rate": round(n_wrong / max(1, n_t), 4), "n_unsettled": n_0,
            "false_settle_rate": round(n_settle0 / max(1, n_0), 4)}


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
    ap.add_argument("--n-match", type=int, default=4, choices=(4, 5), help="relations of the head (5 adds ENTAILED)")
    ap.add_argument("--family-key", default="item", choices=("item", "subject"))
    ap.add_argument("--extra-raw", default="", help="v4 families (scripts/build_cross_v4_data.py), comma separated")
    ap.add_argument("--v3b-forms", default="", help="memory forms written by reading_extractor_v3b (json)")
    ap.add_argument("--old-review-ratio", type=float, default=-1.0,
                    help="0 <= R < 1: earlier pairs are R of each epoch (fresh sample per epoch); < 0: all of them")
    ap.add_argument("--export-frozen-dev", default="", help="write the dev pairs / 1-to-many pools to this file and exit")
    ap.add_argument("--frozen-dev", default="", help="evaluate / select on a frozen dev file (sha256 checked)")
    ap.add_argument("--frozen-dev-sha256", default="", help="expected sha256 of --frozen-dev (default: its .sha256 file)")
    ap.add_argument("--export-v3b-forms", default="", help="write reading-extractor memory forms of the facts and exit")
    ap.add_argument("--reading-extractor", default="runs/reading_extractor_v3b/reading_extractor.pt")
    ap.add_argument("--eval-batch", type=int, default=64, help="inference batch size for predict()")
    ap.add_argument("--sweep-taus", default="", help="comma-separated confidence floors to sweep on cached dev probs during --eval-only")
    ap.add_argument("--adapt-dev-prefixes", default="", help="comma-separated item_id prefixes defining frozen dev_adapt (others go to dev_adapt_new, still held out from train)")
    ap.add_argument("--log-every", type=int, default=50, help="log Stage B progress every N steps")
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="stop Stage B gracefully if elapsed wall seconds reach cap")
    ap.add_argument("--dialogue-bags", default="", help="Step 3A (B)-1: dialogue-experience bags (jsonl)")
    ap.add_argument("--bag-limit", type=int, default=0, help="number of training bags (0: all)")
    ap.add_argument("--bag-errors-only", action="store_true", help="train only on bags where the agent's decision was wrong")
    ap.add_argument("--bag-weight", type=float, default=1.0)
    ap.add_argument("--bags-per-step", type=int, default=2)
    ap.add_argument("--bag-dev-domains", default="data_jpn_v2/small_world_cal.jsonl",
                    help="worlds whose bags are held out as the bag dev set")
    ap.add_argument("--bag-max-instances", type=int, default=96, help="instances per bag scored at once (memory cap)")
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
    inp = CrossEncoderInput(agent.vocab, max_premise=args.max_premise)
    if not args.eval_only:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        adapter = LoRAAdapter(lm, layers, r=args.r, alpha=args.alpha, dropout=0.05).to(dev)
        heads = CrossEncoderHeads(d_model=int(lm.d_model), n_match=args.n_match).to(dev)
        if args.init_from:
            blob0 = torch.load(args.init_from, map_location=dev, weights_only=True)
            try:
                info = init_cross_encoder_from(blob0, adapter, heads)
            except ValueError as e:
                raise SystemExit(str(e)) from None
            print(f"initialised from {args.init_from} {info} extra={blob0.get('extra')}", flush=True)
        n_train = sum(p.numel() for p in adapter.parameters()) + sum(p.numel() for p in heads.parameters())
        print(f"trainable params {n_train:,} layers={layers} ({time.time() - t0:.0f}s)", flush=True)

    if args.measure_speed and not args.eval_only:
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
    v4_items, v4_pairs, v4_forms = v4_items_and_pairs(
        load_extra_raw(args.extra_raw, {it["item_id"] for it in items}) if args.extra_raw else [])
    assign_families(items + v4_items, args.family_key)  # one family space over earlier facts and v4 families
    sync_pair_families(v4_pairs, v4_items)
    if args.export_v3b_forms:
        print(json.dumps(export_v3b_forms(agent, args.reading_extractor, items, Path(args.export_v3b_forms))), flush=True)
        return
    ext_forms = extractor_forms(agent, items)
    v3b = load_v3b_forms(args.v3b_forms) if args.v3b_forms else None
    old_items = items
    items = old_items + v4_items

    def fam_dev(x: dict) -> bool:
        return _is_dev(family_of(x), 10)

    frozen = load_frozen_dev(Path(args.frozen_dev), args.frozen_dev_sha256) if args.frozen_dev else None
    frozen_families_set = frozen_families(frozen, items, clause_sources(old_items)) if frozen is not None else set()

    def held(x: dict) -> bool:
        return fam_dev(x) or family_of(x) in frozen_families_set

    pairs = build_pairs(old_items, ext_forms, args.seed, extra_forms=v3b, partition=held) + v4_pairs
    devset = [p for p in pairs if fam_dev(p) and not p.get("gold_atoms")]
    dev_adapt_all = [p for p in pairs if fam_dev(p) and p.get("gold_atoms")]
    dev_orig = [p for p in devset if p["field"] not in CONTRAST_FIELDS]
    dev_items = [it for it in old_items if fam_dev(it)]
    adapt_items_all = [it for it in items if fam_dev(it)]
    adapt_prefixes = [s.strip() for s in args.adapt_dev_prefixes.split(",") if s.strip()]
    dev_adapt, adapt_items, dev_adapt_new = partition_adapt_dev(dev_adapt_all, adapt_items_all, adapt_prefixes)
    forms = {it["item_id"]: v4_forms.get(it["item_id"]) or (
        [(it["subject"].strip(), it["predicate"].strip())] + ([ext_forms[it["item_id"]]] if it["item_id"] in ext_forms else [])
        + list((v3b or {}).get(it["item_id"], []))) for it in items}
    if args.export_frozen_dev:
        meta = {"raw": RAW.relative_to(ROOT).as_posix(), "raw_sha256": sha256_bytes(RAW.read_bytes()),
                "contrast": CONTRAST.relative_to(ROOT).as_posix(), "contrast_sha256": sha256_bytes(CONTRAST.read_bytes()),
                "model_dir": args.model_dir, "family_key": args.family_key, "dev_mod": 10, "seed": args.seed,
                "n_extractor_forms": len(ext_forms), "ovm_clause_counts": [args.ovm_select_clauses, args.ovm_clauses]}
        sha = export_frozen_dev(Path(args.export_frozen_dev), dev_orig, devset, dev_items, forms, args.seed,
                                (args.ovm_select_clauses, args.ovm_clauses), meta)
        print(f"frozen dev -> {args.export_frozen_dev} sha256={sha} orig={len(dev_orig)} contrast={len(devset)}", flush=True)
        return
    if frozen is not None:
        dev_orig, devset = frozen["dev_orig"], frozen["dev_with_contrast"]
        print(f"frozen dev {args.frozen_dev} sha256={frozen['sha256'][:12]} orig={len(dev_orig)} contrast={len(devset)}", flush=True)
    dev_clauses = {text_key(p["clause"]) for p in dev_orig + devset + dev_adapt_all}
    train = [p for p in pairs if not held(p) and text_key(p["clause"]) not in dev_clauses]
    fam_of = {it["item_id"]: family_of(it) for it in items}
    train_by_lang: dict[str, list[dict]] = defaultdict(list)
    train_pool: dict[str, list[tuple]] = {}
    if not args.eval_only:
        train_items = [it for it in items if not held(it)]
        train = protect_known_answers(train, train_items, forms)
        for it in train_items:
            train_by_lang[it["lang"]].append(it)
        if args.hard_neg_k > 0:
            pools = build_ovm_pools(train_items, forms, random.Random(args.seed + 1))
            train_pool = {lang: [(e[0], e[1], e[2]) if e[0] else (e[5], e[1], e[2], e[6]) for e in pool]
                          for lang, pool in pools.items()}
    if args.dev_limit:
        nli_dev = nli_dev[: args.dev_limit]
        dev_orig = dev_orig[: args.dev_limit]
        devset = devset[: args.dev_limit]
        # Keep complete groups of atom pairs for each selected adaptation clause.
        chosen = {(p["item_id"], p["clause"]) for p in dev_adapt[: args.dev_limit]}
        dev_adapt = [p for p in dev_adapt if (p["item_id"], p["clause"]) in chosen]
        chosen_new = {(p["item_id"], p["clause"]) for p in dev_adapt_new[: args.dev_limit]}
        dev_adapt_new = [p for p in dev_adapt_new if (p["item_id"], p["clause"]) in chosen_new]
    del agent  # LM stays referenced by `lm`
    old_train = [p for p in train if not p.get("gold_atoms")]
    new_train = [p for p in train if p.get("gold_atoms")]
    review = 0.0 <= args.old_review_ratio < 1.0 and bool(new_train)
    n_old_epoch = (min(len(old_train), round(args.old_review_ratio / (1.0 - args.old_review_ratio) * len(new_train)))
                   if review else len(old_train))
    review_rng = random.Random(args.seed + 7)  # separate stream: the review sample never shifts the other draws

    def epoch_pairs() -> list[dict]:
        return new_train + review_rng.sample(old_train, n_old_epoch) if review else train

    n_epoch = len(new_train) + n_old_epoch if review else len(train)
    print(f"nli train={len(nli_tr)} dev={len(nli_dev)} | atomic train={len(train)} (old {len(old_train)}, new {len(new_train)}, "
          f"per epoch {n_epoch}) dev={len(devset)} (orig {len(dev_orig)}, adapt {len(dev_adapt)}) "
          f"mix={dict(Counter(MATCH_NAMES[p['label']] for p in train))} ({time.time() - t0:.0f}s)", flush=True)
    if dev_adapt:
        by_pref = Counter(p["item_id"][:4] for p in dev_adapt)
        n_adapt_fam = len({p["family_id"] for p in dev_adapt})
        print(f"dev_adapt breakdown={dict(sorted(by_pref.items()))} families={n_adapt_fam}", flush=True)

    def full_eval(adp, hd, tau: float, sweep_taus: list[float] | None = None) -> dict:
        n_match = int(hd.n_match)
        eb = args.eval_batch
        nli = eval_nli(lm, adp, hd, inp, nli_dev, dev, bs=eb)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[eval] nli_dev acc={nli['accuracy']} en={nli['acc_en']} ja={nli['acc_ja']}", flush=True)
        probs_orig = predict(lm, adp, hd, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in dev_orig], dev, "atomic", eb)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        probs_contrast = predict(lm, adp, hd, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in devset], dev, "atomic", eb)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        atomic_orig = atomic_report(dev_orig, probs_orig, n_match, tau)
        atomic_contrast = atomic_report(devset, probs_contrast, n_match, tau)
        print(f"[eval] orig F1={atomic_orig['macro_f1']} contrast F1={atomic_contrast['macro_f1']}", flush=True)
        if frozen is not None:
            pools_o, cands_o, fam_o = frozen_ovm(frozen, args.ovm_clauses)
        else:
            rng_o = random.Random(args.seed)
            pools_o = build_ovm_pools(dev_items, forms, rng_o)
            cands_o = ovm_clauses(dev_orig, rng_o, args.ovm_clauses)
            fam_o = {it["item_id"]: family_of(it) for it in dev_items}
        pools_for_o, probs_for_o = ovm_probs(lm, adp, hd, inp, cands_o, pools_o, fam_o, dev, bs=eb, log_prefix="ovm_orig", log_every=40)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        ovm_orig = ovm_score(cands_o, pools_for_o, probs_for_o, tau)
        ovm_orig["pool_size"] = {k: len(v) for k, v in pools_o.items()}
        print(f"[eval] ovm_orig other={ovm_orig['other_wins_rate_on_settling_clauses']} false={ovm_orig['false_settle_rate_on_unrelated_clauses']} wrongpol={ovm_orig['wrong_polarity_rate_on_settling_clauses']}", flush=True)
        ev = {
            "nli_dev": nli,
            "atomic_orig": atomic_orig,
            "atomic_with_contrast": atomic_contrast,
            "one_vs_many_orig": ovm_orig,
        }
        if dev_adapt:
            probs_adapt = predict(lm, adp, hd, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in dev_adapt], dev, "atomic", eb)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            rng_a = random.Random(args.seed)
            pools_a = build_ovm_pools(adapt_items, forms, rng_a)
            cands_a = ovm_clauses(dev_adapt, rng_a, args.ovm_clauses)
            fam_a = {it["item_id"]: family_of(it) for it in adapt_items}
            pools_for_a, probs_for_a = ovm_probs(lm, adp, hd, inp, cands_a, pools_a, fam_a, dev, bs=eb, log_prefix="ovm_adapt", log_every=40)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            ovm_adapt = ovm_score(cands_a, pools_for_a, probs_for_a, tau)
            ovm_adapt["pool_size"] = {k: len(v) for k, v in pools_a.items()}
            print(f"[eval] ovm_adapt other={ovm_adapt['other_wins_rate_on_settling_clauses']} false={ovm_adapt['false_settle_rate_on_unrelated_clauses']} wrongpol={ovm_adapt['wrong_polarity_rate_on_settling_clauses']}", flush=True)
            ev["adapt"] = adapt_report(dev_adapt, probs_adapt, tau)
            ev["atomic_adapt"] = atomic_report(dev_adapt, probs_adapt, n_match, tau)
            ev["one_vs_many_adapt"] = ovm_adapt
        probs_adapt_new = None
        if dev_adapt_new:
            probs_adapt_new = predict(lm, adp, hd, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in dev_adapt_new], dev, "atomic", eb)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            ev["adapt_new"] = adapt_report(dev_adapt_new, probs_adapt_new, tau)
            ev["atomic_adapt_new"] = atomic_report(dev_adapt_new, probs_adapt_new, n_match, tau)
        if sweep_taus:
            rows = []
            for t in sweep_taus:
                ao = atomic_report(dev_orig, probs_orig, n_match, t)
                ac = atomic_report(devset, probs_contrast, n_match, t)
                oo = ovm_score(cands_o, pools_for_o, probs_for_o, t)
                row = {
                    "tau": t,
                    "orig_f1": ao["macro_f1"],
                    "orig_same": ao["recall"]["same"],
                    "orig_excl": ao["recall"]["exclusive"],
                    "orig_sum": ao["same_plus_exclusive_recall"],
                    "orig_gap": ao["lang_gap"],
                    "orig_verdict_pos": ao["verdict_agree_mem+1"],
                    "orig_verdict_neg": ao["verdict_agree_mem-1"],
                    "contrast_f1": ac["macro_f1"],
                    "contrast_same": ac["recall"]["same"],
                    "contrast_excl": ac["recall"]["exclusive"],
                    "ovm_orig_other": oo["other_wins_rate_on_settling_clauses"],
                    "ovm_orig_false": oo["false_settle_rate_on_unrelated_clauses"],
                    "ovm_orig_wrongpol": oo["wrong_polarity_rate_on_settling_clauses"],
                    "ovm_orig_runtime": oo["runtime_correct_rate"],
                }
                if dev_adapt:
                    ad = adapt_report(dev_adapt, probs_adapt, t)
                    aa = atomic_report(dev_adapt, probs_adapt, n_match, t)
                    oa = ovm_score(cands_a, pools_for_a, probs_for_a, t)
                    row.update({
                        "adapt": {k: v["value"] for k, v in ad.items()},
                        "adapt_f1": aa["macro_f1"],
                        "adapt_verdict_pos": aa["verdict_agree_mem+1"],
                        "adapt_verdict_neg": aa["verdict_agree_mem-1"],
                        "ovm_adapt_other": oa["other_wins_rate_on_settling_clauses"],
                        "ovm_adapt_false": oa["false_settle_rate_on_unrelated_clauses"],
                        "ovm_adapt_wrongpol": oa["wrong_polarity_rate_on_settling_clauses"],
                        "ovm_adapt_runtime": oa["runtime_correct_rate"],
                        "ovm_adapt_own_fam_unrel_wins": oa.get("own_family_unrelated_atom_wins", 0),
                    })
                if dev_adapt_new and probs_adapt_new is not None:
                    adn = adapt_report(dev_adapt_new, probs_adapt_new, t)
                    aan = atomic_report(dev_adapt_new, probs_adapt_new, n_match, t)
                    row.update({
                        "adapt_new": {k: v["value"] for k, v in adn.items()},
                        "adapt_new_f1": aan["macro_f1"],
                        "adapt_new_verdict_pos": aan["verdict_agree_mem+1"],
                        "adapt_new_verdict_neg": aan["verdict_agree_mem-1"],
                    })
                rows.append(row)
            ev["tau_sweep"] = rows
        return ev

    if args.eval_only:
        from models.atomic_matcher import load_cross_encoder

        blob = torch.load(args.eval_only, map_location=dev, weights_only=True)
        sel = load_cross_encoder(blob, lm, inp.vocab, dev)
        sweep_taus = [float(x) for x in args.sweep_taus.split(",") if x.strip()]
        rep = {"checkpoint": args.eval_only, "extra": blob.get("extra"), "n_match": int(sel.heads.n_match),
               "min_confidence": sel.min_confidence, "frozen_dev": args.frozen_dev,
               "frozen_dev_sha256": frozen["sha256"] if frozen else "",
               **full_eval(sel.adapter, sel.heads, sel.min_confidence, sweep_taus=sweep_taus)}
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "eval_selected.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({k: rep[k] for k in ("extra", "min_confidence", "one_vs_many_orig")}, ensure_ascii=False), flush=True)
        for row in rep.get("tau_sweep", []):
            print("TAU_SWEEP", json.dumps(row, ensure_ascii=False), flush=True)
        return
    n_cls = int(heads.n_match)
    vm = verdict_matrix(n_cls, dev)
    bags_tr: list[dict] = []
    bags_dev: list[dict] = []
    if args.dialogue_bags:
        dev_doms = {json.loads(ln)["id"] for ln in (ROOT / args.bag_dev_domains).read_text(encoding="utf-8").splitlines() if ln.strip()}
        bags_tr, bags_dev = load_bags(args.dialogue_bags, args.bag_limit, args.seed + 11, args.bag_errors_only, dev_doms)
        print(f"dialogue bags: train={len(bags_tr)} (errors {sum(1 for b in bags_tr if b.get('error'))}) dev={len(bags_dev)} "
              f"truth mix={dict(Counter(int(b['truth']) for b in bags_tr))}", flush=True)
    bag_rng = random.Random(args.seed + 13)

    def bag_probs(bag: dict, grad: bool) -> torch.Tensor:
        inst = bag["instances"][: args.bag_max_instances]
        seqs = [inp.atomic(c, s_, q_) for c, s_, q_, _ in inst]
        if grad:
            lg, _ = run_cross_encoder(lm, adapter, heads, seqs, dev)
        else:
            with torch.no_grad():
                lg, _ = run_cross_encoder(lm, adapter, heads, seqs, dev)
        return F.softmax(lg.float(), dim=-1)

    def bag_dev_eval(tau: float) -> dict[str, Any]:
        if not bags_dev:
            return {}
        was = adapter.training
        adapter.eval(); heads.eval()
        prs = [bag_probs(b, False).cpu() for b in bags_dev]
        if was:
            adapter.train(); heads.train()
        return bag_report([dict(b, instances=b["instances"][: args.bag_max_instances]) for b in bags_dev], prs, {k: v.cpu() for k, v in vm.items()}, tau)

    eligible_train = train if n_old_epoch else new_train
    require_atomic_classes(eligible_train, n_cls)
    if review:
        old_cnt = Counter(p["label"] for p in old_train)
        new_cnt = Counter(p["label"] for p in new_train)
        scale = n_old_epoch / max(1, len(old_train))
        eff_cnt = {c: new_cnt[c] + old_cnt[c] * scale for c in range(n_cls)}
        eff_tot = sum(eff_cnt.values())
        cls_w = torch.tensor([eff_tot / (n_cls * max(1.0, eff_cnt[c])) for c in range(n_cls)], dtype=torch.float32, device=dev)
    else:
        lab_cnt = Counter(p["label"] for p in eligible_train)
        cls_w = torch.tensor([len(eligible_train) / (n_cls * max(1, lab_cnt[c])) for c in range(n_cls)], dtype=torch.float32, device=dev)
    settle_cols = torch.tensor([c for c in range(n_cls) if c != UNREL], dtype=torch.long, device=dev)
    col_pos = torch.full((n_cls,), -1, dtype=torch.long, device=dev)
    col_pos[settle_cols] = torch.arange(len(settle_cols), device=dev)
    params = list(adapter.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.fp16))
    steps_b = args.stage_b_epochs * ((n_epoch + args.batch - 1) // args.batch)
    if args.max_b_steps:
        steps_b = min(steps_b, args.max_b_steps)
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
        if dev_adapt:
            pr = predict(lm, adapter, heads, [inp.atomic(p["clause"], p["subject"], p["predicate"]) for p in dev_adapt], dev, "atomic")
            ev["adapt"] = adapt_report(dev_adapt, pr)
        if with_ovm:
            count = args.ovm_clauses if ovm_clauses is None else ovm_clauses
            ev["one_vs_many_orig"] = one_vs_many_ce(lm, adapter, heads, inp, dev_items, dev_orig, forms, dev,
                                                    count, args.seed, frozen=frozen)
            if dev_adapt:
                ev["one_vs_many_adapt"] = one_vs_many_ce(lm, adapter, heads, inp, adapt_items, dev_adapt, forms, dev,
                                                         count, args.seed)
        if bags_dev:
            ev["bag_dev"] = bag_dev_eval(0.70)
            print(f"[{tag}] bag_dev {ev['bag_dev']}", flush=True)
        run_loss.clear()
        adapter.train(); heads.train()
        o, c = ev["atomic_orig"], ev["atomic_with_contrast"]
        print(f"[{tag}] loss={ev['train_loss_mean']} lr={ev['lr']:.2e} nli acc={ev['nli_dev']['accuracy']} en={ev['nli_dev']['acc_en']} ja={ev['nli_dev']['acc_ja']} | "
              f"orig F1={o['macro_f1']} same={o['recall']['same']} excl={o['recall']['exclusive']} sum={o['same_plus_exclusive_recall']} gap={o['lang_gap']} | "
              f"contrast F1={c['macro_f1']} same={c['recall']['same']} excl={c['recall']['exclusive']}"
              + (f" | ovm other={ev['one_vs_many_orig']['other_wins_rate_on_settling_clauses']} false={ev['one_vs_many_orig']['false_settle_rate_on_unrelated_clauses']} wrongpol={ev['one_vs_many_orig']['wrong_polarity_rate_on_settling_clauses']}" if with_ovm else "")
              + (" | adapt " + " ".join(f"{k}={v['value']}" for k, v in ev["adapt"].items()) if "adapt" in ev else ""),
              flush=True)
        history.append(ev)
        (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")
        return ev

    def mine_hard(batch: list[dict]) -> list[list[tuple[str, str]]]:
        """For each clause: the k pool candidates (other facts) the current matcher settles most strongly."""
        if args.hard_neg_k <= 0:
            return [[] for _ in batch]
        cand_lists, seqs = [], []
        for p in batch:
            pool = hard_negative_pool(train_pool.get(p["lang"], []), p, fam_of)
            cands = rng.sample(pool, min(args.hard_neg_pool, len(pool)))
            cand_lists.append(cands)
            seqs.extend(inp.atomic(p["clause"], s_, q_) for _, s_, q_, *_ in cands)
        settle_p: list[float] = []
        with torch.no_grad():
            for i in range(0, len(seqs), 192):
                lg, _ = run_cross_encoder(lm, adapter, heads, seqs[i : i + 192], dev)
                settle_p.extend((1.0 - F.softmax(lg.float(), dim=-1)[:, UNREL]).tolist())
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
    best_key: tuple[bool, float] | None = None
    best_ev = None
    unrel = MATCH_IDS["unrelated"]
    gstep = 0
    stage_b_t0 = time.time()
    wall_hit = False
    for ep in range(args.stage_b_epochs):
        ep_pairs = epoch_pairs()
        order = list(range(len(ep_pairs)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            batch = [ep_pairs[j] for j in order[i : i + args.batch]]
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
            loss = atomic_contrast_loss(logits, y, own, groups, cls_w, settle_cols, col_pos)
            if bags_tr and args.bag_weight > 0:
                b_losses = [bag_loss(bag_probs(b, True), b, vm) for b in bag_rng.sample(bags_tr, min(args.bags_per_step, len(bags_tr)))]
                loss = loss + args.bag_weight * torch.stack(b_losses).mean()
            step(loss)
            gstep += 1
            if args.nli_mix_b > 0 and rng.random() < args.nli_mix_b / (1 - args.nli_mix_b):
                step(nli_batch())
            if args.log_every > 0 and gstep % args.log_every == 0:
                dt = max(1e-6, time.time() - stage_b_t0)
                sp = dt / gstep
                recent = run_loss[-args.log_every:]
                rec_loss = sum(recent) / max(1, len(recent))
                vram_gb = (torch.cuda.max_memory_allocated() / 2**30) if dev.type == "cuda" else 0.0
                eta_m = max(0, steps_b - gstep) * sp / 60.0
                print(
                    f"[step {gstep}/{steps_b}] loss={rec_loss:.4f} {sp:.2f}s/step "
                    f"elapsed={time.time() - t0:.0f}s eta={eta_m:.1f}m vram={vram_gb:.2f}GB",
                    flush=True,
                )
            if gstep % args.eval_every == 0:
                ev = evaluate(f"B{ep + 1}.{gstep}", with_ovm=True, ovm_clauses=args.ovm_select_clauses)
                key = selection_key(ev)
                if best_key is None or key > best_key:
                    best_key, best_ev = key, ev
                    save_cross_encoder(out / "atomic_matcher.pt", adapter, heads,
                                       extra={"stage": "B", "step": gstep, "passes_gate": key[0], "score": key[1]})
            if args.max_wall_s > 0 and (time.time() - t0) >= args.max_wall_s:
                print(f"[wall_cap] Reached max_wall_s={args.max_wall_s:.0f}s at step {gstep}/{steps_b}; evaluating and stopping gracefully", flush=True)
                if gstep % args.eval_every != 0:
                    ev = evaluate(f"B{ep + 1}.wall{gstep}", with_ovm=True, ovm_clauses=args.ovm_select_clauses)
                    key = selection_key(ev)
                    if best_key is None or key > best_key:
                        best_key, best_ev = key, ev
                        save_cross_encoder(out / "atomic_matcher.pt", adapter, heads,
                                           extra={"stage": "B", "step": gstep, "passes_gate": key[0], "score": key[1]})
                wall_hit = True
                break
            if args.max_b_steps and gstep >= args.max_b_steps:
                break
        if wall_hit:
            break
        if not (args.max_b_steps and gstep >= args.max_b_steps and gstep % args.eval_every == 0):
            ev = evaluate(f"B{ep + 1}.end", with_ovm=True, ovm_clauses=args.ovm_select_clauses)
            key = selection_key(ev)
            if best_key is None or key > best_key:
                best_key, best_ev = key, ev
                save_cross_encoder(out / "atomic_matcher.pt", adapter, heads,
                                   extra={"stage": "B", "step": gstep, "passes_gate": key[0], "score": key[1]})
        if args.max_b_steps and gstep >= args.max_b_steps:
            break
    # final run-time-like 1-to-many for the selected checkpoint
    from models.atomic_matcher import load_cross_encoder

    if not (out / "atomic_matcher.pt").exists():
        save_cross_encoder(out / "atomic_matcher.pt", adapter, heads,
                           extra={"stage": "B", "step": gstep, "passes_gate": False, "score": 0.0})
    blob = torch.load(out / "atomic_matcher.pt", map_location=dev, weights_only=True)
    sel = load_cross_encoder(blob, lm, inp.vocab, dev)
    sel_ev = {"tag": "selected", "extra": blob.get("extra"), "frozen_dev_sha256": frozen["sha256"] if frozen else "",
              "min_confidence": sel.min_confidence, **full_eval(sel.adapter, sel.heads, sel.min_confidence)}
    if bags_dev:
        adapter, heads = sel.adapter, sel.heads
        sel_ev["bag_dev"] = bag_dev_eval(0.70)
        print(f"[selected] bag_dev {sel_ev['bag_dev']}", flush=True)
    report = {"args": vars(args), "trainable_params": n_train, "selected": sel_ev, "elapsed_s": round(time.time() - t0, 1),
              "n_bags_train": len(bags_tr), "n_bags_dev": len(bags_dev)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: sel_ev[k] for k in ("extra", "nli_dev", "one_vs_many_orig")}, ensure_ascii=False)[:3000], flush=True)


if __name__ == "__main__":
    main()
