"""Train the 1-to-1 atomic proposition matcher head on frozen ProtoMindLM states (Principles #4 / #5 / #7).

Input: `data_jpn_v2/atomic_match_raw.jsonl` (training-only material written by the parent role, see
`scripts/build_atomic_match_data.py`). Model selection uses a dev split carved out of that material by family
(never the internal hold-out, the practice set or the diverse prose set).

Memory side: half of the pairs use the parent's clean `(subject, predicate)`; the other half use what OUR OWN
extractor stores for the fact sentence when it yields exactly one positive property claim, so the matcher sees the
noisy slot surfaces it meets at run time (no rule on words; the structural condition is "one claim from one fact").

cross_matcher_v4 additions (2026-12-06):
- families: every item has a `family_id` (default = its item_id; `--family-key subject` groups the items of one
  subject). The dev split is by family, and an atom of another item of the SAME family is never used as an
  `unrelated` negative (its true relation to the clause is not known) -- see `contrastive_negatives` / the pools.
- `--extra-raw`: generated v4 material (`scripts/build_cross_v4_data.py`): one family per row with several memory
  atoms (roles) and clauses that carry their gold relation to EVERY atom of the family.
- `--v3b-forms`: memory forms of the facts as the reading extractor v3b writes them (json `{item_id: [[s, p], ...]}`).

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
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.atomic_matcher import (  # noqa: E402
    LEGACY_N_MATCH,
    MATCH_IDS,
    MATCH_NAMES,
    AtomicMatcherHead,
    build_memory_side,
    pad_states,
    save_atomic_matcher,
)
from models.protomind_core import N_MATCH, REL_IS_A, atomic_verdict_polarity  # noqa: E402
from scripts.build_atomic_contrast_data import CONTRAST_FIELDS  # noqa: E402
from scripts.build_atomic_match_data import FIELD_COUNTS, FIELDS, contains_forbidden  # noqa: E402

from scripts.build_cross_v4_data import RELATED_FIELDS, text_key  # noqa: E402

RAW = ROOT / "data_jpn_v2" / "atomic_match_raw.jsonl"
N_SAMPLED_UNRELATED = 2
UNREL = MATCH_IDS["unrelated"]


def _is_dev(item_id: str, dev_mod: int) -> bool:
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest(), 16) % dev_mod == 0


def family_of(it: dict[str, Any]) -> str:
    return str(it.get("family_id") or it["item_id"])


def subject_keys(it: dict[str, Any]) -> list[str]:
    """Every annotated surface of the item's subject (`subject` + `subject_forms`, e.g. a v4 family's variant form),
    and the related subject sharing a generated row. Extractor outputs never merge families."""
    forms = [it["subject"], *it.get("subject_forms", ()), it.get("related_subject", "")]
    return sorted({"subj:" + text_key(str(x)) for x in forms if str(x).strip()})


def assign_families(items: list[dict[str, Any]], key: str = "item") -> None:
    """`item`: every item without an explicit `family_id` is its own family (the earlier split, unchanged).
    `subject`: items connected through any shared subject surface (or the same explicit `family_id`) form one family,
    over ALL items passed together (earlier facts and v4 families alike), so two facts about one subject never
    straddle train/dev and never serve as each other's `unrelated` negative. The family id is the smallest subject
    key of the group (deterministic; re-running is idempotent)."""
    if key not in ("item", "subject"):
        raise ValueError(f"unknown family key {key!r}")
    if key == "item":
        for it in items:
            if not it.get("family_id"):
                it["family_id"] = it["item_id"]
        return
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys_of = []
    for it in items:
        ks = subject_keys(it) + (["fid:" + str(it["family_id"])] if it.get("family_id") else [])
        keys_of.append(ks)
        for k in ks:
            parent.setdefault(k, k)
        for k in ks[1:]:
            a, b = find(ks[0]), find(k)
            if a != b:
                parent[max(a, b)] = min(a, b)
    label: dict[str, str] = {}
    for k in parent:
        if k.startswith("subj:"):
            r = find(k)
            label[r] = min(label.get(r, k), k)
    for it, ks in zip(items, keys_of):
        it["family_id"] = label[find(ks[0])]


def sync_pair_families(pairs: list[dict[str, Any]], items: list[dict[str, Any]]) -> None:
    """Copy each item's (final) family onto its pairs."""
    fam = {it["item_id"]: family_of(it) for it in items}
    for p in pairs:
        p["family_id"] = fam[p["item_id"]]


def is_dev_item(it: dict[str, Any], dev_mod: int) -> bool:
    """Dev membership by family (= by item when the family is the item itself)."""
    return _is_dev(family_of(it), dev_mod)


def load_extra_raw(paths: str, existing_ids: set[str]) -> list[dict[str, Any]]:
    """`--extra-raw a.jsonl,b.jsonl`: generated v4 families. Item ids must not collide with the earlier material."""
    rows: list[dict[str, Any]] = []
    for path in [x for x in paths.split(",") if x.strip()]:
        for row in load_items(Path(path)):
            if row["item_id"] in existing_ids:
                raise SystemExit(f"--extra-raw item_id {row['item_id']!r} collides with an existing item (use a distinct prefix)")
            existing_ids.add(row["item_id"])
            if not row.get("atoms") or not row.get("clauses"):
                raise SystemExit(f"--extra-raw row {row['item_id']!r} has no atoms / clauses")
            rows.append(row)
    return rows


def v4_items_and_pairs(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[tuple[str, str]]]]:
    """v4 rows -> (pool items, labelled pairs, forms). One pair per (clause, atom of its family) with the gold relation
    the clause was requested with; `gold_atoms` keeps the relation to every atom (for the family-aware 1-to-many).
    Families are NOT decided here: run `assign_families` over all items (earlier + v4) and then `sync_pair_families`.
    The other surface forms of the same subject (the `variant` atom) go to `subject_forms`."""
    items, pairs = [], []
    forms: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        atoms = {role: (str(sp[0]).strip(), str(sp[1]).strip()) for role, sp in r["atoms"].items()}
        main = atoms.get("main") or next(iter(atoms.values()))
        it = {"item_id": r["item_id"], "family_id": r.get("family_id"), "lang": r["lang"], "name_kind": r.get("name_kind", ""),
              "subject": main[0], "predicate": main[1], "fact": r.get("fact", ""), "atom_roles": sorted(atoms), "v4": True,
              "subject_forms": sorted({atoms[k][0] for k in ("main", "variant") if k in atoms} - {main[0]}),
              "related_subject": atoms.get("related", ("", ""))[0],
              "atom_polarities": r.get("atom_polarities", {})}
        items.append(it)
        forms[r["item_id"]] = [atoms[k] for k in sorted(atoms)]
        for c in r["clauses"]:
            gold = {role: MATCH_IDS[lab] for role, lab in c["gold"].items()}
            if gold.keys() != atoms.keys():
                raise ValueError(f"{r['item_id']}: every clause needs gold for every atom")
            subject_roles = ("related",) if c["field"] in RELATED_FIELDS else ("main", "coarse", "variant")
            clause_subjects = sorted({text_key(atoms[k][0]) for k in subject_roles if k in atoms})
            for role in sorted(gold):
                s_, q_ = atoms[role]
                pairs.append({"item_id": r["item_id"], "family_id": it["family_id"], "lang": r["lang"],
                              "name_kind": it["name_kind"], "subject": s_, "predicate": q_, "clause": c["text"].strip(),
                              "label": gold[role], "field": f"{c['field']}@{role}", "form": "v4", "role": role,
                              "clause_item_id": r["item_id"], "clause_lang": c.get("lang", r["lang"]),
                              "clause_subjects": clause_subjects, "gold_atoms": gold,
                              "atoms_by_role": atoms, "atom_polarities": it["atom_polarities"]})
    return items, pairs, forms


def load_v3b_forms(path: str) -> dict[str, list[tuple[str, str]]]:
    """`{item_id: [[subject, predicate], ...]}` (or `{"forms": {...}}`) written from reading_extractor_v3b."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    doc = doc.get("forms", doc)
    return {k: [(str(s_).strip(), str(p_).strip()) for s_, p_ in v if str(s_).strip() and str(p_).strip()] for k, v in doc.items()}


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


def item_clauses(it: dict[str, Any]) -> list[tuple[str, str, str]]:
    clauses = [(it["fact"].strip(), "same", "fact")]
    for f, n in FIELD_COUNTS.items():
        clauses.extend((c.strip(), FIELDS[f], f) for c in it.get(f, [])[:n])
    for f, rel in CONTRAST_FIELDS.items():
        clauses.extend((c.strip(), rel, f) for c in it.get(f, []))
    return clauses


def clause_sources(items: list[dict]) -> dict[str, set[str]]:
    sources: dict[str, set[str]] = defaultdict(set)
    for it in items:
        for clause, _, _ in item_clauses(it):
            sources[text_key(clause)].add(it["item_id"])
    return sources


def build_pairs(items: list[dict[str, Any]], ext_forms: dict[str, tuple[str, str]], seed: int,
                extra_forms: dict[str, list[tuple[str, str]]] | None = None,
                partition: Callable[[dict], bool] | None = None) -> list[dict[str, Any]]:
    """Build earlier pairs. Sample unrelated clauses only within the anchor's split and retain their source."""
    rng = random.Random(seed)
    by_split: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    subjects = {}
    parts = {}
    for it in items:
        iid = it["item_id"]
        parts[iid] = partition(it) if partition else False
        by_split[it["lang"], parts[iid]].append(it)
        surfaces = [it["subject"], *it.get("subject_forms", ())]
        surfaces += [s for s, _ in (extra_forms or {}).get(iid, [])]
        if iid in ext_forms:
            surfaces.append(ext_forms[iid][0])
        subjects[iid] = {text_key(s) for s in surfaces}
    sources = clause_sources(items)
    pairs: list[dict[str, Any]] = []
    for it in items:
        iid = it["item_id"]
        clean = (it["subject"].strip(), it["predicate"].strip())
        ext = ext_forms.get(iid)
        more = (extra_forms or {}).get(iid) or []

        def _form() -> tuple[tuple[str, str], str]:
            if extra_forms is not None:
                opts = [(clean, "clean")] + ([(ext, "extracted")] if ext is not None else []) + [(f, "v3b") for f in more]
                return opts[rng.randrange(len(opts))]
            if ext is not None and rng.random() < 0.5:
                return ext, "extracted"
            return clean, "clean"

        clauses = [(c, rel, f, it) for c, rel, f in item_clauses(it)]
        others = [o for o in by_split[it["lang"], parts[iid]] if family_of(o) != family_of(it)
                  and subjects[iid].isdisjoint(subjects[o["item_id"]])]
        for o in rng.sample(others, min(N_SAMPLED_UNRELATED, len(others))):
            pool = [c for c, _, f in item_clauses(o) if f in ("fact", "same_q", "same_s", "negated_s", "unrelated_q")
                    and sources[text_key(c)] == {o["item_id"]}]
            if pool:
                clauses.append((rng.choice(pool), "unrelated", "sampled_other_fact", o))
        for text, rel, field, source in clauses:
            (subj, pred), form = _form()
            # The legacy alternate-subject fields did not record which subject was asked.
            unknown_subject = field == "other_subject_q" or field.startswith("related_subject_")
            pairs.append({
                "item_id": iid, "family_id": family_of(it), "lang": it["lang"], "name_kind": it.get("name_kind", ""),
                "subject": subj, "predicate": pred, "clause": text,
                "label": MATCH_IDS[rel], "field": field, "form": form,
                "clause_item_id": source["item_id"], "clause_family_id": family_of(source),
                "clause_subjects": [] if unknown_subject else sorted(subjects[source["item_id"]]),
            })
    return pairs


def protect_known_answers(pairs: list[dict], items: list[dict], forms: dict) -> list[dict]:
    """Attach the known answers and asked subject surfaces by clause before generating synthetic negatives."""
    known: dict[str, set[tuple[str, str]]] = defaultdict(set)
    asked: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, set[str]] = defaultdict(set)
    for it in items:
        surfaces = {text_key(s) for s, _ in forms[it["item_id"]]}
        main = surfaces - {text_key(it.get("related_subject", ""))}
        for surface in main:
            aliases[surface].update(main)
    for p in pairs:
        clause = text_key(p["clause"])
        asked[clause].update(p["clause_subjects"])
        if p["label"] != UNREL:
            atoms = [(p["subject"], p["predicate"])] if p.get("gold_atoms") else forms[p["item_id"]]
            known[clause].update((text_key(s), text_key(q)) for s, q in atoms)
    for surfaces in asked.values():
        pending = list(surfaces)
        while pending:
            new = aliases.get(pending.pop(), set()) - surfaces
            surfaces.update(new)
            pending.extend(new)
    for p in pairs:
        clause = text_key(p["clause"])
        p["known_answers"] = known[clause]
        p["asked_subjects"] = asked[clause]
    return [p for p in pairs if p.get("field") != "sampled_other_fact" or
            (text_key(p["subject"]) not in p["asked_subjects"] and
             (text_key(p["subject"]), text_key(p["predicate"])) not in p["known_answers"])]


def safe_negative(p: dict, candidate: tuple, fam_of: dict[str, str], *, reuse_own_predicate: bool = False) -> bool:
    subject_id, subject, predicate, *predicate_ids = candidate
    asked = p.get("asked_subjects", p.get("clause_subjects", (text_key(p["subject"]),)))
    if not asked or text_key(subject) in asked:
        return False
    if (text_key(subject), text_key(predicate)) in p.get("known_answers", ()):
        return False
    source = p.get("clause_item_id", p["item_id"])
    held = {family_of(p), p.get("clause_family_id") or fam_of.get(source, source)}
    if reuse_own_predicate and predicate_ids == [p["item_id"]]:
        predicate_ids = []
    return all(fam_of.get(iid, iid) not in held for iid in (subject_id, *predicate_ids) if iid)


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
    n_gold = max(LEGACY_N_MATCH, max(gold, default=-1) + 1)
    n_cls = max(head.n_match, n_gold)
    conf = [[0] * n_cls for _ in range(n_cls)]
    for g, pr in zip(gold, preds):
        conf[g][pr] += 1
    per_class = {}
    f1s = []
    for c in range(n_cls):
        tp = conf[c][c]
        fp = sum(conf[g][c] for g in range(n_cls)) - tp
        fn = sum(conf[c]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if sum(conf[c]):  # macro over the relations present in the gold labels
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
        "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "per_class": per_class,
        "by_lang": _acc("lang"),
        "by_field": _acc("field"),
        "by_form": _acc("form"),
        "by_name_kind": _acc("name_kind"),
        "confusion_gold_rows_pred_cols": {MATCH_NAMES[g]: {MATCH_NAMES[c]: conf[g][c] for c in range(head.n_match)}
                                         for g in range(n_gold)},
        "wrong_settling_errors": settle_wrong,
    }


def build_ovm_pools(items: list[dict], forms: dict, rng: random.Random,
                    n_swapped_per_fact: int = 2) -> dict[str, list[tuple]]:
    """Each atom carries a role and polarity. Swaps also retain both source IDs."""
    by_lang: dict[str, list[dict]] = defaultdict(list)
    pools: dict[str, list[tuple]] = defaultdict(list)
    for it in items:
        by_lang[it["lang"]].append(it)
    for lang, its in by_lang.items():
        for it in its:
            iid = it["item_id"]
            fl = forms.get(iid) or [(it["subject"].strip(), it["predicate"].strip())]
            roles = it.get("atom_roles") or [f"f{k}" for k in range(len(fl))]
            for role, (s, q) in zip(roles, fl):
                pol = it.get("atom_polarities", {}).get(role, 1)
                pools[lang].append((iid, s, q, role, pol))
            others = [o for o in its if family_of(o) != family_of(it)]
            for o in rng.sample(others, min(n_swapped_per_fact, len(others))):
                pools[lang].append(("", o["subject"].strip(), it["predicate"].strip(), "swap", 1, o["item_id"], iid))
    return pools


def ovm_clauses(devset: list[dict], rng: random.Random, n_clauses: int | None) -> list[dict]:
    cands, seen = [], set()
    for p in devset:
        if p["field"] == "sampled_other_fact":
            continue
        if p.get("gold_atoms"):
            key = p["item_id"], text_key(p["clause"])
            if key in seen:
                continue
            seen.add(key)
        cands.append(p)
    return cands if n_clauses is None else rng.sample(cands, min(n_clauses, len(cands)))


def ovm_pool_for(p: dict, pool: list[tuple], fam_of: dict[str, str]) -> list[tuple]:
    """Leave out other items of the same family, whose relation to the clause is unknown."""
    return [e for e in pool if e[0] in ("", p["item_id"]) or fam_of.get(e[0], e[0]) != family_of(p)]


def argmax_floor(pr: list[float], tau: float = 0.0) -> int:
    r = max(range(len(pr)), key=pr.__getitem__)
    return UNREL if r != UNREL and pr[r] < tau else r


def ovm_score(cands: list[dict], pools_for: list[list[tuple]], probs_for: Iterable[list[list[float]]], tau: float = 0.0) -> dict[str, Any]:
    outc: dict[str, Counter] = defaultdict(Counter)
    wrong_pol = own_unrel_wins = 0
    for p, pool, probs in zip(cands, pools_for, probs_for, strict=True):
        gold_atoms = p.get("gold_atoms")
        by_atom = {(text_key(s), text_key(q)): gold_atoms[role]
                   for role, (s, q) in p.get("atoms_by_role", {}).items()} if gold_atoms else {}
        rows = []
        clause_gold = UNREL if gold_atoms else p["label"]
        for e, pr in zip(pool, probs, strict=True):
            iid, s, q, role = e[:4]
            mem_pol = e[4] if len(e) >= 5 else 1  # old frozen pools did not store polarity
            own = iid == p["item_id"]
            if gold_atoms:
                g = gold_atoms.get(role, UNREL) if own else by_atom.get((text_key(s), text_key(q)), UNREL)
            else:
                g = p["label"] if own else UNREL
            gold_verdict = atomic_verdict_polarity(g, mem_pol)
            if gold_atoms and gold_verdict and (clause_gold == UNREL or (own and role == "main")):
                clause_gold = g
            r = argmax_floor(pr, tau)
            verdict = atomic_verdict_polarity(r, mem_pol)
            if verdict:
                rows.append((pr[r], own, r, g, verdict, gold_verdict))
        outcome = "none"
        if rows:
            _, own, r, g, verdict, gold_verdict = max(rows, key=lambda row: row[0])
            if not gold_verdict and (gold_atoms or not own):
                outcome = "other"
                own_unrel_wins += int(own and g == UNREL)
            else:
                correct = verdict == gold_verdict if gold_atoms else r == g
                outcome = "own" if correct else "wrong_rel"
                wrong_pol += int(bool(gold_verdict) and verdict != gold_verdict)
        outc["gold_" + MATCH_NAMES[clause_gold]][outcome] += 1
        outc["lang_" + p["lang"]][outcome] += 1
    res: dict[str, Any] = {k: dict(v) for k, v in outc.items()}
    settling = [v for k, v in outc.items() if k.startswith("gold_") and k != "gold_unrelated"]
    n_set = sum(sum(v.values()) for v in settling)
    n_un = sum(outc["gold_unrelated"].values())
    right = sum(v["own"] for v in settling) + outc["gold_unrelated"]["none"]
    res["n_clauses"] = len(cands)
    res["other_wins_rate_on_settling_clauses"] = round(sum(v["other"] for v in settling) / max(1, n_set), 4)
    res["false_settle_rate_on_unrelated_clauses"] = round((n_un - outc["gold_unrelated"]["none"]) / max(1, n_un), 4)
    res["wrong_polarity_rate_on_settling_clauses"] = round(wrong_pol / max(1, n_set), 4)
    res["runtime_correct_rate"] = round(right / max(1, n_set + n_un), 4)
    if own_unrel_wins:
        res["own_family_unrelated_atom_wins"] = own_unrel_wins
    return res


@torch.no_grad()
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
    head.eval()
    rng = random.Random(seed)
    pools = build_ovm_pools(items, forms or {}, rng, n_swapped_per_fact)
    cands = ovm_clauses(devset, rng, None)
    fam_of = {it["item_id"]: family_of(it) for it in items}
    pools_for = [ovm_pool_for(p, pools.get(p["lang"], []), fam_of) for p in cands]

    def probabilities():
        for p, pool in zip(cands, pools_for):
            probs = []
            for i in range(0, len(pool), 256):
                batch = [{"subject": e[1], "predicate": e[2], "clause": p["clause"]} for e in pool[i : i + 256]]
                probs.extend(F.softmax(batch_logits(head, batch, cache, device), dim=-1).tolist())
            yield probs

    res = ovm_score(cands, pools_for, probabilities())
    res["pool_size"] = {lg: len(v) for lg, v in pools.items()}
    return res


def contrastive_negatives(
    p: dict[str, Any],
    by_lang: dict[str, list[dict[str, Any]]],
    forms: dict[str, list[tuple[str, str]]],
    rng: random.Random,
    n_random: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Sample real and recombined atoms with the same exclusions used in hard-negative mining."""
    others = by_lang.get(p["lang"], [])
    fam_of = {o["item_id"]: family_of(o) for o in others}
    usable = [o for o in others if family_of(o) not in {family_of(p), p.get("clause_family_id")}]
    swaps = []
    for o in rng.sample(usable, min(2, len(usable))):
        iid = o["item_id"]
        for s, _ in forms[iid]:
            cand = (iid, s, p["predicate"], p["item_id"])
            if safe_negative(p, cand, fam_of, reuse_own_predicate=True):
                swaps.append(cand[1:3])
                break
    real = []
    for o in rng.sample(usable, min(n_random, len(usable))):
        iid = o["item_id"]
        valid = [(s, q) for s, q in forms[iid] if safe_negative(p, (iid, s, q), fam_of)]
        if valid:
            real.append(rng.choice(valid))
    return swaps, real


def atomic_contrast_loss(logits: torch.Tensor, y: torch.Tensor, own: torch.Tensor, groups: list[tuple[int, int]],
                         cls_w: torch.Tensor | None, settle_cols: torch.Tensor, col_pos: torch.Tensor) -> torch.Tensor:
    settle = torch.logsumexp(logits[:, settle_cols], dim=-1) - logits[:, UNREL]
    if cls_w is None:
        loss = F.cross_entropy(logits, y, label_smoothing=0.05)
    else:
        y_own = y[own]
        loss = F.cross_entropy(logits[own], y_own, weight=cls_w, label_smoothing=0.05)
        target = (y != UNREL).float()
        bce = F.binary_cross_entropy_with_logits(settle, target, reduction="none")
        pos, neg = target.bool(), ~target.bool()
        loss = loss + 0.5 * ((bce[pos].mean() if pos.any() else 0.0) + (bce[neg].mean() if neg.any() else 0.0))
        settles = y_own != UNREL
        if settles.any():
            loss = loss + F.cross_entropy(
                logits[own][settles][:, settle_cols], col_pos[y_own[settles]],
                weight=cls_w[settle_cols], label_smoothing=0.05,
            )
    if groups:
        first = y.new_zeros(1)
        loss = loss + torch.stack([F.cross_entropy(settle[start : start + n].unsqueeze(0), first)
                                   for start, n in groups]).mean()
    return loss


def require_atomic_classes(pairs: list[dict], n_cls: int) -> Counter:
    counts = Counter(p["label"] for p in pairs)
    if not counts:
        raise SystemExit("no atomic training pairs after splitting")
    if max(counts) >= n_cls:
        raise SystemExit(f"training label {MATCH_NAMES[max(counts)]} needs --n-match {max(counts) + 1}")
    if n_cls == N_MATCH:
        missing = [MATCH_NAMES[i] for i in range(n_cls) if not counts[i]]
        if missing:
            raise SystemExit(f"5-way training is missing classes: {', '.join(missing)}")
    return counts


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
    ap.add_argument("--n-match", type=int, default=4, choices=(4, 5), help="relations of the head (5 adds ENTAILED)")
    ap.add_argument("--family-key", default="item", choices=("item", "subject"))
    ap.add_argument("--extra-raw", default="", help="v4 families (build_cross_v4_data.py), comma separated")
    ap.add_argument("--v3b-forms", default="", help="memory forms from reading_extractor_v3b (json)")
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
    v4_items, v4_pairs, v4_forms = v4_items_and_pairs(
        load_extra_raw(args.extra_raw, {it["item_id"] for it in items}) if args.extra_raw else [])
    assign_families(items + v4_items, args.family_key)  # one family space over earlier facts and v4 families
    sync_pair_families(v4_pairs, v4_items)
    ext_forms = {} if args.no_extractor_forms else extractor_forms(agent, items)
    print(f"items={len(items)} extractor_forms={len(ext_forms)} ({time.time() - t0:.0f}s)", flush=True)
    v3b = load_v3b_forms(args.v3b_forms) if args.v3b_forms else None
    pairs = build_pairs(items, ext_forms, args.seed, extra_forms=v3b, partition=lambda it: is_dev_item(it, args.dev_mod))
    items = items + v4_items
    pairs = pairs + v4_pairs
    devset = [p for p in pairs if is_dev_item(p, args.dev_mod)]
    dev_clauses = {text_key(p["clause"]) for p in devset}
    train = [p for p in pairs if not is_dev_item(p, args.dev_mod) and text_key(p["clause"]) not in dev_clauses]
    texts = {p[k] for p in pairs for k in ("subject", "predicate", "clause")}
    texts |= {it[k].strip() for it in items for k in ("subject", "predicate")}
    texts |= {t for sp in ext_forms.values() for t in sp}
    forms: dict[str, list[tuple[str, str]]] = {
        it["item_id"]: v4_forms.get(it["item_id"]) or (
            [(it["subject"].strip(), it["predicate"].strip())] + ([ext_forms[it["item_id"]]] if it["item_id"] in ext_forms else [])
            + list((v3b or {}).get(it["item_id"], [])))
        for it in items
    }
    train_items = [it for it in items if not is_dev_item(it, args.dev_mod)]
    train = protect_known_answers(train, train_items, forms)
    lab_cnt = require_atomic_classes(train, args.n_match)
    texts |= {t for fl in forms.values() for sp in fl for t in sp}
    train_items_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in train_items:
        train_items_by_lang[it["lang"]].append(it)
    dev_items = [it for it in items if is_dev_item(it, args.dev_mod)]
    cache = cache_states(agent.lm, agent.vocab, dev, texts)
    d_model = int(agent.lm.d_model)
    del agent
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"pairs train={len(train)} dev={len(devset)} texts={len(texts)} label_mix={dict(Counter(MATCH_NAMES[p['label']] for p in train))} ({time.time() - t0:.0f}s)", flush=True)

    head = AtomicMatcherHead(d_model=d_model, d_hid=args.d_hid, n_self_layers=args.n_self_layers, n_match=args.n_match).to(dev)
    n_cls = args.n_match
    cls_w = torch.tensor([len(train) / (n_cls * max(1, lab_cnt[c])) for c in range(n_cls)], dtype=torch.float32, device=dev)
    settle_cols = torch.tensor([c for c in range(n_cls) if c != MATCH_IDS["unrelated"]], dtype=torch.long, device=dev)
    col_pos = torch.full((n_cls,), -1, dtype=torch.long, device=dev)
    col_pos[settle_cols] = torch.arange(len(settle_cols), device=dev)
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
                own = torch.tensor(own_idx, dtype=torch.long, device=dev)
                loss = atomic_contrast_loss(logits, y, own, groups, cls_w if args.loss == "split" else None, settle_cols, col_pos)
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
