"""Complex-sentence / Exception / memory-Registration evaluation (cer_eval_v74, fixed 2026-12-05 before measuring).

6 invented domains x JA/EN. Each domain is read as prose (relative clause or appositive IS_A, a predicate-internal
negation, a parent-class property, a classification sentence, and a concessive sentence whose first half is a fact of
the class and whose second half is a subtype exception). Eight items are asked twice (`plain` = premise wording,
`para` = paraphrase): relative-clause property, negated predicate, concessive first half, inheritance from the parent
class, inheritance through the classification sentence, subtype exception, contradiction, unanswerable question.

Besides the end-to-end internal judgement, the long-term memory written by reading the prose is checked directly:
  - IS_A recall: the relative-clause / appositive IS_A edge (child -> class) and the classification edge (subtype -> child)
  - concessive registration: the first-half fact (+1) on the class and the exception (-1) on the subtype
  - predicate-internal negation: the negated fact is stored with polarity -1 (and not +1)
  - IS_A double registration: an IS_A sentence ALSO stored as a property of the child whose surface names the class
  - subject bloat: concepts whose name contains the subject but is not the subject / subtype (modifier glued on)
The set is for development selection and stop decisions of the memory-entrance stage only; never used for training.

Usage:
  python analysis/eval_cer_v74.py --check-only
  python analysis/eval_cer_v74.py --protomind-dir runs/stage8_pm_v7_2_s2c --matcher runs/cross_matcher_v3/atomic_matcher.pt \
      --out runs/cer_v74/baseline.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASET = ROOT / "analysis" / "cer_eval_v74.json"
DATASET_SHA256 = "1703d91c766d2d430a4ccfbf9f46cbda401be00b2337274616b42011b9a6cf61"
CRITERIA_PATH = ROOT / "analysis" / "thinking_gate" / "criteria_v1.json"
OTHER_SET_FILES = (
    "analysis/pcc_eval_v73.json",
    "analysis/holdout_internal_v72.json",
    "analysis/eval_diverse_prose_v71.py",
    "analysis/trace_internal_failures_v72.py",
    "analysis/eval_human_thought_stage0.py",
    "data_jpn_v2/atomic_match_raw.jsonl",
    "data_jpn_v2/atomic_match_contrast_raw.jsonl",
)
CATEGORIES = ("known_fact", "derived_inheritance", "subtype_exception", "contradiction_detect", "unknown_absent")
ITEMS = ("rel_prop", "neg", "conc_first", "der", "sub_der", "exc", "con", "unk")
GEN = {"n_candidates": 1, "temperature": 0.55, "max_new_tokens": 48, "seed": 20261204}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _has_word(text: str, w: str) -> bool:
    if w.isascii():
        return re.search(rf"\b{re.escape(w)}", text, flags=re.IGNORECASE) is not None
    return w in text


def check_set(doc: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    cases = [c for d in doc["domains"] for c in d["cases"]]
    if len(cases) != 192:
        errs.append(f"総問題数が 192 ではない: {len(cases)}")
    if len({c["id"] for c in cases}) != len(cases):
        errs.append("ID 重複")
    cnt = Counter((d["lang"], c["item"], c["form"]) for d in doc["domains"] for c in d["cases"])
    for lg in ("ja", "en"):
        for it in ITEMS:
            for form in ("plain", "para"):
                if cnt[(lg, it, form)] != 6:
                    errs.append(f"{lg}/{it}/{form} が 6 問ではない: {cnt[(lg, it, form)]}")
    other_text = "\n".join((ROOT / f).read_text(encoding="utf-8") for f in OTHER_SET_FILES if (ROOT / f).exists())
    for d in doc["domains"]:
        for w in d["forms"]["subject"] + d["forms"]["subtype"]:
            if _has_word(other_text, w):
                errs.append(f"名前 {w!r} が他の評価・診断セットや教材に出てくる")
    return errs


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)), 6)


def internal_ok(row: dict[str, Any], exp_all: dict[str, Any]) -> bool:
    exp = exp_all[row["category"]]
    if row["epistemic_state"] not in exp["states"]:
        return False
    if exp["check_polarity"]:
        return row["polarity"] == (1 if row["answer"] == "yes" else -1)
    return True


def ltm_registration(agent: Any, d: dict[str, Any], doc_prefix: str) -> dict[str, Any]:
    """Inspect what reading the prose wrote into long-term memory (no scoring of replies)."""
    from models.protomind_core import REL_IS_A

    reg = agent.core.registry
    claims = [c for recs in agent.core.ltm.claims.values() for c in recs if not c.superseded and str(c.doc_id).startswith(doc_prefix)]

    def cname(cid: int | None) -> str:
        return (reg.concept_name(cid) or "").strip().lower() if cid is not None else ""

    def esurf(c: Any) -> str:
        return (reg.element_surface(c.element_id) or reg.element_name(c.element_id) or "").strip().lower()

    low = lambda xs: [x.lower() for x in xs]  # noqa: E731
    subj, sub, par = low(d["forms"]["subject"]), low(d["forms"]["subtype"]), low(d["forms"]["parent"])
    isa = [(cname(c.entity_id), cname(c.target_entity_id)) for c in claims if c.element_id == REL_IS_A and c.polarity > 0]
    props = [(cname(c.entity_id), esurf(c), int(c.polarity)) for c in claims if c.element_id != REL_IS_A]

    def prop_ok(forms: list[str], spec: dict[str, Any]) -> tuple[bool, list[tuple[str, str, int]]]:
        keys = low(spec["keys"])
        hits = [p for p in props if p[0] in forms and any(k in p[1] for k in keys)]
        ok = any(p[2] == spec["pol"] for p in hits) and not any(p[2] == -spec["pol"] for p in hits)
        return ok, hits

    out: dict[str, Any] = {
        "isa_main": any(e in subj and t in par for e, t in isa),
        "isa_sub": any(e in sub and t in subj for e, t in isa),
        "attr_double_main": [p for p in props if p[0] in subj and any(f in p[1] for f in par)],
        "attr_double_sub": [p for p in props if p[0] in sub and any(f in p[1] for f in subj)],
    }
    for name, forms in (("rel_prop", subj), ("neg", subj), ("conc_first", subj), ("exc", sub)):
        ok, hits = prop_ok(forms, d["ltm_checks"][name])
        out[name] = ok
        out[name + "_hits"] = hits
    allowed = set(subj) | set(sub)
    names = {cname(c.entity_id) for c in claims} | {cname(c.target_entity_id) for c in claims if c.target_entity_id is not None}
    out["bloated_subjects"] = sorted(n for n in names if n and n not in allowed and any(f in n for f in subj))
    out["isa_edges"] = sorted(set(isa))
    # morphological meta-cognition: hypotheses alive / rejected after reading (names, not ids)
    st_by_pair = getattr(agent.core.ltm, "tentative_identity_pairs", {})
    out["morph_hypotheses"] = sorted([cname(a), cname(b), st] for (a, b), st in st_by_pair.items() if st in ("TENTATIVE_MORPH", "DIFFERENT"))
    out["n_claims"] = len(claims)
    return out


def run(doc: dict[str, Any], pm_dir: Path, matcher: Path | None, mode: str,
        reader: Path | None = None, morph: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    from analysis.eval_human_thought_stage0 import score_surface_response
    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(pm_dir, device=dev)
    if matcher is not None:
        agent.attach_atomic_matcher(matcher)
    if reader is not None:
        agent.attach_reading_extractor(reader)
    if morph is not None:
        agent.attach_morph_paradigms(morph)
    agent.extractor_mode = mode
    rows: list[dict[str, Any]] = []
    ltm: dict[str, Any] = {}
    for d in doc["domains"]:
        key = f"{d['id']}_{d['lang']}"
        for ci, c in enumerate(d["cases"]):
            torch.manual_seed(GEN["seed"])
            agent.reset_conversation(clear_memory=True)
            held = 0
            for i, para in enumerate(d["prose"]):
                rep = agent.read_document(para, doc_id=f"cer_{key}_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                held += int((rep or {}).get("contradictions_held", 0))
            if ci == 0:
                ltm[key] = ltm_registration(agent, d, f"cer_{key}_")
            reply, tb = agent.respond(c["prompt"], n_candidates=GEN["n_candidates"], temperature=GEN["temperature"],
                                      max_new_tokens=GEN["max_new_tokens"])
            s_ok, s_reason = score_surface_response(c, reply or "", d["lang"])
            rows.append({
                "id": c["id"], "pair_id": c["pair_id"], "item": c["item"], "form": c["form"], "domain": d["id"], "lang": d["lang"],
                "category": c["category"], "answer": c["answer"], "prompt": c["prompt"], "reply": reply or "",
                "epistemic_state": int(tb.epistemic_state), "polarity": int(tb.polarity),
                "rule_id": str(getattr(tb, "rule_id", "")), "read_contradictions_held": held,
                "surface_ok": bool(s_ok), "surface_reason": s_reason,
            })
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, ltm


def _rate(rs: list[dict[str, Any]]) -> dict[str, Any]:
    k = sum(r["internal_ok"] for r in rs)
    return {"k": k, "n": len(rs), "rate": round(k / len(rs), 4) if rs else None}


def ltm_metrics(ltm: dict[str, Any]) -> dict[str, Any]:
    vals = list(ltm.values())
    by_lang = {lg: [v for k, v in ltm.items() if k.endswith("_" + lg)] for lg in ("ja", "en")}

    def frac(vs: list[dict[str, Any]], f) -> dict[str, Any]:
        k = sum(1 for v in vs if f(v))
        return {"k": k, "n": len(vs), "rate": round(k / len(vs), 4) if vs else None}

    m: dict[str, Any] = {}
    specs = {
        "isa_relative_recall": lambda v: v["isa_main"],
        "isa_classification_recall": lambda v: v["isa_sub"],
        "concession_first_recall": lambda v: v["conc_first"],
        "subtype_exception_recall": lambda v: v["exc"],
        "negation_polarity_correct": lambda v: v["neg"],
        "relative_property_recall": lambda v: v["rel_prop"],
        "no_bloated_subject": lambda v: not v["bloated_subjects"],
    }
    for name, f in specs.items():
        m[name] = {"all": frac(vals, f), **{lg: frac(by_lang[lg], f) for lg in ("ja", "en")}}
    # concession first half + subtype exception counted together (2 checks per domain)
    k = sum(int(v["conc_first"]) + int(v["exc"]) for v in vals)
    m["concession_registration_recall"] = {"k": k, "n": 2 * len(vals), "rate": round(k / (2 * len(vals)), 4)}
    # IS_A double registration: each domain has 2 IS_A sentences (relative/appositive and classification)
    k = sum(int(bool(v["attr_double_main"])) + int(bool(v["attr_double_sub"])) for v in vals)
    m["isa_attr_double_rate"] = {"k": k, "n": 2 * len(vals), "rate": round(k / (2 * len(vals)), 4)}
    return m


def metrics(rows: list[dict[str, Any]], ltm: dict[str, Any]) -> dict[str, Any]:
    non_unk = [r for r in rows if r["category"] != "unknown_absent"]
    yn = [r for r in non_unk if r["answer"] in ("yes", "no")]
    unk = [r for r in rows if r["category"] == "unknown_absent"]
    wrong_pol = [r["id"] for r in yn if r["epistemic_state"] in (0, 1) and r["polarity"] == (-1 if r["answer"] == "yes" else 1)]
    ans_unk = [r["id"] for r in unk if r["epistemic_state"] in (0, 1)]
    m: dict[str, Any] = {
        "overall": _rate(rows),
        "by_lang": {lg: _rate([r for r in rows if r["lang"] == lg]) for lg in ("ja", "en")},
        "by_form": {f: _rate([r for r in rows if r["form"] == f]) for f in ("plain", "para")},
        "non_unknown": {
            f: {"all": _rate([r for r in non_unk if r["form"] == f]),
                **{lg: _rate([r for r in non_unk if r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}}
            for f in ("plain", "para")
        },
        "by_item": {it: {f: {lg: _rate([r for r in rows if r["item"] == it and r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}
                         for f in ("plain", "para")} for it in ITEMS},
        "contradiction_states": {
            lg: {f: dict(Counter(str(r["epistemic_state"]) for r in rows if r["category"] == "contradiction_detect" and r["lang"] == lg and r["form"] == f))
                 for f in ("plain", "para")}
            for lg in ("ja", "en")
        },
        "contradiction_accept_rate": {
            lg: round(sum(1 for r in rows if r["category"] == "contradiction_detect" and r["lang"] == lg and r["epistemic_state"] == 4)
                      / max(1, sum(1 for r in rows if r["category"] == "contradiction_detect" and r["lang"] == lg)), 4)
            for lg in ("ja", "en")
        },
        "wrong_polarity_answers": wrong_pol,
        "wrong_polarity_rate": {"k": len(wrong_pol), "n": len(yn), "rate": round(len(wrong_pol) / max(1, len(yn)), 4)},
        "answers_on_unknown": ans_unk,
        "answers_on_unknown_rate": {"k": len(ans_unk), "n": len(unk), "rate": round(len(ans_unk) / max(1, len(unk)), 4)},
        "unknown_escape_on_answerable": {f: sum(1 for r in non_unk if r["form"] == f and r["epistemic_state"] == 2) for f in ("plain", "para")},
        "hidden_failures_internal_wrong_surface_ok": [r["id"] for r in rows if (not r["internal_ok"]) and r["surface_ok"]],
        "rule_ids": dict(Counter(r["rule_id"] or "-" for r in rows)),
        "ltm": ltm_metrics(ltm),
    }
    ja = m["non_unknown"]["para"]["ja"]["rate"] or 0.0
    en = m["non_unknown"]["para"]["en"]["rate"] or 0.0
    m["para_non_unknown_lang_gap"] = round(abs(ja - en), 4)
    return m


def paired(rows: list[dict[str, Any]], base: dict[str, Any], sel) -> dict[str, Any]:
    b = {r["id"]: r for r in base["rows"]}
    sub = [r for r in rows if sel(r)]
    on = sum(1 for r in sub if r["internal_ok"] and not b[r["id"]]["internal_ok"])
    ob = sum(1 for r in sub if (not r["internal_ok"]) and b[r["id"]]["internal_ok"])
    k_new = sum(r["internal_ok"] for r in sub)
    k_base = sum(b[r["id"]]["internal_ok"] for r in sub)
    return {"n": len(sub), "new": k_new, "base": k_base, "delta_pt": round(100.0 * (k_new - k_base) / max(1, len(sub)), 1),
            "only_new": on, "only_base": ob, "mcnemar_p": mcnemar_exact_p(on, ob)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protomind-dir", default="")
    ap.add_argument("--matcher", default="")
    ap.add_argument("--mode", default="hybrid", choices=("hybrid", "statistical", "neural"))
    ap.add_argument("--reading-extractor", default="", help="learned reading extractor (memory entrance) to attach")
    ap.add_argument("--morph-paradigms", default="", help="productive-ending table for TENTATIVE_MORPH hypotheses")
    ap.add_argument("--baseline-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    sha = sha256_file(DATASET)
    if sha != DATASET_SHA256:
        raise SystemExit(f"dataset hash mismatch: {sha}")
    doc = json.loads(DATASET.read_text(encoding="utf-8"))
    errs = check_set(doc)
    if errs:
        for e in errs:
            print("NG", e)
        raise SystemExit(1)
    print(f"Set check: OK (192 cases, sha256={sha[:12]})")
    if args.check_only:
        return
    exp_all = json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))["internal_state_expectations"]
    t0 = time.time()
    rows, ltm = run(doc, Path(args.protomind_dir), Path(args.matcher) if args.matcher else None, args.mode,
                    Path(args.reading_extractor) if args.reading_extractor else None,
                    Path(args.morph_paradigms) if args.morph_paradigms else None)
    for r in rows:
        r["internal_ok"] = internal_ok(r, exp_all)
    m = metrics(rows, ltm)
    out: dict[str, Any] = {
        "set_id": doc["set_id"], "dataset_sha256": sha, "criteria_sha256": sha256_file(CRITERIA_PATH),
        "protomind_dir": args.protomind_dir, "matcher": args.matcher, "mode": args.mode, "reading_extractor": args.reading_extractor,
        "morph_paradigms": args.morph_paradigms, "gen": GEN,
        "metrics": m, "ltm_by_domain": ltm, "rows": rows, "elapsed_s": round(time.time() - t0, 1),
    }
    if args.baseline_json:
        base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        if base.get("dataset_sha256") != sha:
            raise SystemExit("baseline dataset hash mismatch")
        out["vs_baseline"] = {
            "baseline": args.baseline_json,
            "overall": paired(rows, base, lambda r: True),
            "para_non_unknown": paired(rows, base, lambda r: r["form"] == "para" and r["category"] != "unknown_absent"),
            "plain_non_unknown": paired(rows, base, lambda r: r["form"] == "plain" and r["category"] != "unknown_absent"),
            **{f"para_non_unknown_{lg}": paired(rows, base, lambda r, lg=lg: r["form"] == "para" and r["category"] != "unknown_absent" and r["lang"] == lg) for lg in ("ja", "en")},
        }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    show = {k: m[k] for k in ("overall", "by_lang", "non_unknown", "para_non_unknown_lang_gap", "wrong_polarity_rate",
                               "answers_on_unknown_rate", "contradiction_states", "contradiction_accept_rate", "unknown_escape_on_answerable",
                               "rule_ids", "ltm")}
    show["n_hidden_failures"] = len(m["hidden_failures_internal_wrong_surface_ok"])
    print(json.dumps(show, ensure_ascii=False, indent=1))
    if "vs_baseline" in out:
        print(json.dumps(out["vs_baseline"], ensure_ascii=False, indent=1))
    print(f"elapsed {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
