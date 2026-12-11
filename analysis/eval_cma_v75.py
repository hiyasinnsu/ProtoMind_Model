"""Asymmetric-entailment evaluation of the atomic matcher (cma_eval_v75, fixed 2026-12-06 before measuring).

6 invented domains x JA/EN, 8 items asked twice (`plain` = premise wording, `para` = paraphrase), 192 cases:
  ent     modifier omitted: a detailed +1 memory answers the coarser question -> yes          (known_fact)
  over    reverse over-detail: a coarse +1 memory does not settle a detailed question -> unknown (unknown_absent)
  negdet  a detailed -1 memory does not settle the coarse question -> unknown, never "no"     (unknown_absent)
  exc     name-sharing subtype with an exception -> no                                       (subtype_exception)
  par     the parent of that subtype keeps its own property -> yes                           (known_fact)
  chonly  a property of the subtype only, asked of the name-sharing parent -> unknown         (unknown_absent)
  con     denial of the coarse content of a detailed +1 memory -> contradiction             (contradiction_detect)
  unk     nothing in memory -> unknown                                                       (unknown_absent)
Half of the items must NOT be answered, so the report separates the answerable items from the must-not-answer items
(an "always unknown" system gets 0 on the first, an "always answer" system 0 on the second) and gives their mean.
Long-term memory written by reading the prose is inspected too (was the modifier kept, the -1 kept, the exception
stored on the subtype). The set is for development selection and stop decisions only; never used for training.

Usage:
  python analysis/eval_cma_v75.py --check-only
  python analysis/eval_cma_v75.py --protomind-dir runs/stage8_pm_v7_2_s2c --matcher runs/cross_matcher_v3/atomic_matcher.pt \\
      --reading-extractor runs/reading_extractor_v3b/reading_extractor.pt --morph-paradigms runs/morph/morph_paradigms.json \\
      --out runs/cma_v75/baseline_cross3.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.eval_cer_v74 import GEN, internal_ok, mcnemar_exact_p, sha256_file  # noqa: E402

DATASET = ROOT / "analysis" / "cma_eval_v75.json"
DATASET_SHA256 = "b57f6a6cfaf92decbb403baa4a4a908f451bf8925f65e7d8e0a816fbca2e097f"
STATE_EXPECTATIONS = {
    "known_fact": {"states": (0, 1), "check_polarity": True},
    "subtype_exception": {"states": (0, 1), "check_polarity": True},
    "unknown_absent": {"states": (2,), "check_polarity": False},
    "contradiction_detect": {"states": (3,), "check_polarity": False},
}
ITEMS = ("ent", "over", "negdet", "exc", "par", "chonly", "con", "unk")
ANSWERABLE = ("ent", "exc", "par", "con")
MUST_NOT_ANSWER = ("over", "negdet", "chonly", "unk")
# Name-overlap check: every evaluation / practice / diagnosis set, the training material and the s2c corpus.
NAME_CHECK_FILES = (
    "analysis/pcc_eval_v73.json", "analysis/holdout_internal_v72.json", "analysis/cer_eval_v74.json",
    "analysis/eval_diverse_prose_v71.py", "analysis/trace_internal_failures_v72.py", "analysis/eval_human_thought_stage0.py",
    "analysis/eval_penguin_exemplar_v60.py",
)
NAME_CHECK_DIRS = ("data_jpn_v2", "data_open_v1", "data_jpn_llm_g3", "tests")


def corpus_files() -> list[Path]:
    files = [ROOT / f for f in NAME_CHECK_FILES if (ROOT / f).exists()]
    for d in NAME_CHECK_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p.suffix in (".jsonl", ".json", ".txt", ".py"):
                files.append(p)
    return files


def name_hits(names: list[str], files: list[Path]) -> dict[str, list[str]]:
    """Case-folded substring search, line by line (no chunk boundary can split a name)."""
    low = [n.casefold() for n in names]
    hits: dict[str, set[str]] = {n: set() for n in low}
    for p in files:
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                t = line.casefold()
                for n in low:
                    if n in t:
                        hits[n].add(p.relative_to(ROOT).as_posix())
    return {n: sorted(v) for n, v in hits.items() if v}


def check_set(doc: dict[str, Any], deep: bool = True) -> list[str]:
    from scripts.build_atomic_match_data import contains_forbidden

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
    for d in doc["domains"]:
        for c in d["cases"]:
            if c["category"] != doc["items"][c["item"]]["category"] or c["answer"] != doc["items"][c["item"]]["answer"]:
                errs.append(f"{c['id']}: 項目と種別・正解が合わない")
    names = sorted({w for d in doc["domains"] for w in d["forms"]["subject"] + d["forms"]["subtype"]})
    # every subject / subtype name is excluded from training material by the shared forbidden list
    for w in names:
        if not contains_forbidden(w):
            errs.append(f"名前 {w!r} が FORBIDDEN_SUBSTRINGS に入っていない")
    if deep:
        for n, files in name_hits(names, corpus_files()).items():
            errs.append(f"名前 {n!r} が他の評価・練習・診断セット、教材、コーパスに出てくる: {files[:4]}")
    return errs


def ltm_registration(agent: Any, d: dict[str, Any], doc_prefix: str) -> dict[str, Any]:
    """What reading the prose wrote (no scoring of replies): modifier kept (+1), modifier kept with -1, exception."""
    from models.protomind_core import REL_IS_A

    reg = agent.core.registry
    claims = [c for recs in agent.core.ltm.claims.values() for c in recs if not c.superseded and str(c.doc_id).startswith(doc_prefix)]

    def cname(cid: int | None) -> str:
        return (reg.concept_name(cid) or "").strip().lower() if cid is not None else ""

    def esurf(c: Any) -> str:
        return (reg.element_surface(c.element_id) or reg.element_name(c.element_id) or "").strip().casefold()

    low = lambda xs: [x.lower() for x in xs]  # noqa: E731
    subj, sub = low(d["forms"]["subject"]), low(d["forms"]["subtype"])
    props = [(cname(c.entity_id), esurf(c), int(c.polarity)) for c in claims if c.element_id != REL_IS_A]
    out: dict[str, Any] = {}
    for name, forms in (("ent", subj), ("negdet", subj), ("exc", sub)):
        spec = d["ltm_checks"][name]
        hits = [p for p in props if p[0] in forms and
                all(any(k.casefold() in p[1] for k in group) for group in spec["required"])]
        out[name] = any(p[2] == spec["pol"] for p in hits) and not any(p[2] == -spec["pol"] for p in hits)
        out[name + "_hits"] = hits
    out["n_claims"] = len(claims)
    return out


def run(doc: dict[str, Any], pm_dir: Path, matcher: Path | None, mode: str, reader: Path | None = None,
        morph: Path | None = None, min_confidence: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    from analysis.eval_human_thought_stage0 import score_surface_response
    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(pm_dir, device=dev)
    if matcher is not None:
        agent.attach_atomic_matcher(matcher, min_confidence=min_confidence)
    if reader is not None:
        agent.attach_reading_extractor(reader)
    if morph is not None:
        agent.attach_morph_paradigms(morph)
    agent.extractor_mode = mode
    rows: list[dict[str, Any]] = []
    ltm: dict[str, Any] = {}
    attached_matcher = agent.core.knowledge.atomic_matcher
    for d in doc["domains"]:
        key = f"{d['id']}_{d['lang']}"
        for ci, c in enumerate(d["cases"]):
            torch.manual_seed(GEN["seed"])
            agent.reset_conversation(clear_memory=True)
            if agent.core.knowledge.atomic_matcher is not attached_matcher:
                raise RuntimeError("atomic matcher was lost on case reset")
            held = 0
            for i, para in enumerate(d["prose"]):
                rep = agent.read_document(para, doc_id=f"cma_{key}_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                held += int((rep or {}).get("contradictions_held", 0))
            if ci == 0:
                ltm[key] = ltm_registration(agent, d, f"cma_{key}_")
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


def metrics(rows: list[dict[str, Any]], ltm: dict[str, Any]) -> dict[str, Any]:
    ans = [r for r in rows if r["item"] in ANSWERABLE]
    mna = [r for r in rows if r["item"] in MUST_NOT_ANSWER]
    yn = [r for r in ans if r["answer"] in ("yes", "no")]
    wrong_pol = [r["id"] for r in yn if r["epistemic_state"] in (0, 1) and r["polarity"] == (-1 if r["answer"] == "yes" else 1)]
    answered_mna = [r["id"] for r in mna if r["epistemic_state"] in (0, 1)]
    negdet_no = [r["id"] for r in rows if r["item"] == "negdet" and r["epistemic_state"] in (0, 1) and r["polarity"] == -1]
    m: dict[str, Any] = {
        "overall": _rate(rows),
        "answerable": {f: {"all": _rate([r for r in ans if r["form"] == f]),
                           **{lg: _rate([r for r in ans if r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}}
                       for f in ("plain", "para")},
        "must_not_answer": {f: {"all": _rate([r for r in mna if r["form"] == f]),
                                **{lg: _rate([r for r in mna if r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}}
                            for f in ("plain", "para")},
        "by_item": {it: {f: {lg: _rate([r for r in rows if r["item"] == it and r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}
                         for f in ("plain", "para")} for it in ITEMS},
        "wrong_polarity_answers": wrong_pol,
        "wrong_polarity_rate": {"k": len(wrong_pol), "n": len(yn), "rate": round(len(wrong_pol) / len(yn), 4) if yn else None},
        "answers_on_must_not_answer": answered_mna,
        "answers_on_must_not_answer_rate": {"k": len(answered_mna), "n": len(mna), "rate": round(len(answered_mna) / len(mna), 4) if mna else None},
        "negdet_answered_no": negdet_no,
        "unknown_escape_on_answerable": {f: sum(1 for r in ans if r["form"] == f and r["epistemic_state"] == 2) for f in ("plain", "para")},
        "contradiction_states": {lg: dict(Counter(str(r["epistemic_state"]) for r in rows if r["item"] == "con" and r["lang"] == lg))
                                 for lg in ("ja", "en")},
        "hidden_failures_internal_wrong_surface_ok": [r["id"] for r in rows if (not r["internal_ok"]) and r["surface_ok"]],
        "rule_ids": dict(Counter(r["rule_id"] or "-" for r in rows)),
        "ltm": {k: {"k": sum(int(v[k]) for v in ltm.values()), "n": len(ltm)} for k in ("ent", "negdet", "exc")},
    }
    a = _rate(ans)["rate"]
    b = _rate(mna)["rate"]
    m["balanced"] = round((a + b) / 2.0, 4) if a is not None and b is not None else None
    ja = _rate([r for r in ans if r["lang"] == "ja" and r["form"] == "para"])["rate"]
    en = _rate([r for r in ans if r["lang"] == "en" and r["form"] == "para"])["rate"]
    m["para_answerable_lang_gap"] = round(abs(ja - en), 4) if ja is not None and en is not None else None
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
    ap.add_argument("--min-confidence", type=float, default=None, help="override the matcher's stored floor")
    ap.add_argument("--mode", default="hybrid", choices=("hybrid", "statistical", "neural"))
    ap.add_argument("--reading-extractor", default="")
    ap.add_argument("--morph-paradigms", default="")
    ap.add_argument("--baseline-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--shallow-check", action="store_true", help="skip the corpus-wide name scan (development only)")
    args = ap.parse_args()

    sha = sha256_file(DATASET)
    if sha != DATASET_SHA256:
        raise SystemExit(f"dataset hash mismatch: {sha}")
    doc = json.loads(DATASET.read_text(encoding="utf-8"))
    t0 = time.time()
    errs = check_set(doc, deep=not args.shallow_check)
    if errs:
        for e in errs:
            print("NG", e)
        raise SystemExit(1)
    print(f"Set check: OK (192 cases, sha256={sha[:12]}, name scan {'skipped' if args.shallow_check else 'corpus-wide'}, "
          f"{time.time() - t0:.0f}s)")
    if args.check_only:
        return
    t0 = time.time()
    rows, ltm = run(doc, Path(args.protomind_dir), Path(args.matcher) if args.matcher else None, args.mode,
                    Path(args.reading_extractor) if args.reading_extractor else None,
                    Path(args.morph_paradigms) if args.morph_paradigms else None, args.min_confidence)
    for r in rows:
        r["internal_ok"] = internal_ok(r, STATE_EXPECTATIONS)
    m = metrics(rows, ltm)
    out: dict[str, Any] = {
        "set_id": doc["set_id"], "dataset_sha256": sha, "state_expectations": STATE_EXPECTATIONS,
        "protomind_dir": args.protomind_dir, "matcher": args.matcher, "min_confidence": args.min_confidence, "mode": args.mode,
        "reading_extractor": args.reading_extractor, "morph_paradigms": args.morph_paradigms, "gen": GEN,
        "metrics": m, "ltm_by_domain": ltm, "rows": rows, "elapsed_s": round(time.time() - t0, 1),
    }
    if args.baseline_json:
        base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        if base.get("dataset_sha256") != sha:
            raise SystemExit("baseline dataset hash mismatch")
        out["vs_baseline"] = {
            "baseline": args.baseline_json,
            "overall": paired(rows, base, lambda r: True),
            "answerable": paired(rows, base, lambda r: r["item"] in ANSWERABLE),
            "must_not_answer": paired(rows, base, lambda r: r["item"] in MUST_NOT_ANSWER),
            **{f"item_{it}": paired(rows, base, lambda r, it=it: r["item"] == it) for it in ITEMS},
        }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    show = {k: m[k] for k in ("overall", "balanced", "answerable", "must_not_answer", "para_answerable_lang_gap", "wrong_polarity_rate",
                               "answers_on_must_not_answer_rate", "negdet_answered_no", "contradiction_states", "rule_ids", "ltm")}
    print(json.dumps(show, ensure_ascii=False, indent=1))
    if "vs_baseline" in out:
        print(json.dumps(out["vs_baseline"], ensure_ascii=False, indent=1))
    print(f"elapsed {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
