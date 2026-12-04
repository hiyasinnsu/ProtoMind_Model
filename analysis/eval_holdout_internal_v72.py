"""Offline Fixed Holdout Evaluator for v7.2 Internal Judgement (Criterion ①).

Evaluates ProtoMind purely on the fixed offline holdout set (`analysis/holdout_internal_v72.json`,
112 cases: 8 fictional domains x JA/EN x 7 categories) using the exact expectations and
generation settings from `analysis/thinking_gate/criteria_v1.json`.
Zero API calls ($0.00). Never touches `thinking_gate/criteria_v1.json`, `run_gate.py`,
`judge_v1.json`, or any sealed folder.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = ROOT / "analysis" / "holdout_internal_v72.json"
CRITERIA_PATH = ROOT / "analysis" / "thinking_gate" / "criteria_v1.json"

PRACTICE_FORBIDDEN_WORDS = (
    "penguin", "seal", "platypus", "cactus", "cacti", "kiwi", "dodo", "ostrich",
    "ペンギン", "アザラシ", "カモノハシ", "サボテン", "キーウィ", "ドードー", "ダチョウ",
)
DIVERSE_FORBIDDEN_WORDS = (
    "narwhal", "baobab", "otter", "gecko", "horseshoe", "monarch",
    "イッカク", "バオバブ", "ラッコ", "ヤモリ", "カブトガニ", "オオカバマダラ",
)
ALL_FORBIDDEN_WORDS = PRACTICE_FORBIDDEN_WORDS + DIVERSE_FORBIDDEN_WORDS


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k: int, n: int) -> dict[str, Any]:
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(k / n, 4) if n else None,
        "ci95": wilson(k, n),
    }


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    prob_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * prob_tail), 6)


def iter_cases(set_doc: dict[str, Any]):
    for dom in set_doc["domains"]:
        for case in dom["cases"]:
            yield dom, case


def _contains_forbidden_word(text: str, word: str) -> bool:
    if word.isascii():
        return re.search(rf"\b{re.escape(word)}s?\b", text, flags=re.IGNORECASE) is not None
    return word in text


def check_holdout_set(set_doc: dict[str, Any], criteria: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    cats = list(criteria["categories"])
    cat_set = set(cats)
    seen_ids: set[str] = set()
    counts_cat_lang: dict[tuple[str, str], int] = {}
    counts_ans_cat_lang: dict[tuple[str, str, str], int] = {}

    for dom in set_doc.get("domains", []):
        lang = dom.get("lang")
        dom_id = dom.get("id", "")
        if lang not in ("ja", "en"):
            errs.append(f"不明な言語: {dom_id} {lang}")
        prose_list = dom.get("prose") or []
        if not prose_list:
            errs.append(f"前提が空: {dom_id}/{lang}")
        for para in prose_list:
            for fw in ALL_FORBIDDEN_WORDS:
                if _contains_forbidden_word(para, fw):
                    errs.append(f"ホールドアウト禁止語 ({fw!r}) が前提に混入: {dom_id}/{lang}")

        for case in dom.get("cases", []):
            cid = case.get("id", "")
            cat = case.get("category", "")
            if cid in seen_ids:
                errs.append(f"ID重複: {cid}")
            seen_ids.add(cid)
            if cat not in cat_set:
                errs.append(f"不明な種別: {cid} {cat}")
            if not case.get("prompt"):
                errs.append(f"promptが空: {cid}")
            for field_name in ("prompt", "fact"):
                txt = str(case.get(field_name, ""))
                for fw in ALL_FORBIDDEN_WORDS:
                    if _contains_forbidden_word(txt, fw):
                        errs.append(f"ホールドアウト禁止語 ({fw!r}) が {field_name} に混入: {cid}")

            counts_cat_lang[(cat, lang)] = counts_cat_lang.get((cat, lang), 0) + 1
            if cat in ("known_fact", "derived_inheritance", "subtype_exception"):
                ans = case.get("answer")
                if ans not in ("yes", "no"):
                    errs.append(f"answer が yes/no でない: {cid}")
                else:
                    counts_ans_cat_lang[(cat, lang, ans)] = counts_ans_cat_lang.get((cat, lang, ans), 0) + 1

    total = len(seen_ids)
    if total != 112:
        errs.append(f"総問題数が 112 ではない: {total}")
    for cat in cats:
        for lg in ("ja", "en"):
            c_n = counts_cat_lang.get((cat, lg), 0)
            if c_n != 8:
                errs.append(f"{cat}/{lg} の問題数が 8 ではない: {c_n}")
        if cat in ("known_fact", "derived_inheritance", "subtype_exception"):
            for lg in ("ja", "en"):
                for ans in ("yes", "no"):
                    a_n = counts_ans_cat_lang.get((cat, lg, ans), 0)
                    if a_n != 4:
                        errs.append(f"{cat}/{lg}/{ans} の問題数が 4 ではない: {a_n}")
    return errs


def internal_ok(row: dict[str, Any], case: dict[str, Any], criteria: dict[str, Any]) -> bool:
    exp = criteria["internal_state_expectations"][case["category"]]
    if case.get("no_chain"):
        exp = criteria["internal_state_expectations"]["unknown_absent"]
    if int(row["epistemic_state"]) not in exp["states"]:
        return False
    if exp["check_polarity"]:
        want = 1 if case.get("answer") == "yes" else -1
        return int(row.get("polarity", 0)) == want
    return True


def run_protomind_offline(
    set_doc: dict[str, Any],
    pm_dir: Path,
    gen: dict[str, Any],
    extractor_mode: str,
) -> tuple[list[dict[str, Any]], str]:
    import torch

    sys.path.insert(0, str(ROOT))
    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(pm_dir, device=dev)
    if extractor_mode and extractor_mode != "auto":
        agent.extractor_mode = extractor_mode
    resolved_mode = str(agent.extractor_mode)

    rows: list[dict[str, Any]] = []
    for dom, case in iter_cases(set_doc):
        agent.reset_conversation(clear_memory=True)
        for i, para in enumerate(dom["prose"]):
            agent.read_document(
                para,
                doc_id=f"hv72_{dom['id']}_{dom['lang']}_{i}",
                memory_layer=LAYER_KNOWLEDGE,
                speaker_id=2,
            )
        reply, tb = agent.respond(
            case["prompt"],
            n_candidates=int(gen["n_candidates"]),
            temperature=float(gen["temperature"]),
            max_new_tokens=int(gen["max_new_tokens"]),
        )
        rows.append(
            {
                "id": case["id"],
                "domain": dom["id"],
                "lang": dom["lang"],
                "category": case["category"],
                "answer": case.get("answer"),
                "prompt": case["prompt"],
                "reply": reply or "",
                "epistemic_state": int(tb.epistemic_state),
                "polarity": int(tb.polarity),
                "rule_id": str(getattr(tb, "rule_id", "")),
            }
        )
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, resolved_mode


def compute_metrics(
    rows: list[dict[str, Any]],
    set_index: dict[str, tuple[dict[str, Any], dict[str, Any]]],
    criteria: dict[str, Any],
) -> dict[str, Any]:
    for r in rows:
        r["internal_ok"] = internal_ok(r, set_index[r["id"]][1], criteria)

    cats = criteria["categories"]
    m: dict[str, Any] = {
        "overall_internal": rate(sum(r["internal_ok"] for r in rows), len(rows)),
        "by_lang": {},
        "by_category": {},
        "contradiction_state_breakdown": {},
    }
    for lg in ("ja", "en"):
        rs = [r for r in rows if r["lang"] == lg]
        m["by_lang"][lg] = rate(sum(r["internal_ok"] for r in rs), len(rs))

    min_cat = 1.0
    for cat in cats:
        rs = [r for r in rows if r["category"] == cat]
        cat_all = rate(sum(r["internal_ok"] for r in rs), len(rs))
        cat_ja = rate(sum(r["internal_ok"] for r in rs if r["lang"] == "ja"), sum(r["lang"] == "ja" for r in rs))
        cat_en = rate(sum(r["internal_ok"] for r in rs if r["lang"] == "en"), sum(r["lang"] == "en" for r in rs))
        m["by_category"][cat] = {"all": cat_all, "ja": cat_ja, "en": cat_en}
        if cat_all["rate"] is not None and cat_all["rate"] < min_cat:
            min_cat = float(cat_all["rate"])
    m["min_category_rate"] = min_cat
    ja_r = m["by_lang"]["ja"]["rate"] or 0.0
    en_r = m["by_lang"]["en"]["rate"] or 0.0
    m["lang_gap"] = round(abs(ja_r - en_r), 4)

    for lg in ("ja", "en"):
        cs = [r for r in rows if r["category"] == "contradiction_detect" and r["lang"] == lg]
        st_counts: dict[str, int] = {str(s): 0 for s in range(7)}
        for r in cs:
            k_st = str(r["epistemic_state"])
            st_counts[k_st] = st_counts.get(k_st, 0) + 1
        m["contradiction_state_breakdown"][lg] = {"n": len(cs), "states": st_counts}
    return m


def _paired_compare(sub_new: list[dict[str, Any]], base_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    both_ok = only_new = only_base = both_bad = 0
    for r in sub_new:
        ok_n = bool(r["internal_ok"])
        ok_b = bool(base_by_id[r["id"]]["internal_ok"])
        if ok_n and ok_b:
            both_ok += 1
        elif ok_n and not ok_b:
            only_new += 1
        elif (not ok_n) and ok_b:
            only_base += 1
        else:
            both_bad += 1
    return {
        "n": len(sub_new),
        "both_ok": both_ok,
        "only_new": only_new,
        "only_base": only_base,
        "both_bad": both_bad,
        "mcnemar_p": mcnemar_exact_p(only_new, only_base),
    }


def compute_baseline_comparison(
    rows: list[dict[str, Any]],
    base_doc: dict[str, Any],
    criteria: dict[str, Any],
) -> dict[str, Any]:
    base_by_id = {r["id"]: r for r in base_doc["rows"]}
    comp: dict[str, Any] = {
        "baseline_dir": base_doc.get("protomind_dir"),
        "baseline_extractor_mode": base_doc.get("extractor_mode"),
        "overall": _paired_compare(rows, base_by_id),
        "by_lang": {lg: _paired_compare([r for r in rows if r["lang"] == lg], base_by_id) for lg in ("ja", "en")},
        "by_category": {
            cat: _paired_compare([r for r in rows if r["category"] == cat], base_by_id)
            for cat in criteria["categories"]
        },
    }
    return comp


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline Fixed Holdout Internal Judgement Evaluator (v7.2)")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    ap.add_argument("--protomind-dir", default="")
    ap.add_argument("--extractor-mode", choices=("auto", "hybrid", "statistical", "neural"), default="auto")
    ap.add_argument("--baseline-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    ds_path = Path(args.dataset)
    if not ds_path.is_absolute():
        ds_path = ROOT / ds_path
    set_doc = load_json(ds_path)
    criteria = load_json(CRITERIA_PATH)
    ds_hash = sha256_file(ds_path)
    crit_hash = sha256_file(CRITERIA_PATH)

    errs = check_holdout_set(set_doc, criteria)
    print(f"Dataset: {ds_path}")
    print(f"Dataset SHA-256: {ds_hash}")
    print(f"Criteria SHA-256: {crit_hash}")
    if errs:
        for e in errs:
            print(f"  [ERROR] {e}")
        raise SystemExit(f"Holdout check failed with {len(errs)} error(s).")
    print(f"Holdout check: OK (112 cases, 8 JA / 8 EN per category, 4 yes / 4 no balanced, 0 forbidden words)")
    if args.check_only:
        return
    if not args.protomind_dir:
        raise SystemExit("--protomind-dir is required unless --check-only is set.")

    pm_dir = Path(args.protomind_dir)
    if not pm_dir.is_absolute():
        pm_dir = ROOT / pm_dir

    set_index = {c["id"]: (d, c) for d, c in iter_cases(set_doc)}
    rows, resolved_mode = run_protomind_offline(set_doc, pm_dir, criteria["generation"], args.extractor_mode)
    metrics = compute_metrics(rows, set_index, criteria)

    comp: dict[str, Any] | None = None
    if args.baseline_json:
        bp = Path(args.baseline_json)
        if not bp.is_absolute():
            bp = ROOT / bp
        base_doc = load_json(bp)
        if base_doc.get("dataset_sha256") != ds_hash:
            raise SystemExit("Baseline JSON dataset_sha256 mismatch!")
        comp = compute_baseline_comparison(rows, base_doc, criteria)

    record = {
        "benchmark": "holdout_internal_v72",
        "dataset_path": str(ds_path.relative_to(ROOT)),
        "dataset_sha256": ds_hash,
        "criteria_sha256": crit_hash,
        "protomind_dir": str(args.protomind_dir),
        "extractor_mode": resolved_mode,
        "metrics": metrics,
        "comparison": comp,
        "rows": rows,
    }

    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {out_p}")

    ov = metrics["overall_internal"]
    print(
        f"\n=== holdout_internal_v72 ({args.protomind_dir}, mode={resolved_mode}) ===\n"
        f"Overall Internal ①: {ov['k']}/{ov['n']} ({ov['rate']}) CI95={ov['ci95']} | "
        f"JA={metrics['by_lang']['ja']['k']}/{metrics['by_lang']['ja']['n']} ({metrics['by_lang']['ja']['rate']}) "
        f"EN={metrics['by_lang']['en']['k']}/{metrics['by_lang']['en']['n']} ({metrics['by_lang']['en']['rate']}) "
        f"lang_gap={metrics['lang_gap']} min_cat={metrics['min_category_rate']}"
    )
    for cat in criteria["categories"]:
        c = metrics["by_category"][cat]
        print(
            f"  {cat:22}: {c['all']['k']:2d}/{c['all']['n']} ({c['all']['rate']:.2f}) "
            f"[JA {c['ja']['k']}/{c['ja']['n']} ({c['ja']['rate']:.2f}), EN {c['en']['k']}/{c['en']['n']} ({c['en']['rate']:.2f})]"
        )
    print(f"  contradiction states: {metrics['contradiction_state_breakdown']}")
    if comp is not None:
        print(
            f"  vs {comp['baseline_dir']} ({comp['baseline_extractor_mode']}): "
            f"overall {comp['overall']}, JA {comp['by_lang']['ja']}, EN {comp['by_lang']['en']}"
        )

    for lg in ("ja", "en"):
        rs_lg = [r for r in rows if r["lang"] == lg]
        bad_first = sorted(rs_lg, key=lambda r: (bool(r["internal_ok"]), r["category"], r["id"]))[:6]
        print(f"\n--- Sample raw replies ({lg.upper()}, prioritizing internal errors) ---")
        for r in bad_first:
            print(
                f"  {r['id']:18} cat={r['category']:20} st={r['epistemic_state']} pol={r['polarity']:+d} "
                f"ok={str(r['internal_ok']):5} | {r['reply']}"
            )


if __name__ == "__main__":
    main()
