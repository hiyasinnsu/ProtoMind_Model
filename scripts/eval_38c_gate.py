"""Paired evaluation helper for Stage 3.8C gates (sw_train, cma_eval_v75, sw_val, dev, faithful_oracle)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from analysis import eval_cer_v74, eval_cma_v75  # noqa: E402
from models.protomind_core import LAYER_KNOWLEDGE  # noqa: E402
from models.unified_agent import UnifiedProtoMindChat  # noqa: E402
from scripts.diag_entity_oracle_dev import (  # noqa: E402
    DEV_PATH,
    FAITHFUL_CACHE_PATH,
    SW_VAL_PATH,
    _PureOracleExtractor,
    _run_meta_domains,
)

SW_TRAIN_PATH = ROOT / "data_jpn_v2" / "small_world_train.jsonl"
SW_OVERLAP_DOMAINS = frozenset({
    "sw_ja_104",
    "sw_en_105",
    "sw_en_115",
    "sw_en_123",
    "sw_ja_120",
    "sw_en_127",
    "sw_en_129",
    "sw_en_133",
})


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, round(2.0 * tail, 6))


def _clean_sw_counts(domains: list[dict[str, Any]], misses: list[dict[str, Any]]) -> dict[str, Any]:
    miss_set = {f"{m['domain']}::{m['id']}" for m in misses}
    tot = 0
    ok = 0
    ja_ok = ja_tot = en_ok = en_tot = 0
    for d in domains:
        if d["id"] in SW_OVERLAP_DOMAINS:
            continue
        lg = d.get("lang", "")
        for c in d["cases"]:
            key = f"{d['id']}::{c['id']}"
            hit = key not in miss_set
            tot += 1
            if hit:
                ok += 1
            if lg == "ja":
                ja_tot += 1
                if hit:
                    ja_ok += 1
            elif lg == "en":
                en_tot += 1
                if hit:
                    en_ok += 1
    return {
        "ok": ok,
        "n": tot,
        "rate": round(ok / max(1, tot), 4),
        "ja": f"{ja_ok}/{ja_tot}",
        "en": f"{en_ok}/{en_tot}",
    }


def eval_cma_detailed(agent: Any) -> dict[str, Any]:
    doc = json.loads((ROOT / "analysis" / "cma_eval_v75.json").read_text(encoding="utf-8"))
    rows = []
    ltm = {}
    for d in doc["domains"]:
        key = f"{d['id']}_{d['lang']}"
        for ci, c in enumerate(d["cases"]):
            torch.manual_seed(eval_cer_v74.GEN["seed"])
            agent.reset_conversation(clear_memory=True)
            for i, para in enumerate(d["prose"]):
                agent.read_document(para, doc_id=f"cma_{key}_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
            if ci == 0:
                ltm[key] = eval_cma_v75.ltm_registration(agent, d, f"cma_{key}_")
            _, tb = agent.respond(c["prompt"], n_candidates=1, temperature=0.0, max_new_tokens=1, fast_greedy=True)
            row = {
                "id": c["id"],
                "pair_id": c["pair_id"],
                "item": c["item"],
                "form": c["form"],
                "domain": d["id"],
                "lang": d["lang"],
                "category": c["category"],
                "answer": c["answer"],
                "prompt": c["prompt"],
                "reply": "",
                "epistemic_state": int(tb.epistemic_state),
                "polarity": int(tb.polarity),
                "rule_id": str(getattr(tb, "rule_id", "")),
                "read_contradictions_held": 0,
                "surface_ok": False,
            }
            row["internal_ok"] = eval_cma_v75.internal_ok(row, eval_cma_v75.STATE_EXPECTATIONS)
            rows.append(row)
    return summarize_cma(rows, ltm)


def summarize_cma(rows: list[dict[str, Any]], ltm: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-case CMA rows (shared with the 8-node cluster merge so both paths are identical)."""
    m = eval_cma_v75.metrics(rows, ltm)
    passed_ids = sorted(r["id"] for r in rows if r["internal_ok"])
    failed_ids = sorted(r["id"] for r in rows if not r["internal_ok"])
    by_item: dict[str, str] = {}
    for it in sorted({r["item"] for r in rows}):
        sub = [r for r in rows if r["item"] == it]
        by_item[it] = f"{sum(1 for r in sub if r['internal_ok'])}/{len(sub)}"
    return {
        "overall": f"{m['overall']['k']}/{m['overall']['n']}",
        "ok": m["overall"]["k"],
        "n": m["overall"]["n"],
        "wrong_polarity": len(m["wrong_polarity_answers"]),
        "answers_on_mna": len(m["answers_on_must_not_answer"]),
        "negdet": len(m["negdet_answered_no"]),
        "by_item": by_item,
        "ltm_exc": f"{m['ltm']['exc']['k']}/{m['ltm']['exc']['n']}",
        "passed_ids": passed_ids,
        "failed_ids": failed_ids,
    }


def _pass_keys(domains: list[dict[str, Any]], misses: list[dict[str, Any]]) -> set[str]:
    miss_set = {f"{m['domain']}::{m['id']}" for m in misses}
    all_keys = {f"{d['id']}::{c['id']}" for d in domains for c in d["cases"]}
    return all_keys - miss_set


def _pass_keys_by_lang(domains: list[dict[str, Any]], misses: list[dict[str, Any]]) -> tuple[set[str], set[str], set[str]]:
    miss_set = {f"{m['domain']}::{m['id']}" for m in misses}
    all_k: set[str] = set()
    ja_k: set[str] = set()
    en_k: set[str] = set()
    for d in domains:
        lg = d.get("lang", "")
        for c in d["cases"]:
            key = f"{d['id']}::{c['id']}"
            all_k.add(key)
            if lg == "ja":
                ja_k.add(key)
            elif lg == "en":
                en_k.add(key)
    passed = all_k - miss_set
    return passed, passed & ja_k, passed & en_k


def _paired_diff(cur_pass: set[str], ref_pass: set[str]) -> dict[str, Any]:
    only_new = sorted(cur_pass - ref_pass)
    only_old = sorted(ref_pass - cur_pass)
    b, c = len(only_new), len(only_old)
    return {
        "new_ok": len(cur_pass),
        "old_ok": len(ref_pass),
        "delta": len(cur_pass) - len(ref_pass),
        "only_new": b,
        "only_old": c,
        "mcnemar_p": _exact_mcnemar_p(b, c),
        "only_new_ids": only_new[:30],
        "only_old_ids": only_old[:30],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", default="", help="ReadingExtractor checkpoint path (or omit with --oracle)")
    ap.add_argument("--oracle", action="store_true", help="Evaluate dev faithful oracle instead of a trained extractor")
    ap.add_argument("--matcher", default="runs/cross_matcher_v4_iter2/atomic_matcher.pt")
    ap.add_argument("--tau", type=float, default=-1.0, help="Override matcher min_confidence when >= 0")
    ap.add_argument("--beam-contradiction", action="store_true", help="Enable beam re-selection when greedy emits +1/-1 self-contradiction")
    ap.add_argument("--constrain-subject-span", action="store_true", help="Force col-1 subjects to be spans of sentence/prev (or @prev)")
    ap.add_argument("--epistemic-gate", default="")
    ap.add_argument("--use-raw-text", action="store_true")
    ap.add_argument("--ref-json", default="", help="Optional reference JSON from previous eval for paired diff")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev_doc = json.loads(DEV_PATH.read_text(encoding="utf-8"))
    sw_val = [json.loads(l) for l in SW_VAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    sw_tr = [json.loads(l) for l in SW_TRAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(ROOT / "runs/stage8_pm_v7_2_s2c", device=device)
    if args.epistemic_gate:
        gate_p = ROOT / args.epistemic_gate if not Path(args.epistemic_gate).is_absolute() else Path(args.epistemic_gate)
        agent.attach_epistemic_gate(gate_p)
    if args.use_raw_text:
        agent.metacog.epistemic_gate_use_raw_text.fill_(True)
    agent.metacog.set_eval_frozen(True)
    tau_arg = None if args.tau < 0 else float(args.tau)
    agent.attach_atomic_matcher(ROOT / args.matcher, min_confidence=tau_arg)
    agent.attach_morph_paradigms(ROOT / "runs/morph/morph_paradigms.json")

    if args.oracle:
        f_cache = json.loads(FAITHFUL_CACHE_PATH.read_text(encoding="utf-8"))["cases"]
        ext = _PureOracleExtractor(f_cache)
        agent.reading_extractor = ext  # type: ignore[assignment]
        r_dev = _run_meta_domains(agent, ext, dev_doc["domains"], "g38c_ora_dev")
        out: dict[str, Any] = {
            "mode": "faithful_oracle",
            "matcher": args.matcher,
            "tau": tau_arg,
            "dev": r_dev,
            "elapsed_s": round(time.time() - t0, 1),
        }
        out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[oracle] matcher={args.matcher} tau={tau_arg} dev={r_dev['primary']} ({r_dev['ja']}, {r_dev['en']}) by_item={r_dev['by_item']} ({out['elapsed_s']}s)", flush=True)
        return

    if not args.extractor:
        ap.error("Provide --extractor or --oracle")
    ckpt_p = ROOT / args.extractor if not Path(args.extractor).is_absolute() else Path(args.extractor)
    agent.attach_reading_extractor(
        ckpt_p,
        resolve_contradiction_beam=bool(args.beam_contradiction),
        constrain_subject_span=(True if args.constrain_subject_span else None),
    )
    ext = agent.reading_extractor

    r_sw_tr = _run_meta_domains(agent, ext, sw_tr, "g38c_swtr")
    r_sw_val = _run_meta_domains(agent, ext, sw_val, "g38c_swval")
    r_dev = _run_meta_domains(agent, ext, dev_doc["domains"], "g38c_dev")
    r_cma = eval_cma_detailed(agent)
    sw_tot_ok = r_sw_tr["ok"] + r_sw_val["ok"]
    sw_tot_n = r_sw_tr["n"] + r_sw_val["n"]
    sw_tr_clean = _clean_sw_counts(sw_tr, r_sw_tr["misses"])
    sw_val_clean = _clean_sw_counts(sw_val, r_sw_val["misses"])
    sw_tot_clean_ok = sw_tr_clean["ok"] + sw_val_clean["ok"]
    sw_tot_clean_n = sw_tr_clean["n"] + sw_val_clean["n"]

    out = {
        "extractor": args.extractor,
        "use_roster": bool(getattr(ext, "use_roster", False)),
        "beam_contradiction": bool(getattr(ext, "resolve_contradiction_beam", False)),
        "constrain_subject_span": bool(getattr(ext, "constrain_subject_span", False)),
        "beam_contradiction_triggers": int(getattr(ext, "beam_contradiction_triggers", 0)),
        "beam_contradiction_resolved": int(getattr(ext, "beam_contradiction_resolved", 0)),
        "matcher": args.matcher,
        "tau": float(getattr(agent.core.knowledge.atomic_matcher, "min_confidence", 0.0) or 0.0),
        "small_world_train": r_sw_tr,
        "small_world_val": r_sw_val,
        "small_world_total": {"ok": sw_tot_ok, "n": sw_tot_n, "rate": round(sw_tot_ok / max(1, sw_tot_n), 4)},
        "small_world_no_name_overlap": {
            "excluded_domains": sorted(SW_OVERLAP_DOMAINS),
            "sw_train_clean": sw_tr_clean,
            "sw_val_clean": sw_val_clean,
            "sw_total_clean": {
                "ok": sw_tot_clean_ok,
                "n": sw_tot_clean_n,
                "rate": round(sw_tot_clean_ok / max(1, sw_tot_clean_n), 4),
            },
        },
        "dev": r_dev,
        "cma": r_cma,
        "elapsed_s": round(time.time() - t0, 1),
    }

    if args.ref_json:
        ref_p = ROOT / args.ref_json if not Path(args.ref_json).is_absolute() else Path(args.ref_json)
        ref = json.loads(ref_p.read_text(encoding="utf-8"))
        diffs: dict[str, Any] = {}
        cur_tr_all, cur_tr_ja, cur_tr_en = _pass_keys_by_lang(sw_tr, r_sw_tr["misses"])
        cur_va_all, cur_va_ja, cur_va_en = _pass_keys_by_lang(sw_val, r_sw_val["misses"])
        if "small_world_train" in ref:
            ref_tr_all, _, _ = _pass_keys_by_lang(sw_tr, ref["small_world_train"]["misses"])
            diffs["sw_train"] = _paired_diff(cur_tr_all, ref_tr_all)
        if "small_world_val" in ref:
            ref_va_all, _, _ = _pass_keys_by_lang(sw_val, ref["small_world_val"]["misses"])
            diffs["sw_val"] = _paired_diff(cur_va_all, ref_va_all)
        if "small_world_train" in ref and "small_world_val" in ref:
            ref_tr_all, ref_tr_ja, ref_tr_en = _pass_keys_by_lang(sw_tr, ref["small_world_train"]["misses"])
            ref_va_all, ref_va_ja, ref_va_en = _pass_keys_by_lang(sw_val, ref["small_world_val"]["misses"])
            diffs["sw_total"] = _paired_diff(cur_tr_all | cur_va_all, ref_tr_all | ref_va_all)
            diffs["sw_total_ja_delta"] = len(cur_tr_ja | cur_va_ja) - len(ref_tr_ja | ref_va_ja)
            diffs["sw_total_en_delta"] = len(cur_tr_en | cur_va_en) - len(ref_tr_en | ref_va_en)
        if "dev" in ref:
            diffs["dev"] = _paired_diff(
                _pass_keys(dev_doc["domains"], r_dev["misses"]),
                _pass_keys(dev_doc["domains"], ref["dev"]["misses"]),
            )
        if "cma" in ref and "passed_ids" in ref["cma"]:
            diffs["cma"] = _paired_diff(set(r_cma["passed_ids"]), set(ref["cma"]["passed_ids"]))
        out["paired_vs_ref"] = diffs

    out_p = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[38c] ext={args.extractor} roster={out['use_roster']} beam={out['beam_contradiction']}(trig={out['beam_contradiction_triggers']}/res={out['beam_contradiction_resolved']}) matcher={args.matcher} tau={out['tau']} ({out['elapsed_s']}s)\n"
        f"  sw_train : {r_sw_tr['primary']} (non_sub={r_sw_tr['non_aq_subtype']['ok']}/{r_sw_tr['non_aq_subtype']['n']}, sub={r_sw_tr['aq_subtype']['ok']}/{r_sw_tr['aq_subtype']['n']}) JA {r_sw_tr['ja']} EN {r_sw_tr['en']} | clean={sw_tr_clean['ok']}/{sw_tr_clean['n']}\n"
        f"  sw_val   : {r_sw_val['primary']} (non_sub={r_sw_val['non_aq_subtype']['ok']}/{r_sw_val['non_aq_subtype']['n']}, sub={r_sw_val['aq_subtype']['ok']}/{r_sw_val['aq_subtype']['n']}) JA {r_sw_val['ja']} EN {r_sw_val['en']} | clean={sw_val_clean['ok']}/{sw_val_clean['n']}\n"
        f"  sw_total : {sw_tot_ok}/{sw_tot_n} | sw_total_clean={sw_tot_clean_ok}/{sw_tot_clean_n}\n"
        f"  dev      : {r_dev['primary']} JA {r_dev['ja']} EN {r_dev['en']} by_item={r_dev['by_item']}\n"
        f"  cma      : {r_cma['overall']} wrong_pol={r_cma['wrong_polarity']} ans_mna={r_cma['answers_on_mna']} negdet={r_cma['negdet']} by_item={r_cma['by_item']}",
        flush=True,
    )
    if "paired_vs_ref" in out:
        print(f"  paired   : {out['paired_vs_ref']}", flush=True)


if __name__ == "__main__":
    main()
