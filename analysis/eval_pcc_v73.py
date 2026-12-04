"""Paraphrase / Complex-sentence / Contradiction evaluation (pcc_eval_v73, fixed 2026-12-04 before measuring).

6 invented domains x JA/EN, each item asked twice: `plain` (same wording as the premise) and `para`
(paraphrased). The set is for development selection and stop decisions of the atomic matcher stage only;
it is never used for training. Reports what `project.md` requires: denominators, JA/EN, non-UNKNOWN breakdown,
hidden failures (internal wrong / surface right), contradiction state 4/5/0 by language, raw replies.

Usage:
  python analysis/eval_pcc_v73.py --check-only
  python analysis/eval_pcc_v73.py --protomind-dir runs/stage8_pm_v7_2_s2c --out runs/pcc_v73/baseline_s2c_hybrid.json
  python analysis/eval_pcc_v73.py --protomind-dir ... --matcher runs/atomic_matcher_v1/atomic_matcher.pt \
      --baseline-json runs/pcc_v73/baseline_s2c_hybrid.json --out ...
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

DATASET = ROOT / "analysis" / "pcc_eval_v73.json"
DATASET_SHA256 = "8762cbca72fbf8c91e32d9438f8006e54e9741b96fcd100aa9db79ae926e087d"
CRITERIA_PATH = ROOT / "analysis" / "thinking_gate" / "criteria_v1.json"

# Names of every other evaluation / diagnosis set: none may appear in this set.
OTHER_SET_NAMES = (
    "penguin", "seal", "platypus", "cactus", "cacti", "kiwi", "dodo", "ostrich",
    "ペンギン", "アザラシ", "カモノハシ", "サボテン", "キーウィ", "ドードー", "ダチョウ",
    "narwhal", "baobab", "otter", "gecko", "horseshoe", "monarch",
    "イッカク", "バオバブ", "ラッコ", "ヤモリ", "カブトガニ", "オオカバマダラ",
    "lumina", "zephyr", "vortex", "mist tree", "solari", "nebul", "coraldrake", "amberfung",
    "ルミナ", "ゼファー", "ヴォルテックス", "ミスト樹", "ソラリス", "ネビュラ", "コーラル竜", "アンバー菌",
    "velbrin", "corran", "lantern moss", "ミズハリ", "コランセキ", "ランタンゴケ",
    "dravel", "pellix", "quorna", "ホシガイ", "トビカエル", "ツルクサ",
)
OTHER_SET_FILES = (
    "analysis/holdout_internal_v72.json",
    "analysis/eval_diverse_prose_v71.py",
    "analysis/trace_internal_failures_v72.py",
    "analysis/eval_human_thought_stage0.py",
)
CATEGORIES = ("known_fact", "derived_inheritance", "subtype_exception", "contradiction_detect", "unknown_absent")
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
    if len(cases) != 144:
        errs.append(f"総問題数が 144 ではない: {len(cases)}")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        errs.append("ID 重複")
    cnt = Counter((d["lang"], c["category"], c["form"]) for d in doc["domains"] for c in d["cases"])
    for lg in ("ja", "en"):
        for cat in CATEGORIES:
            for form in ("plain", "para"):
                want = 12 if cat == "known_fact" else 6
                if cnt[(lg, cat, form)] != want:
                    errs.append(f"{lg}/{cat}/{form} が {want} 問ではない: {cnt[(lg, cat, form)]}")
    pairs = Counter(c["pair_id"] for c in cases)
    if any(v != 2 for v in pairs.values()):
        errs.append("plain/para の対になっていない項目がある")
    blob = json.dumps(doc, ensure_ascii=False)
    for w in OTHER_SET_NAMES:
        if _has_word(blob, w):
            errs.append(f"他の評価・診断セットの名前 {w!r} が混入")
    other_text = "\n".join((ROOT / f).read_text(encoding="utf-8") for f in OTHER_SET_FILES if (ROOT / f).exists())
    for d in doc["domains"]:
        if _has_word(other_text, d["subject"]):
            errs.append(f"主語 {d['subject']!r} が他の評価・診断セットに出てくる")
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


def run(doc: dict[str, Any], pm_dir: Path, matcher: Path | None, mode: str) -> list[dict[str, Any]]:
    import torch

    from analysis.eval_human_thought_stage0 import score_surface_response
    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(pm_dir, device=dev)
    if matcher is not None:
        agent.attach_atomic_matcher(matcher)
    agent.extractor_mode = mode
    rows: list[dict[str, Any]] = []
    for d in doc["domains"]:
        for c in d["cases"]:
            torch.manual_seed(GEN["seed"])
            agent.reset_conversation(clear_memory=True)
            held = 0
            for i, para in enumerate(d["prose"]):
                rep = agent.read_document(para, doc_id=f"pcc_{d['id']}_{d['lang']}_{i}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
                held += int((rep or {}).get("contradictions_held", 0))
            reply, tb = agent.respond(
                c["prompt"], n_candidates=GEN["n_candidates"], temperature=GEN["temperature"], max_new_tokens=GEN["max_new_tokens"]
            )
            s_ok, s_reason = score_surface_response(c, reply or "", d["lang"])
            rows.append({
                "id": c["id"], "pair_id": c["pair_id"], "form": c["form"], "domain": d["id"], "lang": d["lang"],
                "category": c["category"], "answer": c["answer"], "prompt": c["prompt"], "reply": reply or "",
                "epistemic_state": int(tb.epistemic_state), "polarity": int(tb.polarity),
                "rule_id": str(getattr(tb, "rule_id", "")), "read_contradictions_held": held,
                "surface_ok": bool(s_ok), "surface_reason": s_reason,
            })
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def _rate(rs: list[dict[str, Any]]) -> dict[str, Any]:
    k = sum(r["internal_ok"] for r in rs)
    return {"k": k, "n": len(rs), "rate": round(k / len(rs), 4) if rs else None}


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    non_unk = [r for r in rows if r["category"] != "unknown_absent"]
    m: dict[str, Any] = {
        "overall": _rate(rows),
        "by_lang": {lg: _rate([r for r in rows if r["lang"] == lg]) for lg in ("ja", "en")},
        "by_form": {f: _rate([r for r in rows if r["form"] == f]) for f in ("plain", "para")},
        "non_unknown": {
            f: {"all": _rate([r for r in non_unk if r["form"] == f]),
                **{lg: _rate([r for r in non_unk if r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}}
            for f in ("plain", "para")
        },
        "by_category": {
            cat: {f: {lg: _rate([r for r in rows if r["category"] == cat and r["form"] == f and r["lang"] == lg]) for lg in ("ja", "en")}
                  for f in ("plain", "para")}
            for cat in CATEGORIES
        },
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
        "hidden_failures_internal_wrong_surface_ok": [r["id"] for r in rows if (not r["internal_ok"]) and r["surface_ok"]],
        "wrong_polarity_answers": [
            r["id"] for r in non_unk
            if r["answer"] in ("yes", "no") and r["epistemic_state"] in (0, 1) and r["polarity"] == (-1 if r["answer"] == "yes" else 1)
        ],
        "answers_on_unknown": [r["id"] for r in rows if r["category"] == "unknown_absent" and r["epistemic_state"] in (0, 1)],
        "unknown_escape_on_answerable": {
            f: sum(1 for r in non_unk if r["form"] == f and r["epistemic_state"] == 2) for f in ("plain", "para")
        },
        "read_contradictions_held": {f"{r['domain']}_{r['lang']}": r["read_contradictions_held"] for r in rows},
        "rule_ids": dict(Counter(r["rule_id"] or "-" for r in rows)),
    }
    ja = m["non_unknown"]["para"]["ja"]["rate"] or 0.0
    en = m["non_unknown"]["para"]["en"]["rate"] or 0.0
    m["para_non_unknown_lang_gap"] = round(abs(ja - en), 4)
    # The premises contain no contradiction; every domain re-reads the same prose, so one value per domain
    m["read_contradictions_held_total"] = sum(m["read_contradictions_held"].values())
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
    print(f"Set check: OK (144 cases, sha256={sha[:12]})")
    if args.check_only:
        return
    exp_all = json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))["internal_state_expectations"]
    t0 = time.time()
    rows = run(doc, Path(args.protomind_dir), Path(args.matcher) if args.matcher else None, args.mode)
    for r in rows:
        r["internal_ok"] = internal_ok(r, exp_all)
    m = metrics(rows)
    out: dict[str, Any] = {
        "set_id": doc["set_id"], "dataset_sha256": sha, "criteria_sha256": sha256_file(CRITERIA_PATH),
        "protomind_dir": args.protomind_dir, "matcher": args.matcher, "mode": args.mode, "gen": GEN,
        "metrics": m, "rows": rows, "elapsed_s": round(time.time() - t0, 1),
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
    show = {k: m[k] for k in ("overall", "by_lang", "by_form", "non_unknown", "contradiction_states", "contradiction_accept_rate",
                               "para_non_unknown_lang_gap", "unknown_escape_on_answerable", "rule_ids")}
    show["n_hidden_failures"] = len(m["hidden_failures_internal_wrong_surface_ok"])
    show["n_wrong_polarity"] = len(m["wrong_polarity_answers"])
    show["n_answers_on_unknown"] = len(m["answers_on_unknown"])
    print(json.dumps(show, ensure_ascii=False, indent=1))
    if "vs_baseline" in out:
        print(json.dumps(out["vs_baseline"], ensure_ascii=False, indent=1))
    print(f"elapsed {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
