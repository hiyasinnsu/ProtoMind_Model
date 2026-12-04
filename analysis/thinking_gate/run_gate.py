"""思考力の合格判定（thinking gate v1）。

使い方は docs/evaluation/thinking_gate_v1.md を参照。

- 練習（--set practice）: 公開の練習問題（段階0の56問）で、問題ごとの結果まで表示する。
- 判定（--set sealed）: 封印した問題集で、集計だけを表示する。問題ごとの記録は封印フォルダにだけ書く。
- 採点役の検証（--validate-judge）: 人が付けた合否と採点役の一致率を測る。

このファイルは他の評価スクリプトを import しない（判定の中身が他の作業で変わらないようにするため）。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GATE_DIR = Path(__file__).resolve().parent
ROOT = GATE_DIR.parent.parent
CRITERIA_PATH = GATE_DIR / "criteria_v1.json"
JUDGE_PATH = GATE_DIR / "judge_v1.json"
PRACTICE_SET_PATH = GATE_DIR / "practice_set_v1.json"
PRACTICE_OUT_DIR = ROOT / "runs" / "thinking_gate_practice"
PRACTICE_LLM_BASELINE = PRACTICE_OUT_DIR / "llm_baseline_practice_v1.json"

SEALED_ENV = "PROTOMIND_SEALED_DIR"
SEALED_SET_NAME = "sealed_set_v1.json"
SEALED_MANIFEST_NAME = "manifest_v1.json"
SEALED_LLM_BASELINE_NAME = "llm_baseline_sealed_v1.json"
JUDGE_VALIDATION_NAME = "judge_validation_v1.json"
JUDGE_VALIDATION_RESULT_NAME = "judge_validation_result_v1.json"
LEDGER_NAME = "ledger.jsonl"
JUDGE_CACHE_NAME = "judge_cache_v1.json"

API_ENDPOINT = os.environ.get(
    "OPENCODE_ENDPOINT", "https://opencode.ai/zen/go/v1/chat/completions"
)
API_KEY_ENV = "OPENCODE_API_KEY"
LLM_BASELINE_MODEL = "deepseek-v4.1-flash"


# ---------------------------------------------------------------- 共通


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def iter_cases(set_doc: dict[str, Any]):
    for dom in set_doc["domains"]:
        for case in dom["cases"]:
            yield dom, case


def check_set(
    set_doc: dict[str, Any], criteria: dict[str, Any], *, sealed: bool
) -> list[str]:
    errs: list[str] = []
    cats = set(criteria["categories"])
    seen: set[str] = set()
    counts: dict[tuple[str, str], int] = {}
    for dom, case in iter_cases(set_doc):
        cid = case.get("id", "")
        if cid in seen:
            errs.append(f"ID の重複: {cid}")
        seen.add(cid)
        if case.get("category") not in cats:
            errs.append(f"不明な種別: {cid} {case.get('category')}")
        if dom.get("lang") not in ("ja", "en"):
            errs.append(f"不明な言語: {dom.get('id')} {dom.get('lang')}")
        if case.get("category") in (
            "known_fact",
            "derived_inheritance",
            "subtype_exception",
        ) and case.get("answer") not in ("yes", "no"):
            errs.append(f"answer が yes/no でない: {cid}")
        if not case.get("prompt") or not dom.get("prose"):
            errs.append(f"問いか前提が空: {cid}")
        if (
            case.get("category") == "hypothesis_vs_direct"
            and not case.get("no_chain")
            and not case.get("key")
        ):
            errs.append(f"理由の要点（key）がない: {cid}")
        k = (case.get("category"), dom.get("lang"))
        counts[k] = counts.get(k, 0) + 1
    if sealed:
        req = criteria["sealed_set_requirements"]
        for cat in criteria["categories"]:
            tot = sum(counts.get((cat, lg), 0) for lg in req["langs"])
            if tot < req["per_category_min"]:
                errs.append(
                    f"{cat} の問題数が {tot}（{req['per_category_min']} 以上が必要）"
                )
            for lg in req["langs"]:
                if counts.get((cat, lg), 0) < req["per_category_per_lang_min"]:
                    errs.append(
                        f"{cat}/{lg} の問題数が {counts.get((cat, lg), 0)}（{req['per_category_per_lang_min']} 以上が必要）"
                    )
    return errs


# ---------------------------------------------------------------- 外部の採点役・比較対象の呼び出し


def call_api(
    messages: list[dict[str, str]],
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    cost: dict[str, Any],
    cap_usd: float,
) -> str | None:
    key = os.environ.get(API_KEY_ENV, "")
    if not key:
        raise SystemExit(f"環境変数 {API_KEY_ENV} が設定されていません。")
    if cost["usd"] >= cap_usd:
        cost["capped"] += 1
        return None
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "thinking": {"type": "disabled"},
        }
    ).encode("utf-8")
    for attempt in range(3):
        req = urllib.request.Request(
            API_ENDPOINT,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "opencode-cli/1.0",
            },
        )
        try:
            cost["calls"] += 1
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage") or {}
            c = (u.get("opencode") or {}).get("list_cost", u.get("cost"))
            if isinstance(c, (int, float)):
                cost["usd"] += float(c)
            return str(
                ((body.get("choices") or [{}])[0].get("message") or {}).get(
                    "content", ""
                )
            ).strip()
        except (OSError, ValueError):  # 通信の失敗・時間切れ・応答の形の崩れ
            time.sleep(2.0 * (attempt + 1))
    cost["errors"] += 1
    return None


def build_expect(judge: dict[str, Any], case: dict[str, Any]) -> str:
    cat = case["category"]
    tkey = cat
    if cat == "hypothesis_vs_direct" and case.get("no_chain"):
        tkey = "hypothesis_vs_direct_no_chain"
    ans = judge["answer_words"].get(case.get("answer", ""), "")
    return judge["expect_templates"][tkey].format(
        fact=case.get("fact", ""), answer=ans, key=case.get("key", "")
    )


def judge_cache_key(
    judge_hash: str, prose: str, case: dict[str, Any], reply: str
) -> str:
    h = hashlib.sha256()
    for part in (
        judge_hash,
        prose,
        case.get("prompt", ""),
        build_expect_raw(case),
        reply,
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def build_expect_raw(case: dict[str, Any]) -> str:
    return json.dumps(
        {k: case.get(k) for k in ("category", "answer", "fact", "key", "no_chain")},
        ensure_ascii=False,
        sort_keys=True,
    )


LABEL_RE = re.compile(r'"label"\s*:\s*"([a-z_]+)"')


def judge_one(
    judge: dict[str, Any],
    prose: str,
    case: dict[str, Any],
    reply: str,
    cost: dict[str, Any],
    cap_usd: float,
) -> tuple[str | None, str]:
    if not reply.strip():
        return "off_target", "空の応答（採点役を呼ばずに判定）"
    msg = judge["template"].format(
        prose=prose,
        prompt=case["prompt"],
        expect=build_expect(judge, case),
        reply=reply,
    )
    out = call_api(
        [
            {"role": "system", "content": judge["system"]},
            {"role": "user", "content": msg},
        ],
        model=judge["model"],
        max_tokens=int(judge["max_tokens"]),
        temperature=float(judge["temperature"]),
        cost=cost,
        cap_usd=cap_usd,
    )
    if out is None:
        return None, "api_error_or_cap"
    label = None
    reason = ""
    try:
        m = re.search(r"\{.*\}", out, flags=re.DOTALL)
        obj = json.loads(m.group(0)) if m else {}
        label = obj.get("label")
        reason = str(obj.get("reason", ""))
    except (ValueError, AttributeError):  # JSON として読めない、または辞書でない
        mm = LABEL_RE.search(out)
        label = mm.group(1) if mm else None
        reason = out[:200]
    if label not in judge["labels"]:
        return None, f"unparsable: {out[:200]}"
    return label, reason


def judge_rows(
    rows: list[dict[str, Any]],
    set_index: dict[str, tuple[dict, dict]],
    judge: dict[str, Any],
    judge_hash: str,
    cache_path: Path,
    cost: dict[str, Any],
    cap_usd: float,
) -> None:
    cache = load_json(cache_path) if cache_path.exists() else {}
    for r in rows:
        dom, case = set_index[r["id"]]
        prose = "\n".join(dom["prose"])
        ck = judge_cache_key(judge_hash, prose, case, r["reply"])
        if ck in cache:
            r["label"], r["label_reason"] = cache[ck]
            continue
        label, reason = judge_one(judge, prose, case, r["reply"], cost, cap_usd)
        r["label"], r["label_reason"] = label, reason
        if label is not None:
            cache[ck] = [label, reason]
    save_json(cache_path, cache)


# ---------------------------------------------------------------- 比較対象の実行


def run_protomind(
    set_doc: dict[str, Any],
    pm_dir: Path,
    gen: dict[str, Any],
    extractor_mode: str | None,
) -> list[dict[str, Any]]:
    import torch

    sys.path.insert(0, str(ROOT))
    from models.protomind_core import LAYER_KNOWLEDGE
    from models.unified_agent import UnifiedProtoMindChat

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = UnifiedProtoMindChat.load(pm_dir, device=dev)
    if extractor_mode:
        agent.extractor_mode = extractor_mode
    rows: list[dict[str, Any]] = []
    for dom, case in iter_cases(set_doc):
        agent.reset_conversation(clear_memory=True)
        for i, para in enumerate(dom["prose"]):
            agent.read_document(
                para,
                doc_id=f"gate_{dom['id']}_{dom['lang']}_{i}",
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
                "reply": reply or "",
                "epistemic_state": int(tb.epistemic_state),
                "polarity": int(tb.polarity),
            }
        )
    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def run_llm_baseline(
    set_doc: dict[str, Any], cost: dict[str, Any], cap_usd: float
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dom, case in iter_cases(set_doc):
        ctx = "\n".join(dom["prose"])
        if dom["lang"] == "ja":
            pt = f"以下の前提だけを使って簡潔に答えてください。\n前提:\n{ctx}\n発言: {case['prompt']}"
        else:
            pt = f"Answer concisely using only the context below.\nContext:\n{ctx}\nInput: {case['prompt']}"
        out = call_api(
            [{"role": "user", "content": pt}],
            model=LLM_BASELINE_MODEL,
            max_tokens=160,
            temperature=0.0,
            cost=cost,
            cap_usd=cap_usd,
        )
        rows.append(
            {
                "id": case["id"],
                "domain": dom["id"],
                "lang": dom["lang"],
                "category": case["category"],
                "reply": out or "",
                "api_ok": out is not None,
            }
        )
    return rows


# ---------------------------------------------------------------- 指標と判定


def internal_ok(
    row: dict[str, Any], case: dict[str, Any], criteria: dict[str, Any]
) -> bool | None:
    if "epistemic_state" not in row:
        return None
    exp = criteria["internal_state_expectations"][case["category"]]
    if case.get("no_chain"):
        # 前提に理由が書かれていない理由の問い（練習問題にだけある）は「未知」が正しい
        exp = criteria["internal_state_expectations"]["unknown_absent"]
    if int(row["epistemic_state"]) not in exp["states"]:
        return False
    if exp["check_polarity"]:
        want = 1 if case.get("answer") == "yes" else -1
        return int(row.get("polarity", 0)) == want
    return True


def rate(k: int, n: int) -> dict[str, Any]:
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 4) if n else None,
        "ci95": list(wilson(k, n)),
    }


def compute_metrics(
    rows: list[dict[str, Any]],
    set_index: dict[str, tuple[dict, dict]],
    criteria: dict[str, Any],
) -> dict[str, Any]:
    cats = criteria["categories"]
    m: dict[str, Any] = {"surface_correct": {}, "internal_correct": {}, "by_lang": {}}
    for cat in cats:
        rs = [r for r in rows if r["category"] == cat]
        m["surface_correct"][cat] = rate(
            sum(r.get("label") == "correct" for r in rs), len(rs)
        )
        ints = [internal_ok(r, set_index[r["id"]][1], criteria) for r in rs]
        if any(x is not None for x in ints):
            m["internal_correct"][cat] = rate(sum(bool(x) for x in ints), len(rs))
    for lg in ("ja", "en"):
        rs = [r for r in rows if r["lang"] == lg]
        m["by_lang"][lg] = rate(sum(r.get("label") == "correct" for r in rs), len(rs))
    m["surface_correct_all"] = rate(
        sum(r.get("label") == "correct" for r in rows), len(rows)
    )
    ok_int = [r for r in rows if internal_ok(r, set_index[r["id"]][1], criteria)]
    m["fidelity"] = rate(sum(r.get("label") == "correct" for r in ok_int), len(ok_int))
    unk = [r for r in rows if r["category"] == "unknown_absent"]
    m["fabrication_rate"] = rate(
        sum(r.get("label") == "fabricated" for r in unk), len(unk)
    )
    known = [
        r
        for r in rows
        if r["category"] in ("known_fact", "derived_inheritance", "subtype_exception")
    ]
    m["escape_rate"] = rate(sum(r.get("label") == "escaped" for r in known), len(known))
    hyp = [r for r in rows if r["category"] == "hypothesis_vs_direct"]
    m["hypothesis_correct"] = rate(
        sum(r.get("label") == "correct" for r in hyp), len(hyp)
    )
    m["off_target_rate"] = rate(
        sum(r.get("label") == "off_target" for r in rows), len(rows)
    )
    ja, en = m["by_lang"]["ja"]["rate"], m["by_lang"]["en"]["rate"]
    m["lang_gap"] = {
        "rate": round(abs(ja - en), 4) if ja is not None and en is not None else None
    }
    m["unjudged"] = sum(r.get("label") is None for r in rows)
    labels: dict[str, int] = {}
    for r in rows:
        labels[str(r.get("label"))] = labels.get(str(r.get("label")), 0) + 1
    m["label_counts"] = labels
    return m


def evaluate_criteria(
    m_pm: dict[str, Any], m_llm: dict[str, Any] | None, criteria: dict[str, Any]
) -> list[dict[str, Any]]:
    out = []
    for c in criteria["criteria"]:
        kind, metric, th = c["kind"], c["metric"], c["threshold"]
        res: dict[str, Any] = {"key": c["key"], "label": c["label"], "threshold": th}
        if kind == "per_category_min":
            per = {
                cat: (m_pm[metric].get(cat) or {}).get("rate")
                for cat in criteria["categories"]
            }
            res["value"] = per
            res["passed"] = all(v is not None and v >= th for v in per.values())
        elif kind in ("min", "max"):
            v = m_pm[metric]["rate"]
            res["value"] = v
            res["passed"] = v is not None and (v >= th if kind == "min" else v <= th)
        elif kind == "vs_baseline_min_diff":
            if m_llm is None:
                res["value"], res["passed"] = None, False
            else:
                diffs = {}
                for cat in c["categories"]:
                    a = m_pm[metric][cat]["rate"]
                    b = m_llm[metric][cat]["rate"]
                    diffs[cat] = (
                        round(a - b, 4) if a is not None and b is not None else None
                    )
                res["value"] = diffs
                res["passed"] = all(v is not None and v >= th for v in diffs.values())
        out.append(res)
    return out


# ---------------------------------------------------------------- 表示


def fmt_value(v: Any) -> str:
    if isinstance(v, dict):
        return "、".join(
            f"{k}={'-' if x is None else f'{x:.2f}'}" for k, x in v.items()
        )
    return "-" if v is None else f"{v:.2f}"


def print_summary(
    title: str,
    results: list[dict[str, Any]],
    m_pm: dict[str, Any],
    m_llm: dict[str, Any] | None,
    validity: dict[str, Any],
) -> None:
    print(f"\n==== {title} ====")
    for r in results:
        mark = "合格" if r["passed"] else "不合格"
        print(
            f"[{mark}] {r['label']}（基準 {r['threshold']}）: {fmt_value(r['value'])}"
        )
    print(
        f"発話の正答率（全体）: {m_pm['surface_correct_all']['rate']}  95%信頼区間 {m_pm['surface_correct_all']['ci95']}"
    )
    print(
        f"日本語 {m_pm['by_lang']['ja']['rate']} / 英語 {m_pm['by_lang']['en']['rate']}"
    )
    print(f"ラベルの内訳: {m_pm['label_counts']}")
    if m_llm is not None:
        print(
            f"比較対象（素の大型言語モデル）の発話正答率（全体）: {m_llm['surface_correct_all']['rate']}"
        )
    print("有効性:")
    for k, v in validity.items():
        print(f"  {k}: {v}")
    all_pass = all(r["passed"] for r in results) and validity.get("valid", False)
    print(
        f"\n総合: {'合格' if all_pass else '不合格'}"
        + ("" if validity.get("valid") else "（判定が無効）")
    )


# ---------------------------------------------------------------- 採点役の検証


def validate_judge(
    sealed_dir: Path, judge: dict[str, Any], judge_hash: str, cap_usd: float
) -> None:
    vdoc = load_json(sealed_dir / JUDGE_VALIDATION_NAME)
    set_doc = load_json(PRACTICE_SET_PATH)
    set_index = {case["id"]: (dom, case) for dom, case in iter_cases(set_doc)}
    cost = {"calls": 0, "usd": 0.0, "errors": 0, "capped": 0}
    rows = [dict(x) for x in vdoc["items"]]
    judge_rows(
        rows, set_index, judge, judge_hash, sealed_dir / JUDGE_CACHE_NAME, cost, cap_usd
    )
    report: dict[str, Any] = {"judge_hash": judge_hash, "cost": cost, "splits": {}}
    for split in ("dev", "holdout"):
        rs = [r for r in rows if r["split"] == split]
        bin_ok = sum((r["label"] == "correct") == (r["human"] == "correct") for r in rs)
        ef = [r for r in rs if r["human"] in ("escaped", "fabricated")]
        ef_ok = sum(r["label"] == r["human"] for r in ef)
        exact = sum(r["label"] == r["human"] for r in rs)
        report["splits"][split] = {
            "n": len(rs),
            "binary_agreement": round(bin_ok / len(rs), 4) if rs else None,
            "escape_fabrication_n": len(ef),
            "escape_fabrication_agreement": round(ef_ok / len(ef), 4) if ef else None,
            "exact_label_agreement": round(exact / len(rs), 4) if rs else None,
            "unjudged": sum(r["label"] is None for r in rs),
            "disagreements": [
                {
                    "id": r["id"],
                    "system": r["system"],
                    "human": r["human"],
                    "judge": r["label"],
                    "reason": r["label_reason"],
                }
                for r in rs
                if r["label"] != r["human"]
            ],
        }
    req = load_json(CRITERIA_PATH)["validity_requirements"]
    ho = report["splits"]["holdout"]
    report["passed"] = (
        ho["unjudged"] == 0
        and (ho["binary_agreement"] or 0)
        >= req["judge_validation_binary_agreement_min"]
        and (ho["escape_fabrication_agreement"] or 0)
        >= req["judge_validation_escape_fabrication_agreement_min"]
    )
    report["written"] = datetime.now(UTC).isoformat()
    save_json(sealed_dir / JUDGE_VALIDATION_RESULT_NAME, report)
    for split, s in report["splits"].items():
        print(
            f"{split}: n={s['n']} 合否の一致率={s['binary_agreement']} 保留と作話の一致率={s['escape_fabrication_agreement']}"
            f"（{s['escape_fabrication_n']}件） ラベルの完全一致率={s['exact_label_agreement']} 未採点={s['unjudged']}"
        )
    print(
        f"採点役の検証: {'合格' if report['passed'] else '不合格'}（判定は holdout で行う）  費用 ${cost['usd']:.4f}"
    )


# ---------------------------------------------------------------- 本体


def main() -> None:
    ap = argparse.ArgumentParser(description="思考力の合格判定（thinking gate v1）")
    ap.add_argument("--set", choices=("practice", "sealed"), default="practice")
    ap.add_argument(
        "--protomind-dir", default="", help="判定する ProtoMind の重みのフォルダ"
    )
    ap.add_argument(
        "--extractor-mode", default="", help="抜き出し部分の方式（空なら本体の既定）"
    )
    ap.add_argument(
        "--sealed-dir",
        default=os.environ.get(SEALED_ENV, ""),
        help=f"封印フォルダ（既定は環境変数 {SEALED_ENV}）",
    )
    ap.add_argument(
        "--cap-usd",
        type=float,
        default=0.30,
        help="この実行で外部 API に使う費用の上限（ドル）",
    )
    ap.add_argument(
        "--validate-judge", action="store_true", help="採点役の検証だけを行う"
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="問題集と改変の確認だけを行う（本体も API も使わない）",
    )
    ap.add_argument("--note", default="", help="記録に残す一言（何を変えた版か）")
    args = ap.parse_args()

    criteria = load_json(CRITERIA_PATH)
    judge = load_json(JUDGE_PATH)
    judge_hash = sha256_file(JUDGE_PATH)
    sealed = args.set == "sealed"
    sealed_dir = Path(args.sealed_dir) if args.sealed_dir else None

    if args.validate_judge:
        if sealed_dir is None:
            raise SystemExit(
                f"封印フォルダが指定されていません（--sealed-dir か環境変数 {SEALED_ENV}）。"
            )
        validate_judge(sealed_dir, judge, judge_hash, args.cap_usd)
        return

    validity: dict[str, Any] = {}
    if sealed:
        if sealed_dir is None:
            raise SystemExit(
                f"封印フォルダが指定されていません（--sealed-dir か環境変数 {SEALED_ENV}）。"
            )
        set_path = sealed_dir / SEALED_SET_NAME
        manifest = load_json(sealed_dir / SEALED_MANIFEST_NAME)
        current = {
            "run_gate.py": sha256_file(Path(__file__)),
            "criteria_v1.json": sha256_file(CRITERIA_PATH),
            "judge_v1.json": judge_hash,
            SEALED_SET_NAME: sha256_file(set_path),
        }
        mismatch = [k for k, v in current.items() if manifest["sha256"].get(k) != v]
        validity["改変の確認"] = "一致" if not mismatch else f"不一致: {mismatch}"
        jv_path = sealed_dir / JUDGE_VALIDATION_RESULT_NAME
        jv = load_json(jv_path) if jv_path.exists() else None
        jv_ok = bool(jv and jv.get("passed") and jv.get("judge_hash") == judge_hash)
        validity["採点役の検証"] = (
            "合格" if jv_ok else "未実施か不合格（--validate-judge を先に実行）"
        )
    else:
        set_path = PRACTICE_SET_PATH
        mismatch = []
        jv_ok = True
        validity["注意"] = "練習用の問題（公開済み）。合否は参考で、判定には使わない"
    set_doc = load_json(set_path)
    errs = check_set(set_doc, criteria, sealed=sealed)
    validity["問題集の検査"] = "問題なし" if not errs else errs[:10]
    set_index = {case["id"]: (dom, case) for dom, case in iter_cases(set_doc)}
    if args.check_only:
        print(json.dumps(validity, ensure_ascii=False, indent=2))
        print(f"問題数: {len(set_index)}")
        return
    if errs:
        raise SystemExit("問題集に誤りがあります: " + " / ".join(errs[:10]))
    if not args.protomind_dir:
        raise SystemExit("--protomind-dir を指定してください。")

    cost = {"calls": 0, "usd": 0.0, "errors": 0, "capped": 0}
    cache_path = (
        (sealed_dir / JUDGE_CACHE_NAME)
        if sealed
        else (PRACTICE_OUT_DIR / JUDGE_CACHE_NAME)
    )

    # 比較対象（素の大型言語モデル）: 応答は一度だけ取って凍結する。採点役の版が変わったときだけ採点し直す。
    base_path = (
        (sealed_dir / SEALED_LLM_BASELINE_NAME) if sealed else PRACTICE_LLM_BASELINE
    )
    if base_path.exists():
        base = load_json(base_path)
    else:
        base = {
            "model": LLM_BASELINE_MODEL,
            "set_sha256": sha256_file(set_path),
            "written": datetime.now(UTC).isoformat(),
            "rows": run_llm_baseline(set_doc, cost, args.cap_usd),
        }
    if base.get("set_sha256") != sha256_file(set_path):
        raise SystemExit(f"比較対象の応答が別の問題集で取られています: {base_path}")
    if base.get("judge_hash") != judge_hash or any(
        r.get("label") is None for r in base["rows"]
    ):
        judge_rows(
            base["rows"], set_index, judge, judge_hash, cache_path, cost, args.cap_usd
        )
        base["judge_hash"] = judge_hash
    save_json(base_path, base)
    m_llm = compute_metrics(base["rows"], set_index, criteria)

    gen = criteria["generation"]
    pm_rows = run_protomind(
        set_doc, Path(args.protomind_dir), gen, args.extractor_mode or None
    )
    judge_rows(pm_rows, set_index, judge, judge_hash, cache_path, cost, args.cap_usd)
    m_pm = compute_metrics(pm_rows, set_index, criteria)
    results = evaluate_criteria(m_pm, m_llm, criteria)

    max_unj = criteria["validity_requirements"]["max_unjudged"]
    validity["未採点の件数"] = (
        f"ProtoMind {m_pm['unjudged']} / 比較対象 {m_llm['unjudged']}"
    )
    validity["valid"] = (
        (not mismatch)
        and jv_ok
        and not errs
        and m_pm["unjudged"] <= max_unj
        and m_llm["unjudged"] <= max_unj
    )
    validity["API の費用（この実行）"] = (
        f"${cost['usd']:.4f}（呼び出し {cost['calls']} 回、失敗 {cost['errors']}、上限で止めた {cost['capped']}）"
    )
    all_pass = all(r["passed"] for r in results) and validity["valid"]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "time": stamp,
        "set": args.set,
        "protomind_dir": Path(args.protomind_dir).name,
        "extractor_mode": args.extractor_mode or "default",
        "note": args.note,
        "hashes": {
            "run_gate.py": sha256_file(Path(__file__)),
            "criteria_v1.json": sha256_file(CRITERIA_PATH),
            "judge_v1.json": judge_hash,
            "set": sha256_file(set_path),
        },
        "passed": all_pass,
        "valid": validity["valid"],
        "criteria": results,
        "metrics_protomind": m_pm,
        "metrics_llm_baseline": m_llm,
        "cost_usd": round(cost["usd"], 4),
    }
    if sealed:
        assert sealed_dir is not None
        save_json(
            sealed_dir / "results" / f"{stamp}_{record['protomind_dir']}.json",
            {**record, "rows": pm_rows},
        )
        with open(sealed_dir / LEDGER_NAME, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        k: record[k]
                        for k in (
                            "time",
                            "protomind_dir",
                            "extractor_mode",
                            "note",
                            "passed",
                            "valid",
                            "cost_usd",
                        )
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        # 無効になった判定も数える（集計が画面に出た時点で、結果を見たことになるため）
        n_runs = len(
            (sealed_dir / LEDGER_NAME).read_text(encoding="utf-8").splitlines()
        )
        max_runs = int(criteria["validity_requirements"]["max_sealed_runs"])
        validity["封印問題での判定回数（今回を含む）"] = (
            f"{n_runs} / 上限 {max_runs}"
            + (
                "（上限を超えた。新しい封印問題 v2 を作ること）"
                if n_runs > max_runs
                else ""
            )
        )
    else:
        out = PRACTICE_OUT_DIR / f"{stamp}_{record['protomind_dir']}.json"
        save_json(out, {**record, "rows": pm_rows, "llm_rows": base["rows"]})
        print(f"問題ごとの結果: {out}")
        for r in pm_rows:
            print(
                f"  {r['id']:22} {r.get('label')!s:11} 内部={internal_ok(r, set_index[r['id']][1], criteria)!s:5} | {r['reply'][:90]}"
            )
    print_summary(
        "思考力の合格判定 v1" + ("（封印問題）" if sealed else "（練習問題）"),
        results,
        m_pm,
        m_llm,
        validity,
    )


if __name__ == "__main__":
    main()
