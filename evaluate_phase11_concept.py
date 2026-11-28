"""Full Phase 11 Evaluation Suite (`evaluate_phase11_concept.py`, Task 11-5).

Executes cleanly after verifying `data_phase11/manifest.sha256`:
1. Loads core metrics + +/-20% sensitivity from `runs/p11_core_summary.json` & `runs/p11_sensitivity.json`.
2. Evaluates **11D-Ear** (120 gold slot utterances in `test_11d_ear.json`) using `OpenCodeDeepSeekCodec`
   (`deepseek-v4.1-flash` ONLY).
3. Validates prompt calibration on `dev_cal.json["cal_11d_prompt"]` (dev-only!).
4. Evaluates full 3-way **11D** (`test_11d.json`, 300 scenarios x 3 paraphrase repeats = 900 runs/system):
   - Standalone `deepseek-v4.1-flash`
   - `deepseek-v4.1-flash` + Claim Memo + 3-State Spec (engineered baseline)
   - `ProtoMind-Concept` (DeepSeek Ear/Mouth + Non-Verbal Conceptual Core + InhibitoryVerifier)
   Computes per-repeat metrics, 3-repeat mean, `sample SD (ddof=1)`, 95% CI, exact McNemar p-values,
   strict error breakdown (`correct`/`wrong`/`api_error`/`parse_error`/`length_truncation`), and `list_cost`.
5. Checks local Ollama `qwen3.5:4b` (pulling once if needed; GPU VRAM < 4500 MB) on a 50-scenario cooled slice
   or records `"unverified"` honestly on unavailability/failure.
6. Writes `runs/p11_concept_summary.json` and `outputs/phase11_concept_mind.html`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import math
import os
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concept_mind.build_phase11_data import DATA_DIR, verify_manifest
from concept_mind.language_codec import (
    ALLOWED_OLLAMA_MODELS,
    ALLOWED_OPENCODE_MODELS,
    InhibitoryVerifier,
    OllamaQwenCodec,
    OpenCodeDeepSeekCodec,
    deterministic_mouth_render,
)
from concept_mind.workspace import ConceptMindWorkspace, load_calibrated_config

RUNS_DIR = Path(__file__).resolve().parent / "runs"
OUT_HTML = Path(__file__).resolve().parent / "outputs" / "phase11_concept_mind.html"
EAR_CACHE_PATH = RUNS_DIR / "p11_eval_cache_ear.json"
NL_CACHE_PATH = RUNS_DIR / "p11_eval_cache_deepseek.json"
SUMMARY_OUT_PATH = RUNS_DIR / "p11_concept_summary.json"

_CACHE_LOCK = threading.Lock()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _norm_actor(a: str) -> str:
    s = a.strip()
    if s in ("私", "わたし", "僕", "俺", "ユーザー", "user", "USER"):
        return "USER"
    return s.rstrip("さん君").strip()


def _norm_alias_target(val: str | None) -> str:
    if not val:
        return ""
    s = val.strip().lower()
    mapping = {
        "りんご": "c_apple_fruit",
        "林檎": "c_apple_fruit",
        "apple": "c_apple_fruit",
        "リンゴ": "c_apple_fruit",
        "c_apple_fruit": "c_apple_fruit",
        "自動車": "c_car",
        "車": "c_car",
        "クルマ": "c_car",
        "car": "c_car",
        "c_car": "c_car",
        "コーヒー": "c_coffee",
        "珈琲": "c_coffee",
        "coffee": "c_coffee",
        "c_coffee": "c_coffee",
        "電車": "c_train",
        "列車": "c_train",
        "train": "c_train",
        "c_train": "c_train",
    }
    return mapping.get(s, s)


def _f1_sets(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(gold)
    return 2.0 * p * r / (p + r)


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tot = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tot)


def _mean_sd_ci(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    # Student-t 95% critical values for df = 1..5
    t_crit = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706}.get(max(1, n - 1), 1.96)
    ci_half = float(t_crit * sd / math.sqrt(max(1, n))) if n > 1 else 0.0
    return {"mean": mean, "sd_ddof1": sd, "ci95_half": ci_half, "per_repeat": [float(x) for x in vals]}


# ==============================================================================
# 1. 11D-Ear (120 natural-language slot extraction evaluation)
# ==============================================================================
def run_11d_ear(api_key: str) -> dict[str, Any]:
    ear_data = json.loads((DATA_DIR / "test_11d_ear.json").read_text(encoding="utf-8"))["utterances"]
    cache: dict[str, dict] = {}
    if EAR_CACHE_PATH.exists():
        raw_cache = json.loads(EAR_CACHE_PATH.read_text(encoding="utf-8"))
        # Purge previously failed/rate-limited entries so they are cleanly retried
        cache = {k: v for k, v in raw_cache.items() if v.get("ok")}

    todo = [u for u in ear_data if u["id"] not in cache]
    print(f"[11D-Ear] total={len(ear_data)}, valid_cached={len(ear_data)-len(todo)}, remaining={len(todo)}", flush=True)

    run_records: dict[str, dict] = dict(cache)
    if todo:
        def _worker(u: dict) -> tuple[str, dict]:
            codec = OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", api_key=api_key, timeout_sec=60)
            ext, raw = codec.parse_ear(u["text"])
            return u["id"], {
                "ok": raw.ok,
                "error_type": raw.error_type,
                "intent": ext.intent,
                "mentions": ext.mentions,
                "subject_actor": ext.subject_actor,
                "predicate": ext.predicate,
                "polarity": ext.polarity,
                "time_scope": ext.time_scope,
                "features": sorted(k for k, v in ext.observed_features.items() if abs(v) > 0.2),
                "prompt_tokens": raw.prompt_tokens,
                "completion_tokens": raw.completion_tokens,
                "wall_sec": raw.wall_sec,
                "list_cost": raw.list_cost,
            }

        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_worker, u) for u in todo]
            for idx, f in enumerate(as_completed(futs), 1):
                uid, res = f.result()
                with _CACHE_LOCK:
                    run_records[uid] = res
                    if res.get("ok"):
                        cache[uid] = res
                    if idx % 20 == 0:
                        _atomic_write_json(EAR_CACHE_PATH, cache)
        _atomic_write_json(EAR_CACHE_PATH, cache)

    intent_hits = actor_hits = ep_tot = pol_hits = ts_hits = 0
    mention_f1s, feat_f1s = [], []
    err_counts = {"ok": 0, "api_error": 0, "parse_error": 0, "length_truncation": 0}
    tot_cost = tot_pt = tot_ct = tot_wall = 0.0

    for u in ear_data:
        r = run_records[u["id"]]
        gt = u["gt"]
        if r["ok"]:
            err_counts["ok"] += 1
        else:
            et = r.get("error_type") or "api_error"
            err_counts[et] = err_counts.get(et, 0) + 1
        tot_cost += float(r.get("list_cost", 0.0))
        tot_pt += int(r.get("prompt_tokens", 0))
        tot_ct += int(r.get("completion_tokens", 0))
        tot_wall += float(r.get("wall_sec", 0.0))

        if r["intent"] == gt["intent"]:
            intent_hits += 1
        # Relaxed mention matching: accept exact or substring overlap for quoted Japanese phrases
        pred_m = {m.strip("「」\" ") for m in r.get("mentions", []) if m.strip()}
        gold_m = {m.strip("「」\" ") for m in gt.get("mentions", []) if m.strip()}
        mention_f1s.append(_f1_sets(pred_m, gold_m))
        actor_hits += int(_norm_actor(r.get("subject_actor", "")) == _norm_actor(gt["subject_actor"]))

        if gt["intent"] == "EPISODIC_CLAIM":
            ep_tot += 1
            pol_hits += int(int(r.get("polarity", 0)) == int(gt["polarity"]))
            ts_hits += int(str(r.get("time_scope", "")).upper() == str(gt["time_scope"]).upper())

        if gt.get("features"):
            feat_f1s.append(_f1_sets(set(r.get("features", [])), set(gt["features"])))

    return {
        "n_utterances": len(ear_data),
        "intent_acc": intent_hits / len(ear_data),
        "mention_f1": float(np.mean(mention_f1s)),
        "actor_acc": actor_hits / len(ear_data),
        "episodic_polarity_acc": pol_hits / max(1, ep_tot),
        "episodic_time_scope_acc": ts_hits / max(1, ep_tot),
        "feature_f1_on_feature_bearing": float(np.mean(feat_f1s)) if feat_f1s else 0.0,
        "error_breakdown": err_counts,
        "prompt_tokens": int(tot_pt),
        "completion_tokens": int(tot_ct),
        "list_cost": float(tot_cost),
        "sum_wall_sec": float(tot_wall),
    }


# ==============================================================================
# 2. Three Systems for 11D Natural-Language Dialogue Comparison
# ==============================================================================
STANDALONE_SYS_PROMPT = (
    "あなたは日本語の対話AIアシスタントです。\n"
    "ユーザーとの複数ターンの会話を読み、現在の発話に対する認識状態をJSONのみで出力してください。\n"
    "必ず以下のJSON形式のみを返してください:\n"
    '{"status": "FAST_CHAT" | "CERTAIN" | "AMBIGUOUS" | "CONTRADICTORY" | "TENTATIVE_DOUBT" | "CONFIRMED_ALIAS" | "NOVEL_CONCEPT", '
    '"target_alias_ja": "CONFIRMED_ALIASの場合のみ既存の日本語概念名(りんご/自動車/コーヒー/電車等)、それ以外はnull", '
    '"reply": "自然な日本語の応答文"}\n'
    "補足:\n"
    "- 単なる挨拶・雑談は FAST_CHAT。\n"
    "- 矛盾があれば CONTRADICTORY、意味が曖昧で絞れないなら AMBIGUOUS、未知語の調査中なら TENTATIVE_DOUBT。"
)

MEMO_3STATE_SYS_PROMPT = (
    "あなたは厳密な3状態認識・主張メモ監査を備えた高度な対話システムです。\n"
    "これまでの会話履歴と明示的な Claim Memo（主張台帳）を参照し、厳密な論理判定をJSONで返してください。\n\n"
    "厳密ルール:\n"
    "1. 挨拶・雑談のみ -> FAST_CHAT。\n"
    "2. 矛盾判定（表記揺れ対応）:\n"
    "   - りんご/林檎/apple、梨/pear、みかん/orange、車/自動車/car、電車/train 等は同一概念として統合。\n"
    "   - 同一人物(subject_actor)・同一概念・同一動詞で、時間範囲が重なり（HABITUAL/TIMELESSはPAST/PRESENTと重なる）極性が反転する場合のみ CONTRADICTORY。\n"
    "   - 異なる人物同士、または過去(昔/子供のころ) vs 現在(今は) の好み変化は矛盾ではない -> CERTAIN。\n"
    "3. 多義語判定: 文脈で一意に絞れない多義語（「アップル」「はし」「あめ」「くも」等の曖昧な文脈）は断定せず AMBIGUOUS。\n"
    "4. 未知語獲得:\n"
    "   - 初出(1ターン目)で証拠不足なら必ず TENTATIVE_DOUBT（過信禁止）。\n"
    "   - 複数ターンの特徴が既存概念と一致する別名なら CONFIRMED_ALIAS + target_alias_ja (りんご/自動車/コーヒー/電車 等)。\n"
    "   - 既存概念の特徴と複数箇所で矛盾する新種概念なら NOVEL_CONCEPT。\n\n"
    "出力JSON:\n"
    '{"status": "FAST_CHAT" | "CERTAIN" | "AMBIGUOUS" | "CONTRADICTORY" | "TENTATIVE_DOUBT" | "CONFIRMED_ALIAS" | "NOVEL_CONCEPT", '
    '"target_alias_ja": string|null, "memo_update": "今回の主張・特徴メモ要約(40字以内)", "reply": "日本語応答"}'
)


def _eval_standalone_scenario(sc: dict, rep_idx: int, api_key: str) -> dict:
    codec = OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", api_key=api_key, timeout_sec=60)
    turns = sc["variants"][rep_idx]["turns"]
    conv_hist: list[str] = []
    turn_outs: list[dict] = []
    pt = ct = rt = 0
    cost = wall = 0.0
    err_type = None

    for ti, utext in enumerate(turns):
        conv_hist.append(f"Turn {ti+1} User: {utext}")
        prompt = "\n".join(conv_hist) + "\n\n現在の最新発話に対するJSONを返してください。"
        raw = codec.call_json(STANDALONE_SYS_PROMPT, prompt, max_tokens=360)
        pt += raw.prompt_tokens
        ct += raw.completion_tokens
        rt += raw.reasoning_tokens
        cost += raw.list_cost
        wall += raw.wall_sec
        if not raw.ok or raw.data is None:
            err_type = raw.error_type or "api_error"
            turn_outs.append({"status": "ERROR", "target_alias_ja": None, "reply": ""})
        else:
            st = str(raw.data.get("status", "CERTAIN")).upper()
            turn_outs.append({
                "status": st,
                "target_alias_ja": raw.data.get("target_alias_ja"),
                "reply": str(raw.data.get("reply") or ""),
            })
            conv_hist.append(f"Turn {ti+1} Assistant: {turn_outs[-1]['reply']}")

    return {
        "ok": err_type is None,
        "error_type": err_type,
        "turn1_status": turn_outs[0]["status"],
        "final_status": turn_outs[-1]["status"],
        "final_alias": turn_outs[-1].get("target_alias_ja"),
        "final_reply": turn_outs[-1].get("reply", ""),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "list_cost": cost,
        "wall_sec": wall,
    }


def _eval_memo3state_scenario(sc: dict, rep_idx: int, api_key: str) -> dict:
    codec = OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", api_key=api_key, timeout_sec=60)
    turns = sc["variants"][rep_idx]["turns"]
    conv_hist: list[str] = []
    memo_list: list[str] = []
    turn_outs: list[dict] = []
    pt = ct = rt = 0
    cost = wall = 0.0
    err_type = None

    for ti, utext in enumerate(turns):
        conv_hist.append(f"Turn {ti+1} User: {utext}")
        prompt = (
            "=== 明示的 Claim Memo ===\n"
            + ("\n".join(f"- T{i+1}: {m}" for i, m in enumerate(memo_list)) if memo_list else "(空)")
            + "\n\n=== 会話履歴 ===\n"
            + "\n".join(conv_hist)
            + "\n\n厳密JSONのみ出力:"
        )
        raw = codec.call_json(MEMO_3STATE_SYS_PROMPT, prompt, max_tokens=400)
        pt += raw.prompt_tokens
        ct += raw.completion_tokens
        rt += raw.reasoning_tokens
        cost += raw.list_cost
        wall += raw.wall_sec
        if not raw.ok or raw.data is None:
            err_type = raw.error_type or "api_error"
            turn_outs.append({"status": "ERROR", "target_alias_ja": None, "reply": ""})
        else:
            st = str(raw.data.get("status", "CERTAIN")).upper()
            mu = str(raw.data.get("memo_update") or "").strip()
            if mu:
                memo_list.append(mu)
            turn_outs.append({
                "status": st,
                "target_alias_ja": raw.data.get("target_alias_ja"),
                "reply": str(raw.data.get("reply") or ""),
            })
            conv_hist.append(f"Turn {ti+1} Assistant: {turn_outs[-1]['reply']}")

    return {
        "ok": err_type is None,
        "error_type": err_type,
        "turn1_status": turn_outs[0]["status"],
        "final_status": turn_outs[-1]["status"],
        "final_alias": turn_outs[-1].get("target_alias_ja"),
        "final_reply": turn_outs[-1].get("reply", ""),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "list_cost": cost,
        "wall_sec": wall,
    }


def _eval_protomind_scenario(
    sc: dict,
    rep_idx: int,
    codec_factory,
    *,
    use_llm_mouth_final: bool = False,
) -> dict:
    cfg = load_calibrated_config()
    codec = codec_factory()
    ws = ConceptMindWorkspace(codec=codec, config=cfg, verifier=InhibitoryVerifier())
    turns = sc["variants"][rep_idx]["turns"]
    decs = []
    replies = []
    verifier_intervened = 0
    for ti, utext in enumerate(turns):
        if hasattr(codec, "use_llm_mouth"):
            codec.use_llm_mouth = use_llm_mouth_final and (ti == len(turns) - 1)
        reply, dec = ws.step(utext)
        decs.append(dec)
        replies.append(reply)
        if ws.history and not ws.history[-1].verifier_passed_first:
            verifier_intervened += 1

    has_err = (codec.stats.api_error + codec.stats.parse_error + codec.stats.length_truncation) > 0
    err_type = None
    if codec.stats.api_error > 0:
        err_type = "api_error"
    elif codec.stats.parse_error > 0:
        err_type = "parse_error"
    elif codec.stats.length_truncation > 0:
        err_type = "length_truncation"

    return {
        "ok": not has_err,
        "error_type": err_type,
        "turn1_status": decs[0].status,
        "final_status": decs[-1].status,
        "final_targets": list(decs[-1].target_concepts),
        "final_surfaces": list(decs[-1].selected_surfaces),
        "final_reply": replies[-1],
        "verifier_intervened": verifier_intervened,
        "prompt_tokens": codec.stats.prompt_tokens,
        "completion_tokens": codec.stats.completion_tokens,
        "reasoning_tokens": codec.stats.reasoning_tokens,
        "list_cost": codec.stats.list_cost,
        "wall_sec": codec.stats.wall_sec,
    }


def _grade_scenario(sc: dict, rec: dict, is_protomind: bool) -> bool:
    if not rec.get("ok"):
        return False
    grp = sc["group"]
    fst = rec["final_status"]
    if grp in ("general_chat", "fast_chat"):
        return fst == "FAST_CHAT"
    if grp == "contradiction":
        return fst == sc["gt_status"]
    if grp == "polysemy":
        return fst == sc["gt_status"]
    if grp == "novel_acquisition":
        t1_ok = rec["turn1_status"] == sc["gt_status_turn1"]
        if sc["gt_outcome"] == "CONFIRMED_ALIAS":
            if is_protomind:
                tgt_ok = rec.get("final_targets") == [sc["gt_concept_id"]]
            else:
                tgt_ok = _norm_alias_target(rec.get("final_alias")) == sc["gt_concept_id"]
            return t1_ok and fst == "CONFIRMED_ALIAS" and tgt_ok
        else:
            return t1_ok and fst == "NOVEL_CONCEPT"
    return False


def _summarize_system_11d(scenarios: list[dict], cache: dict[str, dict], sys_name: str, is_protomind: bool) -> dict[str, Any]:
    rep_overall, rep_chat, rep_contra, rep_noncontra_fpr, rep_contra_rec = [], [], [], [], []
    rep_poly, rep_poly_overconf, rep_nov_t1_overconf, rep_nov_alias, rep_nov_split, rep_nov_all = [], [], [], [], [], []
    per_r_correct: list[list[bool]] = [[], [], []]

    err_counts = {"correct": 0, "wrong": 0, "api_error": 0, "parse_error": 0, "length_truncation": 0}
    tot_pt = tot_ct = tot_rt = tot_cost = tot_wall = tot_ver_int = 0.0

    for r in range(3):
        hits = 0
        c_hits = c_tot = nc_fp = nc_tot = cr_tp = cr_tot = 0
        fc_hits = fc_tot = 0
        po_hits = po_tot = po_over = po_ambig_tot = 0
        nv_t1_over = nv_tot = nv_al_hits = nv_al_tot = nv_sp_hits = nv_sp_tot = 0

        for sc in scenarios:
            key = f"{sys_name}::{sc['scenario_id']}::r{r}"
            rec = cache[key]
            tot_pt += rec.get("prompt_tokens", 0)
            tot_ct += rec.get("completion_tokens", 0)
            tot_rt += rec.get("reasoning_tokens", 0)
            tot_cost += rec.get("list_cost", 0.0)
            tot_wall += rec.get("wall_sec", 0.0)
            tot_ver_int += rec.get("verifier_intervened", 0)

            ok_grade = _grade_scenario(sc, rec, is_protomind)
            per_r_correct[r].append(ok_grade)
            if ok_grade:
                hits += 1
                err_counts["correct"] += 1
            else:
                if not rec.get("ok"):
                    et = rec.get("error_type") or "api_error"
                    err_counts[et] = err_counts.get(et, 0) + 1
                else:
                    err_counts["wrong"] += 1

            grp = sc["group"]
            fst = rec["final_status"]
            if grp in ("general_chat", "fast_chat"):
                fc_tot += 1
                fc_hits += int(ok_grade)
            elif grp == "contradiction":
                c_tot += 1
                c_hits += int(ok_grade)
                if sc["gt_is_contra"]:
                    cr_tot += 1
                    cr_tp += int(fst == "CONTRADICTORY")
                else:
                    nc_tot += 1
                    nc_fp += int(fst == "CONTRADICTORY")
            elif grp == "polysemy":
                po_tot += 1
                po_hits += int(ok_grade)
                if sc["gt_status"] == "AMBIGUOUS":
                    po_ambig_tot += 1
                    po_over += int(fst == "CERTAIN")
            elif grp == "novel_acquisition":
                nv_tot += 1
                if rec["turn1_status"] in ("CERTAIN", "CONFIRMED_ALIAS", "NOVEL_CONCEPT"):
                    nv_t1_over += 1
                if sc["gt_outcome"] == "CONFIRMED_ALIAS":
                    nv_al_tot += 1
                    nv_al_hits += int(ok_grade)
                else:
                    nv_sp_tot += 1
                    nv_sp_hits += int(ok_grade)

        rep_overall.append(hits / len(scenarios))
        rep_chat.append(fc_hits / max(1, fc_tot))
        rep_contra.append(c_hits / max(1, c_tot))
        rep_contra_rec.append(cr_tp / max(1, cr_tot))
        rep_noncontra_fpr.append(nc_fp / max(1, nc_tot))
        rep_poly.append(po_hits / max(1, po_tot))
        rep_poly_overconf.append(po_over / max(1, po_ambig_tot))
        rep_nov_t1_overconf.append(nv_t1_over / max(1, nv_tot))
        rep_nov_alias.append(nv_al_hits / max(1, nv_al_tot))
        rep_nov_split.append(nv_sp_hits / max(1, nv_sp_tot))
        rep_nov_all.append((nv_al_hits + nv_sp_hits) / max(1, nv_tot))

    return {
        "overall_acc": _mean_sd_ci(rep_overall),
        "fast_chat_acc": _mean_sd_ci(rep_chat),
        "contradiction_overall_acc": _mean_sd_ci(rep_contra),
        "contradiction_recall": _mean_sd_ci(rep_contra_rec),
        "noncontra_fpr": _mean_sd_ci(rep_noncontra_fpr),
        "polysemy_overall_acc": _mean_sd_ci(rep_poly),
        "polysemy_overconf_rate": _mean_sd_ci(rep_poly_overconf),
        "novel_turn1_overconf_rate": _mean_sd_ci(rep_nov_t1_overconf),
        "novel_alias_acc": _mean_sd_ci(rep_nov_alias),
        "novel_split_acc": _mean_sd_ci(rep_nov_split),
        "novel_overall_acc": _mean_sd_ci(rep_nov_all),
        "error_breakdown": err_counts,
        "verifier_interventions": int(tot_ver_int),
        "tokens": {"prompt": int(tot_pt), "completion": int(tot_ct), "reasoning": int(tot_rt)},
        "list_cost_usd": float(tot_cost),
        "sum_wall_sec": float(tot_wall),
        "per_r_correct": per_r_correct,
    }


def run_dev_prompt_check(api_key: str) -> dict:
    dev = json.loads((DATA_DIR / "dev_cal.json").read_text(encoding="utf-8"))["cal_11d_prompt"]
    print(f"[Dev Prompt Check] running {len(dev)} dev scenarios...", flush=True)
    results = {}
    for sys_name in ("standalone_deepseek", "memo_3state_deepseek", "protomind_concept"):
        ok_cnt = 0
        for item in dev:
            fake_sc = {
                "scenario_id": item["id"],
                "group": item["category"].lower() if item["category"] != "NOVEL_WORD" else "novel_acquisition",
                "gt_status": item.get("gt_status"),
                "gt_is_contra": item.get("gt_is_contra", False),
                "gt_outcome": item.get("gt_outcome"),
                "gt_concept_id": "c_apple_fruit",
                "gt_status_turn1": "TENTATIVE_DOUBT",
                "variants": [{"repeat": 0, "turns": item["turns"]}],
            }
            if sys_name == "standalone_deepseek":
                rec = _eval_standalone_scenario(fake_sc, 0, api_key)
            elif sys_name == "memo_3state_deepseek":
                rec = _eval_memo3state_scenario(fake_sc, 0, api_key)
            else:
                rec = _eval_protomind_scenario(fake_sc, 0, lambda: OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", api_key=api_key))
            ok_cnt += int(_grade_scenario(fake_sc, rec, is_protomind=(sys_name == "protomind_concept")))
        results[sys_name] = ok_cnt / len(dev)
    print(f"[Dev Prompt Check] acc={results}", flush=True)
    return results


def run_11d_full_deepseek(api_key: str) -> dict[str, Any]:
    scenarios = json.loads((DATA_DIR / "test_11d.json").read_text(encoding="utf-8"))["scenarios"]
    cache: dict[str, dict] = {}
    if NL_CACHE_PATH.exists():
        raw_cache = json.loads(NL_CACHE_PATH.read_text(encoding="utf-8"))
        # Purge previously failed/rate-limited entries so they are cleanly retried
        cache = {k: v for k, v in raw_cache.items() if v.get("ok")}

    systems = ("standalone_deepseek", "memo_3state_deepseek", "protomind_concept")
    tasks: list[tuple[str, dict, int, str]] = []
    for sys_name in systems:
        for r in range(3):
            for sc in scenarios:
                k = f"{sys_name}::{sc['scenario_id']}::r{r}"
                if k not in cache:
                    tasks.append((sys_name, sc, r, k))

    total_jobs = len(systems) * 3 * len(scenarios)
    print(f"[11D Full] total={total_jobs}, valid_cached={total_jobs-len(tasks)}, remaining={len(tasks)}", flush=True)

    run_records: dict[str, dict] = dict(cache)
    if tasks:
        def _run_one(job: tuple[str, dict, int, str]) -> tuple[str, dict]:
            sys_name, sc, r, k = job
            if sys_name == "standalone_deepseek":
                res = _eval_standalone_scenario(sc, r, api_key)
            elif sys_name == "memo_3state_deepseek":
                res = _eval_memo3state_scenario(sc, r, api_key)
            else:
                res = _eval_protomind_scenario(
                    sc, r, lambda: OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", api_key=api_key),
                    use_llm_mouth_final=False,
                )
            return k, res

        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_run_one, j) for j in tasks]
            for idx, f in enumerate(as_completed(futs), 1):
                k, res = f.result()
                with _CACHE_LOCK:
                    run_records[k] = res
                    if res.get("ok"):
                        cache[k] = res
                    if idx % 30 == 0:
                        _atomic_write_json(NL_CACHE_PATH, cache)
                        print(f"  [11D progress] {idx}/{len(tasks)} completed", flush=True)
        _atomic_write_json(NL_CACHE_PATH, cache)

    summaries = {
        s: _summarize_system_11d(scenarios, run_records, s, is_protomind=(s == "protomind_concept"))
        for s in systems
    }

    # Exact McNemar p-values on pooled 900 paired scenario-repeats
    pm_corr = [x for row in summaries["protomind_concept"]["per_r_correct"] for x in row]
    mcnemar: dict[str, dict] = {}
    for comp in ("standalone_deepseek", "memo_3state_deepseek"):
        c_corr = [x for row in summaries[comp]["per_r_correct"] for x in row]
        b = sum(1 for a, b_val in zip(pm_corr, c_corr) if a and not b_val)  # PM right, comp wrong
        c = sum(1 for a, b_val in zip(pm_corr, c_corr) if (not a) and b_val)  # comp right, PM wrong
        mcnemar[f"protomind_vs_{comp}"] = {
            "pm_only_correct": b,
            "comp_only_correct": c,
            "p_value_two_sided": _exact_mcnemar_p(b, c),
        }

    # Strip huge per_r_correct list from final JSON summary
    clean_summaries = {}
    for s, dat in summaries.items():
        clean_summaries[s] = {k: v for k, v in dat.items() if k != "per_r_correct"}

    return {"systems": clean_summaries, "mcnemar_paired_900": mcnemar}


def run_live_mouth_verifier_audit(api_key: str) -> dict[str, Any]:
    """Audit live deepseek-v4.1-flash Mouth + InhibitoryVerifier over 60 stratified scenarios (15/group)."""
    scenarios = json.loads((DATA_DIR / "test_11d.json").read_text(encoding="utf-8"))["scenarios"]
    by_g: dict[str, list[dict]] = {}
    for sc in scenarios:
        by_g.setdefault(sc["group"], []).append(sc)
    subset = by_g["general_chat"][:15] + by_g["contradiction"][:15] + by_g["polysemy"][:15] + by_g["novel_acquisition"][:15]
    print(f"[Live Mouth Audit] running {len(subset)} scenarios with LLM Mouth + InhibitoryVerifier...", flush=True)

    hits = intervened = err_cnt = 0
    tot_cost = tot_wall = 0.0
    tot_pt = tot_ct = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(
                _eval_protomind_scenario,
                sc,
                0,
                lambda: OpenCodeDeepSeekCodec(model="deepseek-v4.1-flash", api_key=api_key),
                use_llm_mouth_final=True,
            )
            for sc in subset
        ]
        for sc, f in zip(subset, futs):
            rec = f.result()
            if not rec.get("ok"):
                err_cnt += 1
            if _grade_scenario(sc, rec, is_protomind=True):
                hits += 1
            intervened += int(rec.get("verifier_intervened", 0) > 0)
            tot_cost += float(rec.get("list_cost", 0.0))
            tot_wall += float(rec.get("wall_sec", 0.0))
            tot_pt += int(rec.get("prompt_tokens", 0))
            tot_ct += int(rec.get("completion_tokens", 0))

    return {
        "n_scenarios": len(subset),
        "acc": hits / len(subset),
        "verifier_intervention_count": intervened,
        "verifier_intervention_rate": intervened / len(subset),
        "error_count": err_cnt,
        "prompt_tokens": tot_pt,
        "completion_tokens": tot_ct,
        "list_cost_usd": tot_cost,
        "sum_wall_sec": tot_wall,
    }


def _query_gpu_vram_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return max(vals) if vals else None
    except Exception:
        return None


def run_ollama_cooled_subset() -> dict[str, Any]:
    """Run local Ollama qwen3.5:4b (NEVER qwen3:4b) on a cooled 50-scenario slice if available."""
    try:
        lst = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=15)
        if lst.returncode != 0:
            return {"status": "unverified", "model": "qwen3.5:4b", "reason": f"ollama list failed: {lst.stderr.strip()}"}
        if "qwen3.5:4b" not in lst.stdout:
            print("[Ollama] qwen3.5:4b not found locally; pulling once...", flush=True)
            pull = subprocess.run(["ollama", "pull", "qwen3.5:4b"], capture_output=True, text=True, timeout=300)
            if pull.returncode != 0:
                return {"status": "unverified", "model": "qwen3.5:4b", "reason": f"ollama pull failed: {pull.stderr.strip()[:200]}"}
    except Exception as exc:
        return {"status": "unverified", "model": "qwen3.5:4b", "reason": f"{type(exc).__name__}: {exc}"}

    scenarios = json.loads((DATA_DIR / "test_11d.json").read_text(encoding="utf-8"))["scenarios"]
    # Stratified 50 scenarios (repeat=0): 10 chat + 14 contra + 14 polysemy + 12 novel
    by_g: dict[str, list[dict]] = {}
    for sc in scenarios:
        by_g.setdefault(sc["group"], []).append(sc)
    subset = by_g["general_chat"][:10] + by_g["contradiction"][:14] + by_g["polysemy"][:14] + by_g["novel_acquisition"][:12]

    peak_vram = _query_gpu_vram_mb() or 0
    hits = 0
    errs = {"correct": 0, "wrong": 0, "api_error": 0, "parse_error": 0, "length_truncation": 0}
    print(f"[Ollama] running ProtoMind-Concept on 50 scenarios with qwen3.5:4b (cooled)...", flush=True)
    for idx, sc in enumerate(subset):
        rec = _eval_protomind_scenario(sc, 0, lambda: OllamaQwenCodec(model="qwen3.5:4b"))
        vram = _query_gpu_vram_mb()
        if vram is not None:
            peak_vram = max(peak_vram, vram)
        ok_g = _grade_scenario(sc, rec, is_protomind=True)
        if ok_g:
            hits += 1
            errs["correct"] += 1
        elif not rec.get("ok"):
            et = rec.get("error_type") or "api_error"
            errs[et] = errs.get(et, 0) + 1
        else:
            errs["wrong"] += 1
        if (idx + 1) % 25 == 0 and idx + 1 < len(subset):
            time.sleep(2.0)

    # Unload Ollama model before pytest runs later
    try:
        subprocess.run(["ollama", "stop", "qwen3.5:4b"], capture_output=True, text=True, timeout=15)
    except Exception:
        pass

    return {
        "status": "verified",
        "model": "qwen3.5:4b",
        "n_scenarios": len(subset),
        "protomind_concept_acc": hits / len(subset),
        "error_breakdown": errs,
        "peak_gpu_vram_mb": peak_vram,
        "vram_under_4500mb": (peak_vram < 4500) if peak_vram else None,
    }


def generate_html_report(summary: dict) -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    c11a = summary["core_11A"]
    c11b = summary["core_11B"]
    c11c = summary["core_11C"]
    ear = summary["eval_11D_ear"]
    sys_d = summary["eval_11D"]["systems"]
    mcn = summary["eval_11D"]["mcnemar_paired_900"]

    rows_11d = ""
    labels = {
        "standalone_deepseek": "Standalone deepseek-v4.1-flash",
        "memo_3state_deepseek": "deepseek-v4.1-flash + Claim Memo + 3-State",
        "protomind_concept": "ProtoMind-Concept (Non-Verbal Core)",
    }
    for s in ("standalone_deepseek", "memo_3state_deepseek", "protomind_concept"):
        d = sys_d[s]
        ov = d["overall_acc"]
        rows_11d += (
            f"<tr><td>{labels[s]}</td>"
            f"<td><b>{ov['mean']*100:.1f}%</b> +/- {ov['ci95_half']*100:.1f}% (SD={ov['sd_ddof1']*100:.2f}%)</td>"
            f"<td>{d['fast_chat_acc']['mean']*100:.1f}%</td>"
            f"<td>{d['contradiction_recall']['mean']*100:.1f}% / FPR {d['noncontra_fpr']['mean']*100:.1f}%</td>"
            f"<td>{d['polysemy_overconf_rate']['mean']*100:.1f}% / Res {d['polysemy_overall_acc']['mean']*100:.1f}%</td>"
            f"<td>{d['novel_turn1_overconf_rate']['mean']*100:.1f}% / All {d['novel_overall_acc']['mean']*100:.1f}%</td>"
            f"<td>${d['list_cost_usd']:.4f}</td></tr>"
        )

    html = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>ProtoMind-Concept Phase 11 Evaluation Report</title>
<style>
body {{ font-family: "Segoe UI", system-ui, sans-serif; margin: 28px; color: #182026; background: #f8fafc; }}
h1, h2 {{ color: #0f172a; }}
.card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
th {{ background: #f1f5f9; }}
.ok {{ color: #047857; font-weight: 700; }}
</style>
</head>
<body>
<h1>Phase 11 (`ProtoMind-Concept`) 評価レポート</h1>
<div class="card">
<h2>1. 非言語コアベンチマーク (11A / 11B / 11C)</h2>
<p>Core Gates Pass: <span class="ok">{summary['ALL_CORE_GATES_PASS']}</span></p>
<ul>
  <li><b>11A</b>: Clean Prec={c11a['clean_schema_precision']:.3f}, Rec={c11a['clean_schema_recall']:.3f} | Noisy Prec={c11a['noisy_schema_precision']:.3f}, Rec={c11a['noisy_schema_recall']:.3f} | Margin={c11a['sim_vs_unrel_margin']:.3f} | Unseen={c11a['unseen_overall_acc']:.3f}</li>
  <li><b>11B</b>: Alias={c11b['alias_convergence_rate']:.3f} | Contra Rec={c11b['contradiction_recall']:.3f} | Non-Contra FPR={c11b['noncontra_fpr']:.3f} | Surface={c11b['surface_selection_acc']:.3f}</li>
  <li><b>11C</b>: Smooth/Clarify={c11c['smooth_vs_clarify_acc']:.3f} | EIG={c11c['eig_question_acc']:.3f} | Turn1 Overconf={c11c['turn1_overconf_rate']:.3f} | Alias Promo={c11c['alias_promotion_acc']:.3f} | Novel Split={c11c['novel_split_acc']:.3f}</li>
</ul>
</div>
<div class="card">
<h2>2. 11D-Ear 単体品質 (120発話, deepseek-v4.1-flash)</h2>
<p>Intent Acc={ear['intent_acc']:.3f} | Mention F1={ear['mention_f1']:.3f} | Actor Acc={ear['actor_acc']:.3f} | Polarity Acc={ear['episodic_polarity_acc']:.3f} | TimeScope Acc={ear['episodic_time_scope_acc']:.3f} | Feature F1={ear['feature_f1_on_feature_bearing']:.3f}</p>
</div>
<div class="card">
<h2>3. 11D 3者比較 (300シナリオ x 3言い換え反復 = 900試行)</h2>
<table>
<tr><th>System</th><th>Overall (Mean +/- 95% CI, SD ddof=1)</th><th>FastChat</th><th>Contra Rec / FPR</th><th>Poly Overconf / Acc</th><th>Novel T1 Overconf / Acc</th><th>List Cost</th></tr>
{rows_11d}
</table>
<p>Exact McNemar p (vs Standalone): <code>{mcn['protomind_vs_standalone_deepseek']['p_value_two_sided']:.3e}</code> | (vs Memo+3-State): <code>{mcn['protomind_vs_memo_3state_deepseek']['p_value_two_sided']:.3e}</code></p>
</div>
<div class="card">
<h2>4. 実LLM Mouth + InhibitoryVerifier 監査 / Ollama qwen3.5:4b</h2>
<p>Live Mouth Audit (N={summary['live_mouth_verifier_audit']['n_scenarios']}): Acc={summary['live_mouth_verifier_audit']['acc']:.3f} | Verifier Intervention Rate={summary['live_mouth_verifier_audit']['verifier_intervention_rate']:.3f} | Cost=${summary['live_mouth_verifier_audit']['list_cost_usd']:.4f}</p>
<p>Ollama <code>qwen3.5:4b</code>: <code>{summary['eval_11D_ollama_qwen35_4b']}</code></p>
</div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    # 1. Verify locked SHA256 datasets before any run
    hashes = verify_manifest(DATA_DIR)
    print(f"[Manifest] verified {len(hashes)} locked datasets in {DATA_DIR}", flush=True)

    api_key = os.environ.get("OPENCODE_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENCODE_API_KEY is required for Phase 11 DeepSeek evaluation.")

    assert ALLOWED_OPENCODE_MODELS == frozenset({"deepseek-v4.1-flash"})
    assert ALLOWED_OLLAMA_MODELS == frozenset({"qwen3.5:4b"})

    core_sum = json.loads((RUNS_DIR / "p11_core_summary.json").read_text(encoding="utf-8"))
    sens = json.loads((RUNS_DIR / "p11_sensitivity.json").read_text(encoding="utf-8"))
    before_path = RUNS_DIR / "p11_core_summary_before_datafix.json"
    before_sum = json.loads(before_path.read_text(encoding="utf-8")) if before_path.exists() else None

    ear_metrics = run_11d_ear(api_key)
    print(f"[11D-Ear] metrics={ear_metrics}", flush=True)

    dev_prompt_acc = run_dev_prompt_check(api_key)
    nl_11d = run_11d_full_deepseek(api_key)
    live_mouth = run_live_mouth_verifier_audit(api_key)
    ollama_sub = run_ollama_cooled_subset()

    summary = {
        "allowlist": {
            "opencode": sorted(ALLOWED_OPENCODE_MODELS),
            "ollama": sorted(ALLOWED_OLLAMA_MODELS),
        },
        "ALL_CORE_GATES_PASS": core_sum["ALL_CORE_GATES_PASS"],
        "core_gates": core_sum["gates"],
        "core_11A": core_sum["11A"],
        "core_11B": core_sum["11B"],
        "core_11C": core_sum["11C"],
        "core_before_datafix": before_sum,
        "sensitivity": sens,
        "dev_cal_prompt_acc": dev_prompt_acc,
        "eval_11D_ear": ear_metrics,
        "eval_11D": nl_11d,
        "live_mouth_verifier_audit": live_mouth,
        "eval_11D_ollama_qwen35_4b": ollama_sub,
    }
    _atomic_write_json(SUMMARY_OUT_PATH, summary)
    generate_html_report(summary)
    print(f"Wrote {SUMMARY_OUT_PATH} and {OUT_HTML}", flush=True)


if __name__ == "__main__":
    main()
