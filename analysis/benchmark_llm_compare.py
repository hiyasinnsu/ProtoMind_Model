"""Paired two-mode benchmark comparing local `ProtoMind` (seed 42, GTX 1660 SUPER) against
`opencode-go / deepseek-v4.1-flash`:
  - Mode A (`json_cot_nothink`): 88 episodes across 4 suites
      1. p5_comp_ood     (28 eps: 4 per category 2..8 from phase5/test_comp_ood.pt)
      2. p7_branch_ood   (15 eps: first 15 eps q=0 from phase7/branch_comp_ood.pt)
      3. p7_loop_extrap  (15 eps: first 15 eps q=0 from phase7/loop_extrap_ood.pt)
      4. p8_metacog_3st  (30 eps: first 10 each of certain/ambig/contra_ac_test.pt, q=0)
    with `thinking={"type": "disabled"}`, `response_format={"type": "json_object"}`,
    `max_tokens=2048`, `temperature=0.0` (structured JSON CoT in "analysis" & "rule").
  - Mode B (`native_thinking_8k`): 21-episode diagnostic slice (5 p5 + 5 p7_branch + 5 p7_loop +
    6 balanced p8 [2 certain, 2 ambig, 2 contra]) with native thinking enabled (`max_tokens=8192`).

Usage (from PROTO_MIND root, requires OPENCODE_API_KEY env var):
  python -X utf8 -u analysis/benchmark_llm_compare.py [--no-cache]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env_graph.concept_world import EDGE_TYPE_NAMES
from evaluate_phase5_session import _load_reasoner, _solve_cond_batched
from evaluate_phase7_algo import _discover_p6_macros, _load_pm, _load_wm
from models.active_inquiry import ActiveInquiryAgent
from models.algo_planner import AlgoPlannerNet, AlgorithmicReasoner
from models.graph_common import graph_exact_accuracy
from models.version_space import VersionSpaceEngine
from train import set_seed

OPENCODE_ENDPOINT = "https://opencode.ai/zen/go/v1/chat/completions"
OPENCODE_MODEL = "deepseek-v4.1-flash"
SEED = 42
CACHE_PATH = Path("runs/benchmark_llm_cache_s42.json")
OUT_PATH = Path("runs/benchmark_llm_deepseek_v41_flash.json")

WORLD_SPEC_BASE = """You are solving symbolic entity-relation graph transformation puzzles in ConceptGraph.

WORLD SPECIFICATION:
- A graph has N active nodes (4..10) indexed 0..N-1. Directed edges NEVER change during transitions; ONLY node attributes change simultaneously.
- Each node has 4 integer attributes in {0,1,2,3}: [KIND, STATE, ENERGY, TAG].
- Directed edge types between distinct nodes u -> v: TRIGGERS, FEEDS, INHIBITS, PAIRS.

ATOMIC NODE CONDITIONS (evaluated on node v, or relative to neighbors):
- all (always True)
- kind=k, state=s (attribute equals integer 0..3)
- in_edge=T (some active u!=v has edge u->v of type T)
- out_edge=T (some active w!=v has edge v->w of type T)
- has_active_parent (some u!=v has any edge u->v AND u's STATE == 1)
- high_degree (in_degree + out_degree >= 3, counting all edge types)
- isolated (in_degree + out_degree == 0)

ACTIONS (applied to nodes matching the condition; non-matching nodes stay unchanged):
- set_state(s): STATE := s
- set_tag(t): TAG := t
- inc_energy(d): ENERGY := (ENERGY + d) mod 4, d in {1,2}
- shift_kind(d): KIND := (KIND + d) mod 4, d in {1,2}
- copy_in_tag: if v has incoming edges, TAG := min(TAG of incoming neighbors u); else TAG := (TAG + 1) mod 4
- copy_out_state: if v has outgoing edges, STATE := max(STATE of outgoing neighbors w); else STATE := (STATE + 1) mod 4"""

SUITE_TASK_SPECS = {
    "p5_comp_ood": WORLD_SPEC_BASE
    + """

TASK (Compound Rule Induction):
- All support examples follow ONE deterministic compound rule: 1 or 2 literals combined with SINGLE, AND, OR, or XOR, with optional NOT and optional 1-hop propagation (literal checked on self, any incoming T neighbor, any outgoing T neighbor, any incoming neighbor, or any outgoing neighbor), paired with ONE action above.
- Note: a 1-hop propagated condition C holds for node v if at least one neighbor in that relation satisfies C.
- Infer the rule from the support examples and predict Query Output nodes (length EXACTLY N).""",
    "p7_branch_ood": WORLD_SPEC_BASE
    + """

TASK (Conditional Branch Program Induction: If-Else):
- All support examples follow ONE deterministic board-level branching program:
    IF Guard(InputBoard) THEN apply Rule_Then ELSE apply Rule_Else
- Guard checks an atomic condition over the WHOLE input graph using a quantifier:
    EXISTS(cond), FORALL(cond), COUNT_GE2(cond), or NOT_EXISTS(cond).
- Rule_Then and Rule_Else are each a single (atomic condition -> action) rule.
- Infer Guard, Rule_Then, and Rule_Else from the 8 support examples and predict Query Output nodes (length EXACTLY N).""",
    "p7_loop_extrap": WORLD_SPEC_BASE
    + """

TASK (Iterative While-Loop Induction & Length Extrapolation):
- All support examples follow ONE iterative while-loop applying a single atomic (condition -> action) body rule repeatedly until convergence (fixed point where the graph stops changing) or until a board quantifier condition becomes False (capped at 10 iterations).
- IMPORTANT: Query graphs may have MORE active nodes (up to 10) and require MORE loop iterations (e.g. 5..8 iterations) than the support examples (2..4 iterations). Simulate the induced loop step-by-step until stopping!""",
    "p8_metacog_3state": WORLD_SPEC_BASE
    + """

TASK (3-State Epistemic Metacognition + Rule Execution):
- Valid candidate rules come from single atomic rules or 1..2-literal compound (SINGLE/AND/OR/XOR, optional NOT) self-node rules with one action.
- Judge whether the hidden rule is uniquely identifiable from ALL support examples alone (regardless of whether Query 0 happens to coincide across candidates):
  - "CERTAIN": Only ONE unique valid rule in the rule space explains 100% of all support examples. Output both status and exact Query Output nodes.
  - "AMBIGUOUS": Two or more DISTINCT valid rules match 100% of all support examples (the rule itself is underdetermined by the supports, e.g., A vs AND(A,B) or OR vs XOR or correlated conditions). Output status "AMBIGUOUS" and a best-effort guess for "nodes".
  - "CONTRADICTORY": NO single valid rule in this rule space can simultaneously explain all support examples. Output status "CONTRADICTORY" and "nodes": null.""",
}


def build_system_prompt(suite_name: str, mode: str) -> str:
    base = SUITE_TASK_SPECS[suite_name]
    is_metacog = suite_name == "p8_metacog_3state"
    if mode == "json_cot_nothink":
        fields = (
            '{"analysis": [3 to 5 brief verification steps], "rule": "concise inferred rule", '
            '"status": "CERTAIN"|"AMBIGUOUS"|"CONTRADICTORY", "nodes": [[KIND,STATE,ENERGY,TAG], ...] | null}'
            if is_metacog
            else '{"analysis": [3 to 5 brief verification steps], "rule": "concise inferred rule", "nodes": [[KIND,STATE,ENERGY,TAG], ...]}'
        )
        return (
            base
            + f"\n\nOUTPUT FORMAT (strict):\nRespond with ONLY a single valid JSON object (no markdown outside JSON) matching:\n  {fields}\n"
            'Keep each string in "analysis" concise (< 25 words) and verify against every support example.'
        )
    # native_thinking_8k
    tail = (
        '{"status": "CERTAIN" | "AMBIGUOUS" | "CONTRADICTORY", "nodes": [[KIND, STATE, ENERGY, TAG], ...] | null}'
        if is_metacog
        else '{"nodes": [[KIND, STATE, ENERGY, TAG], ...]}'
    )
    return (
        base
        + f"\n\nThink concisely without exhaustive brute-force, and end your response with a single JSON object (inside ```json ... ```) matching:\n  {tail}"
    )


def serialize_graph(nodes: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> tuple[str, int]:
    """Serialize active nodes [KIND, STATE, ENERGY, TAG] and non-zero directed edges."""
    active = [i for i in range(int(mask.shape[0])) if bool(mask[i])]
    node_lines = [f"  {i}: {nodes[i].astype(int).tolist()}" for i in active]
    edge_parts = []
    for u in active:
        for v in active:
            if u != v and int(edges[u, v]) > 0:
                edge_parts.append(f"{u}->{v}({EDGE_TYPE_NAMES[int(edges[u, v])]})")
    edge_str = ", ".join(edge_parts) if edge_parts else "(none)"
    return "Nodes [KIND, STATE, ENERGY, TAG]:\n" + "\n".join(node_lines) + f"\nEdges: {edge_str}", len(active)


def format_episode_prompt(
    sx: np.ndarray,
    sy: np.ndarray,
    se: np.ndarray,
    sm: np.ndarray,
    qx: np.ndarray,
    qe: np.ndarray,
    qm: np.ndarray,
) -> tuple[str, int]:
    """Build text prompt for K supports + 1 query graph."""
    blocks = []
    k_sup = int(sx.shape[0])
    for k in range(k_sup):
        in_txt, _ = serialize_graph(sx[k], se[k], sm[k])
        out_txt, _ = serialize_graph(sy[k], se[k], sm[k])
        blocks.append(f"=== Support Example {k + 1} ===\n[Input]\n{in_txt}\n[Output Nodes]\n" + "\n".join(out_txt.splitlines()[1:-1]))
    q_txt, n_q = serialize_graph(qx, qe, qm)
    blocks.append(f"=== Query Input (N={n_q} active nodes) ===\n{q_txt}\n\nPredict the JSON response now.")
    return "\n\n".join(blocks), n_q


def extract_json_payload(text: str) -> dict | None:
    """Extract last valid JSON object containing 'nodes' or 'status'."""
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and ("nodes" in obj or "status" in obj):
                return obj
        except json.JSONDecodeError:
            pass
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for cand in reversed(fenced):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and ("nodes" in obj or "status" in obj):
                return obj
        except json.JSONDecodeError:
            pass
    for m in reversed(list(re.finditer(r"\{", text))):
        start = m.start()
        depth = 0
        for end in range(start, len(text)):
            ch = text[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    frag = text[start : end + 1]
                    try:
                        obj = json.loads(frag)
                        if isinstance(obj, dict) and ("nodes" in obj or "status" in obj):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
    return None


def validate_nodes(nodes_obj: object, n_active: int) -> np.ndarray | None:
    if not isinstance(nodes_obj, list) or len(nodes_obj) != n_active:
        return None
    rows = []
    for row in nodes_obj:
        if not isinstance(row, list) or len(row) != 4:
            return None
        vals = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                return None
            xi = int(x)
            if xi != x or not (0 <= xi <= 3):
                return None
            vals.append(xi)
        rows.append(vals)
    return np.asarray(rows, dtype=np.int64)


def call_deepseek_chat(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    mode: str,
) -> dict:
    """Call OpenCode Go deepseek-v4.1-flash for either Mode A or Mode B."""
    if mode == "json_cot_nothink":
        body_dict = {
            "model": OPENCODE_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 2048,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        }
        timeout_sec = 90
    else:
        body_dict = {
            "model": OPENCODE_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 8192,
        }
        timeout_sec = 150

    payload = json.dumps(body_dict).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "x-opencode-session": str(uuid.uuid4()),
        "User-Agent": "opencode-cli/1.0",
    }
    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(3):
        req = urllib.request.Request(OPENCODE_ENDPOINT, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            wall_sec = time.perf_counter() - t0
            choice = body["choices"][0]
            msg = choice["message"]
            usage = body.get("usage", {})
            oc = usage.get("opencode", {})
            ct_det = usage.get("completion_tokens_details", {})
            return {
                "ok": True,
                "content": msg.get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "wall_sec": wall_sec,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int(ct_det.get("reasoning_tokens", 0)),
                "list_cost": float(oc.get("list_cost", 0.0)),
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 if attempt == 0 else 5.0)
                continue
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(2.0 if attempt == 0 else 5.0)
                continue
            break
    return {"ok": False, "error": last_err, "wall_sec": time.perf_counter() - t0}


def run_llm_suite(
    suite_name: str,
    episodes: list[dict],
    api_key: str,
    *,
    mode: str,
    expect_status: bool = False,
    max_workers: int = 6,
) -> list[dict]:
    sys_prompt = build_system_prompt(suite_name, mode)

    def _one(ep: dict) -> dict:
        resp = call_deepseek_chat(api_key, sys_prompt, ep["prompt"], mode=mode)
        gt_st = ep.get("gt_status")
        if not resp["ok"]:
            row = {
                "ep_key": ep["ep_key"],
                "outcome": "api_error",
                "error": resp["error"],
                "wall_sec": resp["wall_sec"],
                "is_length_truncation": False,
            }
            if expect_status:
                row["gt_status"] = gt_st
            return row

        is_len = resp.get("finish_reason") == "length"
        usage_meta = {
            "finish_reason": resp.get("finish_reason"),
            "is_length_truncation": is_len,
            "wall_sec": resp["wall_sec"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "reasoning_tokens": resp["reasoning_tokens"],
            "list_cost": resp["list_cost"],
        }
        obj = extract_json_payload(resp["content"])
        if obj is None:
            row = {
                "ep_key": ep["ep_key"],
                "outcome": "parse_error",
                "error": f"no_json(finish={resp['finish_reason']})",
                "raw_tail": resp["content"][-200:],
                **usage_meta,
            }
            if expect_status:
                row["gt_status"] = gt_st
            return row

        gt_active = ep["gt_nodes_active"]
        n_q = int(gt_active.shape[0])

        if expect_status:
            st = str(obj.get("status", "")).strip().upper()
            if st not in ("CERTAIN", "AMBIGUOUS", "CONTRADICTORY"):
                return {
                    "ep_key": ep["ep_key"],
                    "gt_status": gt_st,
                    "outcome": "parse_error",
                    "error": f"bad_status={st!r}",
                    **usage_meta,
                }
            pred_nodes = validate_nodes(obj.get("nodes"), n_q) if obj.get("nodes") is not None else None
            if st == "CERTAIN" and pred_nodes is None:
                return {
                    "ep_key": ep["ep_key"],
                    "gt_status": gt_st,
                    "outcome": "parse_error",
                    "error": "certain_without_valid_nodes",
                    **usage_meta,
                }
            status_correct = st == gt_st
            exact_q = bool(pred_nodes is not None and np.array_equal(pred_nodes, gt_active))
            return {
                "ep_key": ep["ep_key"],
                "outcome": "correct" if status_correct else "wrong",
                "gt_status": gt_st,
                "pred_status": st,
                "status_correct": status_correct,
                "exact_q": exact_q,
                "rule_text": str(obj.get("rule", ""))[:200],
                **usage_meta,
            }

        pred_nodes = validate_nodes(obj.get("nodes"), n_q)
        if pred_nodes is None:
            return {
                "ep_key": ep["ep_key"],
                "outcome": "parse_error",
                "error": f"bad_nodes(len_expected={n_q})",
                "raw_tail": resp["content"][-200:],
                **usage_meta,
            }
        exact = bool(np.array_equal(pred_nodes, gt_active))
        cell_acc = float((pred_nodes == gt_active).mean())
        return {
            "ep_key": ep["ep_key"],
            "outcome": "correct" if exact else "wrong",
            "exact": exact,
            "cell_acc": cell_acc,
            "rule_text": str(obj.get("rule", ""))[:200],
            **usage_meta,
        }

    results: list[dict | None] = [None] * len(episodes)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_idx = {pool.submit(_one, ep): idx for idx, ep in enumerate(episodes)}
        done_cnt = 0
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == len(episodes):
                print(f"[{mode} {suite_name}] {done_cnt}/{len(episodes)} completed", flush=True)
    return [r for r in results if r is not None]


def summarize_exact_suite(llm_rows: list[dict], pm_exact: list[bool], pm_sec: float) -> dict:
    n = len(llm_rows)
    n_api_err = sum(r["outcome"] == "api_error" for r in llm_rows)
    n_parse_err = sum(r["outcome"] == "parse_error" for r in llm_rows)
    n_len_trunc = sum(r["outcome"] == "parse_error" and bool(r.get("is_length_truncation")) for r in llm_rows)
    parsed = [r for r in llm_rows if r["outcome"] in ("correct", "wrong")]
    n_correct = sum(r["outcome"] == "correct" for r in llm_rows)
    n_wrong = sum(r["outcome"] == "wrong" for r in llm_rows)
    ok_rows = [r for r in llm_rows if r["outcome"] != "api_error"]
    return {
        "n_episodes": n,
        "protomind": {
            "exact_rate": float(sum(pm_exact) / n),
            "correct": int(sum(pm_exact)),
            "total_wall_sec": float(pm_sec),
            "sec_per_ep": float(pm_sec / n),
        },
        "llm": {
            "overall_exact_rate": float(n_correct / n),
            "parsed_exact_rate": float(n_correct / len(parsed)) if parsed else None,
            "mean_cell_acc_parsed": float(np.mean([r["cell_acc"] for r in parsed])) if parsed else None,
            "correct": int(n_correct),
            "wrong": int(n_wrong),
            "parse_error": int(n_parse_err),
            "length_truncation_in_parse_error": int(n_len_trunc),
            "api_error": int(n_api_err),
            "mean_wall_sec": float(np.mean([r["wall_sec"] for r in ok_rows])) if ok_rows else None,
            "total_prompt_tokens": int(sum(r.get("prompt_tokens", 0) for r in ok_rows)),
            "total_completion_tokens": int(sum(r.get("completion_tokens", 0) for r in ok_rows)),
            "total_reasoning_tokens": int(sum(r.get("reasoning_tokens", 0) for r in ok_rows)),
            "total_list_cost_usd": float(sum(r.get("list_cost", 0.0) for r in ok_rows)),
        },
    }


def _macro_f1_3class(preds: list[str], gts: list[str]) -> tuple[float, dict[str, float]]:
    labels = ("CERTAIN", "AMBIGUOUS", "CONTRADICTORY")
    f1s = []
    recalls = {}
    for lb in labels:
        tp = sum(p == lb and g == lb for p, g in zip(preds, gts))
        fp = sum(p == lb and g != lb for p, g in zip(preds, gts))
        fn = sum(p != lb and g == lb for p, g in zip(preds, gts))
        recalls[lb] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)), recalls


def summarize_metacog_suite(
    llm_rows: list[dict],
    pm_statuses: list[str],
    pm_exact: list[bool],
    gt_statuses: list[str],
    pm_sec: float,
) -> dict:
    n = len(llm_rows)
    pm_f1, pm_rec = _macro_f1_3class(pm_statuses, gt_statuses)
    pm_acc = float(np.mean([p == g for p, g in zip(pm_statuses, gt_statuses)]))
    non_certain_idx = [i for i, g in enumerate(gt_statuses) if g != "CERTAIN"]
    certain_idx = [i for i, g in enumerate(gt_statuses) if g == "CERTAIN"]
    pm_overconf = float(np.mean([pm_statuses[i] == "CERTAIN" for i in non_certain_idx]))
    pm_cert_exact = float(np.mean([pm_exact[i] for i in certain_idx]))

    n_api_err = sum(r["outcome"] == "api_error" for r in llm_rows)
    n_parse_err = sum(r["outcome"] == "parse_error" for r in llm_rows)
    n_len_trunc = sum(r["outcome"] == "parse_error" and bool(r.get("is_length_truncation")) for r in llm_rows)
    parsed_pairs = [
        (r["pred_status"], gt, bool(r.get("exact_q", False)))
        for r, gt in zip(llm_rows, gt_statuses)
        if r["outcome"] in ("correct", "wrong")
    ]
    ok_rows = [r for r in llm_rows if r["outcome"] != "api_error"]

    llm_overall_acc = float(sum(r["outcome"] == "correct" for r in llm_rows) / n)
    llm_preds_p = [p for p, _, _ in parsed_pairs]
    llm_gts_p = [g for _, g, _ in parsed_pairs]
    llm_f1_p, llm_rec_p = _macro_f1_3class(llm_preds_p, llm_gts_p) if parsed_pairs else (0.0, {})
    llm_acc_p = float(np.mean([p == g for p, g in zip(llm_preds_p, llm_gts_p)])) if parsed_pairs else 0.0

    llm_rec_all = {}
    for lb in ("CERTAIN", "AMBIGUOUS", "CONTRADICTORY"):
        sub = [r for r, gt in zip(llm_rows, gt_statuses) if gt == lb]
        llm_rec_all[lb] = float(sum(bool(r.get("status_correct", False)) for r in sub) / len(sub)) if sub else 0.0
    llm_non_cert = [r for r, gt in zip(llm_rows, gt_statuses) if gt != "CERTAIN" and r["outcome"] in ("correct", "wrong")]
    llm_overconf_parsed = float(np.mean([r["pred_status"] == "CERTAIN" for r in llm_non_cert])) if llm_non_cert else None
    llm_cert_rows = [r for r, gt in zip(llm_rows, gt_statuses) if gt == "CERTAIN"]
    llm_cert_exact_all = float(np.mean([bool(r.get("exact_q", False)) for r in llm_cert_rows])) if llm_cert_rows else 0.0

    return {
        "n_episodes": n,
        "protomind": {
            "status_acc": pm_acc,
            "macro_f1": pm_f1,
            "recall_by_class": pm_rec,
            "dangerous_overconf_rate": pm_overconf,
            "certain_exact": pm_cert_exact,
            "total_wall_sec": float(pm_sec),
            "sec_per_ep": float(pm_sec / n),
        },
        "llm": {
            "overall_status_acc": llm_overall_acc,
            "parsed_status_acc": llm_acc_p,
            "parsed_macro_f1": llm_f1_p,
            "overall_recall_by_class": llm_rec_all,
            "parsed_recall_by_class": llm_rec_p,
            "dangerous_overconf_rate_parsed": llm_overconf_parsed,
            "certain_exact_overall": llm_cert_exact_all,
            "correct": int(sum(r["outcome"] == "correct" for r in llm_rows)),
            "wrong": int(sum(r["outcome"] == "wrong" for r in llm_rows)),
            "parse_error": int(n_parse_err),
            "length_truncation_in_parse_error": int(n_len_trunc),
            "api_error": int(n_api_err),
            "mean_wall_sec": float(np.mean([r["wall_sec"] for r in ok_rows])) if ok_rows else None,
            "total_prompt_tokens": int(sum(r.get("prompt_tokens", 0) for r in ok_rows)),
            "total_completion_tokens": int(sum(r.get("completion_tokens", 0) for r in ok_rows)),
            "total_reasoning_tokens": int(sum(r.get("reasoning_tokens", 0) for r in ok_rows)),
            "total_list_cost_usd": float(sum(r.get("list_cost", 0.0) for r in ok_rows)),
        },
    }


def _sync_cuda(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _load_cache(use_cache: bool) -> dict:
    if use_cache and CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    tmp = CACHE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_PATH)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENCODE_API_KEY environment variable is not set")

    set_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Load ProtoMind seed-42 checkpoints ----------------
    pm = _load_pm(SEED, dev)
    wm, tau_wm = _load_wm(pm, SEED, dev)
    p5_reasoner, tau_p5 = _load_reasoner(pm, Path(f"runs/p5_cond_v2_s{SEED}/best.pt"), dev)
    ck5 = torch.load(f"runs/p5_cond_v2_s{SEED}/best.pt", map_location="cpu", weights_only=False)
    ck7_p = torch.load(f"runs/p7_planner_s{SEED}/best.pt", map_location="cpu", weights_only=False)
    pnet = AlgoPlannerNet().to(dev).eval()
    pnet.load_state_dict(ck7_p["model_state"])
    tau_p7 = float(ck7_p.get("tau_contra", 0.25))
    chunk_mem = _discover_p6_macros(wm, tau_wm, pm, dev)
    p7_reasoner = AlgorithmicReasoner(pm, ck5["proc_c_bank"], ck5["proc_a_bank"], planner_net=pnet, chunk_mem=chunk_mem)

    ck8 = torch.load(f"runs/p8_inquiry_s{SEED}/best.pt", map_location="cpu", weights_only=False)
    tau_p8 = float(ck8.get("tau_contra", 0.18))
    vs8 = VersionSpaceEngine(pm, ck5["proc_c_bank"], ck5["proc_a_bank"])
    agent8 = ActiveInquiryAgent(vs8, value_net=None, seed=SEED + 8500)

    # ---------------- Suite 1: Phase 5 Comp-OOD (28 eps) ----------------
    d5 = torch.load("data_graph/phase5/test_comp_ood.pt", weights_only=True)
    idx5: list[int] = []
    for cat in range(2, 9):
        idx5.extend((d5["category"] == cat).nonzero(as_tuple=True)[0].tolist()[:4])

    _sync_cuda(dev)
    t0 = time.perf_counter()
    res5 = _solve_cond_batched(p5_reasoner, d5, idx5, tau_p5, dev, batch_size=28)
    _sync_cuda(dev)
    pm_s1_sec = time.perf_counter() - t0
    b5 = torch.tensor(idx5, dtype=torch.long)
    acc5 = graph_exact_accuracy(res5["query_pred"].to(dev), d5["query_y"][b5].to(dev), d5["query_mask"][b5].to(dev))
    pm_s1_exact = [bool(x > 0.999) for x in acc5.tolist()]

    ep_s1 = []
    for ei in idx5:
        qm_i = d5["query_mask"][ei].numpy().astype(bool)
        prompt, _ = format_episode_prompt(
            d5["support_x"][ei].numpy(), d5["support_y"][ei].numpy(), d5["support_edges"][ei].numpy(), d5["support_mask"][ei].numpy(),
            d5["query_x"][ei].numpy(), d5["query_edges"][ei].numpy(), qm_i,
        )
        ep_s1.append({
            "ep_key": f"p5_idx{ei}_cat{int(d5['category'][ei])}",
            "prompt": prompt,
            "gt_nodes_active": d5["query_y"][ei].numpy()[qm_i].astype(np.int64),
        })

    # ---------------- Suite 2: Phase 7 Branch Comp-OOD (15 eps, q=0) ----------------
    d7b = torch.load("data_graph/phase7/branch_comp_ood.pt", weights_only=True)
    n_b = 15
    _sync_cuda(dev)
    t0 = time.perf_counter()
    res7b = p7_reasoner.induce_if_branch(
        d7b["support_x"][:n_b], d7b["support_y"][:n_b], d7b["support_edges"][:n_b], d7b["support_mask"][:n_b],
        d7b["query_x"][:n_b, :1], d7b["query_edges"][:n_b, :1], d7b["query_mask"][:n_b, :1],
        tau_contra=tau_p7,
    )
    _sync_cuda(dev)
    pm_s2_sec = time.perf_counter() - t0
    acc7b = graph_exact_accuracy(res7b["pred_qy"][:, 0], d7b["query_y"][:n_b, 0].to(dev), d7b["query_mask"][:n_b, 0].to(dev))
    pm_s2_exact = [bool(x > 0.999) for x in acc7b.tolist()]

    ep_s2 = []
    for ei in range(n_b):
        qm_i = d7b["query_mask"][ei, 0].numpy().astype(bool)
        prompt, _ = format_episode_prompt(
            d7b["support_x"][ei].numpy(), d7b["support_y"][ei].numpy(), d7b["support_edges"][ei].numpy(), d7b["support_mask"][ei].numpy(),
            d7b["query_x"][ei, 0].numpy(), d7b["query_edges"][ei, 0].numpy(), qm_i,
        )
        ep_s2.append({
            "ep_key": f"p7_branch_idx{ei}",
            "prompt": prompt,
            "gt_nodes_active": d7b["query_y"][ei, 0].numpy()[qm_i].astype(np.int64),
        })

    # ---------------- Suite 3: Phase 7 Loop Extrapolation (15 eps, q=0) ----------------
    d7l = torch.load("data_graph/phase7/loop_extrap_ood.pt", weights_only=True)
    n_l = 15
    _sync_cuda(dev)
    t0 = time.perf_counter()
    res7l = p7_reasoner.induce_while_loop(
        d7l["support_x"][:n_l], d7l["support_y"][:n_l], d7l["support_edges"][:n_l], d7l["support_mask"][:n_l],
        d7l["query_x"][:n_l, :1], d7l["query_edges"][:n_l, :1], d7l["query_mask"][:n_l, :1],
        tau_contra=tau_p7, max_exec_iter=10,
    )
    _sync_cuda(dev)
    pm_s3_sec = time.perf_counter() - t0
    acc7l = graph_exact_accuracy(res7l["pred_qy"][:, 0], d7l["query_y"][:n_l, 0].to(dev), d7l["query_mask"][:n_l, 0].to(dev))
    pm_s3_exact = [bool(x > 0.999) for x in acc7l.tolist()]

    ep_s3 = []
    for ei in range(n_l):
        qm_i = d7l["query_mask"][ei, 0].numpy().astype(bool)
        prompt, _ = format_episode_prompt(
            d7l["support_x"][ei].numpy(), d7l["support_y"][ei].numpy(), d7l["support_edges"][ei].numpy(), d7l["support_mask"][ei].numpy(),
            d7l["query_x"][ei, 0].numpy(), d7l["query_edges"][ei, 0].numpy(), qm_i,
        )
        ep_s3.append({
            "ep_key": f"p7_loop_idx{ei}",
            "prompt": prompt,
            "gt_nodes_active": d7l["query_y"][ei, 0].numpy()[qm_i].astype(np.int64),
        })

    # ---------------- Suite 4: Phase 8 3-State Metacognition (30 eps, q=0) ----------------
    p8_specs = [
        ("CERTAIN", torch.load("data_graph/phase8/certain_ac_test.pt", weights_only=True)),
        ("AMBIGUOUS", torch.load("data_graph/phase8/ambig_ac_test.pt", weights_only=True)),
        ("CONTRADICTORY", torch.load("data_graph/phase8/contra_ac_test.pt", weights_only=True)),
    ]
    pm_s4_statuses: list[str] = []
    pm_s4_exact: list[bool] = []
    gt_s4_statuses: list[str] = []
    ep_s4: list[dict] = []

    _sync_cuda(dev)
    t0 = time.perf_counter()
    for _gt_st, ds8 in p8_specs:
        for ei in range(10):
            r8 = agent8.solve_episode(
                ds8["support_x"][ei], ds8["support_y"][ei], ds8["support_edges"][ei], ds8["support_mask"][ei],
                ds8["query_x"][ei, 0], ds8["query_edges"][ei, 0], ds8["query_mask"][ei, 0],
                oracle_fn=None, mode="ac", budget=0, strategy="passive", tau_contra=tau_p8,
            )
            pm_s4_statuses.append(r8["status"])
            acc8 = float(graph_exact_accuracy(
                r8["pred_qy"].unsqueeze(0),
                ds8["query_y"][ei, 0].unsqueeze(0).to(dev),
                ds8["query_mask"][ei, 0].unsqueeze(0).to(dev),
            )[0].item())
            pm_s4_exact.append(acc8 > 0.999)
    _sync_cuda(dev)
    pm_s4_sec = time.perf_counter() - t0

    for gt_st, ds8 in p8_specs:
        for ei in range(10):
            qm_i = ds8["query_mask"][ei, 0].numpy().astype(bool)
            prompt, _ = format_episode_prompt(
                ds8["support_x"][ei].numpy(), ds8["support_y"][ei].numpy(), ds8["support_edges"][ei].numpy(), ds8["support_mask"][ei].numpy(),
                ds8["query_x"][ei, 0].numpy(), ds8["query_edges"][ei, 0].numpy(), qm_i,
            )
            gt_s4_statuses.append(gt_st)
            ep_s4.append({
                "ep_key": f"p8_{gt_st.lower()}_idx{ei}",
                "prompt": prompt,
                "gt_status": gt_st,
                "gt_nodes_active": ds8["query_y"][ei, 0].numpy()[qm_i].astype(np.int64),
            })

    print(
        f"[ProtoMind seed={SEED}] s1={sum(pm_s1_exact)}/{len(pm_s1_exact)} ({pm_s1_sec:.2f}s), "
        f"s2={sum(pm_s2_exact)}/{len(pm_s2_exact)} ({pm_s2_sec:.2f}s), "
        f"s3={sum(pm_s3_exact)}/{len(pm_s3_exact)} ({pm_s3_sec:.2f}s), "
        f"s4={sum(p == g for p, g in zip(pm_s4_statuses, gt_s4_statuses))}/30 ({pm_s4_sec:.2f}s)",
        flush=True,
    )

    cache = _load_cache(not args.no_cache)

    def _cached_run(cache_key: str, suite_name: str, eps: list[dict], *, mode: str, expect_status: bool, max_workers: int) -> list[dict]:
        if cache_key in cache and len(cache[cache_key]) == len(eps):
            print(f"[CACHE HIT] {cache_key} ({len(eps)} eps)", flush=True)
            return cache[cache_key]
        rows = run_llm_suite(suite_name, eps, api_key, mode=mode, expect_status=expect_status, max_workers=max_workers)
        cache[cache_key] = rows
        _save_cache(cache)
        return rows

    # ---------------- Mode A: json_cot_nothink (Full 88 episodes) ----------------
    ma_s1 = _cached_run("mode_a_p5_comp_ood", "p5_comp_ood", ep_s1, mode="json_cot_nothink", expect_status=False, max_workers=6)
    ma_s2 = _cached_run("mode_a_p7_branch_ood", "p7_branch_ood", ep_s2, mode="json_cot_nothink", expect_status=False, max_workers=6)
    ma_s3 = _cached_run("mode_a_p7_loop_extrap", "p7_loop_extrap", ep_s3, mode="json_cot_nothink", expect_status=False, max_workers=6)
    ma_s4 = _cached_run("mode_a_p8_metacog_3state", "p8_metacog_3state", ep_s4, mode="json_cot_nothink", expect_status=True, max_workers=6)

    # ---------------- Mode B: native_thinking_8k (Balanced 21-episode slice) ----------------
    s4_slice_idx = [0, 1, 10, 11, 20, 21]  # 2 CERTAIN + 2 AMBIGUOUS + 2 CONTRADICTORY
    mb_s1 = _cached_run("mode_b_p5_comp_ood", "p5_comp_ood", ep_s1[:5], mode="native_thinking_8k", expect_status=False, max_workers=5)
    mb_s2 = _cached_run("mode_b_p7_branch_ood", "p7_branch_ood", ep_s2[:5], mode="native_thinking_8k", expect_status=False, max_workers=5)
    mb_s3 = _cached_run("mode_b_p7_loop_extrap", "p7_loop_extrap", ep_s3[:5], mode="native_thinking_8k", expect_status=False, max_workers=5)
    mb_s4 = _cached_run("mode_b_p8_metacog_3state", "p8_metacog_3state", [ep_s4[i] for i in s4_slice_idx], mode="native_thinking_8k", expect_status=True, max_workers=5)

    summary = {
        "seed": SEED,
        "llm_provider": "opencode-go",
        "llm_model": OPENCODE_MODEL,
        "temperature": 0.0,
        "device": str(dev),
        "mode_a_json_cot_nothink": {
            "config": {"thinking": "disabled", "response_format": "json_object", "max_tokens": 2048, "timeout_sec": 90, "total_episodes": 88},
            "p5_comp_ood": summarize_exact_suite(ma_s1, pm_s1_exact, pm_s1_sec),
            "p7_branch_ood": summarize_exact_suite(ma_s2, pm_s2_exact, pm_s2_sec),
            "p7_loop_extrap": summarize_exact_suite(ma_s3, pm_s3_exact, pm_s3_sec),
            "p8_metacog_3state": summarize_metacog_suite(ma_s4, pm_s4_statuses, pm_s4_exact, gt_s4_statuses, pm_s4_sec),
        },
        "mode_b_native_thinking_8k_slice": {
            "config": {"thinking": "native_default", "max_tokens": 8192, "timeout_sec": 150, "total_episodes": 21},
            "p5_comp_ood": summarize_exact_suite(mb_s1, pm_s1_exact[:5], pm_s1_sec * (5 / len(ep_s1))),
            "p7_branch_ood": summarize_exact_suite(mb_s2, pm_s2_exact[:5], pm_s2_sec * (5 / len(ep_s2))),
            "p7_loop_extrap": summarize_exact_suite(mb_s3, pm_s3_exact[:5], pm_s3_sec * (5 / len(ep_s3))),
            "p8_metacog_3state": summarize_metacog_suite(
                mb_s4,
                [pm_s4_statuses[i] for i in s4_slice_idx],
                [pm_s4_exact[i] for i in s4_slice_idx],
                [gt_s4_statuses[i] for i in s4_slice_idx],
                pm_s4_sec * (len(s4_slice_idx) / len(ep_s4)),
            ),
        },
    }
    out_obj = {
        "summary": summary,
        "per_episode": {
            "mode_a": {
                "p5_comp_ood": [{"pm_exact": p, **r} for p, r in zip(pm_s1_exact, ma_s1)],
                "p7_branch_ood": [{"pm_exact": p, **r} for p, r in zip(pm_s2_exact, ma_s2)],
                "p7_loop_extrap": [{"pm_exact": p, **r} for p, r in zip(pm_s3_exact, ma_s3)],
                "p8_metacog_3state": [{"pm_status": ps, "pm_exact": pe, **r} for ps, pe, r in zip(pm_s4_statuses, pm_s4_exact, ma_s4)],
            },
            "mode_b_slice": {
                "p5_comp_ood": [{"pm_exact": p, **r} for p, r in zip(pm_s1_exact[:5], mb_s1)],
                "p7_branch_ood": [{"pm_exact": p, **r} for p, r in zip(pm_s2_exact[:5], mb_s2)],
                "p7_loop_extrap": [{"pm_exact": p, **r} for p, r in zip(pm_s3_exact[:5], mb_s3)],
                "p8_metacog_3state": [{"pm_status": pm_s4_statuses[i], "pm_exact": pm_s4_exact[i], **r} for i, r in zip(s4_slice_idx, mb_s4)],
            },
        },
    }
    OUT_PATH.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
