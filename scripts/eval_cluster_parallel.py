"""8-node shard-parallel evaluation runner (work-pc-2..9, RTX 5060 Ti) with retry/fallback and exact local merge.

Evaluates the same 470 unique cases that the single-machine scripts evaluate
  sw_val2 (60)  dev (60)  sw_train (104)  sw_val (54)  CMA_v75 (192)
(`dev_38c`, the internal-only re-run of the 60 dev cases inside eval_38c_gate, adds 60 more case-evals = 530 case-evals).
All sharding is contiguous and the merge is keyed by canonical `orig_idx`, so metrics are independent of shard layout.

Outputs are schema-compatible with the single-machine scripts plus a `cluster_meta` block:
  runs/meta_v1/sw_val2_<prefix>.json   (== scripts/eval_small_world_meta.py)
  runs/meta_v1/dev_<prefix>.json       (== analysis/eval_meta_v1.py --split dev)
  runs/meta_v1/eval_38c_<prefix>.json  (== scripts/eval_38c_gate.py)

Only pure greedy decoding is exposed (no beam-contradiction / subject-span constraint switches exist here).
`work-pc` (SANJO-14) is rejected everywhere (see cluster_sync.FORBIDDEN_HOSTS).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys

import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._cluster_worker import flat_case_refs, load_suite_domains, partition_indices  # noqa: E402
from scripts.cluster_sync import (  # noqa: E402
    ALL_NODES, REMOTE_PY, REMOTE_ROOT, TMP_REL, fingerprints_consistent, parse_result, run_ssh, scp_get, scp_put,
    validate_hosts,
)

SUITE_GROUPS = {
    "sw_val2": ["sw_val2"],
    "dev": ["dev"],
    "eval_38c": ["sw_train", "sw_val", "dev_38c", "cma_v75"],
}
UNIQUE_CASE_SUITES = ("sw_val2", "dev", "sw_train", "sw_val", "cma_v75")  # dev_38c re-runs `dev` cases
VRAM_LIMIT_MB = 7600.0


class ShardError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------
def suites_for(groups: list[str]) -> list[str]:
    out: list[str] = []
    for g in groups:
        if g not in SUITE_GROUPS:
            raise ValueError(f"unknown suite group {g!r} (choose from {list(SUITE_GROUPS)})")
        out.extend(SUITE_GROUPS[g])
    return out


def suite_sizes(root: Path, suites: list[str]) -> dict[str, int]:
    return {s: len(flat_case_refs(load_suite_domains(root, s))) for s in suites}


def case_count_summary(sizes: dict[str, int]) -> dict[str, Any]:
    unique = sum(n for s, n in sizes.items() if s in UNIQUE_CASE_SUITES)
    return {"per_suite": dict(sizes), "unique_cases": unique, "case_evals": sum(sizes.values())}


def build_tasks(sizes: dict[str, int], nodes: list[str], *, replicate_cap: int | None = None,
                run_id: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    """One task per node. Sharded mode: every suite is split contiguously over all nodes.
    Replicate mode (smoke test): every node gets the same first `replicate_cap` cases of every suite."""
    tasks: list[dict[str, Any]] = []
    shards = {s: partition_indices(n, len(nodes)) for s, n in sizes.items()}
    for ni, node in enumerate(nodes):
        jobs: list[dict[str, Any]] = []
        for s, n in sizes.items():
            if replicate_cap is not None:
                idx = list(range(min(replicate_cap, n)))
            else:
                idx = shards[s][ni] if ni < len(shards[s]) else []
            if idx:
                jobs.append({"suite": s, "indices": idx})
        if jobs:
            tasks.append({"task_id": f"{run_id}_t{ni}", "shard": ni, "node": node, "jobs": jobs, "config": config})
    return tasks


# ---------------------------------------------------------------------------------------------
# Dispatch with retry / fallback
# ---------------------------------------------------------------------------------------------
def dispatch_with_retry(
    tasks: list[dict[str, Any]], nodes: list[str],
    exec_fn: Callable[[str, dict[str, Any], int], dict[str, Any]],
    max_attempts: int = 3, log: Callable[[str], None] = print,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Run every task; discard failed attempts completely and re-run the task on a surviving node.

    `exec_fn(node, task, attempt_idx)` returns the shard result dict or raises. Returns (results by task_id, provenance)."""
    healthy = list(nodes)
    assign: dict[str, str] = {t["task_id"]: t["node"] for t in tasks}
    by_id = {t["task_id"]: t for t in tasks}
    pending = [t["task_id"] for t in tasks]
    results: dict[str, dict[str, Any]] = {}
    prov: list[dict[str, Any]] = []
    for attempt in range(max_attempts):
        if not pending:
            break
        per_node: dict[str, list[str]] = {}
        for tid in pending:
            per_node.setdefault(assign[tid], []).append(tid)

        def run_node(node: str, tids: list[str]) -> list[tuple[str, dict[str, Any] | None, str]]:
            out: list[tuple[str, dict[str, Any] | None, str]] = []
            for tid in tids:
                t0 = time.time()
                try:
                    res = exec_fn(node, by_id[tid], attempt)
                    out.append((tid, res, ""))
                    log(f"[dispatch] {tid} on {node} attempt {attempt}: OK ({time.time() - t0:.0f}s)")
                except Exception as e:  # noqa: BLE001
                    out.append((tid, None, repr(e)[:500]))
                    log(f"[dispatch] {tid} on {node} attempt {attempt}: FAILED {e!r}"[:600])
            return out

        failed_tasks: list[str] = []
        bad_nodes: set[str] = set()
        with cf.ThreadPoolExecutor(max_workers=max(1, len(per_node))) as ex:
            futs = {ex.submit(run_node, n, tids): n for n, tids in per_node.items()}
            for f in cf.as_completed(futs):
                node = futs[f]
                for tid, res, err in f.result():
                    prov.append({"task_id": tid, "node": node, "attempt_idx": attempt, "status": "ok" if res else "failed", "error": err})
                    if res is not None:
                        results[tid] = res
                    else:
                        failed_tasks.append(tid)
                        bad_nodes.add(node)
        healthy = [n for n in healthy if n not in bad_nodes]
        pending = sorted(failed_tasks)
        if pending:
            if not healthy:
                raise ShardError(f"no healthy nodes left; unfinished tasks: {pending}")
            for i, tid in enumerate(pending):
                assign[tid] = healthy[i % len(healthy)]
    if pending:
        raise ShardError(f"tasks still failing after {max_attempts} attempts: {pending}")
    return results, prov


# ---------------------------------------------------------------------------------------------
# Real (ssh) executor
# ---------------------------------------------------------------------------------------------
def make_ssh_executor(run_id: str, local_dir: Path, timeout_s: float, config_extra: dict[str, Any] | None = None):
    local_dir.mkdir(parents=True, exist_ok=True)

    def exec_fn(node: str, task: dict[str, Any], attempt: int) -> dict[str, Any]:
        validate_hosts([node])
        name = f"{task['task_id']}_a{attempt}"
        remote_task = f"{REMOTE_ROOT}\\{TMP_REL}\\task_{name}.json"
        remote_res_rel = f"{TMP_REL}/res_{name}.json"
        remote_res = f"{REMOTE_ROOT}\\{TMP_REL}\\res_{name}.json"
        payload = {**task, "node": node, "attempt_idx": attempt, "out_path": remote_res}
        tl = local_dir / f"task_{name}.json"
        tl.write_text(json.dumps(payload, ensure_ascii=True), encoding="ascii")
        scp_put(node, tl, f"{TMP_REL}/task_{name}.json")
        cmd = f"{REMOTE_PY} -X utf8 {REMOTE_ROOT}\\scripts\\_cluster_worker.py --task-json {remote_task}"
        rc, out, err = run_ssh(node, cmd, timeout=timeout_s)
        try:
            info = parse_result(out)
        except RuntimeError as e:
            raise ShardError(f"worker failed rc={rc}: {e}; stderr tail={err[-400:]!r}; stdout tail={out[-300:]!r}") from e
        if not info.get("ok"):
            raise ShardError(f"worker reported failure: {info}")
        rl = local_dir / f"res_{name}.json"
        scp_get(node, remote_res_rel, rl)
        res = json.loads(rl.read_text(encoding="ascii"))
        run_ssh(node, f"Remove-Item -Force {remote_task},{remote_res} -ErrorAction SilentlyContinue", timeout=60)
        return res

    return exec_fn


# ---------------------------------------------------------------------------------------------
# Merge & aggregation
# ---------------------------------------------------------------------------------------------
def check_consistency(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """All shards must share one environment fingerprint and one worker config; peak VRAM must fit in 8 GB."""
    fps = {f"{r['node']}#{tid}": r["env"] for tid, r in results.items()}
    ok, diffs = fingerprints_consistent(fps)
    if not ok:
        raise ShardError(f"environment fingerprint mismatch across shards: {diffs}")
    cfgs = {json.dumps(r["config"], sort_keys=True) for r in results.values()}
    if len(cfgs) != 1:
        raise ShardError("worker configs differ across shards")
    peaks = {r["node"]: r["peak_vram_mb"] for r in results.values()}
    over = {n: p for n, p in peaks.items() if p >= VRAM_LIMIT_MB}
    if over:
        raise ShardError(f"peak VRAM over {VRAM_LIMIT_MB} MiB: {over}")
    return {"fingerprint": next(iter(fps.values())), "peak_vram_mb_by_node": peaks}


def collect_records(results: dict[str, dict[str, Any]], kind: str, suite: str, n_expected: int) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    for tid in sorted(results):
        r = results[tid]
        if kind == "cma":
            part = (r.get("cma") or {}).get("rows", [])
        else:
            part = r.get(kind, {}).get(suite, [])
        recs.extend(part)
    idxs = [x["orig_idx"] for x in recs]
    if len(idxs) != len(set(idxs)):
        dup = [k for k, c in Counter(idxs).items() if c > 1]
        raise ShardError(f"{suite}: duplicate case results {dup[:5]}")
    if sorted(idxs) != list(range(n_expected)):
        missing = sorted(set(range(n_expected)) - set(idxs))
        raise ShardError(f"{suite}: incomplete results, missing {missing[:10]} ({len(idxs)}/{n_expected})")
    recs.sort(key=lambda x: x["orig_idx"])
    return recs


def aggregate_gate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Re-create `scripts.diag_entity_oracle_dev._run_meta_domains` output from per-case records."""
    ok_prim = sum(1 for r in records if r["c_prim"])
    ok_all = sum(1 for r in records if r["c_all"])
    tot = len(records)
    by_lang: Counter = Counter()
    tot_lang: Counter = Counter()
    by_item: Counter = Counter()
    tot_item: Counter = Counter()
    sub_ok = sub_tot = non_ok = non_tot = 0
    misses: list[dict[str, Any]] = []
    for r in records:
        lg = r["lang"]
        tot_lang[lg] += 1
        tot_item[r["item"]] += 1
        is_sub = "subtype" in r["id"].lower()
        if is_sub:
            sub_tot += 1
        else:
            non_tot += 1
        if r["c_prim"]:
            by_lang[lg] += 1
            by_item[r["item"]] += 1
            if is_sub:
                sub_ok += 1
            else:
                non_ok += 1
        else:
            misses.append(r["miss"])
    return {
        "primary": f"{ok_prim}/{tot}", "all_turns": f"{ok_all}/{tot}", "ok": ok_prim, "ok_all": ok_all, "n": tot,
        "rate": round(ok_prim / tot, 4) if tot else 0.0,
        "ja": f"{by_lang['ja']}/{tot_lang['ja']}", "en": f"{by_lang['en']}/{tot_lang['en']}",
        "aq_subtype": {"ok": sub_ok, "n": sub_tot}, "non_aq_subtype": {"ok": non_ok, "n": non_tot},
        "by_item": {it: f"{by_item[it]}/{tot_item[it]}" for it in sorted(tot_item)},
        "misses": misses,
    }


def merge_cma(results: dict[str, dict[str, Any]], n_expected: int, n_domains: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = collect_records(results, "cma", "cma_v75", n_expected)
    ltm: dict[str, Any] = {}
    for tid in sorted(results):
        for k, v in ((results[tid].get("cma") or {}).get("ltm", {})).items():
            if k in ltm:
                raise ShardError(f"duplicate CMA ltm key {k}")
            ltm[k] = v
    if len(ltm) != n_domains:
        raise ShardError(f"CMA ltm incomplete: {len(ltm)}/{n_domains}")
    return rows, ltm


def strip_idx(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "orig_idx"} for r in rows]


def sort_domain_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: r["orig_idx"])


# ---------------------------------------------------------------------------------------------
# Output assembly (local; schema-compatible with the single-machine scripts)
# ---------------------------------------------------------------------------------------------
def assemble_sw_val2(rows_idx: list[dict[str, Any]], cfg: dict[str, Any], cluster_meta: dict[str, Any], baseline: str | None) -> dict[str, Any]:
    from analysis.eval_meta_v1 import compute_metrics, paired_compare
    from scripts.eval_small_world_meta import normalize_small_world_doc

    doc, sha = normalize_small_world_doc(ROOT / "data_jpn_v2/small_world_val2.jsonl")
    rows = strip_idx(sort_domain_order(rows_idx))
    m = compute_metrics(rows, backend="protomind")
    int_ok = sum(1 for r in rows if all(t.get("internal_ok") for t in r["turn_results"]))
    ja_ok = sum(1 for r in rows if r["lang"] == "ja" and r["ok"])
    ja_n = sum(1 for r in rows if r["lang"] == "ja")
    en_ok = sum(1 for r in rows if r["lang"] == "en" and r["ok"])
    en_n = sum(1 for r in rows if r["lang"] == "en")
    out: dict[str, Any] = {
        "set_id": doc["set_id"], "data": "data_jpn_v2/small_world_val2.jsonl", "dataset_sha256": sha, "backend": "protomind",
        "config": {
            "protomind_dir": cfg["protomind_dir"], "matcher": cfg["matcher"], "min_confidence": cfg["tau"], "mode": cfg["mode"],
            "reading_extractor": cfg["extractor"], "beam_contradiction": False, "constrain_subject_span": False,
            "morph_paradigms": cfg["morph"], "speech_realizer": cfg["speech_realizer"], "calibrator": "",
        },
        "summary": {
            "overall": f"{m['overall_case_ok']['k']}/{m['overall_case_ok']['n']}", "ja": f"{ja_ok}/{ja_n}", "en": f"{en_ok}/{en_n}",
            "internal_ok": f"{int_ok}/{len(rows)}", "composite_5axis": m["composite_5axis"],
        },
        "metrics": m, "rows": rows, "cluster_meta": cluster_meta,
    }
    if baseline:
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
        if base.get("dataset_sha256") != sha:
            raise SystemExit("baseline dataset sha256 mismatch")
        out["vs_baseline"] = paired_compare(rows, base)
    return out


def assemble_dev(rows_idx: list[dict[str, Any]], cfg: dict[str, Any], cluster_meta: dict[str, Any], baseline: str | None) -> dict[str, Any]:
    from analysis.eval_meta_v1 import DATASET_SHA256, DATASETS, check_set, compute_metrics, paired_compare, sha256_file

    path = DATASETS["dev"]
    sha = sha256_file(path)
    if sha != DATASET_SHA256["dev"]:
        raise SystemExit(f"dev dataset sha256 mismatch: {sha}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    errs = check_set(doc, split="dev", deep=False, check_sealed_cross=False)
    if errs:
        raise SystemExit("dev set check failed: " + "; ".join(errs[:3]))
    rows = strip_idx(sort_domain_order(rows_idx))
    m = compute_metrics(rows, backend="protomind")
    out: dict[str, Any] = {
        "set_id": doc["set_id"], "split": "dev", "dataset_sha256": sha, "backend": "protomind",
        "config": {
            "protomind_dir": cfg["protomind_dir"], "matcher": cfg["matcher"], "min_confidence": cfg["tau"], "mode": cfg["mode"],
            "reading_extractor": cfg["extractor"], "beam_contradiction": False, "constrain_subject_span": False,
            "faithful_oracle_cache": "", "morph_paradigms": cfg["morph"], "speech_realizer": cfg["speech_realizer"],
            "calibrator": "", "model": "",
        },
        "metrics": m, "rows": rows, "cluster_meta": cluster_meta,
    }
    if baseline:
        base = json.loads(Path(baseline).read_text(encoding="utf-8"))
        if base.get("dataset_sha256") != sha:
            raise SystemExit("baseline dataset sha256 mismatch")
        out["vs_baseline"] = paired_compare(rows, base)
    return out


def assemble_38c(gate: dict[str, list[dict[str, Any]]], cma_rows: list[dict[str, Any]], ltm: dict[str, Any],
                 gate_info: dict[str, Any], cfg: dict[str, Any], cluster_meta: dict[str, Any], ref_json: str | None) -> dict[str, Any]:
    from scripts import eval_38c_gate as g

    sw_tr_doms = load_suite_domains(ROOT, "sw_train")
    sw_val_doms = load_suite_domains(ROOT, "sw_val")
    dev_doms = load_suite_domains(ROOT, "dev_38c")
    r_sw_tr = aggregate_gate(gate["sw_train"])
    r_sw_val = aggregate_gate(gate["sw_val"])
    r_dev = aggregate_gate(gate["dev_38c"])
    r_cma = g.summarize_cma(strip_idx(sort_domain_order(cma_rows)), ltm)
    sw_tot_ok = r_sw_tr["ok"] + r_sw_val["ok"]
    sw_tot_n = r_sw_tr["n"] + r_sw_val["n"]
    sw_tr_clean = g._clean_sw_counts(sw_tr_doms, r_sw_tr["misses"])
    sw_val_clean = g._clean_sw_counts(sw_val_doms, r_sw_val["misses"])
    ck = sw_tr_clean["ok"] + sw_val_clean["ok"]
    cn = sw_tr_clean["n"] + sw_val_clean["n"]
    out: dict[str, Any] = {
        "extractor": cfg["extractor"], "use_roster": gate_info["use_roster"], "beam_contradiction": gate_info["beam_contradiction"],
        "constrain_subject_span": gate_info["constrain_subject_span"], "beam_contradiction_triggers": 0,
        "beam_contradiction_resolved": 0, "matcher": cfg["matcher"], "tau": gate_info["tau"],
        "small_world_train": r_sw_tr, "small_world_val": r_sw_val,
        "small_world_total": {"ok": sw_tot_ok, "n": sw_tot_n, "rate": round(sw_tot_ok / max(1, sw_tot_n), 4)},
        "small_world_no_name_overlap": {
            "excluded_domains": sorted(g.SW_OVERLAP_DOMAINS), "sw_train_clean": sw_tr_clean, "sw_val_clean": sw_val_clean,
            "sw_total_clean": {"ok": ck, "n": cn, "rate": round(ck / max(1, cn), 4)},
        },
        "dev": r_dev, "cma": r_cma, "cluster_meta": cluster_meta,
    }
    if ref_json:
        ref = json.loads(Path(ref_json).read_text(encoding="utf-8"))
        diffs: dict[str, Any] = {}
        cur_tr_all, cur_tr_ja, cur_tr_en = g._pass_keys_by_lang(sw_tr_doms, r_sw_tr["misses"])
        cur_va_all, cur_va_ja, cur_va_en = g._pass_keys_by_lang(sw_val_doms, r_sw_val["misses"])
        if "small_world_train" in ref:
            ref_tr_all, _, _ = g._pass_keys_by_lang(sw_tr_doms, ref["small_world_train"]["misses"])
            diffs["sw_train"] = g._paired_diff(cur_tr_all, ref_tr_all)
        if "small_world_val" in ref:
            ref_va_all, _, _ = g._pass_keys_by_lang(sw_val_doms, ref["small_world_val"]["misses"])
            diffs["sw_val"] = g._paired_diff(cur_va_all, ref_va_all)
        if "small_world_train" in ref and "small_world_val" in ref:
            ref_tr_all, ref_tr_ja, ref_tr_en = g._pass_keys_by_lang(sw_tr_doms, ref["small_world_train"]["misses"])
            ref_va_all, ref_va_ja, ref_va_en = g._pass_keys_by_lang(sw_val_doms, ref["small_world_val"]["misses"])
            diffs["sw_total"] = g._paired_diff(cur_tr_all | cur_va_all, ref_tr_all | ref_va_all)
            diffs["sw_total_ja_delta"] = len(cur_tr_ja | cur_va_ja) - len(ref_tr_ja | ref_va_ja)
            diffs["sw_total_en_delta"] = len(cur_tr_en | cur_va_en) - len(ref_tr_en | ref_va_en)
        if "dev" in ref:
            diffs["dev"] = g._paired_diff(g._pass_keys(dev_doms, r_dev["misses"]), g._pass_keys(dev_doms, ref["dev"]["misses"]))
        if "cma" in ref and "passed_ids" in ref["cma"]:
            diffs["cma"] = g._paired_diff(set(r_cma["passed_ids"]), set(ref["cma"]["passed_ids"]))
        out["paired_vs_ref"] = diffs
    return out


# ---------------------------------------------------------------------------------------------
# Smoke / comparison helpers
# ---------------------------------------------------------------------------------------------
def row_signature(row: dict[str, Any]) -> list[Any]:
    return [row["id"], row["ok"], [[t["raw_reply"], t["epistemic_state"], t["polarity"], t["confidence"], t["rule_id"], t["internal_ok"]]
                                    for t in row["turn_results"]]]


def compare_row_sets(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    ma = {r["id"]: row_signature(r) for r in a}
    mb = {r["id"]: row_signature(r) for r in b}
    common = sorted(set(ma) & set(mb))
    same = [i for i in common if ma[i] == mb[i]]
    ok_same = [i for i in common if ma[i][1] == mb[i][1]]
    return {"n_common": len(common), "identical_rows": len(same), "same_ok_flag": len(ok_same),
            "differing_ids": [i for i in common if ma[i] != mb[i]][:20]}


def smoke_report(results: dict[str, dict[str, Any]], suite: str, baseline_json: str | None) -> dict[str, Any]:
    per_node: dict[str, list[dict[str, Any]]] = {}
    for r in results.values():
        per_node[r["node"]] = sorted(r["e2e"].get(suite, []), key=lambda x: x["orig_idx"])
    nodes = sorted(per_node)
    ref_node = nodes[0]
    rep: dict[str, Any] = {"nodes": nodes, "vs_first_node": {}, "peak_vram_mb": {r["node"]: r["peak_vram_mb"] for r in results.values()}}
    for n in nodes[1:]:
        rep["vs_first_node"][n] = compare_row_sets(per_node[ref_node], per_node[n])
    if baseline_json:
        base = json.loads(Path(baseline_json).read_text(encoding="utf-8"))
        rep["vs_home_baseline"] = {n: compare_row_sets(per_node[n], base["rows"]) for n in nodes}
    rep["all_nodes_identical"] = all(v["identical_rows"] == v["n_common"] == len(per_node[ref_node]) for v in rep["vs_first_node"].values())
    return rep


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def default_config(a: argparse.Namespace) -> dict[str, Any]:
    return {
        "protomind_dir": a.protomind_dir, "matcher": a.matcher, "tau": a.tau, "extractor": a.extractor,
        "speech_realizer": a.speech_realizer, "morph": a.morph_paradigms, "mode": "hybrid",
        "beam_contradiction": False, "constrain_subject_span": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", nargs="*", default=ALL_NODES)
    ap.add_argument("--suites", nargs="*", default=["sw_val2", "dev", "eval_38c"], choices=list(SUITE_GROUPS))
    ap.add_argument("--smoke", type=int, default=0, help="N>0: every node runs the first N sw_val2 cases (replicated) and results are compared")
    ap.add_argument("--extractor", required=True)
    ap.add_argument("--matcher", required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--speech-realizer", default="runs/speech_realizer_v3e/speech_realizer.pt")
    ap.add_argument("--morph-paradigms", default="runs/morph/morph_paradigms.json")
    ap.add_argument("--protomind-dir", default="runs/stage8_pm_v7_2_s2c")
    ap.add_argument("--out-dir", default="runs/meta_v1")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--baseline-sw-val2", default="")
    ap.add_argument("--baseline-dev", default="")
    ap.add_argument("--ref-38c", default="")
    ap.add_argument("--timeout", type=float, default=1500.0)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    nodes = validate_hosts(a.nodes)
    cfg = default_config(a)
    groups = ["sw_val2"] if a.smoke else a.suites
    suites = suites_for(groups)
    sizes = suite_sizes(ROOT, suites)
    counts = case_count_summary(sizes)
    run_id = f"{a.prefix}_{uuid.uuid4().hex[:6]}"
    tasks = build_tasks(sizes, nodes, replicate_cap=(a.smoke or None), run_id=run_id, config=cfg)
    print(f"cases: {counts}  nodes={nodes}  tasks={len(tasks)}")
    for t in tasks:
        print("  ", t["task_id"], t["node"], {j["suite"]: len(j["indices"]) for j in t["jobs"]})
    if a.dry_run:
        return
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    local_tmp = ROOT / "runs" / "cluster" / "_tmp" / run_id
    t0 = time.time()
    exec_fn = make_ssh_executor(run_id, local_tmp, a.timeout)
    results, prov = dispatch_with_retry(tasks, nodes, exec_fn, max_attempts=a.max_attempts)
    wall = round(time.time() - t0, 1)
    cons = check_consistency(results)
    meta = {
        "run_id": run_id, "nodes": nodes, "wall_elapsed_s": wall, "case_counts": counts, "attempts": prov,
        "executed_by": {tid: r["node"] for tid, r in results.items()},
        "peak_vram_mb_by_node": cons["peak_vram_mb_by_node"], "fingerprint": cons["fingerprint"],
        "worker_elapsed_s": {tid: r["elapsed_s"] for tid, r in results.items()},
    }
    print(f"wall {wall}s; peak VRAM {cons['peak_vram_mb_by_node']}")
    if a.smoke:
        rep = smoke_report(results, "sw_val2", a.baseline_sw_val2 or None)
        rep["cluster_meta"] = meta
        p = out_dir / f"smoke_{a.prefix}.json"
        p.write_text(json.dumps(rep, ensure_ascii=True, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "cluster_meta"}, ensure_ascii=True, indent=1))
        print("saved", p)
        return
    if "sw_val2" in groups:
        recs = collect_records(results, "e2e", "sw_val2", sizes["sw_val2"])
        out = assemble_sw_val2(recs, cfg, meta, a.baseline_sw_val2 or None)
        p = out_dir / f"sw_val2_{a.prefix}.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("sw_val2:", out["summary"], out.get("vs_baseline", {}).get("overall"))
    if "dev" in groups:
        recs = collect_records(results, "e2e", "dev", sizes["dev"])
        out = assemble_dev(recs, cfg, meta, a.baseline_dev or None)
        p = out_dir / f"dev_{a.prefix}.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        mo = out["metrics"]["overall_case_ok"]
        print(f"dev: {mo['k']}/{mo['n']}", out.get("vs_baseline", {}).get("overall"))
    if "eval_38c" in groups:
        gate = {s: collect_records(results, "gate", s, sizes[s]) for s in ("sw_train", "sw_val", "dev_38c")}
        cma_rows, ltm = merge_cma(results, sizes["cma_v75"], len(load_suite_domains(ROOT, "cma_v75")))
        gi = next(r["gate_info"] for r in results.values() if r.get("gate_info"))
        out = assemble_38c(gate, cma_rows, ltm, gi, cfg, meta, a.ref_38c or None)
        p = out_dir / f"eval_38c_{a.prefix}.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"38c: sw_train {out['small_world_train']['primary']} sw_val {out['small_world_val']['primary']} "
              f"dev {out['dev']['primary']} cma {out['cma']['overall']} wrong_pol={out['cma']['wrong_polarity']}")
        if "paired_vs_ref" in out:
            print("  paired:", {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.endswith('_ids')})
                                for k, v in out["paired_vs_ref"].items()})
    (out_dir / f"cluster_run_{a.prefix}.json").write_text(json.dumps(meta, ensure_ascii=True, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
