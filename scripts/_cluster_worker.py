"""Remote shard worker for the 8-node RTX 5060 Ti evaluation cluster.

Runs on one node, loads the model stack once per evaluation family, evaluates only the assigned case indices and writes
one ASCII-JSON result file atomically. The orchestrator (`scripts/eval_cluster_parallel.py`) owns sharding, retry and the
exact metric aggregation; this file only produces per-case records whose logic is the unmodified logic of
`analysis/eval_meta_v1.py` (e2e suites) and `scripts/eval_38c_gate.py` (gate suites).

Suites
  e2e  (speech realizer attached, surface + internal scoring) : sw_val2, dev
  gate (no speech realizer, fast_greedy internal scoring)     : sw_train, sw_val, dev_38c, cma_v75

Invocation (on a node, space-free paths):
  C:\\work\\PROTO_MIND\\.venv\\Scripts\\python.exe -X utf8 C:\\work\\PROTO_MIND\\scripts\\_cluster_worker.py --task-json <task.json>
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

E2E_SUITES = ("sw_val2", "dev")
GATE_SUITES = ("sw_train", "sw_val", "dev_38c", "cma_v75")
ALL_SUITES = E2E_SUITES + GATE_SUITES
GATE_LABELS = {"sw_train": "g38c_swtr", "sw_val": "g38c_swval", "dev_38c": "g38c_dev"}

SUITE_PATHS = {
    "sw_val2": "data_jpn_v2/small_world_val2.jsonl",
    "sw_train": "data_jpn_v2/small_world_train.jsonl",
    "sw_val": "data_jpn_v2/small_world_val.jsonl",
    "dev": "analysis/meta_eval_v1_dev.json",
    "dev_38c": "analysis/meta_eval_v1_dev.json",
    "cma_v75": "analysis/cma_eval_v75.json",
}


def load_suite_domains(root: Path, suite: str) -> list[dict[str, Any]]:
    """Domains (with their cases) of a suite, exactly as the corresponding single-machine script sees them."""
    if suite not in SUITE_PATHS:
        raise ValueError(f"unknown suite {suite!r}")
    p = root / SUITE_PATHS[suite]
    if suite == "sw_val2":
        from scripts.eval_small_world_meta import normalize_small_world_doc

        return normalize_small_world_doc(p)[0]["domains"]
    if suite in ("sw_train", "sw_val"):
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return json.loads(p.read_text(encoding="utf-8"))["domains"]


def flat_case_refs(domains: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Canonical (domain_idx, case_idx) order; position in this list is the case's `orig_idx`."""
    return [(di, ci) for di, d in enumerate(domains) for ci in range(len(d["cases"]))]


def partition_indices(n: int, n_shards: int) -> list[list[int]]:
    """Contiguous, balanced shards of range(n) (sizes differ by at most one; empty shards are dropped)."""
    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    base, extra = divmod(n, n_shards)
    out: list[list[int]] = []
    start = 0
    for s in range(n_shards):
        size = base + (1 if s < extra else 0)
        if size:
            out.append(list(range(start, start + size)))
        start += size
    return out


def _json_safe(o: Any) -> Any:
    return json.loads(json.dumps(o, ensure_ascii=True, default=str))


def _build_e2e_runner(cfg: dict[str, Any]) -> Any:
    from analysis.eval_meta_v1 import ProtoMindRunner

    class _NoCloseRunner(ProtoMindRunner):
        def close(self) -> None:  # kept open across shards; released by `release()`
            return None

    r = _NoCloseRunner(
        ROOT / cfg["protomind_dir"],
        (ROOT / cfg["matcher"]) if cfg.get("matcher") else None,
        cfg.get("mode", "hybrid"),
        ROOT / cfg["extractor"],
        (ROOT / cfg["morph"]) if cfg.get("morph") else None,
        cfg.get("tau"),
        (ROOT / cfg["speech_realizer"]) if cfg.get("speech_realizer") else None,
        None,
        None,
        resolve_contradiction_beam=bool(cfg.get("beam_contradiction", False)),
        constrain_subject_span=(True if cfg.get("constrain_subject_span") else None),
    )
    return r


def _release(obj: Any) -> None:
    import torch

    try:
        if hasattr(obj, "agent"):
            del obj.agent
    except Exception:  # noqa: BLE001
        pass
    del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_e2e_suite(runner: Any, domains: list[dict[str, Any]], suite: str, indices: list[int]) -> list[dict[str, Any]]:
    from analysis.eval_meta_v1 import run_benchmark

    refs = flat_case_refs(domains)
    want = {refs[i]: i for i in indices}
    sub_doms: list[dict[str, Any]] = []
    id_to_idx: dict[str, int] = {}
    for di, d in enumerate(domains):
        cs = [c for ci, c in enumerate(d["cases"]) if (di, ci) in want]
        if not cs:
            continue
        for ci, c in enumerate(d["cases"]):
            if (di, ci) in want:
                if c["id"] in id_to_idx:
                    raise RuntimeError(f"duplicate case id {c['id']} in {suite}")
                id_to_idx[c["id"]] = want[(di, ci)]
        sub_doms.append({**d, "cases": cs})
    rows = run_benchmark({"domains": sub_doms}, lambda: runner)
    for r in rows:
        r["orig_idx"] = id_to_idx[r["id"]]
    return _json_safe(rows)


def _build_gate_agent(cfg: dict[str, Any]) -> Any:
    import torch
    from models.unified_agent import UnifiedProtoMindChat

    agent = UnifiedProtoMindChat.load(ROOT / cfg["protomind_dir"], device=torch.device("cuda"))
    agent.attach_atomic_matcher(ROOT / cfg["matcher"], min_confidence=cfg.get("tau"))
    agent.attach_morph_paradigms(ROOT / cfg["morph"])
    agent.attach_reading_extractor(
        ROOT / cfg["extractor"],
        resolve_contradiction_beam=bool(cfg.get("beam_contradiction", False)),
        constrain_subject_span=(True if cfg.get("constrain_subject_span") else None),
    )
    return agent


def run_gate_suite(agent: Any, domains: list[dict[str, Any]], suite: str, indices: list[int]) -> list[dict[str, Any]]:
    from scripts.diag_entity_oracle_dev import _run_meta_domains

    label = GATE_LABELS[suite]
    refs = flat_case_refs(domains)
    ext = agent.reading_extractor
    out: list[dict[str, Any]] = []
    for i in indices:
        di, ci = refs[i]
        d = domains[di]
        case = d["cases"][ci]
        r = _run_meta_domains(agent, ext, [{**d, "cases": [case]}], label)
        out.append({
            "orig_idx": i, "domain": d["id"], "lang": d["lang"], "id": case["id"], "item": case["item"],
            "c_prim": r["ok"] == 1, "c_all": r["ok_all"] == 1,
            "miss": (r["misses"][0] if r["misses"] else None),
        })
    return _json_safe(out)


def run_cma_suite(agent: Any, domains: list[dict[str, Any]], indices: list[int]) -> dict[str, Any]:
    import torch

    from analysis import eval_cer_v74, eval_cma_v75
    from models.protomind_core import LAYER_KNOWLEDGE

    refs = flat_case_refs(domains)
    rows: list[dict[str, Any]] = []
    ltm: dict[str, Any] = {}
    for i in indices:
        di, ci = refs[i]
        d = domains[di]
        c = d["cases"][ci]
        key = f"{d['id']}_{d['lang']}"
        torch.manual_seed(eval_cer_v74.GEN["seed"])
        agent.reset_conversation(clear_memory=True)
        for pi, para in enumerate(d["prose"]):
            agent.read_document(para, doc_id=f"cma_{key}_{pi}", memory_layer=LAYER_KNOWLEDGE, speaker_id=2)
        if ci == 0:
            ltm[key] = eval_cma_v75.ltm_registration(agent, d, f"cma_{key}_")
        _, tb = agent.respond(c["prompt"], n_candidates=1, temperature=0.0, max_new_tokens=1, fast_greedy=True)
        row = {
            "orig_idx": i, "id": c["id"], "pair_id": c["pair_id"], "item": c["item"], "form": c["form"],
            "domain": d["id"], "lang": d["lang"], "category": c["category"], "answer": c["answer"],
            "prompt": c["prompt"], "reply": "", "epistemic_state": int(tb.epistemic_state),
            "polarity": int(tb.polarity), "rule_id": str(getattr(tb, "rule_id", "")),
            "read_contradictions_held": 0, "surface_ok": False,
        }
        row["internal_ok"] = eval_cma_v75.internal_ok(row, eval_cma_v75.STATE_EXPECTATIONS)
        rows.append(row)
    return {"rows": _json_safe(rows), "ltm": _json_safe(ltm)}


def execute_task(task: dict[str, Any]) -> dict[str, Any]:
    import torch

    from scripts.cluster_sync import env_fingerprint

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable on cluster worker (refusing silent CPU fallback)")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cfg = task["config"]
    man_path = ROOT / ".cluster_tmp" / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    env = env_fingerprint(man.get("manifest_sha256", ""), man.get("git_commit", ""))
    env["hostname"] = socket.gethostname()
    jobs = task["jobs"]
    result: dict[str, Any] = {"e2e": {}, "gate": {}, "cma": None, "timing_s": {}}
    e2e_jobs = [j for j in jobs if j["suite"] in E2E_SUITES]
    gate_jobs = [j for j in jobs if j["suite"] in GATE_SUITES]
    for j in jobs:
        if j["suite"] not in ALL_SUITES:
            raise ValueError(f"unknown suite {j['suite']}")
    if e2e_jobs:
        runner = _build_e2e_runner(cfg)
        try:
            for j in e2e_jobs:
                ts = time.time()
                doms = load_suite_domains(ROOT, j["suite"])
                result["e2e"][j["suite"]] = run_e2e_suite(runner, doms, j["suite"], j["indices"])
                result["timing_s"][j["suite"]] = round(time.time() - ts, 1)
        finally:
            _release(runner)
    if gate_jobs:
        agent = _build_gate_agent(cfg)
        ext0 = agent.reading_extractor
        result["gate_info"] = {
            "use_roster": bool(getattr(ext0, "use_roster", False)),
            "beam_contradiction": bool(getattr(ext0, "resolve_contradiction_beam", False)),
            "constrain_subject_span": bool(getattr(ext0, "constrain_subject_span", False)),
            "tau": float(getattr(agent.core.knowledge.atomic_matcher, "min_confidence", 0.0) or 0.0),
        }
        try:
            for j in gate_jobs:
                ts = time.time()
                doms = load_suite_domains(ROOT, j["suite"])
                if j["suite"] == "cma_v75":
                    result["cma"] = run_cma_suite(agent, doms, j["indices"])
                else:
                    result["gate"][j["suite"]] = run_gate_suite(agent, doms, j["suite"], j["indices"])
                result["timing_s"][j["suite"]] = round(time.time() - ts, 1)
        finally:
            _release(agent)
    return {
        "task_id": task["task_id"], "attempt_idx": task["attempt_idx"], "node": task["node"],
        "env": env, "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "elapsed_s": round(time.time() - t0, 1), "config": cfg, **result,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-json", required=True)
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    task = json.loads(Path(a.task_json).read_text(encoding="utf-8"))
    out_path = Path(task["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = execute_task(task)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=True), encoding="ascii")
    os.replace(tmp, out_path)
    print("RESULT_JSON:" + json.dumps({"ok": True, "out": str(out_path), "peak_vram_mb": res["peak_vram_mb"],
                                        "elapsed_s": res["elapsed_s"]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
