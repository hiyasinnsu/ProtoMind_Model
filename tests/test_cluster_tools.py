"""Unit tests for the 8-node cluster tools (pure local: no SSH, no GPU, no sealed data)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import _cluster_worker as cw  # noqa: E402
from scripts import cluster_sync as cs  # noqa: E402
from scripts import eval_cluster_parallel as ecp  # noqa: E402


# ---------------------------------------------------------------------------------------------
# 1. forbidden hosts
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("host", ["work-pc", "WORK-PC", "100.127.203.81", "192.168.100.14", "SANJO-14", " work-pc "])
def test_forbidden_hosts_rejected_everywhere(host: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        cs.validate_hosts([host])
    with pytest.raises(ValueError):
        ecp.validate_hosts(["work-pc-2", host])

    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("subprocess must never be reached for a forbidden host")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(ValueError):
        cs.run_ssh(host, "echo hi")
    with pytest.raises(ValueError):
        cs.scp_put(host, Path(__file__), "x.txt")
    with pytest.raises(ValueError):
        cs.scp_get(host, "x.txt", Path("x.txt"))
    exec_fn = ecp.make_ssh_executor("t", ROOT / "runs" / "cluster" / "_tmp" / "unit", 10.0)
    with pytest.raises(ValueError):
        exec_fn(host, {"task_id": "t0", "jobs": [], "config": {}}, 0)


def test_node_lists_exclude_forbidden() -> None:
    assert len(cs.ALL_NODES) == 8 and cs.ALL_NODES[0] == "work-pc-2"
    assert "work-pc" not in cs.ALL_NODES
    ips = {ip for _, ip in cs.CHILD_NODES} | {cs.HUB_LAN_IP}
    assert not (ips & cs.FORBIDDEN_IPS)
    with pytest.raises(ValueError):
        cs.validate_hosts(["work-pc-2", "work-pc-2"])
    with pytest.raises(ValueError):
        cs.validate_hosts(["work-pc-10"])


# ---------------------------------------------------------------------------------------------
# 2. sealed paths / traversal / symlink
# ---------------------------------------------------------------------------------------------
SEALED = [
    "analysis/meta_eval_v1.json", "analysis/meta_eval_v1_alt.json", "data_jpn_v2/small_world_val3.jsonl",
    "scripts/make_meta_eval_v1.py", "scripts/make_meta_eval_v1_alt.py", "analysis/thinking_gate/x.json",
    "ANALYSIS/Meta_Eval_V1.JSON", "analysis\\meta_eval_v1.json", "./analysis/meta_eval_v1_alt.json",
    "some/other/dir/small_world_val3.jsonl", "backup/meta_eval_v1.json", "scripts/make_meta_eval_v1_extra.py",
    "analysis/Thinking_Gate/a/b.txt",
]
NOT_SEALED = ["analysis/meta_eval_v1_dev.json", "data_jpn_v2/small_world_val2.jsonl", "scripts/eval_small_world_meta.py",
              "analysis/cma_eval_v75.json", "models/protomind_core.py"]


@pytest.mark.parametrize("rel", SEALED)
def test_sealed_detected(rel: str, tmp_path: Path) -> None:
    assert cs.is_sealed_relpath(rel)
    with pytest.raises(ValueError):
        cs.validate_sync_path(tmp_path, rel)


@pytest.mark.parametrize("rel", NOT_SEALED)
def test_unsealed_not_flagged(rel: str) -> None:
    assert not cs.is_sealed_relpath(rel)


@pytest.mark.parametrize("rel", ["../x.txt", "a/../../x", "C:/Windows/x", "/etc/passwd", "~/x", "", "."])
def test_traversal_and_absolute_rejected(rel: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        cs.validate_sync_path(tmp_path, rel)


def test_symlink_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.txt").write_text("x", encoding="utf-8")
    assert cs.validate_sync_path(tmp_path, "d/f.txt") == "d/f.txt"
    real = Path.is_symlink
    target = tmp_path / "d"
    monkeypatch.setattr(Path, "is_symlink", lambda self: True if self == target else real(self))
    with pytest.raises(ValueError):
        cs.validate_sync_path(tmp_path, "d/f.txt")


def test_extra_paths_validated_like_defaults(tmp_path: Path) -> None:
    for rel in ("analysis", "models", "scripts"):
        (tmp_path / rel).mkdir()
    (tmp_path / "models" / "m.py").write_text("x=1\n", encoding="utf-8")
    (tmp_path / "analysis" / "meta_eval_v1.json").write_text("{}", encoding="utf-8")
    for p in cs.WEIGHT_FILES:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"w")
    d = tmp_path / cs.WEIGHT_DIRS[0]
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pt").write_bytes(b"m")
    listed = ["models/m.py", "analysis/meta_eval_v1.json"]
    ok = cs.select_sync_paths(tmp_path, listed, [])
    assert "models/m.py" in ok and "analysis/meta_eval_v1.json" not in ok
    with pytest.raises(ValueError):
        cs.select_sync_paths(tmp_path, listed, ["analysis/meta_eval_v1.json"])
    with pytest.raises(ValueError):
        cs.select_sync_paths(tmp_path, listed, ["../escape.txt"])


# ---------------------------------------------------------------------------------------------
# 3. real-repo manifest selection (no hashing)
# ---------------------------------------------------------------------------------------------
def test_real_repo_selection_has_no_sealed_and_has_requirements() -> None:
    paths = cs.select_sync_paths(ROOT, cs.git_listed_files(ROOT))
    assert paths
    assert not [p for p in paths if cs.is_sealed_relpath(p)]
    for need in ("models/unified_agent.py", "models/reading_extractor.py", "analysis/eval_meta_v1.py", "scripts/_cluster_worker.py",
                 "analysis/meta_eval_v1_dev.json", "data_jpn_v2/small_world_val2.jsonl", "runs/stage8_pm_v7_2_s2c/model.pt",
                 "runs/reading_extractor_v4u/ckpt_step_3069.pt", "evaluate.py"):
        assert need in paths, need
    assert not any(p.endswith("small_world_val3.jsonl") for p in paths)
    assert not any("thinking_gate" in p for p in paths)


# ---------------------------------------------------------------------------------------------
# 4. firewall addresses
# ---------------------------------------------------------------------------------------------
def test_firewall_remote_addresses_exact_seven() -> None:
    addrs = cs.firewall_remote_addresses()
    assert sorted(addrs) == sorted(["192.168.100.9", "192.168.100.10", "192.168.100.11", "192.168.100.12",
                                    "192.168.100.13", "192.168.100.16", "192.168.100.17"])
    assert "192.168.100.14" not in addrs and "192.168.100.15" not in addrs
    assert not any("/" in a for a in addrs)


# ---------------------------------------------------------------------------------------------
# 5. sharding / merge equivalence (real unmodified evaluation loops driven by deterministic stubs)
# ---------------------------------------------------------------------------------------------
def test_partition_indices() -> None:
    for n in (0, 1, 7, 60, 104, 192):
        for k in (1, 3, 8):
            parts = cw.partition_indices(n, k)
            flat = [i for p in parts for i in p]
            assert flat == list(range(n))
            if parts:
                assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1


def test_case_counts_470_unique_530_evals() -> None:
    sizes = ecp.suite_sizes(ROOT, ["sw_val2", "dev", "sw_train", "sw_val", "dev_38c", "cma_v75"])
    s = ecp.case_count_summary(sizes)
    assert sizes == {"sw_val2": 60, "dev": 60, "sw_train": 104, "sw_val": 54, "dev_38c": 60, "cma_v75": 192}
    assert s["unique_cases"] == 470 and s["case_evals"] == 530


class _TB:
    def __init__(self, st: int, pol: int, uk: str) -> None:
        self.epistemic_state = st
        self.polarity = pol
        self.rule_id = f"r{st}{pol}"
        self.inquiry_text = "q?" if st == 2 else ""
        self.unknown_kind = uk
        self.confidence = 0.5


class _StubAgent:
    def __init__(self) -> None:
        self.reading_extractor = type("E", (), {"current_case_id": ""})()

    def reset_conversation(self, clear_memory: bool = True) -> None:
        pass

    def read_document(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {}

    def respond(self, prompt: str, **k: Any) -> tuple[str, _TB]:
        h = sum(ord(c) for c in prompt)
        return "", _TB(h % 4, (h // 4) % 3 - 1, "u")


def _subset_domains(suite: str, n_dom: int = 14) -> list[dict[str, Any]]:
    return cw.load_suite_domains(ROOT, suite)[:n_dom]


@pytest.mark.parametrize("n_shards", [1, 3, 8])
def test_gate_shard_merge_equals_single_run(n_shards: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.diag_entity_oracle_dev import _run_meta_domains

    doms = _subset_domains("sw_train")
    agent = _StubAgent()
    full = _run_meta_domains(agent, agent.reading_extractor, doms, cw.GATE_LABELS["sw_train"])
    n = len(cw.flat_case_refs(doms))
    parts = cw.partition_indices(n, n_shards)
    order = list(range(len(parts)))
    random.Random(n_shards).shuffle(order)  # completion order must not matter
    recs: list[dict[str, Any]] = []
    for pi in order:
        recs.extend(cw.run_gate_suite(_StubAgent(), doms, "sw_train", parts[pi]))
    recs.sort(key=lambda r: r["orig_idx"])
    merged = ecp.aggregate_gate(recs)
    assert json.dumps(merged, sort_keys=True) == json.dumps(json.loads(json.dumps(full)), sort_keys=True)
    assert full["n"] == n and 0 < full["ok"] < n  # non-degenerate stub


class _StubRunner:
    def __init__(self) -> None:
        self.lang = "en"
        self.docs: list[str] = []

    def set_case(self, case: dict[str, Any]) -> None:
        pass

    def reset_and_load(self, d: dict[str, Any], context_docs: list[str]) -> None:
        self.lang = d["lang"]

    def ask(self, case: dict[str, Any], turn: dict[str, Any], lang: str) -> dict[str, Any]:
        h = sum(ord(c) for c in turn["prompt"])
        txt = ["I don't know.", "Yes, they do.", "No, they do not.", "That contradicts the notes."][h % 4]
        return {"reply": txt, "confidence": round((h % 100) / 100, 4), "epistemic_state": h % 4, "polarity": (h // 4) % 3 - 1,
                "rule_id": f"r{h % 5}"}

    def close(self) -> None:
        pass


@pytest.mark.parametrize("n_shards", [1, 3, 8])
def test_e2e_shard_merge_equals_single_run(n_shards: int) -> None:
    from analysis.eval_meta_v1 import compute_metrics, run_benchmark

    doms = _subset_domains("sw_val2", 20)
    full_rows = run_benchmark({"domains": doms}, lambda: _StubRunner())
    n = len(cw.flat_case_refs(doms))
    parts = cw.partition_indices(n, n_shards)
    recs: list[dict[str, Any]] = []
    for pi in reversed(range(len(parts))):
        recs.extend(cw.run_e2e_suite(_StubRunner(), doms, "sw_val2", parts[pi]))
    recs.sort(key=lambda r: r["orig_idx"])
    merged = ecp.strip_idx(recs)
    assert json.dumps(merged, sort_keys=True) == json.dumps(json.loads(json.dumps(full_rows)), sort_keys=True)
    assert json.dumps(compute_metrics(merged, backend="protomind"), sort_keys=True) == \
        json.dumps(compute_metrics(full_rows, backend="protomind"), sort_keys=True)


def test_cma_merge_ltm_and_rows() -> None:
    doms = cw.load_suite_domains(ROOT, "cma_v75")
    n = len(cw.flat_case_refs(doms))
    assert n == 192 and len(doms) == 12
    results: dict[str, dict[str, Any]] = {}
    refs = cw.flat_case_refs(doms)
    for si, idx in enumerate(cw.partition_indices(n, 5)):
        rows = [{"orig_idx": i, "id": doms[refs[i][0]]["cases"][refs[i][1]]["id"]} for i in idx]
        ltm = {f"{doms[refs[i][0]]['id']}_{doms[refs[i][0]]['lang']}": {"ent": True, "negdet": True, "exc": False}
               for i in idx if refs[i][1] == 0}
        results[f"t{si}"] = {"cma": {"rows": rows, "ltm": ltm}}
    rows, ltm = ecp.merge_cma(results, n, 12)
    assert [r["orig_idx"] for r in rows] == list(range(n)) and len(ltm) == 12
    results["t0"]["cma"]["rows"].pop()
    with pytest.raises(ecp.ShardError):
        ecp.merge_cma(results, n, 12)


def test_collect_records_detects_duplicates_and_gaps() -> None:
    res = {"a": {"gate": {"s": [{"orig_idx": 0}, {"orig_idx": 1}]}}, "b": {"gate": {"s": [{"orig_idx": 1}, {"orig_idx": 2}]}}}
    with pytest.raises(ecp.ShardError):
        ecp.collect_records(res, "gate", "s", 3)
    res = {"a": {"gate": {"s": [{"orig_idx": 0}]}}, "b": {"gate": {"s": [{"orig_idx": 2}]}}}
    with pytest.raises(ecp.ShardError):
        ecp.collect_records(res, "gate", "s", 3)


def test_build_tasks_shard_and_replicate() -> None:
    sizes = {"sw_val2": 60, "dev": 60}
    nodes = cs.ALL_NODES
    t = ecp.build_tasks(sizes, nodes, run_id="r", config={})
    assert len(t) == 8
    per = {s: sorted(i for task in t for j in task["jobs"] if j["suite"] == s for i in j["indices"]) for s in sizes}
    assert per == {s: list(range(n)) for s, n in sizes.items()}
    t2 = ecp.build_tasks({"sw_val2": 60}, nodes, replicate_cap=5, run_id="r", config={})
    assert all(task["jobs"] == [{"suite": "sw_val2", "indices": [0, 1, 2, 3, 4]}] for task in t2) and len(t2) == 8


# ---------------------------------------------------------------------------------------------
# 6. retry / fallback
# ---------------------------------------------------------------------------------------------
def test_retry_discards_partial_and_recovers() -> None:
    nodes = ["work-pc-2", "work-pc-3", "work-pc-4"]
    tasks = [{"task_id": f"t{i}", "node": n, "jobs": []} for i, n in enumerate(nodes)]
    calls: list[tuple[str, str, int]] = []

    def exec_fn(node: str, task: dict[str, Any], attempt: int) -> dict[str, Any]:
        calls.append((node, task["task_id"], attempt))
        if node == "work-pc-3":
            raise RuntimeError("simulated CUDA error / ssh drop")
        return {"node": node, "task": task["task_id"], "attempt": attempt}

    res, prov = ecp.dispatch_with_retry(tasks, nodes, exec_fn, max_attempts=3, log=lambda m: None)
    assert set(res) == {"t0", "t1", "t2"}
    assert res["t1"]["node"] != "work-pc-3" and res["t1"]["attempt"] == 1
    failed = [p for p in prov if p["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["node"] == "work-pc-3" and failed[0]["attempt_idx"] == 0
    assert ("work-pc-3", "t1", 1) not in calls  # unhealthy node is not reused


def test_retry_gives_up_when_all_nodes_fail() -> None:
    def exec_fn(node: str, task: dict[str, Any], attempt: int) -> dict[str, Any]:
        raise RuntimeError("down")

    with pytest.raises(ecp.ShardError):
        ecp.dispatch_with_retry([{"task_id": "t0", "node": "work-pc-2", "jobs": []}], ["work-pc-2"], exec_fn, log=lambda m: None)


# ---------------------------------------------------------------------------------------------
# 7. fingerprint consistency
# ---------------------------------------------------------------------------------------------
def _res(node: str, **env_over: Any) -> dict[str, Any]:
    env = {"python": "3.11.9", "torch": "2.11.0+cu128", "cuda": "12.8", "cuda_available": True, "gpu": "NVIDIA GeForce RTX 5060 Ti",
           "driver": "570.1", "tf32_matmul": False, "tf32_cudnn": True, "manifest_sha256": "abc", "git_commit": "x",
           "hostname": node, "free_vram_mb": 7400}
    env.update(env_over)
    return {"node": node, "env": env, "config": {"a": 1}, "peak_vram_mb": 5000.0}


@pytest.mark.parametrize("key,val", [("torch", "2.10.0"), ("tf32_matmul", True), ("manifest_sha256", "zzz"), ("driver", "571.0")])
def test_env_fingerprint_mismatch_raises(key: str, val: Any) -> None:
    good = {"a": _res("work-pc-2"), "b": _res("work-pc-3")}
    assert "fingerprint" in ecp.check_consistency(good)
    bad = {"a": _res("work-pc-2"), "b": _res("work-pc-3", **{key: val})}
    with pytest.raises(ecp.ShardError):
        ecp.check_consistency(bad)


def test_peak_vram_limit_enforced() -> None:
    r = {"a": _res("work-pc-2"), "b": _res("work-pc-3")}
    r["b"]["peak_vram_mb"] = 7700.0
    with pytest.raises(ecp.ShardError):
        ecp.check_consistency(r)


def test_ssh_calls_cannot_hang_on_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], dict[str, Any]]] = []

    class _P:
        returncode = 0
        stdout = b""
        stderr = b""

    def fake_run(cmd: list[str], **kw: Any) -> _P:
        seen.append((cmd, kw))
        return _P()

    monkeypatch.setattr(subprocess, "run", fake_run)
    cs.run_ssh("work-pc-3", "echo hi")
    cs.scp_put("work-pc-3", Path(__file__), "x.txt")
    cs.scp_get("work-pc-3", "x.txt", ROOT / "runs" / "cluster" / "_tmp" / "unit" / "x.txt")
    assert len(seen) == 3
    for cmd, kw in seen:
        assert kw.get("stdin") is subprocess.DEVNULL
        assert "ServerAliveInterval=10" in cmd
    assert "-n" in seen[0][0] and "-T" in seen[0][0]
