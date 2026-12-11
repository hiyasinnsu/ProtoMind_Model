"""Run several independent `train_speech_realizer.py` jobs in parallel on cluster nodes and pull the artifacts home.

Each job = (node, name, extra args). Data/code must already be synced (`cluster_sync.py sync`).
Artifacts (best checkpoint, report/history/dev samples, stdout log) are copied to `runs/speech_realizer_v3f/<name>/` on the
Home PC and SHA-256 verified against the remote file, so the work PCs can be powered off at any time afterwards.

  python scripts/train_cluster_parallel.py --jobs configs.json            # jobs: [{"node","name","args":[...]}]
  python scripts/train_cluster_parallel.py --smoke work-pc-2 --data data_jpn_v2/speech_realizer_v3f_train.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cluster_sync import REMOTE_PY, REMOTE_ROOT, run_ssh, scp_get, validate_hosts  # noqa: E402

PULL_FILES = ("speech_realizer.pt", "report.json", "history.json", "dev_samples.json")


def sha256_local(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def remote_train_cmd(name: str, args: list[str], out_root: str) -> str:
    return "Set-Location " + REMOTE_ROOT + "; " + " ".join(
        [REMOTE_PY, "-X", "utf8", "-u", f"{REMOTE_ROOT}\\scripts\\train_speech_realizer.py",
         "--out-dir", f"{out_root.replace('/', chr(92))}\\{name}", *args])


def run_job(job: dict, out_root: str, timeout: float) -> dict:
    node, name = validate_hosts([job["node"]])[0], job["name"]
    local_dir = ROOT / out_root / name
    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rc, out, err = run_ssh(node, remote_train_cmd(name, job["args"], out_root), timeout=timeout)
    (local_dir / "train_stdout.log").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8")
    res: dict = {"node": node, "name": name, "rc": rc, "train_s": round(time.time() - t0, 1), "pulled": {}}
    for fn in PULL_FILES:
        rel = f"{out_root}/{name}/{fn}"
        try:
            scp_get(node, rel, local_dir / fn)
        except Exception as e:  # noqa: BLE001
            res["pulled"][fn] = f"MISSING: {e!r}"[:200]
            continue
        rc2, o2, _ = run_ssh(node, f"(Get-FileHash {REMOTE_ROOT}\\{rel.replace('/', chr(92))} -Algorithm SHA256).Hash.ToLower()", timeout=120)
        remote_sha = o2.strip().splitlines()[-1].strip() if o2.strip() else ""
        local_sha = sha256_local(local_dir / fn)
        res["pulled"][fn] = {"sha256": local_sha, "verified": remote_sha == local_sha}
    return res


def vram_sampler(node: str, stop: threading.Event, samples: list[int]) -> None:
    while not stop.is_set():
        try:
            rc, o, _ = run_ssh(node, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", timeout=30)
            if o.strip():
                samples.append(int(o.strip().splitlines()[-1].strip()))
        except Exception:  # noqa: BLE001
            pass
        stop.wait(3.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="")
    ap.add_argument("--out-root", default="runs/speech_realizer_v3f")
    ap.add_argument("--timeout", type=float, default=3300.0)
    ap.add_argument("--smoke", default="", help="node for a short VRAM smoke run")
    ap.add_argument("--data", default="data_jpn_v2/speech_realizer_v3f_train.jsonl")
    a = ap.parse_args()
    if a.smoke:
        node = validate_hosts([a.smoke])[0]
        stop, samples = threading.Event(), []
        th = threading.Thread(target=vram_sampler, args=(node, stop, samples), daemon=True)
        th.start()
        job = {"node": node, "name": "_smoke", "args": ["--data", a.data, "--epochs", "1", "--max-wall-sec", "60", "--eval-every", "9999",
                                                    "--dev-limit", "20", "--batch", "2", "--grad-accum", "8", "--bf16", "--version", "3",
                                                    "--max-out", "56", "--seed", "1"]}
        res = run_job(job, "runs/speech_realizer_v3f", 600)
        stop.set()
        th.join(timeout=5)
        res["vram_used_mib_samples"] = samples
        res["vram_peak_mib"] = max(samples) if samples else None
        print(json.dumps(res, indent=1))
        return
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    results = []
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {ex.submit(run_job, j, a.out_root, a.timeout): j for j in jobs}
        for f in cf.as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"node": futs[f]["node"], "name": futs[f]["name"], "error": repr(e)[:400]}
            results.append(r)
            print(json.dumps(r, ensure_ascii=True), flush=True)
    (ROOT / a.out_root / "cluster_train_summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
