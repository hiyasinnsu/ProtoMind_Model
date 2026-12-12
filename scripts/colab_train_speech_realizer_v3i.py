"""Colab L4 driver for SpeechRealizer v3i (Step 3A, counterfactual state contrast): bundle -> upload -> background train -> collect -> stop VM.

The VM is ALWAYS stopped in `finally`, then `colab sessions` / `colab usage` are recorded so that `0.00/hr` and
`Active assignments: 0` can be confirmed. Sealed evaluation files are never bundled (checked by path marker).

Usage:
  python scripts/colab_train_speech_realizer_v3i.py --session s3a_sr3i_l4_1 [--max-wall-h 2.0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = "data_jpn_v2"
LEGACY: list[str] = []
NEW = [f"{D}/speech_realizer_v3g_train.jsonl"]
MODEL_DIR = "runs/stage8_pm_v7_2_s2c"
MODEL_FILES = ["model.pt", "model_config.json", "embedder.pt", "metacog.pt", "dynamic_unit_tokenizer.json", "concept_jepa.pt",
               "concept_jepa_config.json", "neural_extractor.pt", "neural_extractor_config.json", "lang_stats.json",
               "epistemic_gate_step3a.pt", "core/ltm.json", "core/registry.json"]
INIT = "runs/speech_realizer_v3g/speech_realizer.pt"
SEALED = ("small_world_val3", "meta_eval_v1", "sealed_results")
CHUNK = 60 * 1024 * 1024
REMOTE = "/content/pm"
COMMON_ARGS = "--version 3 --max-out 56 --dev-limit 0 --bf16 --layers 2,3,4,5,6,7,8,9,10"
TRAIN_ARGS = (f"--data {NEW[0]} --init-from {INIT} --lr 3e-5 --lr-schedule cosine --warmup-frac 0.08 --epochs 1 "
              f"--eval-every 100 --save-every-eval --max-wall-sec 2400 --state-contrast 0.5 --state-contrast-margin 0.3")

WORKER = r'''
import hashlib, json, os, subprocess, sys, tarfile, time, glob
t0 = time.time()
os.chdir("/content")
with open("/content/bundle.tar", "wb") as out:
    for p in sorted(glob.glob("/content/chunks/part_*")):
        out.write(open(p, "rb").read())
os.makedirs("{REMOTE}", exist_ok=True)
with tarfile.open("/content/bundle.tar") as tf:
    tf.extractall("{REMOTE}")
os.remove("/content/bundle.tar")
os.chdir("{REMOTE}")
log = open("/content/sr3i.log", "a", buffering=1)
log.write(f"[worker] extracted {{time.time()-t0:.1f}}s\n")
res = {"rc": None}
cmd = "python scripts/train_speech_realizer.py {COMMON} {TRAIN} --out-dir runs/speech_realizer_v3i"
log.write("[worker] train: " + cmd + "\n")
res["rc"] = subprocess.call(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
files = {{}}
for d in ("runs/speech_realizer_v3i",):
    for p in sorted(glob.glob(d + "/*")):
        if os.path.isfile(p):
            files[p] = {{"size": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}}
res["files"] = files
res["elapsed_s"] = round(time.time() - t0, 1)
json.dump(res, open("/content/done_sr3i.json", "w"), indent=1)
log.write(f"[worker] FINISHED {{res}}\n")
'''


def render_worker() -> str:
    w = WORKER
    for k, v in {"REMOTE": REMOTE, "COMMON": COMMON_ARGS, "TRAIN": TRAIN_ARGS, "NEWD": ",".join(NEW), "INIT": INIT}.items():
        w = w.replace("{" + k + "}", v)
    return w.replace("{{", "{").replace("}}", "}")


def sh(args: list[str], timeout: float, check: bool = False) -> tuple[int, str]:
    try:
        p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        if check and p.returncode != 0:
            raise RuntimeError(f"{args[:3]} rc={p.returncode}: {out[-800:]}")
        return p.returncode, out
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def cexec(session: str, code: str, timeout: float = 120, tries: int = 3) -> str:
    tmp = ROOT / "runs" / "speech_realizer_v3i" / "_exec_tmp.py"
    tmp.write_text(code, encoding="utf-8")
    last = ""
    for i in range(tries):
        rc, out = sh(["colab", "exec", "-s", session, "-f", str(tmp), "--timeout", str(int(timeout))], timeout=timeout + 60)
        if rc == 0:
            return out
        last = out
        time.sleep(5 + 5 * i)
    raise RuntimeError(f"exec failed: {last[-600:]}")


def build_bundle(work: Path) -> list[Path]:
    files = [*LEGACY, *NEW, INIT, "config.py"] + [f"{MODEL_DIR}/{m}" for m in MODEL_FILES]
    for base in ("models", "scripts", "env_graph"):
        files += [str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / base).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".json", ".txt")
                  and p.stat().st_size < 20 * 1024 * 1024 and not any(m in p.name.lower() for m in SEALED)]
    bad = [f for f in files if any(m in f.lower() for m in SEALED)]
    if bad:
        raise RuntimeError(f"sealed file in bundle: {bad[:5]}")
    tar_p = work / "bundle_sr3i.tar"
    with tarfile.open(tar_p, "w") as tf:
        for f in sorted(set(files)):
            tf.add(ROOT / f, arcname=f)
    chunks = []
    with tar_p.open("rb") as fh:
        i = 0
        while True:
            b = fh.read(CHUNK)
            if not b:
                break
            cp = work / f"part_{i:03d}"
            cp.write_bytes(b)
            chunks.append(cp)
            i += 1
    tar_p.unlink()
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="s3a_sr3i_l4_1")
    ap.add_argument("--max-wall-h", type=float, default=2.0)
    ap.add_argument("--work", default=str(Path.home() / "AppData/Local/Temp/claude/s/522003608265/scratchpad/sr3i_bundle"))
    a = ap.parse_args()
    out_dir = ROOT / "runs" / "speech_realizer_v3i"
    out_dir.mkdir(parents=True, exist_ok=True)
    logp = out_dir / "colab_driver.log"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with logp.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    for old in work.glob("part_*"):
        old.unlink()
    chunks = build_bundle(work)
    log(f"bundle: {len(chunks)} chunks, {sum(c.stat().st_size for c in chunks)/1e9:.2f} GB")
    log("usage before: " + sh(["colab", "usage"], 90)[1].strip().splitlines()[-3])
    t_alloc = None
    try:
        rc, out = sh(["colab", "new", "-s", a.session, "--gpu", "L4"], timeout=600)
        log(f"new rc={rc}: {out.strip()[-300:]}")
        if rc != 0:
            raise RuntimeError("allocation failed")
        t_alloc = time.time()
        time.sleep(5)
        log("gpu: " + cexec(a.session, "import torch,os;os.makedirs('/content/chunks',exist_ok=True);print(torch.cuda.get_device_name(0))", 140).strip()[-200:])
        t_up = time.time()
        for i, c in enumerate(chunks):
            for k in range(3):
                rc, out = sh(["colab", "upload", "-s", a.session, str(c), f"/content/chunks/{c.name}"], timeout=600)
                if rc == 0:
                    break
                log(f"upload retry {c.name}: {out[-200:]}")
                time.sleep(5)
            else:
                raise RuntimeError(f"upload failed {c.name}")
            if i % 6 == 5:
                cexec(a.session, "print('hb')", 60)
        log(f"uploaded {len(chunks)} chunks in {time.time()-t_up:.0f}s")
        wk = work / "_worker_sr3i.py"
        wk.write_text(render_worker(), encoding="utf-8")
        rc, out = sh(["colab", "upload", "-s", a.session, str(wk), "/content/_worker_sr3i.py"], timeout=300)
        if rc != 0:
            raise RuntimeError("worker upload failed")
        cexec(a.session, "import subprocess;subprocess.Popen(['python','/content/_worker_sr3i.py'],stdin=subprocess.DEVNULL,"
                         "stdout=open('/content/worker_boot.log','w'),stderr=subprocess.STDOUT,start_new_session=True);print('launched')", 60)
        log("worker launched")
        done = None
        while True:
            time.sleep(120)
            if time.time() - t_alloc > a.max_wall_h * 3600:
                log("HARD WALL reached; collecting what exists")
                break
            try:
                o = cexec(a.session, "import os,subprocess\nprint(subprocess.run('tail -n 3 /content/sr3i.log /content/worker_boot.log',shell=True,capture_output=True,text=True).stdout[-900:])\n"
                                     "print('DONE' if os.path.exists('/content/done_sr3i.json') else 'RUNNING')", 90, tries=2)
            except RuntimeError as e:
                log(f"poll failed: {e}")
                continue
            log("poll: " + " | ".join(o.strip().splitlines()[-4:])[-500:])
            if "DONE" in o.strip().splitlines()[-1]:
                dj = work / "done_sr3i.json"
                sh(["colab", "download", "-s", a.session, "/content/done_sr3i.json", str(dj)], 300)
                done = json.loads(dj.read_text(encoding="utf-8"))
                break
        sh(["colab", "download", "-s", a.session, "/content/sr3i.log", str(out_dir / "colab_train.log")], 300)
        files = (done or {}).get("files") or {}
        if not files:
            o = cexec(a.session, "import glob;print('\\n'.join(p for d in ('speech_realizer_v3i',) for p in glob.glob('/content/pm/runs/'+d+'/*')))", 90)
            files = {p.replace("/content/pm/", ""): None for p in o.split() if p.startswith("/content/pm/runs/")}
        for rel, meta in files.items():
            dst = ROOT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            for k in range(3):
                sh(["colab", "download", "-s", a.session, f"{REMOTE}/{rel}", str(dst)], 900)
                ok = dst.exists() and (meta is None or hashlib.sha256(dst.read_bytes()).hexdigest() == meta["sha256"])
                if ok:
                    break
            log(f"collected {rel} ok={ok}")
        if done:
            (out_dir / "done_sr3i.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    finally:
        rc, out = sh(["colab", "stop", "-s", a.session], 300)
        log(f"stop rc={rc}: {out.strip()[-200:]}")
        time.sleep(20)
        log("sessions: " + sh(["colab", "sessions"], 90)[1].strip()[-200:])
        log("usage after: " + " / ".join(sh(["colab", "usage"], 90)[1].strip().splitlines()[-3:]))
        if t_alloc:
            log(f"alloc wall {(time.time()-t_alloc)/3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
