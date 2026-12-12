"""Colab L4 driver for Step 3A (B)-1: matcher learning curve from dialogue-experience bags (control + sizes),
bundle -> upload -> background train (sequential runs) -> collect -> stop VM.

The VM is ALWAYS stopped in `finally`, then `colab sessions` / `colab usage` are recorded so that `0.00/hr` and
`Active assignments: 0` can be confirmed. Sealed evaluation files are never bundled (checked by path marker).

Usage:
  python scripts/colab_train_matcher_b1.py --session s3a_b1_l4_1 --sizes 0,100,200,400,800 [--max-wall-h 2.6]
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
NEW = [f"{D}/nli_mix_v1.jsonl", f"{D}/atomic_match_raw.jsonl", f"{D}/atomic_match_contrast_raw.jsonl",
       f"{D}/atomic_match_v4_raw.jsonl", f"{D}/atomic_match_v4b_raw.jsonl", f"{D}/atomic_match_v4c_raw.jsonl",
       f"{D}/atomic_match_v4d_verified.jsonl", f"{D}/atomic_match_v4e_runtime_aug.jsonl", f"{D}/small_world_cal.jsonl",
       "runs/cross_matcher_v4/v3b_forms.json", "runs/cross_matcher_v4/frozen_orig_dev.json",
       "runs/cross_matcher_v4/frozen_orig_dev.json.sha256", "runs/step3a_b1/dialogue_bags.jsonl",
       "runs/reading_extractor_v3b/reading_extractor.pt"]
MODEL_DIR = "runs/stage8_pm_v7_2_s2c"
MODEL_FILES = ["model.pt", "model_config.json", "embedder.pt", "metacog.pt", "dynamic_unit_tokenizer.json", "concept_jepa.pt",
               "concept_jepa_config.json", "neural_extractor.pt", "neural_extractor_config.json", "lang_stats.json",
               "epistemic_gate_step3a.pt", "core/ltm.json", "core/registry.json"]
INIT = "runs/cross_matcher_v4_iter5/atomic_matcher.pt"
SEALED = ("small_world_val3", "small_world_val4", "meta_eval_v1", "sealed_results")
CHUNK = 60 * 1024 * 1024
REMOTE = "/content/pm"
COMMON_ARGS = ("--model-dir runs/stage8_pm_v7_2_s2c --layers 7,8,9,10 --r 16 --alpha 32 --batch 16 --stage-a-steps 0 "
               "--stage-b-epochs 2 --nli-mix data_jpn_v2/nli_mix_v1.jsonl --max-premise 96 --hard-neg-k 3 --hard-neg-pool 16 "
               "--reading-extractor runs/reading_extractor_v3b/reading_extractor.pt --nli-mix-b 0.15 --n-random-neg 3 --lr-b 3e-05 --n-match 5 --family-key subject "
               "--extra-raw data_jpn_v2/atomic_match_v4_raw.jsonl,data_jpn_v2/atomic_match_v4b_raw.jsonl,"
               "data_jpn_v2/atomic_match_v4c_raw.jsonl,data_jpn_v2/atomic_match_v4d_verified.jsonl,"
               "data_jpn_v2/atomic_match_v4e_runtime_aug.jsonl --v3b-forms runs/cross_matcher_v4/v3b_forms.json "
               "--old-review-ratio 0.35 --frozen-dev runs/cross_matcher_v4/frozen_orig_dev.json "
               "--adapt-dev-prefixes cv4g,cv4h,cv4c --ovm-select-clauses 80 --ovm-clauses 240 --bf16 --seed 20261213 "
               "--init-from runs/cross_matcher_v4_iter5/atomic_matcher.pt --dialogue-bags runs/step3a_b1/dialogue_bags.jsonl")
TRAIN_ARGS = "--max-b-steps {STEPS} --eval-every {STEPS} --max-wall-s 1500"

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
log = open("/content/b1.log", "a", buffering=1)
log.write(f"[worker] extracted {{time.time()-t0:.1f}}s\n")
res = {{"rc": {{}}}}
for n in [int(x) for x in "{SIZES}".split(",")]:
    od = f"runs/step3a_b1/m_b{n}"
    # n == 0 is the control: the same extra steps with no dialogue bags (bag weight 0 keeps the bag dev report)
    extra = f"--bag-limit {n} --bag-weight {'0' if n == 0 else '1'} --bags-per-step {'1' if n == 0 else '2'}"
    cmd = f"python scripts/train_cross_matcher.py {COMMON} {TRAIN} {extra} --out-dir {od}"
    log.write("[worker] train: " + cmd + "\n")
    res["rc"][str(n)] = subprocess.call(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT)
    json.dump(res, open("/content/progress_b1.json", "w"))
files = {{}}
for d in glob.glob("runs/step3a_b1/m_b*"):
    for p in sorted(glob.glob(d + "/*")):
        if os.path.isfile(p):
            files[p] = {{"size": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}}
res["files"] = files
res["elapsed_s"] = round(time.time() - t0, 1)
json.dump(res, open("/content/done_b1.json", "w"), indent=1)
log.write(f"[worker] FINISHED {{res}}\n")
'''


STEPS_BOX = [300]
SIZES_BOX = ["0,100,200,400,800"]


def render_worker() -> str:
    w = WORKER
    for k, v in {"REMOTE": REMOTE, "COMMON": COMMON_ARGS, "TRAIN": TRAIN_ARGS.replace("{STEPS}", str(STEPS_BOX[0])), "SIZES": SIZES_BOX[0], "INIT": INIT}.items():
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
    tmp = ROOT / "runs" / "step3a_b1" / "_exec_tmp.py"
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
    tar_p = work / "bundle_b1.tar"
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
    ap.add_argument("--session", default="s3a_b1_l4_1")
    ap.add_argument("--max-wall-h", type=float, default=2.6)
    ap.add_argument("--sizes", default="0,100,200,400,800")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--work", default=str(Path.home() / "AppData/Local/Temp/claude/s/522003608265/scratchpad/b1_bundle"))
    a = ap.parse_args()
    STEPS_BOX[0] = int(a.steps)
    SIZES_BOX[0] = str(a.sizes)
    out_dir = ROOT / "runs" / "step3a_b1"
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
        wk = work / "_worker_b1.py"
        wk.write_text(render_worker(), encoding="utf-8")
        rc, out = sh(["colab", "upload", "-s", a.session, str(wk), "/content/_worker_b1.py"], timeout=300)
        if rc != 0:
            raise RuntimeError("worker upload failed")
        cexec(a.session, "import subprocess;subprocess.Popen(['python','/content/_worker_b1.py'],stdin=subprocess.DEVNULL,"
                         "stdout=open('/content/worker_boot.log','w'),stderr=subprocess.STDOUT,start_new_session=True);print('launched')", 60)
        log("worker launched")
        done = None
        while True:
            time.sleep(120)
            if time.time() - t_alloc > a.max_wall_h * 3600:
                log("HARD WALL reached; collecting what exists")
                break
            try:
                o = cexec(a.session, "import os,subprocess\nprint(subprocess.run('tail -n 3 /content/b1.log /content/worker_boot.log',shell=True,capture_output=True,text=True).stdout[-900:])\n"
                                     "print('DONE' if os.path.exists('/content/done_b1.json') else 'RUNNING')", 90, tries=2)
            except RuntimeError as e:
                log(f"poll failed: {e}")
                continue
            log("poll: " + " | ".join(o.strip().splitlines()[-4:])[-500:])
            if "DONE" in o.strip().splitlines()[-1]:
                dj = work / "done_b1.json"
                sh(["colab", "download", "-s", a.session, "/content/done_b1.json", str(dj)], 300)
                done = json.loads(dj.read_text(encoding="utf-8"))
                break
        sh(["colab", "download", "-s", a.session, "/content/b1.log", str(out_dir / "colab_train.log")], 300)
        files = (done or {}).get("files") or {}
        if not files:
            o = cexec(a.session, "import glob;print('\\n'.join(glob.glob('/content/pm/runs/step3a_b1/m_b*/*')))", 90)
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
            (out_dir / "done_b1.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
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
