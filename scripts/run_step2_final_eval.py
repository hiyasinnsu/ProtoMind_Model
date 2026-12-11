"""Pre-registered runner for Step 2 rehearsal reproduction and one-shot sealed measurement.

Reads no sealed dataset/result rows; only verifies asset/dataset SHA-256 digests, invokes the
official evaluation scripts with exact pre-registered pure-greedy flags, and lets aggregate
metrics flow to stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROTOMIND_DIR = "runs/stage8_pm_v7_2_s2c"
READING_EXTRACTOR = "runs/reading_extractor_v4v/ckpt_step_2770.pt"
ATOMIC_MATCHER = "runs/cross_matcher_v4_iter5/atomic_matcher.pt"
SPEECH_REALIZER = "runs/speech_realizer_v3e/speech_realizer.pt"
MORPH_PARADIGMS = "runs/morph/morph_paradigms.json"
MIN_CONFIDENCE = "0.70"

ASSET_SHA256: dict[str, str] = {
    f"{PROTOMIND_DIR}/model.pt": "e23beff01469dfb5ba5cc2f485e4639027c2e675438a1083d4dd5c3003834557",
    f"{PROTOMIND_DIR}/embedder.pt": "e7cdae83ca479c11a037670f66ec406d6f1c3cddf1b867d3280336da37cc85c6",
    f"{PROTOMIND_DIR}/projector.pt": "76a4e5370bf1c340abd9db889f71c6754067de5c529877cb622bfe327eaa9d64",
    f"{PROTOMIND_DIR}/metacog.pt": "562ee1fd31a7194bee84aafaa990edfac9f67754412b72db33fde96b0bf29e19",
    f"{PROTOMIND_DIR}/dynamic_unit_tokenizer.json": "b4859ab86f78f4c263f47ea55679d91605f632804601279b0c5fb28e06a6effa",
    READING_EXTRACTOR: "d179177d992b891fee05d42d43fe4565edcde89ba4d50ee167496f34acc12317",
    ATOMIC_MATCHER: "454f57dc4f0dbce65426a8af2f85bcd53b577f2f5b7f47e8f17b023224007836",
    SPEECH_REALIZER: "a03f0ce9aff8d1dc1db0df3d6d1034abe2af708e6b1a737ed08e2eaaa2f1f17e",
    MORPH_PARADIGMS: "6a51710d809ad8bdedf6fc22ec344820974a68ac6c7bbf7d3f75df9a962935d3",
}

SW_VAL3_SHA256 = "33a412f50146143ce94538132a248d8517a7b40df52512df5bc3f1e0d1c47282"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assets() -> None:
    for rel, want in ASSET_SHA256.items():
        got = sha256_file(ROOT / rel)
        if got != want:
            raise SystemExit(f"Asset SHA-256 mismatch for {rel}: {got} != {want}")
    print(f"[verify] All {len(ASSET_SHA256)} pre-registered assets match SHA-256.", flush=True)


def verify_clean_models_git() -> None:
    cp = subprocess.run(["git", "diff", "--name-only", "models/"], cwd=str(ROOT), capture_output=True, text=True, check=True)
    if cp.stdout.strip():
        raise SystemExit(f"Refusing to run with uncommitted changes in models/:\n{cp.stdout.strip()}")
    print("[verify] git diff models/ is clean against HEAD.", flush=True)


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("OPENCODE_API_KEY", None)
    return env


def run_step(cmd: list[str], env: dict[str, str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if rc != 0:
        raise SystemExit(f"Command failed (rc={rc}): {' '.join(cmd)}")


def common_model_flags() -> list[str]:
    return [
        "--protomind-dir", PROTOMIND_DIR,
        "--matcher", ATOMIC_MATCHER,
        "--min-confidence", MIN_CONFIDENCE,
        "--mode", "hybrid",
        "--reading-extractor", READING_EXTRACTOR,
        "--morph-paradigms", MORPH_PARADIGMS,
        "--speech-realizer", SPEECH_REALIZER,
    ]


def run_rehearsal(env: dict[str, str]) -> None:
    sw_out = ROOT / "runs/meta_v1/sw_val2_step2_rehearsal.json"
    sw_ref = "runs/meta_v1/sw_val2_step2b2_v4v_m4i5.json"
    run_step(
        [sys.executable, "-X", "utf8", "scripts/eval_small_world_meta.py",
         "--data", "data_jpn_v2/small_world_val2.jsonl", *common_model_flags(),
         "--baseline-json", sw_ref, "--out", str(sw_out)],
        env,
    )
    sw_doc = json.loads(sw_out.read_text(encoding="utf-8"))
    sw_ov = sw_doc["vs_baseline"]["overall"]
    assert sw_ov["new"] == 34 and sw_ov["only_new"] == 0 and sw_ov["only_base"] == 0, f"sw_val2 rehearsal mismatch: {sw_ov}"

    dev_out = ROOT / "runs/meta_v1/dev_step2_rehearsal.json"
    dev_ref = "runs/meta_v1/dev_step2b2_v4v_m4i5.json"
    run_step(
        [sys.executable, "-X", "utf8", "analysis/eval_meta_v1.py",
         "--split", "dev", "--shallow-check", "--backend", "protomind", "--calibrator", "",
         *common_model_flags(), "--baseline-json", dev_ref, "--out", str(dev_out)],
        env,
    )
    dev_doc = json.loads(dev_out.read_text(encoding="utf-8"))
    dev_ov = dev_doc["vs_baseline"]["overall"]
    assert dev_ov["new"] == 46 and dev_ov["only_new"] == 0 and dev_ov["only_base"] == 0, f"dev rehearsal mismatch: {dev_ov}"
    print("[rehearsal] EXACT REPRODUCTION VERIFIED (+0/-0 on sw_val2 34/60 and dev 46/60).", flush=True)


def run_sealed(env: dict[str, str]) -> None:
    sealed_dir = ROOT / "runs/sealed_results"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    got_sw3 = sha256_file(ROOT / "data_jpn_v2/small_world_val3.jsonl")
    if got_sw3 != SW_VAL3_SHA256:
        raise SystemExit(f"sw_val3 SHA-256 mismatch: {got_sw3} != {SW_VAL3_SHA256}")

    for sp in ("heldout", "alt"):
        run_step(
            [sys.executable, "-X", "utf8", "analysis/eval_meta_v1.py", "--split", sp, "--allow-sealed", "--check-only"],
            env,
        )

    sw3_out = sealed_dir / "sw_val3_step2_final_v4v_m4i5_sr3e.json"
    run_step(
        [sys.executable, "-X", "utf8", "scripts/eval_small_world_meta.py",
         "--data", "data_jpn_v2/small_world_val3.jsonl", *common_model_flags(),
         "--out", str(sw3_out)],
        env,
    )
    for sp, fname in (
        ("heldout", "meta_eval_v1_heldout_step2_final_v4v_m4i5_sr3e.json"),
        ("alt", "meta_eval_v1_alt_step2_final_v4v_m4i5_sr3e.json"),
    ):
        run_step(
            [sys.executable, "-X", "utf8", "analysis/eval_meta_v1.py",
             "--split", sp, "--allow-sealed", "--backend", "protomind", "--calibrator", "",
             *common_model_flags(), "--out", str(sealed_dir / fname)],
            env,
        )
    print("[sealed] Completed all 3 sealed runs (aggregate metrics printed above; files remain sealed).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("rehearsal", "sealed"))
    ap.add_argument("--skip-git-check", action="store_true")
    args = ap.parse_args()
    verify_assets()
    if not args.skip_git_check:
        verify_clean_models_git()
    env = clean_env()
    if args.mode == "rehearsal":
        run_rehearsal(env)
    else:
        run_sealed(env)


if __name__ == "__main__":
    main()
