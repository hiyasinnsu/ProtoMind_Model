#!/usr/bin/env bash
# Task 2-7 full 3-seed run (plan: project.md §8.5). One GPU job at a time, 60 s cooldown between jobs.
# Usage (from project root): bash runs/run_full_phase2.sh 42 43 44
# Skips any step whose output checkpoint / eval json already exists (resumable).
# NOTE: last.pt is written every epoch, so move away partially-trained run dirs before resuming.
set -u
cd "$(dirname "$0")/.."
DATA=${DATA:-data_graph/full}
COOL=${COOL:-60}   # local GTX 1660 SUPER thermal cooldown; set COOL=0 on Colab
TAG=${TAG:-}       # run-name suffix, e.g. TAG=_g10
BOTH_FLAGS=${BOTH_FLAGS:-}  # flags for BOTH models (fairness), e.g. "--sum-agg"
PM_FLAGS=${PM_FLAGS:-}      # ProtoMindV2-only flags, e.g. "--induct-pool minmax"
SESS_FLAGS=${SESS_FLAGS:-}  # Stage B-only flags, e.g. "--noise-p 0.5 --noise-kinds jitter"
BASE_FLAGS=${BASE_FLAGS:-}  # Baseline-only flags (counterpart of a ProtoMindV2-only component, e.g. "--deg-reserve all")
SKIP_BASELINE=${SKIP_BASELINE:-0}  # 1 = baseline already trained/evaluated elsewhere
PY="python -X utf8"

step() {  # step <done-marker-file> <log> <cmd...>
  local marker=$1 log=$2; shift 2
  if [ -f "$marker" ]; then echo "[skip] $marker"; return 0; fi
  echo "[run ] $(date +%H:%M:%S) $*"
  local t0=$(date +%s)
  "$@" > "$log" 2>&1
  local rc=$?
  echo "[done] rc=$rc sec=$(( $(date +%s) - t0 )) -> $log"
  sleep $COOL
  return $rc
}

for SEED in "$@"; do
  B=runs/p2_full_baseline${TAG}_s$SEED
  P=runs/p2_full_protomind_ep${TAG}_s$SEED
  S=runs/p2_full_protomind_sess${TAG}_s$SEED
  if [ "$SKIP_BASELINE" != "1" ]; then
  step $B/last.pt $B.log $PY train_phase2.py --model baseline_graph --stage episode --data-dir $DATA --out-dir $B --epochs 26 --seed $SEED $BOTH_FLAGS $BASE_FLAGS || exit 1
  step $B/eval_phase2.json ${B}_eval.log $PY evaluate_phase2.py --ckpt $B/best.pt --data-dir $DATA --json-out $B/eval_phase2.json || exit 1
  fi
  step $P/last.pt $P.log $PY train_phase2.py --model protomind_v2 --stage episode --data-dir $DATA --out-dir $P --epochs 26 --seed $SEED $BOTH_FLAGS $PM_FLAGS || exit 1
  step $P/eval_phase2.json ${P}_eval.log $PY evaluate_phase2.py --ckpt $P/best.pt --data-dir $DATA --json-out $P/eval_phase2.json || exit 1
  step $S/last.pt $S.log $PY train_phase2.py --model protomind_v2 --stage session --data-dir $DATA --init-ckpt $P/best.pt --out-dir $S --seed $SEED --mem-decay-init -2.25 --read-gate-weight 0.5 $SESS_FLAGS || exit 1
  step $S/eval_last.json ${S}_eval_last.log $PY evaluate_phase2.py --ckpt $S/last.pt --data-dir $DATA --json-out $S/eval_last.json || exit 1
  step $S/eval_best.json ${S}_eval_best.log $PY evaluate_phase2.py --ckpt $S/best.pt --data-dir $DATA --no-lora --json-out $S/eval_best.json || exit 1
done
echo "ALL DONE $(date +%H:%M:%S)"
