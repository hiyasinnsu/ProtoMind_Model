#!/bin/bash
# First step: train the character LM on 5 amounts, measure each, then the comparisons. Sequential (one local GPU run at a time).
cd /f/GLM_PROJECT/PROTO_MIND
export PYTHONIOENCODING=utf-8
for spec in "c0.3M 300000" "c1M 1000000" "c3M 3000000" "c10M 10000000" "c_all 1000000000"; do
  set -- $spec
  if [ ! -f runs/first_step/$1/eval.json ]; then
    python train_char_lm.py --chars $2 --out runs/first_step/$1 > runs/first_step/$1.train.log 2>&1
    python analysis/first_step_segmentation.py --model runs/first_step/$1 > runs/first_step/$1.eval.log 2>&1
  fi
  echo "done $1 $(date +%T)"
done
for c in 300000 1000000 3000000 10000000 1000000000; do
  python analysis/first_step_segmentation.py --baselines --chars $c > runs/first_step/baselines_$c.log 2>&1
  echo "done baselines $c $(date +%T)"
done
echo ALL_DONE
