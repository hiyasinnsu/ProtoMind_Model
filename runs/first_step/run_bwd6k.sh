#!/bin/bash
# Backward models (6,000 updates) for the 5 amounts, then the two-direction measurement against the forward ones.
cd /f/GLM_PROJECT/PROTO_MIND
export PYTHONIOENCODING=utf-8
for spec in "0.3M 300000" "1M 1000000" "3M 3000000" "10M 10000000" "_all 1000000000"; do
  set -- $spec
  if [ ! -f runs/first_step/b_c$1/train_info.json ]; then
    python train_char_lm.py --chars $2 --out runs/first_step/b_c$1 --reverse > runs/first_step/b_c$1.train.log 2>&1
  fi
  python analysis/first_step_segmentation.py --model runs/first_step/c$1 --bwd runs/first_step/b_c$1 > runs/first_step/two_c$1.log 2>&1
  echo "done $1 $(date +%T)"
done
echo ALL_DONE
