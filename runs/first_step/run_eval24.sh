#!/bin/bash
# Two-direction measurement of the 24,000-update models (fetched from Colab). Skips pairs already measured or not fetched yet.
cd /f/GLM_PROJECT/PROTO_MIND
export PYTHONIOENCODING=utf-8
for n in c3M c10M c_all dev_all; do
  f=runs/first_step/f24_$n; b=runs/first_step/b24_$n; o=runs/first_step/two24_$n.json
  [ -f $o ] && continue
  [ -f $f/model.pt ] && [ -f $b/model.pt ] && [ -f $f/train_info.json ] && [ -f $b/train_info.json ] || { echo "skip $n"; continue; }
  python analysis/first_step_segmentation.py --model $f --bwd $b --out $o > runs/first_step/two24_$n.log 2>&1
  echo "done $n $(date +%T)"
done
