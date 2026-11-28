#!/usr/bin/env bash
cd /content/pm || exit 1
export PYTHONUNBUFFERED=1
echo "=== START STAGE4 V2 $(date) ==="
nvidia-smi
python3 train_stage4_dialogue.py --init-from runs/stage2_pm_l4 \
  --steps 6000 --batch 32 --lr 3e-4 --eval-every 300 --max-docs-per-source 1500 \
  --bf16 --out runs/stage4_pm_l4_v2
rc=$?
echo "[done] rc=$rc"
if [ "$rc" -ne 0 ]; then
  exit $rc
fi
echo "ALL DONE $(date)"
