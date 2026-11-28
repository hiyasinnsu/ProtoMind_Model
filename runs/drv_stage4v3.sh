#!/usr/bin/env bash
cd /content/pm || exit 1
export PYTHONUNBUFFERED=1
echo "=== START STAGE4 V3 $(date) ==="
nvidia-smi
python3 train_stage4_dialogue.py --init-from runs/stage2_pm_l4 \
  --steps 3000 --batch 32 --lr 2.5e-4 --eval-every 200 --max-docs-per-source 1500 \
  --bf16 --out runs/stage4_pm_l4_v3
rc=$?
echo "[done] rc=$rc"
if [ "$rc" -ne 0 ]; then
  exit $rc
fi
echo "ALL DONE $(date)"
