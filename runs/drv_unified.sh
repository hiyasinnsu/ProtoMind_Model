#!/usr/bin/env bash
cd /content/pm || exit 1
export PYTHONUNBUFFERED=1
echo "=== START $(date) ==="
nvidia-smi
python3 train_char_lm.py --curriculum docs/curriculum_g3.json --model-type protomind \
  --d-model 384 --n-layers 8 --n-heads 6 --ctx 256 --batch 64 --steps 25000 \
  --lr 8e-4 --eval-every 1000 --bf16 --out runs/stage2_pm_l4
rc=$?
echo "[done] stage2 rc=$rc"
if [ "$rc" -ne 0 ]; then
  echo "[done] rc=$rc"
  exit $rc
fi
python3 train_stage4_dialogue.py --init-from runs/stage2_pm_l4 \
  --steps 4000 --batch 32 --lr 2e-4 --eval-every 250 --max-docs-per-source 1500 \
  --bf16 --out runs/stage4_pm_l4
rc=$?
echo "[done] stage4 rc=$rc"
if [ "$rc" -ne 0 ]; then
  echo "[done] rc=$rc"
  exit $rc
fi
echo "ALL DONE $(date)"
