#!/usr/bin/env bash
s=$1; P=runs/p2_full_protomind_ep_g25c_s$s
echo "[run ] $(date +%H:%M:%S) stage A $s"
python -X utf8 train_phase2.py --model protomind_v2 --stage episode --data-dir data_graph/full --out-dir $P --epochs 26 --seed $s --sum-agg --edge-aux graph --noise-p 0.5 --noise-kinds jitter --induct-pool minmax --noise-attr --noise-attr-start-epoch 14 --noise-start-epoch 14 > $P.log 2>&1
echo "[done] rc=$? stage A"
python -X utf8 evaluate_phase2.py --ckpt $P/best.pt --data-dir data_graph/full --json-out $P/eval_phase2.json > ${P}_eval.log 2>&1
echo "[done] rc=$? eval"
echo "ALL DONE $(date +%H:%M:%S)"
