set -x
cd /f/GLM_PROJECT/PROTO_MIND
export PYTHONUTF8=1
PYTHONHASHSEED=0 timeout 3000 python -X utf8 evaluate_v3_stage5.py > runs/p12v3_stage5.log 2>&1
PYTHONHASHSEED=0 timeout 3000 python -X utf8 evaluate_v3_stage6.py > runs/p12v3_stage6.log 2>&1
cp runs/p12v3_stage6_summary.json runs/p12v3_stage6_summary_s0.json
PYTHONHASHSEED=0 timeout 3500 python -X utf8 evaluate_v3_stage7.py > runs/p12v3_stage7.log 2>&1
cp runs/p12v3_stage2_summary.json runs/p12v3_stage2_summary_s0.json
cp runs/p12v3_stage3_summary.json runs/p12v3_stage3_summary_s0.json
PYTHONHASHSEED=1 timeout 2400 python -X utf8 evaluate_v3_stage2.py > runs/p12v3_stage2_s1.log 2>&1
cp runs/p12v3_stage2_summary.json runs/p12v3_stage2_summary_s1.json
PYTHONHASHSEED=1 timeout 3000 python -X utf8 evaluate_v3_stage3.py > runs/p12v3_stage3_s1.log 2>&1
cp runs/p12v3_stage3_summary.json runs/p12v3_stage3_summary_s1.json
PYTHONHASHSEED=1 timeout 3000 python -X utf8 evaluate_v3_stage6.py > runs/p12v3_stage6_s1.log 2>&1
cp runs/p12v3_stage6_summary.json runs/p12v3_stage6_summary_s1.json
cp runs/p12v3_stage2_summary_s0.json runs/p12v3_stage2_summary.json
cp runs/p12v3_stage3_summary_s0.json runs/p12v3_stage3_summary.json
cp runs/p12v3_stage6_summary_s0.json runs/p12v3_stage6_summary.json
echo CHAIN_DONE
