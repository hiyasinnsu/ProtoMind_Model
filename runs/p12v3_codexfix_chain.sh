set -x
cd /f/GLM_PROJECT/PROTO_MIND
export PYTHONUTF8=1 PYTHONHASHSEED=0
timeout 2400 python -X utf8 evaluate_v3_stage2.py > runs/p12v3_stage2.log 2>&1
timeout 3000 python -X utf8 evaluate_v3_stage3.py > runs/p12v3_stage3.log 2>&1
timeout 3000 python -X utf8 evaluate_v3_stage5.py > runs/p12v3_stage5.log 2>&1
timeout 3000 python -X utf8 evaluate_v3_stage6.py > runs/p12v3_stage6.log 2>&1
timeout 3500 python -X utf8 evaluate_v3_stage7.py > runs/p12v3_stage7.log 2>&1
timeout 1500 python -X utf8 -m pytest -q -p no:cacheprovider > runs/p12v3_pytest_final.log 2>&1
echo CHAIN_DONE
