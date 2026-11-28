#!/usr/bin/env bash
set -u
export MSYS_NO_PATHCONV=1
cd /f/GLM_PROJECT/PROTO_MIND
SESS="pm-v3-l4"
INTERVAL="${INTERVAL:-180}"
MAXLOOP="${MAXLOOP:-130}"

for i in $(seq 1 "$MAXLOOP"); do
  sleep "$INTERVAL"
  echo "=== [watch s2 #$i] $(date '+%H:%M:%S') ==="
  timeout 35 colab exec -s "$SESS" -f runs/.hb_v2.py --timeout 20 || echo "hb warn"
  timeout 30 colab download -s "$SESS" /content/runs/stage2_v3.log runs/stage2_v3_remote.log >/dev/null 2>&1 || true
  if [ -f runs/stage2_v3_remote.log ]; then
    tail -n 5 runs/stage2_v3_remote.log || true
  fi
  if timeout 20 colab download -s "$SESS" /content/runs/stage2_v3.fail runs/.s2_fail >/dev/null 2>&1; then
    echo "STAGE2_FAILED_ON_COLAB"
    exit 2
  fi
  if timeout 20 colab download -s "$SESS" /content/runs/stage2_v3.done runs/.s2_done >/dev/null 2>&1; then
    echo "STAGE2_DONE_DETECTED: downloading artifacts..."
    mkdir -p runs/stage2_pm_v3_l4
    timeout 60 colab download -s "$SESS" /content/runs/stage2_pm_v3_l4/train_info.json runs/stage2_pm_v3_l4/train_info.json
    timeout 60 colab download -s "$SESS" /content/runs/stage2_pm_v3_l4/model_config.json runs/stage2_pm_v3_l4/model_config.json
    timeout 60 colab download -s "$SESS" /content/runs/stage2_pm_v3_l4/unit_tokenizer.json runs/stage2_pm_v3_l4/unit_tokenizer.json
    timeout 300 colab download -s "$SESS" /content/runs/stage2_pm_v3_l4/model.pt runs/stage2_pm_v3_l4/model.pt
    echo "STAGE2_ARTIFACTS_DOWNLOADED"
    exit 0
  fi
done
echo "STAGE2_WATCH_TIMEOUT"
exit 3
