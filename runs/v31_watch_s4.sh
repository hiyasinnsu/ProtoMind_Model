#!/usr/bin/env bash
set -u
export MSYS_NO_PATHCONV=1
cd /f/GLM_PROJECT/PROTO_MIND
SESS="pm-v3-1-l4"
INTERVAL="${INTERVAL:-120}"
MAXLOOP="${MAXLOOP:-35}"

for i in $(seq 1 "$MAXLOOP"); do
  sleep "$INTERVAL"
  echo "=== [watch v3.1 s4 #$i] $(date '+%H:%M:%S') ==="
  timeout 35 colab exec -s "$SESS" -f runs/.hb_v2.py --timeout 20 || echo "hb warn"
  timeout 30 colab download -s "$SESS" /content/runs/stage4_v31.log runs/stage4_v31_remote.log >/dev/null 2>&1 || true
  if [ -f runs/stage4_v31_remote.log ]; then
    tail -n 5 runs/stage4_v31_remote.log || true
  fi
  if timeout 20 colab download -s "$SESS" /content/runs/stage4_v31.fail runs/.s4_v31_fail >/dev/null 2>&1; then
    echo "STAGE4_V31_FAILED_ON_COLAB"
    exit 2
  fi
  if timeout 20 colab download -s "$SESS" /content/runs/stage4_v31.done runs/.s4_v31_done >/dev/null 2>&1; then
    echo "STAGE4_V31_DONE_DETECTED: downloading artifacts..."
    mkdir -p runs/stage4_pm_v3_1_l4
    for fn in train_info.json model_config.json unit_tokenizer.json lang_stats.json model.pt embedder.pt projector.pt; do
      timeout 300 colab download -s "$SESS" "/content/runs/stage4_pm_v3_1_l4/$fn" "runs/stage4_pm_v3_1_l4/$fn"
    done
    echo "STAGE4_V31_ARTIFACTS_DOWNLOADED"
    exit 0
  fi
done
echo "STAGE4_V31_WATCH_TIMEOUT"
exit 3
