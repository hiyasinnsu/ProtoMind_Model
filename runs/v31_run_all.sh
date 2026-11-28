#!/usr/bin/env bash
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd /f/GLM_PROJECT/PROTO_MIND
SESS="pm-v3-1-l4"

if ! colab sessions | grep -q "$SESS"; then
  for attempt in 1 2 3 4 5; do
    echo "[v3.1] attempt $attempt: colab new -s $SESS --gpu L4"
    if colab new -s "$SESS" --gpu L4; then
      break
    fi
    if [ "$attempt" -eq 5 ]; then
      echo "Failed to create $SESS after 5 attempts" >&2
      exit 1
    fi
    sleep 30
  done
fi

upload_one() {
  local f="$1"
  local remote="/$(basename "$f")"
  for r in 1 2 3; do
    echo "[upload] $f -> $remote (try $r)"
    if timeout 180 colab upload -s "$SESS" "$f" "$remote"; then
      return 0
    fi
    sleep 5
  done
  return 1
}

upload_one runs/_v31_pkg/v31_code.tgz
for part in runs/_v31_pkg/v31_assets.tar.*; do
  upload_one "$part"
done

echo "[v3.1] launching Stage 4 v3.1"
if ! timeout 120 colab exec -s "$SESS" -f runs/v31_launch_stage4.py --timeout 100; then
  colab restart-kernel -s "$SESS" || true
  sleep 5
  timeout 120 colab exec -s "$SESS" -f runs/v31_launch_stage4.py --timeout 100
fi
sleep 8
timeout 35 colab exec -s "$SESS" -f runs/.hb_v2.py --timeout 20 || true
timeout 30 colab download -s "$SESS" /content/runs/stage4_v31.log runs/stage4_v31_remote.log || true
head -n 20 runs/stage4_v31_remote.log || true

exec env INTERVAL=120 MAXLOOP=35 bash runs/v31_watch_s4.sh
