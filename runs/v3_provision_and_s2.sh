#!/usr/bin/env bash
set -euo pipefail
cd /f/GLM_PROJECT/PROTO_MIND
SESS="pm-v3-l4"

if ! colab sessions | grep -q "$SESS"; then
  for attempt in 1 2 3 4 5; do
    echo "[provision] attempt $attempt: colab new -s $SESS --gpu L4"
    if colab new -s "$SESS" --gpu L4; then
      break
    fi
    if [ "$attempt" -eq 5 ]; then
      echo "Failed to create Colab L4 VM after 5 attempts" >&2
      exit 1
    fi
    sleep 30
  done
else
  echo "[provision] reusing existing $SESS"
fi

upload_one() {
  local f="$1"
  local remote
  remote="$(basename "$f")"
  for r in 1 2 3; do
    echo "[upload] $f -> $remote (try $r)"
    if timeout 180 colab upload -s "$SESS" "$f" "$remote"; then
      return 0
    fi
    sleep 5
  done
  return 1
}

upload_one runs/_v3_pkg/v3_code.tgz
for part in runs/_v3_pkg/v3_caches.tar.*; do
  upload_one "$part"
done

echo "[launch] executing runs/v3_launch_stage2.py"
if ! timeout 90 colab exec -s "$SESS" -f runs/v3_launch_stage2.py --timeout 75; then
  echo "[launch] retrying after restart-kernel"
  colab restart-kernel -s "$SESS" || true
  sleep 5
  timeout 90 colab exec -s "$SESS" -f runs/v3_launch_stage2.py --timeout 75
fi
sleep 5
timeout 35 colab exec -s "$SESS" -f runs/.hb_v2.py --timeout 20 || true
echo "[provision] Stage 2 launch complete"
