#!/usr/bin/env bash
# Colab VM watcher (lessons from pm-g10b, 2026-11-20): periodically pack run artefacts on the VM, download and
# extract them locally; detect completion by DOWNLOADING the driver logs (colab exec can hang with
# "Connection was lost" while download still works); every colab call has an outer timeout; on completion
# (all drivers print ALL DONE), a failed step, or a lost session, do a final sync (tgz, then per-file fallback
# for the expected outputs), verify the eval JSONs exist locally, and STOP the VM (always attempted).
# Usage (project root, Git Bash):
#   bash runs/colab_sync_watch.sh <session> <run-glob> <driver-log-prefix> <expected-files-list> <seed...>
#   <expected-files-list>: text file of project-relative paths that must exist locally at the end
#   (e.g. runs/p2_full_baseline_g12_s42/eval_phase2.json, ...); missing ones are fetched one by one.
#   DRYRUN=1 skips all colab calls and only evaluates completion from the local driver logs.
set -u
SESS=$1; GLOB=$2; DRV=$3; EXPECT=$4; shift 4; SEEDS="$*"
INTERVAL=${INTERVAL:-300}; MAXLOOP=${MAXLOOP:-200}; MAXFAIL=${MAXFAIL:-4}
export PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/.." || exit 1
W=${WORK:-runs/.sync_$SESS}; mkdir -p "$W"
P="$W/progress.txt"
log() { echo "$(date +%T) $*" >> "$P"; }
c() { [ "${DRYRUN:-0}" = 1 ] && return 1; timeout "${T:-180}" colab "$@" </dev/null; }
printf '%s\n' '%%bash' "cd /content/pm && tar -czf /content/sync_$SESS.tgz runs/$GLOB runs/$DRV* 2>/dev/null; date" > "$W/pack.txt"

fetch_drivers() {
  for s in $SEEDS; do T=120 c download -s "$SESS" "/content/pm/runs/${DRV}_s$s.log" "runs/${DRV}_s$s.log" > /dev/null 2>&1; done
}
sync_once() {
  if T=240 c exec -s "$SESS" --timeout 200 -f "$W/pack.txt" >> "$P" 2>&1; then
    if T=600 c download -s "$SESS" "/content/sync_$SESS.tgz" "$W/sync.tgz" > /dev/null 2>&1; then
      tar --force-local -xzf "$W/sync.tgz" -C . && log "synced (tgz)"
    fi
  else
    log "exec failed/timeout (tgz skipped)"
  fi
  fetch_drivers
}
fetch_missing() {  # per-file fallback: every expected file (and its run dir's best/last.pt) that is missing locally
  [ -f "$EXPECT" ] || return 0
  while read -r f; do
    [ -z "$f" ] && continue
    for g in "$f" "$(dirname "$f")/best.pt" "$(dirname "$f")/last.pt"; do
      [ -f "$g" ] && continue
      mkdir -p "$(dirname "$g")"
      T=600 c download -s "$SESS" "/content/pm/$g" "$g" > /dev/null 2>&1 && log "fetched $g"
    done
  done < "$EXPECT"
}
status() {  # prints: <n_done> <n_fail>
  local d=0 f=0
  for s in $SEEDS; do
    grep -q "ALL DONE" "runs/${DRV}_s$s.log" 2>/dev/null && d=$((d+1))
    grep -qE "\[done\] rc=[1-9]" "runs/${DRV}_s$s.log" 2>/dev/null && f=$((f+1))
  done; echo "$d $f"
}
n=$(echo $SEEDS | wc -w)
if [ "${DRYRUN:-0}" = 1 ]; then read d f < <(status); echo "DRYRUN done=$d/$n fail=$f"; exit 0; fi

miss=0
for i in $(seq 1 "$MAXLOOP"); do
  sleep "$INTERVAL"
  st_out=$(T=60 c status -s "$SESS" 2>&1); st_rc=$?
  if [ "$st_rc" -eq 0 ] && echo "$st_out" | grep -q "$SESS" && ! echo "$st_out" | grep -qi "not found"; then
    miss=0
  else
    miss=$((miss+1)); log "status check failed ($miss/$MAXFAIL)"
    [ "$miss" -ge "$MAXFAIL" ] && { log "SESSION UNREACHABLE"; break; }
    continue
  fi
  sync_once
  read d f < <(status); log "done=$d/$n fail=$f"
  if [ "$d" -ge "$n" ] || [ "$f" -ge 1 ]; then break; fi
done
# Final: tgz sync, then per-file fallback, then verify, then ALWAYS try to stop the VM.
sync_once
fetch_missing
missing=0
if [ -f "$EXPECT" ]; then
  while read -r f; do [ -n "$f" ] && [ ! -f "$f" ] && { log "MISSING $f"; missing=$((missing+1)); }; done < "$EXPECT"
fi
for k in 1 2 3; do
  if T=120 c stop -s "$SESS" >> "$P" 2>&1; then log "VM STOPPED"; break; fi
  log "stop attempt $k failed"; sleep 30
done
T=60 c usage >> "$P" 2>&1
read d f < <(status); echo "FINISHED done=$d/$n fail=$f missing=$missing"
