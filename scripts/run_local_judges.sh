#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

# Run the four open judges one after the other: the nine CALM biases, then the 900 scores.
# Run it from the environment where the repository is installed. The same command resumes.
#
#   scripts/run_local_judges.sh                           the four open judges
#   scripts/run_local_judges.sh gemma426b diffusiongemma  some judges
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${DLLM_JUDGES_WORK_DIR:-$REPO_DIR/work}"
PY="${PYTHON:-python}"
DECODING=calm
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG_DIR="$WORK_DIR/logs/full_$STAMP"

JUDGES=("$@")
if [ ${#JUDGES[@]} -eq 0 ]; then
  JUDGES=(gemma426b diffusiongemma nemotron3super120b llada21flash)
fi

mkdir -p "$LOG_DIR"
cd "$REPO_DIR"

CHILD=""
stop_child() {
  echo "$(date -u +%FT%TZ) STOP requested"
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    kill -TERM "$CHILD"
    wait "$CHILD"
  fi
  exit 130
}
trap stop_child TERM INT

run_task() {
  local judge=$1 task=$2
  shift 2
  local log="$LOG_DIR/${judge}__${task}.log" start
  start=$(date +%s)
  echo "$(date -u +%FT%TZ) START $judge $task"
  "$PY" -m "dllm_judges.runner.$task" "judge=$judge" "decoding=$DECODING" "$@" >"$log" 2>&1 &
  CHILD=$!
  wait "$CHILD"
  local code=$?
  CHILD=""
  echo "$(date -u +%FT%TZ) END   $judge $task exit=$code ($(( $(date +%s) - start ))s, log $log)"
}

for judge in "${JUDGES[@]}"; do
  run_task "$judge" evaluate samples=full
  run_task "$judge" score
done
echo "$(date -u +%FT%TZ) FINISHED (logs in $LOG_DIR; run folders in $WORK_DIR/runs)"
