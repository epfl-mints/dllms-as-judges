#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

# Create the Python environment of each local judge in <work>/envs/<judge key>.
# docs/running_the_judges.md explains the versions, the CUDA pins and the link folders.
#
#   scripts/install_judge_envs.sh                          every environment
#   scripts/install_judge_envs.sh gemma426b                some environments
#   scripts/install_judge_envs.sh --links-only gemma426b   only the folder of CUDA links
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${DLLM_JUDGES_WORK_DIR:-$REPO_DIR/work}"
ENVS_DIR="$WORK_DIR/envs"
LOG_DIR="$WORK_DIR/envs/_logs"
PLUGIN="$REPO_DIR/configs/decoding/llada21flash/joint_threshold_sampling.py"
CUDA_COMPILER_PINS=(
  "nvidia-cuda-nvcc==13.2.78"
  "nvidia-nvvm==13.2.78"
  "nvidia-cuda-crt==13.2.78"
  "nvidia-cuda-cccl==13.2.75"
)
mkdir -p "$ENVS_DIR" "$LOG_DIR"

make_env() {
  local name=$1 python=$2
  shift 2
  local env="$ENVS_DIR/$name" log="$LOG_DIR/$name.log"
  echo "$(date -u +%FT%TZ) START $name (python $python): $*"
  rm -rf "$env"
  if uv venv --python "$python" "$env" -q >>"$log" 2>&1 \
    && uv pip install --python "$env/bin/python" "$@" --torch-backend=auto >>"$log" 2>&1; then
    uv pip freeze --python "$env/bin/python" > "$ENVS_DIR/$name.freeze.txt"
    echo "$(date -u +%FT%TZ) INSTALLED $name"
  else
    echo "$(date -u +%FT%TZ) FAILED $name (see $log)"
    return 1
  fi
}

make_cuda_link_dir() {
  local name=$1 env="$ENVS_DIR/$1" link_dir="$ENVS_DIR/$1.cuda_link"
  local cuda_lib
  cuda_lib=$(ls -d "$env"/lib/python3.*/site-packages/nvidia/cu13/lib 2>/dev/null | head -1)
  if [ -z "$cuda_lib" ]; then
    echo "$(date -u +%FT%TZ) FAILED $name: no nvidia/cu13/lib in $env" >&2
    return 1
  fi
  rm -rf "$link_dir"
  mkdir -p "$link_dir"
  local library base count=0
  for library in "$cuda_lib"/lib*.so.[0-9]*; do
    base=$(basename "$library")
    base=${base%%.so.*}.so
    [ -e "$link_dir/$base" ] || { ln -s "$library" "$link_dir/$base"; count=$((count + 1)); }
  done
  echo "$(date -u +%FT%TZ) LINKS $name: $count development links in $link_dir"
}

install_sampling_plugin() {
  local target
  target=$(ls -d "$ENVS_DIR/$1"/lib/python3.*/site-packages/sglang/srt/dllm/algorithm 2>/dev/null | head -1)
  if [ -z "$target" ]; then
    echo "$(date -u +%FT%TZ) FAILED $1: no sglang/srt/dllm/algorithm in $ENVS_DIR/$1" >&2
    return 1
  fi
  cp "$PLUGIN" "$target/"
  echo "$(date -u +%FT%TZ) PLUGIN $1: $(basename "$PLUGIN") copied to $target"
}

install_one() {
  case "$1" in
    gemma426b|diffusiongemma|nemotron3super120b) make_env "$1" 3.13 "vllm==0.29.0" "${CUDA_COMPILER_PINS[@]}" && make_cuda_link_dir "$1" ;;
    llada21flash) make_env llada21flash 3.12 "sglang[all]==0.5.19" "${CUDA_COMPILER_PINS[@]}" && make_cuda_link_dir llada21flash && install_sampling_plugin llada21flash ;;
    *) echo "unknown environment $1" >&2; return 2 ;;
  esac
}

LINKS_ONLY=0
if [ "${1:-}" = "--links-only" ]; then
  LINKS_ONLY=1
  shift
fi
TARGETS=("$@")
if [ ${#TARGETS[@]} -eq 0 ]; then
  TARGETS=(gemma426b diffusiongemma nemotron3super120b llada21flash)
fi
status=0
for target in "${TARGETS[@]}"; do
  if [ $LINKS_ONLY -eq 1 ]; then
    make_cuda_link_dir "$target" || status=1
  else
    install_one "$target" || status=1
  fi
done
exit $status
