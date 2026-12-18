#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

# Ask the production launcher for its platform-specific choices, then run the
# replay gate with the same backend and concurrency without starting Web/camera.
runtime_config="$(PART_POSE_PRINT_RUNTIME_CONFIG=1 ./run.sh)"
config_value() {
  local key="$1"
  printf '%s\n' "$runtime_config" | sed -n "s/^${key}=//p" | tail -n 1
}

if [[ "$(config_value accelerated)" != "1" ]]; then
  echo "当前平台没有可用的生产加速模型/运行环境，无法验证 <1s 契约" >&2
  exit 2
fi

# The replay gate starts the same accelerator and matcher pool as production.
# Never run it beside the Web service: concurrent model/pool initialization can
# exhaust GPU/CPU resources and make the desktop unresponsive.
runtime_lock="${PART_POSE_RUNTIME_LOCK:-/tmp/part_pose_rgbd_runtime.lock}"
exec 9>"$runtime_lock"
if ! flock -n 9; then
  echo "Web 服务或另一项识别验证正在运行；请先停止它，再执行回归验证。" >&2
  exit 73
fi

export PART_POSE_ACCELERATED_SEGMENTATION=1
export PART_POSE_ACCELERATED_PYTHON="$(config_value python)"
export PART_POSE_ACCELERATED_MODEL="$(config_value model)"
worker="$(config_value worker)"
if [[ -n "$worker" ]]; then
  export PART_POSE_ACCELERATED_WORKER="$worker"
fi
export PART_POSE_PROCESS_MATCHING=1
export PART_POSE_PROCESS_LAYOUTS=1
export PART_POSE_MATCH_PROCESSES="$(config_value match_processes)"
export PART_POSE_LAYOUT_FREE_THREADS="$(config_value layout_free_threads)"
export PART_POSE_GALLERY_THREADS=1
export PART_POSE_WORKER_GALLERY_THREADS=1
export PART_POSE_LOW_COUNT_WORKER_GALLERY_THREADS="$(config_value low_count_worker_gallery_threads)"
export PART_POSE_ANGLE_THREADS=1
export PART_POSE_OPENCV_THREADS="$(config_value opencv_threads)"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

exec python3 validate_accelerated_sla.py "$@"
