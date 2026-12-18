#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"

# Loading the camera, CUDA/RKNN model and matcher pool happens before Flask can
# report a duplicate TCP port.  A second manual ./run.sh used to allocate all
# of those resources alongside the existing service and could freeze the
# workstation.  Hold one kernel-managed lock for the whole process lifetime;
# it is released automatically on normal exit, crash or reboot.
if [[ "${PART_POSE_PRINT_RUNTIME_CONFIG:-0}" != "1" ]]; then
  runtime_lock="${PART_POSE_RUNTIME_LOCK:-/tmp/part_pose_rgbd_runtime.lock}"
  exec 9>"$runtime_lock"
  if ! flock -n 9; then
    echo "part_pose_rgbd 已在运行；未启动第二套相机、模型和识别进程。" >&2
    echo "请直接访问现有 Web 服务：http://127.0.0.1:${PART_POSE_PORT:-5002}" >&2
    exit 73
  fi
fi

python3 - <<'PY'
import importlib
missing=[]
for name in ('cv2','numpy','flask'):
    try: importlib.import_module(name)
    except Exception: missing.append(name)
if missing:
    raise SystemExit('缺少 Python 依赖：'+', '.join(missing)+'；请执行 python3 -m pip install -r requirements.txt')
PY

platform="$(uname -m)"
platform_profile="${PART_POSE_PLATFORM_PROFILE:-auto}"
case "$platform_profile" in
  auto)
    is_rk3588=0
    if [[ "$platform" == "aarch64" ]] && grep -aq "rockchip,rk3588" /proc/device-tree/compatible 2>/dev/null; then
      is_rk3588=1
    fi
    ;;
  rk3588) is_rk3588=1 ;;
  x86) is_rk3588=0 ;;
  *)
    echo "PART_POSE_PLATFORM_PROFILE 只允许 auto、rk3588 或 x86" >&2
    exit 2
    ;;
esac
match_processes=16
opencv_threads=12
segment_threads=8
layout_free_threads=6
worker_gallery_threads=1
low_count_worker_gallery_threads=2
if [[ "$is_rk3588" == "1" ]]; then
  # RK3588 has four Cortex-A76 and four Cortex-A55 cores. Keep nested numeric
  # libraries single-threaded and use all eight cores only for independent
  # geometry hypotheses; RGA/RKNN do not implement the exact operators here.
  match_processes=8
  opencv_threads=4
  segment_threads=4
  layout_free_threads=4
  worker_gallery_threads=1
  low_count_worker_gallery_threads=1
fi

# The model only proposes instance boundaries; the existing RGB-D taught-shape
# gates remain authoritative. On the development workstation it runs in a
# persistent CUDA process. RK3588 uses the same protocol with its RKNN worker
# (configured by the deployment script) and never depends on CUDA.
if [[ "$is_rk3588" == "1" ]] && [[ -f "$project_dir/models/FastSAM-s-rk3588-fp16.rknn" ]]; then
  export PART_POSE_ACCELERATED_SEGMENTATION="${PART_POSE_ACCELERATED_SEGMENTATION:-1}"
  export PART_POSE_ACCELERATED_PYTHON="${PART_POSE_ACCELERATED_PYTHON:-$(command -v python3)}"
  export PART_POSE_ACCELERATED_MODEL="${PART_POSE_ACCELERATED_MODEL:-$project_dir/models/FastSAM-s-rk3588-fp16.rknn}"
  export PART_POSE_ACCELERATED_WORKER="${PART_POSE_ACCELERATED_WORKER:-$project_dir/accelerated_segmenter_rknn_worker.py}"
elif [[ "$is_rk3588" == "0" && -x "/home/w/g1_demo/.venv-car-window/bin/python" && -f "$project_dir/models/FastSAM-s.pt" ]]; then
  export PART_POSE_ACCELERATED_SEGMENTATION="${PART_POSE_ACCELERATED_SEGMENTATION:-1}"
  export PART_POSE_ACCELERATED_PYTHON="${PART_POSE_ACCELERATED_PYTHON:-/home/w/g1_demo/.venv-car-window/bin/python}"
  export PART_POSE_ACCELERATED_MODEL="${PART_POSE_ACCELERATED_MODEL:-$project_dir/models/FastSAM-s.pt}"
else
  export PART_POSE_ACCELERATED_SEGMENTATION="${PART_POSE_ACCELERATED_SEGMENTATION:-0}"
fi

export PART_POSE_PROCESS_MATCHING="${PART_POSE_PROCESS_MATCHING:-1}"
export PART_POSE_PROCESS_LAYOUTS="${PART_POSE_PROCESS_LAYOUTS:-1}"
export PART_POSE_MATCH_PROCESSES="${PART_POSE_MATCH_PROCESSES:-$match_processes}"
export PART_POSE_LAYOUT_THREADS="${PART_POSE_LAYOUT_THREADS:-1}"
export PART_POSE_LAYOUT_FREE_THREADS="${PART_POSE_LAYOUT_FREE_THREADS:-$layout_free_threads}"
export PART_POSE_GALLERY_THREADS="${PART_POSE_GALLERY_THREADS:-1}"
export PART_POSE_WORKER_GALLERY_THREADS="${PART_POSE_WORKER_GALLERY_THREADS:-$worker_gallery_threads}"
export PART_POSE_LOW_COUNT_WORKER_GALLERY_THREADS="${PART_POSE_LOW_COUNT_WORKER_GALLERY_THREADS:-$low_count_worker_gallery_threads}"
export PART_POSE_ANGLE_THREADS="${PART_POSE_ANGLE_THREADS:-1}"
export PART_POSE_OPENCV_THREADS="${PART_POSE_OPENCV_THREADS:-$opencv_threads}"
export PART_POSE_SEGMENT_THREADS="${PART_POSE_SEGMENT_THREADS:-$segment_threads}"
# Each matcher process performs many small array operations.  Letting BLAS or
# OpenMP create another thread pool inside every process causes severe
# oversubscription and makes recognition slower as the part count grows.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

# Host-side migration checks can exercise the exact RK3588 selection branch
# without starting Flask, a camera, or an RKNN runtime. This is intentionally
# a configuration proof only; it is not an RK3588 throughput measurement.
if [[ "${PART_POSE_PRINT_RUNTIME_CONFIG:-0}" == "1" ]]; then
  printf 'platform_profile=%s\n' "$([[ "$is_rk3588" == "1" ]] && printf rk3588 || printf x86)"
  printf 'accelerated=%s\n' "$PART_POSE_ACCELERATED_SEGMENTATION"
  printf 'python=%s\n' "${PART_POSE_ACCELERATED_PYTHON:-}"
  printf 'model=%s\n' "${PART_POSE_ACCELERATED_MODEL:-}"
  printf 'worker=%s\n' "${PART_POSE_ACCELERATED_WORKER:-}"
  printf 'match_processes=%s\n' "$PART_POSE_MATCH_PROCESSES"
  printf 'opencv_threads=%s\n' "$PART_POSE_OPENCV_THREADS"
  printf 'layout_free_threads=%s\n' "$PART_POSE_LAYOUT_FREE_THREADS"
  printf 'low_count_worker_gallery_threads=%s\n' "$PART_POSE_LOW_COUNT_WORKER_GALLERY_THREADS"
  exit 0
fi
exec python3 app.py --host "${PART_POSE_HOST:-0.0.0.0}" --port "${PART_POSE_PORT:-5002}"
