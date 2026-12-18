"""Process-isolated accelerated instance proposal backend.

The Web service intentionally keeps its small system-Python dependency set.
The segmentation model runs in a persistent CUDA Python environment during
development; deployment can point the same protocol at an RKNN worker on an
RK3588 without changing recognition, matching, or rejection code.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import selectors
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np


_ROOT = Path(__file__).resolve().parent
_MAC = sys.platform == "darwin"
_WORKER_INFO: dict[str, Any] = {}
_LOCK = threading.Lock()
# Linux PDEATHSIG follows the spawning thread. A recovery started from a
# short-lived HTTP request must outlive that request.
_OWNER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="segmenter-owner")
_RETRY_AFTER = 0.0
_SUSPENDED_AT_START = 0.0
_LOG = logging.getLogger(__name__)
_PROCESS: subprocess.Popen[str] | None = None
_DISABLED_REASON: str | None = None


def _read_json_line(process: subprocess.Popen[str], timeout_s: float) -> dict[str, Any]:
    # stdout is a pipe. The worker emits one compact line after every command;
    # model-library banners are ignored defensively during startup.
    deadline = time.monotonic() + timeout_s
    if process.stdout is None:
        raise RuntimeError("accelerated segmenter stdout is unavailable")
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"accelerated segmenter exited with {process.returncode}"
                )
            remaining = max(0.0, deadline - time.monotonic())
            if not selector.select(timeout=remaining):
                break
            line = process.stdout.readline()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    finally:
        selector.close()
    raise TimeoutError("accelerated segmenter response timed out")


def _suspended_seconds() -> float:
    if not hasattr(time, "CLOCK_BOOTTIME"):
        return 0.0
    return time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic()


def _start_worker() -> subprocess.Popen[str]:
    global _PROCESS, _DISABLED_REASON, _SUSPENDED_AT_START
    if time.monotonic() < _RETRY_AFTER:
        raise RuntimeError(_DISABLED_REASON or "accelerator cooling down")
    suspended = _suspended_seconds()
    if _PROCESS is not None and _PROCESS.poll() is None:
        if suspended - _SUSPENDED_AT_START < 1.0:
            return _PROCESS
        _LOG.info("Recreating accelerator after system suspend")
    _terminate(_PROCESS)
    _PROCESS = None
    python = os.environ.get(
        "PART_POSE_ACCELERATED_PYTHON",
        sys.executable if _MAC else "/home/w/g1_demo/.venv-car-window/bin/python",
    )
    model = os.environ.get(
        "PART_POSE_ACCELERATED_MODEL",
        str(_ROOT / "models" / "FastSAM-s.pt"),
    )
    worker = os.environ.get(
        "PART_POSE_ACCELERATED_WORKER",
        str(_ROOT / "accelerated_segmenter_worker.py"),
    )
    if (
        not Path(python).is_file()
        or not Path(model).is_file()
        or not Path(worker).is_file()
    ):
        raise RuntimeError("accelerated segmenter Python/model is unavailable")
    process = _OWNER.submit(
        subprocess.Popen,
        [
            sys.executable,
            str(_ROOT / "parent_bound_exec.py"),
            str(os.getpid()),
            python,
            worker,
            "--model",
            model,
            "--device",
            os.environ.get("PART_POSE_ACCELERATED_DEVICE", "auto" if _MAC else "0"),
            "--imgsz",
            os.environ.get("PART_POSE_ACCELERATED_IMAGE_SIZE", "640"),
            "--parent-pid",
            str(os.getpid()),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None if _MAC else subprocess.DEVNULL,
        text=True,
        bufsize=1,
        cwd=str(_ROOT),
    ).result()
    try:
        ready = _read_json_line(process, timeout_s=120.0 if _MAC else 30.0)
        if not ready.get("ready"):
            raise RuntimeError(str(ready.get("error") or "accelerated worker failed to start"))
    except BaseException:
        _terminate(process)
        raise
    _WORKER_INFO.clear()
    _WORKER_INFO.update({k: ready[k] for k in ("device", "fallback_reason", "startup_ms") if k in ready})
    _SUSPENDED_AT_START = suspended
    _PROCESS = process
    _DISABLED_REASON = None
    return process


def _terminate(process: subprocess.Popen[str] | None) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1.0)
    if process is not None:
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()


def _request(payload: str) -> dict[str, Any]:
    global _PROCESS, _DISABLED_REASON, _RETRY_AFTER
    if time.monotonic() < _RETRY_AFTER:
        raise RuntimeError(_DISABLED_REASON or "accelerator cooling down")
    for attempt in range(2):
        try:
            process = _start_worker()
            assert process.stdin is not None
            process.stdin.write(payload)
            process.stdin.flush()
            response = _read_json_line(process, timeout_s=20.0 if _MAC else 5.0)
            if not response.get("ok"):
                raise RuntimeError(str(response.get("error") or "unknown worker error"))
            _DISABLED_REASON = None
            _WORKER_INFO.update({k: response[k] for k in ("device", "fallback_reason", "inference_ms") if k in response})
            return response
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            _DISABLED_REASON = str(exc)
            failed, _PROCESS = _PROCESS, None
            _LOG.warning("Segmentation attempt %d failed: %s", attempt + 1, exc)
            _terminate(failed)
            if attempt or failed is None:
                _RETRY_AFTER = time.monotonic() + 15.0
                raise


def propose_instances(image: np.ndarray) -> dict[str, Any]:
    """Return model contours for one ROI crop using a zero-copy shared buffer."""
    source = np.ascontiguousarray(image, dtype=np.uint8)
    with _LOCK:
        shm = shared_memory.SharedMemory(create=True, size=source.nbytes)
        try:
            np.ndarray(source.shape, dtype=np.uint8, buffer=shm.buf)[:] = source
            request = {
                "shared_memory": shm.name,
                "shape": list(source.shape),
                "confidence": float(
                    os.environ.get("PART_POSE_ACCELERATED_CONFIDENCE", "0.15")
                ),
                "iou": float(os.environ.get("PART_POSE_ACCELERATED_NMS_IOU", "0.70")),
            }
            return _request(json.dumps(request, separators=(",", ":")) + "\n")
        finally:
            shm.close()
            shm.unlink()


def warm_accelerated_segmenter() -> dict[str, Any]:
    if os.environ.get("PART_POSE_ACCELERATED_SEGMENTATION", "0") != "1":
        return {"enabled": False}
    with _LOCK:
        process = _start_worker()
        return {"enabled": True, "pid": process.pid, **_WORKER_INFO}


def accelerated_segmenter_status() -> dict[str, Any]:
    enabled = os.environ.get("PART_POSE_ACCELERATED_SEGMENTATION", "0") == "1"
    with _LOCK:
        running = bool(_PROCESS is not None and _PROCESS.poll() is None)
        return {
            "enabled": enabled,
            "running": running,
            **(_WORKER_INFO if running else {}),
            "pid": _PROCESS.pid if running and _PROCESS is not None else None,
            "backend": Path(
                os.environ.get(
                    "PART_POSE_ACCELERATED_WORKER",
                    str(_ROOT / "accelerated_segmenter_worker.py"),
                )
            ).stem,
            "error": _DISABLED_REASON,
        }


def shutdown_accelerated_segmenter() -> None:
    global _PROCESS
    with _LOCK:
        process, _PROCESS = _PROCESS, None
        _terminate(process)


atexit.register(shutdown_accelerated_segmenter)
