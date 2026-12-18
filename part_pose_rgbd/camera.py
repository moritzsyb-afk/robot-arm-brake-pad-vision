#!/usr/bin/env python3
"""Validated Gemini 335Le bridge adapter used by the new part-pose application."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("PART_POSE_DATA_ROOT", PROJECT_ROOT / "data"))
CAPTURES_ROOT = DATA_ROOT / "captures"
CAPTURE_ID_RE = re.compile(r"^[0-9A-Za-z._-]{1,100}$")
CAPTURE_LOCK = threading.Lock()
STREAM_LOCK = threading.Lock()
NETWORK_LOCK = threading.Lock()
STREAM_PROCESS: subprocess.Popen | None = None
APPLICATION_COORDINATE_SYSTEM = (
    "color optical right-handed: +X right, +Y down, +Z forward"
)


class PersistentRgbdCamera:
    """Own one long-lived synchronized RGB-D pipeline for preview and capture."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._command_lock = threading.Lock()
        self._shutdown = threading.Event()
        self._monitor: threading.Thread | None = None
        self._process: subprocess.Popen | None = None
        self._latest_jpeg: bytes | None = None
        self._sequence = 0
        self._started_at = 0.0
        self._last_frame_at = 0.0
        self._error = ""
        self._stderr_lines: list[str] = []

    def _running_unlocked(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def supervise(self) -> None:
        # Keep one long-lived owner for the parent-bound bridge, even when
        # the browser that requested a preview closes.
        with self._condition:
            if self._monitor is None:
                self._monitor = threading.Thread(target=self._watch, name="rgbd-watch", daemon=True)
                self._monitor.start()

    def _watch(self) -> None:
        while not self._shutdown.is_set():
            try:
                self._ensure_running()
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                with self._condition:
                    self._error = str(exc)
            self._shutdown.wait(3)

    def start(self, *, wait_timeout: float = 0.0) -> None:
        if self._monitor is None:  # standalone CLI
            self._ensure_running()
        if wait_timeout > 0:
            self.wait_for_frame(timeout=wait_timeout)

    def _ensure_running(self) -> None:
        with self._command_lock:
            with self._condition:
                if self._running_unlocked():
                    # Allow a cold start more time than an interrupted stream.
                    elapsed = time.monotonic() - (self._last_frame_at or self._started_at)
                    if elapsed < (5.0 if self._last_frame_at else 20.0):
                        return
            self.stop()
            prepare_camera_network()
            if self._shutdown.is_set():
                return
            created = subprocess.Popen(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "parent_bound_exec.py"),
                    str(os.getpid()),
                    str(bridge_path()),
                    "--rgbd-stream",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            with self._condition:
                self._process = created
                self._latest_jpeg = None
                self._started_at = time.monotonic()
                self._last_frame_at = 0.0
                if os.environ.get("GEMINI_MAC_DIRECT") != "1":
                    self._error = ""
                self._stderr_lines = []
                threading.Thread(
                    target=self._read_frames,
                    args=(created,),
                    name="gemini-rgbd-reader",
                    daemon=True,
                ).start()
                threading.Thread(
                    target=self._read_stderr,
                    args=(created,),
                    name="gemini-rgbd-stderr",
                    daemon=True,
                ).start()

    def shutdown(self) -> bool:
        self._shutdown.set()
        with self._command_lock:
            return self.stop()

    def _read_frames(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        try:
            while process.poll() is None:
                header = _read_exact(process.stdout, 4)
                if len(header) != 4:
                    break
                size = struct.unpack("=I", header)[0]
                if not 4 <= size <= 20_000_000:
                    raise RuntimeError("相机帧长度异常")
                jpeg = _read_exact(process.stdout, size)
                if len(jpeg) != size or not jpeg.startswith(b"\xff\xd8"):
                    raise RuntimeError("相机彩色帧不完整")
                with self._condition:
                    if self._process is not process:
                        return
                    self._error = ""
                    self._latest_jpeg = jpeg
                    self._sequence += 1
                    self._last_frame_at = time.monotonic()
                    self._condition.notify_all()
        except Exception as exc:  # pragma: no cover - depends on device I/O
            with self._condition:
                if self._process is process:
                    self._error = str(exc)
        finally:
            with self._condition:
                if self._process is process:
                    code = process.poll()
                    detail = " | ".join(self._stderr_lines[-3:])
                    self._error = self._error or f"相机常驻进程已退出（{code}）{detail}"
                self._condition.notify_all()

    def _read_stderr(self, process: subprocess.Popen) -> None:
        assert process.stderr is not None
        for raw in iter(process.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            with self._condition:
                if self._process is not process:
                    return
                if line.startswith(("ERROR ", "SDK_ERROR ")):
                    self._error = line
                self._stderr_lines.append(line)
                self._stderr_lines = self._stderr_lines[-20:]

    def wait_for_frame(self, *, timeout: float = 15.0, after_sequence: int | None = None) -> tuple[int, bytes]:
        deadline = time.monotonic() + timeout
        with self._condition:
            baseline = -1 if after_sequence is None else int(after_sequence)
            while (self._running_unlocked() or (self._monitor and not self._shutdown.is_set())) and (
                self._latest_jpeg is None or self._sequence <= baseline
                or time.monotonic() - self._last_frame_at >= 3.0
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(min(remaining, 0.5))
            if (self._running_unlocked() and self._latest_jpeg is not None
                    and self._sequence > baseline and time.monotonic() - self._last_frame_at < 3.0):
                return self._sequence, self._latest_jpeg
            detail = self._error or "等待同步 RGB-D 帧超时"
            raise RuntimeError(detail)

    def frames(self) -> Iterator[bytes]:
        self.start(wait_timeout=15.0)
        sequence = -1
        while True:
            sequence, jpeg = self.wait_for_frame(timeout=15.0, after_sequence=sequence)
            yield jpeg

    def save_current(self, path: Path, *, timeout: float = 8.0) -> dict:
        self.start(wait_timeout=15.0)
        with self._command_lock:
            with self._condition:
                process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                raise RuntimeError(self._error or "相机常驻进程未运行")
            process.stdin.write(f"SAVE\t{path}\n".encode("utf-8"))
            process.stdin.flush()
            metadata_path = path / "metadata.json"
            error_path = path / "capture_error.txt"
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if metadata_path.is_file():
                    return validate_capture(path)
                if error_path.is_file():
                    detail = error_path.read_text(encoding="utf-8", errors="replace").strip()
                    raise RuntimeError(f"Gemini RGB-D 抓拍失败：{detail}")
                if process.poll() is not None:
                    raise RuntimeError(self._error or "相机常驻进程意外退出")
                time.sleep(0.01)
            raise RuntimeError("Gemini RGB-D 定格超时")

    def status(self) -> dict:
        with self._condition:
            running = self._running_unlocked()
            age = (
                time.monotonic() - self._last_frame_at
                if self._last_frame_at > 0
                else None
            )
            connected = bool(running and self._latest_jpeg is not None and age is not None and age < 3.0)
            expected_ip = os.environ.get("GEMINI_CAMERA_IP", "192.168.123.10").strip()
            return {
                "connected": connected,
                "discovered": running,
                "device_count": int(running),
                "stream_reachable_count": int(connected),
                "persistent_rgbd": True,
                "frame_sequence": self._sequence,
                "last_frame_age_ms": round(age * 1000.0, 1) if age is not None else None,
                "devices": ([{"name": "Gemini 335Le", "ip": expected_ip, "network_ready": connected}] if running else []),
                "error": self._error or None,
                "bridge": self._status_bridge(),
            }

    @staticmethod
    def _status_bridge() -> str | None:
        try:
            return str(bridge_path())
        except RuntimeError:
            # Offline Mac replay has no Linux capture executable.
            if sys.platform == "darwin":
                return None
            raise

    def stop(self) -> bool:
        with self._condition:
            process = self._process
            self._process = None
            self._latest_jpeg = None
            self._last_frame_at = 0.0
            self._condition.notify_all()
        if process is None or process.poll() is not None:
            return False
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        return True


CAMERA_SESSION = PersistentRgbdCamera()


def bridge_path() -> Path:
    candidates = []
    configured = os.environ.get("GEMINI_RGBD_BRIDGE")
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        [
            Path("/home/w/335le/阿迪识别/阿迪识别/camera_bridge/gemini_rgbd_capture"),
            Path("/home/w/335le/camera_bridge/gemini_rgbd_capture"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError(
        "找不到 Gemini RGB-D 桥接程序；请设置 GEMINI_RGBD_BRIDGE，"
        "或先编译 /home/w/335le/阿迪识别/阿迪识别/camera_bridge/gemini_rgbd_capture"
    )


def capture_dir(capture_id: str) -> Path:
    value = str(capture_id)
    if not CAPTURE_ID_RE.fullmatch(value):
        raise ValueError("抓拍编号无效")
    root = CAPTURES_ROOT.resolve()
    path = (root / value).resolve()
    if path.parent != root:
        raise ValueError("抓拍路径越界")
    return path


def probe_camera() -> dict:
    process = subprocess.run(
        [str(bridge_path()), "--probe"], text=True, capture_output=True, timeout=15
    )
    lines = [line.strip() for line in process.stdout.splitlines() if line.strip()]
    try:
        result = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        detail = (process.stderr or process.stdout or "无输出").strip()
        raise RuntimeError(f"相机枚举未返回有效 JSON：{detail}") from exc
    reachable_count = 0
    expected_ip = os.environ.get("GEMINI_CAMERA_IP", "192.168.123.10").strip()
    for device in result.get("devices", []):
        ip = str(device.get("ip", "")).strip()
        reachable = False
        if ip:
            try:
                with socket.create_connection((ip, 8090), timeout=0.6):
                    reachable = True
            except OSError:
                pass
        device["stream_port_reachable"] = reachable
        device["expected_ip"] = expected_ip
        device["network_ready"] = reachable and (not expected_ip or ip == expected_ip)
        reachable_count += int(device["network_ready"])
    result["discovered"] = bool(result.get("device_count"))
    result["stream_reachable_count"] = reachable_count
    result["connected"] = reachable_count > 0
    if result["discovered"] and not result["connected"]:
        discovered_ip = str(result.get("devices", [{}])[0].get("ip", "未知"))
        result["warning"] = (
            f"已枚举相机（{discovered_ip}），但尚未处于可取流地址 {expected_ip}；"
            "点击抓拍/预览时系统会尝试自动恢复网络"
        )
    result["bridge"] = str(bridge_path())
    if process.returncode not in (0, 3):
        raise RuntimeError((process.stderr or process.stdout).strip())
    return result


def prepare_camera_network() -> None:
    """Restore the verified Gemini Ethernet address after a camera power cycle."""
    if os.environ.get("GEMINI_MAC_DIRECT") == "1":
        from mac_live import prepare_direct
        prepare_direct()
        return
    if os.environ.get("PART_POSE_SKIP_CAMERA_PREP", "").strip().lower() in {"1", "true", "yes"}:
        return
    configured = os.environ.get("GEMINI_NETWORK_PREP", "").strip()
    helper = Path(configured) if configured else Path("/home/w/335le/prepare_camera_network.sh")
    if not helper.is_file() or not os.access(helper, os.X_OK):
        raise RuntimeError(f"缺少相机网络恢复脚本：{helper}")
    with NETWORK_LOCK:
        process = subprocess.run(
            [str(helper)], text=True, capture_output=True, timeout=35
        )
    if process.returncode:
        detail = (process.stderr or process.stdout or "无错误详情").strip()
        raise RuntimeError(f"相机网络恢复失败：{detail}")


def validate_capture(path: Path) -> dict:
    metadata_path = path / "metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError(f"抓拍缺少 metadata.json：{path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    width = int(metadata.get("color", {}).get("width", 0))
    height = int(metadata.get("color", {}).get("height", 0))
    if width <= 0 or height <= 0:
        raise RuntimeError("抓拍彩色尺寸无效")
    depth_meta = metadata.get("depth", {})
    cloud_meta = metadata.get("point_cloud", {})
    if (int(depth_meta.get("width", 0)), int(depth_meta.get("height", 0))) != (width, height):
        raise RuntimeError("D2C 深度尺寸与彩色尺寸不一致")
    if (int(cloud_meta.get("width", 0)), int(cloud_meta.get("height", 0))) != (width, height):
        raise RuntimeError("点云尺寸与彩色尺寸不一致")
    required = [path / "color.jpg", path / "depth_mm.pgm", path / "points_xyz32.bin"]
    missing = [item.name for item in required if not item.is_file()]
    if missing:
        raise RuntimeError(f"抓拍文件不完整：{', '.join(missing)}")
    expected_bytes = width * height * 3 * np.dtype(np.float32).itemsize
    if (path / "points_xyz32.bin").stat().st_size != expected_bytes:
        raise RuntimeError("点云文件尺寸与元数据不一致")
    metadata["capture_id"] = path.name
    metadata["capture_path"] = str(path)
    source_coordinates = str(metadata.get("coordinate_system", ""))
    if "left-handed" in source_coordinates:
        # The reused SDK bridge explicitly requests OB_LEFT_HAND_COORDINATE_SYSTEM.
        # Its historical metadata said +Y down, but real corner samples and the
        # SDK convention are +Y up.  Preserve the raw declaration for audit and
        # expose the effective source axes accurately.
        metadata["coordinate_system_reported_by_bridge"] = source_coordinates
        metadata["coordinate_system"] = (
            "color optical left-handed: +X right, +Y up, +Z forward"
        )
    metadata["application_coordinate_system"] = APPLICATION_COORDINATE_SYSTEM
    metadata["application_coordinate_transform"] = (
        "Y_application=-Y_source"
        if "left-handed" in source_coordinates
        else "identity"
    )
    return metadata


def normalize_xyz_coordinates(xyz: np.ndarray, metadata: dict) -> np.ndarray:
    """Return XYZ in the Gemini 330 official right-handed optical convention."""
    source_coordinates = str(metadata.get("coordinate_system", ""))
    if "left-handed" not in source_coordinates:
        return xyz
    normalized = np.asarray(xyz, np.float32).copy()
    normalized[:, :, 1] *= -1.0
    return normalized


def capture_rgbd(*, warmup_frames: int = 8) -> tuple[str, dict]:
    warmup_frames = int(warmup_frames)
    if not 1 <= warmup_frames <= 120:
        raise ValueError("预热帧数必须为 1～120")
    CAPTURES_ROOT.mkdir(parents=True, exist_ok=True)
    capture_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = capture_dir(capture_id)
    with CAPTURE_LOCK:
        path.mkdir(parents=True, exist_ok=False)
        try:
            # The long-lived bridge is already warmed while the Web page is
            # idle.  SAVE is serviced on the next synchronized frame and does
            # not close/reopen the Ethernet camera control channel.
            metadata = CAMERA_SESSION.save_current(path)
        except Exception:
            # The path was uniquely created by this call.  Do not expose a
            # partial capture as a replayable sample after a network failure.
            shutil.rmtree(path, ignore_errors=True)
            raise
    return capture_id, metadata


def import_capture(source: Path, capture_id: str | None = None) -> tuple[str, dict]:
    """Register an existing bridge capture for deterministic offline replay."""
    source = source.resolve()
    validate_capture(source)
    CAPTURES_ROOT.mkdir(parents=True, exist_ok=True)
    capture_id = capture_id or f"import-{source.name}"
    target = capture_dir(capture_id)
    if target.exists():
        return capture_id, validate_capture(target)
    target.mkdir(parents=True)
    for name in ("color.jpg", "depth_mm.pgm", "points_xyz32.bin", "metadata.json"):
        os.link(source / name, target / name)
    return capture_id, validate_capture(target)


def load_capture(capture_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    path = capture_dir(capture_id)
    metadata = validate_capture(path)
    color = cv2.imread(str(path / "color.jpg"), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(path / "depth_mm.pgm"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or depth.dtype != np.uint16:
        raise RuntimeError("无法读取抓拍彩色图或 16 位深度图")
    height, width = color.shape[:2]
    xyz = np.fromfile(path / "points_xyz32.bin", np.float32).reshape(height, width, 3)
    xyz = normalize_xyz_coordinates(xyz, metadata)
    return color, depth, xyz, metadata


def _read_exact(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def stream_frames() -> Iterator[bytes]:
    yield from CAMERA_SESSION.frames()


def stop_stream() -> bool:
    # Kept for API compatibility. Closing one browser preview must never stop
    # the process-wide RGB-D pipeline or make the next capture cold-start.
    return False


def start_camera(*, wait_timeout: float = 0.0) -> None:
    CAMERA_SESSION.supervise()
    if wait_timeout > 0:
        CAMERA_SESSION.wait_for_frame(timeout=wait_timeout)


def camera_status() -> dict:
    return CAMERA_SESSION.status()


def shutdown_camera() -> bool:
    return CAMERA_SESSION.shutdown()
