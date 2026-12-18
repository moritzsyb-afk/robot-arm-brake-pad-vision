#!/usr/bin/env python3
"""Web application for Gemini 335Le part side and orientation enrollment/detection."""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import signal
import shutil
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

from camera import (
    CAPTURES_ROOT,
    camera_status,
    capture_dir,
    capture_rgbd,
    load_capture,
    shutdown_camera,
    start_camera,
    stop_stream,
    stream_frames,
    validate_capture,
)
from core import (
    apply_detection_presentation_order,
    annotate,
    detect_parts,
    enroll_side,
    extract_rgbd_part_mask,
    list_recipe_samples,
    list_recipes,
    limit_detection_results,
    load_recipe,
    shutdown_match_processes,
    warm_match_processes,
    normalized_arrow,
    normalized_polygon_mask,
    recipe_dir,
    set_recipe_sample_active,
    swap_recipe_sides,
    validate_recipe_id,
)
from accelerated_segmenter import (
    accelerated_segmenter_status,
    shutdown_accelerated_segmenter,
    warm_accelerated_segmenter,
)


ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("PART_POSE_DATA_ROOT", ROOT / "data"))
RECIPES_ROOT = DATA_ROOT / "recipes"
SCENE_PATH = DATA_ROOT / "scene.json"
BACKGROUND_PATH = DATA_ROOT / "background_depth.npy"
SCENE_CONFIGS_ROOT = DATA_ROOT / "scene_configs"
ROBOT_TRANSFORM_PATH = DATA_ROOT / "robot_coordinate.json"
TRASH_ROOT = DATA_ROOT / ".trash"
RECIPE_TRASH_ROOT = TRASH_ROOT / "recipes"
SCENE_TRASH_ROOT = TRASH_ROOT / "scene_configs"
RECIPE_BACKGROUND_NAME = "background_depth.npy"
CAPTURE_TIME_RE = re.compile(r"(?:legacy-)?(\d{8}_\d{6}_\d{6})$")
SCENE_CONFIG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
TRASH_ID_RE = re.compile(r"^[^/\\\x00-\x1f]{1,160}$")

DEFAULT_SCENE: dict[str, Any] = {
    "schema_version": 2,
    "active_config_id": None,
    "roi_normalized": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
    "background_capture_id": None,
    "min_height_mm": 4.0,
    "max_height_mm": 250.0,
    "table_zero_image_deg": 0.0,
    "min_score": 0.3,
    "min_margin": 0.005,
}
DEFAULT_ROBOT_TRANSFORM: dict[str, Any] = {
    "schema_version": 1,
    "configured": False,
    "translation_mm": {"x": 0.0, "y": 0.0, "z": 800.0},
    "rotation_deg": {"rx": 180.0, "ry": 0.0, "rz": 0.0},
    "rotation_order": "Rz*Ry*Rx",
}
DEFAULT_MAX_RESULTS = 20
MAX_RESULTS_LIMIT = 20


def detection_max_results(body: dict[str, Any]) -> int:
    raw = body.get("max_results", DEFAULT_MAX_RESULTS)
    try:
        numeric = float(raw)
    except (TypeError, ValueError):
        raise ValueError("最大识别数量必须是 1～20 的整数") from None
    if not np.isfinite(numeric) or not numeric.is_integer():
        raise ValueError("最大识别数量必须是 1～20 的整数")
    value = int(numeric)
    if not 1 <= value <= MAX_RESULTS_LIMIT:
        raise ValueError("最大识别数量必须是 1～20 的整数")
    return value

app = Flask(__name__)
cv2.setNumThreads(max(1, int(os.environ.get("PART_POSE_OPENCV_THREADS", "1"))))


def _validated_robot_transform(value: Any, *, configured: bool) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("坐标转换设置必须是 JSON 对象")
    translation = value.get("translation_mm")
    rotation = value.get("rotation_deg")
    if not isinstance(translation, dict) or not isinstance(rotation, dict):
        raise ValueError("请完整填写机械臂坐标系的 XYZ 平移和 RX/RY/RZ 旋转")

    def number(group: dict[str, Any], key: str, limit: float, label: str) -> float:
        try:
            result = float(group[key])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{label} 必须是数值") from None
        if not math.isfinite(result) or abs(result) > limit:
            raise ValueError(f"{label} 超出允许范围 ±{limit:g}")
        return result

    return {
        "schema_version": 1,
        "configured": bool(configured),
        "translation_mm": {
            axis: number(translation, axis, 1_000_000.0, f"{axis.upper()} 平移")
            for axis in ("x", "y", "z")
        },
        "rotation_deg": {
            axis: number(rotation, axis, 360.0, f"{axis.upper()} 旋转")
            for axis in ("rx", "ry", "rz")
        },
        "rotation_order": "Rz*Ry*Rx",
    }


def load_robot_transform() -> dict[str, Any]:
    if not ROBOT_TRANSFORM_PATH.is_file():
        return json.loads(json.dumps(DEFAULT_ROBOT_TRANSFORM))
    saved = json.loads(ROBOT_TRANSFORM_PATH.read_text(encoding="utf-8"))
    result = _validated_robot_transform(
        saved, configured=bool(saved.get("configured", True))
    )
    if saved.get("updated_at"):
        result["updated_at"] = str(saved["updated_at"])
    return result


def save_robot_transform(value: Any) -> dict[str, Any]:
    result = _validated_robot_transform(value, configured=True)
    result["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    ROBOT_TRANSFORM_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = ROBOT_TRANSFORM_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(ROBOT_TRANSFORM_PATH)
    return result


def transform_camera_position(
    position: Any, transform: dict[str, Any] | None = None
) -> dict[str, float] | None:
    if not isinstance(position, dict):
        return None
    try:
        point = np.asarray(
            [position[axis] for axis in ("x", "y", "z")], dtype=np.float64
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(point)):
        return None
    config = transform or load_robot_transform()
    if not config.get("configured"):
        return None
    rotation = config["rotation_deg"]
    rx, ry, rz = np.deg2rad(
        [rotation[axis] for axis in ("rx", "ry", "rz")]
    )
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rotation_x = np.asarray(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    rotation_y = np.asarray(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rotation_z = np.asarray(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    translation = config["translation_mm"]
    transformed = rotation_z @ rotation_y @ rotation_x @ point + np.asarray(
        [translation[axis] for axis in ("x", "y", "z")], dtype=np.float64
    )
    return {
        axis: round(float(transformed[index]), 3)
        for index, axis in enumerate(("x", "y", "z"))
    }


def apply_robot_coordinates(result: dict[str, Any]) -> dict[str, Any]:
    transform = load_robot_transform()
    result["robot_transform"] = transform
    for detection in result.get("detections", []):
        detection["position_robot_mm"] = transform_camera_position(
            detection.get("position_camera_mm"), transform
        )
    return result


def _json_safe(value: Any) -> Any:
    """Return strict RFC 8259 JSON data, replacing non-finite diagnostics."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _jsonify_detection_result(result: dict[str, Any]):
    """Never send Python's Infinity/NaN extensions to browser JSON.parse."""
    return jsonify(_json_safe(apply_robot_coordinates(result)))

_RECIPE_CACHE_LOCK = threading.Lock()
_RECIPE_CACHE: dict[str, tuple[tuple[tuple[str, int, int], ...], dict[str, Any]]] = {}
_WARMED_MATCH_RECIPE_TOKENS: set[tuple[str, Any]] = set()
_DETECTION_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(1, int(os.environ.get("PART_POSE_PRECOMPUTE_WORKERS", "1"))),
    thread_name_prefix="part-pose-precompute",
)
_DETECTION_CACHE_LOCK = threading.Lock()
_DETECTION_CACHE: dict[tuple[Any, ...], Future] = {}
_STABLE_RESULT_LOCK = threading.Lock()
_STABLE_RESULTS: dict[tuple[Any, ...], dict[str, Any]] = {}
_STABLE_RECENT_REFERENCE_LIMIT = max(
    1, int(os.environ.get("PART_POSE_STABLE_RECENT_REFERENCES", "3"))
)
_LIVE_PREPARE_LOCK = threading.Lock()
_LIVE_PREPARE_FUTURE: Future | None = None
_LIVE_PREPARE_KEY: tuple[Any, ...] | None = None
_ACCELERATED_FULL_WARM_KEYS: set[tuple[Any, ...]] = set()
_LIVE_PREPARE_STATUS: dict[str, Any] = {
    "busy": False,
    "ready": False,
    "error": None,
}


def _recipe_signature(recipe_id: str) -> tuple[tuple[str, int, int], ...]:
    target = recipe_dir(RECIPES_ROOT, recipe_id)
    return tuple(
        (str(path.relative_to(target)), path.stat().st_mtime_ns, path.stat().st_size)
        for path in sorted(target.rglob("*"))
        if path.is_file() and path.suffix in {".json", ".npz", ".npy"}
    )


def load_detection_recipe(recipe_id: str) -> dict[str, Any]:
    """Reuse immutable enrolled features until any recipe file changes."""
    signature = _recipe_signature(recipe_id)
    with _RECIPE_CACHE_LOCK:
        cached = _RECIPE_CACHE.get(recipe_id)
        if cached is not None and cached[0] == signature:
            return cached[1]
    loaded = load_recipe(RECIPES_ROOT, recipe_id)
    loaded["_cache_token"] = signature
    with _RECIPE_CACHE_LOCK:
        _RECIPE_CACHE[recipe_id] = (signature, loaded)
    return loaded


def warm_selected_recipe_processes(recipe: dict[str, Any]) -> None:
    if os.environ.get("PART_POSE_PROCESS_MATCHING", "1") != "1":
        return
    key = (str(recipe["manifest"]["recipe_id"]), recipe.get("_cache_token"))
    with _RECIPE_CACHE_LOCK:
        if key in _WARMED_MATCH_RECIPE_TOKENS:
            return
        _WARMED_MATCH_RECIPE_TOKENS.add(key)
    try:
        warm_match_processes(recipe)
    except Exception:
        with _RECIPE_CACHE_LOCK:
            _WARMED_MATCH_RECIPE_TOKENS.discard(key)
        # A later request still falls back to the normal in-process matcher;
        # camera/status endpoints must not fail because a worker is warming.
        app.logger.exception("matcher worker warmup failed")


def ensure_data_dirs() -> None:
    for path in (
        DATA_ROOT,
        RECIPES_ROOT,
        CAPTURES_ROOT,
        SCENE_CONFIGS_ROOT,
        RECIPE_TRASH_ROOT,
        SCENE_TRASH_ROOT,
    ):
        path.mkdir(parents=True, exist_ok=True)


def _validate_scene_config_id(config_id: str) -> str:
    value = str(config_id).strip()
    if not SCENE_CONFIG_ID_RE.fullmatch(value):
        raise ValueError("场景配置编号无效")
    return value


def _scene_config_dir(config_id: str) -> Path:
    value = _validate_scene_config_id(config_id)
    root = SCENE_CONFIGS_ROOT.resolve()
    target = (root / value).resolve()
    if target.parent != root:
        raise ValueError("场景配置路径越界")
    return target


def _scene_config_name(value: Any) -> str:
    name = str(value or "").strip()
    if not name or len(name) > 80 or any(ord(char) < 32 for char in name):
        raise ValueError("请输入 1～80 个字符的空场/ROI 配置名称")
    return name


def list_scene_configs() -> list[dict[str, Any]]:
    ensure_data_dirs()
    result: list[dict[str, Any]] = []
    for path in sorted(SCENE_CONFIGS_ROOT.glob("*/config.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            item["has_background"] = (path.parent / "background_depth.npy").is_file()
            result.append(item)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return result


def _create_legacy_blue_config() -> None:
    """One-time compatibility migration from the old singleton scene files."""
    if list(SCENE_CONFIGS_ROOT.glob("*/config.json")) or not BACKGROUND_PATH.is_file():
        return
    saved = {}
    if SCENE_PATH.is_file():
        saved = json.loads(SCENE_PATH.read_text(encoding="utf-8"))
    target = _scene_config_dir("blue-bin")
    target.mkdir(parents=True, exist_ok=True)
    config = {
        "schema_version": 1,
        "config_id": "blue-bin",
        "display_name": "蓝框",
        "roi_normalized": saved.get("roi_normalized", DEFAULT_SCENE["roi_normalized"]),
        "background_capture_id": saved.get("background_capture_id"),
        "min_height_mm": float(saved.get("min_height_mm", DEFAULT_SCENE["min_height_mm"])),
        "max_height_mm": float(saved.get("max_height_mm", DEFAULT_SCENE["max_height_mm"])),
        "table_zero_image_deg": float(saved.get("table_zero_image_deg", 0.0)),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "migrated_from_legacy": True,
    }
    shutil.copy2(BACKGROUND_PATH, target / "background_depth.npy")
    (target / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    saved["schema_version"] = 2
    saved["active_config_id"] = "blue-bin"
    SCENE_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")


def load_scene(config_id: str | None = None) -> dict[str, Any]:
    ensure_data_dirs()
    _create_legacy_blue_config()
    scene = dict(DEFAULT_SCENE)
    if SCENE_PATH.is_file():
        saved = json.loads(SCENE_PATH.read_text(encoding="utf-8"))
        scene.update(saved)
    configs = list_scene_configs()
    selected_id = str(config_id or scene.get("active_config_id") or "")
    selected = next((item for item in configs if item.get("config_id") == selected_id), None)
    if config_id and selected is None:
        raise ValueError("所选空场/ROI 配置不存在")
    if selected is None and configs:
        selected = configs[0]
        scene["active_config_id"] = selected["config_id"]
    if selected is not None:
        for field in (
            "roi_normalized",
            "background_capture_id",
            "min_height_mm",
            "max_height_mm",
            "table_zero_image_deg",
        ):
            if field in selected:
                scene[field] = selected[field]
        scene["active_config_id"] = selected["config_id"]
        scene["active_config_name"] = selected["display_name"]
        scene["has_background"] = bool(selected.get("has_background"))
    else:
        scene["active_config_name"] = None
        scene["has_background"] = False
    return scene


def save_scene(scene: dict[str, Any]) -> None:
    ensure_data_dirs()
    transient = {
        "has_background",
        "active_config_name",
        "config_id",
        "display_name",
        "created_at",
        "updated_at",
        "migrated_from_legacy",
    }
    persisted = {key: value for key, value in scene.items() if key not in transient}
    SCENE_PATH.write_text(json.dumps(persisted, ensure_ascii=False, indent=2), encoding="utf-8")


def recipe_roi(
    recipe: dict[str, Any], scene: dict[str, Any], prefer_scene: bool = False
) -> tuple[list[list[float]], str]:
    if prefer_scene and scene.get("active_config_id"):
        return scene["roi_normalized"], "scene_config"
    points = recipe["manifest"].get("roi_normalized")
    if points is not None:
        return points, "recipe"
    return scene["roi_normalized"], "scene"


def recipe_scene_value(recipe: dict[str, Any], scene: dict[str, Any], key: str) -> Any:
    return recipe["manifest"].get(key, scene[key])


def background_is_compatible_capture(capture_id: str, background_capture_id: str | None) -> bool:
    """Do not apply a newer calibration to an older/offline capture.

    The bridge capture id contains wall-clock order.  A live capture taken after
    the active empty-bin calibration may use that calibration.  Imported or
    historical frames without a comparable id safely fall back to adaptive
    depth segmentation instead of subtracting an unrelated tray pose.
    """
    capture_id = str(capture_id)
    background_capture_id = str(background_capture_id or "")
    if not background_capture_id:
        return False
    if capture_id == background_capture_id:
        return True
    capture_match = CAPTURE_TIME_RE.search(capture_id)
    background_match = CAPTURE_TIME_RE.search(background_capture_id)
    return bool(
        capture_match
        and background_match
        and capture_match.group(1) >= background_match.group(1)
    )


def load_detection_background(
    recipe: dict[str, Any],
    scene: dict[str, Any],
    capture_id: str,
    depth_shape: tuple[int, int],
    prefer_scene: bool = False,
) -> tuple[np.ndarray | None, str, str | None]:
    """Select a recipe snapshot, current scene background, or safe fallback."""
    manifest = recipe["manifest"]
    recipe_background_id = manifest.get("background_capture_id")
    recipe_background = recipe_dir(RECIPES_ROOT, manifest["recipe_id"]) / RECIPE_BACKGROUND_NAME
    config_id = scene.get("active_config_id")
    scene_background = (
        _scene_config_dir(str(config_id)) / "background_depth.npy"
        if config_id
        else BACKGROUND_PATH
    )
    scene_candidate = (
        scene_background,
        scene.get("background_capture_id"),
        f"scene_config:{config_id}" if config_id else "scene_background",
    )
    recipe_candidate = (recipe_background, recipe_background_id, "recipe_snapshot")
    candidates = (
        (scene_candidate, recipe_candidate) if prefer_scene else (recipe_candidate, scene_candidate)
    )
    for path, background_id, source in candidates:
        if not path.is_file() or not background_is_compatible_capture(capture_id, background_id):
            continue
        background = np.load(path, allow_pickle=False)
        if background.shape == depth_shape:
            return background, source, str(background_id)
    return None, "adaptive_historical_or_unversioned", None


def detection_height_range(
    recipe: dict[str, Any],
    scene: dict[str, Any],
    background_source: str,
    min_override: float | None = None,
    max_override: float | None = None,
) -> tuple[float, float]:
    """Resolve height thresholds without leaking mutable live state into replay."""
    manifest = recipe["manifest"]
    adaptive_replay = background_source == "adaptive_historical_or_unversioned"
    default_min = 5.0 if adaptive_replay else float(scene["min_height_mm"])
    default_max = 250.0 if adaptive_replay else float(scene["max_height_mm"])
    min_height = float(
        min_override
        if min_override is not None
        else manifest.get("min_height_mm", default_min)
    )
    max_height = float(
        max_override
        if max_override is not None
        else manifest.get("max_height_mm", default_max)
    )
    if not 0.5 <= min_height < max_height <= 1000.0:
        raise ValueError("前景最小/最大高度范围无效")
    return min_height, max_height


def capture_image_path(capture_id: str, name: str) -> Path:
    allowed = {"color.jpg", "annotated.jpg", "results.json"}
    if name not in allowed:
        raise ValueError("不允许读取该抓拍文件")
    path = capture_dir(capture_id) / name
    if not path.is_file():
        raise ValueError(f"抓拍文件不存在：{name}")
    return path


def json_body() -> dict[str, Any]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError("请求正文必须是 JSON 对象")
    return body


def list_deleted_recipes() -> list[dict[str, Any]]:
    ensure_data_dirs()
    result: list[dict[str, Any]] = []
    for metadata_path in sorted(RECIPE_TRASH_ROOT.glob("*/trash.json"), reverse=True):
        try:
            item = json.loads(metadata_path.read_text(encoding="utf-8"))
            item["trash_id"] = metadata_path.parent.name
            result.append(item)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return result


def list_recipes_with_previews() -> list[dict[str, Any]]:
    """Attach one active front/back preview URL, including legacy galleries."""
    recipes = list_recipes(RECIPES_ROOT)
    for recipe in recipes:
        recipe_id = str(recipe.get("recipe_id", ""))
        encoded_recipe_id = quote(recipe_id, safe="")
        manifest_path = recipe_dir(RECIPES_ROOT, recipe_id) / "recipe.json"
        if not recipe.get("updated_at") and manifest_path.is_file():
            recipe["updated_at"] = datetime.fromtimestamp(
                manifest_path.stat().st_mtime
            ).astimezone().isoformat(timespec="seconds")
        try:
            samples = list_recipe_samples(RECIPES_ROOT, recipe_id)
        except ValueError:
            samples = []
        previews: dict[str, str | None] = {}
        for side in ("front", "back"):
            available = [
                item
                for item in samples
                if item.get("side") == side and item.get("active", True)
            ]
            sample = available[0] if available else None
            previews[side] = (
                f"/api/recipe/{encoded_recipe_id}/sample/{side}/"
                f"{quote(str(sample['sample_id']), safe='')}/preview.jpg"
                if sample
                else None
            )
        recipe["preview_urls"] = previews
    return recipes


def rename_recipe_storage(old_recipe_id: str, new_recipe_id: str) -> dict[str, Any]:
    old_id = validate_recipe_id(old_recipe_id)
    new_id = validate_recipe_id(new_recipe_id)
    source = recipe_dir(RECIPES_ROOT, old_id)
    target = recipe_dir(RECIPES_ROOT, new_id)
    manifest_path = source / "recipe.json"
    if not manifest_path.is_file():
        raise ValueError(f"配方不存在：{old_id}")
    if old_id != new_id and target.exists():
        raise ValueError(f"配方名称已存在：{new_id}")
    original_text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(original_text)
    manifest["recipe_id"] = new_id
    manifest["display_name"] = new_id
    manifest["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    temporary = source / ".recipe.rename.tmp"
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    try:
        if source != target:
            source.rename(target)
    except Exception:
        manifest_path.write_text(original_text, encoding="utf-8")
        raise
    return manifest


def _sample_preview(recipe_id: str, side: str, sample_id: str) -> bytes:
    if side not in {"front", "back"} or not re.fullmatch(r"\d{3,}", sample_id):
        raise ValueError("样本编号无效")
    target = recipe_dir(RECIPES_ROOT, recipe_id)
    meta_path = target / f"{side}_samples" / f"{sample_id}.json"
    npz_path = meta_path.with_suffix(".npz")
    if not meta_path.is_file() or not npz_path.is_file():
        raise ValueError("配方样本不存在")
    record = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as sample:
        gray = sample["gray"].astype(np.uint8)
        mask = (sample["mask"] > 0).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    image[mask == 0] = (24, 28, 34)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    color = (60, 210, 80) if side == "front" else (235, 150, 45)
    cv2.drawContours(image, contours, -1, color, 2)
    active = bool(record.get("active", True))
    if not active:
        image = cv2.addWeighted(image, 0.45, np.full_like(image, (35, 35, 90)), 0.55, 0)
        cv2.putText(image, "DELETED", (55, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 230, 255), 2)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("样本预览图编码失败")
    return encoded.tobytes()


@app.errorhandler(ValueError)
def handle_value_error(exc: ValueError):
    return jsonify({"ok": False, "error": str(exc), "error_type": "input"}), 400


@app.errorhandler(RuntimeError)
def handle_runtime_error(exc: RuntimeError):
    return jsonify({"ok": False, "error": str(exc), "error_type": "runtime"}), 503


@app.errorhandler(Exception)
def handle_unexpected(exc: Exception):
    app.logger.error("未处理异常：%s\n%s", exc, traceback.format_exc())
    return jsonify({"ok": False, "error": f"内部错误：{exc}", "error_type": "internal"}), 500


@app.get("/")
def index():
    # The workflow JavaScript is inline.  Do not let a browser restore an old
    # page that still contains the former reusable-capture behaviour after a
    # service update.
    response = app.make_response(render_template("index.html"))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.get("/api/camera/status")
def camera_health():
    return jsonify(ok=True, camera=camera_status())


@app.get("/api/status")
def status():
    camera = camera_status()
    return jsonify(
        {
            "ok": True,
            "camera": camera,
            "scene": load_scene(),
            "scene_configs": list_scene_configs(),
            "recipes": list_recipes_with_previews(),
            "deleted_recipes": list_deleted_recipes(),
            "robot_transform": load_robot_transform(),
            "accelerated_segmentation": accelerated_segmenter_status(),
        }
    )


@app.get("/api/robot-transform")
def robot_transform_status():
    return jsonify({"ok": True, "robot_transform": load_robot_transform()})


@app.post("/api/robot-transform")
def configure_robot_transform():
    return jsonify(
        {"ok": True, "robot_transform": save_robot_transform(json_body())}
    )


def _detection_cache_key(
    recipe_id: str,
    capture_id: str,
    scene_config_id: str | None,
    min_score: float,
    min_margin: float,
    min_height_mm: float | None = None,
    max_height_mm: float | None = None,
    recipe_token: Any = None,
    scene_token: Any = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> tuple[Any, ...]:
    return (
        str(recipe_id),
        str(capture_id),
        str(scene_config_id or ""),
        round(float(min_score), 7),
        round(float(min_margin), 7),
        None if min_height_mm is None else round(float(min_height_mm), 5),
        None if max_height_mm is None else round(float(max_height_mm), 5),
        recipe_token,
        scene_token,
        int(max_results),
    )


def _detection_recipe_token(recipe_id: str) -> tuple[tuple[str, int, int], ...]:
    return _recipe_signature(validate_recipe_id(str(recipe_id)))


def _detection_scene_token(scene_config_id: str | None) -> tuple[Any, ...]:
    if not scene_config_id:
        return ("default",)
    config_path = _scene_config_dir(str(scene_config_id)) / "config.json"
    background_path = _scene_config_dir(str(scene_config_id)) / "background_depth.npy"
    return (
        str(scene_config_id),
        config_path.stat().st_mtime_ns if config_path.is_file() else None,
        config_path.stat().st_size if config_path.is_file() else None,
        background_path.stat().st_mtime_ns if background_path.is_file() else None,
        background_path.stat().st_size if background_path.is_file() else None,
    )


def _stable_foreground(
    depth: np.ndarray,
    background: np.ndarray,
    roi_mask: np.ndarray,
    min_height: float,
    max_height: float,
) -> np.ndarray:
    valid = (depth > 0) & (background > 0) & (roi_mask > 0)
    delta = background.astype(np.float32) - depth.astype(np.float32)
    mask = np.uint8(
        valid & (delta >= float(min_height)) & (delta <= float(max_height))
    ) * 255
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    return cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    ) > 0


def _stable_scene_metrics(
    previous: dict[str, Any],
    color: np.ndarray,
    depth: np.ndarray,
    roi_mask: np.ndarray,
    background: np.ndarray,
    min_height: float,
    max_height: float,
) -> dict[str, Any]:
    old_color = previous["color"]
    old_depth = previous["depth"]
    old_foreground = _stable_foreground(
        old_depth, background, roi_mask, min_height, max_height
    )
    new_foreground = _stable_foreground(
        depth, background, roi_mask, min_height, max_height
    )
    union = int(np.count_nonzero(old_foreground | new_foreground))
    foreground_iou = float(
        np.count_nonzero(old_foreground & new_foreground) / max(union, 1)
    )

    old_gray = cv2.cvtColor(old_color, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    old_edge = cv2.Canny(old_gray, 35, 90) > 0
    new_edge = cv2.Canny(new_gray, 35, 90) > 0
    edge_kernel = np.ones((7, 7), np.uint8)
    old_edge_dilated = cv2.dilate(np.uint8(old_edge), edge_kernel) > 0
    new_edge_dilated = cv2.dilate(np.uint8(new_edge), edge_kernel) > 0
    roi = roi_mask > 0
    edge_forward = float(
        np.count_nonzero(old_edge & new_edge_dilated & roi)
        / max(np.count_nonzero(old_edge & roi), 1)
    )
    edge_reverse = float(
        np.count_nonzero(new_edge & old_edge_dilated & roi)
        / max(np.count_nonzero(new_edge & roi), 1)
    )
    valid_depth = (
        (old_depth > 0)
        & (depth > 0)
        & (old_foreground | new_foreground)
    )
    depth_difference = np.abs(
        old_depth.astype(np.int32) - depth.astype(np.int32)
    )[valid_depth]
    depth_p95 = (
        float(np.percentile(depth_difference, 95))
        if depth_difference.size
        else float("inf")
    )

    current_boundary_support = cv2.dilate(
        np.uint8(new_edge), np.ones((7, 7), np.uint8)
    ) > 0
    old_lab = cv2.cvtColor(old_color, cv2.COLOR_BGR2LAB).astype(np.float32)
    new_lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    contour_support: list[float] = []
    lab_deltas: list[float] = []
    local_depth_deltas: list[float] = []
    texture_correlations: list[float] = []
    for detection in previous["result"].get("detections", []):
        contour = np.asarray(detection.get("contour", []), np.int32)
        if contour.ndim != 2 or contour.shape[0] < 3:
            continue
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        boundary = (mask > 0) & (
            cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0
        )
        contour_support.append(
            float(
                np.count_nonzero(boundary & current_boundary_support)
                / max(np.count_nonzero(boundary), 1)
            )
        )
        interior = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0
        if np.count_nonzero(interior) < 100:
            continue
        lab_deltas.append(
            float(
                np.linalg.norm(
                    np.median(old_lab[interior], axis=0)
                    - np.median(new_lab[interior], axis=0)
                )
            )
        )
        valid_local_depth = interior & (old_depth > 0) & (depth > 0)
        local_depth_deltas.append(
            float(
                abs(
                    np.median(old_depth[valid_local_depth])
                    - np.median(depth[valid_local_depth])
                )
            )
            if np.count_nonzero(valid_local_depth) >= 100
            else float("inf")
        )
        first = old_gray[interior].astype(np.float64)
        second = new_gray[interior].astype(np.float64)
        first -= np.mean(first)
        second -= np.mean(second)
        denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
        texture_correlations.append(
            float(np.dot(first, second) / denominator)
            if denominator > 1e-6
            else 1.0
        )
    metrics = {
        "foreground_iou": foreground_iou,
        "edge_forward": edge_forward,
        "edge_reverse": edge_reverse,
        "depth_p95_mm": depth_p95,
        "contour_support_min": min(contour_support, default=0.0),
        "contour_support_median": float(np.median(contour_support))
        if contour_support
        else 0.0,
        "surface_lab_delta_max": max(lab_deltas, default=float("inf")),
        "surface_depth_delta_max_mm": max(
            local_depth_deltas, default=float("inf")
        ),
        "surface_texture_correlation_min": min(
            texture_correlations, default=0.0
        ),
    }
    # The global edge comparison already allows the calibrated 3 px RGB-D/Canny
    # localization tolerance, while the per-contour check previously allowed
    # only 2 px.  That inconsistency made unchanged low-contrast fitted outlines
    # intermittently fail.  Both checks now use the same 3 px tolerance; the
    # strict support ratios and all foreground, depth, colour and texture gates
    # remain unchanged.
    checks = {
        "detection_count": len(contour_support)
        == len(previous["result"].get("detections", [])),
        "foreground": foreground_iou >= 0.94,
        "global_edges": min(edge_forward, edge_reverse) >= 0.968,
        "global_depth": depth_p95 <= 3.0,
        "outline_min": metrics["contour_support_min"] >= 0.80,
        "outline_median": metrics["contour_support_median"] >= 0.97,
        "surface_colour": metrics["surface_lab_delta_max"] <= 3.0,
        "surface_depth": metrics["surface_depth_delta_max_mm"] <= 2.0,
        "surface_texture": metrics["surface_texture_correlation_min"] >= 0.80,
    }
    metrics["gate_version"] = "rgbd_consensus_v2"
    metrics["failed_checks"] = [name for name, passed in checks.items() if not passed]
    metrics["passed"] = bool(all(checks.values()))
    return metrics


def _stable_reference_candidates(entry: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return newest verified frames first and retain an authoritative anchor."""
    if not entry:
        return []
    if "anchor" not in entry:
        # Backward-compatible with an entry created before the reference-pool
        # format was introduced (and useful for isolated tests).
        return [entry]
    candidates = list(reversed(entry.get("recent", [])))
    anchor = entry.get("anchor")
    if isinstance(anchor, dict):
        candidates.append(anchor)
    return candidates


def _stable_reference(
    color: np.ndarray, depth: np.ndarray, result: dict[str, Any]
) -> dict[str, Any]:
    return {
        "color": color.copy(),
        "depth": depth.copy(),
        "result": json.loads(json.dumps(result, ensure_ascii=False)),
    }


def _remember_authoritative_stable_result(
    key: tuple[Any, ...],
    color: np.ndarray,
    depth: np.ndarray,
    result: dict[str, Any],
) -> None:
    """Reset the pool after a new full recognition establishes scene truth."""
    reference = _stable_reference(color, depth, result)
    with _STABLE_RESULT_LOCK:
        existing = _STABLE_RESULTS.get(key) or {}
        generation = int(existing.get("generation", 0)) + 1
        _STABLE_RESULTS[key] = {
            "anchor": reference,
            "recent": [],
            "generation": generation,
        }


def _remember_verified_stable_frame(
    key: tuple[Any, ...],
    color: np.ndarray,
    depth: np.ndarray,
    result: dict[str, Any],
    *,
    expected_generation: int,
) -> bool:
    """Add sensor diversity without allowing the full-result anchor to drift."""
    reference = _stable_reference(color, depth, result)
    with _STABLE_RESULT_LOCK:
        existing = _STABLE_RESULTS.get(key)
        if not existing:
            return False
        if "anchor" not in existing:
            existing = {"anchor": existing, "recent": [], "generation": 0}
        if int(existing.get("generation", 0)) != int(expected_generation):
            # Another request completed a full recognition while this frame
            # was being verified.  Its newer anchor wins; do not mix scenes.
            return False
        recent = list(existing.get("recent", []))
        recent.append(reference)
        existing["recent"] = recent[-_STABLE_RECENT_REFERENCE_LIMIT:]
        _STABLE_RESULTS[key] = existing
        return True


def _reuse_stable_result(
    previous: dict[str, Any], xyz: np.ndarray
) -> dict[str, Any]:
    result = json.loads(json.dumps(previous["result"], ensure_ascii=False))
    for detection in result.get("detections", []):
        contour = np.asarray(detection.get("contour", []), np.int32)
        if contour.ndim != 2 or contour.shape[0] < 3:
            continue
        mask = np.zeros(xyz.shape[:2], np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        points = xyz[mask > 0]
        valid = points[
            np.all(np.isfinite(points), axis=1) & (points[:, 2] > 0)
        ]
        if len(valid) >= 50:
            median = np.median(valid, axis=0)
            detection["position_camera_mm"] = {
                "x": float(median[0]),
                "y": float(median[1]),
                "z": float(median[2]),
            }
    return apply_detection_presentation_order(result)


def _result_reliable_for_stable_reuse(result: dict[str, Any]) -> bool:
    """Accept only authoritative full results with independently supported contours."""
    detections = list(result.get("detections", []))
    if not detections or any(
        item.get("orientation_best_effort", False) for item in detections
    ):
        return False

    # Classification thresholds can legitimately reject an otherwise
    # well-segmented part. Preserve that rejection, but never treat "accepted"
    # as proof of contour correctness: every final outline needs independent
    # taught-shape and current RGB-D boundary evidence.
    segmentation = result.get("segmentation", {})
    diagnostics = list(
        segmentation.get("partial_dense_outline_fit_diagnostics") or []
    )
    require_applied = bool(diagnostics)
    if not diagnostics:
        diagnostics = [item.get("contour_fit_quality") for item in detections]
        if any(not isinstance(item, dict) for item in diagnostics):
            return False
    if len(diagnostics) != len(detections):
        return False
    return all(
        (bool(item.get("applied")) or not require_applied)
        and bool(item.get("complete_outline_preserved"))
        and float(item.get("owned_source_edge_support_ratio", 0.0)) >= 0.86
        and float(item.get("input_coverage_ratio", 0.0)) >= 0.70
        and float(item.get("target_area_ratio", 0.0)) >= 0.80
        for item in diagnostics
    )


def _run_detection_for_capture(
    body: dict[str, Any],
    capture_id: str,
    *,
    capture_ms: float = 0.0,
) -> dict[str, Any]:
    """Run the unchanged recognition pipeline for one immutable RGB-D frame."""
    total_started = time.perf_counter()
    recipe_id = validate_recipe_id(str(body.get("recipe_id", "")))
    color, depth, xyz, metadata = load_capture(capture_id)
    recipe = load_detection_recipe(recipe_id)
    requested_scene_config = body.get("scene_config_id")
    scene = load_scene(str(requested_scene_config)) if requested_scene_config else load_scene()
    prefer_scene = bool(requested_scene_config)
    roi_points, roi_source = recipe_roi(recipe, scene, prefer_scene=prefer_scene)
    roi_mask = normalized_polygon_mask(color.shape[:2], roi_points)
    background, background_source, background_capture_id = load_detection_background(
        recipe, scene, capture_id, depth.shape, prefer_scene=prefer_scene
    )
    min_height, max_height = detection_height_range(
        recipe,
        scene,
        background_source,
        float(body["min_height_mm"]) if "min_height_mm" in body else None,
        float(body["max_height_mm"]) if "max_height_mm" in body else None,
    )
    preparation_ms = (time.perf_counter() - total_started) * 1000.0
    recognition_started = time.perf_counter()
    min_score = float(body.get("min_score", scene["min_score"]))
    min_margin = float(body.get("min_margin", scene["min_margin"]))
    max_results = detection_max_results(body)
    stable_key = (
        recipe_id,
        recipe.get("_cache_token"),
        scene.get("active_config_id"),
        _detection_scene_token(scene.get("active_config_id")),
        round(min_height, 5),
        round(max_height, 5),
        round(float(scene["table_zero_image_deg"]), 5),
        round(min_score, 7),
        round(min_margin, 7),
    )
    accelerated_new_frame = bool(
        background is not None
        and os.environ.get("PART_POSE_ACCELERATED_SEGMENTATION", "0") == "1"
    )
    with _STABLE_RESULT_LOCK:
        stable_entry = None if accelerated_new_frame else _STABLE_RESULTS.get(stable_key)
        stable_candidates = _stable_reference_candidates(stable_entry)
        stable_generation = int((stable_entry or {}).get("generation", 0))
    stable_metrics = None
    result = None
    if background is not None:
        for reference_index, stable_previous in enumerate(stable_candidates):
            candidate_metrics = _stable_scene_metrics(
                stable_previous,
                color,
                depth,
                roi_mask,
                background,
                min_height,
                max_height,
            )
            candidate_metrics["reference_index"] = reference_index
            candidate_metrics["reference_count"] = len(stable_candidates)
            stable_metrics = candidate_metrics
            if not candidate_metrics["passed"]:
                continue
            result = _reuse_stable_result(stable_previous, xyz)
            result["stable_scene_reuse"] = True
            result["stable_scene_metrics"] = candidate_metrics
            result.setdefault("segmentation", {})[
                "stable_scene_reuse"
            ] = True
            _remember_verified_stable_frame(
                stable_key,
                color,
                depth,
                result,
                expected_generation=stable_generation,
            )
            break
    if result is None:
        warm_selected_recipe_processes(recipe)
        result = detect_parts(
            color,
            depth,
            xyz,
            roi_mask,
            recipe,
            background_depth=background,
            min_height_mm=min_height,
            max_height_mm=max_height,
            table_zero_image_deg=float(scene["table_zero_image_deg"]),
            min_score=min_score,
            min_margin=min_margin,
        )
        result["stable_scene_reuse"] = False
        result["stable_scene_metrics"] = stable_metrics
        reliable_for_reuse = _result_reliable_for_stable_reuse(result)
        if background is not None and reliable_for_reuse and not accelerated_new_frame:
            _remember_authoritative_stable_result(
                stable_key, color, depth, result
            )
    result["stable_scene_cache_ready"] = bool(
        result.get("stable_scene_reuse")
        or (background is not None and _result_reliable_for_stable_reuse(result))
    )
    result = limit_detection_results(result, max_results)
    recognition_ms = (time.perf_counter() - recognition_started) * 1000.0
    result.update(
        {
            "ok": True,
            "capture_id": capture_id,
            "recipe_id": recipe_id,
            "frame_device_timestamp_us": (
                metadata.get("color", {}).get("device_timestamp_us")
                if isinstance(metadata.get("color"), dict)
                else None
            ),
            "device": metadata.get("device"),
            "alignment": metadata.get("alignment"),
            "roi_source": roi_source,
            "roi_normalized": roi_points,
            "background_source": background_source,
            "background_capture_id": background_capture_id,
            "scene_config_id": scene.get("active_config_id"),
            "scene_config_name": scene.get("active_config_name"),
            "height_range_mm": {"min": min_height, "max": max_height},
            "recipe_provisional": bool(recipe["manifest"].get("provisional", False)),
            "semantic_definition": recipe["manifest"].get("semantic_definition"),
            "zero_definition": recipe["manifest"].get("zero_definition"),
            "image_url": f"/api/capture/{capture_id}/annotated.jpg",
            "color_image_url": f"/api/capture/{capture_id}/color.jpg",
            "results_url": f"/api/capture/{capture_id}/results.json",
            "timing_ms": {
                "capture": round(float(capture_ms), 1),
                "preparation": round(preparation_ms, 1),
                "recognition": round(recognition_ms, 1),
                "precompute": round((time.perf_counter() - total_started) * 1000.0, 1),
            },
        }
    )
    path = capture_dir(capture_id)
    cv2.imwrite(str(path / "annotated.jpg"), annotate(color, result), [cv2.IMWRITE_JPEG_QUALITY, 94])
    result["timing_ms"]["total"] = round(
        (time.perf_counter() - total_started) * 1000.0, 1
    )
    safe_result = _json_safe(result)
    (path / "results.json").write_text(
        json.dumps(
            safe_result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return safe_result


def _schedule_detection(body: dict[str, Any], capture_id: str) -> Future | None:
    recipe_id = str(body.get("recipe_id", "")).strip()
    scene_config_id = body.get("scene_config_id")
    if not recipe_id or not scene_config_id:
        return None
    try:
        key = _detection_cache_key(
            recipe_id,
            capture_id,
            str(scene_config_id),
            float(body.get("min_score", DEFAULT_SCENE["min_score"])),
            float(body.get("min_margin", DEFAULT_SCENE["min_margin"])),
            body.get("min_height_mm"),
            body.get("max_height_mm"),
            _detection_recipe_token(recipe_id),
            _detection_scene_token(str(scene_config_id)),
            max_results=detection_max_results(body),
        )
        with _DETECTION_CACHE_LOCK:
            future = _DETECTION_CACHE.get(key)
            if future is None:
                future = _DETECTION_EXECUTOR.submit(
                    _run_detection_for_capture, dict(body), capture_id
                )
                _DETECTION_CACHE[key] = future
            # Keep repeated clicks on the current frame fast without retaining
            # every historical capture forever.
            if len(_DETECTION_CACHE) > 32:
                for old_key, old_future in list(_DETECTION_CACHE.items()):
                    if old_key != key and old_future.done():
                        _DETECTION_CACHE.pop(old_key, None)
                    if len(_DETECTION_CACHE) <= 24:
                        break
            return future
    except Exception:
        app.logger.exception("failed to schedule detection precompute")
        return None


def _live_prepare_key(body: dict[str, Any]) -> tuple[Any, ...]:
    recipe_id = validate_recipe_id(str(body.get("recipe_id", "")))
    scene_config_id = str(body.get("scene_config_id", ""))
    if not scene_config_id:
        raise ValueError("请先选择空场/ROI 配置")
    return (
        recipe_id,
        scene_config_id,
        round(float(body.get("min_score", DEFAULT_SCENE["min_score"])), 7),
        round(float(body.get("min_margin", DEFAULT_SCENE["min_margin"])), 7),
        detection_max_results(body),
        _detection_recipe_token(recipe_id),
        _detection_scene_token(scene_config_id),
    )


def _run_live_prepare(body: dict[str, Any], key: tuple[Any, ...]) -> dict[str, Any]:
    if os.environ.get("PART_POSE_ACCELERATED_SEGMENTATION", "0") == "1":
        started = time.perf_counter()
        recipe = load_detection_recipe(str(key[0]))
        warm_accelerated_segmenter()
        warm_selected_recipe_processes(recipe)
        with _LIVE_PREPARE_LOCK:
            needs_full_kernel_warm = key not in _ACCELERATED_FULL_WARM_KEYS
        warm_result: dict[str, Any] | None = None
        capture_id = None
        try:
            if needs_full_kernel_warm:
                # The dummy model warmup initializes CUDA/RKNN, but the first
                # real ROI shape and full gallery path still used to add
                # 300-500 ms to the first click. Run one disposable current
                # frame through the complete authoritative path for this exact
                # recipe/scene/threshold key. Its result is never reused; it
                # only initializes kernels and per-worker caches.
                capture_id, _ = capture_rgbd(warmup_frames=1)
                warm_result = _run_detection_for_capture(body, capture_id)
                with _LIVE_PREPARE_LOCK:
                    _ACCELERATED_FULL_WARM_KEYS.add(key)
        finally:
            if capture_id is not None:
                shutil.rmtree(capture_dir(capture_id), ignore_errors=True)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "ok": True,
            "key": key,
            "stable_scene_reuse": False,
            "low_latency_ready": True,
            "mode": "accelerated_full_current_frame",
            "timing_ms": {
                "warmup": round(elapsed_ms, 1),
                "full_kernel_warm": bool(needs_full_kernel_warm),
                "discarded_full_recognition": (
                    warm_result.get("timing_ms")
                    if warm_result is not None
                    else None
                ),
            },
            "completed_at": time.time(),
        }
    capture_id = None
    try:
        capture_id, _ = capture_rgbd(warmup_frames=1)
        result = _run_detection_for_capture(body, capture_id)
        return {
            "ok": True,
            "key": key,
            "stable_scene_reuse": bool(result.get("stable_scene_reuse")),
            "low_latency_ready": bool(result.get("stable_scene_cache_ready")),
            "timing_ms": result.get("timing_ms"),
            "completed_at": time.time(),
        }
    finally:
        if capture_id is not None:
            # This directory is created exclusively by this background task
            # and is never exposed as a user capture/replay.
            shutil.rmtree(capture_dir(capture_id), ignore_errors=True)


def _live_prepare_done(future: Future, key: tuple[Any, ...]) -> None:
    global _LIVE_PREPARE_STATUS
    try:
        status = future.result()
    except Exception as exc:
        app.logger.exception("live recognition preparation failed")
        status = {
            "ok": False,
            "key": key,
            "error": str(exc),
            "completed_at": time.time(),
        }
    with _LIVE_PREPARE_LOCK:
        if _LIVE_PREPARE_FUTURE is future:
            _LIVE_PREPARE_STATUS = {
                **status,
                "busy": False,
                "ready": bool(
                    status.get("ok") and status.get("low_latency_ready")
                ),
            }


def _schedule_live_prepare(body: dict[str, Any]) -> dict[str, Any]:
    global _LIVE_PREPARE_FUTURE, _LIVE_PREPARE_KEY, _LIVE_PREPARE_STATUS
    key = _live_prepare_key(body)
    with _LIVE_PREPARE_LOCK:
        if _LIVE_PREPARE_FUTURE is not None and not _LIVE_PREPARE_FUTURE.done():
            return {**_LIVE_PREPARE_STATUS, "busy": True, "scheduled": False}
        future = _DETECTION_EXECUTOR.submit(_run_live_prepare, dict(body), key)
        _LIVE_PREPARE_FUTURE = future
        _LIVE_PREPARE_KEY = key
        _LIVE_PREPARE_STATUS = {
            "busy": True,
            "ready": False,
            "scheduled": True,
            "error": None,
        }
        future.add_done_callback(lambda done: _live_prepare_done(done, key))
        return dict(_LIVE_PREPARE_STATUS)


def _live_prepare_status() -> dict[str, Any]:
    with _LIVE_PREPARE_LOCK:
        status = dict(_LIVE_PREPARE_STATUS)
        status.pop("key", None)
        if _LIVE_PREPARE_KEY is not None:
            status["recipe_id"] = _LIVE_PREPARE_KEY[0]
            status["scene_config_id"] = _LIVE_PREPARE_KEY[1]
            status["min_score"] = _LIVE_PREPARE_KEY[2]
            status["min_margin"] = _LIVE_PREPARE_KEY[3]
            status["max_results"] = _LIVE_PREPARE_KEY[4]
        return status


@app.post("/api/capture")
def capture():
    body = request.get_json(silent=True) or {}
    detection_max_results(body)
    started = time.perf_counter()
    capture_id, metadata = capture_rgbd(warmup_frames=int(body.get("warmup_frames", 8)))
    _schedule_detection(body, capture_id)
    return jsonify(
        {
            "ok": True,
            "capture_id": capture_id,
            "image_url": f"/api/capture/{capture_id}/color.jpg",
            "metadata": metadata,
            "capture_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }
    )


@app.get("/api/capture/<capture_id>/<name>")
def capture_file(capture_id: str, name: str):
    path = capture_image_path(capture_id, name)
    if path.suffix == ".json":
        response = send_file(path, mimetype="application/json", max_age=0)
    else:
        response = send_file(path, mimetype="image/jpeg", max_age=0)
    # Each capture is immutable, but explicitly disabling browser reuse makes
    # the right-hand canvas contract auditable even when a replay URL is used
    # more than once during manual review.
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.get("/api/camera/stream")
def color_stream():
    frames = stream_frames()
    try:
        first_jpeg = next(frames)
    except StopIteration as exc:
        raise RuntimeError("Gemini 实时预览未收到彩色帧，请检查相机网络或重新上电") from exc

    def multipart():
        try:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + first_jpeg + b"\r\n"
            for jpeg in frames:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        finally:
            frames.close()

    return Response(stream_with_context(multipart()), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/camera/stream/stop")
def stop_color_stream():
    return jsonify({"ok": True, "stopped": stop_stream()})


@app.post("/api/scene/background")
def configure_background():
    body = json_body()
    display_name = _scene_config_name(body.get("name"))
    capture_id = str(body.get("capture_id", ""))
    color, depth, _, metadata = load_capture(capture_id)
    roi = body.get("roi_normalized")
    roi_mask = normalized_polygon_mask(color.shape[:2], roi)
    valid_ratio = float(np.count_nonzero((depth > 0) & (roi_mask > 0)) / max(1, np.count_nonzero(roi_mask)))
    if valid_ratio < 0.20:
        raise ValueError(
            f"空场工作区深度有效率只有 {valid_ratio:.1%}，低于最低保存要求 20%；"
            "请缩小 ROI、避开反光/无深度区域后重拍"
        )
    warning = (
        f"该 ROI 深度有效率为 {valid_ratio:.1%}，配置已保存；"
        "无效深度区域识别时会自动旁路背景差分，生产前建议改善到 65% 以上。"
        if valid_ratio < 0.65
        else None
    )
    scene = load_scene()
    existing = next(
        (item for item in list_scene_configs() if item.get("display_name") == display_name),
        None,
    )
    config_id = (
        str(existing["config_id"])
        if existing
        else "cfg-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    config = {
        "schema_version": 1,
        "config_id": config_id,
        "display_name": display_name,
        "roi_normalized": roi,
        "background_capture_id": capture_id,
        "min_height_mm": float(body.get("min_height_mm", scene["min_height_mm"])),
        "max_height_mm": float(body.get("max_height_mm", scene["max_height_mm"])),
        "table_zero_image_deg": float(scene.get("table_zero_image_deg", 0.0)),
        "created_at": (existing or {}).get(
            "created_at", datetime.now().astimezone().isoformat(timespec="seconds")
        ),
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    table_arrow = body.get("table_zero_arrow")
    if table_arrow:
        _, _, table_angle = normalized_arrow(color.shape[:2], table_arrow)
        config["table_zero_image_deg"] = table_angle
    if not 0.5 <= config["min_height_mm"] < config["max_height_mm"] <= 1000:
        raise ValueError("前景最小/最大高度范围无效")
    target = _scene_config_dir(config_id)
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "background_depth.npy", depth, allow_pickle=False)
    (target / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    scene.update(config)
    scene["active_config_id"] = config_id
    save_scene(scene)
    return jsonify(
        {
            "ok": True,
            "scene": load_scene(),
            "scene_configs": list_scene_configs(),
            "saved_config": config,
            "background_valid_ratio": valid_ratio,
            "warning": warning,
            "metadata": metadata,
        }
    )


@app.post("/api/scene/config/activate")
def activate_scene_config():
    body = json_body()
    config_id = _validate_scene_config_id(str(body.get("config_id", "")))
    config_path = _scene_config_dir(config_id) / "config.json"
    if not config_path.is_file():
        raise ValueError("空场/ROI 配置不存在")
    scene = load_scene()
    scene["active_config_id"] = config_id
    save_scene(scene)
    return jsonify({"ok": True, "scene": load_scene(), "scene_configs": list_scene_configs()})


@app.delete("/api/scene/config/<config_id>")
def delete_scene_config(config_id: str):
    config_id = _validate_scene_config_id(config_id)
    scene = load_scene()
    if scene.get("active_config_id") == config_id:
        raise ValueError("不能删除当前正在使用的配置，请先选择并启用另一套配置")
    target = _scene_config_dir(config_id)
    if not (target / "config.json").is_file():
        raise ValueError("空场/ROI 配置不存在")
    trash_name = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "__" + config_id
    target.rename(SCENE_TRASH_ROOT / trash_name)
    return jsonify({"ok": True, "scene_configs": list_scene_configs()})


@app.post("/api/scene/configure")
def configure_scene():
    body = json_body()
    scene = load_scene()
    for field in ("min_height_mm", "max_height_mm", "min_score", "min_margin"):
        if field in body:
            scene[field] = float(body[field])
    if not 0.5 <= scene["min_height_mm"] < scene["max_height_mm"] <= 1000:
        raise ValueError("前景高度范围无效")
    if not 0 <= scene["min_score"] <= 1 or not 0 <= scene["min_margin"] <= 1:
        raise ValueError("匹配阈值必须在 0～1")
    save_scene(scene)
    return jsonify({"ok": True, "scene": load_scene()})


def active_scene_background_path(scene: dict[str, Any]) -> Path:
    config_id = scene.get("active_config_id")
    return (
        _scene_config_dir(str(config_id)) / "background_depth.npy"
        if config_id
        else BACKGROUND_PATH
    )


@app.post("/api/recipe/enroll")
def enroll_recipe_side():
    body = json_body()
    capture_id = str(body.get("capture_id", ""))
    color, depth, xyz, _ = load_capture(capture_id)
    scene = load_scene()
    active_background = active_scene_background_path(scene)
    background = np.load(active_background, allow_pickle=False) if active_background.is_file() else None
    if background is not None and background.shape != depth.shape:
        background = None
    manifest = enroll_side(
        RECIPES_ROOT,
        str(body.get("recipe_id", "")),
        str(body.get("side", "")),
        color,
        depth,
        xyz,
        body.get("polygon_normalized", []),
        body.get("arrow_normalized", []),
        capture_id,
        append=bool(body.get("append", True)),
        mask_mode=str(body.get("mask_mode", "manual_contour")),
        background_depth=background,
        min_height_mm=float(body.get("min_height_mm", scene["min_height_mm"])),
        max_height_mm=float(body.get("max_height_mm", scene["max_height_mm"])),
    )
    # Freeze the calibrated ROI, height contract, and empty-bin depth into a
    # new recipe.  Switching recipes must not silently substitute another
    # tray/background calibration.
    target = recipe_dir(RECIPES_ROOT, manifest["recipe_id"])
    manifest_changed = False
    if "roi_normalized" not in manifest:
        manifest["roi_normalized"] = scene["roi_normalized"]
        manifest_changed = True
    if "min_height_mm" not in manifest:
        manifest["min_height_mm"] = float(body.get("min_height_mm", scene["min_height_mm"]))
        manifest["max_height_mm"] = float(body.get("max_height_mm", scene["max_height_mm"]))
        manifest_changed = True
    recipe_background = target / RECIPE_BACKGROUND_NAME
    if (
        "background_capture_id" not in manifest
        and active_background.is_file()
        and scene.get("background_capture_id")
    ):
        shutil.copy2(active_background, recipe_background)
        manifest["background_capture_id"] = scene["background_capture_id"]
        manifest["background_depth_file"] = RECIPE_BACKGROUND_NAME
        manifest["scene_config_id"] = scene.get("active_config_id")
        manifest["scene_config_name"] = scene.get("active_config_name")
        manifest_changed = True
    if manifest_changed:
        (target / "recipe.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return jsonify({"ok": True, "recipe": manifest, "recipes": list_recipes(RECIPES_ROOT)})


@app.post("/api/recipe/mask-preview")
def preview_recipe_mask():
    body = json_body()
    capture_id = str(body.get("capture_id", ""))
    color, depth, _, _ = load_capture(capture_id)
    scene = load_scene()
    active_background = active_scene_background_path(scene)
    background = np.load(active_background, allow_pickle=False) if active_background.is_file() else None
    if background is not None and background.shape != depth.shape:
        background = None
    _, diagnostic = extract_rgbd_part_mask(
        color,
        depth,
        body.get("polygon_normalized", []),
        background_depth=background,
        min_height_mm=float(body.get("min_height_mm", scene["min_height_mm"])),
        max_height_mm=float(body.get("max_height_mm", scene["max_height_mm"])),
    )
    contour = diagnostic.pop("contour_normalized")
    return jsonify(
        {
            "ok": True,
            "capture_id": capture_id,
            "contour_normalized": contour,
            "segmentation": diagnostic,
        }
    )


@app.post("/api/recipe/configure")
def configure_recipe():
    body = json_body()
    recipe_id = validate_recipe_id(str(body.get("recipe_id", "")))
    target = recipe_dir(RECIPES_ROOT, recipe_id)
    manifest_path = target / "recipe.json"
    if not manifest_path.is_file():
        raise ValueError(f"配方不存在：{recipe_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    symmetry_order = int(body.get("symmetry_order", manifest.get("symmetry_order", 1)))
    if symmetry_order not in (1, 2, 3, 4, 6, 8):
        raise ValueError("对称阶数只支持 1、2、3、4、6、8")
    manifest["symmetry_order"] = symmetry_order
    manifest["angle_period_deg"] = 360.0 / symmetry_order
    if "roi_normalized" in body:
        roi = body["roi_normalized"]
        # Validation is resolution independent; the real-size mask is built at
        # detection time.
        normalized_polygon_mask((1000, 1000), roi)
        manifest["roi_normalized"] = roi
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"ok": True, "recipe": manifest})


@app.post("/api/recipe/rename")
def rename_recipe():
    body = json_body()
    old_id = validate_recipe_id(str(body.get("recipe_id", "")))
    new_id = validate_recipe_id(str(body.get("new_recipe_id", "")).strip())
    manifest = rename_recipe_storage(old_id, new_id)
    with _RECIPE_CACHE_LOCK:
        _RECIPE_CACHE.pop(old_id, None)
        _RECIPE_CACHE.pop(new_id, None)
        stale_warm_keys = {
            key for key in _WARMED_MATCH_RECIPE_TOKENS if key[0] in {old_id, new_id}
        }
        _WARMED_MATCH_RECIPE_TOKENS.difference_update(stale_warm_keys)
    with _DETECTION_CACHE_LOCK:
        _DETECTION_CACHE.clear()
    with _STABLE_RESULT_LOCK:
        _STABLE_RESULTS.clear()
    return jsonify(
        {"ok": True, "recipe": manifest, "recipes": list_recipes_with_previews()}
    )


@app.get("/api/recipe/<recipe_id>/samples")
def recipe_samples(recipe_id: str):
    recipe_id = validate_recipe_id(recipe_id)
    samples = list_recipe_samples(RECIPES_ROOT, recipe_id)
    encoded_recipe_id = quote(recipe_id, safe="")
    for item in samples:
        item["preview_url"] = (
            f"/api/recipe/{encoded_recipe_id}/sample/{item['side']}/{item['sample_id']}/preview.jpg"
        )
    return jsonify({"ok": True, "recipe_id": recipe_id, "samples": samples})


@app.get("/api/recipe/<recipe_id>/sample/<side>/<sample_id>/preview.jpg")
def recipe_sample_preview(recipe_id: str, side: str, sample_id: str):
    return Response(_sample_preview(recipe_id, side, sample_id), mimetype="image/jpeg")


@app.post("/api/recipe/sample/state")
def change_recipe_sample_state():
    body = json_body()
    recipe_id = validate_recipe_id(str(body.get("recipe_id", "")))
    side = str(body.get("side", ""))
    sample_id = str(body.get("sample_id", ""))
    active = body.get("active")
    if not isinstance(active, bool):
        raise ValueError("active 必须是布尔值")
    manifest = set_recipe_sample_active(RECIPES_ROOT, recipe_id, side, sample_id, active)
    return jsonify(
        {
            "ok": True,
            "recipe": manifest,
            "recipes": list_recipes(RECIPES_ROOT),
            "samples": list_recipe_samples(RECIPES_ROOT, recipe_id),
        }
    )


@app.delete("/api/recipe/<recipe_id>")
def delete_recipe(recipe_id: str):
    recipe_id = validate_recipe_id(recipe_id)
    body = json_body()
    if str(body.get("confirmation_text", "")).strip() != recipe_id:
        raise ValueError("为防止误删，请输入完整配方名确认")
    target = recipe_dir(RECIPES_ROOT, recipe_id)
    if not (target / "recipe.json").is_file():
        raise ValueError(f"配方不存在：{recipe_id}")
    trash_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "__" + recipe_id
    trash_target = RECIPE_TRASH_ROOT / trash_id
    target.rename(trash_target)
    (trash_target / "trash.json").write_text(
        json.dumps(
            {
                "recipe_id": recipe_id,
                "display_name": recipe_id,
                "deleted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return jsonify(
        {
            "ok": True,
            "recipes": list_recipes(RECIPES_ROOT),
            "deleted_recipes": list_deleted_recipes(),
        }
    )


@app.post("/api/recipe/restore")
def restore_recipe():
    body = json_body()
    trash_id = str(body.get("trash_id", "")).strip()
    if not TRASH_ID_RE.fullmatch(trash_id) or trash_id in {".", ".."}:
        raise ValueError("回收站记录编号无效")
    trash_target = (RECIPE_TRASH_ROOT / trash_id).resolve()
    if trash_target.parent != RECIPE_TRASH_ROOT.resolve() or not trash_target.is_dir():
        raise ValueError("回收站中的配方不存在")
    metadata_path = trash_target / "trash.json"
    if not metadata_path.is_file():
        raise ValueError("回收站配方元数据缺失")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recipe_id = validate_recipe_id(str(metadata.get("recipe_id", "")))
    target = recipe_dir(RECIPES_ROOT, recipe_id)
    if target.exists():
        raise ValueError("同名配方已存在，不能覆盖恢复")
    trash_target.rename(target)
    (target / "trash.json").unlink()
    return jsonify(
        {
            "ok": True,
            "recipes": list_recipes(RECIPES_ROOT),
            "deleted_recipes": list_deleted_recipes(),
        }
    )


@app.post("/api/recipe/confirm")
def confirm_recipe_semantics():
    body = json_body()
    recipe_id = validate_recipe_id(str(body.get("recipe_id", "")))
    if str(body.get("confirmation_text", "")).strip() != "确认":
        raise ValueError("为防止误操作，请在确认文字中输入：确认")
    front_definition = str(body.get("front_definition", "")).strip()
    back_definition = str(body.get("back_definition", "")).strip()
    zero_definition = str(body.get("zero_definition", "")).strip()
    if min(len(front_definition), len(back_definition), len(zero_definition)) < 2:
        raise ValueError("请完整填写正面、反面和 0° 的工艺定义")
    mapping = str(body.get("mapping", "keep"))
    if mapping not in {"keep", "swap"}:
        raise ValueError("正反映射只能是 keep 或 swap")
    if mapping == "swap":
        swap_recipe_sides(RECIPES_ROOT, recipe_id)
    target = recipe_dir(RECIPES_ROOT, recipe_id)
    manifest_path = target / "recipe.json"
    if not manifest_path.is_file():
        raise ValueError(f"配方不存在：{recipe_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    angle_offset = float(body.get("output_angle_offset_deg", manifest.get("output_angle_offset_deg", 0.0)))
    if not np.isfinite(angle_offset) or not -180.0 <= angle_offset <= 180.0:
        raise ValueError("0° 修正量必须在 -180～180°")
    manifest.update(
        {
            "provisional": False,
            "production_confirmed": True,
            "semantic_definition": f"front={front_definition}；back={back_definition}",
            "front_definition": front_definition,
            "back_definition": back_definition,
            "zero_definition": zero_definition,
            "output_angle_offset_deg": angle_offset,
            "confirmed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "confirmation_mapping_action": mapping,
        }
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"ok": True, "recipe": manifest, "recipes": list_recipes(RECIPES_ROOT)})


@app.post("/api/detect")
def detect():
    total_started = time.perf_counter()
    phase_started = total_started
    body = json_body()
    max_results = detection_max_results(body)
    request_started = time.perf_counter()
    recipe_id = validate_recipe_id(str(body.get("recipe_id", "")))
    requested_capture_id = body.get("capture_id")
    requested_frame_mode = str(body.get("frame_mode", "")).strip()
    frame_mode = requested_frame_mode or (
        "frozen_capture" if requested_capture_id else "live_current"
    )
    if frame_mode not in {"live_current", "frozen_capture"}:
        raise ValueError("frame_mode 必须为 live_current 或 frozen_capture")
    if frame_mode == "frozen_capture":
        if not requested_capture_id:
            raise ValueError("定格帧回放缺少抓拍编号")
        capture_id = str(requested_capture_id)
        validate_capture(capture_dir(capture_id))
    else:
        # A stale capture_id restored by an old browser page must never turn a
        # live recognition click into a replay.  The explicit live mode is
        # authoritative and always obtains a new synchronized RGB-D frame.
        capture_id, _ = capture_rgbd(warmup_frames=int(body.get("warmup_frames", 5)))
    capture_ms = (time.perf_counter() - phase_started) * 1000.0
    client_request_id = str(body.get("client_request_id", ""))[:160]
    cache_key = _detection_cache_key(
        recipe_id,
        capture_id,
        body.get("scene_config_id"),
        float(body.get("min_score", DEFAULT_SCENE["min_score"])),
        float(body.get("min_margin", DEFAULT_SCENE["min_margin"])),
        body.get("min_height_mm"),
        body.get("max_height_mm"),
        _detection_recipe_token(recipe_id),
        _detection_scene_token(str(body.get("scene_config_id") or "")),
        max_results=max_results,
    )
    with _DETECTION_CACHE_LOCK:
        cached_future = _DETECTION_CACHE.get(cache_key)
    if cached_future is not None:
        # The precompute owns persistence and annotation.  Waiting here is
        # usually only a few milliseconds when the user has just finished
        # drawing/configuring after the RGB-D frame was captured.
        try:
            result = cached_future.result()
        except Exception:
            # A background precompute is an optimization only.  If a worker
            # fails (for example because a recipe was edited while it ran),
            # discard that future and execute the normal authoritative path.
            with _DETECTION_CACHE_LOCK:
                if _DETECTION_CACHE.get(cache_key) is cached_future:
                    _DETECTION_CACHE.pop(cache_key, None)
            app.logger.exception("recognition precompute failed; falling back")
            result = _run_detection_for_capture(body, capture_id, capture_ms=capture_ms)
            result["timing_ms"]["total"] = round(
                (time.perf_counter() - total_started) * 1000.0, 1
            )
            result["frame_source"] = frame_mode
            result["fresh_capture"] = frame_mode == "live_current"
            result["client_request_id"] = client_request_id or None
            return _jsonify_detection_result(result)
        result = json.loads(json.dumps(result, ensure_ascii=False))
        result["timing_ms"]["capture"] = round(capture_ms, 1)
        result["timing_ms"]["precomputed"] = True
        # Report the latency experienced by the recognition click separately
        # from the background compute time spent after frame capture.
        interaction_ms = (time.perf_counter() - request_started) * 1000.0
        result["timing_ms"]["recognition_click"] = round(interaction_ms, 1)
        result["timing_ms"]["total"] = round(
            (time.perf_counter() - total_started) * 1000.0, 1
        )
        result["frame_source"] = frame_mode
        result["fresh_capture"] = frame_mode == "live_current"
        result["client_request_id"] = client_request_id or None
        return _jsonify_detection_result(result)
    result = _run_detection_for_capture(body, capture_id, capture_ms=capture_ms)
    result["timing_ms"]["total"] = round(
        (time.perf_counter() - total_started) * 1000.0, 1
    )
    result["frame_source"] = frame_mode
    result["fresh_capture"] = frame_mode == "live_current"
    result["client_request_id"] = client_request_id or None
    return _jsonify_detection_result(result)


@app.post("/api/detect/prepare")
def prepare_detection():
    """Start recognition preparation without changing the captured frame."""
    body = json_body()
    detection_max_results(body)
    capture_id = str(body.get("capture_id", ""))
    if not capture_id:
        raise ValueError("缺少抓拍编号")
    validate_capture(capture_dir(capture_id))
    future = _schedule_detection(body, capture_id)
    return jsonify({"ok": True, "scheduled": future is not None, "capture_id": capture_id})


@app.post("/api/detect/live-prepare")
def prepare_live_detection():
    """Continuously prepare the latest RGB-D scene for a low-latency click."""
    body = json_body()
    status = _schedule_live_prepare(body)
    return jsonify({"ok": True, **status})


@app.get("/api/detect/live-prepare/status")
def live_detection_status():
    return jsonify({"ok": True, **_live_prepare_status()})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini 335Le 零件正反面与朝向快速示教系统")
    parser.add_argument("--host", default=os.environ.get("PART_POSE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PART_POSE_PORT", "5002")))
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def _handle_shutdown_signal(signum: int, _frame: Any) -> None:
    """Let normal service termination run registered resource cleanup."""
    raise SystemExit(128 + int(signum))


if __name__ == "__main__":
    ensure_data_dirs()
    args = parse_args()
    start_camera(wait_timeout=0.0)
    try:
        accelerated_status = warm_accelerated_segmenter()
        if accelerated_status.get("enabled"):
            app.logger.info(
                "加速分割常驻进程已预热，PID=%s", accelerated_status.get("pid")
            )
    except Exception as exc:
        app.logger.error("加速分割预热失败，将保留经典识别回退：%s", exc)
    atexit.register(shutdown_camera)
    atexit.register(shutdown_accelerated_segmenter)
    atexit.register(shutdown_match_processes)
    atexit.register(lambda: _DETECTION_EXECUTOR.shutdown(wait=False, cancel_futures=True))
    # SIGTERM does not run atexit handlers by default. Convert normal service
    # stop/restart requests into a graceful interpreter exit; the accelerator
    # also has a direct-parent watchdog for crashes and forced termination.
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        threaded=True,
        use_reloader=False,
    )
