#!/usr/bin/env python3
"""RGB-D one-shot part recipe enrollment and rigid side/orientation matching."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import time
import re
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


CANVAS_SIZE = 256
CANVAS_MARGIN = 18
RECIPE_SCHEMA = 3
RECOGNITION_PROFILE_DENSE_RGBD_V2 = "dense_rgbd_v2"
SIDE_NAMES = ("front", "back")
RECIPE_RE = re.compile(r"^[^/\\\x00-\x1f]{1,64}$")
GRABCUT_LOCK = threading.Lock()
ORIENTATION_180_MIN_MARGIN = 0.012
Z_LAYER_TOLERANCE_MM = 8.0
_MATCH_PROCESS_POOL: ProcessPoolExecutor | None = None
_MATCH_PROCESS_POOL_LOCK = threading.Lock()
_WORKER_RECIPES: dict[tuple[Any, ...], dict[str, Any]] = {}
_MATCH_WORKER_MODE = False


def wrap_360(angle: float) -> float:
    return float(angle % 360.0)


def wrap_180(angle: float) -> float:
    value = float((angle + 180.0) % 360.0 - 180.0)
    return 180.0 if value <= -180.0 + 1e-9 else value


def wrap_period_closed(angle: float, period: float) -> float:
    half = period * 0.5
    value = float((angle + half) % period - half)
    return half if value <= -half + 1e-9 else value


def angular_error(a: float, b: float, period: float = 360.0) -> float:
    half = period * 0.5
    return abs((a - b + half) % period - half)


def _detection_match_percent(detection: dict[str, Any]) -> float:
    """Return the finite match percentage used by both presentation orders."""
    try:
        value = float(detection.get("score", 0.0)) * 100.0
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def sort_detections_by_z_layers(
    detections: list[dict[str, Any]],
    *,
    layer_tolerance_mm: float = Z_LAYER_TOLERANCE_MM,
) -> list[dict[str, Any]]:
    """Sort from each remaining minimum Z, then by match score within a layer."""
    tolerance = float(layer_tolerance_mm)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Z 层级容差必须是非负有限数值")

    available: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    for original_index, detection in enumerate(detections):
        item = dict(detection)
        position = item.get("position_camera_mm")
        try:
            z = float(position["z"])
        except (KeyError, TypeError, ValueError):
            z = float("nan")
        entry = {"item": item, "original_index": original_index, "z": z}
        (available if math.isfinite(z) else unavailable).append(entry)

    remaining = sorted(
        available, key=lambda entry: (entry["z"], entry["original_index"])
    )
    ordered: list[dict[str, Any]] = []
    layer = 1
    while remaining:
        base_z = remaining[0]["z"]
        current = [
            entry
            for entry in remaining
            if entry["z"] - base_z <= tolerance + 1e-9
        ]
        remaining = [
            entry
            for entry in remaining
            if entry["z"] - base_z > tolerance + 1e-9
        ]
        current.sort(
            key=lambda entry: (
                -_detection_match_percent(entry["item"]),
                entry["z"],
                entry["original_index"],
            )
        )
        for entry in current:
            entry["item"]["z_layer"] = layer
            entry["item"]["z_layer_min_mm"] = round(base_z, 3)
            entry["item"]["z_layer_offset_mm"] = round(entry["z"] - base_z, 3)
            ordered.append(entry)
        layer += 1

    unavailable.sort(
        key=lambda entry: (
            -_detection_match_percent(entry["item"]),
            entry["original_index"],
        )
    )
    for entry in unavailable:
        entry["item"]["z_layer"] = None
        entry["item"].pop("z_layer_min_mm", None)
        entry["item"].pop("z_layer_offset_mm", None)
        ordered.append(entry)

    output: list[dict[str, Any]] = []
    for rank, entry in enumerate(ordered, 1):
        item = entry["item"]
        item["sort_rank"] = rank
        item["index"] = rank
        output.append(item)
    return output


def assign_display_numbers_by_match(
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Number boxes in the result-panel order: match score descending."""
    visual_order = sorted(
        range(len(detections)),
        key=lambda index: (-_detection_match_percent(detections[index]), index),
    )
    number_by_index = {
        detection_index: display_number
        for display_number, detection_index in enumerate(visual_order, 1)
    }
    output: list[dict[str, Any]] = []
    for index, detection in enumerate(detections):
        item = dict(detection)
        item["display_number"] = number_by_index[index]
        output.append(item)
    return output


def apply_detection_presentation_order(
    result: dict[str, Any],
    *,
    layer_tolerance_mm: float = Z_LAYER_TOLERANCE_MM,
) -> dict[str, Any]:
    """Attach result-panel numbering and multi-level object-sort metadata."""
    detections = sort_detections_by_z_layers(
        list(result.get("detections", [])),
        layer_tolerance_mm=layer_tolerance_mm,
    )
    result["detections"] = assign_display_numbers_by_match(detections)
    result["z_layer_tolerance_mm"] = float(layer_tolerance_mm)
    result["z_layer_count"] = max(
        (int(item.get("z_layer") or 0) for item in result["detections"]),
        default=0,
    )
    return result


def limit_detection_results(
    result: dict[str, Any], max_results: int
) -> dict[str, Any]:
    """Keep the strongest matches up to a requested presentation limit."""
    try:
        numeric = float(max_results)
    except (TypeError, ValueError):
        raise ValueError("最大识别数量必须是 1～20 的整数") from None
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError("最大识别数量必须是 1～20 的整数")
    limit = int(numeric)
    if not 1 <= limit <= 20:
        raise ValueError("最大识别数量必须是 1～20 的整数")
    detections = list(result.get("detections", []))
    selected_indices = sorted(
        range(len(detections)),
        key=lambda index: (-_detection_match_percent(detections[index]), index),
    )[:limit]
    result["detections_before_limit"] = len(detections)
    result["results_truncated"] = max(0, len(detections) - len(selected_indices))
    result["max_results"] = limit
    result["detections"] = [detections[index] for index in selected_indices]
    result["count"] = len(result["detections"])
    result["accepted_count"] = sum(
        bool(item.get("accepted")) for item in result["detections"]
    )
    result["rejected_count"] = sum(
        not bool(item.get("accepted")) for item in result["detections"]
    )
    return apply_detection_presentation_order(result)


def validate_recipe_id(recipe_id: str) -> str:
    value = str(recipe_id).strip()
    if not RECIPE_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError("配方名必须为 1～64 个字符，且不能包含路径分隔符或控制字符")
    return value


def recipe_dir(recipes_root: Path, recipe_id: str) -> Path:
    recipe_id = validate_recipe_id(recipe_id)
    root = recipes_root.resolve()
    path = (root / recipe_id).resolve()
    if path.parent != root:
        raise ValueError("配方路径越界")
    return path


def normalized_polygon_mask(shape: tuple[int, int], points: Iterable[Iterable[float]]) -> np.ndarray:
    arr = np.asarray(list(points), np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or not 3 <= len(arr) <= 200:
        raise ValueError("零件轮廓必须包含 3～200 个归一化点")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(arr > 1):
        raise ValueError("轮廓坐标必须在 0～1 范围内")
    height, width = shape
    px = arr * [max(1, width - 1), max(1, height - 1)]
    if abs(cv2.contourArea(px.astype(np.float32))) < 100:
        raise ValueError("零件轮廓面积过小")
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.rint(px).astype(np.int32)], 255)
    return mask


def extract_white_paper_part_mask(
    color: np.ndarray,
    depth_mm: np.ndarray,
    polygon_normalized: Iterable[Iterable[float]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract one complete part from a loose polygon drawn over white paper.

    The polygon is a sampling region, not an object contour.  Its inner border
    must contain visible paper.  Robust paper colour/depth estimates seed a
    deterministic GrabCut refinement, while depth keeps pale parts separable
    from the paper and RGB retains face texture for later matching.
    """
    if color.ndim != 3 or color.shape[:2] != depth_mm.shape:
        raise ValueError("彩色图与深度图尺寸不一致")
    region = normalized_polygon_mask(color.shape[:2], polygon_normalized)
    region_area = int(np.count_nonzero(region))
    if region_area < 800:
        raise ValueError("粗框选区域过小，请完整包含零件并保留一圈白纸")

    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    inside_distances = distance[region > 0]
    ring_width = float(np.clip(np.percentile(inside_distances, 22), 5.0, 24.0))
    border_ring = (region > 0) & (distance <= ring_width)
    valid_depth = depth_mm > 0
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.sqrt(np.square(lab[:, :, 1] - 128.0) + np.square(lab[:, :, 2] - 128.0))
    paper_score = lab[:, :, 0] - 0.72 * chroma
    ring_valid = border_ring & valid_depth
    if np.count_nonzero(ring_valid) < max(180, int(region_area * 0.015)):
        raise ValueError("粗框边缘的有效白纸深度不足，请扩大框选范围或改善深度成像")

    ring_scores = paper_score[ring_valid]
    ring_depths = depth_mm[ring_valid].astype(np.float32)
    score_cut = float(np.percentile(ring_scores, 48))
    depth_cut = float(np.percentile(ring_depths, 42))
    paper_seed = ring_valid & (paper_score >= score_cut) & (depth_mm.astype(np.float32) >= depth_cut)
    if np.count_nonzero(paper_seed) < 120:
        paper_seed = ring_valid & (paper_score >= float(np.percentile(ring_scores, 60)))
    if np.count_nonzero(paper_seed) < 80:
        raise ValueError("无法从粗框边缘建立白纸背景模型，请让零件四周露出更多白纸")

    paper_lab = np.median(lab[paper_seed], axis=0)
    paper_depth = float(np.median(depth_mm[paper_seed]))
    paper_chroma = float(math.hypot(float(paper_lab[1] - 128.0), float(paper_lab[2] - 128.0)))
    if float(paper_lab[0]) < 165.0 or paper_chroma > 42.0:
        raise ValueError(
            "粗框边缘不像白纸背景；请在工作区铺平整白纸，并让零件四周留出可见白边"
        )

    delta_e = np.sqrt(np.sum(np.square(lab - paper_lab.reshape(1, 1, 3)), axis=2))
    seed_delta = delta_e[paper_seed]
    color_threshold = float(np.clip(np.percentile(seed_delta, 98) + 5.0, 10.0, 30.0))
    seed_depth_error = np.abs(depth_mm[paper_seed].astype(np.float32) - paper_depth)
    paper_depth_tolerance = float(np.clip(np.percentile(seed_depth_error, 98) + 2.0, 3.0, 8.0))
    min_object_height = float(np.clip(paper_depth_tolerance + 1.0, 4.0, 9.0))
    height = paper_depth - depth_mm.astype(np.float32)

    within = region > 0
    depth_foreground = within & valid_depth & (height >= min_object_height)
    color_foreground = within & (delta_e >= color_threshold)
    strong_foreground = within & (
        (valid_depth & (height >= min_object_height + 2.0))
        | (delta_e >= color_threshold * 1.55)
    )
    if np.count_nonzero(strong_foreground) < 80:
        raise ValueError(
            "框选区域内没有足够的零件前景证据；请确认零件完整位于白纸上并适当扩大粗框"
        )

    paper_like = within & (delta_e <= color_threshold) & (
        (~valid_depth) | (np.abs(depth_mm.astype(np.float32) - paper_depth) <= paper_depth_tolerance)
    )
    grabcut_mask = np.full(depth_mm.shape, cv2.GC_BGD, np.uint8)
    grabcut_mask[within] = cv2.GC_PR_BGD
    grabcut_mask[paper_like] = cv2.GC_PR_BGD
    grabcut_mask[depth_foreground | color_foreground] = cv2.GC_PR_FGD
    grabcut_mask[strong_foreground] = cv2.GC_FGD
    grabcut_mask[border_ring & paper_like] = cv2.GC_BGD
    foreground_model = np.zeros((1, 65), np.float64)
    background_model = np.zeros((1, 65), np.float64)
    with GRABCUT_LOCK:
        cv2.setRNGSeed(335)
        cv2.grabCut(
            color,
            grabcut_mask,
            None,
            background_model,
            foreground_model,
            5,
            cv2.GC_INIT_WITH_MASK,
        )
    # GrabCut can occasionally connect the object to a paper fold or shadow when
    # the loose polygon is much wider than the part.  First locate a compact,
    # well-inside anchor from depth (preferred) or strong colour evidence, then
    # only allow GrabCut to refine a small halo around that anchor.  Consequently
    # the polygon remains a background-sampling region rather than silently
    # becoming part of the saved template.
    anchor_boundary = within & (distance <= max(4.0, ring_width * 0.45))

    def choose_anchor(source: np.ndarray) -> tuple[np.ndarray | None, int]:
        cleaned = cv2.morphologyEx(
            source.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), np.uint8),
        )
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
            cleaned, 8
        )
        choices: list[tuple[float, float, int, int]] = []
        for component_label in range(1, component_count):
            component_area = int(component_stats[component_label, cv2.CC_STAT_AREA])
            if component_area < 80:
                continue
            component = component_labels == component_label
            boundary_ratio = float(np.count_nonzero(component & anchor_boundary) / component_area)
            if boundary_ratio > 0.08:
                continue
            maximum_interior_distance = float(np.max(distance[component]))
            choices.append(
                (
                    maximum_interior_distance,
                    -boundary_ratio,
                    component_area,
                    component_label,
                )
            )
        if not choices:
            return None, 0
        # The object is required to have white paper all around it, so the most
        # deeply interior component is a safer anchor than a larger paper edge.
        _, _, component_area, component_label = max(choices)
        return np.where(component_labels == component_label, 255, 0).astype(np.uint8), component_area

    anchor, anchor_area = choose_anchor(depth_foreground)
    anchor_source = "depth"
    if anchor is None or anchor_area < max(80, int(region_area * 0.002)):
        anchor, anchor_area = choose_anchor(strong_foreground)
        anchor_source = "color"
    if anchor is None:
        raise ValueError(
            "无法在粗框内部定位独立零件；请确认只有一个零件，且零件四周均有可见白纸"
        )
    anchor_dilation_px = int(np.clip(round(math.sqrt(anchor_area) * 0.16), 6, 18))
    anchor_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (anchor_dilation_px * 2 + 1, anchor_dilation_px * 2 + 1),
    )
    anchor_halo = cv2.dilate(anchor, anchor_kernel) > 0
    grabcut_foreground = np.isin(grabcut_mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    # Depth remains authoritative for pale surfaces.  Colour evidence is kept
    # only where GrabCut agrees, so paper shadows cannot grow the mask.  GrabCut
    # is deliberately not allowed to add pixels beyond measured evidence; the
    # closing/fill steps below repair small holes without creating a paper halo.
    candidate = anchor > 0
    candidate |= within & anchor_halo & depth_foreground
    candidate |= within & anchor_halo & color_foreground & grabcut_foreground
    candidate = cv2.morphologyEx(candidate.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    if count <= 1:
        raise ValueError("自动提取未形成完整零件区域，请扩大白纸边界或重新抓拍")
    best_label = max(
        range(1, count),
        key=lambda label: (
            int(np.count_nonzero(strong_foreground & (labels == label))),
            int(stats[label, cv2.CC_STAT_AREA]),
        ),
    )
    mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("自动提取未找到零件外轮廓")
    contour = max(contours, key=cv2.contourArea)
    mask.fill(0)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    object_area = int(np.count_nonzero(mask))
    foreground_ratio = object_area / max(region_area, 1)
    boundary = (region > 0) & (cv2.erode(region, np.ones((5, 5), np.uint8)) == 0)
    boundary_contact = int(np.count_nonzero((mask > 0) & boundary))
    boundary_contact_ratio = boundary_contact / max(object_area, 1)
    if not 0.035 <= foreground_ratio <= 0.88:
        raise ValueError(
            f"自动零件区域占粗框 {foreground_ratio:.1%}，应在 3.5%～88% 之间；请调整粗框并保留白纸边界"
        )
    if boundary_contact_ratio > 0.018:
        raise ValueError("自动零件轮廓接触粗框边界，请扩大多边形，确保完整零件四周都有白纸")
    if object_area < 350:
        raise ValueError("自动提取的零件区域过小")

    epsilon = max(1.0, cv2.arcLength(contour, True) * 0.0025)
    simplified = cv2.approxPolyDP(contour, epsilon, True)[:, 0, :].astype(np.float64)
    height_px, width_px = mask.shape
    normalized_contour = simplified / [max(1, width_px - 1), max(1, height_px - 1)]
    diagnostic: dict[str, Any] = {
        "segmentation_mode": "white_paper_rgbd_auto",
        "rough_region_area_px": region_area,
        "object_area_px": object_area,
        "foreground_ratio": round(float(foreground_ratio), 6),
        "boundary_contact_ratio": round(float(boundary_contact_ratio), 6),
        "paper_lab": [round(float(value), 3) for value in paper_lab],
        "paper_depth_mm": round(paper_depth, 3),
        "paper_chroma": round(paper_chroma, 3),
        "color_threshold_delta_e": round(color_threshold, 3),
        "min_object_height_mm": round(min_object_height, 3),
        "anchor_source": anchor_source,
        "anchor_area_px": anchor_area,
        "anchor_dilation_px": anchor_dilation_px,
        "depth_foreground_ratio": round(
            float(np.count_nonzero(depth_foreground & (mask > 0)) / max(object_area, 1)), 6
        ),
        "contour_normalized": normalized_contour.tolist(),
    }
    return mask, diagnostic


def extract_rgbd_part_mask(
    color: np.ndarray,
    depth_mm: np.ndarray,
    polygon_normalized: Iterable[Iterable[float]],
    *,
    background_depth: np.ndarray | None = None,
    min_height_mm: float = 4.0,
    max_height_mm: float = 250.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract one part from a loose polygon on an arbitrary RGB-D background."""
    if color.ndim != 3 or color.shape[:2] != depth_mm.shape:
        raise ValueError("彩色图与深度图尺寸不一致")
    if background_depth is not None and background_depth.shape != depth_mm.shape:
        raise ValueError("空场深度与当前抓拍尺寸不一致")
    if not 0.5 <= min_height_mm < max_height_mm:
        raise ValueError("示教前景高度范围无效")
    region = normalized_polygon_mask(color.shape[:2], polygon_normalized)
    region_area = int(np.count_nonzero(region))
    if region_area < 800:
        raise ValueError("粗框区域过小，请完整包含一个零件并在四周留出背景")

    within = region > 0
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    inside_distances = distance[within]
    ring_width = float(np.clip(np.percentile(inside_distances, 22), 5.0, 24.0))
    border_ring = within & (distance <= ring_width)
    valid_depth = depth_mm > 0
    depth_float = depth_mm.astype(np.float32)
    background_source = "recorded_background"
    background_level: float

    if background_depth is not None:
        background_valid = background_depth > 0
        usable = within & valid_depth & background_valid
        if np.count_nonzero(usable) < max(300, int(region_area * 0.08)):
            raise ValueError("粗框内与空场重叠的有效深度不足，请重新抓拍或重新保存空场背景")
        reference_depth = background_depth.astype(np.float32)
        height = reference_depth - depth_float
        background_level = float(np.median(reference_depth[usable]))
        depth_foreground = usable & (height >= min_height_mm) & (height <= max_height_mm)
        strong_foreground = usable & (
            height >= min(min_height_mm + 2.0, max_height_mm)
        ) & (height <= max_height_mm)
        definite_background = within & background_valid & (
            (~valid_depth) | (np.abs(height) <= max(2.0, min_height_mm * 0.45))
        )
    else:
        background_source = "local_border_depth"
        ring_valid = border_ring & valid_depth
        if np.count_nonzero(ring_valid) < max(180, int(region_area * 0.015)):
            raise ValueError(
                "粗框边缘有效深度不足；请扩大粗框，或先在空工作区保存空场背景"
            )
        ring_depths = depth_float[ring_valid]
        # Parts are closer to the camera than the support surface.  A high
        # percentile is robust to a small amount of object accidentally entering
        # the loose polygon's border ring and does not assume any background colour.
        background_level = float(np.percentile(ring_depths, 68))
        ring_error = np.abs(ring_depths - background_level)
        local_tolerance = float(np.clip(np.percentile(ring_error, 82) + 1.0, 2.0, 7.0))
        local_min_height = max(min_height_mm, local_tolerance + 1.0)
        height = background_level - depth_float
        depth_foreground = within & valid_depth & (height >= local_min_height) & (
            height <= max_height_mm
        )
        strong_foreground = within & valid_depth & (
            height >= min(local_min_height + 2.0, max_height_mm)
        ) & (height <= max_height_mm)
        definite_background = within & valid_depth & (
            np.abs(height) <= local_tolerance
        )

    depth_foreground = cv2.morphologyEx(
        depth_foreground.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    ) > 0
    depth_foreground = cv2.morphologyEx(
        depth_foreground.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    ) > 0
    strong_foreground &= depth_foreground
    if np.count_nonzero(depth_foreground) < 100:
        raise ValueError(
            "粗框内没有足够的零件高度证据；请确认空场背景有效，并检查最小前景高度"
        )

    anchor_boundary = within & (distance <= max(4.0, ring_width * 0.45))
    component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
        depth_foreground.astype(np.uint8), 8
    )
    choices: list[tuple[float, int, int]] = []
    for label in range(1, component_count):
        area = int(component_stats[label, cv2.CC_STAT_AREA])
        if area < 80:
            continue
        component = component_labels == label
        boundary_ratio = float(np.count_nonzero(component & anchor_boundary) / area)
        if boundary_ratio > 0.08:
            continue
        interior = float(np.max(distance[component]))
        choices.append((interior, area, label))
    if not choices:
        raise ValueError(
            "无法在粗框内部定位独立零件；请确保粗框内只有一个零件且零件不接触粗框边界"
        )
    _, anchor_area, anchor_label = max(choices)
    anchor = component_labels == anchor_label

    grabcut_mask = np.full(depth_mm.shape, cv2.GC_BGD, np.uint8)
    grabcut_mask[within] = cv2.GC_PR_BGD
    grabcut_mask[definite_background] = cv2.GC_BGD
    grabcut_mask[depth_foreground] = cv2.GC_PR_FGD
    grabcut_mask[strong_foreground] = cv2.GC_FGD
    grabcut_mask[border_ring & ~depth_foreground] = cv2.GC_BGD
    foreground_model = np.zeros((1, 65), np.float64)
    background_model = np.zeros((1, 65), np.float64)
    try:
        with GRABCUT_LOCK:
            cv2.setRNGSeed(335)
            cv2.grabCut(
                color,
                grabcut_mask,
                None,
                background_model,
                foreground_model,
                5,
                cv2.GC_INIT_WITH_MASK,
            )
        grabcut_foreground = np.isin(grabcut_mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    except cv2.error:
        grabcut_foreground = depth_foreground

    anchor_dilation_px = int(np.clip(round(math.sqrt(anchor_area) * 0.20), 8, 24))
    anchor_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (anchor_dilation_px * 2 + 1, anchor_dilation_px * 2 + 1),
    )
    anchor_halo = cv2.dilate(anchor.astype(np.uint8), anchor_kernel) > 0
    candidate = anchor | (within & anchor_halo & depth_foreground)
    candidate |= within & anchor_halo & grabcut_foreground
    candidate = cv2.morphologyEx(
        candidate.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    if count <= 1:
        raise ValueError("自动提取未形成完整零件区域，请调整粗框或重新抓拍")
    best_label = max(
        range(1, count),
        key=lambda label: (
            int(np.count_nonzero(anchor & (labels == label))),
            int(stats[label, cv2.CC_STAT_AREA]),
        ),
    )
    mask = np.where(labels == best_label, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("自动提取未找到零件外轮廓")
    contour = max(contours, key=cv2.contourArea)
    mask.fill(0)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    object_area = int(np.count_nonzero(mask))
    foreground_ratio = object_area / max(region_area, 1)
    boundary = within & (cv2.erode(region, np.ones((5, 5), np.uint8)) == 0)
    boundary_contact_ratio = float(
        np.count_nonzero((mask > 0) & boundary) / max(object_area, 1)
    )
    if not 0.035 <= foreground_ratio <= 0.92:
        raise ValueError(
            f"自动零件区域占粗框 {foreground_ratio:.1%}，请调整粗框并确保其中只有一个零件"
        )
    if boundary_contact_ratio > 0.018:
        raise ValueError("自动零件轮廓接触粗框边界，请扩大多边形并完整包住零件")
    if object_area < 350:
        raise ValueError("自动提取的零件区域过小")

    epsilon = max(1.0, cv2.arcLength(contour, True) * 0.0025)
    simplified = cv2.approxPolyDP(contour, epsilon, True)[:, 0, :].astype(np.float64)
    height_px, width_px = mask.shape
    normalized_contour = simplified / [max(1, width_px - 1), max(1, height_px - 1)]
    diagnostic: dict[str, Any] = {
        "segmentation_mode": "rgbd_background_auto"
        if background_depth is not None
        else "rgbd_local_surface_auto",
        "background_source": background_source,
        "background_level_mm": round(background_level, 3),
        "rough_region_area_px": region_area,
        "object_area_px": object_area,
        "foreground_ratio": round(float(foreground_ratio), 6),
        "boundary_contact_ratio": round(boundary_contact_ratio, 6),
        "min_object_height_mm": round(float(min_height_mm), 3),
        "max_object_height_mm": round(float(max_height_mm), 3),
        "anchor_source": "background_depth" if background_depth is not None else "local_depth",
        "anchor_area_px": anchor_area,
        "anchor_dilation_px": anchor_dilation_px,
        "depth_foreground_ratio": round(
            float(np.count_nonzero(depth_foreground & (mask > 0)) / max(object_area, 1)), 6
        ),
        "contour_normalized": normalized_contour.tolist(),
    }
    return mask, diagnostic


def normalized_arrow(shape: tuple[int, int], arrow: Iterable[Iterable[float]]) -> tuple[np.ndarray, np.ndarray, float]:
    arr = np.asarray(list(arrow), np.float64)
    if arr.shape != (2, 2) or not np.all(np.isfinite(arr)) or np.any(arr < 0) or np.any(arr > 1):
        raise ValueError("0° 箭头必须包含两个 0～1 范围内的点")
    height, width = shape
    px = arr * [max(1, width - 1), max(1, height - 1)]
    delta = px[1] - px[0]
    if np.linalg.norm(delta) < 15:
        raise ValueError("0° 箭头太短，请沿零件稳定方向重新绘制")
    angle = wrap_360(math.degrees(math.atan2(float(delta[1]), float(delta[0]))))
    return px[0], px[1], angle


def _nonzero_xy(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return row-major nonzero x/y coordinates using OpenCV's SIMD scan."""
    points = cv2.findNonZero(np.asarray(mask, np.uint8))
    if points is None:
        empty = np.empty(0, np.int32)
        return empty, empty
    xy = points.reshape(-1, 2)
    return xy[:, 0], xy[:, 1]


def mask_pca_angle(mask: np.ndarray) -> tuple[float, float]:
    xs, ys = _nonzero_xy(mask)
    if len(xs) < 20:
        raise ValueError("实例掩码有效像素不足")
    points = np.column_stack((xs, ys)).astype(np.float64)
    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / max(1, len(points) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    major = vectors[:, order[0]]
    ratio = float(values[order[0]] / max(values[order[1]], 1e-9))
    angle = wrap_360(math.degrees(math.atan2(float(major[1]), float(major[0]))))
    return angle, ratio


def _canonical_maps_from_points(
    xs: np.ndarray,
    ys: np.ndarray,
    angle_deg: float,
    canvas: int = CANVAS_SIZE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build canonical remap arrays from one already-scanned mask geometry."""
    center = np.array([xs.mean(), ys.mean()], np.float64)
    rad = math.radians(angle_deg)
    axis_x = np.array([math.cos(rad), math.sin(rad)], np.float64)
    axis_y = np.array([-math.sin(rad), math.cos(rad)], np.float64)
    offsets = np.column_stack((xs, ys)).astype(np.float64) - center
    proj_x = offsets @ axis_x
    proj_y = offsets @ axis_y
    radius = max(float(np.max(np.abs(proj_x))), float(np.max(np.abs(proj_y))), 1.0)
    scale = (canvas * 0.5 - CANVAS_MARGIN) / radius
    grid_y, grid_x = np.indices((canvas, canvas), np.float32)
    dx = (grid_x - (canvas - 1) * 0.5) / scale
    dy = (grid_y - (canvas - 1) * 0.5) / scale
    map_x = center[0] + dx * axis_x[0] + dy * axis_y[0]
    map_y = center[1] + dx * axis_x[1] + dy * axis_y[1]
    return map_x.astype(np.float32), map_y.astype(np.float32), float(scale)


def _canonical_maps(mask: np.ndarray, angle_deg: float, canvas: int = CANVAS_SIZE) -> tuple[np.ndarray, np.ndarray, float]:
    xs, ys = _nonzero_xy(mask)
    if len(xs) < 20:
        raise ValueError("实例掩码有效像素不足")
    return _canonical_maps_from_points(xs, ys, angle_deg, canvas)


def pointcloud_surface_residual(
    xyz_mm: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """去除安装/视角平面，只保留零件表面毫米级三维起伏。"""
    xyz = np.asarray(xyz_mm, np.float32)
    if xyz.ndim != 3 or xyz.shape[:2] != mask.shape or xyz.shape[2] != 3:
        raise ValueError("XYZ 点图尺寸必须与实例掩码一致且最后一维为 3")
    valid = (
        (mask > 0)
        & np.all(np.isfinite(xyz), axis=2)
        & (xyz[:, :, 2] > 0)
    )
    residual = np.zeros(mask.shape, np.float32)
    if np.count_nonzero(valid) < 100:
        return residual, valid.astype(np.uint8)

    points = xyz[valid].astype(np.float64)
    # 大轮廓也只拟合固定数量点，保证耗时有上界且结果可重复。
    if len(points) > 6000:
        points = points[:: max(1, len(points) // 6000)][:6000]
    design = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points))))
    z = points[:, 2]
    coefficients, *_ = np.linalg.lstsq(design, z, rcond=None)
    errors = z - design @ coefficients
    centered_errors = np.abs(errors - np.median(errors))
    cutoff = float(np.percentile(centered_errors, 85))
    inliers = centered_errors <= max(cutoff, 0.25)
    if np.count_nonzero(inliers) >= 100:
        coefficients, *_ = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)

    predicted = (
        xyz[:, :, 0] * coefficients[0]
        + xyz[:, :, 1] * coefficients[1]
        + coefficients[2]
    )
    residual[valid] = np.clip(xyz[:, :, 2][valid] - predicted[valid], -20.0, 20.0)
    filtered = cv2.medianBlur(residual, 3)
    residual[valid] = filtered[valid]
    residual[~valid] = 0
    return residual, valid.astype(np.uint8)


def canonicalize(
    color: np.ndarray,
    depth_mm: np.ndarray,
    mask: np.ndarray,
    angle_deg: float,
    canvas: int = CANVAS_SIZE,
    *,
    surface_residual_mm: np.ndarray | None = None,
    surface_valid: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    map_x, map_y, scale = _canonical_maps(mask, angle_deg, canvas)
    warped_color = cv2.remap(color, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped_mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    warped_depth = cv2.remap(
        depth_mm.astype(np.float32), map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    )
    warped_mask = np.where(warped_mask > 127, 255, 0).astype(np.uint8)
    warped_depth[warped_mask == 0] = 0
    result: dict[str, np.ndarray | float] = {
        "color": warped_color,
        "depth": warped_depth,
        "mask": warped_mask,
        "scale": scale,
    }
    if surface_residual_mm is not None and surface_valid is not None:
        warped_surface = cv2.remap(
            np.asarray(surface_residual_mm, np.float32),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        warped_surface_valid = cv2.remap(
            np.asarray(surface_valid, np.uint8),
            map_x,
            map_y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        warped_surface_valid = ((warped_surface_valid > 0) & (warped_mask > 0)).astype(np.uint8)
        warped_surface[warped_surface_valid == 0] = 0
        result["surface_residual"] = warped_surface.astype(np.float32)
        result["surface_valid"] = warped_surface_valid
    return result


def feature_planes(canonical: dict[str, np.ndarray | float]) -> dict[str, np.ndarray]:
    color = np.asarray(canonical["color"], np.uint8)
    mask = np.asarray(canonical["mask"], np.uint8)
    depth = np.asarray(canonical["depth"], np.float32)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    valid_mag = magnitude[mask > 0]
    normalizer = float(np.percentile(valid_mag, 95)) if valid_mag.size else 1.0
    magnitude = np.clip(magnitude / max(normalizer, 1.0), 0, 1)
    norm = np.maximum(cv2.magnitude(gx, gy), 1e-6)
    ux, uy = gx / norm, gy / norm
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
    for plane in (gray, magnitude, ux, uy):
        plane[~eroded] = 0
    for channel in range(3):
        lab[:, :, channel][~eroded] = 0
    depth_valid = (depth > 0) & (mask > 0)
    depth_rel = np.zeros_like(depth, np.float32)
    if np.count_nonzero(depth_valid) >= 20:
        median = float(np.median(depth[depth_valid]))
        depth_rel[depth_valid] = np.clip(depth[depth_valid] - median, -30.0, 30.0)
    result = {
        "gray": gray,
        "lab_l": lab[:, :, 0],
        "lab_a": lab[:, :, 1],
        "lab_b": lab[:, :, 2],
        "mask": mask,
        "mag": magnitude.astype(np.float32),
        "ux": ux.astype(np.float32),
        "uy": uy.astype(np.float32),
        "depth_rel": depth_rel,
        "depth_valid": depth_valid.astype(np.uint8),
    }
    if "surface_residual" in canonical and "surface_valid" in canonical:
        surface_valid = (
            np.asarray(canonical["surface_valid"], np.uint8) > 0
        ) & eroded
        surface = np.asarray(canonical["surface_residual"], np.float32).copy()
        surface[~surface_valid] = 0
        result["surface_residual"] = surface
        result["surface_valid"] = surface_valid.astype(np.uint8)
    return result


def physical_size_mm(xyz_mm: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    points = np.asarray(xyz_mm, np.float32)[mask > 0]
    valid = np.all(np.isfinite(points), axis=1) & (points[:, 2] > 0)
    points = points[valid]
    if len(points) < 50:
        return None
    xy = points[:, :2].astype(np.float64)
    # Trim D2C boundary outliers before estimating the planar footprint.
    lo, hi = np.percentile(xy, [1, 99], axis=0)
    xy = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
    centered = xy - np.median(xy, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vt.T
    spans = np.percentile(projected, 99, axis=0) - np.percentile(projected, 1, axis=0)
    spans = np.sort(np.abs(spans))[::-1]
    return float(spans[0]), float(spans[1])


def _assess_physical_size(
    physical_size: tuple[float, float] | None,
    bounds: dict[str, float] | None,
    *,
    mask_area_px: int,
    current_depth_mm: float | None,
    expected_area_depth_samples: list[tuple[float, float]],
    depth_valid_ratio: float,
    allow_area_fallback: bool,
    shape_consistent: bool = False,
    allow_shape_fallback: bool = False,
) -> dict[str, Any]:
    """Assess metric size without mistaking a dense-split axis for real scale.

    XYZ PCA spans are authoritative when the instance silhouette is reliable.
    In a touching top-stack layout, however, an otherwise complete top face can
    retain a same-depth lower-rim corner. Its point count and metric footprint
    remain correct while the PCA minor span becomes artificially wide.
    """
    if physical_size is None or bounds is None:
        return {
            "axis_in_range": None,
            "normalized_area_ratio": None,
            "area_consistent": None,
            "area_fallback_applied": False,
            "shape_fallback_applied": False,
            "passed": True,
        }
    major, minor = (float(physical_size[0]), float(physical_size[1]))
    axis_in_range = bool(
        bounds["major_min"] <= major <= bounds["major_max"]
        and bounds["minor_min"] <= minor <= bounds["minor_max"]
    )
    normalized_area_ratio: float | None = None
    if current_depth_mm and current_depth_mm > 0 and expected_area_depth_samples:
        targets = [
            float(area) * (float(source_depth) / float(current_depth_mm)) ** 2
            for area, source_depth in expected_area_depth_samples
            if area > 0 and source_depth > 0
        ]
        if targets:
            normalized_area_ratio = float(
                mask_area_px / max(float(np.median(targets)), 1.0)
            )
    area_consistent = bool(
        normalized_area_ratio is not None
        and 0.92 <= normalized_area_ratio <= 1.08
        and depth_valid_ratio >= 0.85
    )
    area_fallback_applied = bool(
        not axis_in_range and allow_area_fallback and area_consistent
    )
    # A top item can expose a complete, sample-consistent silhouette in RGB
    # while its aligned depth core loses one end to occlusion or D2C holes.
    # In that case the major XYZ span is biased short, but the minor span and
    # independently taught shape remain valid. This fallback intentionally
    # does not use pixel area or scene count and can never excuse an oversized
    # composite proposal.
    shape_fallback_applied = bool(
        not axis_in_range
        and allow_shape_fallback
        and shape_consistent
        and depth_valid_ratio >= 0.85
        and bounds["minor_min"] <= minor <= bounds["minor_max"]
        and 0.65 * bounds["major_min"] <= major < bounds["major_min"]
    )
    return {
        "axis_in_range": axis_in_range,
        "normalized_area_ratio": normalized_area_ratio,
        "area_consistent": area_consistent,
        "area_fallback_applied": area_fallback_applied,
        "shape_fallback_applied": shape_fallback_applied,
        "passed": bool(
            axis_in_range or area_fallback_applied or shape_fallback_applied
        ),
    }


def _npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def _sample_dir(target: Path, side: str) -> Path:
    return target / f"{side}_samples"


def _sample_record(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    record.setdefault("active", True)
    record.setdefault("sample_id", path.stem)
    return record


def _active_sample_meta_paths(target: Path, side: str) -> list[Path]:
    return [
        path
        for path in sorted(_sample_dir(target, side).glob("*.json"))
        if _sample_record(path).get("active", True) and path.with_suffix(".npz").is_file()
    ]


def _stored_segmentation_modes(target: Path, side: str) -> set[str]:
    """Return canonical enrollment modes already stored for one recipe side."""
    sample_paths = sorted(_sample_dir(target, side).glob("*.json"))
    records: list[dict[str, Any]] = []
    if sample_paths:
        records = [
            _sample_record(path)
            for path in sample_paths
            if _sample_record(path).get("active", True)
        ]
    else:
        aggregate_path = target / f"{side}.json"
        if aggregate_path.is_file():
            aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
            records = list(aggregate.get("samples") or [aggregate])
    modes = set()
    for record in records:
        stored = str(record.get("segmentation_mode", "manual_polygon"))
        modes.add(
            "exact_contour"
            if stored in {
                "white_paper_rgbd_auto",
                "rgbd_background_auto",
                "rgbd_local_surface_auto",
                "manual_contour",
            }
            else "legacy_manual_polygon"
        )
    return modes


def _circular_mean_180(values: list[float]) -> float:
    if not values:
        return 0.0
    doubled = np.radians(np.asarray(values, np.float64) * 2.0)
    mean = 0.5 * math.degrees(math.atan2(float(np.mean(np.sin(doubled))), float(np.mean(np.cos(doubled)))))
    return wrap_180(mean)


def rebuild_side_aggregate(target: Path, side: str) -> dict[str, Any]:
    samples_dir = _sample_dir(target, side)
    meta_paths = _active_sample_meta_paths(target, side)
    if not meta_paths:
        raise ValueError(f"{side} 没有可聚合的示教样本")
    metas = [_sample_record(path) for path in meta_paths]
    samples = [_npz_dict(path.with_suffix(".npz")) for path in meta_paths]
    masks = np.stack([(item["mask"] > 0).astype(np.float32) for item in samples])
    gray_stack = np.stack([item["gray"].astype(np.float32) for item in samples])
    mag_stack = np.stack([item["mag"].astype(np.float32) for item in samples])
    ux_stack = np.stack([item["ux"].astype(np.float32) for item in samples])
    uy_stack = np.stack([item["uy"].astype(np.float32) for item in samples])
    depth_stack = np.stack([item["depth_rel"].astype(np.float32) for item in samples])
    depth_valid_stack = np.stack([(item["depth_valid"] > 0) for item in samples])
    has_lab = all(all(name in item for name in ("lab_l", "lab_a", "lab_b")) for item in samples)
    has_surface = all(
        all(name in item for name in ("surface_residual", "surface_valid"))
        for item in samples
    )
    lab_stacks = (
        {name: np.stack([item[name].astype(np.float32) for item in samples]) for name in ("lab_l", "lab_a", "lab_b")}
        if has_lab
        else {}
    )
    support = np.mean(masks, axis=0)
    aggregate_mask = support >= (0.5 if len(samples) > 1 else 0.01)
    gray = np.sum(gray_stack * masks, axis=0) / np.maximum(np.sum(masks, axis=0), 1)
    mag = np.sum(mag_stack * masks, axis=0) / np.maximum(np.sum(masks, axis=0), 1)
    vector_x = np.sum(ux_stack * mag_stack, axis=0)
    vector_y = np.sum(uy_stack * mag_stack, axis=0)
    vector_norm = np.maximum(np.sqrt(vector_x * vector_x + vector_y * vector_y), 1e-6)
    ux, uy = vector_x / vector_norm, vector_y / vector_norm
    depth_nan = np.where(depth_valid_stack, depth_stack, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        depth_rel = np.nanmedian(depth_nan, axis=0)
    depth_rel = np.nan_to_num(depth_rel, nan=0.0).astype(np.float32)
    depth_valid = np.sum(depth_valid_stack, axis=0) >= max(1, math.ceil(len(samples) * 0.5))
    if len(samples) == 1:
        stability = aggregate_mask.astype(np.float32) * 0.65
    else:
        gray_std = np.std(gray_stack, axis=0) / 48.0
        mag_std = np.std(mag_stack, axis=0) / 0.28
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            depth_std = np.nanstd(depth_nan, axis=0) / 6.0
        depth_std = np.nan_to_num(depth_std, nan=1.0)
        if has_lab:
            color_std = (
                np.std(lab_stacks["lab_l"], axis=0) / 36.0
                + np.std(lab_stacks["lab_a"], axis=0) / 18.0
                + np.std(lab_stacks["lab_b"], axis=0) / 18.0
            ) / 3.0
        else:
            color_std = 0.0
        appearance_stability = np.exp(
            -(0.34 * gray_std + 0.30 * mag_std + 0.18 * depth_std + 0.18 * color_std)
        )
        shape_stability = np.clip((support - 0.45) / 0.55, 0, 1)
        stability = (appearance_stability * shape_stability * aggregate_mask).astype(np.float32)
    aggregate = {
        "gray": np.clip(gray, 0, 255).astype(np.uint8),
        "mask": aggregate_mask.astype(np.uint8) * 255,
        "mag": mag.astype(np.float32),
        "ux": ux.astype(np.float32),
        "uy": uy.astype(np.float32),
        "depth_rel": depth_rel,
        "depth_valid": depth_valid.astype(np.uint8),
        "stability": stability,
    }
    if has_lab:
        for name, stack in lab_stacks.items():
            aggregate[name] = (
                np.sum(stack * masks, axis=0) / np.maximum(np.sum(masks, axis=0), 1)
            ).astype(np.float32)
    if has_surface:
        surface_stack = np.stack(
            [item["surface_residual"].astype(np.float32) for item in samples]
        )
        surface_valid_stack = np.stack(
            [(item["surface_valid"] > 0) for item in samples]
        )
        surface_nan = np.where(surface_valid_stack, surface_stack, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            surface_residual = np.nanmedian(surface_nan, axis=0)
        surface_valid = np.sum(surface_valid_stack, axis=0) >= max(
            1, math.ceil(len(samples) * 0.5)
        )
        aggregate["surface_residual"] = np.nan_to_num(
            surface_residual, nan=0.0
        ).astype(np.float32)
        aggregate["surface_valid"] = surface_valid.astype(np.uint8)
    np.savez_compressed(target / f"{side}.npz", **aggregate)
    aggregate_meta: dict[str, Any] = {
        "side": side,
        "sample_count": len(samples),
        "samples": metas,
        "capture_id": metas[-1]["capture_id"],
        "pca_axis_offset_deg": round(_circular_mean_180([float(item["pca_axis_offset_deg"]) for item in metas]), 6),
        "pca_axis_ratio": round(float(np.median([item["pca_axis_ratio"] for item in metas])), 6),
        "source_area_px": int(round(float(np.median([item["source_area_px"] for item in metas])))),
        "source_median_depth_mm": float(np.median([item["source_median_depth_mm"] for item in metas])),
        "size_major_mm": float(np.median([item["size_major_mm"] for item in metas if item.get("size_major_mm")])) if any(item.get("size_major_mm") for item in metas) else None,
        "size_minor_mm": float(np.median([item["size_minor_mm"] for item in metas if item.get("size_minor_mm")])) if any(item.get("size_minor_mm") for item in metas) else None,
        "pointcloud_surface_available": has_surface,
    }
    (target / f"{side}.json").write_text(
        json.dumps(aggregate_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return aggregate_meta


def list_recipe_samples(recipes_root: Path, recipe_id: str) -> list[dict[str, Any]]:
    """List active and recoverable samples without loading their feature arrays."""
    target = recipe_dir(recipes_root, recipe_id)
    if not (target / "recipe.json").is_file():
        raise ValueError(f"配方不存在：{recipe_id}")
    result: list[dict[str, Any]] = []
    for side in SIDE_NAMES:
        for path in sorted(_sample_dir(target, side).glob("*.json")):
            try:
                record = _sample_record(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            result.append(
                {
                    "sample_id": path.stem,
                    "side": side,
                    "active": bool(record.get("active", True)),
                    "capture_id": record.get("capture_id"),
                    "created_at": record.get("created_at"),
                    "deleted_at": record.get("deleted_at"),
                    "segmentation_mode": record.get("segmentation_mode"),
                    "source_area_px": record.get("source_area_px"),
                }
            )
    return result


def set_recipe_sample_active(
    recipes_root: Path,
    recipe_id: str,
    side: str,
    sample_id: str,
    active: bool,
) -> dict[str, Any]:
    """Soft-delete or restore one sample, then rebuild every derived template."""
    if side not in SIDE_NAMES:
        raise ValueError("side 必须是 front 或 back")
    if not re.fullmatch(r"\d{3,}", str(sample_id)):
        raise ValueError("样本编号无效")
    target = recipe_dir(recipes_root, recipe_id)
    manifest_path = target / "recipe.json"
    meta_path = _sample_dir(target, side) / f"{sample_id}.json"
    feature_path = meta_path.with_suffix(".npz")
    if not manifest_path.is_file() or not meta_path.is_file() or not feature_path.is_file():
        raise ValueError("配方样本不存在")
    record = _sample_record(meta_path)
    record["active"] = bool(active)
    if active:
        record.pop("deleted_at", None)
        record.pop("delete_reason", None)
    else:
        record["deleted_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        record["delete_reason"] = "user_web_action"
    meta_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    active_paths = _active_sample_meta_paths(target, side)
    if active_paths:
        manifest.setdefault("sides", {})[side] = rebuild_side_aggregate(target, side)
    else:
        for derived in (target / f"{side}.npz", target / f"{side}.json"):
            derived.unlink(missing_ok=True)
        manifest.setdefault("sides", {}).pop(side, None)
    ready = all((target / f"{name}.npz").is_file() for name in SIDE_NAMES)
    manifest["ready"] = ready
    disc_path = target / "discriminative_mask.npy"
    if ready:
        rebuild_discriminative_mask(target)
    else:
        disc_path.unlink(missing_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def list_recipes(recipes_root: Path) -> list[dict[str, Any]]:
    recipes_root.mkdir(parents=True, exist_ok=True)
    result: list[dict[str, Any]] = []
    for manifest_path in sorted(recipes_root.glob("*/recipe.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["ready"] = all((manifest_path.parent / f"{side}.npz").is_file() for side in SIDE_NAMES)
            result.append(manifest)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return result


def swap_recipe_sides(recipes_root: Path, recipe_id: str) -> dict[str, Any]:
    """Atomically exchange front/back template bundles for a business-label correction."""
    target = recipe_dir(recipes_root, recipe_id)
    manifest_path = target / "recipe.json"
    if not manifest_path.is_file():
        raise ValueError(f"配方不存在：{recipe_id}")
    required = [
        target / f"{side}{suffix}"
        for side in SIDE_NAMES
        for suffix in (".npz", ".json")
    ] + [target / f"{side}_samples" for side in SIDE_NAMES]
    if not all(path.exists() for path in required):
        raise ValueError("配方正反面文件不完整，不能安全对调")
    temporary = target / ".side_swap_tmp"
    if temporary.exists():
        raise ValueError("检测到未完成的历史正反面对调，请先人工检查配方目录")
    temporary.mkdir()
    try:
        for name in ("front.npz", "front.json", "front_samples"):
            (target / name).rename(temporary / name)
        for old, new in (
            ("back.npz", "front.npz"),
            ("back.json", "front.json"),
            ("back_samples", "front_samples"),
        ):
            (target / old).rename(target / new)
        for old, new in (
            ("front.npz", "back.npz"),
            ("front.json", "back.json"),
            ("front_samples", "back_samples"),
        ):
            (temporary / old).rename(target / new)
    finally:
        if temporary.exists():
            temporary.rmdir()

    for side in SIDE_NAMES:
        for meta_path in [target / f"{side}.json", *sorted((target / f"{side}_samples").glob("*.json"))]:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["side"] = side
            for sample in meta.get("samples", []):
                sample["side"] = side
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sides"] = {
        side: json.loads((target / f"{side}.json").read_text(encoding="utf-8"))
        for side in SIDE_NAMES
    }
    rebuild_discriminative_mask(target)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def enroll_side(
    recipes_root: Path,
    recipe_id: str,
    side: str,
    color: np.ndarray,
    depth_mm: np.ndarray,
    xyz_mm: np.ndarray,
    polygon_normalized: Iterable[Iterable[float]],
    arrow_normalized: Iterable[Iterable[float]],
    capture_id: str,
    *,
    append: bool = True,
    mask_mode: str = "manual_contour",
    background_depth: np.ndarray | None = None,
    min_height_mm: float = 4.0,
    max_height_mm: float = 250.0,
) -> dict[str, Any]:
    if side not in SIDE_NAMES:
        raise ValueError("side 必须是 front 或 back")
    recipe_id = validate_recipe_id(recipe_id)
    polygon_points = [list(point) for point in polygon_normalized]
    if mask_mode == "rgbd_auto":
        mask, segmentation = extract_rgbd_part_mask(
            color,
            depth_mm,
            polygon_points,
            background_depth=background_depth,
            min_height_mm=min_height_mm,
            max_height_mm=max_height_mm,
        )
    elif mask_mode == "white_paper_auto":
        mask, segmentation = extract_white_paper_part_mask(color, depth_mm, polygon_points)
    elif mask_mode in {"manual_contour", "manual_polygon"}:
        mask = normalized_polygon_mask(color.shape[:2], polygon_points)
        segmentation = {
            "segmentation_mode": mask_mode,
            "rough_region_area_px": int(np.count_nonzero(mask)),
            "object_area_px": int(np.count_nonzero(mask)),
            "foreground_ratio": 1.0,
            "boundary_contact_ratio": 0.0 if mask_mode == "manual_contour" else 1.0,
            "contour_normalized": polygon_points if mask_mode == "manual_contour" else None,
        }
    else:
        raise ValueError(
            "示教掩码模式必须是 manual_contour、rgbd_auto、"
            "white_paper_auto 或 manual_polygon"
        )
    arrow_points = list(arrow_normalized)
    has_arrow = len(arrow_points) > 0
    if has_arrow:
        _, _, arrow_angle = normalized_arrow(color.shape[:2], arrow_points)
    else:
        # Canonical angle zero preserves the complete pose shown in the
        # enrollment image.  Matching the same pose therefore returns 0°.
        arrow_angle = 0.0
    requested_zero_mode = "direction_arrow" if has_arrow else "enrollment_image_pose"
    target = recipe_dir(recipes_root, recipe_id)
    manifest_path = target / "recipe.json"
    existing_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    )
    if existing_manifest is not None:
        existing_mode = str(existing_manifest.get("zero_reference_mode", "direction_arrow"))
        if existing_mode != requested_zero_mode:
            required = "每个样本都画辅助箭头" if existing_mode == "direction_arrow" else "所有样本都不画箭头并保持相同摆放姿态"
            raise ValueError(f"同一配方不能混用零位方式；本配方要求：{required}")
    stored_modes = _stored_segmentation_modes(target, side)
    requested_mode_family = (
        "exact_contour"
        if mask_mode in {"manual_contour", "rgbd_auto", "white_paper_auto"}
        else "legacy_manual_polygon"
    )
    if append and stored_modes and stored_modes != {requested_mode_family}:
        raise ValueError(
            "不能把历史 manual_polygon 粗框样本与真实轮廓样本混合追加；"
            "请取消‘追加为多样本’以替换当前面，或使用新配方名"
        )
    pca_angle, pca_ratio = mask_pca_angle(mask)
    surface_residual, surface_valid = pointcloud_surface_residual(xyz_mm, mask)
    canonical = canonicalize(
        color,
        depth_mm,
        mask,
        arrow_angle,
        surface_residual_mm=surface_residual,
        surface_valid=surface_valid,
    )
    features = feature_planes(canonical)
    size = physical_size_mm(xyz_mm, mask)
    side_meta: dict[str, Any] = {
        "side": side,
        "capture_id": capture_id,
        "arrow_angle_image_deg": round(arrow_angle, 6),
        "zero_reference_mode": requested_zero_mode,
        "pca_axis_offset_deg": round(wrap_180(pca_angle - arrow_angle), 6),
        "pca_axis_ratio": round(pca_ratio, 6),
        "source_area_px": int(np.count_nonzero(mask)),
        "source_median_depth_mm": float(np.median(depth_mm[(mask > 0) & (depth_mm > 0)])),
        "canonical_scale": float(canonical["scale"]),
        "size_major_mm": size[0] if size else None,
        "size_minor_mm": size[1] if size else None,
        "pointcloud_surface_available": bool(np.count_nonzero(surface_valid) >= 100),
        "segmentation_mode": segmentation["segmentation_mode"],
        "segmentation_diagnostic": {
            key: value for key, value in segmentation.items() if key != "contour_normalized"
        },
        "annotation_polygon_normalized": polygon_points,
        "rough_polygon_normalized": (
            polygon_points if mask_mode in {"rgbd_auto", "white_paper_auto"} else None
        ),
        "source_contour_normalized": (
            segmentation.get("contour_normalized")
            if segmentation.get("contour_normalized") is not None
            else polygon_points
        ),
    }
    target.mkdir(parents=True, exist_ok=True)
    samples_dir = _sample_dir(target, side)
    samples_dir.mkdir(parents=True, exist_ok=True)
    existing_sample_metas = sorted(samples_dir.glob("*.json"))
    # Migrate a version-1 aggregate into the gallery before appending.
    legacy_npz = target / f"{side}.npz"
    legacy_json = target / f"{side}.json"
    if append and not existing_sample_metas and legacy_npz.is_file() and legacy_json.is_file():
        legacy_features = _npz_dict(legacy_npz)
        legacy_meta = json.loads(legacy_json.read_text(encoding="utf-8"))
        legacy_meta.pop("samples", None)
        legacy_meta["sample_index"] = 0
        legacy_meta["sample_id"] = "000"
        legacy_meta["active"] = True
        np.savez_compressed(samples_dir / "000.npz", **legacy_features)
        (samples_dir / "000.json").write_text(
            json.dumps(legacy_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        existing_sample_metas = [samples_dir / "000.json"]
    if not append:
        for old in existing_sample_metas:
            record = _sample_record(old)
            if record.get("active", True):
                record["active"] = False
                record["deleted_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                record["delete_reason"] = "replaced_by_new_enrollment"
                old.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    active_sample_count = sum(
        1 for path in existing_sample_metas if _sample_record(path).get("active", True)
    )
    if active_sample_count >= 20:
        raise ValueError("每个面最多保存 20 个快速示教样本")
    existing_indices = [int(path.stem) for path in existing_sample_metas if path.stem.isdigit()]
    sample_index = max(existing_indices, default=-1) + 1
    side_meta["sample_index"] = sample_index
    side_meta["sample_id"] = f"{sample_index:03d}"
    side_meta["active"] = True
    side_meta["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    np.savez_compressed(samples_dir / f"{sample_index:03d}.npz", **features)
    (samples_dir / f"{sample_index:03d}.json").write_text(
        json.dumps(side_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    aggregate_meta = rebuild_side_aggregate(target, side)
    if existing_manifest is not None:
        manifest = existing_manifest
    else:
        manifest = {
            "schema_version": RECIPE_SCHEMA,
            "recipe_id": recipe_id,
            "display_name": recipe_id,
            "symmetry_order": 1,
            "angle_period_deg": 360.0,
            "sides": {},
            "zero_reference_mode": requested_zero_mode,
            "enrollment_zero_image_deg": round(arrow_angle, 6),
            # Keep historical recipes byte-for-byte compatible while allowing
            # recipes enrolled with the current workflow to opt into the
            # stronger dense-bin segmentation and physical-size quality gate.
            "recognition_profile": RECOGNITION_PROFILE_DENSE_RGBD_V2,
            "instance_selection_mode": "top_per_stack",
        }
    manifest.setdefault("zero_reference_mode", requested_zero_mode)
    manifest.setdefault("enrollment_zero_image_deg", round(arrow_angle, 6))
    manifest["schema_version"] = RECIPE_SCHEMA
    manifest["sides"][side] = aggregate_meta
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if all((target / f"{name}.npz").is_file() for name in SIDE_NAMES):
        rebuild_discriminative_mask(target)
        manifest["ready"] = True
    else:
        manifest["ready"] = False
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def rebuild_discriminative_mask(target: Path) -> np.ndarray:
    front = _npz_dict(target / "front.npz")
    back = _npz_dict(target / "back.npz")
    union = (front["mask"] > 0) | (back["mask"] > 0)
    overlap = (front["mask"] > 0) & (back["mask"] > 0)
    grad_diff = np.abs(front["mag"] - back["mag"])
    gray_a = front["gray"].astype(np.float32)
    gray_b = back["gray"].astype(np.float32)
    gray_diff = np.abs(gray_a - gray_b) / 255.0
    depth_diff = np.clip(np.abs(front["depth_rel"] - back["depth_rel"]) / 8.0, 0, 1)
    mask_xor = np.logical_xor(front["mask"] > 0, back["mask"] > 0).astype(np.float32)
    front_stability = front.get("stability", np.ones_like(front["mag"], np.float32) * 0.65)
    back_stability = back.get("stability", np.ones_like(back["mag"], np.float32) * 0.65)
    stability = np.sqrt(np.maximum(front_stability * back_stability, 0))
    has_lab = all(
        name in front and name in back for name in ("lab_l", "lab_a", "lab_b")
    )
    if has_lab:
        color_diff = np.sqrt(
            np.square((front["lab_l"] - back["lab_l"]) / 42.0)
            + np.square((front["lab_a"] - back["lab_a"]) / 24.0)
            + np.square((front["lab_b"] - back["lab_b"]) / 24.0)
        )
        color_diff = np.clip(color_diff, 0, 1)
    else:
        color_diff = np.zeros_like(grad_diff)
    evidence = (
        0.28 * grad_diff
        + 0.18 * gray_diff
        + 0.20 * depth_diff
        + 0.14 * mask_xor
        + 0.20 * color_diff
    ) * (
        0.25 + 0.75 * stability
    )
    values = evidence[union]
    threshold = float(np.percentile(values, 60)) if values.size else 1.0
    discriminative = union & (evidence >= max(threshold, 0.06))
    discriminative |= union & ~overlap
    discriminative = cv2.dilate(discriminative.astype(np.uint8), np.ones((7, 7), np.uint8))
    discriminative &= union.astype(np.uint8)
    if np.count_nonzero(discriminative) < 300:
        discriminative = union.astype(np.uint8)
    np.save(target / "discriminative_mask.npy", discriminative.astype(np.uint8))
    return discriminative


def load_recipe(recipes_root: Path, recipe_id: str) -> dict[str, Any]:
    target = recipe_dir(recipes_root, recipe_id)
    manifest_path = target / "recipe.json"
    if not manifest_path.is_file():
        raise ValueError(f"配方不存在：{recipe_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sides: dict[str, Any] = {}
    for side in SIDE_NAMES:
        npz_path = target / f"{side}.npz"
        meta_path = target / f"{side}.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise ValueError(f"配方 {recipe_id} 尚未完成正反两面示教")
        sample_features = [
            _npz_dict(path.with_suffix(".npz"))
            for path in _active_sample_meta_paths(target, side)
        ]
        sides[side] = {
            "features": _npz_dict(npz_path),
            "samples": sample_features,
            "meta": json.loads(meta_path.read_text(encoding="utf-8")),
        }
    disc_path = target / "discriminative_mask.npy"
    discriminative = np.load(disc_path, allow_pickle=False) if disc_path.is_file() else rebuild_discriminative_mask(target)
    common_mask = np.where(
        (sides["front"]["features"]["mask"] > 0)
        | (sides["back"]["features"]["mask"] > 0),
        255,
        0,
    ).astype(np.uint8)
    common_mask = cv2.morphologyEx(common_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    front_mask = sides["front"]["features"]["mask"] > 0
    back_mask = sides["back"]["features"]["mask"] > 0
    shape_iou = float(
        np.count_nonzero(front_mask & back_mask)
        / max(1, np.count_nonzero(front_mask | back_mask))
    )
    shape_chamfer = _edge_chamfer(
        front_mask.astype(np.uint8) * 255,
        back_mask.astype(np.uint8) * 255,
    )
    side_shape_similarity = float(0.7 * shape_iou + 0.3 * shape_chamfer)
    # Similar front/back outlines must be classified mainly from the pixels
    # inside the part.  Dissimilar parts still retain more geometric evidence.
    appearance_weight = float(
        0.45 + 0.42 * np.clip((side_shape_similarity - 0.58) / 0.27, 0.0, 1.0)
    )
    surface_available = all(
        all(
            name in sides[side]["features"]
            for name in ("surface_residual", "surface_valid")
        )
        for side in SIDE_NAMES
    )
    surface_within_scores: list[float] = []
    surface_cross_score: float | None = None
    if surface_available and all(len(sides[side]["samples"]) >= 2 for side in SIDE_NAMES):
        for side in SIDE_NAMES:
            aggregate = sides[side]["features"]
            for sample in sides[side]["samples"]:
                value = _pointcloud_surface_similarity(
                    aggregate,
                    sample,
                    (aggregate["mask"] > 0) & (sample["mask"] > 0),
                )
                if value is not None:
                    surface_within_scores.append(value)
        surface_cross_score = _pointcloud_surface_similarity(
            sides["front"]["features"],
            sides["back"]["features"],
            front_mask & back_mask,
        )
    surface_within = (
        float(np.median(surface_within_scores)) if surface_within_scores else None
    )
    surface_discriminability = (
        max(0.0, surface_within - surface_cross_score)
        if surface_within is not None and surface_cross_score is not None
        else 0.0
    )
    # 表面点云只有在双面各至少两个实物样本、且面内一致性明显高于
    # 面间相似度时才进入决策；否则仍保留 XYZ 尺寸和位置，不付表面匹配成本。
    surface_weight = float(
        np.clip((surface_discriminability - 0.02) * 0.8, 0.0, 0.10)
    )
    recipe = {
        "_recipes_root": str(recipes_root.resolve()),
        "manifest": manifest,
        "sides": sides,
        "discriminative": discriminative.astype(np.uint8),
        "common_mask": common_mask,
        "side_shape_similarity": side_shape_similarity,
        "side_shape_iou": shape_iou,
        "side_appearance_weight": appearance_weight,
        "pointcloud_surface_available": surface_available,
        "pointcloud_surface_within_similarity": surface_within,
        "pointcloud_surface_cross_similarity": surface_cross_score,
        "pointcloud_surface_discriminability": surface_discriminability,
        "pointcloud_surface_weight": surface_weight,
    }
    # This is derived from the active teaching gallery, never from a recipe
    # name, fixed part area, or production layout. Recipes whose own samples do
    # not prove the cue reliable receive zero weight.
    recipe["face_spatial_calibration"] = _face_spatial_calibration(sides)
    recipe["face_landmark_calibration"] = _face_landmark_calibration(
        sides, recipe["face_spatial_calibration"]
    )
    recipe["face_morphology_calibration"] = (
        _face_morphology_calibration(sides)
        if (
            not recipe["face_landmark_calibration"].get("enabled")
            and _face_spatial_calibration_is_production_validated(
                recipe["face_spatial_calibration"]
            )
        )
        else {"enabled": False, "reason": "spatial_gallery_not_eligible"}
    )
    # These planes depend only on the enrolled template. Building them while
    # the selected recipe is warmed keeps every matcher worker from repeating
    # the same Gaussian/LBP/edge work on its first production instance.
    for side in SIDE_NAMES:
        for features in [
            recipe["sides"][side]["features"],
            *recipe["sides"][side].get("samples", []),
        ]:
            _prepare_comparison_cache(features)
            _feature_edge_data(features)
            _orientation_projection_descriptors(features)
            _orientation_landmark_moments(features)
            _face_spatial_descriptor(features)
            _face_landmark_signature(features)
        _orientation_silhouette_model(
            recipe["sides"][side].get("samples", [])
        )
    return recipe


def _seed_component(mask: np.ndarray, seed_x: float, seed_y: float) -> np.ndarray:
    """Return only the connected component containing a trusted interior seed."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask
    x = int(np.clip(round(seed_x), 0, mask.shape[1] - 1))
    y = int(np.clip(round(seed_y), 0, mask.shape[0] - 1))
    label = int(labels[y, x])
    if label == 0:
        label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == label, 255, 0).astype(np.uint8)


def _grabcut_seed_region(
    color: np.ndarray,
    region: np.ndarray,
    seed_x: float,
    seed_y: float,
    expected_area: float,
    iterations: int = 5,
    *,
    serialize_rng: bool = True,
) -> np.ndarray:
    """Remove connected bin-wall/background pixels from a seeded proposal."""
    labels = np.full(region.shape, cv2.GC_BGD, np.uint8)
    labels[region > 0] = cv2.GC_PR_FGD
    seed_radius = max(8, int(round(math.sqrt(max(expected_area, 100.0)) * 0.17)))
    cv2.circle(labels, (int(round(seed_x)), int(round(seed_y))), seed_radius, cv2.GC_FGD, -1)
    # The deepest peak can sit near one end of a necked/concave part.  Mark all
    # sufficiently interior pixels as certain foreground so GrabCut retains the
    # complete body instead of a small patch around that single peak.
    interior = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    labels[interior > math.sqrt(max(expected_area, 100.0)) * 0.22] = cv2.GC_FGD
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    try:
        # OpenCV's GMM initialisation uses a process-global RNG.  Serialising it
        # with a fixed seed makes repeated detections bit-for-bit reproducible.
        def run_grabcut() -> None:
            cv2.setRNGSeed(0)
            cv2.grabCut(
                color,
                labels,
                None,
                background_model,
                foreground_model,
                iterations,
                cv2.GC_INIT_WITH_MASK,
            )
        if serialize_rng:
            with GRABCUT_LOCK:
                run_grabcut()
        else:
            run_grabcut()
    except cv2.error:
        return region
    refined = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)) & (region > 0)
    refined = refined.astype(np.uint8) * 255
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    refined = _seed_component(refined, seed_x, seed_y)
    # A same-colour part/background pair can make GrabCut collapse.  Keep the
    # geometry-only proposal unless the colour refinement remains plausible.
    refined_area = int(np.count_nonzero(refined))
    original_area = int(np.count_nonzero(region))
    if refined_area < max(expected_area * 0.28, original_area * 0.35):
        return region
    return refined


def _grabcut_seed_regions(
    tasks: list[tuple[np.ndarray, np.ndarray, float, float, float, int]],
) -> list[np.ndarray]:
    """Refine independent local proposals in stable input order."""
    if not tasks:
        return []

    def run(
        task: tuple[np.ndarray, np.ndarray, float, float, float, int],
        *,
        serialize_rng: bool,
    ) -> np.ndarray:
        color, region, seed_x, seed_y, expected_area, iterations = task
        return _grabcut_seed_region(
            color,
            region,
            seed_x,
            seed_y,
            expected_area,
            iterations,
            serialize_rng=serialize_rng,
        )

    workers = max(1, int(os.environ.get("PART_POSE_SEGMENT_THREADS", "1")))
    if workers <= 1 or len(tasks) <= 1:
        return [run(task, serialize_rng=True) for task in tasks]
    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as executor:
        return list(
            executor.map(
                lambda task: run(task, serialize_rng=False),
                tasks,
            )
        )


def _component_masks(
    binary: np.ndarray,
    color: np.ndarray,
    expected_area: float | None,
    *,
    refine_color: bool = True,
) -> list[np.ndarray]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    output: list[np.ndarray] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 250:
            continue
        component = np.where(labels == label, 255, 0).astype(np.uint8)
        should_split = expected_area is not None and area > expected_area * 1.55
        if not should_split:
            output.append(component)
            continue
        x, y, w, h = [int(stats[label, i]) for i in range(4)]
        crop = component[y : y + h, x : x + w]
        distance = cv2.distanceTransform(crop, cv2.DIST_L2, 5)
        # Connected foreground in a dense bin also contains narrow bridges and
        # small wall fragments, typically inflating its area by about 10–20%.
        # Compensate before estimating how many recipe-sized objects it contains.
        expected_count = max(2, int(round(area / max(expected_area * 1.15, 1.0))))
        peak_kernel = max(7, int(round(math.sqrt(max(expected_area, 100.0)) * 0.18)))
        peak_kernel += 1 - peak_kernel % 2
        maxima = distance >= cv2.dilate(distance, np.ones((peak_kernel, peak_kernel), np.uint8)) - 1e-4
        maxima &= distance > max(3.0, math.sqrt(max(expected_area, 100.0)) * 0.14)
        peak_count, peak_labels, peak_stats, peak_centers = cv2.connectedComponentsWithStats(
            maxima.astype(np.uint8), 8
        )
        peak_records: list[tuple[float, float, float]] = []
        for peak_label in range(1, peak_count):
            px, py = peak_centers[peak_label]
            ix = int(np.clip(round(px), 0, w - 1))
            iy = int(np.clip(round(py), 0, h - 1))
            peak_records.append((float(distance[iy, ix]), float(px), float(py)))
        peak_records.sort(reverse=True)
        selected: list[tuple[float, float, float]] = []
        minimum_separation = math.sqrt(max(expected_area, 100.0)) * 0.52
        for record in peak_records:
            _, px, py = record
            if all(math.hypot(px - old_x, py - old_y) >= minimum_separation for _, old_x, old_y in selected):
                selected.append(record)
            if len(selected) >= expected_count:
                break
        if len(selected) <= 1:
            output.append(component)
            continue
        markers = np.zeros(crop.shape, np.int32)
        markers[crop == 0] = 1
        seed_radius = max(3, int(round(math.sqrt(max(expected_area, 100.0)) * 0.045)))
        for marker_index, (_, px, py) in enumerate(selected, 2):
            cv2.circle(markers, (int(round(px)), int(round(py))), seed_radius, marker_index, -1)
        crop_color = color[y : y + h, x : x + w].copy()
        cv2.watershed(crop_color, markers)
        split_crops: list[np.ndarray] = []
        for marker in range(2, len(selected) + 2):
            part_crop = (markers == marker).astype(np.uint8) * 255
            part_area = int(np.count_nonzero(part_crop))
            if expected_area * 0.28 <= part_area <= expected_area * 2.0:
                split_crops.append(part_crop)
        # Dense bins sometimes contain tiny depth bridges between every part and the
        # bin wall.  When watershed absorbs multiple objects into one label, use the
        # same high-confidence distance peaks as a foreground-only Voronoi fallback.
        # One missing watershed label is still one missed physical part.  Fall
        # back whenever the split is incomplete instead of tolerating N-1.
        if len(split_crops) < min(expected_count, len(selected)):
            grid_y, grid_x = np.indices(crop.shape, np.float32)
            distances = np.stack(
                [np.square(grid_x - px) + np.square(grid_y - py) for _, px, py in selected]
            )
            nearest = np.argmin(distances, axis=0)
            split_candidates: list[tuple[np.ndarray, float, float]] = []
            for seed_index, (_, px, py) in enumerate(selected):
                part_crop = ((nearest == seed_index) & (crop > 0)).astype(np.uint8) * 255
                part_crop = cv2.morphologyEx(part_crop, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                # A foreground-only Voronoi cell can include disconnected bin
                # wall specks.  Keep only the connected region that contains
                # the high-confidence distance-transform seed.
                part_crop = _seed_component(part_crop, px, py)
                split_candidates.append((part_crop, float(px), float(py)))
            if refine_color:
                refined = _grabcut_seed_regions(
                    [
                        (
                            crop_color,
                            part_crop,
                            px,
                            py,
                            float(expected_area),
                            5,
                        )
                        for part_crop, px, py in split_candidates
                    ]
                )
            else:
                refined = [item[0] for item in split_candidates]
            split_crops = []
            for part_crop in refined:
                part_area = int(np.count_nonzero(part_crop))
                if expected_area * 0.28 <= part_area <= expected_area * 2.0:
                    split_crops.append(part_crop)
        for part_crop in split_crops:
            part = np.zeros_like(binary)
            part[y : y + h, x : x + w] = part_crop
            output.append(part)
        if not split_crops:
            output.append(component)
    return output


def _anisotropic_kmeans_masks(
    foreground: np.ndarray,
    color: np.ndarray,
    expected_area: float,
    expected_pca_ratio: float,
    major_angle_deg: float,
    count: int,
    *,
    refine_color: bool = True,
) -> list[np.ndarray]:
    """Split one dense foreground mass using the enrolled object anisotropy."""
    xs, ys = _nonzero_xy(foreground)
    if len(xs) < count * expected_area * 0.2:
        return []
    xy = np.column_stack((xs, ys)).astype(np.float64)
    angle = math.radians(major_angle_deg)
    major = np.array([math.cos(angle), math.sin(angle)], np.float64)
    minor = np.array([-math.sin(angle), math.cos(angle)], np.float64)
    length_ratio = math.sqrt(max(expected_pca_ratio, 1.0))
    points = np.column_stack((xy @ minor, (xy @ major) / length_ratio)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 0.02)
    with GRABCUT_LOCK:
        cv2.setRNGSeed(0)
        _, cluster_labels, _ = cv2.kmeans(
            points, count, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )
    output: list[np.ndarray] = []
    refinement_tasks: list[tuple[np.ndarray, np.ndarray, float, float, float, int]] = []
    labels_flat = cluster_labels.ravel()
    for cluster in range(count):
        pixels = xy[labels_flat == cluster].astype(np.int32)
        if len(pixels) < expected_area * 0.2:
            continue
        x0 = max(0, int(np.min(pixels[:, 0])) - 3)
        x1 = min(foreground.shape[1], int(np.max(pixels[:, 0])) + 4)
        y0 = max(0, int(np.min(pixels[:, 1])) - 3)
        y1 = min(foreground.shape[0], int(np.max(pixels[:, 1])) + 4)
        region = np.zeros((y1 - y0, x1 - x0), np.uint8)
        region[pixels[:, 1] - y0, pixels[:, 0] - x0] = 255
        region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        _, peak, _, peak_xy = cv2.minMaxLoc(distance)
        if peak <= 2.0:
            continue
        if refine_color:
            refinement_tasks.append(
                (
                    color[y0:y1, x0:x1],
                    region,
                    float(peak_xy[0]),
                    float(peak_xy[1]),
                    float(expected_area),
                    3,
                )
            )
        else:
            region = _seed_component(region, peak_xy[0], peak_xy[1])
            mask = np.zeros_like(foreground)
            mask[y0:y1, x0:x1] = region
            output.append(mask)
            continue
        # Keep the task's region until the deterministic batch refinement below.
        output.append((region, y0, y1, x0, x1, peak_xy[0], peak_xy[1]))
    if refinement_tasks:
        refined_regions = _grabcut_seed_regions(refinement_tasks)
        rebuilt: list[np.ndarray] = []
        task_index = 0
        for item in output:
            if isinstance(item, tuple):
                _, y0, y1, x0, x1, seed_x, seed_y = item
                region = _seed_component(
                    refined_regions[task_index], seed_x, seed_y
                )
                task_index += 1
                mask = np.zeros_like(foreground)
                mask[y0:y1, x0:x1] = region
                rebuilt.append(mask)
            else:
                rebuilt.append(item)
        output = rebuilt
    return output


def _structured_grid_masks(
    foreground: np.ndarray,
    color: np.ndarray,
    expected_area: float,
    expected_pca_ratio: float,
    major_angle_deg: float,
    count: int,
    appearance_support: np.ndarray | None = None,
    *,
    refine_color: bool = True,
) -> list[np.ndarray]:
    """Split parallel dense parts row-first so one row cannot steal another's pixels."""
    xs, ys = _nonzero_xy(foreground)
    if len(xs) < count * expected_area * 0.2:
        return []
    xy = np.column_stack((xs, ys)).astype(np.float64)
    angle = math.radians(major_angle_deg)
    major = np.array([math.cos(angle), math.sin(angle)], np.float64)
    minor = np.array([-math.sin(angle), math.cos(angle)], np.float64)
    major_values = xy @ major
    minor_values = xy @ minor
    length_ratio = math.sqrt(max(expected_pca_ratio, 1.0))
    expected_major_span = math.sqrt(expected_area * length_ratio)
    major_span = float(np.percentile(major_values, 99.5) - np.percentile(major_values, 0.5))
    row_count = int(round(major_span / max(expected_major_span * 1.10, 1.0)))
    row_count = int(np.clip(row_count, 1, max(1, count // 2)))
    if row_count <= 1:
        return []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.03)
    with GRABCUT_LOCK:
        cv2.setRNGSeed(0)
        _, row_labels, row_centers = cv2.kmeans(
            major_values.astype(np.float32).reshape(-1, 1),
            row_count,
            None,
            criteria,
            5,
            cv2.KMEANS_PP_CENTERS,
        )
    row_labels = row_labels.ravel()
    row_order = np.argsort(row_centers.ravel())
    ordered_row_centers = row_centers.ravel()[row_order].astype(np.float64)
    row_boundaries = 0.5 * (ordered_row_centers[:-1] + ordered_row_centers[1:])
    row_sizes = np.asarray([np.count_nonzero(row_labels == row) for row in row_order], np.float64)
    ideal_counts = row_sizes / max(float(np.sum(row_sizes)), 1.0) * count
    allocated = np.maximum(1, np.floor(ideal_counts).astype(int))
    while int(np.sum(allocated)) < count:
        index = int(np.argmax(ideal_counts - allocated))
        allocated[index] += 1
    while int(np.sum(allocated)) > count:
        choices = np.flatnonzero(allocated > 1)
        if not len(choices):
            return []
        index = int(choices[np.argmax(allocated[choices] - ideal_counts[choices])])
        allocated[index] -= 1

    support_xy: np.ndarray | None = None
    support_major: np.ndarray | None = None
    support_minor: np.ndarray | None = None
    if appearance_support is not None:
        support_x, support_y = _nonzero_xy(appearance_support)
        support_xy = np.column_stack((support_x, support_y)).astype(np.float64)
        support_major = support_xy @ major
        support_minor = support_xy @ minor
    cluster_pixel_sets: list[np.ndarray] = []
    for ordered_index, row in enumerate(row_order):
        indices = np.flatnonzero(row_labels == row)
        column_count = int(allocated[ordered_index])
        if len(indices) < column_count * expected_area * 0.12:
            return []
        row_minor = minor_values[indices]
        low = float(np.percentile(row_minor, 0.5))
        high = float(np.percentile(row_minor, 99.5))
        if high - low < column_count:
            return []
        # Dense production trays normally impose an approximately uniform
        # pitch.  Equal spatial cells are not biased by a wider/brighter part's
        # pixel mass, unlike k-means which can split that part and merge its two
        # narrow neighbours.
        column_labels = np.floor((row_minor - low) / (high - low + 1e-6) * column_count)
        column_labels = np.clip(column_labels.astype(np.int32), 0, column_count - 1)
        for column in range(column_count):
            pixels = xy[indices[column_labels == column]]
            if len(pixels) < expected_area * 0.35 and support_xy is not None:
                major_low = (
                    ordered_row_centers[ordered_index] - expected_major_span * 0.58
                    if ordered_index == 0
                    else row_boundaries[ordered_index - 1]
                )
                major_high = (
                    ordered_row_centers[ordered_index] + expected_major_span * 0.58
                    if ordered_index == row_count - 1
                    else row_boundaries[ordered_index]
                )
                minor_low = low + (high - low) * column / column_count
                minor_high = low + (high - low) * (column + 1) / column_count
                use = (
                    (support_major >= major_low)
                    & (support_major < major_high)
                    & (support_minor >= minor_low)
                    & (support_minor < minor_high)
                )
                if np.count_nonzero(use) > len(pixels):
                    pixels = support_xy[use]
            cluster_pixel_sets.append(pixels.astype(np.int32))

    output: list[np.ndarray] = []
    refinement_tasks: list[tuple[np.ndarray, np.ndarray, float, float, float, int]] = []
    refinement_records: list[tuple[int, int, int, int, float, float] | np.ndarray] = []
    for pixels in cluster_pixel_sets:
        if len(pixels) < expected_area * 0.08:
            continue
        x0 = max(0, int(np.min(pixels[:, 0])) - 3)
        x1 = min(foreground.shape[1], int(np.max(pixels[:, 0])) + 4)
        y0 = max(0, int(np.min(pixels[:, 1])) - 3)
        y1 = min(foreground.shape[0], int(np.max(pixels[:, 1])) + 4)
        region = np.zeros((y1 - y0, x1 - x0), np.uint8)
        region[pixels[:, 1] - y0, pixels[:, 0] - x0] = 255
        region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        _, peak, _, peak_xy = cv2.minMaxLoc(distance)
        if peak <= 2.0:
            continue
        if refine_color:
            refinement_tasks.append(
                (
                    color[y0:y1, x0:x1],
                    region,
                    float(peak_xy[0]),
                    float(peak_xy[1]),
                    float(expected_area),
                    3,
                )
            )
            refinement_records.append(
                (y0, y1, x0, x1, float(peak_xy[0]), float(peak_xy[1]))
            )
        else:
            region = _seed_component(region, peak_xy[0], peak_xy[1])
            mask = np.zeros_like(foreground)
            mask[y0:y1, x0:x1] = region
            refinement_records.append(mask)
    refined_regions = _grabcut_seed_regions(refinement_tasks)
    refined_index = 0
    for record in refinement_records:
        if isinstance(record, np.ndarray):
            output.append(record)
            continue
        y0, y1, x0, x1, seed_x, seed_y = record
        region = _seed_component(
            refined_regions[refined_index], seed_x, seed_y
        )
        refined_index += 1
        mask = np.zeros_like(foreground)
        mask[y0:y1, x0:x1] = region
        output.append(mask)
    return output


def _fragment_descriptor(
    mask: np.ndarray,
    lab: np.ndarray,
    depth_mm: np.ndarray,
) -> dict[str, Any]:
    xs, ys = _nonzero_xy(mask)
    points = np.column_stack((xs, ys)).astype(np.float64)
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / max(1, len(points) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    major = vectors[:, order[0]]
    valid_depth = depth_mm[(mask > 0) & (depth_mm > 0)]
    return {
        "area": int(len(points)),
        "center": center,
        "major": major,
        "pca_ratio": float(values[order[0]] / max(values[order[1]], 1e-9)),
        "lab": np.median(lab[mask > 0], axis=0).astype(np.float64),
        "depth": float(np.median(valid_depth)) if valid_depth.size else None,
        "bounds": (
            int(np.min(xs)),
            int(np.min(ys)),
            int(np.max(xs)),
            int(np.max(ys)),
        ),
    }


def _mask_boundary_gap(first: np.ndarray, second: np.ndarray) -> float:
    if os.environ.get("PART_POSE_LEGACY_FULL_GAP_DISTANCE") == "1":
        distance = cv2.distanceTransform(
            (first == 0).astype(np.uint8), cv2.DIST_L2, 5
        )
        return float(np.min(distance[second > 0]))
    union = np.uint8((first > 0) | (second > 0)) * 255
    points = cv2.findNonZero(union)
    if points is None:
        return float("inf")
    x, y, width, height = cv2.boundingRect(points)
    # One background pixel keeps OpenCV's border treatment identical even when
    # the first mask touches its union box. All possible nearest target pixels
    # remain inside this crop, so the measured inter-mask gap is unchanged.
    x0 = max(0, x - 1)
    y0 = max(0, y - 1)
    x1 = min(first.shape[1], x + width + 1)
    y1 = min(first.shape[0], y + height + 1)
    first_crop = first[y0:y1, x0:x1]
    second_crop = second[y0:y1, x0:x1]
    distance = cv2.distanceTransform(
        (first_crop == 0).astype(np.uint8), cv2.DIST_L2, 5
    )
    return float(np.min(distance[second_crop > 0]))


def _connect_fragment_masks(first: np.ndarray, second: np.ndarray, thickness: int) -> np.ndarray:
    """Join an already-validated fragment pair without expanding its outer silhouette."""
    merged = np.where((first > 0) | (second > 0), 255, 0).astype(np.uint8)
    contours_first, _ = cv2.findContours(first, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours_second, _ = cv2.findContours(second, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours_first or not contours_second:
        return merged
    points_first = max(contours_first, key=cv2.contourArea)[:, 0, :]
    points_second = max(contours_second, key=cv2.contourArea)[:, 0, :]
    best_distance = float("inf")
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    # Contours are normally only a few hundred pixels.  Blocking avoids a large
    # temporary matrix for unusually detailed metal edges.
    for start in range(0, len(points_first), 256):
        block = points_first[start : start + 256]
        distance_sq = np.sum(
            np.square(block[:, None, :].astype(np.float32) - points_second[None, :, :]),
            axis=2,
        )
        flat_index = int(np.argmin(distance_sq))
        block_index, second_index = np.unravel_index(flat_index, distance_sq.shape)
        distance_value = float(distance_sq[block_index, second_index])
        if distance_value < best_distance:
            best_distance = distance_value
            best_pair = (block[block_index], points_second[second_index])
    if best_pair is not None:
        cv2.line(
            merged,
            tuple(int(value) for value in best_pair[0]),
            tuple(int(value) for value in best_pair[1]),
            255,
            thickness,
            cv2.LINE_8,
        )
    merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return merged


def _merge_fragmented_instances(
    masks: list[np.ndarray],
    color: np.ndarray,
    depth_mm: np.ndarray,
    expected_area_px: float | None,
    expected_pca_ratio: float | None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Merge tiny-gap pieces only when their union restores one recipe-sized shape.

    This is deliberately stricter than a global morphological close: two real
    neighbouring parts may have the same colour and height, while fragments of
    one part additionally form a recipe-sized, solid silhouette along the
    combined major axis.
    """
    if expected_area_px is None or expected_area_px < 400 or len(masks) < 2:
        return masks, []
    expected_ratio = max(float(expected_pca_ratio or 1.0), 1.0)
    maximum_gap = float(np.clip(math.sqrt(expected_area_px) * 0.06, 3.0, 7.0))
    bridge_thickness = int(np.clip(round(math.sqrt(expected_area_px) * 0.05), 3, 7))
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
    working = [mask.copy() for mask in masks]
    identities = [[index] for index in range(len(masks))]
    merges: list[dict[str, Any]] = []

    while len(working) >= 2:
        descriptors = [_fragment_descriptor(mask, lab, depth_mm) for mask in working]
        best: tuple[float, int, int, dict[str, Any]] | None = None
        for first_index in range(len(working)):
            first = descriptors[first_index]
            first_ratio = first["area"] / expected_area_px
            if first_ratio > 0.68:
                continue
            for second_index in range(first_index + 1, len(working)):
                second = descriptors[second_index]
                second_ratio = second["area"] / expected_area_px
                if second_ratio > 0.68:
                    continue
                combined_area_ratio = first_ratio + second_ratio
                if not 0.62 <= combined_area_ratio <= 1.25:
                    continue
                lab_delta = float(np.linalg.norm(first["lab"] - second["lab"]))
                if lab_delta > 18.0:
                    continue
                first_depth = first["depth"]
                second_depth = second["depth"]
                depth_delta = (
                    abs(first_depth - second_depth)
                    if first_depth is not None and second_depth is not None
                    else 0.0
                )
                if depth_delta > 12.0:
                    continue
                first_x0, first_y0, first_x1, first_y1 = first["bounds"]
                second_x0, second_y0, second_x1, second_y1 = second["bounds"]
                bounds_dx = max(
                    0,
                    first_x0 - second_x1,
                    second_x0 - first_x1,
                )
                bounds_dy = max(
                    0,
                    first_y0 - second_y1,
                    second_y0 - first_y1,
                )
                if math.hypot(bounds_dx, bounds_dy) > maximum_gap:
                    continue
                gap = _mask_boundary_gap(working[first_index], working[second_index])
                if gap > maximum_gap:
                    continue

                union = (working[first_index] > 0) | (working[second_index] > 0)
                union_descriptor = _fragment_descriptor(
                    union.astype(np.uint8) * 255, lab, depth_mm
                )
                combined_ratio = union_descriptor["pca_ratio"]
                aspect_error = abs(math.log(max(combined_ratio, 1e-6) / expected_ratio))
                individual_aspect_error = min(
                    abs(math.log(max(first["pca_ratio"], 1e-6) / expected_ratio)),
                    abs(math.log(max(second["pca_ratio"], 1e-6) / expected_ratio)),
                )
                if aspect_error > 0.65 or aspect_error + 0.02 >= individual_aspect_error:
                    continue
                area_error = abs(math.log(combined_area_ratio))
                individual_area_error = min(abs(math.log(first_ratio)), abs(math.log(second_ratio)))
                if area_error + 0.08 >= individual_area_error:
                    continue

                contours, _ = cv2.findContours(
                    union.astype(np.uint8) * 255,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                contour_points = np.concatenate(contours, axis=0)
                hull_area = float(cv2.contourArea(cv2.convexHull(contour_points)))
                solidity = union_descriptor["area"] / max(hull_area, 1.0)
                if solidity < 0.78:
                    continue
                center_vector = second["center"] - first["center"]
                center_distance = float(np.linalg.norm(center_vector))
                if expected_ratio >= 2.0 and center_distance > 1e-6:
                    axis_alignment = abs(
                        float(
                            np.dot(
                                center_vector / center_distance,
                                union_descriptor["major"],
                            )
                        )
                    )
                    if axis_alignment < 0.92:
                        continue
                else:
                    axis_alignment = 1.0
                score = gap + 5.0 * area_error + 3.0 * aspect_error + 2.0 * (1.0 - solidity)
                record = {
                    "source_indices": identities[first_index] + identities[second_index],
                    "gap_px": round(gap, 3),
                    "combined_area_ratio": round(combined_area_ratio, 5),
                    "combined_pca_ratio": round(combined_ratio, 5),
                    "lab_delta": round(lab_delta, 3),
                    "depth_delta_mm": round(depth_delta, 3),
                    "axis_alignment": round(axis_alignment, 5),
                    "solidity": round(solidity, 5),
                }
                if best is None or score < best[0]:
                    best = (score, first_index, second_index, record)
        if best is None:
            break
        _, first_index, second_index, record = best
        merged = _connect_fragment_masks(
            working[first_index], working[second_index], bridge_thickness
        )
        merged_identity = identities[first_index] + identities[second_index]
        for index in sorted((first_index, second_index), reverse=True):
            del working[index]
            del identities[index]
        working.append(merged)
        identities.append(merged_identity)
        merges.append(record)
    return working, merges


def _select_anisotropic_count(
    foreground: np.ndarray,
    expected_area: float,
    expected_pca_ratio: float,
    major_angle_deg: float,
    initial_count: int,
) -> tuple[int, float]:
    """Choose dense-instance count around the area estimate without hard-coding it."""
    xs, ys = _nonzero_xy(foreground)
    xy = np.column_stack((xs, ys)).astype(np.float64)
    angle = math.radians(major_angle_deg)
    major = np.array([math.cos(angle), math.sin(angle)], np.float64)
    minor = np.array([-math.sin(angle), math.cos(angle)], np.float64)
    length_ratio = math.sqrt(max(expected_pca_ratio, 1.0))
    points = np.column_stack((xy @ minor, (xy @ major) / length_ratio)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.04)
    best_count = initial_count
    best_quality = float("inf")
    lower = max(3, initial_count - 2)
    upper = min(60, initial_count + 2)
    for count in range(lower, upper + 1):
        with GRABCUT_LOCK:
            cv2.setRNGSeed(0)
            _, labels, centers = cv2.kmeans(
                points, count, None, criteria, 5, cv2.KMEANS_PP_CENTERS
            )
        areas: list[float] = []
        ratios: list[float] = []
        flat = labels.ravel()
        for cluster in range(count):
            cluster_xy = xy[flat == cluster]
            if len(cluster_xy) < 20:
                continue
            covariance = np.cov(cluster_xy.T)
            eigenvalues = np.linalg.eigvalsh(covariance)
            areas.append(float(len(cluster_xy)))
            ratios.append(float(max(eigenvalues) / max(min(eigenvalues), 1e-6)))
        if len(areas) != count:
            continue
        area_error = float(
            np.median(np.abs(np.log(np.maximum(areas, 1.0) / expected_area)))
        )
        aspect_error = float(
            np.median(
                np.abs(
                    np.log(
                        np.sqrt(np.maximum(ratios, 1e-3))
                        / math.sqrt(expected_pca_ratio)
                    )
                )
            )
        )
        major_centers = np.sort(centers[:, 1].astype(np.float64) * length_ratio)
        expected_major_span = math.sqrt(expected_area * length_ratio)
        split_points = np.flatnonzero(
            np.diff(major_centers) > expected_major_span * 0.45
        ) + 1
        rows = np.split(major_centers, split_points)
        row_sizes = np.asarray([len(row) for row in rows], np.float64)
        row_spread = float(
            np.median([np.std(row) / max(expected_major_span, 1.0) for row in rows])
        )
        row_imbalance = float(np.std(row_sizes) / max(np.mean(row_sizes), 1.0))
        singleton_ratio = float(np.count_nonzero(row_sizes < 2) / max(len(rows), 1))
        row_penalty = 0.8 * row_spread + 0.3 * row_imbalance + 0.5 * singleton_ratio
        # Keep a weak prior on the direct foreground-area estimate.  Without it
        # k-means can prefer 13 slightly oversized cells over a physically
        # plausible 7+7 layout even when the foreground footprint says 14.
        count_prior = 0.06 * abs(count - initial_count)
        quality = area_error + 0.7 * aspect_error + row_penalty + count_prior
        if quality < best_quality:
            best_quality = quality
            best_count = count
    return best_count, best_quality


def _robust_axial_angle(angle_records: list[tuple[float, float]]) -> tuple[float, int]:
    """Estimate a shared 180-degree axis while rejecting malformed components."""
    if not angle_records:
        raise ValueError("缺少可用主轴")
    angles = np.mod(np.asarray([angle for angle, _ in angle_records], np.float64), 180.0)
    # Very elongated fragments are useful, but must not dominate the consensus;
    # weight the evidence above isotropic shape and cap every single component.
    weights = np.asarray(
        [np.clip(float(ratio) - 1.0, 0.1, 4.0) for _, ratio in angle_records],
        np.float64,
    )
    grid = np.arange(180.0, dtype=np.float64)
    distance = np.abs((grid[:, None] - angles[None, :] + 90.0) % 180.0 - 90.0)
    support = np.sum(np.exp(-0.5 * np.square(distance / 14.0)) * weights[None, :], axis=1)
    mode = float(grid[int(np.argmax(support))])
    residual = np.abs((angles - mode + 90.0) % 180.0 - 90.0)
    inliers = residual <= 25.0
    if not np.any(inliers):
        return mode, 0
    doubled = np.radians(angles[inliers] * 2.0)
    inlier_weights = weights[inliers]
    refined = 0.5 * math.degrees(
        math.atan2(
            float(np.sum(np.sin(doubled) * inlier_weights)),
            float(np.sum(np.cos(doubled) * inlier_weights)),
        )
    )
    return float(refined % 180.0), int(np.count_nonzero(inliers))


def _refine_top_stack_masks(
    masks: list[np.ndarray],
    depth_mm: np.ndarray,
    roi_mask: np.ndarray,
    appearance_support: np.ndarray,
    expected_area_depth_samples: list[tuple[float, float]],
    *,
    invalid_depth_recovery_px: float = 60.0,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Return one mutually-exclusive top-surface silhouette per detected stack."""
    if not masks:
        return masks, []
    samples = [
        (float(area), float(depth))
        for area, depth in expected_area_depth_samples
        if area > 0 and depth > 0 and np.isfinite(area) and np.isfinite(depth)
    ]
    if not samples:
        return masks, []

    # Every admissible recovered pixel is within 60 px of one of the input
    # proposals. Running the many distance transforms on the full RGB-D frame
    # therefore computes values which can never participate in the result.
    # Keep six extra pixels for the 9x9 closing operation and evaluate the
    # unchanged algorithm on the exact local support. This is particularly
    # important on RK3588, where memory bandwidth dominates full-frame DTs.
    full_shape = depth_mm.shape
    union = np.zeros(full_shape, np.uint8)
    for mask in masks:
        union[mask > 0] = 255
    points = cv2.findNonZero(union)
    if points is None:
        return masks, []
    ux, uy, uw, uh = cv2.boundingRect(points)
    support_pad = 66
    crop_x0 = max(0, ux - support_pad)
    crop_y0 = max(0, uy - support_pad)
    crop_x1 = min(full_shape[1], ux + uw + support_pad)
    crop_y1 = min(full_shape[0], uy + uh + support_pad)
    original_masks = masks
    masks = [
        np.ascontiguousarray(mask[crop_y0:crop_y1, crop_x0:crop_x1])
        for mask in masks
    ]
    depth_mm = np.ascontiguousarray(
        depth_mm[crop_y0:crop_y1, crop_x0:crop_x1]
    )
    roi_mask = np.ascontiguousarray(
        roi_mask[crop_y0:crop_y1, crop_x0:crop_x1]
    )
    appearance_support = np.ascontiguousarray(
        appearance_support[crop_y0:crop_y1, crop_x0:crop_x1]
    )

    # Each RGB-support pixel belongs to its nearest depth proposal.  This keeps
    # touching piles mutually exclusive while allowing a top face to bridge a
    # wide D2C-invalid stripe.
    nearest_distance = np.full(depth_mm.shape, np.inf, np.float32)
    nearest_label = np.full(depth_mm.shape, -1, np.int16)
    for index, mask in enumerate(masks):
        distance = cv2.distanceTransform(np.uint8(mask == 0), cv2.DIST_L2, 3)
        update = distance < nearest_distance
        nearest_distance[update] = distance[update]
        nearest_label[update] = index

    refined: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = []
    close_kernel = np.ones((9, 9), np.uint8)
    for index, original in enumerate(masks):
        valid_values = depth_mm[(original > 0) & (depth_mm > 0)].astype(np.float32)
        if valid_values.size < 250:
            refined.append(original)
            continue
        low = math.floor(float(np.percentile(valid_values, 5)) / 2.0) * 2.0
        high = math.ceil(float(np.percentile(valid_values, 90)) / 2.0) * 2.0 + 2.0
        edges = np.arange(low, max(low + 4.0, high) + 0.1, 2.0, dtype=np.float32)
        histogram, edges = np.histogram(valid_values, bins=edges)
        top_depth = float(edges[int(np.argmax(histogram))] + 1.0)
        seed = (
            (original > 0)
            & (depth_mm >= top_depth - 6.0)
            & (depth_mm <= top_depth + 8.0)
        )
        if np.count_nonzero(seed) < 250:
            refined.append(original)
            continue

        target_area = float(
            np.median(
                [area * (source_depth / top_depth) ** 2 for area, source_depth in samples]
            )
        )
        depth_float = depth_mm.astype(np.float32)
        allowed_deeper_mm = 10.0
        depth_gate = (depth_mm == 0) | (
            (depth_float >= top_depth - 8.0)
            & (depth_float <= top_depth + allowed_deeper_mm)
        )
        # Invalid D2C pixels may bridge a specular stripe inside the same top
        # face, but they must not be used as a long path into the bin floor or
        # an exposed lower layer. The old unrestricted 60 px recovery created
        # a large false tail and could flip an otherwise static part by 180°.
        seed_distance = cv2.distanceTransform(
            np.uint8(~seed), cv2.DIST_L2, 3
        )
        invalid_depth_local = (depth_mm > 0) | (
            seed_distance <= invalid_depth_recovery_px
        )
        allowed = (
            appearance_support
            & (roi_mask > 0)
            & depth_gate
            & invalid_depth_local
            & (nearest_label == index)
            & (nearest_distance <= 60.0)
        )
        allowed |= seed
        growth_distance = seed_distance

        support_y, support_x = np.nonzero(allowed | seed)
        if support_x.size:
            build_pad = 5
            build_x0 = max(0, int(support_x.min()) - build_pad)
            build_x1 = min(original.shape[1], int(support_x.max()) + build_pad + 1)
            build_y0 = max(0, int(support_y.min()) - build_pad)
            build_y1 = min(original.shape[0], int(support_y.max()) + build_pad + 1)
        else:
            build_x0, build_y0, build_x1, build_y1 = 0, 0, 1, 1
        allowed_crop = allowed[build_y0:build_y1, build_x0:build_x1]
        growth_crop = growth_distance[build_y0:build_y1, build_x0:build_x1]
        seed_crop = seed[build_y0:build_y1, build_x0:build_x1]
        nearest_crop = nearest_label[build_y0:build_y1, build_x0:build_x1]

        def build(distance_limit: float) -> np.ndarray:
            proposal = np.uint8(allowed_crop & (growth_crop <= distance_limit)) * 255
            proposal = cv2.morphologyEx(proposal, cv2.MORPH_CLOSE, close_kernel)
            count, labels, _, _ = cv2.connectedComponentsWithStats(proposal, 8)
            touching = [
                label
                for label in range(1, count)
                if np.count_nonzero((labels == label) & seed_crop) > 0
            ]
            connected = np.isin(labels, touching).astype(np.uint8) * 255
            contours, _ = cv2.findContours(
                connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            filled_crop = np.zeros_like(proposal)
            if contours:
                cv2.fillPoly(filled_crop, contours, 255)
            filled_crop[(nearest_crop != index) & ~seed_crop] = 0
            filled = np.zeros_like(original)
            filled[build_y0:build_y1, build_x0:build_x1] = filled_crop
            return filled

        maximum_distance = (
            float(np.max(growth_distance[allowed])) if np.any(allowed) else 0.0
        )
        # Candidate hypotheses need the learned single-part scale to reject a
        # same-shape merge. This comes from temporary teaching, is corrected
        # for depth, and never uses total scene foreground area as a count.
        lower, upper = 0.0, maximum_distance
        best = build(lower)
        best_error = abs(float(np.count_nonzero(best)) - target_area)
        for _ in range(14):
            middle = 0.5 * (lower + upper)
            proposal = build(middle)
            proposal_area = int(np.count_nonzero(proposal))
            error = abs(float(proposal_area) - target_area)
            if error < best_error:
                best, best_error = proposal, error
            if proposal_area < target_area:
                lower = middle
            else:
                upper = middle
        original_area = int(np.count_nonzero(original))
        refined_area = int(np.count_nonzero(best))
        original_error = abs(
            math.log(max(original_area, 1) / max(target_area, 1.0))
        )
        refined_error = abs(
            math.log(max(refined_area, 1) / max(target_area, 1.0))
        )
        use_refined = bool(
            refined_area >= target_area * 0.55
            and refined_area <= target_area * 1.35
            and refined_error + 0.015 < original_error
        )
        selected = best if use_refined else original
        refined.append(selected)
        diagnostics.append(
            {
                "index": index,
                "applied": use_refined,
                "top_depth_mm": round(top_depth, 3),
                "allowed_deeper_mm": round(allowed_deeper_mm, 3),
                "invalid_depth_recovery_px": round(
                    float(invalid_depth_recovery_px), 3
                ),
                "target_area_px": int(round(target_area)),
                "selection_uses_taught_single_part_scale": True,
                "original_area_px": original_area,
                "refined_area_px": refined_area,
                "selected_area_px": int(np.count_nonzero(selected)),
                "recovered_invalid_depth_px": int(
                    np.count_nonzero((selected > 0) & (depth_mm == 0))
                ),
                "deeper_layer_pixels_removed": int(
                    np.count_nonzero(
                        (original > 0)
                        & (depth_mm > top_depth + 10.0)
                        & (selected == 0)
                    )
                ),
            }
        )
    expanded: list[np.ndarray] = []
    for selected, original in zip(refined, original_masks):
        restored = np.zeros(full_shape, np.uint8)
        restored[crop_y0:crop_y1, crop_x0:crop_x1] = selected
        # Input masks contain no pixels outside the crop by construction. This
        # assertion makes a future recovery-radius change fail visibly instead
        # of silently invalidating the local-support contract.
        if np.any(original[:crop_y0]) or np.any(original[crop_y1:]):
            raise RuntimeError("顶层轮廓局部支持范围不足")
        expanded.append(restored)
    return expanded, diagnostics


def _initialized_stack_grid_masks(
    foreground: np.ndarray,
    row_counts: tuple[int, int],
) -> list[np.ndarray]:
    """Split a touching mass from an explicit two-row initialization.

    Counts are proposal hypotheses, not fixed production layout assumptions;
    all positive splits of the inferred total are evaluated by quality later.
    """
    xs, ys = _nonzero_xy(foreground)
    total = int(sum(row_counts))
    if total < 2 or len(xs) < total * 250:
        return []
    points = np.column_stack((xs, ys)).astype(np.float32)
    x0, x1 = np.percentile(xs, [2, 98])
    y0, y1 = np.percentile(ys, [5, 95])
    centers: list[tuple[float, float]] = []
    for row, count in enumerate(row_counts):
        center_y = float(y0 + (row + 0.5) * (y1 - y0) / 2.0)
        for column in range(count):
            centers.append(
                (float(x0 + (column + 0.5) * (x1 - x0) / count), center_y)
            )
    initial = np.asarray(centers, np.float32)
    if os.environ.get("PART_POSE_LEGACY_GRID_DISTANCE") == "1":
        distances = np.sum(
            np.square(points[:, None, :] - initial[None, :, :]), axis=2
        )
        labels = np.argmin(distances, axis=1).astype(np.int32).reshape(-1, 1)
    else:
        # Centres are two regular rows. Find the nearest column in each row
        # analytically, then compare the two row candidates. This is exactly
        # the same Voronoi assignment as the NxK matrix above, including its
        # lower-index tie rule, but uses O(N) memory and arithmetic.
        px = points[:, 0]
        py = points[:, 1]
        row_candidates: list[np.ndarray] = []
        row_distances: list[np.ndarray] = []
        offset = 0
        x_span = np.float32(x1 - x0)
        for row, count in enumerate(row_counts):
            step = np.float32(x_span / np.float32(count))
            scaled = (px - np.float32(x0)) / step
            columns = np.ceil(scaled).astype(np.int32) - 1
            columns = np.clip(columns, 0, count - 1)
            center_x = np.float32(x0) + (
                columns.astype(np.float32) + np.float32(0.5)
            ) * step
            center_y = np.float32(
                y0 + (row + 0.5) * (y1 - y0) / 2.0
            )
            dx = px - center_x
            dy = py - center_y
            row_candidates.append(columns + offset)
            row_distances.append(np.square(dx) + np.square(dy))
            offset += count
        choose_lower = row_distances[1] < row_distances[0]
        flat_labels = np.where(
            choose_lower, row_candidates[1], row_candidates[0]
        ).astype(np.int32)
        labels = flat_labels.reshape(-1, 1)
    result: list[np.ndarray] = []
    flat_labels = labels.ravel()
    for cluster in range(total):
        pixels = points[flat_labels == cluster].astype(np.int32)
        if len(pixels) < 250:
            return []
        mask = np.zeros_like(foreground)
        mask[pixels[:, 1], pixels[:, 0]] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, component_labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            return []
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        result.append(np.uint8(component_labels == largest) * 255)
    return result


def _top_stack_proposal_quality(
    masks: list[np.ndarray],
    depth_mm: np.ndarray,
    expected_pca_ratio: float,
    expected_area_depth_samples: list[tuple[float, float]],
) -> float:
    if not masks:
        return float("inf")
    area_errors: list[float] = []
    aspect_errors: list[float] = []
    for mask in masks:
        values = depth_mm[(mask > 0) & (depth_mm > 0)]
        if values.size < 250:
            return float("inf")
        local_depth = float(np.median(values))
        target_area = float(
            np.median(
                [
                    float(area) * (float(source_depth) / local_depth) ** 2
                    for area, source_depth in expected_area_depth_samples
                    if area > 0 and source_depth > 0
                ]
            )
        )
        area = float(np.count_nonzero(mask))
        area_errors.append(abs(math.log(max(area, 1.0) / max(target_area, 1.0))))
        try:
            _, ratio = mask_pca_angle(mask)
        except ValueError:
            return float("inf")
        aspect_errors.append(
            abs(
                math.log(
                    math.sqrt(max(ratio, 1e-3))
                    / math.sqrt(max(expected_pca_ratio, 1e-3))
                )
            )
        )
    # Mean plus a weak worst-cell penalty is intentional: a proposal that gets
    # four piles right but turns the fifth into a seam sliver is still a failed
    # five-pile segmentation.  A median hid exactly that failure mode.
    return float(
        np.mean(area_errors)
        + 0.7 * np.mean(aspect_errors)
        + 0.12 * max(area_errors)
        + 0.08 * max(aspect_errors)
    )


def _top_stack_shape_quality(
    masks: list[np.ndarray], expected_pca_ratio: float
) -> float:
    """Score cell shape without using foreground or taught pixel area.

    Count/layout selection must not infer how many visible top parts exist from
    the total foreground area: exposed lower layers make that quantity grow
    without adding another visible part.  PCA aspect is scale-free, so it can
    reject merged/sliver cells while allowing every newly taught part size.
    """
    if not masks:
        return float("inf")
    errors: list[float] = []
    for mask in masks:
        try:
            _, ratio = mask_pca_angle(mask)
        except ValueError:
            return float("inf")
        errors.append(
            abs(
                math.log(
                    math.sqrt(max(ratio, 1e-3))
                    / math.sqrt(max(expected_pca_ratio, 1e-3))
                )
            )
        )
    return float(0.70 * np.mean(errors) + 0.12 * max(errors))


def _layout_boundary_evidence(
    masks: list[np.ndarray],
    color: np.ndarray,
    depth_mm: np.ndarray,
) -> float:
    """Measure whether proposed cell dividers follow actual RGB-D boundaries."""
    if len(masks) < 2:
        return 0.0
    labels = np.zeros(depth_mm.shape, np.int16)
    for index, mask in enumerate(masks, 1):
        labels[mask > 0] = index
    boundary_x = (
        (labels[:, 1:] != labels[:, :-1])
        & (labels[:, 1:] > 0)
        & (labels[:, :-1] > 0)
    )
    boundary_y = (
        (labels[1:, :] != labels[:-1, :])
        & (labels[1:, :] > 0)
        & (labels[:-1, :] > 0)
    )
    boundary_pixels = int(np.count_nonzero(boundary_x) + np.count_nonzero(boundary_y))
    if boundary_pixels < 20:
        return 0.0

    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_x = np.linalg.norm(lab[:, 1:, :] - lab[:, :-1, :], axis=2)
    lab_y = np.linalg.norm(lab[1:, :, :] - lab[:-1, :, :], axis=2)
    lab_values = np.concatenate((lab_x[boundary_x], lab_y[boundary_y]))
    # Clip isolated texture/specular edges so one scratch cannot certify a
    # divider that cuts through a part.  Real inter-part boundaries contribute
    # consistently along the full divider.
    lab_mean = float(np.mean(np.clip(lab_values, 0.0, 60.0)))
    lab_score = float(np.clip((lab_mean - 8.0) / 18.0, 0.0, 1.0))

    depth = depth_mm.astype(np.float32)
    valid_x = boundary_x & (depth[:, 1:] > 0) & (depth[:, :-1] > 0)
    valid_y = boundary_y & (depth[1:, :] > 0) & (depth[:-1, :] > 0)
    depth_values = np.concatenate(
        (
            np.abs(depth[:, 1:] - depth[:, :-1])[valid_x],
            np.abs(depth[1:, :] - depth[:-1, :])[valid_y],
        )
    )
    depth_edge_fraction = (
        float(np.mean(depth_values > 2.0)) if depth_values.size else 0.0
    )
    depth_score = float(
        np.clip((depth_edge_fraction - 0.04) / 0.18, 0.0, 1.0)
    )
    return float(0.65 * lab_score + 0.35 * depth_score)


def _source_contour_support(
    color: np.ndarray,
    depth_mm: np.ndarray,
    foreground: np.ndarray,
) -> np.ndarray:
    """Build an RGB-D edge map independently from every layout hypothesis."""
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    support = cv2.Canny(gray, 35, 90) > 0
    depth = depth_mm.astype(np.float32)
    valid = depth_mm > 0
    depth_x = np.zeros(depth.shape, bool)
    depth_y = np.zeros(depth.shape, bool)
    depth_x[:, 1:] = (
        valid[:, 1:]
        & valid[:, :-1]
        & (np.abs(depth[:, 1:] - depth[:, :-1]) >= 2.0)
    )
    depth_y[1:, :] = (
        valid[1:, :]
        & valid[:-1, :]
        & (np.abs(depth[1:, :] - depth[:-1, :]) >= 2.0)
    )
    support |= depth_x | depth_y
    support |= (
        cv2.morphologyEx(
            (foreground > 0).astype(np.uint8),
            cv2.MORPH_GRADIENT,
            np.ones((3, 3), np.uint8),
        )
        > 0
    )
    # Calibration and Bayer/depth resampling can displace the same physical
    # edge by one or two pixels.  The tolerance is fixed in image space and is
    # not derived from any proposed cell, keeping this evidence independent.
    return cv2.dilate(
        support.astype(np.uint8), np.ones((5, 5), np.uint8)
    ) > 0


def _source_separator_support(
    color: np.ndarray, depth_mm: np.ndarray, foreground: np.ndarray
) -> np.ndarray:
    """Return strong internal RGB-D edges that a layout should explain."""
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    rgb_edge = np.zeros(depth_mm.shape, bool)
    rgb_edge[:, 1:] |= np.linalg.norm(
        lab[:, 1:, :] - lab[:, :-1, :], axis=2
    ) >= 18.0
    rgb_edge[1:, :] |= np.linalg.norm(
        lab[1:, :, :] - lab[:-1, :, :], axis=2
    ) >= 18.0
    depth = depth_mm.astype(np.float32)
    valid = depth_mm > 0
    depth_edge = np.zeros(depth_mm.shape, bool)
    depth_edge[:, 1:] |= (
        valid[:, 1:]
        & valid[:, :-1]
        & (np.abs(depth[:, 1:] - depth[:, :-1]) >= 3.0)
    )
    depth_edge[1:, :] |= (
        valid[1:, :]
        & valid[:-1, :]
        & (np.abs(depth[1:, :] - depth[:-1, :]) >= 3.0)
    )
    inner = cv2.erode(
        (foreground > 0).astype(np.uint8), np.ones((9, 9), np.uint8)
    ) > 0
    return (rgb_edge | depth_edge) & inner


def _layout_free_taught_outline_hypotheses(
    color: np.ndarray,
    depth_mm: np.ndarray,
    roi_mask: np.ndarray,
    appearance_support: np.ndarray,
    foreground_support: np.ndarray,
    expected_shape_mask: np.ndarray,
    expected_area_px: float,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Find complete taught outlines without assuming rows, columns or count.

    Total foreground area is intentionally absent.  Candidate count is the
    number of locally maximal rigid outlines whose perimeter is supported by
    the original appearance/depth boundary and whose interior looks like the
    taught material.  This makes scattered, rotated and mutually occluding
    top stacks first-class layouts instead of exceptions to a grid model.
    """
    template = np.uint8(np.asarray(expected_shape_mask) > 0) * 255
    if (
        template.shape != (CANVAS_SIZE, CANVAS_SIZE)
        or np.count_nonzero(template) < 100
        or expected_area_px <= 100
        or np.count_nonzero(roi_mask) < 100
    ):
        return [], []

    appearance = cv2.morphologyEx(
        np.uint8(appearance_support) * 255,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
    )
    strict_support = cv2.morphologyEx(
        appearance,
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8),
    ) > 0
    depth = depth_mm.astype(np.float32)
    valid = depth_mm > 0
    depth_edge = np.zeros(depth_mm.shape, bool)
    depth_edge[:, 1:] = (
        valid[:, 1:]
        & valid[:, :-1]
        & (np.abs(depth[:, 1:] - depth[:, :-1]) >= 3.0)
    )
    depth_edge[1:, :] |= (
        valid[1:, :]
        & valid[:-1, :]
        & (np.abs(depth[1:, :] - depth[:-1, :]) >= 3.0)
    )
    strict_support = cv2.dilate(
        np.uint8(strict_support | depth_edge) * 255,
        np.ones((5, 5), np.uint8),
    )
    strict_support[roi_mask == 0] = 0
    separator_support = _source_separator_support(
        color, depth_mm, np.uint8(foreground_support > 0) * 255
    )

    roi_x, roi_y = _nonzero_xy(roi_mask)
    x0, x1 = int(roi_x.min()), int(roi_x.max()) + 1
    y0, y1 = int(roi_y.min()), int(roi_y.max()) + 1
    search = strict_support[y0:y1, x0:x1]
    template_area = float(np.count_nonzero(template))
    try:
        _, template_pca_ratio = mask_pca_angle(template)
    except ValueError:
        template_pca_ratio = 1.0
    minimum_hypothesis_score = 0.68 if template_pca_ratio < 3.0 else 0.74
    base_scale = math.sqrt(float(expected_area_px) / max(template_area, 1.0))
    def evaluate_rigid_outline(
        task: tuple[float, np.ndarray, int],
    ) -> list[dict[str, Any]]:
        scale_factor, resized, angle = task
        height, width = resized.shape
        matrix = cv2.getRotationMatrix2D(
            (width * 0.5, height * 0.5), float(angle), 1.0
        )
        rotated = cv2.warpAffine(
            resized,
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
        )
        contours, _ = cv2.findContours(
            rotated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return []
        crop_x, crop_y, crop_width, crop_height = cv2.boundingRect(
            max(contours, key=cv2.contourArea)
        )
        candidate = rotated[
            crop_y : crop_y + crop_height,
            crop_x : crop_x + crop_width,
        ]
        if search.shape[0] < crop_height or search.shape[1] < crop_width:
            return []
        candidate_edge = cv2.morphologyEx(
            candidate,
            cv2.MORPH_GRADIENT,
            np.ones((3, 3), np.uint8),
        ) > 0
        # These masks depend only on this rigid taught-outline hypothesis,
        # not on its position in the image.  Keeping them outside the peak
        # loop is exactly equivalent and avoids thousands of repeated
        # erosions/distance transforms in a dense bin.
        interior = cv2.erode(candidate, np.ones((7, 7), np.uint8)) > 0
        distance_inside = cv2.distanceTransform(
            np.uint8(candidate > 0), cv2.DIST_L2, 3
        )
        central_region = distance_inside >= (
            0.55 * float(np.max(distance_inside))
        )
        edge_count = int(np.count_nonzero(candidate_edge))
        interior_count = int(np.count_nonzero(interior))
        score_map = cv2.matchTemplate(
            search,
            np.uint8(candidate_edge) * 255,
            cv2.TM_CCORR_NORMED,
        )
        # Reject impossible translations in vectorized C code before the
        # Python diagnostics loop.  The deliberately relaxed 0.59/0.34
        # pre-gates can only admit extra positions; the exact original
        # 0.60/0.35 checks below remain authoritative.
        edge_support_map = cv2.matchTemplate(
            np.uint8(search > 0),
            np.uint8(candidate_edge),
            cv2.TM_CCORR,
        ) / max(edge_count, 1)
        appearance_ratio_map = cv2.matchTemplate(
            np.uint8(appearance_support[y0:y1, x0:x1]),
            np.uint8(interior),
            cv2.TM_CCORR,
        ) / max(interior_count, 1)
        depth_valid_ratio_map = cv2.matchTemplate(
            np.uint8(valid[y0:y1, x0:x1]),
            np.uint8(interior),
            cv2.TM_CCORR,
        ) / max(interior_count, 1)
        roi_retained_map = cv2.matchTemplate(
            np.uint8(roi_mask[y0:y1, x0:x1] > 0),
            np.uint8(candidate > 0),
            cv2.TM_CCORR,
        ) / max(int(np.count_nonzero(candidate)), 1)
        local_maximum = cv2.dilate(score_map, np.ones((9, 9), np.uint8))
        combined_score_map = (
            0.60 * edge_support_map
            + 0.25 * appearance_ratio_map
            + 0.15 * score_map
        )
        peak_y, peak_x = np.nonzero(
            (score_map >= local_maximum - 1e-6)
            & (score_map >= 0.10)
            & (edge_support_map >= 0.60 - 1e-6)
            & (appearance_ratio_map >= 0.60 - 1e-6)
            & (depth_valid_ratio_map >= 0.35 - 1e-6)
            & (roi_retained_map >= 0.96 - 1e-6)
            & (combined_score_map >= minimum_hypothesis_score - 1e-6)
        )
        task_raw: list[dict[str, Any]] = []
        for local_y, local_x in zip(peak_y, peak_x):
                left = x0 + int(local_x)
                top = y0 + int(local_y)
                candidate_support = strict_support[
                    top : top + crop_height,
                    left : left + crop_width,
                ] > 0
                candidate_appearance = appearance_support[
                    top : top + crop_height,
                    left : left + crop_width,
                ]
                candidate_valid = valid[
                    top : top + crop_height,
                    left : left + crop_width,
                ]
                edge_support = float(
                    np.count_nonzero(candidate_edge & candidate_support)
                    / max(edge_count, 1)
                )
                appearance_ratio = float(
                    np.count_nonzero(interior & candidate_appearance)
                    / max(interior_count, 1)
                )
                depth_valid_ratio = float(
                    np.count_nonzero(interior & candidate_valid)
                    / max(interior_count, 1)
                )
                # This is the original rejection gate.  Apply it before the
                # expensive diagnostics below: rejected positions never expose
                # those diagnostics and therefore cannot affect selection.
                if (
                    edge_support < 0.60
                    or appearance_ratio < 0.60
                    or depth_valid_ratio < 0.35
                ):
                    continue
                score = (
                    0.60 * edge_support
                    + 0.25 * appearance_ratio
                    + 0.15 * float(score_map[local_y, local_x])
                )
                if score < minimum_hypothesis_score:
                    continue
                # Preserve the authoritative pixel-exact ROI check below, but
                # reject clearly clipped translations before diagnostics.
                if float(roi_retained_map[local_y, local_x]) < 0.959:
                    continue
                roi_retained = float(
                    np.count_nonzero(
                        (candidate > 0)
                        & (
                            roi_mask[
                                top : top + crop_height,
                                left : left + crop_width,
                            ]
                            > 0
                        )
                    )
                    / max(np.count_nonzero(candidate), 1)
                )
                if roi_retained < 0.96:
                    continue
                task_raw.append(
                    {
                        "_candidate": candidate,
                        "_interior": interior,
                        "_central_region": central_region,
                        "_left": left,
                        "_top": top,
                        "center": (
                            left + crop_width * 0.5,
                            top + crop_height * 0.5,
                        ),
                        "angle_deg": float(angle),
                        "scale_factor": float(scale_factor),
                        "score": score,
                        "template_match_score": float(
                            score_map[local_y, local_x]
                        ),
                        "strict_edge_support_ratio": edge_support,
                        "appearance_support_ratio": appearance_ratio,
                        "depth_valid_ratio": depth_valid_ratio,
                    }
                )
        return task_raw

    resized_templates = [
        (
            scale_factor,
            cv2.resize(
                template,
                None,
                fx=base_scale * scale_factor,
                fy=base_scale * scale_factor,
                interpolation=cv2.INTER_NEAREST,
            ),
        )
        for scale_factor in (0.96, 1.04)
    ]
    rigid_tasks = [
        (scale_factor, resized, angle)
        for scale_factor, resized in resized_templates
        for angle in range(0, 180, 10)
    ]
    layout_free_threads = max(
        1, int(os.environ.get("PART_POSE_LAYOUT_FREE_THREADS", "1"))
    )
    if layout_free_threads > 1:
        with ThreadPoolExecutor(
            max_workers=min(layout_free_threads, len(rigid_tasks))
        ) as executor:
            raw_batches = list(executor.map(evaluate_rigid_outline, rigid_tasks))
    else:
        raw_batches = [evaluate_rigid_outline(task) for task in rigid_tasks]
    raw = [item for batch in raw_batches for item in batch]
    selected: list[dict[str, Any]] = []
    minimum_center_distance = 0.58 * math.sqrt(float(expected_area_px))
    def local_mask_intersection(
        first: dict[str, Any], second: dict[str, Any]
    ) -> int:
        first_mask = first["_candidate"] > 0
        second_mask = second["_candidate"] > 0
        first_left, first_top = int(first["_left"]), int(first["_top"])
        second_left, second_top = int(second["_left"]), int(second["_top"])
        left = max(first_left, second_left)
        top = max(first_top, second_top)
        right = min(
            first_left + first_mask.shape[1],
            second_left + second_mask.shape[1],
        )
        bottom = min(
            first_top + first_mask.shape[0],
            second_top + second_mask.shape[0],
        )
        if left >= right or top >= bottom:
            return 0
        first_crop = first_mask[
            top - first_top : bottom - first_top,
            left - first_left : right - first_left,
        ]
        second_crop = second_mask[
            top - second_top : bottom - second_top,
            left - second_left : right - second_left,
        ]
        return int(np.count_nonzero(first_crop & second_crop))

    for candidate in sorted(raw, key=lambda item: item["score"], reverse=True):
        duplicate = False
        for accepted in selected:
            center_distance = math.dist(candidate["center"], accepted["center"])
            if center_distance < minimum_center_distance:
                duplicate = True
                break
            intersection = local_mask_intersection(candidate, accepted)
            union = int(
                np.count_nonzero(candidate["_candidate"])
                + np.count_nonzero(accepted["_candidate"])
                - intersection
            )
            if intersection / max(union, 1) >= 0.42:
                duplicate = True
                break
        if duplicate:
            continue
        selected.append(candidate)
        if len(selected) >= 20:
            break

    masks: list[np.ndarray] = []
    for item in selected:
        candidate = item.pop("_candidate")
        interior = item.pop("_interior")
        central_region = item.pop("_central_region")
        left = int(item.pop("_left"))
        top = int(item.pop("_top"))
        crop_height, crop_width = candidate.shape
        candidate_foreground = foreground_support[
            top : top + crop_height, left : left + crop_width
        ] > 0
        interior_foreground = np.uint8(interior & candidate_foreground)
        foreground_supported_pixels = int(
            np.count_nonzero(interior_foreground)
        )
        foreground_ratio = float(
            foreground_supported_pixels / max(int(np.count_nonzero(interior)), 1)
        )
        foreground_component_count, _, foreground_stats, _ = (
            cv2.connectedComponentsWithStats(interior_foreground, 8)
        )
        foreground_largest_component_ratio = float(
            np.max(foreground_stats[1:, cv2.CC_STAT_AREA])
            / max(foreground_supported_pixels, 1)
            if foreground_component_count > 1
            else 0.0
        )
        candidate_appearance = appearance_support[
            top : top + crop_height, left : left + crop_width
        ]
        interior_appearance = np.uint8(interior & candidate_appearance)
        appearance_component_count, _, appearance_stats, _ = (
            cv2.connectedComponentsWithStats(interior_appearance, 8)
        )
        appearance_supported_pixels = int(
            np.count_nonzero(interior_appearance)
        )
        appearance_largest_component_ratio = float(
            np.max(appearance_stats[1:, cv2.CC_STAT_AREA])
            / max(appearance_supported_pixels, 1)
            if appearance_component_count > 1
            else 0.0
        )
        central_count = int(np.count_nonzero(central_region))
        central_foreground_ratio = float(
            np.count_nonzero(central_region & candidate_foreground)
            / max(central_count, 1)
        )
        internal_separator = np.uint8(
            interior
            & separator_support[
                top : top + crop_height, left : left + crop_width
            ]
        )
        interior_count = int(np.count_nonzero(interior))
        separator_density = float(
            np.count_nonzero(internal_separator) / max(interior_count, 1)
        )
        separator_count, _, separator_stats, _ = (
            cv2.connectedComponentsWithStats(
                cv2.dilate(internal_separator, np.ones((3, 3), np.uint8)), 8
            )
        )
        separator_span_ratio = max(
            (
                max(
                    float(separator_stats[index, cv2.CC_STAT_WIDTH])
                    / max(crop_width, 1),
                    float(separator_stats[index, cv2.CC_STAT_HEIGHT])
                    / max(crop_height, 1),
                )
                for index in range(1, separator_count)
            ),
            default=0.0,
        )
        candidate_valid = valid[
            top : top + crop_height, left : left + crop_width
        ]
        surface_y, surface_x = np.nonzero(interior & candidate_valid)
        if len(surface_x) >= 100:
            surface_z = depth_mm[top + surface_y, left + surface_x].astype(
                np.float64
            )
            median_z = float(np.median(surface_z))
            surface_median_depth_mm = median_z
            robust = np.abs(surface_z - median_z) <= 12.0
            if np.count_nonzero(robust) >= 100:
                design = np.column_stack(
                    (
                        surface_x[robust],
                        surface_y[robust],
                        np.ones(np.count_nonzero(robust)),
                    )
                ).astype(np.float64)
                plane, *_ = np.linalg.lstsq(
                    design, surface_z[robust], rcond=None
                )
                residual = np.abs(
                    surface_z
                    - (
                        plane[0] * surface_x
                        + plane[1] * surface_y
                        + plane[2]
                    )
                )
                surface_plane_inlier_ratio = float(np.mean(residual <= 2.5))
                surface_plane_residual_median_mm = float(np.median(residual))
            else:
                surface_plane_inlier_ratio = 0.0
                surface_plane_residual_median_mm = float("inf")
        else:
            surface_plane_inlier_ratio = 0.0
            surface_plane_residual_median_mm = float("inf")
            surface_median_depth_mm = float("inf")
        item.update(
            {
                "foreground_support_ratio": foreground_ratio,
                "foreground_largest_component_ratio": (
                    foreground_largest_component_ratio
                ),
                "appearance_largest_component_ratio": (
                    appearance_largest_component_ratio
                ),
                "central_foreground_ratio": central_foreground_ratio,
                "internal_separator_density": separator_density,
                "internal_separator_span_ratio": separator_span_ratio,
                "surface_plane_inlier_ratio": surface_plane_inlier_ratio,
                "surface_plane_residual_median_mm": (
                    surface_plane_residual_median_mm
                ),
                "surface_median_depth_mm": surface_median_depth_mm,
            }
        )
        full = np.zeros_like(roi_mask)
        full[top : top + crop_height, left : left + crop_width] = candidate
        masks.append(full)
    diagnostics = [
        {
            **item,
            "center": [round(float(value), 3) for value in item["center"]],
            "score": round(float(item["score"]), 6),
            "template_match_score": round(
                float(item["template_match_score"]), 6
            ),
            "strict_edge_support_ratio": round(
                float(item["strict_edge_support_ratio"]), 6
            ),
            "appearance_support_ratio": round(
                float(item["appearance_support_ratio"]), 6
            ),
            "depth_valid_ratio": round(float(item["depth_valid_ratio"]), 6),
            "foreground_support_ratio": round(
                float(item["foreground_support_ratio"]), 6
            ),
            "foreground_largest_component_ratio": round(
                float(item["foreground_largest_component_ratio"]), 6
            ),
            "appearance_largest_component_ratio": round(
                float(item["appearance_largest_component_ratio"]), 6
            ),
            "central_foreground_ratio": round(
                float(item["central_foreground_ratio"]), 6
            ),
            "internal_separator_density": round(
                float(item["internal_separator_density"]), 6
            ),
            "internal_separator_span_ratio": round(
                float(item["internal_separator_span_ratio"]), 6
            ),
            "surface_plane_inlier_ratio": round(
                float(item["surface_plane_inlier_ratio"]), 6
            ),
            "surface_plane_residual_median_mm": (
                round(float(item["surface_plane_residual_median_mm"]), 6)
                if np.isfinite(item["surface_plane_residual_median_mm"])
                else None
            ),
            "surface_median_depth_mm": (
                round(float(item["surface_median_depth_mm"]), 6)
                if np.isfinite(item["surface_median_depth_mm"])
                else None
            ),
        }
        for item in selected
    ]
    return masks, diagnostics


def _layout_separator_coverage(
    masks: list[np.ndarray], source_separator_support: np.ndarray
) -> float:
    """Fraction of independent internal edges explained by cell dividers."""
    total = int(np.count_nonzero(source_separator_support))
    if len(masks) < 2 or total < 20:
        return 0.0
    labels = np.zeros(source_separator_support.shape, np.int16)
    for index, mask in enumerate(masks, 1):
        labels[mask > 0] = index
    divider = np.zeros(source_separator_support.shape, np.uint8)
    change_x = (
        (labels[:, 1:] != labels[:, :-1])
        & (labels[:, 1:] > 0)
        & (labels[:, :-1] > 0)
    )
    change_y = (
        (labels[1:, :] != labels[:-1, :])
        & (labels[1:, :] > 0)
        & (labels[:-1, :] > 0)
    )
    divider[:, 1:][change_x] = 255
    divider[1:, :][change_y] = 255
    divider = cv2.dilate(divider, np.ones((9, 9), np.uint8))
    return float(
        np.count_nonzero((divider > 0) & source_separator_support) / total
    )


def _canonical_silhouette_iou(
    mask: np.ndarray,
    expected_shape_mask: np.ndarray,
    expected_pca_offsets_deg: list[float],
) -> float:
    """Return the best rigid, scale-normalized IoU with the taught outline."""
    xs, ys = _nonzero_xy(mask)
    if len(xs) < 20:
        return 0.0
    try:
        pca_angle, _ = mask_pca_angle(mask)
    except ValueError:
        return 0.0
    expected = np.asarray(expected_shape_mask) > 0
    if expected.shape != (CANVAS_SIZE, CANVAS_SIZE):
        return 0.0
    # Front/back aggregates describe the same rigid outline and their PCA
    # offsets differ only by enrollment noise. A single robust offset plus a
    # 20-degree rigid search preserves the contour decision while avoiding
    # thousands of duplicate remaps per frame.
    offsets = [
        float(np.median(expected_pca_offsets_deg))
        if expected_pca_offsets_deg
        else 0.0
    ]
    best = 0.0
    for offset in offsets:
        base = pca_angle - float(offset)
        for delta in range(-40, 41, 20):
            map_x, map_y, _ = _canonical_maps_from_points(
                xs,
                ys,
                base + float(delta),
                CANVAS_SIZE,
            )
            warped_forward = cv2.remap(
                mask,
                map_x,
                map_y,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
            ) > 127
            # The canonical grid is centred on (canvas-1)/2, so adding 180°
            # produces the exact two-axis flip of the forward remap. Evaluate
            # both directed silhouettes while paying for only one remap.
            for warped in (warped_forward, warped_forward[::-1, ::-1]):
                union = int(np.count_nonzero(warped | expected))
                if union:
                    best = max(
                        best,
                        float(np.count_nonzero(warped & expected) / union),
                    )
    return best


def _layout_contour_integrity(
    masks: list[np.ndarray],
    source_edge_support: np.ndarray,
    expected_shape_mask: np.ndarray,
    expected_pca_offsets_deg: list[float],
) -> dict[str, float]:
    """Score a layout against original RGB-D edges and the taught silhouette.

    The lower quartile intentionally exposes layouts with several invented
    cells.  A mean allowed eight good-looking cells to hide two straight cuts
    through complete parts in a false 5+5 proposal.
    """
    if not masks:
        return {
            "source_edge_q10": 0.0,
            "source_edge_q25": 0.0,
            "recipe_shape_q10": 0.0,
            "recipe_shape_q25": 0.0,
            "combined": 0.0,
        }
    edge_scores: list[float] = []
    shape_scores: list[float] = []
    kernel = np.ones((3, 3), np.uint8)
    for mask in masks:
        boundary = (mask > 0) & (cv2.erode(mask, kernel) == 0)
        boundary_count = int(np.count_nonzero(boundary))
        edge_scores.append(
            float(
                np.count_nonzero(boundary & source_edge_support)
                / max(boundary_count, 1)
            )
        )
        shape_scores.append(
            _canonical_silhouette_iou(
                mask, expected_shape_mask, expected_pca_offsets_deg
            )
        )
    source_q10 = float(np.quantile(edge_scores, 0.10))
    source_q25 = float(np.quantile(edge_scores, 0.25))
    shape_q10 = float(np.quantile(shape_scores, 0.10))
    shape_q25 = float(np.quantile(shape_scores, 0.25))
    lower_tail = 0.65 * source_q10 + 0.35 * shape_q10
    broad_support = 0.65 * source_q25 + 0.35 * shape_q25
    return {
        "source_edge_q10": source_q10,
        "source_edge_q25": source_q25,
        "recipe_shape_q10": shape_q10,
        "recipe_shape_q25": shape_q25,
        # One invented cell in a nine-part hypothesis is already a counting
        # error. Weight the weakest tenth as strongly as the broader lower
        # quartile so the other eight plausible cells cannot hide it.
        "combined": float(0.55 * lower_tail + 0.45 * broad_support),
    }


def _partial_layout_process_worker(
    payload: tuple[Any, ...],
) -> tuple[
    int,
    tuple[int, int],
    list[np.ndarray],
    list[dict[str, Any]],
    float,
    dict[str, float] | None,
]:
    """Evaluate one unchanged dense-layout hypothesis in a CPU process."""
    cv2.setNumThreads(1)
    (
        candidate_count,
        layout,
        foreground,
        depth_mm,
        roi_mask,
        appearance_support,
        expected_area_depth_samples,
        expected_pca_ratio,
        source_edge_support,
        expected_shape_mask,
        expected_pca_offsets_deg,
    ) = payload
    grid_masks = _initialized_stack_grid_masks(foreground, layout)
    if len(grid_masks) != candidate_count:
        return candidate_count, layout, [], [], float("inf"), None
    grid_top_masks, grid_top_diagnostics = _refine_top_stack_masks(
        grid_masks,
        depth_mm,
        roi_mask,
        appearance_support,
        expected_area_depth_samples,
        invalid_depth_recovery_px=60.0,
    )
    quality = _top_stack_proposal_quality(
        grid_top_masks,
        depth_mm,
        float(expected_pca_ratio),
        expected_area_depth_samples,
    )
    contour_integrity = (
        _layout_contour_integrity(
            grid_top_masks,
            source_edge_support,
            expected_shape_mask,
            list(expected_pca_offsets_deg),
        )
        if source_edge_support is not None and expected_shape_mask is not None
        else None
    )
    return (
        candidate_count,
        layout,
        grid_top_masks,
        grid_top_diagnostics,
        quality,
        contour_integrity,
    )


def _fit_taught_outlines_to_source_edges(
    masks: list[np.ndarray],
    color: np.ndarray,
    depth_mm: np.ndarray,
    outline_templates: list[np.ndarray],
    row_counts: tuple[int, ...],
    expected_area_depth_samples: list[tuple[float, float]],
    *,
    preserve_overlaps: bool = False,
    anchor_each_mask: bool = False,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Fit taught rigid outlines to independent source RGB-D edges.

    Dense grid cells are location proposals, not physical contours. In a
    specular D2C hole they can be rectangular or extend into an exposed lower
    rim. The taught per-side masks provide the rigid part outline; only a
    bounded translation, scale and axial rotation are fitted against Canny and
    depth discontinuities from the original frame.
    """
    templates = [
        np.uint8(np.asarray(mask) > 0) * 255
        for mask in outline_templates
        if np.asarray(mask).shape == (CANVAS_SIZE, CANVAS_SIZE)
        and np.count_nonzero(mask) >= 100
    ]
    if not masks or not templates or sum(row_counts) != len(masks):
        return masks, []

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    support = cv2.Canny(gray, 35, 90) > 0
    depth = depth_mm.astype(np.float32)
    valid = depth_mm > 0
    depth_edge = np.zeros(depth_mm.shape, bool)
    depth_edge[:, 1:] |= (
        valid[:, 1:]
        & valid[:, :-1]
        & (np.abs(depth[:, 1:] - depth[:, :-1]) >= 2.0)
    )
    depth_edge[1:, :] |= (
        valid[1:, :]
        & valid[:-1, :]
        & (np.abs(depth[1:, :] - depth[:-1, :]) >= 2.0)
    )
    support = cv2.dilate(
        np.uint8(support | depth_edge) * 255,
        np.ones((3, 3), np.uint8),
    )

    mask_centers: list[tuple[float, float]] = []
    mask_angles: list[float] = []
    for mask in masks:
        xs, ys = _nonzero_xy(mask)
        if len(xs) < 20:
            return masks, []
        mask_centers.append((float(np.mean(xs)), float(np.mean(ys))))
        try:
            angle, _ = mask_pca_angle(mask)
        except ValueError:
            angle = 90.0
        mask_angles.append(angle)

    if anchor_each_mask:
        # Random production layouts do not necessarily form rows.  In that
        # case each RGB-D component is only a local position/angle proposal;
        # never pull its taught outline toward an invented shared row centre.
        robust_centers_y = [center[1] for center in mask_centers]
    else:
        robust_centers_y = []
        start = 0
        for count in row_counts:
            row_y = [mask_centers[index][1] for index in range(start, start + count)]
            robust_centers_y.extend([float(np.median(row_y))] * count)
            start += count

    template_records: list[tuple[np.ndarray, float, float]] = []
    for template in templates:
        try:
            template_angle, _ = mask_pca_angle(template)
        except ValueError:
            continue
        template_records.append(
            (template, template_angle, float(np.count_nonzero(template)))
        )
    if not template_records:
        return masks, []

    fitted: list[np.ndarray] = []
    fitted_centers: list[tuple[float, float]] = []
    diagnostics: list[dict[str, Any]] = []
    for index, (mask, center, row_center_y, mask_angle) in enumerate(
        zip(masks, mask_centers, robust_centers_y, mask_angles)
    ):
        values = depth_mm[(mask > 0) & (depth_mm > 0)]
        local_depth = float(np.median(values)) if values.size else 0.0
        target_areas = [
            float(area) * (float(source_depth) / local_depth) ** 2
            for area, source_depth in expected_area_depth_samples
            if area > 0 and source_depth > 0 and local_depth > 0
        ]
        target_area = (
            float(np.median(target_areas))
            if target_areas
            else float(np.count_nonzero(mask))
        )
        best_score = -1.0
        best_objective = -1.0
        best_mask: np.ndarray | None = None
        best_center = (center[0], row_center_y)
        best_template_index = -1
        best_rotation_deg: float | None = None
        input_area = int(np.count_nonzero(mask))
        for template_index, (template, template_angle, template_area) in enumerate(
            template_records
        ):
            base_scale = math.sqrt(max(target_area, 1.0) / max(template_area, 1.0))
            axial_delta = (mask_angle - template_angle + 90.0) % 180.0 - 90.0
            # Depth already supplies the metric scale. A +10% image-scale
            # option (+21% area) was repeatedly attracted to the exposed
            # outline of the lower stack, yielding a complete but physically
            # oversized contour. Keep only the calibration tolerance needed
            # for D2C resampling and recipe variation.
            scale_factors = (
                (0.94, 1.00, 1.04)
                if anchor_each_mask
                else (0.92, 0.98, 1.04)
            )
            angle_offsets = (
                (-12.0, -6.0, 0.0, 6.0, 12.0)
                if anchor_each_mask
                else (-8.0, -4.0, 0.0, 4.0, 8.0)
            )
            # PCA supplies only an unoriented axis.  The taught silhouette may
            # have a real head and tail, so both 180-degree directions must
            # compete on the original RGB-D boundary.  This is local evidence
            # and remains independent of layout, count, part area and position.
            directional_angle_offsets = tuple(angle_offsets) + tuple(
                value + 180.0 for value in angle_offsets
            )
            for scale_factor in scale_factors:
                scale = float(base_scale * scale_factor)
                resized = cv2.resize(
                    template,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_NEAREST,
                )
                for angle_offset in directional_angle_offsets:
                    height, width = resized.shape
                    matrix = cv2.getRotationMatrix2D(
                        (width * 0.5, height * 0.5),
                        axial_delta + angle_offset,
                        1.0,
                    )
                    rotated = cv2.warpAffine(
                        resized,
                        matrix,
                        (width, height),
                        flags=cv2.INTER_NEAREST,
                    )
                    contours, _ = cv2.findContours(
                        rotated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    if not contours:
                        continue
                    x, y, fitted_width, fitted_height = cv2.boundingRect(
                        max(contours, key=cv2.contourArea)
                    )
                    candidate = rotated[y : y + fitted_height, x : x + fitted_width]
                    candidate_edge = cv2.morphologyEx(
                        candidate,
                        cv2.MORPH_GRADIENT,
                        np.ones((3, 3), np.uint8),
                    )
                    independent_shift = (
                        float(np.clip(max(fitted_width, fitted_height) * 0.22, 14.0, 36.0))
                        if anchor_each_mask
                        else 14.0
                    )
                    independent_shift_y = (
                        float(np.clip(max(fitted_width, fitted_height) * 0.18, 10.0, 30.0))
                        if anchor_each_mask
                        else 10.0
                    )
                    search_x0 = max(
                        0,
                        int(round(center[0] - fitted_width * 0.5 - independent_shift)),
                    )
                    search_y0 = max(
                        0,
                        int(round(row_center_y - fitted_height * 0.5 - independent_shift_y)),
                    )
                    search_x1 = min(
                        color.shape[1],
                        int(round(center[0] - fitted_width * 0.5 + independent_shift))
                        + fitted_width,
                    )
                    search_y1 = min(
                        color.shape[0],
                        int(round(row_center_y - fitted_height * 0.5 + independent_shift_y))
                        + fitted_height,
                    )
                    search = support[search_y0:search_y1, search_x0:search_x1]
                    if (
                        search.shape[0] < fitted_height
                        or search.shape[1] < fitted_width
                    ):
                        continue
                    score_map = cv2.matchTemplate(
                        search, candidate_edge, cv2.TM_CCORR_NORMED
                    )
                    _, score, _, location = cv2.minMaxLoc(score_map)
                    left = search_x0 + int(location[0])
                    top = search_y0 + int(location[1])
                    candidate_center = (
                        left + fitted_width * 0.5,
                        top + fitted_height * 0.5,
                    )
                    # Exposed lower-layer rims can have stronger RGB-D edges
                    # than the requested top part.  Keep the fit anchored to
                    # the robust row/column proposal so a locally strong rim
                    # cannot pull the complete taught outline onto a neighbour.
                    center_offset_x = abs(candidate_center[0] - center[0])
                    center_offset_y = abs(candidate_center[1] - row_center_y)
                    if anchor_each_mask:
                        # Arbitrary layouts have no privileged row direction.
                        # Penalise bounded displacement isotropically; the
                        # local core-coverage gate below prevents a strong
                        # neighbouring edge from stealing the fit.
                        objective = float(score) - 0.0025 * math.hypot(
                            center_offset_x, center_offset_y
                        )
                    else:
                        objective = (
                            float(score)
                            - 0.0015 * center_offset_x
                            - 0.0040 * center_offset_y
                        )
                    input_coverage = float(
                        np.count_nonzero(
                            (candidate > 0)
                            & (
                                mask[
                                    top : top + fitted_height,
                                    left : left + fitted_width,
                                ]
                                > 0
                            )
                        )
                        / max(input_area, 1)
                    )
                    # A source edge alone is ambiguous in a tight pile: it may
                    # belong to a neighbour or an exposed lower layer.  A full
                    # taught outline must also explain most of the RGB-D core
                    # that proposed this particular instance.  This evidence
                    # is local and makes no assumption about rows or count.
                    objective += 0.18 * input_coverage
                    # Independent production fits must continue to explain the
                    # source-derived instance core.  A candidate that follows
                    # a neighbouring pad or a bin-wall edge can have an
                    # excellent perimeter score while covering only a sliver
                    # of its own core.  Requiring 84% is deliberately based on
                    # local pixel ownership, not recipe area, scene count,
                    # rows, columns, or an absolute image location.
                    minimum_input_coverage = 0.84 if anchor_each_mask else 0.50
                    if (
                        input_coverage < minimum_input_coverage
                        or objective <= best_objective
                    ):
                        continue
                    best_score = float(score)
                    best_objective = objective
                    proposal = np.zeros_like(mask)
                    proposal[
                        top : top + fitted_height,
                        left : left + fitted_width,
                    ] = candidate
                    best_mask = proposal
                    best_center = candidate_center
                    best_template_index = template_index
                    best_rotation_deg = float(
                        wrap_360(axial_delta + angle_offset)
                    )
        # The generic helper may also be exercised on low-texture synthetic or
        # matte parts where only a fraction of the perimeter has an RGB-D edge.
        # Production reporting applies the stricter independent source-support
        # gate below in detect_parts; this threshold only decides whether the
        # bounded rigid fit is returned for diagnostic validation.
        minimum_fit_score = 0.10 if anchor_each_mask else 0.30
        applied = bool(best_mask is not None and best_score >= minimum_fit_score)
        selected = best_mask if applied and best_mask is not None else mask
        selected_edge = cv2.morphologyEx(
            selected,
            cv2.MORPH_GRADIENT,
            np.ones((3, 3), np.uint8),
        ) > 0
        selected_edge_pixels = int(np.count_nonzero(selected_edge))
        source_edge_support_ratio = (
            float(np.count_nonzero(selected_edge & (support > 0)))
            / float(selected_edge_pixels)
            if selected_edge_pixels > 0
            else 0.0
        )
        fitted.append(selected)
        fitted_centers.append(best_center if applied else center)
        diagnostics.append(
            {
                "index": index,
                "applied": applied,
                "source_edge_fit_score": round(max(best_score, 0.0), 6),
                "fit_objective": round(max(best_objective, 0.0), 6),
                "center_offset_x_px": round(abs(best_center[0] - center[0]), 3),
                "row_center_offset_y_px": round(
                    abs(best_center[1] - row_center_y), 3
                ),
                "template_index": best_template_index if applied else None,
                "fitted_rotation_deg": (
                    round(best_rotation_deg, 6)
                    if applied and best_rotation_deg is not None
                    else None
                ),
                "target_area_px": int(round(target_area)),
                "input_area_px": int(np.count_nonzero(mask)),
                "selected_area_px": int(np.count_nonzero(selected)),
                "source_edge_support_ratio": round(
                    source_edge_support_ratio, 6
                ),
                "target_area_ratio": round(
                    float(np.count_nonzero(selected)) / max(target_area, 1.0), 6
                ),
                "input_coverage_ratio": round(
                    float(
                        np.count_nonzero((selected > 0) & (mask > 0))
                        / max(int(np.count_nonzero(mask)), 1)
                    ),
                    6,
                ),
            }
        )

    if preserve_overlaps:
        # Adjacent top stacks may overlap in the camera projection.  Their
        # complete physical outlines are therefore allowed to overlap; forcing
        # exclusive pixel ownership would turn both correct outlines into the
        # same partial slivers the user is trying to eliminate.  Recognition
        # still uses the conservative, mutually exclusive RGB-D cores.
        for index, proposal in enumerate(fitted):
            diagnostics[index].update(
                {
                    "owned_area_px": int(np.count_nonzero(proposal)),
                    "ownership_retained_ratio": 1.0,
                    "owned_source_edge_support_ratio": diagnostics[index][
                        "source_edge_support_ratio"
                    ],
                    "complete_outline_preserved": True,
                    "overlap_preserved_for_reporting": True,
                }
            )
        return fitted, diagnostics

    # Fitted rigid outlines may touch by one or two pixels. Preserve exactly
    # one owner per pixel, chosen by the nearest fitted centre.
    ownership = np.full(depth_mm.shape, -1, np.int16)
    nearest = np.full(depth_mm.shape, np.inf, np.float32)
    grid_y, grid_x = np.indices(depth_mm.shape, np.float32)
    for index, (mask, center) in enumerate(zip(fitted, fitted_centers)):
        distance = np.square(grid_x - center[0]) + np.square(grid_y - center[1])
        update = (mask > 0) & (distance < nearest)
        nearest[update] = distance[update]
        ownership[update] = index
    owned_masks = [
        np.uint8(ownership == index) * 255 for index in range(len(fitted))
    ]
    for index, (proposal, owned) in enumerate(zip(fitted, owned_masks)):
        proposal_area = int(np.count_nonzero(proposal))
        owned_area = int(np.count_nonzero(owned))
        retained_ratio = float(owned_area / max(proposal_area, 1))
        owned_edge = cv2.morphologyEx(
            owned,
            cv2.MORPH_GRADIENT,
            np.ones((3, 3), np.uint8),
        ) > 0
        owned_edge_pixels = int(np.count_nonzero(owned_edge))
        owned_support = (
            float(np.count_nonzero(owned_edge & (support > 0)))
            / float(owned_edge_pixels)
            if owned_edge_pixels > 0
            else 0.0
        )
        diagnostics[index].update(
            {
                "owned_area_px": owned_area,
                "ownership_retained_ratio": round(retained_ratio, 6),
                "owned_source_edge_support_ratio": round(owned_support, 6),
                "complete_outline_preserved": bool(retained_ratio >= 0.82),
            }
        )
    return owned_masks, diagnostics


def segment_instances(
    color: np.ndarray,
    depth_mm: np.ndarray,
    roi_mask: np.ndarray,
    *,
    background_depth: np.ndarray | None = None,
    min_height_mm: float = 4.0,
    max_height_mm: float = 250.0,
    expected_area_px: float | None = None,
    expected_pca_ratio: float | None = None,
    expected_lab_ab: list[tuple[float, float, float]] | None = None,
    appearance_dense_fill: bool = False,
    top_surface_only: bool = False,
    expected_area_depth_samples: list[tuple[float, float]] | None = None,
    suppress_boundary_drift: bool = False,
    boundary_drift_lab_tolerance: float = 72.0,
    recover_partial_dense: bool = False,
    expected_shape_mask: np.ndarray | None = None,
    expected_outline_masks: list[np.ndarray] | None = None,
    expected_pca_offsets_deg: list[float] | None = None,
    initial_instance_masks: list[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    _segment_started = time.perf_counter()
    if roi_mask.shape != depth_mm.shape:
        raise ValueError("工作区 ROI 与深度图尺寸不一致")
    valid = (depth_mm > 0) & (roi_mask > 0)
    mode = "adaptive_percentile"
    if background_depth is not None:
        if background_depth.shape != depth_mm.shape:
            raise ValueError("背景深度与当前深度尺寸不一致")
        background_valid = background_depth > 0
        delta = background_depth.astype(np.float32) - depth_mm.astype(np.float32)
        foreground = valid & background_valid & (delta >= min_height_mm) & (delta <= max_height_mm)
        mode = "recorded_background"
        background_level = float(np.median(background_depth[(roi_mask > 0) & background_valid]))
    else:
        values = depth_mm[valid]
        if values.size < 1000:
            raise ValueError("工作区有效深度不足，无法分割零件")
        background_level = float(np.percentile(values, 88))
        foreground = valid & (depth_mm.astype(np.float32) <= background_level - min_height_mm)
    color_prefilter_pixels = 0
    appearance_support: np.ndarray | None = None
    full_lab_distance: np.ndarray | None = None
    boundary_drift_candidate_pixels = 0
    boundary_drift_largest_component_px = 0
    boundary_drift_removed_pixels = 0
    boundary_drift_component_count = 0
    boundary_drift_filter_applied = False
    if expected_lab_ab:
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma_distances = [
            np.sqrt(np.square(lab[:, :, 1] - a) + np.square(lab[:, :, 2] - b))
            for _, a, b in expected_lab_ab
        ]
        compatible = np.min(np.stack(chroma_distances), axis=0) <= 32.0
        compatible = cv2.morphologyEx(
            compatible.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        compatible = cv2.dilate(compatible, np.ones((3, 3), np.uint8)) > 0
        color_prefilter_pixels = int(np.count_nonzero(foreground & ~compatible))
        foreground &= compatible
        appearance_distances = [
            np.sqrt(
                np.square(lab[:, :, 0] - l)
                + np.square(lab[:, :, 1] - a)
                + np.square(lab[:, :, 2] - b)
            )
            for l, a, b in expected_lab_ab
        ]
        # Keep RGB support on D2C-invalid pixels as well.  Specular metal can
        # lose a complete depth stripe even though its colour silhouette is
        # still clear; the support remains constrained to the calibrated ROI.
        full_lab_distance = np.min(np.stack(appearance_distances), axis=0)
        appearance_support = (full_lab_distance <= 48.0) & (
            (roi_mask > 0)
            if appearance_dense_fill or top_surface_only
            else valid
        )
        # A saved empty-bin depth frame is very accurate while the bin remains
        # fixed, but a small bin displacement can make its near wall look like
        # a large foreground object.  In a dense scene that false wall joins
        # real parts and biases the instance-count/grid split for every part.
        #
        # Do not globally tighten the colour mask: dark or rusty valid parts
        # can legitimately be far from the median enrolled colour.  Instead,
        # consider only large, coherent appearance outliers close to the ROI
        # boundary, and apply the removal only when one such component is at
        # least 70% of a taught part and the combined evidence exceeds one
        # taught part.  Thus ordinary sample variation and historical scenes
        # take the byte-for-byte original path.
        if suppress_boundary_drift and background_depth is not None and expected_area_px:
            incompatible = np.uint8(
                foreground & (full_lab_distance > float(boundary_drift_lab_tolerance))
            ) * 255
            roi_distance = cv2.distanceTransform(
                np.uint8(roi_mask > 0), cv2.DIST_L2, 3
            )
            component_total, component_labels, component_stats, _ = (
                cv2.connectedComponentsWithStats(incompatible, 8)
            )
            boundary_band_px = float(
                np.clip(
                    1.10 * math.sqrt(max(expected_area_px, 1.0)),
                    30.0,
                    120.0,
                )
            )
            minimum_component_px = int(max(50.0, expected_area_px * 0.008))
            removable = np.zeros(foreground.shape, bool)
            removable_areas: list[int] = []
            for component_label in range(1, component_total):
                component_area = int(
                    component_stats[component_label, cv2.CC_STAT_AREA]
                )
                if component_area < minimum_component_px:
                    continue
                component = component_labels == component_label
                if float(np.min(roi_distance[component])) > boundary_band_px:
                    continue
                removable |= component
                removable_areas.append(component_area)
            boundary_drift_candidate_pixels = int(sum(removable_areas))
            boundary_drift_largest_component_px = max(removable_areas, default=0)
            boundary_drift_component_count = len(removable_areas)
            boundary_drift_filter_applied = bool(
                boundary_drift_candidate_pixels >= expected_area_px
                and boundary_drift_largest_component_px >= expected_area_px * 0.70
            )
            if boundary_drift_filter_applied:
                # The boundary component is the activation evidence.  Once a
                # displaced wall is proven, remove every full-Lab outlier in
                # this foreground; otherwise disconnected pieces of the same
                # wall/floor drift still inflate the area-based part count.
                foreground &= incompatible == 0
                boundary_drift_removed_pixels = int(np.count_nonzero(incompatible))
    foreground = foreground.astype(np.uint8) * 255
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    foreground[roi_mask == 0] = 0
    # Shiny metal and dark friction material often contain valid but locally
    # unstable depth, leaving a Swiss-cheese foreground even with a correct
    # empty-bin frame.  Grow only a narrow halo into pixels whose full Lab
    # appearance matches an enrolled face.  This fills object interiors and
    # edge dropouts without turning the colour model into a global segmenter.
    appearance_fill_pixels = 0
    appearance_fill_kernel = None
    if appearance_dense_fill and appearance_support is not None and expected_area_px:
        appearance_fill_kernel = int(
            np.clip(round(math.sqrt(max(expected_area_px, 100.0)) * 0.15), 7, 15)
        )
        appearance_fill_kernel += 1 - appearance_fill_kernel % 2
        original_foreground = foreground > 0
        component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
            foreground, 8
        )
        dense_seed = np.zeros_like(original_foreground)
        for component_label in range(1, component_count):
            if component_stats[component_label, cv2.CC_STAT_AREA] > expected_area_px * 1.55:
                dense_seed |= component_labels == component_label
        halo = cv2.dilate(
            dense_seed.astype(np.uint8) * 255,
            np.ones((appearance_fill_kernel, appearance_fill_kernel), np.uint8),
        ) > 0
        augmented = dense_seed | (appearance_support & halo)
        close_kernel = min(17, appearance_fill_kernel + 2)
        close_kernel += 1 - close_kernel % 2
        augmented = cv2.morphologyEx(
            augmented.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            np.ones((close_kernel, close_kernel), np.uint8),
        )
        foreground = np.where(
            (original_foreground & ~dense_seed) | (augmented > 0), 255, 0
        ).astype(np.uint8)
        foreground[roi_mask == 0] = 0
        appearance_fill_pixels = int(
            np.count_nonzero((foreground > 0) & ~original_foreground)
        )
    seeded_instance_reconciliation = bool(initial_instance_masks is not None)
    fast_layout_free = bool(
        (
            os.environ.get("PART_POSE_LAYOUT_FREE_FAST", "0") == "1"
            or seeded_instance_reconciliation
        )
        and recover_partial_dense
        and expected_shape_mask is not None
        and expected_outline_masks
        and appearance_support is not None
    )
    candidates = (
        [
            np.ascontiguousarray(mask, dtype=np.uint8)
            for mask in initial_instance_masks
        ]
        if initial_instance_masks is not None
        else _component_masks(
            foreground,
            color,
            expected_area_px,
            # The direct taught-outline fusion stage performs its own RGB-D edge
            # fit. GrabCut-refining temporary connected-component seeds is both
            # redundant and substantially slower.
            refine_color=not fast_layout_free,
        )
    )
    min_area = max(250.0, (expected_area_px or 1000.0) * 0.25)
    max_area = (expected_area_px or depth_mm.size * 0.25) * 2.6
    def filter_candidates(items: list[np.ndarray]) -> list[np.ndarray]:
        accepted: list[np.ndarray] = []
        for candidate in items:
            area = int(np.count_nonzero(candidate))
            if not min_area <= area <= max_area:
                continue
            contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # One detection must represent one connected physical region.  A
            # multi-contour proposal is usually a K-means label shared by a
            # part, another part, or the tray wall; never forward it to pose
            # matching where only its largest contour would be drawn.
            if len(contours) != 1:
                continue
            contour = contours[0]
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area / max(hull_area, 1.0)
            if solidity < 0.35:
                continue
            accepted.append(candidate)
        return accepted

    filtered = filter_candidates(candidates)
    if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
        print(f"[segment-timing] initial_candidates_ms={(time.perf_counter()-_segment_started)*1000.0:.1f}", flush=True)
    proposal_method = "components"
    estimated_count = None
    area_estimated_count = None
    count_selection_quality = None
    dense_major_angle = None
    dense_major_angle_inliers = None
    component_quality = None
    dense_quality = None
    grid_quality = None
    if expected_area_px and expected_pca_ratio and expected_pca_ratio >= 3.0:
        def proposal_quality(items: list[np.ndarray]) -> float:
            if not items:
                return float("inf")
            areas: list[float] = []
            ratios: list[float] = []
            for item in items:
                try:
                    _, ratio = mask_pca_angle(item)
                except ValueError:
                    continue
                areas.append(float(np.count_nonzero(item)))
                ratios.append(ratio)
            if not areas:
                return float("inf")
            area_error = float(
                np.median(np.abs(np.log(np.maximum(areas, 1.0) / expected_area_px)))
            )
            aspect_error = float(
                np.median(
                    np.abs(
                        np.log(
                            np.sqrt(np.maximum(ratios, 1e-3))
                            / math.sqrt(expected_pca_ratio)
                        )
                    )
                )
            )
            return area_error + 0.7 * aspect_error

        component_quality = proposal_quality(filtered)
        length_ratio = math.sqrt(expected_pca_ratio)
        # The recipe-colour prefilter has already removed most wall bridges, so
        # its foreground area is a direct object-count cue.  Unfiltered depth
        # masks retain the conservative bridge-inflation compensation.
        inflation = (
            1.0
            if expected_lab_ab
            else float(np.clip(1.20 - 0.05 * (length_ratio - 1.0), 1.08, 1.20))
        )
        estimated_count = int(round(np.count_nonzero(foreground) / max(expected_area_px * inflation, 1)))
        estimated_count = int(np.clip(estimated_count, 1, 60))
        area_estimated_count = estimated_count
        component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
        largest_ratio = (
            float(np.max(component_stats[1:, cv2.CC_STAT_AREA])) / max(np.count_nonzero(foreground), 1)
            if component_count > 1
            else 0.0
        )
        if top_surface_only:
            # Keep the layout-free component/watershed result whenever it is
            # already within one instance of the area estimate. Exposed lower
            # layers routinely add about one taught footprint without adding a
            # new top part; forcing K-means in that case invented an extra
            # contour in scattered random layouts. A deficit of two or more,
            # or independently poor shape, is real evidence that a connected
            # mass still needs a denser split.
            needs_dense_split = (
                len(filtered) + 1 < estimated_count
                or component_quality > 0.55
            )
        else:
            needs_dense_split = (
                len(filtered) < estimated_count or component_quality > 0.55
            )
        if (
            not fast_layout_free
            and estimated_count >= 3
            and needs_dense_split
            and largest_ratio >= 0.65
        ):
            angle_records: list[tuple[float, float]] = []
            for mask in filtered:
                try:
                    angle, ratio = mask_pca_angle(mask)
                except ValueError:
                    continue
                if ratio >= 1.2:
                    angle_records.append((angle, min(ratio, 12.0)))
            if angle_records:
                major_angle, dense_major_angle_inliers = _robust_axial_angle(angle_records)
                dense_major_angle = major_angle
                if expected_lab_ab:
                    # After recipe-colour cleanup, foreground area is the more
                    # reliable count signal; unconstrained k-means quality can
                    # otherwise merge a real 7+7 layout into 6+7 cells.
                    count_selection_quality = 0.0
                else:
                    estimated_count, count_selection_quality = _select_anisotropic_count(
                        foreground,
                        expected_area_px,
                        expected_pca_ratio,
                        major_angle,
                        estimated_count,
                    )
                dense = _anisotropic_kmeans_masks(
                    foreground,
                    color,
                    expected_area_px,
                    expected_pca_ratio,
                    major_angle,
                    estimated_count,
                    refine_color=False,
                )
                dense_filtered = filter_candidates(dense)
                dense_quality = proposal_quality(dense_filtered)
                grid = _structured_grid_masks(
                    foreground,
                    color,
                    expected_area_px,
                    expected_pca_ratio,
                    major_angle,
                    estimated_count,
                    appearance_support,
                    refine_color=False,
                )
                grid_filtered = filter_candidates(grid)
                grid_quality = proposal_quality(grid_filtered)
                dense_options = [
                    ("anisotropic_kmeans", dense, dense_filtered, dense_quality),
                    ("structured_grid", grid, grid_filtered, grid_quality),
                ]
                kmeans_option, grid_option = dense_options
                kmeans_count_error = abs(len(kmeans_option[2]) - estimated_count)
                grid_count_error = abs(len(grid_option[2]) - estimated_count)
                # K-means preserves natural object edges better when both
                # proposals return the same count and have effectively equal
                # quality.  The grid fallback is intended for a material
                # quality improvement, not sub-percent numerical jitter.
                if (
                    kmeans_count_error == grid_count_error
                    and kmeans_option[3] <= grid_option[3] * 1.03
                ):
                    dense_method, dense, dense_filtered, dense_quality = kmeans_option
                else:
                    dense_method, dense, dense_filtered, dense_quality = min(
                        dense_options,
                        key=lambda option: (
                            abs(len(option[2]) - estimated_count),
                            option[3],
                        ),
                    )
                count_error = abs(len(filtered) - estimated_count)
                dense_count_error = abs(len(dense_filtered) - estimated_count)
                use_dense = dense_count_error < count_error or (
                    dense_count_error == count_error
                    and len(dense_filtered) >= len(filtered)
                    and dense_quality < component_quality * 0.85
                )
                if use_dense:
                    proposal_method = dense_method
                    if dense_method == "anisotropic_kmeans":
                        candidates = _anisotropic_kmeans_masks(
                            foreground,
                            color,
                            expected_area_px,
                            expected_pca_ratio,
                            major_angle,
                            estimated_count,
                            refine_color=True,
                        )
                    else:
                        candidates = _structured_grid_masks(
                            foreground,
                            color,
                            expected_area_px,
                            expected_pca_ratio,
                            major_angle,
                            estimated_count,
                            appearance_support,
                            refine_color=True,
                        )
                    filtered = filter_candidates(candidates)
    candidate_count_before_fragment_merge = len(filtered)
    if seeded_instance_reconciliation:
        fragment_merges = []
    else:
        filtered, fragment_merges = _merge_fragmented_instances(
            filtered,
            color,
            depth_mm,
            expected_area_px,
            expected_pca_ratio,
        )
    if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
        print(f"[segment-timing] fragment_merge_ms={(time.perf_counter()-_segment_started)*1000.0:.1f}", flush=True)
    top_surface_diagnostics: list[dict[str, Any]] = []
    tight_stack_largest_component_ratio = None
    tight_stack_base_quality = None
    tight_stack_grid_quality = None
    tight_stack_base_shape_quality = None
    tight_stack_grid_shape_quality = None
    tight_stack_base_contour_integrity: dict[str, float] | None = None
    tight_stack_grid_contour_integrity: dict[str, float] | None = None
    tight_stack_layout_trials: list[dict[str, Any]] = []
    partial_dense_small_candidate_count = 0
    partial_dense_recovery_applied = False
    partial_dense_selected_layout: tuple[int, int] | None = None
    partial_dense_rgb_hole_recovery_active = False
    partial_dense_outline_fit_diagnostics: list[dict[str, Any]] = []
    layout_free_hypotheses: list[dict[str, Any]] = []
    layout_free_fusion_applied = False
    layout_free_count_before_fusion = len(filtered)
    layout_free_core_assignments: list[int | None] = []
    layout_free_core_centers: list[list[float]] = []
    layout_free_core_hypothesis_coverage: list[list[float]] = []
    layout_free_hypothesis_overlap_matrix: list[list[float]] = []
    layout_free_hypothesis_hull_overlap_matrix: list[list[float]] = []
    layout_free_hypothesis_obb_overlap_matrix: list[list[float]] = []
    layout_free_fallback_core_diagnostics: list[dict[str, Any]] = []
    layout_free_recognition_masks: list[np.ndarray] = []
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        foreground, 8
    )
    foreground_area = max(int(np.count_nonzero(foreground)), 1)
    foreground_largest_component_ratio = (
        float(np.max(component_stats[1:, cv2.CC_STAT_AREA])) / foreground_area
        if component_count > 1
        else 0.0
    )
    if expected_area_px:
        partial_dense_small_candidate_count = sum(
            int(np.count_nonzero(mask)) < expected_area_px * 0.60
            for mask in filtered
        )
    partial_dense_recovery_active = bool(
        recover_partial_dense
        and not seeded_instance_reconciliation
        and appearance_support is not None
        and expected_area_depth_samples
        and expected_area_px
        and len(filtered) >= 8
        and foreground_largest_component_ratio >= 0.80
        and (
            partial_dense_small_candidate_count >= 3
            # A fully area-sized gap/lower-rim fragment can create an extra
            # instance without producing three small cells. In a highly
            # connected dense scene, still compare the adjacent lower-count
            # two-row explanation; the quality score must prove that removing
            # one candidate restores complete taught shapes.
            or (
                # Full-area false cells were observed only after a very dense
                # two-row proposal reached 15 candidates. Keep established
                # 14-and-below layouts on their original path unless they
                # independently show at least three undersized fragments.
                # This does not force 14: a genuine 15-part layout remains 15
                # whenever its same-count full-shape quality wins.
                len(filtered) >= 15
                and foreground_largest_component_ratio >= 0.90
            )
            # In the legacy elongated RGB-D path, D2C holes can merge several
            # complete top faces into only 10--12 seeds.  The taught outline
            # is independent evidence that this is still a dense multi-part
            # surface, so let neighbouring two-row layouts compete in both
            # count directions instead of silently falling back to K-means.
            or (
                expected_outline_masks
                and 10 <= len(filtered) <= 12
                and foreground_largest_component_ratio >= 0.90
            )
        )
    )
    if (
        (top_surface_only or partial_dense_recovery_active)
        and appearance_support is not None
        and expected_area_depth_samples
        and filtered
    ):
        surface_appearance_support = appearance_support
        if partial_dense_recovery_active and full_lab_distance is not None:
            if expected_outline_masks and (
                len(filtered) >= 16
                or len(filtered) <= 12
                or (
                    len(filtered) == 15
                    and partial_dense_small_candidate_count >= 6
                )
            ):
                partial_dense_rgb_hole_recovery_active = True
                # Matching uses a strict 48-Lab support. When two or more
                # spurious or merged seeds accompany a dense layout, use the enrolled
                # illumination envelope for local RGB recovery, including
                # D2C-invalid pixels. This targeted path is intentionally not
                # applied outside the explicitly outline-taught legacy path.
                surface_appearance_support = (
                    (
                        full_lab_distance
                        <= float(boundary_drift_lab_tolerance)
                    )
                    & (roi_mask > 0)
                )
                # Recover specular D2C holes before laying out the two-row
                # cells. Limit RGB recovery to the component-union bounds and
                # a local band so unrelated same-colour objects cannot enter.
                candidate_union = np.zeros_like(foreground)
                for candidate in filtered:
                    candidate_union |= candidate
                foreground_distance = cv2.distanceTransform(
                    np.uint8(candidate_union == 0), cv2.DIST_L2, 3
                )
                candidate_y, candidate_x = np.nonzero(candidate_union)
                local_bounds = np.zeros_like(foreground, dtype=bool)
                if candidate_x.size:
                    local_bounds[
                        int(candidate_y.min()) : int(candidate_y.max()) + 1,
                        int(candidate_x.min()) : int(candidate_x.max()) + 1,
                    ] = True
                partial_grid_foreground = np.uint8(
                    (candidate_union > 0)
                    | (
                        (compatible > 0)
                        & (roi_mask > 0)
                        & local_bounds
                        & (foreground_distance <= 60.0)
                    )
                ) * 255
            else:
                # Compatibility path for layouts already covered by the
                # historical contour/pose release gate.
                surface_appearance_support = (
                    (
                        full_lab_distance
                        <= max(float(boundary_drift_lab_tolerance), 80.0)
                    )
                    & valid
                )
                partial_grid_foreground = np.zeros_like(foreground)
                for candidate in filtered:
                    partial_grid_foreground |= candidate
        if not partial_dense_recovery_active:
            partial_grid_foreground = np.zeros_like(foreground)
        elif full_lab_distance is None:
            partial_grid_foreground = np.zeros_like(foreground)
            for candidate in filtered:
                partial_grid_foreground |= candidate
        contour_selection_enabled = bool(
            expected_shape_mask is not None
            and expected_pca_offsets_deg
            and np.asarray(expected_shape_mask).shape
            == (CANVAS_SIZE, CANVAS_SIZE)
        )
        source_edge_support = (
            _source_contour_support(color, depth_mm, foreground)
            if contour_selection_enabled
            else None
        )
        source_separator_support = (
            _source_separator_support(color, depth_mm, foreground)
            if contour_selection_enabled
            else None
        )
        use_layout_free_top_stack = bool(
            (top_surface_only or os.environ.get("PART_POSE_LEGACY_LAYOUT_FREE") == "1")
            and expected_shape_mask is not None
            and expected_area_px
            and appearance_support is not None
        )
        direct_layout_free = bool(
            use_layout_free_top_stack
            and (
                seeded_instance_reconciliation
                or os.environ.get("PART_POSE_LAYOUT_FREE_DIRECT") == "1"
            )
        )
        if fast_layout_free and direct_layout_free:
            # Direct taught-outline matching consumes conservative RGB-D cores
            # only as local anchors. Refining those temporary cores before the
            # independent outline search cannot change the final proposal and
            # needlessly repeats depth/appearance morphology.
            base_top_masks = filtered
            base_top_diagnostics = []
        else:
            base_top_masks, base_top_diagnostics = _refine_top_stack_masks(
                filtered,
                depth_mm,
                roi_mask,
                surface_appearance_support,
                expected_area_depth_samples,
                invalid_depth_recovery_px=(
                    18.0 if top_surface_only and len(filtered) >= 8 else 60.0
                ),
            )
        filtered = base_top_masks
        top_surface_diagnostics = base_top_diagnostics
        tight_stack_base_quality = (
            float("inf")
            if fast_layout_free and direct_layout_free
            else _top_stack_proposal_quality(
                filtered,
                depth_mm,
                float(expected_pca_ratio or 1.0),
                expected_area_depth_samples,
            )
        )
        tight_stack_largest_component_ratio = foreground_largest_component_ratio
        if (
            not (fast_layout_free and direct_layout_free)
            and source_edge_support is not None
            and expected_shape_mask is not None
        ):
            tight_stack_base_contour_integrity = _layout_contour_integrity(
                filtered,
                source_edge_support,
                expected_shape_mask,
                list(expected_pca_offsets_deg or []),
            )
        # When neighbouring stacks touch, foreground area includes exposed
        # lower-layer rims.  Treating that area as an exact instance count can
        # therefore turn a real 3+5 layout into a forced 5+5 split: every
        # resulting mask has approximately the requested area, but several
        # grid boundaries cut straight through a physical part.
        #
        # Search two-row compositions by scale-free shape and original RGB-D
        # evidence.  Total foreground area is deliberately absent from both
        # the count range and the winning score: exposed lower layers can add
        # an arbitrary amount of area without adding a visible top part.
        # The taught single-part scale remains a completeness check for each
        # proposed mask; otherwise one large merged mask is mathematically
        # indistinguishable from a larger part of the same outline. It does
        # not yield or privilege any total instance count.
        inferred_count = len(filtered)
        if (
            top_surface_only
            and not use_layout_free_top_stack
            and tight_stack_largest_component_ratio >= 0.65
            and 3 <= inferred_count <= 12
        ):
            best_masks = filtered
            best_diagnostics = top_surface_diagnostics
            best_quality = float(tight_stack_base_quality)
            best_contour_integrity = tight_stack_base_contour_integrity
            best_shape_quality = _top_stack_shape_quality(
                filtered, float(expected_pca_ratio or 1.0)
            )
            tight_stack_base_shape_quality = best_shape_quality
            best_contour_integrity = tight_stack_base_contour_integrity
            base_boundary_evidence = _layout_boundary_evidence(
                filtered, color, depth_mm
            )
            best_score = (
                best_quality
                + 0.035 * inferred_count
                - 0.10 * base_boundary_evidence
                - 1.6
                * float((best_contour_integrity or {}).get("combined", 0.0))
            )
            best_layout: tuple[int, int] | None = None
            # Sparse 3..7-part scenes may need a better row partition, but do
            # not need variable-count recovery: allowing a lower count merged
            # two complete wide parts in real five-part layouts. Dense scenes
            # retain the full area-independent count search.
            minimum_count = 3 if inferred_count >= 8 else inferred_count
            # The coarse pass does not use total scene foreground area as a
            # target count. This top-per-stack path currently covers 3..12;
            # denser complete-surface layouts remain on the legacy path below.
            maximum_count = 12 if inferred_count >= 8 else inferred_count
            coarse_layouts: list[
                tuple[
                    float,
                    int,
                    tuple[int, int],
                    list[np.ndarray],
                    float,
                    float,
                ]
            ] = []
            for candidate_count in range(minimum_count, maximum_count + 1):
                for upper_count in range(1, candidate_count):
                    layout = (upper_count, candidate_count - upper_count)
                    grid_masks = _initialized_stack_grid_masks(foreground, layout)
                    if len(grid_masks) != candidate_count:
                        continue
                    coarse_quality = _top_stack_proposal_quality(
                        grid_masks,
                        depth_mm,
                        float(expected_pca_ratio or 1.0),
                        expected_area_depth_samples,
                    )
                    boundary_evidence = _layout_boundary_evidence(
                        grid_masks, color, depth_mm
                    )
                    separator_coverage = (
                        _layout_separator_coverage(
                            grid_masks, source_separator_support
                        )
                        if source_separator_support is not None
                        else 0.0
                    )
                    coarse_score = (
                        float(coarse_quality)
                        - 0.10 * boundary_evidence
                    )
                    coarse_layouts.append(
                        (
                            coarse_score,
                            candidate_count,
                            layout,
                            grid_masks,
                            boundary_evidence,
                            separator_coverage,
                        )
                    )
            # Top-surface refinement is expensive. Keep the best scale-free
            # hypotheses globally, plus the best observed-count hypotheses as
            # a compatibility guard. No foreground-area count prior is used.
            coarse_layouts.sort(key=lambda item: (item[0], item[2]))
            layouts_by_count: dict[
                int,
                list[
                    tuple[
                        float,
                        int,
                        tuple[int, int],
                        list[np.ndarray],
                        float,
                        float,
                    ]
                ],
            ] = {}
            for item in coarse_layouts:
                candidate_count = item[1]
                bucket = layouts_by_count.setdefault(candidate_count, [])
                if len(bucket) >= 3:
                    continue
                bucket.append(item)
            shortlist = sorted(
                (item for bucket in layouts_by_count.values() for item in bucket),
                key=lambda item: (item[0], item[2]),
            )[:14]
            for item in sorted(
                coarse_layouts, key=lambda item: (-item[4], item[0], item[2])
            )[:8]:
                if item not in shortlist:
                    shortlist.append(item)
            for item in layouts_by_count.get(inferred_count, []):
                if item not in shortlist:
                    shortlist.append(item)
            for (
                coarse_score,
                candidate_count,
                layout,
                grid_masks,
                boundary_evidence,
                separator_coverage,
            ) in shortlist:
                grid_top_masks, grid_top_diagnostics = _refine_top_stack_masks(
                        grid_masks,
                        depth_mm,
                        roi_mask,
                        appearance_support,
                        expected_area_depth_samples,
                        invalid_depth_recovery_px=(
                            18.0
                            if top_surface_only and candidate_count >= 8
                            else 60.0
                        ),
                    )
                quality = _top_stack_proposal_quality(
                        grid_top_masks,
                        depth_mm,
                        float(expected_pca_ratio or 1.0),
                        expected_area_depth_samples,
                    )
                shape_quality = _top_stack_shape_quality(
                    grid_top_masks, float(expected_pca_ratio or 1.0)
                )
                contour_integrity = (
                        _layout_contour_integrity(
                            grid_top_masks,
                            source_edge_support,
                            expected_shape_mask,
                            list(expected_pca_offsets_deg or []),
                        )
                        if source_edge_support is not None
                        and expected_shape_mask is not None
                        else None
                    )
                count_prior_score = (
                        float(quality)
                        + 0.035 * candidate_count
                        - 0.10 * boundary_evidence
                        - 1.6
                        * float((contour_integrity or {}).get("combined", 0.0))
                    )
                tight_stack_layout_trials.append(
                        {
                            "row_counts": list(layout),
                            "coarse_quality": round(
                                float(
                                    coarse_score
                                    + 0.10 * boundary_evidence
                                ),
                                6,
                            ),
                            "boundary_evidence": round(boundary_evidence, 6),
                            "separator_coverage": round(separator_coverage, 6),
                            "source_edge_q25": (
                                round(contour_integrity["source_edge_q25"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "source_edge_q10": (
                                round(contour_integrity["source_edge_q10"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "recipe_shape_q25": (
                                round(contour_integrity["recipe_shape_q25"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "recipe_shape_q10": (
                                round(contour_integrity["recipe_shape_q10"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "contour_integrity": (
                                round(contour_integrity["combined"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "quality": round(float(quality), 6),
                            "shape_quality": round(float(shape_quality), 6),
                            "count_prior_score": round(count_prior_score, 6),
                            "layout_complexity_penalty": round(
                                0.035 * candidate_count, 6
                            ),
                        }
                    )
                if count_prior_score < best_score:
                    best_masks = grid_top_masks
                    best_diagnostics = grid_top_diagnostics
                    best_quality = quality
                    best_shape_quality = shape_quality
                    best_score = count_prior_score
                    best_contour_integrity = contour_integrity
                    best_layout = layout
            if best_layout is not None:
                filtered = best_masks
                top_surface_diagnostics = best_diagnostics
                tight_stack_grid_quality = best_quality
                tight_stack_grid_shape_quality = best_shape_quality
                tight_stack_grid_contour_integrity = best_contour_integrity
                proposal_method = f"tight_stack_grid_{best_layout[0]}_{best_layout[1]}"
        elif (
            partial_dense_recovery_active
            and not (
                use_layout_free_top_stack
                and os.environ.get("PART_POSE_LAYOUT_FREE_DIRECT") == "1"
            )
        ):
            # A dense elongated layout can contain the correct total count but
            # still have one physical part split into two short K-means cells.
            # Evaluate only balanced two-row layouts around the observed count.
            # A weak foreground-area count prior prevents a visually neat
            # under-count (for example 6+7 instead of the real 7+7) from
            # winning solely because all remaining cells have ideal area.
            area_count = int(area_estimated_count or inferred_count)
            premerge_adjacent_count = candidate_count_before_fragment_merge - 1
            fragment_overmerge_suspected = bool(
                candidate_count_before_fragment_merge - inferred_count >= 2
                and premerge_adjacent_count >= 3
            )
            best_masks = filtered
            best_diagnostics = top_surface_diagnostics
            best_quality = float(tight_stack_base_quality)
            best_contour_integrity = tight_stack_base_contour_integrity

            def partial_layout_score(
                masks: list[np.ndarray],
                quality: float,
                count: int,
                contour_integrity: dict[str, float] | None = None,
            ) -> float:
                minimum_area_ratio = min(
                    float(np.count_nonzero(mask)) / max(float(expected_area_px), 1.0)
                    for mask in masks
                )
                incomplete_penalty = 0.50 * max(0.0, 0.68 - minimum_area_ratio)
                return (
                    float(quality)
                    # This legacy complete-surface path has already passed the
                    # recipe-colour foreground gate, so its depth-normalized
                    # area count is independent evidence. A small 0.04 prior
                    # allowed a visually neat 7+7 grid to erase the eighth
                    # object in a real 8+7 scene. Require a full-shape quality
                    # gain before removing an area-supported instance.
                    + 0.04 * abs(count - area_count)
                    # Two or more fragment merges in one dense frame are an
                    # over-merge warning. The adjacent pre-merge hypothesis is
                    # count evidence independent of pixel area and prevents a
                    # neat 6+7 grid from erasing one real top part.
                    + (
                        0.18 * abs(count - premerge_adjacent_count)
                        if fragment_overmerge_suspected
                        else 0.0
                    )
                    + incomplete_penalty
                    # A statistically regular grid can still cut through a
                    # real part. Prefer candidates whose boundaries are
                    # supported by the source RGB-D edges and whose cells
                    # retain the taught single-part silhouette. This is
                    # scale-free and therefore works across recipe sizes.
                    - (3.0 if partial_dense_rgb_hole_recovery_active else 0.0)
                    * float((contour_integrity or {}).get("combined", 0.0))
                )

            best_score = partial_layout_score(
                best_masks,
                best_quality,
                inferred_count,
                tight_stack_base_contour_integrity,
            )
            if partial_dense_rgb_hole_recovery_active:
                # Raw depth/RGB fragments are proposals only. Their boundary
                # is copied from the same foreground later used by the legacy
                # contour score, so allowing them to win is circular evidence:
                # a 12-seed under-segmentation can outscore the independently
                # supported 7+7 physical layout simply because it validates
                # its own edges. In outline-taught recovery, require every
                # final instance to come from an explicit two-row hypothesis
                # and the rigid-outline fit below.
                best_score = float("inf")
            candidate_counts = {inferred_count}
            # Exposed lower rims can inflate the area estimate beyond both the
            # observed candidate count and the real top-part count. Requiring
            # inferred_count >= area_count suppressed the only correct 7+7
            # hypothesis in a real 15-candidate/16-area scene. Always let the
            # adjacent lower counts compete; quality and full-shape evidence,
            # not that inflated total area, decide whether one wins.  One
            # exposed rim may be split into more than one seed, so evaluating
            # only N-1 still cannot recover a real 14-part layout from 16
            # initial cells.  Bound this to the two immediately lower counts
            # to avoid turning the legacy dense path into an unconstrained
            # count search.
            count_deltas = (
                (-2, -1, 1, 2, 3)
                if partial_dense_rgb_hole_recovery_active
                else (1,)
            )
            for count_delta in count_deltas:
                candidate_count = inferred_count - count_delta
                if candidate_count >= 3:
                    candidate_counts.add(candidate_count)
            # Fragment merging can legitimately collapse two pieces of one
            # top face, but an over-eager merge can also reduce a 15-seed
            # scene to 13 cells. The pre-merge count supplies a second,
            # area-independent adjacent-count hypothesis.
            if premerge_adjacent_count >= 3:
                candidate_counts.add(premerge_adjacent_count)
            partial_layout_specs: list[tuple[int, tuple[int, int]]] = []
            for candidate_count in sorted(candidate_counts):
                for upper_count in range(1, candidate_count):
                    lower_count = candidate_count - upper_count
                    if abs(upper_count - lower_count) > 2:
                        continue
                    layout = (upper_count, lower_count)
                    partial_layout_specs.append((candidate_count, layout))

            def evaluate_partial_layout(
                candidate: tuple[int, tuple[int, int]],
            ) -> tuple[
                int,
                tuple[int, int],
                list[np.ndarray],
                list[dict[str, Any]],
                float,
                dict[str, float] | None,
                float,
            ]:
                candidate_count, layout = candidate
                grid_masks = _initialized_stack_grid_masks(
                    partial_grid_foreground, layout
                )
                if len(grid_masks) != candidate_count:
                    return (
                        candidate_count,
                        layout,
                        [],
                        [],
                        float("inf"),
                        None,
                        float("inf"),
                    )
                grid_top_masks, grid_top_diagnostics = _refine_top_stack_masks(
                    grid_masks,
                    depth_mm,
                    roi_mask,
                    surface_appearance_support,
                    expected_area_depth_samples,
                    invalid_depth_recovery_px=60.0,
                )
                quality = _top_stack_proposal_quality(
                    grid_top_masks,
                    depth_mm,
                    float(expected_pca_ratio or 1.0),
                    expected_area_depth_samples,
                )
                contour_integrity = (
                    _layout_contour_integrity(
                        grid_top_masks,
                        source_edge_support,
                        expected_shape_mask,
                        list(expected_pca_offsets_deg or []),
                    )
                    if source_edge_support is not None
                    and expected_shape_mask is not None
                    else None
                )
                score = partial_layout_score(
                    grid_top_masks,
                    quality,
                    candidate_count,
                    contour_integrity,
                )
                return (
                    candidate_count,
                    layout,
                    grid_top_masks,
                    grid_top_diagnostics,
                    quality,
                    contour_integrity,
                    score,
                )

            process_layouts = bool(
                len(partial_layout_specs) > 1
                and os.environ.get("PART_POSE_PROCESS_LAYOUTS", "0") == "1"
            )
            if process_layouts:
                # All layout hypotheses inspect the same immutable frame. Crop
                # once before process transfer; every proposal is fully inside
                # this support and the 66 px halo matches top-surface recovery.
                support_points = cv2.findNonZero(partial_grid_foreground)
                if support_points is None:
                    process_layouts = False
                else:
                    # Preserve the exact image-space sampling grid used by the
                    # sequential path. Process transfer is still bounded and
                    # occurs only for the rare dense-hole recovery branch.
                    sx0, sy0 = 0, 0
                    sx1, sy1 = depth_mm.shape[1], depth_mm.shape[0]
                    layout_payloads = [
                        (
                            candidate_count,
                            layout,
                            np.ascontiguousarray(
                                partial_grid_foreground[sy0:sy1, sx0:sx1]
                            ),
                            np.ascontiguousarray(depth_mm[sy0:sy1, sx0:sx1]),
                            np.ascontiguousarray(roi_mask[sy0:sy1, sx0:sx1]),
                            np.ascontiguousarray(
                                surface_appearance_support[sy0:sy1, sx0:sx1]
                            ),
                            expected_area_depth_samples,
                            float(expected_pca_ratio or 1.0),
                            (
                                np.ascontiguousarray(
                                    source_edge_support[sy0:sy1, sx0:sx1]
                                )
                                if source_edge_support is not None
                                else None
                            ),
                            expected_shape_mask,
                            list(expected_pca_offsets_deg or []),
                        )
                        for candidate_count, layout in partial_layout_specs
                    ]
                    process_results = list(
                        _match_process_pool().map(
                            _partial_layout_process_worker, layout_payloads
                        )
                    )
                    if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
                        print(f"[segment-timing] layouts_done_ms={(time.perf_counter()-_segment_started)*1000.0:.1f}", flush=True)
                    evaluated_partial_layouts = []
                    for (
                        candidate_count,
                        layout,
                        cropped_masks,
                        diagnostics,
                        quality,
                        contour_integrity,
                    ) in process_results:
                        expanded_masks: list[np.ndarray] = []
                        for cropped_mask in cropped_masks:
                            expanded = np.zeros_like(depth_mm, np.uint8)
                            expanded[sy0:sy1, sx0:sx1] = cropped_mask
                            expanded_masks.append(expanded)
                        score = partial_layout_score(
                            expanded_masks,
                            quality,
                            candidate_count,
                            contour_integrity,
                        ) if expanded_masks else float("inf")
                        evaluated_partial_layouts.append(
                            (
                                candidate_count,
                                layout,
                                expanded_masks,
                                diagnostics,
                                quality,
                                contour_integrity,
                                score,
                            )
                        )
            layout_workers = max(
                1, int(os.environ.get("PART_POSE_LAYOUT_THREADS", "1"))
            )
            if not process_layouts and layout_workers > 1 and len(partial_layout_specs) > 1:
                with ThreadPoolExecutor(
                    max_workers=min(layout_workers, len(partial_layout_specs))
                ) as executor:
                    evaluated_partial_layouts = list(
                        executor.map(
                            evaluate_partial_layout, partial_layout_specs
                        )
                    )
            elif not process_layouts:
                evaluated_partial_layouts = [
                    evaluate_partial_layout(candidate)
                    for candidate in partial_layout_specs
                ]
            for (
                candidate_count,
                layout,
                grid_top_masks,
                grid_top_diagnostics,
                quality,
                contour_integrity,
                score,
            ) in evaluated_partial_layouts:
                if not grid_top_masks:
                    continue
                tight_stack_layout_trials.append(
                        {
                            "row_counts": list(layout),
                            "quality": round(float(quality), 6),
                            "source_edge_q25": (
                                round(contour_integrity["source_edge_q25"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "recipe_shape_q25": (
                                round(contour_integrity["recipe_shape_q25"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "contour_integrity": (
                                round(contour_integrity["combined"], 6)
                                if contour_integrity is not None
                                else None
                            ),
                            "count_prior_score": round(float(score), 6),
                        }
                )
                if score < best_score:
                    best_masks = grid_top_masks
                    best_diagnostics = grid_top_diagnostics
                    best_quality = quality
                    best_score = score
                    best_contour_integrity = contour_integrity
                    partial_dense_selected_layout = layout
            if (
                partial_dense_rgb_hole_recovery_active
                and partial_dense_selected_layout is not None
                and expected_outline_masks
            ):
                best_masks, partial_dense_outline_fit_diagnostics = (
                    _fit_taught_outlines_to_source_edges(
                        best_masks,
                        color,
                        depth_mm,
                        expected_outline_masks,
                        partial_dense_selected_layout,
                        expected_area_depth_samples,
                    )
                )
                if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
                    print(f"[segment-timing] partial_outline_fit_ms={(time.perf_counter()-_segment_started)*1000.0:.1f}", flush=True)
                best_quality = _top_stack_proposal_quality(
                    best_masks,
                    depth_mm,
                    float(expected_pca_ratio or 1.0),
                    expected_area_depth_samples,
                )
                best_contour_integrity = (
                    _layout_contour_integrity(
                        best_masks,
                        source_edge_support,
                        expected_shape_mask,
                        list(expected_pca_offsets_deg or []),
                    )
                    if source_edge_support is not None
                    and expected_shape_mask is not None
                    else None
                )
            filtered = best_masks
            top_surface_diagnostics = best_diagnostics
            partial_dense_recovery_applied = bool(
                partial_dense_selected_layout is not None
                or any(bool(item.get("applied")) for item in top_surface_diagnostics)
            )
            if partial_dense_selected_layout is not None:
                tight_stack_grid_quality = best_quality
                tight_stack_grid_contour_integrity = best_contour_integrity
                proposal_method = (
                    f"partial_dense_grid_{partial_dense_selected_layout[0]}_"
                    f"{partial_dense_selected_layout[1]}"
                )

        # Final layout-free physical-instance reconciliation.  Grid/K-means
        # cells and depth components remain useful local cores, but neither is
        # allowed to define the final count when the source image supports a
        # different set of complete taught outlines.  This stage has no row,
        # column or total-foreground-area input.
        layout_free_hypotheses: list[dict[str, Any]] = []
        layout_free_fusion_applied = False
        layout_free_count_before_fusion = len(filtered)
        layout_free_core_assignments: list[int | None] = []
        layout_free_core_centers: list[list[float]] = []
        layout_free_core_hypothesis_coverage: list[list[float]] = []
        layout_free_hypothesis_overlap_matrix: list[list[float]] = []
        layout_free_hypothesis_hull_overlap_matrix: list[list[float]] = []
        layout_free_hypothesis_obb_overlap_matrix: list[list[float]] = []
        layout_free_fallback_core_diagnostics: list[dict[str, Any]] = []
        layout_free_recognition_masks: list[np.ndarray] = []
        if (
            use_layout_free_top_stack
        ):
            global_masks, layout_free_hypotheses = (
                _layout_free_taught_outline_hypotheses(
                    color,
                    depth_mm,
                    roi_mask,
                    appearance_support,
                    foreground,
                    expected_shape_mask,
                    float(expected_area_px),
                )
            )
            if global_masks:
                hypothesis_overlap = np.eye(
                    len(global_masks), dtype=np.float32
                )
                hypothesis_hull_overlap = np.eye(
                    len(global_masks), dtype=np.float32
                )
                hypothesis_obb_overlap = np.eye(
                    len(global_masks), dtype=np.float32
                )
                hypothesis_hulls: list[np.ndarray] = []
                hypothesis_obbs: list[tuple] = []
                for mask in global_masks:
                    contours, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    hull_mask = np.zeros_like(mask)
                    if contours:
                        cv2.drawContours(
                            hull_mask,
                            [cv2.convexHull(max(contours, key=cv2.contourArea))],
                            -1,
                            255,
                            -1,
                        )
                    hypothesis_hulls.append(hull_mask)
                    points = np.column_stack(np.nonzero(mask)[::-1]).astype(
                        np.float32
                    )
                    hypothesis_obbs.append(cv2.minAreaRect(points))
                for left_index in range(len(global_masks)):
                    left_area = max(
                        int(np.count_nonzero(global_masks[left_index])), 1
                    )
                    for right_index in range(left_index + 1, len(global_masks)):
                        right_area = max(
                            int(np.count_nonzero(global_masks[right_index])), 1
                        )
                        overlap_ratio = float(
                            np.count_nonzero(
                                (global_masks[left_index] > 0)
                                & (global_masks[right_index] > 0)
                            )
                            / max(min(left_area, right_area), 1)
                        )
                        hypothesis_overlap[left_index, right_index] = overlap_ratio
                        hypothesis_overlap[right_index, left_index] = overlap_ratio
                        left_hull_area = max(
                            int(np.count_nonzero(hypothesis_hulls[left_index])), 1
                        )
                        right_hull_area = max(
                            int(np.count_nonzero(hypothesis_hulls[right_index])), 1
                        )
                        hull_overlap_ratio = float(
                            np.count_nonzero(
                                (hypothesis_hulls[left_index] > 0)
                                & (hypothesis_hulls[right_index] > 0)
                            )
                            / max(min(left_hull_area, right_hull_area), 1)
                        )
                        hypothesis_hull_overlap[left_index, right_index] = (
                            hull_overlap_ratio
                        )
                        hypothesis_hull_overlap[right_index, left_index] = (
                            hull_overlap_ratio
                        )
                        _, intersection_points = cv2.rotatedRectangleIntersection(
                            hypothesis_obbs[left_index],
                            hypothesis_obbs[right_index],
                        )
                        intersection_area = (
                            float(cv2.contourArea(intersection_points))
                            if intersection_points is not None
                            else 0.0
                        )
                        left_obb_area = max(
                            float(hypothesis_obbs[left_index][1][0])
                            * float(hypothesis_obbs[left_index][1][1]),
                            1.0,
                        )
                        right_obb_area = max(
                            float(hypothesis_obbs[right_index][1][0])
                            * float(hypothesis_obbs[right_index][1][1]),
                            1.0,
                        )
                        obb_overlap_ratio = intersection_area / max(
                            min(left_obb_area, right_obb_area), 1.0
                        )
                        hypothesis_obb_overlap[left_index, right_index] = (
                            obb_overlap_ratio
                        )
                        hypothesis_obb_overlap[right_index, left_index] = (
                            obb_overlap_ratio
                        )
                layout_free_hypothesis_overlap_matrix = [
                    [round(float(value), 6) for value in row]
                    for row in hypothesis_overlap
                ]
                layout_free_hypothesis_hull_overlap_matrix = [
                    [round(float(value), 6) for value in row]
                    for row in hypothesis_hull_overlap
                ]
                layout_free_hypothesis_obb_overlap_matrix = [
                    [round(float(value), 6) for value in row]
                    for row in hypothesis_obb_overlap
                ]
                coverage = np.zeros(
                    (len(filtered), len(global_masks)), np.float32
                )
                for core_index, core in enumerate(filtered):
                    core_area = max(int(np.count_nonzero(core)), 1)
                    moments = cv2.moments(np.uint8(core > 0))
                    layout_free_core_centers.append(
                        [
                            round(float(moments["m10"] / max(moments["m00"], 1.0)), 3),
                            round(float(moments["m01"] / max(moments["m00"], 1.0)), 3),
                        ]
                    )
                    for hypothesis_index, hypothesis in enumerate(global_masks):
                        coverage[core_index, hypothesis_index] = float(
                            np.count_nonzero(
                                (core > 0) & (hypothesis > 0)
                            )
                            / core_area
                        )
                layout_free_core_hypothesis_coverage = [
                    [round(float(value), 6) for value in row]
                    for row in coverage
                ]
                # Rank locally supported complete outlines, then demand that
                # each one explains a substantial patch of source appearance
                # not already explained by a stronger outline.  A false mask
                # assembled from the left half of one part and the right half
                # of its neighbour can have excellent perimeter support, but
                # contributes almost no independent visible surface after the
                # two real outlines have been selected.  This is a local set
                # coverage test: it has no total-area or expected-count term.
                maximum_core_coverage = np.max(coverage, axis=0)
                preferred_by_any_core = {
                    int(index) for index in np.argmax(coverage, axis=1)
                }
                candidate_order = sorted(
                    range(len(global_masks)),
                    key=lambda index: (
                        float(
                            layout_free_hypotheses[index].get(
                                "appearance_largest_component_ratio", 0.0
                            )
                        )
                        >= 0.70,
                        float(layout_free_hypotheses[index].get("score", 0.0))
                        + 0.02 * float(maximum_core_coverage[index]),
                    ),
                    reverse=True,
                )
                selected_hypotheses: list[int] = []
                explained_surface = np.zeros_like(roi_mask, bool)
                explained_source_boundary = np.zeros_like(roi_mask, bool)
                supported_candidate_depths = [
                    float(item["surface_median_depth_mm"])
                    for item in layout_free_hypotheses
                    if item.get("surface_median_depth_mm") is not None
                    and float(item.get("foreground_support_ratio", 0.0)) >= 0.50
                ]
                reference_top_depth = (
                    float(np.median(supported_candidate_depths))
                    if supported_candidate_depths
                    else None
                )
                for hypothesis_index in candidate_order:
                    hypothesis = global_masks[hypothesis_index] > 0
                    visible_surface = hypothesis & appearance_support
                    visible_pixels = int(np.count_nonzero(visible_surface))
                    novel_surface_ratio = float(
                        np.count_nonzero(visible_surface & ~explained_surface)
                        / max(visible_pixels, 1)
                    )
                    hypothesis_edge = cv2.morphologyEx(
                        np.uint8(hypothesis),
                        cv2.MORPH_GRADIENT,
                        np.ones((3, 3), np.uint8),
                    ) > 0
                    boundary_band = cv2.dilate(
                        np.uint8(hypothesis_edge),
                        np.ones((7, 7), np.uint8),
                    ) > 0
                    supported_boundary = boundary_band & source_edge_support
                    supported_boundary_pixels = int(
                        np.count_nonzero(supported_boundary)
                    )
                    novel_supported_boundary_ratio = float(
                        np.count_nonzero(
                            supported_boundary & ~explained_source_boundary
                        )
                        / max(supported_boundary_pixels, 1)
                    )
                    appearance_continuity = float(
                        layout_free_hypotheses[hypothesis_index].get(
                            "appearance_largest_component_ratio", 0.0
                        )
                    )
                    core_anchor = float(maximum_core_coverage[hypothesis_index])
                    coherent = bool(
                        appearance_continuity >= 0.70 or core_anchor >= 0.55
                    )
                    overlap_with_selected = sorted(
                        (
                            float(
                                hypothesis_obb_overlap[
                                    hypothesis_index, selected_index
                                ]
                            ),
                            selected_index,
                        )
                        for selected_index in selected_hypotheses
                        if hypothesis_obb_overlap[
                            hypothesis_index, selected_index
                        ]
                        >= 0.10
                    )
                    overlap_with_selected.reverse()
                    strongest_overlap = (
                        overlap_with_selected[0][0]
                        if overlap_with_selected
                        else 0.0
                    )
                    two_neighbour_overlap = float(
                        sum(value for value, _ in overlap_with_selected[:2])
                    )
                    candidate_depth = layout_free_hypotheses[
                        hypothesis_index
                    ].get("surface_median_depth_mm")
                    deeper_conflict = False
                    if candidate_depth is not None:
                        for overlap_value, selected_index in overlap_with_selected:
                            selected_depth = layout_free_hypotheses[
                                selected_index
                            ].get("surface_median_depth_mm")
                            if (
                                overlap_value >= 0.15
                                and selected_depth is not None
                                and float(candidate_depth)
                                >= float(selected_depth) + 4.0
                            ):
                                deeper_conflict = True
                                break
                    foreground_ratio = float(
                        layout_free_hypotheses[hypothesis_index].get(
                            "foreground_support_ratio", 0.0
                        )
                    )
                    weak_background_candidate = bool(
                        foreground_ratio < 0.20
                        and core_anchor < 0.28
                        and candidate_depth is not None
                        and reference_top_depth is not None
                        and float(candidate_depth)
                        >= reference_top_depth + 20.0
                    )
                    unanchored_projection_duplicate = bool(
                        hypothesis_index not in preferred_by_any_core
                        and strongest_overlap >= 0.25
                    )
                    central_foreground_ratio = float(
                        layout_free_hypotheses[hypothesis_index].get(
                            "central_foreground_ratio", 0.0
                        )
                    )
                    surface_plane_inlier_ratio = float(
                        layout_free_hypotheses[hypothesis_index].get(
                            "surface_plane_inlier_ratio", 0.0
                        )
                    )
                    # An outline without a FastSAM/RGB-D core is useful for a
                    # genuinely missed, tightly occluded part only when the
                    # current frame independently shows a coherent top
                    # surface throughout its centre. Bin rims and narrow gaps
                    # can imitate the perimeter, but have little height
                    # foreground and a very poor local depth plane. This gate
                    # recovered missed parts without accepting the tray's
                    # lower horizontal edge as one or more extra objects.
                    unanchored_surface_weak = bool(
                        seeded_instance_reconciliation
                        and hypothesis_index not in preferred_by_any_core
                        and core_anchor < 0.28
                        and (
                            foreground_ratio < 0.70
                            or central_foreground_ratio < 0.70
                            or surface_plane_inlier_ratio < 0.50
                        )
                    )
                    composite_conflict = bool(
                        (
                            appearance_continuity < 0.65
                            and strongest_overlap >= 0.30
                        )
                        # A candidate substantially occupying two already
                        # supported taught outlines is the common signature of
                        # a network split/bridge inside one physical top part.
                        # This is pairwise geometry, not a count or layout
                        # prior; ordinary tightly packed neighbours observed
                        # in the replay corpus remain below this cumulative
                        # overlap.
                        or (
                            seeded_instance_reconciliation
                            and two_neighbour_overlap >= 0.42
                        )
                        or (
                            deeper_conflict
                            and (
                                two_neighbour_overlap >= 0.35
                                or (
                                    foreground_ratio < 0.50
                                    and strongest_overlap >= 0.15
                                )
                            )
                        )
                        or weak_background_candidate
                        or unanchored_projection_duplicate
                        or unanchored_surface_weak
                    )
                    selected_for_fusion = bool(
                        coherent
                        and novel_surface_ratio >= 0.28
                        and not composite_conflict
                    )
                    layout_free_hypotheses[hypothesis_index].update(
                        {
                            "maximum_core_coverage": round(core_anchor, 6),
                            "novel_visible_surface_ratio": round(
                                novel_surface_ratio, 6
                            ),
                            "novel_supported_boundary_ratio": round(
                                novel_supported_boundary_ratio, 6
                            ),
                            "selected_for_fusion": selected_for_fusion,
                            "strongest_selected_obb_overlap": round(
                                strongest_overlap, 6
                            ),
                            "two_neighbour_obb_overlap": round(
                                two_neighbour_overlap, 6
                            ),
                            "deeper_projection_conflict": deeper_conflict,
                            "composite_projection_conflict": composite_conflict,
                            "weak_background_candidate": (
                                weak_background_candidate
                            ),
                            "preferred_by_any_rgbd_core": (
                                hypothesis_index in preferred_by_any_core
                            ),
                            "unanchored_projection_duplicate": (
                                unanchored_projection_duplicate
                            ),
                            "unanchored_surface_weak": (
                                unanchored_surface_weak
                            ),
                        }
                    )
                    if not selected_for_fusion:
                        continue
                    selected_hypotheses.append(hypothesis_index)
                    explained_surface |= hypothesis
                    explained_source_boundary |= boundary_band

                # Reassign conservative RGB-D cores only to the independently
                # selected complete outlines.  Any core not explained by one
                # is retained as a fallback for a heavily occluded/glare part;
                # the later independent outline fit completes that core.
                for core_index in range(len(filtered)):
                    if not selected_hypotheses:
                        layout_free_core_assignments.append(None)
                        continue
                    best_hypothesis = max(
                        selected_hypotheses,
                        key=lambda index: float(
                            coverage[core_index, index]
                        ),
                    )
                    layout_free_core_assignments.append(
                        best_hypothesis
                        if coverage[core_index, best_hypothesis] >= 0.28
                        else None
                    )

                fused_proposals: list[np.ndarray] = []
                for selected_index in selected_hypotheses:
                    layout_free_hypotheses[selected_index][
                        "fusion_output_index"
                    ] = len(fused_proposals)
                    local_support = cv2.dilate(
                        global_masks[selected_index],
                        np.ones((9, 9), np.uint8),
                    ) > 0
                    recognition_core = np.zeros_like(roi_mask)
                    supporting_core_indices: list[int] = []
                    for core_index, assignment in enumerate(
                        layout_free_core_assignments
                    ):
                        if assignment != selected_index:
                            continue
                        supporting_core_indices.append(core_index)
                        recognition_core[
                            (filtered[core_index] > 0) & local_support
                        ] = 255
                    recognition_core_area = int(
                        np.count_nonzero(recognition_core)
                    )
                    uses_rgbd_core = bool(
                        recognition_core_area
                        >= max(250.0, float(expected_area_px) * 0.20)
                    )
                    fused_proposals.append(global_masks[selected_index])
                    layout_free_recognition_masks.append(
                        recognition_core
                        if uses_rgbd_core
                        else global_masks[selected_index]
                    )
                    layout_free_hypotheses[selected_index].update(
                        {
                            "recognition_uses_rgbd_core": uses_rgbd_core,
                            "recognition_core_indices": (
                                supporting_core_indices
                            ),
                            "recognition_core_area_px": recognition_core_area,
                        }
                    )
                for core_index, (core, assignment) in enumerate(
                    zip(filtered, layout_free_core_assignments)
                ):
                    core_area = max(int(np.count_nonzero(core)), 1)
                    unexplained_ratio = float(
                        np.count_nonzero((core > 0) & ~explained_surface)
                        / core_area
                    )
                    core_values = depth_mm[(core > 0) & (depth_mm > 0)]
                    core_depth = (
                        float(np.median(core_values))
                        if core_values.size >= 50
                        else None
                    )
                    points = np.column_stack(
                        np.nonzero(core)[::-1]
                    ).astype(np.float32)
                    core_obb = cv2.minAreaRect(points) if len(points) >= 3 else None
                    deepest_overlap = 0.0
                    core_selected_overlaps: list[float] = []
                    shallower_selected_overlap = 0.0
                    occluded_by_selected_top = False
                    if core_obb is not None and core_depth is not None:
                        core_obb_area = max(
                            float(core_obb[1][0]) * float(core_obb[1][1]), 1.0
                        )
                        for selected_index in selected_hypotheses:
                            selected_depth = layout_free_hypotheses[
                                selected_index
                            ].get("surface_median_depth_mm")
                            _, intersection_points = (
                                cv2.rotatedRectangleIntersection(
                                    core_obb, hypothesis_obbs[selected_index]
                                )
                            )
                            intersection_area = (
                                float(cv2.contourArea(intersection_points))
                                if intersection_points is not None
                                else 0.0
                            )
                            overlap_ratio = intersection_area / core_obb_area
                            deepest_overlap = max(
                                deepest_overlap, overlap_ratio
                            )
                            if overlap_ratio >= 0.05:
                                core_selected_overlaps.append(overlap_ratio)
                            if (
                                overlap_ratio >= 0.20
                                and selected_depth is not None
                                and core_depth >= float(selected_depth) + 4.0
                            ):
                                occluded_by_selected_top = True
                                break
                            if (
                                overlap_ratio >= 0.05
                                and selected_depth is not None
                                and core_depth >= float(selected_depth) + 4.0
                            ):
                                shallower_selected_overlap += overlap_ratio
                    core_selected_overlaps.sort(reverse=True)
                    two_selected_overlap = float(
                        sum(core_selected_overlaps[:2])
                    )
                    core_area_ratio = float(
                        core_area / max(float(expected_area_px), 1.0)
                    )
                    if (
                        seeded_instance_reconciliation
                        and core_area_ratio < 0.60
                        and (
                            shallower_selected_overlap >= 0.20
                            or two_selected_overlap >= 0.20
                            or (
                                core_area_ratio < 0.50
                                and deepest_overlap >= 0.15
                            )
                        )
                    ):
                        occluded_by_selected_top = True
                    retained = bool(
                        assignment is None
                        and unexplained_ratio >= 0.28
                        and deepest_overlap < 0.30
                        and two_selected_overlap < 0.35
                        and not occluded_by_selected_top
                    )
                    layout_free_fallback_core_diagnostics.append(
                        {
                            "core_index": core_index,
                            "assignment": assignment,
                            "unexplained_ratio": round(unexplained_ratio, 6),
                            "median_depth_mm": (
                                round(core_depth, 6)
                                if core_depth is not None
                                else None
                            ),
                            "maximum_selected_obb_overlap": round(
                                deepest_overlap, 6
                            ),
                            "two_selected_obb_overlap": round(
                                two_selected_overlap, 6
                            ),
                            "shallower_selected_obb_overlap": round(
                                shallower_selected_overlap, 6
                            ),
                            "core_area_ratio_to_taught": round(
                                core_area_ratio, 6
                            ),
                            "occluded_by_selected_top": (
                                occluded_by_selected_top
                            ),
                            "retained": retained,
                        }
                    )
                    if retained:
                        fused_proposals.append(core)
                        layout_free_recognition_masks.append(core)
                if fused_proposals:
                    # Complete hypotheses must stay complete. Reapplying the
                    # top-depth core extractor here used to collapse a correct
                    # glare-supported outline onto a neighbouring fragment.
                    filtered = fused_proposals
                    layout_free_fusion_applied = True
                    proposal_method = "layout_free_outline_fusion"
        if not top_surface_only:
            layout_free_hypotheses = []
            layout_free_fusion_applied = False
            layout_free_count_before_fusion = len(filtered)
            layout_free_core_assignments = []
            layout_free_core_centers = []
            layout_free_core_hypothesis_coverage = []
            layout_free_hypothesis_overlap_matrix = []
            layout_free_hypothesis_hull_overlap_matrix = []
            layout_free_hypothesis_obb_overlap_matrix = []
            layout_free_fallback_core_diagnostics = []
            layout_free_recognition_masks = []
    diagnostic = {
        "segmentation_mode": mode,
        "background_level_mm": round(background_level, 3),
        "foreground_pixels": int(np.count_nonzero(foreground)),
        "color_prefilter_applied": bool(expected_lab_ab),
        "color_prefilter_rejected_pixels": color_prefilter_pixels,
        "boundary_drift_filter_enabled": bool(suppress_boundary_drift),
        "boundary_drift_filter_applied": boundary_drift_filter_applied,
        "boundary_drift_lab_tolerance": (
            round(float(boundary_drift_lab_tolerance), 3)
            if suppress_boundary_drift
            else None
        ),
        "boundary_drift_candidate_pixels": boundary_drift_candidate_pixels,
        "boundary_drift_largest_component_px": boundary_drift_largest_component_px,
        "boundary_drift_component_count": boundary_drift_component_count,
        "boundary_drift_removed_pixels": boundary_drift_removed_pixels,
        "appearance_fill_pixels": appearance_fill_pixels,
        "appearance_fill_kernel_px": appearance_fill_kernel,
        "candidate_count_before_filter": len(candidates),
        "seeded_instance_reconciliation": seeded_instance_reconciliation,
        "candidate_count": len(filtered),
        "candidate_count_before_fragment_merge": candidate_count_before_fragment_merge,
        "fragment_merge_count": len(fragment_merges),
        "fragment_merges": fragment_merges,
        "instance_selection_mode": (
            "top_per_stack"
            if top_surface_only
            else (
                "complete_dense_surface"
                if partial_dense_recovery_active
                else "all_visible"
            )
        ),
        "partial_dense_recovery_enabled": bool(recover_partial_dense),
        "partial_dense_recovery_active": partial_dense_recovery_active,
        "partial_dense_recovery_applied": partial_dense_recovery_applied,
        "partial_dense_rgb_hole_recovery_active": (
            partial_dense_rgb_hole_recovery_active
        ),
        "partial_dense_outline_fit_diagnostics": (
            partial_dense_outline_fit_diagnostics
        ),
        "partial_dense_small_candidate_count": partial_dense_small_candidate_count,
        "partial_dense_selected_layout": (
            list(partial_dense_selected_layout)
            if partial_dense_selected_layout is not None
            else None
        ),
        "top_surface_refined_count": sum(
            bool(item.get("applied")) for item in top_surface_diagnostics
        ),
        "top_surface_refinements": top_surface_diagnostics,
        "layout_free_outline_hypotheses": layout_free_hypotheses,
        "layout_free_outline_hypothesis_count": len(layout_free_hypotheses),
        "layout_free_selected_hypothesis_count": sum(
            bool(item.get("selected_for_fusion"))
            for item in layout_free_hypotheses
        ),
        "layout_free_fusion_applied": layout_free_fusion_applied,
        "layout_free_count_before_fusion": layout_free_count_before_fusion,
        "layout_free_count_after_fusion": len(filtered),
        "layout_free_core_assignments": layout_free_core_assignments,
        "layout_free_core_centers": layout_free_core_centers,
        "layout_free_core_hypothesis_coverage": (
            layout_free_core_hypothesis_coverage
        ),
        "layout_free_hypothesis_overlap_matrix": (
            layout_free_hypothesis_overlap_matrix
        ),
        "layout_free_hypothesis_hull_overlap_matrix": (
            layout_free_hypothesis_hull_overlap_matrix
        ),
        "layout_free_hypothesis_obb_overlap_matrix": (
            layout_free_hypothesis_obb_overlap_matrix
        ),
        "layout_free_fallback_core_diagnostics": (
            layout_free_fallback_core_diagnostics
        ),
        "_recognition_masks": (
            layout_free_recognition_masks
            if len(layout_free_recognition_masks) == len(filtered)
            else filtered
        ),
        "tight_stack_largest_component_ratio": (
            round(tight_stack_largest_component_ratio, 6)
            if tight_stack_largest_component_ratio is not None
            else None
        ),
        "tight_stack_base_quality": (
            round(float(tight_stack_base_quality), 6)
            if tight_stack_base_quality is not None
            else None
        ),
        "tight_stack_grid_quality": (
            round(float(tight_stack_grid_quality), 6)
            if tight_stack_grid_quality is not None
            else None
        ),
        # Kept for report compatibility. This means *total scene foreground*
        # is not a target-count prior; candidate completeness still uses the
        # depth-corrected single-part scale learned by temporary teaching.
        "tight_stack_count_selection_uses_foreground_area": False,
        "tight_stack_uses_taught_single_part_scale": True,
        "tight_stack_base_shape_quality": (
            round(float(tight_stack_base_shape_quality), 6)
            if tight_stack_base_shape_quality is not None
            else None
        ),
        "tight_stack_grid_shape_quality": (
            round(float(tight_stack_grid_shape_quality), 6)
            if tight_stack_grid_shape_quality is not None
            else None
        ),
        "tight_stack_base_contour_integrity": (
            {
                key: round(float(value), 6)
                for key, value in tight_stack_base_contour_integrity.items()
            }
            if tight_stack_base_contour_integrity is not None
            else None
        ),
        "tight_stack_grid_contour_integrity": (
            {
                key: round(float(value), 6)
                for key, value in tight_stack_grid_contour_integrity.items()
            }
            if tight_stack_grid_contour_integrity is not None
            else None
        ),
        "tight_stack_layout_trials": tight_stack_layout_trials,
        "proposal_method": proposal_method,
        "estimated_instance_count": estimated_count,
        "area_estimated_instance_count": area_estimated_count,
        "count_selection_quality": round(count_selection_quality, 5) if count_selection_quality is not None else None,
        "dense_major_angle_deg": round(dense_major_angle, 3) if dense_major_angle is not None else None,
        "dense_major_angle_inliers": dense_major_angle_inliers,
        "component_proposal_quality": round(component_quality, 5) if component_quality is not None else None,
        "dense_proposal_quality": round(dense_quality, 5) if dense_quality is not None else None,
        "grid_proposal_quality": round(grid_quality, 5) if grid_quality is not None else None,
    }
    return filtered, diagnostic


def _edge_chamfer(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    edge_a = cv2.Canny(mask_a, 50, 150) > 0
    edge_b = cv2.Canny(mask_b, 50, 150) > 0
    if np.count_nonzero(edge_a) < 10 or np.count_nonzero(edge_b) < 10:
        return 0.0
    dist_a = cv2.distanceTransform((~edge_a).astype(np.uint8), cv2.DIST_L2, 3)
    dist_b = cv2.distanceTransform((~edge_b).astype(np.uint8), cv2.DIST_L2, 3)
    mean_distance = 0.5 * (float(np.mean(dist_a[edge_b])) + float(np.mean(dist_b[edge_a])))
    return float(math.exp(-mean_distance / 4.0))


def _feature_edge_data(
    features: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    edge = features.get("_mask_edge")
    distance = features.get("_mask_edge_distance")
    if edge is None or distance is None:
        edge = cv2.Canny(features["mask"], 50, 150) > 0
        distance = cv2.distanceTransform(
            (~edge).astype(np.uint8), cv2.DIST_L2, 3
        )
        features["_mask_edge"] = edge
        features["_mask_edge_distance"] = distance
    return edge, distance


def _feature_edge_chamfer(
    template: dict[str, np.ndarray], candidate: dict[str, np.ndarray]
) -> float:
    edge_a, dist_a = _feature_edge_data(template)
    edge_b, dist_b = _feature_edge_data(candidate)
    if np.count_nonzero(edge_a) < 10 or np.count_nonzero(edge_b) < 10:
        return 0.0
    mean_distance = 0.5 * (
        float(np.mean(dist_a[edge_b])) + float(np.mean(dist_b[edge_a]))
    )
    return float(math.exp(-mean_distance / 4.0))


def _correlation(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    va = a[valid].astype(np.float64)
    vb = b[valid].astype(np.float64)
    if len(va) < 100:
        return 0.5
    va -= float(np.mean(va))
    vb -= float(np.mean(vb))
    sum_a2 = float(np.sum(va * va))
    sum_b2 = float(np.sum(vb * vb))
    if sum_a2 < 1e-12 or sum_b2 < 1e-12:
        return 0.5
    value = float(np.sum(va * vb) / math.sqrt(sum_a2 * sum_b2))
    if not np.isfinite(value):
        return 0.5
    return float(np.clip((value + 1.0) * 0.5, 0, 1))


def _lbp_histogram(gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return an illumination-tolerant 8-neighbour texture histogram."""
    gray_i = np.asarray(gray, np.int16)
    valid = np.asarray(valid, bool)
    if gray_i.shape[0] < 3 or gray_i.shape[1] < 3:
        return np.zeros(256, np.float32)
    center = gray_i[1:-1, 1:-1]
    support = valid[1:-1, 1:-1].copy()
    support &= cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
    code = np.zeros(center.shape, np.uint8)
    neighbours = (
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    )
    for bit, (dy, dx) in enumerate(neighbours):
        neighbour = gray_i[
            1 + dy : gray_i.shape[0] - 1 + dy,
            1 + dx : gray_i.shape[1] - 1 + dx,
        ]
        code |= ((neighbour >= center).astype(np.uint8) << bit)
    values = code[support]
    histogram = np.bincount(values, minlength=256).astype(np.float32)
    histogram /= max(float(np.sum(histogram)), 1.0)
    return histogram


def _prepare_comparison_cache(features: dict[str, np.ndarray]) -> None:
    """Cache image-only planes reused under many gallery support masks."""
    if "_gray_local" not in features:
        gray_float = features["gray"].astype(np.float32)
        features["_gray_local"] = gray_float - cv2.GaussianBlur(
            gray_float, (0, 0), 4.0
        )
    if "_lbp_code" not in features:
        gray_i = np.asarray(features["gray"], np.int16)
        code = np.zeros(gray_i.shape, np.uint8)
        if gray_i.shape[0] >= 3 and gray_i.shape[1] >= 3:
            center = gray_i[1:-1, 1:-1]
            inner = np.zeros(center.shape, np.uint8)
            for bit, (dy, dx) in enumerate(
                (
                    (-1, -1), (-1, 0), (-1, 1), (0, 1),
                    (1, 1), (1, 0), (1, -1), (0, -1),
                )
            ):
                neighbour = gray_i[
                    1 + dy : gray_i.shape[0] - 1 + dy,
                    1 + dx : gray_i.shape[1] - 1 + dx,
                ]
                inner |= ((neighbour >= center).astype(np.uint8) << bit)
            code[1:-1, 1:-1] = inner
        features["_lbp_code"] = code


def _lbp_support(valid: np.ndarray) -> np.ndarray:
    """Image-independent LBP neighbourhood support for one comparison."""
    valid = np.asarray(valid, bool)
    if valid.shape[0] < 3 or valid.shape[1] < 3:
        return valid[1:-1, 1:-1].copy()
    support = valid[1:-1, 1:-1].copy()
    support &= cv2.erode(
        valid.astype(np.uint8), np.ones((3, 3), np.uint8)
    )[1:-1, 1:-1] > 0
    return support


def _cached_lbp_histogram(
    features: dict[str, np.ndarray],
    valid: np.ndarray,
    *,
    support: np.ndarray | None = None,
) -> np.ndarray:
    _prepare_comparison_cache(features)
    if support is None:
        support = _lbp_support(valid)
    values = features["_lbp_code"][1:-1, 1:-1][support]
    histogram = np.bincount(values, minlength=256).astype(np.float32)
    histogram /= max(float(np.sum(histogram)), 1.0)
    return histogram


def _histogram_bhattacharyya(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.clip(np.sum(np.sqrt(np.maximum(first * second, 0))), 0.0, 1.0))


def _masked_histogram(
    plane: np.ndarray,
    support: np.ndarray,
    bins: int,
    value_range: tuple[float, float],
) -> np.ndarray:
    """Normalized histogram implemented in OpenCV so instance threads scale."""
    source = np.ascontiguousarray(plane, dtype=np.float32)
    mask = np.ascontiguousarray(support, dtype=np.uint8)
    histogram = cv2.calcHist(
        [source], [0], mask, [bins], [float(value_range[0]), float(value_range[1])]
    ).reshape(-1)
    histogram /= max(float(np.sum(histogram)), 1.0)
    return histogram


def _lab_histogram_scores(
    template: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    valid: np.ndarray,
) -> tuple[float, ...] | None:
    if not all(name in template and name in candidate for name in ("lab_l", "lab_a", "lab_b")):
        return None
    if np.count_nonzero(valid) < 150:
        return None
    scores = []
    for name, bins, value_range in (
        ("lab_l", 24, (0.0, 256.0)),
        ("lab_a", 16, (0.0, 256.0)),
        ("lab_b", 16, (0.0, 256.0)),
    ):
        first = _masked_histogram(template[name], valid, bins, value_range)
        second = _masked_histogram(candidate[name], valid, bins, value_range)
        scores.append(_histogram_bhattacharyya(first, second))
    return tuple(scores)


def _lab_histogram_similarity(
    template: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    valid: np.ndarray,
) -> float | None:
    scores = _lab_histogram_scores(template, candidate, valid)
    return float(np.mean(scores)) if scores is not None else None


def _dense_global_appearance_similarity(
    template: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    valid: np.ndarray,
    texture_raw: float,
    *,
    lab_scores: tuple[float, ...] | None = None,
) -> float | None:
    """Compare orientation-insensitive face statistics learned from samples.

    Local correlation is useful for pose, but a few pixels of canonicalisation
    drift can hide broad cues such as holes, grooves, coating, or friction
    texture.  Histograms provide a complementary temporary feature extractor;
    no part-specific rule or trained network is embedded here.
    """
    if np.count_nonzero(valid) < 150:
        return None

    def similarity(
        name: str,
        bins: int,
        value_range: tuple[float, float],
        support: np.ndarray = valid,
    ) -> float | None:
        if name not in template or name not in candidate or np.count_nonzero(support) < 150:
            return None
        first = _masked_histogram(template[name], support, bins, value_range)
        second = _masked_histogram(candidate[name], support, bins, value_range)
        return _histogram_bhattacharyya(first, second)

    if lab_scores is None:
        lab_l = similarity("lab_l", 24, (0.0, 256.0))
        lab_a = similarity("lab_a", 16, (0.0, 256.0))
        lab_b = similarity("lab_b", 16, (0.0, 256.0))
    else:
        lab_l, lab_a, lab_b = lab_scores
    magnitude = similarity("mag", 16, (0.0, 1.0))
    depth_support = valid & (template["depth_valid"] > 0) & (candidate["depth_valid"] > 0)
    depth = similarity("depth_rel", 20, (-20.0, 20.0), depth_support)
    if any(value is None for value in (lab_l, lab_a, lab_b, magnitude, depth)):
        return None
    return float(
        0.35 * texture_raw
        + 0.20 * lab_l
        + 0.05 * lab_a
        + 0.05 * lab_b
        + 0.20 * magnitude
        + 0.15 * depth
    )


def _profile_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Map a one-dimensional Pearson correlation to the [0, 1] interval."""
    first_values = np.asarray(first, np.float64).reshape(-1)
    second_values = np.asarray(second, np.float64).reshape(-1)
    if first_values.shape != second_values.shape or first_values.size < 8:
        return 0.5
    first_values = first_values - float(np.mean(first_values))
    second_values = second_values - float(np.mean(second_values))
    denominator = math.sqrt(
        float(np.sum(first_values * first_values))
        * float(np.sum(second_values * second_values))
    )
    if denominator < 1e-9:
        return 0.5
    value = float(np.sum(first_values * second_values) / denominator)
    return float(np.clip(0.5 + 0.5 * value, 0.0, 1.0))


def _orientation_projection_descriptors(
    features: dict[str, np.ndarray],
) -> tuple[tuple[np.ndarray, ...], tuple[float, ...]]:
    """Return compact spatial descriptors whose order changes under 180 deg.

    Global colour and texture histograms are deliberately orientation
    invariant and therefore cannot decide head versus tail. These profiles
    retain where outline, edge energy, local texture and relative depth occur
    while averaging across the perpendicular axis. This makes the evidence
    tolerant of local wear, glare and small canonicalisation drift without
    relying on recipe area or a part-specific landmark.
    """
    cached = features.get("_orientation_projection_descriptors")
    cached_weights = features.get("_orientation_projection_base_weights")
    if cached is not None and cached_weights is not None:
        return tuple(cached), tuple(float(value) for value in cached_weights)

    mask = (features["mask"] > 0).astype(np.float32)
    magnitude = np.asarray(features["mag"], np.float32) * mask
    gray = np.asarray(features["gray"], np.float32)
    local_energy = np.abs(
        gray - cv2.GaussianBlur(gray, (0, 0), 4.0)
    ) * mask
    depth_support = (features["depth_valid"] > 0) & (mask > 0)
    depth_energy = np.abs(
        np.asarray(features["depth_rel"], np.float32)
    ) * depth_support.astype(np.float32)
    descriptors = (
        np.mean(mask, axis=0),
        np.mean(mask, axis=1),
        np.mean(magnitude, axis=0),
        np.mean(magnitude, axis=1),
        np.mean(local_energy, axis=0),
        np.mean(local_energy, axis=1),
        np.mean(depth_energy, axis=0),
        np.mean(depth_energy, axis=1),
    )
    # Gradient energy carries the most repeatable head-tail landmark for
    # stamped edges, holes and tabs. Shape remains independent evidence;
    # texture and depth help when the silhouette is nearly symmetric.
    base_weights = (0.15, 0.15, 0.35, 0.35, 0.20, 0.20, 0.10, 0.10)
    features["_orientation_projection_descriptors"] = descriptors
    features["_orientation_projection_base_weights"] = base_weights
    return descriptors, base_weights


def _face_spatial_descriptor(
    features: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return a scale-normalised map of learned face landmarks.

    A global histogram cannot retain *where* a hole, groove, stamped mark or
    friction patch lies. Conversely, raw pixel correlation is too brittle to
    exposure and the small canonicalisation jitter seen on stacked parts. A
    band-pass grey map keeps those temporary, recipe-taught landmarks while
    removing illumination and wear gradients.
    """
    cached = features.get("_face_spatial_descriptor")
    cached_support = features.get("_face_spatial_support")
    if cached is not None and cached_support is not None:
        return np.asarray(cached), np.asarray(cached_support, bool)

    gray = np.asarray(features["gray"], np.float32)
    mask = features["mask"] > 0
    fine = cv2.GaussianBlur(gray, (0, 0), 2.0)
    illumination = cv2.GaussianBlur(gray, (0, 0), 12.0)
    bandpass = fine - illumination
    bandpass[~mask] = 0.0
    descriptor = cv2.resize(
        bandpass, (64, 64), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    support = cv2.resize(
        mask.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST
    ) > 0
    values = descriptor[support]
    if values.size:
        descriptor -= float(np.median(values))
        descriptor /= max(float(np.std(descriptor[support])), 1e-6)
    descriptor[~support] = 0.0
    features["_face_spatial_descriptor"] = descriptor
    features["_face_spatial_support"] = support.astype(np.uint8)
    return descriptor, support


def _face_spatial_pair_similarity(
    first: dict[str, np.ndarray], second: dict[str, np.ndarray]
) -> float:
    descriptor_a, support_a = _face_spatial_descriptor(first)
    descriptor_b, support_b = _face_spatial_descriptor(second)
    support = support_a & support_b
    if np.count_nonzero(support) < 80:
        return 0.5
    values_a = descriptor_a[support].astype(np.float64)
    values_b = descriptor_b[support].astype(np.float64)
    denominator = math.sqrt(
        float(np.sum(values_a * values_a))
        * float(np.sum(values_b * values_b))
    )
    correlation = (
        float(np.sum(values_a * values_b) / denominator)
        if denominator >= 1e-9
        else 0.0
    )
    return float(np.clip(0.5 + 0.5 * correlation, 0.0, 1.0))


def _face_spatial_gallery_similarity(
    samples: list[dict[str, np.ndarray]], candidate: dict[str, np.ndarray]
) -> float:
    """Robust nearest-gallery score for spatial face evidence."""
    if not samples:
        return 0.5
    scores = sorted(
        (_face_spatial_pair_similarity(sample, candidate) for sample in samples),
        reverse=True,
    )
    return float(np.mean(scores[: min(3, len(scores))]))


def _face_spatial_calibration(
    sides: dict[str, Any],
) -> dict[str, float | int | bool]:
    """Enable spatial face evidence only after leave-one-out validation."""
    margins: list[float] = []
    correct = 0
    total = 0
    for side in SIDE_NAMES:
        same = list(sides[side].get("samples", []))
        opposite = list(
            sides["back" if side == "front" else "front"].get("samples", [])
        )
        if len(same) < 3 or len(opposite) < 3:
            continue
        for index, sample in enumerate(same):
            same_scores = sorted(
                (
                    _face_spatial_pair_similarity(sample, other)
                    for other_index, other in enumerate(same)
                    if other_index != index
                ),
                reverse=True,
            )
            cross_scores = sorted(
                (
                    _face_spatial_pair_similarity(sample, other)
                    for other in opposite
                ),
                reverse=True,
            )
            if not same_scores or not cross_scores:
                continue
            same_score = float(np.mean(same_scores[: min(3, len(same_scores))]))
            cross_score = float(np.mean(cross_scores[: min(3, len(cross_scores))]))
            margin = same_score - cross_score
            margins.append(margin)
            correct += int(margin > 0.0)
            total += 1
    accuracy = float(correct / total) if total else 0.0
    median_margin = float(np.median(margins)) if margins else 0.0
    accuracy_strength = float(np.clip((accuracy - 0.94) / 0.04, 0.0, 1.0))
    margin_strength = float(
        np.clip((median_margin - 0.03) / 0.05, 0.0, 1.0)
    )
    weight = 0.35 * accuracy_strength * margin_strength
    return {
        "enabled": bool(total >= 6 and weight >= 0.04),
        "sample_count": total,
        "leave_one_out_accuracy": accuracy,
        "median_margin": median_margin,
        "weight": weight,
    }


def _face_landmark_signature(features: dict[str, np.ndarray]) -> np.ndarray:
    """Describe compact face landmarks without assuming a particular part.

    Holes, bosses and stamped recesses form repeatable compact extrema across
    scale. Basket shadows, broad depth slopes and overall part colour do not.
    The descriptor is rotation invariant and is used only to decide whether a
    recipe has one demonstrably landmark-rich face; the actual production gate
    below still requires a spatial match to the taught photographs.
    """
    cached = features.get("_face_landmark_signature")
    if cached is not None:
        return np.asarray(cached, np.float32)
    gray = cv2.resize(
        np.asarray(features["gray"], np.float32),
        (128, 128),
        interpolation=cv2.INTER_AREA,
    )
    support = cv2.resize(
        (features["mask"] > 0).astype(np.uint8),
        (128, 128),
        interpolation=cv2.INTER_NEAREST,
    )
    support = cv2.erode(support, np.ones((5, 5), np.uint8)) > 0
    values = gray[support]
    if values.size < 80:
        signature = np.zeros(4, np.float32)
        features["_face_landmark_signature"] = signature
        return signature
    robust_scale = max(
        float(np.median(np.abs(values - np.median(values))) * 1.4826),
        5.0,
    )
    local_dark = (
        cv2.GaussianBlur(gray, (0, 0), 5.0)
        - cv2.GaussianBlur(gray, (0, 0), 2.0)
    ) / robust_scale
    binary = ((local_dark > 0.8) & support).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    compact: list[tuple[float, float]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not 10 <= area <= 500:
            continue
        ys, xs = np.where(labels == label)
        hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
        perimeter = float(cv2.arcLength(hull, True))
        circularity = float(4.0 * math.pi * area / (perimeter * perimeter + 1e-6))
        if circularity >= 0.35:
            compact.append((float(area), circularity))
    signature = np.asarray(
        [
            float(np.percentile(local_dark[support], 95)),
            float(np.percentile(local_dark[support], 99)),
            float(len(compact)),
            max((area * circularity for area, circularity in compact), default=0.0),
        ],
        np.float32,
    )
    features["_face_landmark_signature"] = signature
    return signature


def _face_landmark_calibration(
    sides: dict[str, Any], spatial_calibration: dict[str, Any]
) -> dict[str, Any]:
    """Learn a conservative one-face landmark gate from active samples."""
    spatial_by_side: dict[str, dict[str, list[float]]] = {}
    signature_medians: dict[str, list[float]] = {}
    for side in SIDE_NAMES:
        own = list(sides[side].get("samples", []))
        opposite = list(
            sides["back" if side == "front" else "front"].get("samples", [])
        )
        within: list[float] = []
        cross: list[float] = []
        for index, sample in enumerate(own):
            gallery = [
                other
                for other_index, other in enumerate(own)
                if other_index != index
            ]
            if gallery:
                within.append(_face_spatial_gallery_similarity(gallery, sample))
        for sample in opposite:
            if own:
                cross.append(_face_spatial_gallery_similarity(own, sample))
        spatial_by_side[side] = {"within": within, "cross": cross}
        signatures = [_face_landmark_signature(sample) for sample in own]
        signature_medians[side] = (
            np.median(np.asarray(signatures), axis=0).astype(float).tolist()
            if signatures
            else [0.0, 0.0, 0.0, 0.0]
        )

    front_signature = np.asarray(signature_medians["front"], np.float64)
    back_signature = np.asarray(signature_medians["back"], np.float64)
    # Compact-component count and strength are harder for broad shadows to
    # mimic than a single contrast percentile.
    front_strength = float(front_signature[2] + front_signature[3] / 40.0)
    back_strength = float(back_signature[2] + back_signature[3] / 40.0)
    landmark_side = "front" if front_strength >= back_strength else "back"
    other_side = "back" if landmark_side == "front" else "front"
    richer = max(front_strength, back_strength)
    poorer = min(front_strength, back_strength)
    values = spatial_by_side[landmark_side]
    within = values["within"]
    cross = values["cross"]
    within_p10 = float(np.percentile(within, 10)) if within else 0.0
    cross_p90 = float(np.percentile(cross, 90)) if cross else 1.0
    separation = within_p10 - cross_p90
    labelled_signatures = [
        (side, _face_landmark_signature(sample).astype(np.float64))
        for side in SIDE_NAMES
        for sample in sides[side].get("samples", [])
    ]
    signature_matrix = np.asarray(
        [signature for _, signature in labelled_signatures], np.float64
    )
    signature_mean = (
        np.mean(signature_matrix, axis=0)
        if signature_matrix.size
        else np.zeros(4, np.float64)
    )
    signature_scale = (
        np.std(signature_matrix, axis=0) + 1e-4
        if signature_matrix.size
        else np.ones(4, np.float64)
    )
    signature_centroids = {
        side: np.mean(
            np.asarray(
                [
                    signature
                    for label, signature in labelled_signatures
                    if label == side
                ],
                np.float64,
            ),
            axis=0,
        )
        for side in SIDE_NAMES
    }
    signature_centroids = {
        side: ((value - signature_mean) / signature_scale).astype(float).tolist()
        for side, value in signature_centroids.items()
    }
    landmark_p95_values = [
        float(signature[0])
        for label, signature in labelled_signatures
        if label == landmark_side
    ]
    other_p95_values = [
        float(signature[0])
        for label, signature in labelled_signatures
        if label == other_side
    ]
    landmark_p95_upper = (
        float(np.percentile(landmark_p95_values, 75))
        if landmark_p95_values
        else 0.0
    )
    other_p95_max = max(other_p95_values, default=1.0)
    landmark_contrast_threshold = float(
        other_p95_max
        + max(0.03, 0.25 * max(0.0, landmark_p95_upper - other_p95_max))
    )
    enabled = bool(
        len(within) >= 3
        and len(cross) >= 3
        and spatial_calibration.get("enabled")
        and richer >= 1.0
        and richer - poorer >= 0.75
        # Use the one-face presence gate only when the opposite face genuinely
        # lacks compact landmarks. If both faces have them, retain the existing
        # two-class matcher even when their locations differ.
        and poorer <= 0.25
        and separation >= 0.025
    )
    return {
        "enabled": enabled,
        "landmark_side": landmark_side,
        "other_side": other_side,
        "spatial_threshold": cross_p90,
        # A slightly lower boundary is allowed only when the independent
        # compact-topology classifier also selects the landmark face. This
        # covers exposure changes without admitting worn front-face texture.
        "spatial_topology_threshold": cross_p90 - 1.35 * separation,
        "within_p10": within_p10,
        "cross_p90": cross_p90,
        "separation": separation,
        "front_strength": front_strength,
        "back_strength": back_strength,
        "signature_mean": signature_mean.astype(float).tolist(),
        "signature_scale": signature_scale.astype(float).tolist(),
        "signature_centroids": signature_centroids,
        "landmark_contrast_threshold": landmark_contrast_threshold,
    }


def _face_landmark_gate_decision(
    calibration: dict[str, Any],
    landmark_score: float,
    topology_side: str,
    landmark_contrast: float,
    color_margin: float | None,
) -> tuple[bool, str, float]:
    """Fuse independent learned evidence for a landmark-rich face.

    Circular recesses and bosses do not keep a fixed grey polarity: rust,
    exposure and specular light can turn a dark taught recess into a pale ring
    in production. Spatial agreement remains the primary cue, while compact
    topology and the two independent Lab colour comparisons may conservatively
    rescue that illumination change. Threshold offsets are scaled by the
    gallery's own leave-one-out separation, not by a recipe name or layout.
    """
    landmark_side = str(calibration["landmark_side"])
    spatial_threshold = float(calibration["spatial_threshold"])
    topology_threshold = float(calibration["spatial_topology_threshold"])
    contrast_threshold = float(calibration["landmark_contrast_threshold"])
    separation = max(float(calibration.get("separation", 0.0)), 0.0)
    weak_color_margin = max(0.025, 0.50 * separation)
    strong_color_margin = max(0.060, separation)
    low_spatial_allowance = min(0.025, 0.50 * separation)
    direct_color_offset = max(0.015, 0.35 * separation)
    color_value = float(color_margin) if color_margin is not None else -1.0

    # The calibrated threshold is a P90 cross-class boundary, not a proof by
    # itself. Reject its expected high-tail false matches when both colour
    # channels actively support the smooth/rough opposite face. Missing colour
    # data keeps the historical spatial-only behaviour.
    if landmark_score >= spatial_threshold and (
        color_margin is None
        or color_value >= -weak_color_margin
        or landmark_contrast >= contrast_threshold
    ):
        return True, "sample_spatial", spatial_threshold
    if (
        topology_side == landmark_side
        and landmark_score >= topology_threshold
        and (
            landmark_contrast >= contrast_threshold
            or color_value >= weak_color_margin
        )
    ):
        return True, "topology_multimodal", topology_threshold
    # A strong ring or colour observation may lose a few spatial-correlation
    # points when the canonical crop is partially occluded. Both paths retain
    # the sample-taught topology (or a near-normal spatial match) as a guard.
    if (
        topology_side == landmark_side
        and landmark_score >= topology_threshold - low_spatial_allowance
        and (
            landmark_contrast >= contrast_threshold + 0.10
            or color_value >= strong_color_margin
        )
    ):
        return (
            True,
            "strong_topology_multimodal",
            topology_threshold - low_spatial_allowance,
        )
    if (
        landmark_score >= topology_threshold + direct_color_offset
        and color_value >= strong_color_margin
    ):
        return (
            True,
            "spatial_color_consensus",
            topology_threshold + direct_color_offset,
        )
    boundary = (
        topology_threshold
        if topology_side == landmark_side
        else spatial_threshold
    )
    return False, "landmark_absent", boundary


def _face_multichannel_tie_decision(
    calibration: dict[str, Any],
    per_side: dict[str, dict[str, Any]],
) -> tuple[str | None, float, dict[str, float]]:
    """Resolve only near-ties supported by three learned appearance cues.

    Some new recipes have too few varied samples for one spatial correlation
    channel to pass the strict production calibration. A tiny global-histogram
    fluctuation must not then overrule spatial layout, Lab colour and local
    texture when those independent channels agree. This helper deliberately
    returns no decision unless the recipe's own leave-one-out statistics and
    at least three current-frame cues support the same side.
    """
    if (
        calibration.get("enabled")
        or int(calibration.get("sample_count", 0)) < 8
        or float(calibration.get("leave_one_out_accuracy", 0.0)) < 0.75
        or float(calibration.get("median_margin", 0.0)) < 0.06
    ):
        return None, 0.0, {}

    front = per_side.get("front", {})
    back = per_side.get("back", {})
    channel_specs = (
        ("face_spatial", "face_spatial_class_score", None, 0.040),
        ("surface_color", "surface_color", "channels", 0.050),
        ("lab_histogram", "lab_histogram", "channels", 0.040),
        ("local_texture", "local_texture", "channels", 0.050),
    )
    normalized: dict[str, float] = {}
    for label, key, container, scale in channel_specs:
        front_source = front.get(container, {}) if container else front
        back_source = back.get(container, {}) if container else back
        front_value = front_source.get(key)
        back_value = back_source.get(key)
        if front_value is None or back_value is None:
            continue
        normalized[label] = float(
            np.clip((float(front_value) - float(back_value)) / scale, -1.0, 1.0)
        )
    if len(normalized) < 3:
        return None, 0.0, normalized
    values = np.asarray(list(normalized.values()), np.float64)
    consensus = float(np.median(values))
    positive_votes = int(np.count_nonzero(values >= 0.25))
    negative_votes = int(np.count_nonzero(values <= -0.25))
    if consensus >= 0.35 and positive_votes >= 3:
        return "front", consensus, normalized
    if consensus <= -0.35 and negative_votes >= 3:
        return "back", consensus, normalized
    return None, consensus, normalized


def _face_spatial_calibration_is_production_validated(
    calibration: dict[str, Any],
) -> bool:
    """Return whether a spatial face gallery is safe for direct fusion."""
    return bool(
        calibration.get("enabled")
        and int(calibration.get("sample_count", 0)) >= 12
        and float(calibration.get("leave_one_out_accuracy", 0.0)) >= 0.999
        and float(calibration.get("median_margin", 0.0)) >= 0.12
    )


def _face_topology_classification(
    calibration: dict[str, Any],
    signature: np.ndarray | list[float],
) -> tuple[str | None, dict[str, Any]]:
    """Classify rotation-invariant compact landmarks conservatively.

    Spatial face correlation and the RGB-D template channels are all affected
    by the same canonical crop. A worn smooth face can therefore make those
    channels agree on the wrong class. Compact-landmark topology is computed
    independently of landmark position and is used as a veto, never as a
    stand-alone side decision. This keeps scratches or illumination changes
    from being mistaken for a taught hole/recess layout.
    """
    try:
        values = np.asarray(signature, np.float64).reshape(-1)
        mean = np.asarray(calibration.get("signature_mean", []), np.float64)
        scale = np.asarray(calibration.get("signature_scale", []), np.float64)
        centroids = {
            side: np.asarray(
                calibration.get("signature_centroids", {}).get(side, []),
                np.float64,
            )
            for side in SIDE_NAMES
        }
    except (TypeError, ValueError):
        return None, {}
    if (
        values.size == 0
        or values.shape != mean.shape
        or values.shape != scale.shape
        or any(centroids[side].shape != values.shape for side in SIDE_NAMES)
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(scale))
    ):
        return None, {}
    normalized = (values - mean) / np.maximum(scale, 1e-4)
    distances = {
        side: float(np.linalg.norm(normalized - centroids[side]))
        for side in SIDE_NAMES
    }
    winner = min(distances, key=distances.get)
    other = "back" if winner == "front" else "front"
    margin = float(distances[other] - distances[winner])
    # The threshold uses recipe-normalised standard-deviation units, so it
    # transfers across part size, colour and camera exposure.
    reliable = bool(margin >= 0.50)
    diagnostic = {
        "evaluated": True,
        "reliable": reliable,
        "side": winner if reliable else None,
        "raw_side": winner,
        "margin": round(margin, 6),
        "distances": {
            side: round(distance, 6) for side, distance in distances.items()
        },
    }
    return (winner if reliable else None), diagnostic


def _face_ring_signature(features: dict[str, np.ndarray]) -> np.ndarray:
    """Count circular landmarks under three photometric normalisations."""
    cached = features.get("_face_ring_signature")
    if cached is not None:
        return np.asarray(cached, np.float32)
    mask = (features["mask"] > 0).astype(np.uint8) * 255
    nonzero = cv2.findNonZero(mask)
    if nonzero is None:
        signature = np.zeros(3, np.float32)
        features["_face_ring_signature"] = signature
        return signature
    x, y, width, height = cv2.boundingRect(nonzero)
    gray = np.asarray(features["gray"], np.uint8)[
        y : y + height, x : x + width
    ]
    support = mask[y : y + height, x : x + width]
    scale = 128.0 / max(width, height, 1)
    gray = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    support = cv2.resize(
        support,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    inside = support > 0
    if np.count_nonzero(inside) < 80:
        signature = np.zeros(3, np.float32)
        features["_face_ring_signature"] = signature
        return signature
    gray = gray.copy()
    gray[~inside] = int(np.median(gray[inside]))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    def count_circles(image: np.ndarray) -> int:
        blurred = cv2.GaussianBlur(image, (5, 5), 1.2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=12.0,
            param1=40.0,
            param2=20.0,
            minRadius=3,
            maxRadius=15,
        )
        if circles is None:
            return 0
        return int(
            sum(
                0 <= int(round(float(center_y))) < support.shape[0]
                and 0 <= int(round(float(center_x))) < support.shape[1]
                and support[
                    int(round(float(center_y))),
                    int(round(float(center_x))),
                ]
                > 0
                for center_x, center_y, _ in circles[0]
            )
        )

    signature = np.asarray(
        [
            count_circles(gray),
            count_circles(cv2.equalizeHist(gray)),
            count_circles(clahe.apply(gray)),
        ],
        np.float32,
    )
    features["_face_ring_signature"] = signature
    return signature


def _face_ring_count(features: dict[str, np.ndarray]) -> int:
    """Return the native-photometry component for compact diagnostics."""
    return int(round(float(_face_ring_signature(features)[0])))


def _face_morphology_calibration(
    sides: dict[str, Any],
) -> dict[str, Any]:
    """Learn a conservative ring-plus-topology consensus from samples.

    The classifier is enabled only when leave-one-out predictions from the two
    different shape summaries agree with perfect precision on enough samples
    from both faces. Disagreements abstain, which is essential for worn faces
    whose random texture happens to resemble one circular mark.
    """
    labelled = [
        (
            side,
            _face_landmark_signature(sample).astype(np.float64),
            _face_ring_signature(sample).astype(np.float64),
        )
        for side in SIDE_NAMES
        for sample in sides[side].get("samples", [])
    ]
    total = len(labelled)
    agreed = 0
    correct = 0
    correct_by_side = {side: 0 for side in SIDE_NAMES}
    for held_out, (label, signature, ring_signature) in enumerate(labelled):
        training = [
            row for index, row in enumerate(labelled) if index != held_out
        ]
        if any(sum(row[0] == side for row in training) < 2 for side in SIDE_NAMES):
            continue
        matrix = np.asarray([row[1] for row in training], np.float64)
        mean = np.mean(matrix, axis=0)
        scale = np.std(matrix, axis=0) + 1e-4
        centroids = {
            side: np.mean(
                np.asarray(
                    [
                        (row[1] - mean) / scale
                        for row in training
                        if row[0] == side
                    ],
                    np.float64,
                ),
                axis=0,
            )
            for side in SIDE_NAMES
        }
        normalized = (signature - mean) / scale
        topology_side = min(
            SIDE_NAMES,
            key=lambda side: float(
                np.linalg.norm(normalized - centroids[side])
            ),
        )
        ring_matrix = np.asarray([row[2] for row in training], np.float64)
        ring_mean = np.mean(ring_matrix, axis=0)
        ring_scale = np.std(ring_matrix, axis=0) + 1e-4
        ring_centroids = {
            side: np.mean(
                np.asarray(
                    [
                        (row[2] - ring_mean) / ring_scale
                        for row in training
                        if row[0] == side
                    ],
                    np.float64,
                ),
                axis=0,
            )
            for side in SIDE_NAMES
        }
        normalized_ring = (ring_signature - ring_mean) / ring_scale
        ring_side = min(
            SIDE_NAMES,
            key=lambda side: float(
                np.linalg.norm(normalized_ring - ring_centroids[side])
            ),
        )
        if topology_side != ring_side:
            continue
        agreed += 1
        if topology_side == label:
            correct += 1
            correct_by_side[label] += 1

    matrix = np.asarray([row[1] for row in labelled], np.float64)
    mean = np.mean(matrix, axis=0) if matrix.size else np.zeros(4, np.float64)
    scale = (
        np.std(matrix, axis=0) + 1e-4
        if matrix.size
        else np.ones(4, np.float64)
    )
    centroids = {
        side: (
            np.mean(
                np.asarray(
                    [
                        (row[1] - mean) / scale
                        for row in labelled
                        if row[0] == side
                    ],
                    np.float64,
                ),
                axis=0,
            ).astype(float).tolist()
            if any(row[0] == side for row in labelled)
            else np.zeros_like(mean).astype(float).tolist()
        )
        for side in SIDE_NAMES
    }
    ring_matrix = np.asarray([row[2] for row in labelled], np.float64)
    ring_mean = (
        np.mean(ring_matrix, axis=0)
        if ring_matrix.size
        else np.zeros(3, np.float64)
    )
    ring_scale = (
        np.std(ring_matrix, axis=0) + 1e-4
        if ring_matrix.size
        else np.ones(3, np.float64)
    )
    ring_centroids = {
        side: (
            np.mean(
                np.asarray(
                    [
                        (row[2] - ring_mean) / ring_scale
                        for row in labelled
                        if row[0] == side
                    ],
                    np.float64,
                ),
                axis=0,
            ).astype(float).tolist()
            if any(row[0] == side for row in labelled)
            else np.zeros_like(ring_mean).astype(float).tolist()
        )
        for side in SIDE_NAMES
    }
    precision = float(correct / agreed) if agreed else 0.0
    coverage = float(agreed / total) if total else 0.0
    enabled = bool(
        total >= 12
        and agreed >= 6
        and coverage >= 0.50
        and precision >= 0.999
        and all(correct_by_side[side] >= 2 for side in SIDE_NAMES)
        and float(
            np.linalg.norm(
                np.asarray(ring_centroids["front"])
                - np.asarray(ring_centroids["back"])
            )
        )
        >= 1.0
    )
    return {
        "enabled": enabled,
        "sample_count": total,
        "leave_one_out_agreement_count": agreed,
        "leave_one_out_consensus_precision": precision,
        "leave_one_out_coverage": coverage,
        "leave_one_out_correct_by_side": correct_by_side,
        "signature_mean": mean.astype(float).tolist(),
        "signature_scale": scale.astype(float).tolist(),
        "signature_centroids": centroids,
        "ring_mean": ring_mean.astype(float).tolist(),
        "ring_scale": ring_scale.astype(float).tolist(),
        "ring_centroids": ring_centroids,
    }


def _face_morphology_consensus_decision(
    calibration: dict[str, Any],
    signature: np.ndarray | list[float],
    ring_signature: np.ndarray | list[float],
) -> tuple[str | None, dict[str, Any]]:
    """Return a side only when ring count and compact topology agree."""
    if not calibration.get("enabled"):
        return None, {}
    values = np.asarray(signature, np.float64).reshape(-1)
    mean = np.asarray(calibration.get("signature_mean", []), np.float64)
    scale = np.asarray(calibration.get("signature_scale", []), np.float64)
    centroids = {
        side: np.asarray(
            calibration.get("signature_centroids", {}).get(side, []),
            np.float64,
        )
        for side in SIDE_NAMES
    }
    if (
        values.shape != mean.shape
        or values.shape != scale.shape
        or any(centroids[side].shape != values.shape for side in SIDE_NAMES)
    ):
        return None, {}
    normalized = (values - mean) / np.maximum(scale, 1e-4)
    topology_distances = {
        side: float(np.linalg.norm(normalized - centroids[side]))
        for side in SIDE_NAMES
    }
    topology_side = min(topology_distances, key=topology_distances.get)
    ring_values = np.asarray(ring_signature, np.float64).reshape(-1)
    ring_mean = np.asarray(calibration.get("ring_mean", []), np.float64)
    ring_scale = np.asarray(calibration.get("ring_scale", []), np.float64)
    ring_centroids = {
        side: np.asarray(
            calibration.get("ring_centroids", {}).get(side, []),
            np.float64,
        )
        for side in SIDE_NAMES
    }
    if (
        ring_values.shape != ring_mean.shape
        or ring_values.shape != ring_scale.shape
        or any(
            ring_centroids[side].shape != ring_values.shape
            for side in SIDE_NAMES
        )
    ):
        return None, {}
    normalized_ring = (ring_values - ring_mean) / np.maximum(ring_scale, 1e-4)
    ring_distances = {
        side: float(np.linalg.norm(normalized_ring - ring_centroids[side]))
        for side in SIDE_NAMES
    }
    ring_side = min(ring_distances, key=ring_distances.get)
    agreed = bool(topology_side == ring_side)
    diagnostic = {
        "evaluated": True,
        "applied": agreed,
        "side": topology_side if agreed else None,
        "topology_side": topology_side,
        "ring_side": ring_side,
        "ring_signature": ring_values.astype(float).tolist(),
        "topology_distances": {
            side: round(value, 6)
            for side, value in topology_distances.items()
        },
        "ring_distances": {
            side: round(value, 6) for side, value in ring_distances.items()
        },
    }
    return (topology_side if agreed else None), diagnostic


def _validated_face_spatial_consensus_decision(
    calibration: dict[str, Any],
    per_side: dict[str, dict[str, Any]],
) -> tuple[str | None, dict[str, Any]]:
    """Resolve a near tie using sample-proven face layout and RGB-D structure.

    This is deliberately stricter than the ordinary face matcher. It is only
    available to galleries with enough independent examples, perfect
    leave-one-out separation and a wide learned margin. The current instance
    must then show either a large spatial-layout gap plus two structural votes,
    or a moderate spatial gap reinforced by all three RGB-D structural votes.
    Thus a colour/exposure shift cannot turn this into a recipe- or
    layout-specific override.
    """
    if not _face_spatial_calibration_is_production_validated(calibration):
        return None, {}
    front = per_side.get("front", {})
    back = per_side.get("back", {})
    front_spatial = front.get("face_spatial_class_score")
    back_spatial = back.get("face_spatial_class_score")
    if front_spatial is None or back_spatial is None:
        return None, {}
    spatial_delta = float(front_spatial) - float(back_spatial)
    winner = "front" if spatial_delta > 0.0 else "back"
    winner_sign = 1.0 if winner == "front" else -1.0
    topology_side = front.get("face_morphology_side")
    topology_margin = float(front.get("face_topology_margin", 0.0))
    topology_agrees = bool(topology_side == winner)
    structural_deltas: dict[str, float] = {}
    for channel in (
        "discriminative_gradient",
        "relative_depth",
        "pointcloud_surface",
    ):
        front_value = front.get("channels", {}).get(channel)
        back_value = back.get("channels", {}).get(channel)
        if front_value is not None and back_value is not None:
            structural_deltas[channel] = float(front_value) - float(back_value)
    signed_support = [
        winner_sign * value for value in structural_deltas.values()
    ]
    support_votes = sum(value >= 0.04 for value in signed_support)
    support_median = (
        float(np.median(signed_support)) if signed_support else 0.0
    )
    support_minimum = min(signed_support) if signed_support else 0.0
    base_gap = abs(
        float(front.get("side_decision_score", 0.0))
        - float(back.get("side_decision_score", 0.0))
    )
    required_spatial_gap = max(
        0.10, 0.50 * float(calibration.get("median_margin", 0.0))
    )
    strong_spatial_consensus = bool(
        abs(spatial_delta) >= required_spatial_gap
        and len(signed_support) >= 2
        and support_votes >= 2
        and support_median >= 0.06
    )
    reinforced_moderate_consensus = bool(
        abs(spatial_delta) >= 0.06
        and len(signed_support) >= 3
        and support_votes >= 3
        and support_median >= 0.10
        and support_minimum >= 0.055
    )
    full_rgbd_structural_consensus = bool(
        abs(spatial_delta) >= 0.06
        and len(signed_support) >= 3
        and support_votes >= 3
        and support_median >= 0.07
        and support_minimum >= 0.06
    )
    applied = bool(
        topology_agrees
        and (
            full_rgbd_structural_consensus
            or (
                base_gap <= 0.04
                and (strong_spatial_consensus or reinforced_moderate_consensus)
            )
        )
    )
    diagnostic = {
        "evaluated": True,
        "applied": applied,
        "side": winner if applied else None,
        "base_gap": round(base_gap, 6),
        "spatial_delta": round(spatial_delta, 6),
        "required_spatial_gap": round(required_spatial_gap, 6),
        "structural_deltas": {
            name: round(value, 6)
            for name, value in structural_deltas.items()
        },
        "support_votes": support_votes,
        "support_median": round(support_median, 6),
        "support_minimum": round(support_minimum, 6),
        "topology_side": topology_side,
        "topology_margin": round(topology_margin, 6),
        "topology_agrees": topology_agrees,
        "evidence_mode": (
            "full_rgbd_structural"
            if applied and full_rgbd_structural_consensus
            else "strong_spatial"
            if applied and strong_spatial_consensus
            else "moderate_spatial_three_rgbd"
            if applied and reinforced_moderate_consensus
            else None
        ),
    }
    return (winner if applied else None), diagnostic


def _prefer_source_outline_semantics(
    primary: dict[str, Any],
    source_outline: dict[str, Any],
    calibration: dict[str, Any],
    expansion_ratio: float,
) -> bool:
    """Let a modest source-supported outline resolve an unstable face crop.

    Fast instance masks can contract around specular or low-depth-contrast
    faces. That contraction changes the canonical crop enough to turn a
    correct near-tie into the opposite side. A second match is authoritative
    only when the recipe has sample-proven (but not yet production-enabled)
    face separation, the outline adds a small amount of support, and the
    larger crop both changes the side and materially improves absolute and
    relative evidence. Strong primary decisions are never reconsidered.
    """
    if (
        calibration.get("enabled")
        or int(calibration.get("sample_count", 0)) < 8
        or float(calibration.get("leave_one_out_accuracy", 0.0)) < 0.75
        or float(calibration.get("median_margin", 0.0)) < 0.06
        or not 1.05 <= float(expansion_ratio) <= 1.35
    ):
        return False
    if float(primary.get("side_margin", 1.0)) > 0.01:
        return False
    if source_outline.get("best_side") == primary.get("best_side"):
        return False
    if float(source_outline.get("side_margin", 0.0)) < 0.01:
        return False
    return bool(
        float(source_outline.get("score", 0.0))
        >= float(primary.get("score", 0.0)) + 0.02
    )


def _orientation_projection_similarity(
    samples: list[dict[str, np.ndarray]],
    candidate: dict[str, np.ndarray],
) -> tuple[float, float, dict[str, float]]:
    """Robustly compare a candidate with a same-side directional gallery.

    Each enrollment profile weights itself by its measured dissimilarity to
    its own reversal. A symmetric channel contributes zero instead of adding
    noise to a 0/180 decision. The gallery median prevents one dirty, worn or
    poorly exposed enrollment image from controlling the result.
    """
    if not samples:
        return 0.5, 0.0, {}
    candidate_descriptors, _ = _orientation_projection_descriptors(candidate)
    sample_scores: list[float] = []
    sample_reliabilities: list[float] = []
    channel_scores: list[list[float]] = []
    channel_names = (
        "mask_x",
        "mask_y",
        "gradient_x",
        "gradient_y",
        "texture_x",
        "texture_y",
        "depth_x",
        "depth_y",
    )
    for sample in samples:
        sample_descriptors, base_weights = _orientation_projection_descriptors(
            sample
        )
        similarities: list[float] = []
        weights: list[float] = []
        for reference, current, base_weight in zip(
            sample_descriptors, candidate_descriptors, base_weights
        ):
            similarity = _profile_correlation(reference, current)
            separability = max(
                0.0,
                1.0 - _profile_correlation(reference, reference[::-1]),
            )
            similarities.append(similarity)
            weights.append(float(base_weight) * separability)
        total_weight = float(sum(weights))
        sample_scores.append(
            float(np.average(similarities, weights=weights))
            if total_weight > 1e-8
            else 0.5
        )
        sample_reliabilities.append(
            total_weight / max(float(sum(base_weights)), 1e-8)
        )
        channel_scores.append(similarities)
    score = float(np.median(sample_scores))
    reliability = float(np.median(sample_reliabilities))
    medians = np.median(np.asarray(channel_scores, np.float64), axis=0)
    channels = {
        name: round(float(value), 6)
        for name, value in zip(channel_names, medians)
    }
    channels["gallery_median"] = round(score, 6)
    channels["observable_reliability"] = round(reliability, 6)
    return score, reliability, channels


def _orientation_silhouette_model(
    samples: list[dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Learn only repeatable signed head-tail silhouette evidence."""
    if not samples:
        return None
    cached = samples[0].get("_orientation_silhouette_model")
    if cached is not None:
        return cached
    masks = np.stack(
        [(sample["mask"] > 0).astype(np.float32) for sample in samples]
    )
    reference = np.median(masks, axis=0).astype(np.float32)
    signed = reference - reference[::-1, ::-1]
    support = np.abs(signed) >= 0.25
    foreground = (reference > 0.25) | (reference[::-1, ::-1] > 0.25)
    reliability = float(
        np.count_nonzero(support) / max(np.count_nonzero(foreground), 1)
    )
    model = (reference, support, reliability)
    samples[0]["_orientation_silhouette_model"] = model
    return model


def _orientation_silhouette_similarity(
    samples: list[dict[str, np.ndarray]],
    candidate: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Compare signed asymmetric silhouette regions, not total mask area."""
    model = _orientation_silhouette_model(samples)
    if model is None:
        return 0.5, 0.0
    reference, support, reliability = model
    if np.count_nonzero(support) < 20:
        return 0.5, reliability
    candidate_mask = (candidate["mask"] > 0).astype(np.float32)
    reference_signed = reference - reference[::-1, ::-1]
    candidate_signed = candidate_mask - candidate_mask[::-1, ::-1]
    first = reference_signed[support].astype(np.float64)
    second = candidate_signed[support].astype(np.float64)
    denominator = math.sqrt(
        float(np.sum(first * first)) * float(np.sum(second * second))
    )
    signed_correlation = (
        float(np.sum(first * second) / denominator)
        if denominator >= 1e-9
        else 0.0
    )
    signed_score = float(
        np.clip(0.5 + 0.5 * signed_correlation, 0.0, 1.0)
    )
    occupancy_score = float(
        np.mean(
            (reference[support] >= 0.5) == (candidate_mask[support] > 0)
        )
    )
    return float(
        0.75 * signed_score + 0.25 * occupancy_score
    ), reliability


def _orientation_landmark_moments(
    features: dict[str, np.ndarray],
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """Locate coarse learned landmarks without naming a part or feature."""
    cached = features.get("_orientation_landmark_moments")
    cached_weights = features.get("_orientation_landmark_base_weights")
    if cached is not None and cached_weights is not None:
        return tuple(cached), tuple(float(value) for value in cached_weights)
    mask = features["mask"] > 0
    height, width = mask.shape
    yy, xx = np.indices(mask.shape, np.float32)
    xx = (xx - (width - 1) * 0.5) / max(width * 0.5, 1.0)
    yy = (yy - (height - 1) * 0.5) / max(height * 0.5, 1.0)
    gray = np.asarray(features["gray"], np.float32)
    gray_values = gray[mask]
    low, high = (
        np.percentile(gray_values, [20, 80])
        if gray_values.size
        else (0.0, 255.0)
    )
    local = np.abs(
        gray - cv2.GaussianBlur(gray, (0, 0), 4.0)
    )
    depth = np.asarray(features["depth_rel"], np.float32)
    depth_valid = features["depth_valid"] > 0
    planes = (
        np.maximum(float(low) - gray, 0.0) * mask,
        np.maximum(gray - float(high), 0.0) * mask,
        np.asarray(features["mag"], np.float32) * mask,
        local * mask,
        np.maximum(depth, 0.0) * depth_valid,
        np.maximum(-depth, 0.0) * depth_valid,
        mask.astype(np.float32),
    )
    moments: list[tuple[float, float]] = []
    for plane in planes:
        total = float(np.sum(plane))
        moments.append(
            (
                float(np.sum(plane * xx) / max(total, 1e-8)),
                float(np.sum(plane * yy) / max(total, 1e-8)),
            )
        )
    base_weights = (0.30, 0.15, 0.25, 0.15, 0.05, 0.05, 0.05)
    result = tuple(moments)
    features["_orientation_landmark_moments"] = result
    features["_orientation_landmark_base_weights"] = base_weights
    return result, base_weights


def _orientation_landmark_similarity(
    samples: list[dict[str, np.ndarray]],
    candidate: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Compare learned dark/bright/edge/depth landmark centroids.

    A 180-degree turn reverses every non-central centroid. Channels whose
    enrollment centroid is near the centre receive almost no weight, so a
    visually symmetric surface cannot manufacture head-tail confidence.
    """
    if not samples:
        return 0.5, 0.0
    candidate_moments, _ = _orientation_landmark_moments(candidate)
    scores: list[float] = []
    reliabilities: list[float] = []
    for sample in samples:
        sample_moments, base_weights = _orientation_landmark_moments(sample)
        similarities: list[float] = []
        weights: list[float] = []
        for reference, current, base_weight in zip(
            sample_moments, candidate_moments, base_weights
        ):
            reference_norm = math.hypot(*reference)
            current_norm = math.hypot(*current)
            cosine = (
                (reference[0] * current[0] + reference[1] * current[1])
                / max(reference_norm * current_norm, 1e-9)
            )
            similarities.append(float(np.clip(0.5 + 0.5 * cosine, 0.0, 1.0)))
            weights.append(
                float(base_weight) * min(reference_norm / 0.08, 1.0)
            )
        total_weight = float(sum(weights))
        scores.append(
            float(np.average(similarities, weights=weights))
            if total_weight > 1e-8
            else 0.5
        )
        reliabilities.append(
            total_weight / max(float(sum(base_weights)), 1e-8)
        )
    return float(np.median(scores)), float(np.median(reliabilities))


def _pointcloud_surface_similarity(
    template: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    valid: np.ndarray,
) -> float | None:
    if not all(
        name in template and name in candidate
        for name in ("surface_residual", "surface_valid")
    ):
        return None
    support = (
        np.asarray(valid, bool)
        & (template["surface_valid"] > 0)
        & (candidate["surface_valid"] > 0)
    )
    support = cv2.erode(support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(support) < 150:
        return None
    first = template["surface_residual"][support].astype(np.float64)
    second = candidate["surface_residual"][support].astype(np.float64)
    first -= np.median(first)
    second -= np.median(second)
    rmse = float(np.sqrt(np.mean(np.square(first - second))))
    correlation = _correlation(
        template["surface_residual"], candidate["surface_residual"], support
    )
    return float(0.55 * math.exp(-rmse / 3.0) + 0.45 * correlation)


def compare_features(
    template: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    discriminative: np.ndarray,
    size_score: float,
    shape_mask: np.ndarray | None = None,
    *,
    compute_appearance: bool = True,
    pointcloud_surface_weight: float = 0.0,
    shape_metric_cache: dict[Any, tuple[float, float]] | None = None,
    shape_metric_key: Any = None,
) -> tuple[float, dict[str, float]]:
    mask_a = template["mask"] > 0
    shape_a = shape_mask > 0 if shape_mask is not None else mask_a
    mask_b = candidate["mask"] > 0
    overlap = mask_a & mask_b
    cached_shape = (
        shape_metric_cache.get(shape_metric_key)
        if shape_metric_cache is not None and shape_metric_key is not None
        else None
    )
    if cached_shape is None:
        shape_union = shape_a | mask_b
        shape_overlap = shape_a & mask_b
        iou = float(
            np.count_nonzero(shape_overlap)
            / max(1, np.count_nonzero(shape_union))
        )
        chamfer = (
            _feature_edge_chamfer(template, candidate)
            if shape_mask is None
            else _edge_chamfer(
                shape_a.astype(np.uint8) * 255, candidate["mask"]
            )
        )
        if shape_metric_cache is not None and shape_metric_key is not None:
            shape_metric_cache[shape_metric_key] = (iou, chamfer)
    else:
        iou, chamfer = cached_shape
    stability = template.get("stability")
    stable = stability >= 0.18 if stability is not None else np.ones_like(mask_a, bool)
    disc = (discriminative > 0) & stable
    gradient_valid = overlap & disc & ((template["mag"] > 0.04) | (candidate["mag"] > 0.04))
    if np.count_nonzero(gradient_valid) >= 100:
        weights = np.sqrt(np.maximum(template["mag"] * candidate["mag"], 0))[gradient_valid]
        cosine = (template["ux"] * candidate["ux"] + template["uy"] * candidate["uy"])[gradient_valid]
        orientation = float(np.sum(((cosine + 1) * 0.5) * weights) / max(float(np.sum(weights)), 1e-6))
        magnitude = _correlation(template["mag"], candidate["mag"], gradient_valid)
        gray = _correlation(template["gray"], candidate["gray"], overlap & disc)
        gradient = 0.5 * orientation + 0.3 * magnitude + 0.2 * gray
    else:
        gradient = 0.35
    depth_valid = overlap & (template["depth_valid"] > 0) & (candidate["depth_valid"] > 0)
    if np.count_nonzero(depth_valid) >= 150:
        da = template["depth_rel"][depth_valid]
        db = candidate["depth_rel"][depth_valid]
        da = da - np.median(da)
        db = db - np.median(db)
        rmse = float(np.sqrt(np.mean(np.square(da - db))))
        depth_score = float(math.exp(-rmse / 5.0))
    else:
        depth_score = 0.5
    surface_score = (
        _pointcloud_surface_similarity(template, candidate, overlap & stable)
        if pointcloud_surface_weight > 0
        else None
    )
    surface_weight = float(
        np.clip(pointcloud_surface_weight if surface_score is not None else 0.0, 0.0, 0.12)
    )
    has_lab = all(
        name in template and name in candidate for name in ("lab_l", "lab_a", "lab_b")
    )
    color_score: float | None = None
    color_valid = overlap & disc
    if has_lab and np.count_nonzero(color_valid) >= 150:
        delta_e = np.sqrt(
            np.square(template["lab_l"][color_valid] - candidate["lab_l"][color_valid])
            + np.square(template["lab_a"][color_valid] - candidate["lab_a"][color_valid])
            + np.square(template["lab_b"][color_valid] - candidate["lab_b"][color_valid])
        )
        # Median Delta-E is deliberately tolerant of local dirt and specular
        # highlights while retaining the strong metal/friction colour cue.
        color_score = float(math.exp(-float(np.median(delta_e)) / 35.0))
    if color_score is None:
        score = (
            0.20 * iou
            + 0.18 * chamfer
            + 0.40 * gradient
            + 0.12 * depth_score
            + 0.10 * size_score
        )
    else:
        score = (
            0.17 * iou
            + 0.15 * chamfer
            + 0.30 * gradient
            + 0.18 * color_score
            + 0.10 * depth_score
            + 0.10 * size_score
        )
    structural_channels = {
        "total": round(float(score), 6),
        "silhouette_iou": round(iou, 6),
        "contour_chamfer": round(chamfer, 6),
        "discriminative_gradient": round(float(gradient), 6),
        "surface_color": round(color_score, 6) if color_score is not None else None,
        "relative_depth": round(depth_score, 6),
        "pointcloud_surface": (
            round(surface_score, 6) if surface_score is not None else None
        ),
        "pointcloud_surface_weight": round(surface_weight, 6),
        "physical_size": round(float(size_score), 6),
    }
    # Coarse pose search only ranks rigid geometry/gradient evidence.  Computing
    # LBP and three Lab histograms for every trial angle used to dominate dense
    # bin latency even though those values were discarded.  Full appearance is
    # still evaluated for both final 180-degree hypotheses and every gallery
    # sample before making the side decision.
    if not compute_appearance:
        return float(score), {
            **structural_channels,
            "image_appearance": round(float(score), 6),
            "texture_lbp": None,
            "texture_lbp_raw": None,
            "local_texture": None,
            "lab_histogram": None,
        }

    appearance_valid = overlap & stable
    appearance_valid = cv2.erode(
        appearance_valid.astype(np.uint8), np.ones((5, 5), np.uint8)
    ) > 0
    lbp_support = _lbp_support(appearance_valid)
    texture_raw = _histogram_bhattacharyya(
        _cached_lbp_histogram(template, appearance_valid, support=lbp_support),
        _cached_lbp_histogram(candidate, appearance_valid, support=lbp_support),
    )
    # LBP histograms are naturally close to one; expand the useful operating
    # interval so a 1–2% texture difference can influence front/back ranking.
    texture_score = float(np.clip((texture_raw - 0.90) / 0.10, 0.0, 1.0))
    _prepare_comparison_cache(template)
    _prepare_comparison_cache(candidate)
    template_local = template["_gray_local"]
    candidate_local = candidate["_gray_local"]
    local_texture = _correlation(template_local, candidate_local, appearance_valid)
    # Both appearance branches use identical Lab planes and support. Reuse
    # only within this call: never retain scores across samples or angles.
    lab_scores = _lab_histogram_scores(template, candidate, appearance_valid)
    lab_histogram = float(np.mean(lab_scores)) if lab_scores is not None else None
    dense_global_appearance = _dense_global_appearance_similarity(
        template,
        candidate,
        appearance_valid,
        texture_raw,
        lab_scores=lab_scores,
    )
    robust_color = color_score
    if lab_histogram is not None:
        robust_color = (
            0.6 * color_score + 0.4 * lab_histogram
            if color_score is not None
            else lab_histogram
        )
    if robust_color is None:
        if surface_weight <= 0:
            appearance_score = (
                0.55 * texture_score
                + 0.15 * local_texture
                + 0.20 * gradient
                + 0.10 * depth_score
            )
        else:
            base_appearance = (
                0.55 * texture_score
                + 0.15 * local_texture
                + 0.20 * gradient
                + 0.10 * depth_score
            )
            appearance_score = (
                (1.0 - surface_weight) * base_appearance
                + surface_weight * surface_score
            )
    else:
        if surface_weight <= 0:
            appearance_score = (
                0.55 * texture_score
                + 0.12 * local_texture
                + 0.10 * gradient
                + 0.17 * robust_color
                + 0.06 * depth_score
            )
        else:
            base_appearance = (
                0.55 * texture_score
                + 0.12 * local_texture
                + 0.10 * gradient
                + 0.17 * robust_color
                + 0.06 * depth_score
            )
            appearance_score = (
                (1.0 - surface_weight) * base_appearance
                + surface_weight * surface_score
            )
    channels = {
        **structural_channels,
        "image_appearance": round(float(appearance_score), 6),
        "texture_lbp": round(texture_score, 6),
        "texture_lbp_raw": round(texture_raw, 6),
        "local_texture": round(local_texture, 6),
        "lab_histogram": round(lab_histogram, 6) if lab_histogram is not None else None,
        "dense_global_appearance": (
            round(dense_global_appearance, 6)
            if dense_global_appearance is not None
            else None
        ),
    }
    return float(score), channels


def _size_similarity(candidate_size: tuple[float, float] | None, side_meta: dict[str, Any]) -> float:
    expected = side_meta.get("size_major_mm"), side_meta.get("size_minor_mm")
    if candidate_size is None or not all(value and value > 0 for value in expected):
        return 0.6
    actual = sorted(candidate_size, reverse=True)
    target = sorted([float(expected[0]), float(expected[1])], reverse=True)
    errors = [abs(math.log(max(a, 1e-3) / max(b, 1e-3))) for a, b in zip(actual, target)]
    return float(math.exp(-sum(errors) / 0.45))


def _angle_candidates(base: float) -> list[float]:
    # A partially occluded or imperfectly segmented contour can move its PCA axis
    # by tens of degrees.  Search a wider rigid neighborhood while still avoiding
    # the unconstrained affine warps that destabilised the previous system.
    coarse = [
        wrap_360(base + half + offset)
        for half in (0.0, 180.0)
        for offset in range(-40, 41, 10)
    ]
    # Stable order without duplicate 0/360 values.
    return list(dict.fromkeys(round(value, 6) for value in coarse))


def match_instance(
    color: np.ndarray,
    depth_mm: np.ndarray,
    xyz_mm: np.ndarray,
    mask: np.ndarray,
    recipe: dict[str, Any],
    *,
    table_zero_image_deg: float = 0.0,
    min_score: float = 0.3,
    min_margin: float = 0.005,
    trusted_complete_outline_pose: bool = False,
    gallery_threads_override: int | None = None,
) -> dict[str, Any]:
    dense_rgbd_v2 = (
        str(recipe["manifest"].get("recognition_profile", "legacy_v1"))
        == RECOGNITION_PROFILE_DENSE_RGBD_V2
    )
    pca_angle, pca_ratio = mask_pca_angle(mask)
    candidate_size = physical_size_mm(xyz_mm, mask)
    nonzero = cv2.findNonZero(mask)
    if nonzero is None:
        raise ValueError("实例掩码有效像素不足")
    crop_x, crop_y, crop_w, crop_h = cv2.boundingRect(nonzero)
    padding = 2
    x0 = max(0, crop_x - padding)
    y0 = max(0, crop_y - padding)
    x1 = min(mask.shape[1], crop_x + crop_w + padding)
    y1 = min(mask.shape[0], crop_y + crop_h + padding)
    match_color = color[y0:y1, x0:x1]
    match_depth = depth_mm[y0:y1, x0:x1]
    match_xyz = xyz_mm[y0:y1, x0:x1]
    match_mask = mask[y0:y1, x0:x1]
    pointcloud_surface_weight = float(recipe.get("pointcloud_surface_weight", 0.0))
    pointcloud_template_available = pointcloud_surface_weight > 0 and any(
        all(
            name in recipe["sides"][side]["features"]
            for name in ("surface_residual", "surface_valid")
        )
        for side in SIDE_NAMES
    )
    if pointcloud_template_available:
        match_surface, match_surface_valid = pointcloud_surface_residual(
            match_xyz, match_mask
        )
    else:
        match_surface = np.zeros(match_mask.shape, np.float32)
        match_surface_valid = np.zeros(match_mask.shape, np.uint8)
    lab = cv2.cvtColor(match_color, cv2.COLOR_BGR2LAB)
    color_support = cv2.erode(match_mask, np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(color_support) < 100:
        color_support = match_mask > 0
    surface_lab_median = {
        "l": round(float(np.median(lab[:, :, 0][color_support])), 3),
        "a": round(float(np.median(lab[:, :, 1][color_support])), 3),
        "b": round(float(np.median(lab[:, :, 2][color_support])), 3),
    }
    # Ring topology is rotation invariant. Measure it once on the native crop
    # so affine canonicalisation cannot blur a small taught hole away.
    morphology_runtime_enabled = bool(
        recipe.get("face_morphology_calibration", {}).get("enabled")
    )
    raw_face_ring_signature = (
        _face_ring_signature(
            {
                "gray": cv2.cvtColor(match_color, cv2.COLOR_BGR2GRAY),
                "mask": match_mask,
            }
        )
        if morphology_runtime_enabled
        else np.zeros(3, np.float32)
    )
    raw_face_ring_count = int(round(float(raw_face_ring_signature[0])))
    majors = [
        float(recipe["sides"][name]["meta"]["size_major_mm"])
        for name in SIDE_NAMES
        if recipe["sides"][name]["meta"].get("size_major_mm")
    ]
    minors = [
        float(recipe["sides"][name]["meta"]["size_minor_mm"])
        for name in SIDE_NAMES
        if recipe["sides"][name]["meta"].get("size_minor_mm")
    ]
    common_size_meta = {
        "size_major_mm": float(np.median(majors)) if majors else None,
        "size_minor_mm": float(np.median(minors)) if minors else None,
    }
    # Physical dimensions identify the recipe, not the face.  A shared size
    # score prevents imperfect front/back enrollment masks from biasing side.
    common_size_score = _size_similarity(candidate_size, common_size_meta)
    per_side: dict[str, Any] = {}
    best_records: list[dict[str, Any]] = []
    feature_cache: dict[float, dict[str, np.ndarray]] = {}
    shape_metric_cache: dict[Any, tuple[float, float]] = {}
    trusted_offsets = [
        float(recipe["sides"][name]["meta"]["pca_axis_offset_deg"])
        for name in SIDE_NAMES
    ]
    trusted_offset_vectors = np.exp(
        2j * np.radians(np.asarray(trusted_offsets, np.float64))
    )
    trusted_common_pca_offset = float(
        0.5
        * np.degrees(
            np.angle(np.mean(trusted_offset_vectors))
        )
    )
    # A process worker is already one unit of outer parallelism. Nested angle
    # and gallery pools multiply that unit by 4-8 and caused the Web path to
    # expand to dozens of runnable threads, turning a 5 s recognition into
    # 20-30 s under real load. Keep the standalone matcher configurable while
    # making process workers strictly single-level.
    nested_threads = not _MATCH_WORKER_MODE
    allow_worker_gallery = bool(
        _MATCH_WORKER_MODE
        and os.environ.get("PART_POSE_WORKER_GALLERY_THREADS", "1") != "1"
    )
    if _MATCH_WORKER_MODE and gallery_threads_override is not None:
        gallery_threads = max(1, int(gallery_threads_override))
    else:
        gallery_threads = max(
            1,
            int(
                os.environ.get(
                    "PART_POSE_WORKER_GALLERY_THREADS"
                    if _MATCH_WORKER_MODE
                    else "PART_POSE_GALLERY_THREADS",
                    "1",
                )
            )
            if (nested_threads or allow_worker_gallery)
            else 1,
        )
    gallery_executor = (
        ThreadPoolExecutor(max_workers=gallery_threads)
        if gallery_threads > 1
        else None
    )
    angle_threads = max(
        1,
        int(os.environ.get("PART_POSE_ANGLE_THREADS", "1"))
        if nested_threads
        else 1,
    )
    angle_executor = (
        ThreadPoolExecutor(max_workers=angle_threads)
        if angle_threads > 1
        else None
    )

    def features_for(angle: float) -> dict[str, np.ndarray]:
        key = round(wrap_360(angle), 6)
        if key not in feature_cache:
            feature_cache[key] = feature_planes(
                canonicalize(
                    match_color,
                    match_depth,
                    match_mask,
                    key,
                    surface_residual_mm=(match_surface if pointcloud_template_available else None),
                    surface_valid=(match_surface_valid if pointcloud_template_available else None),
                )
            )
        return feature_cache[key]

    for side in SIDE_NAMES:
        bundle = recipe["sides"][side]
        template = bundle["features"]
        meta = bundle["meta"]
        size_score = common_size_score
        # Once the current contour has independently passed the RGB-D taught
        # outline gate, its PCA axis is common to both faces. Front/back
        # enrollment offsets can differ by 180 degrees even though that is the
        # same axial line. Use their axial circular mean so both sides reuse
        # exactly the same canonical feature planes; the two head-tail
        # directions still compete below with full gallery evidence.
        base = pca_angle - float(
            trusted_common_pca_offset
            if trusted_complete_outline_pose
            else meta["pca_axis_offset_deg"]
        )
        side_best: dict[str, Any] | None = None

        aggregate_cache: dict[float, tuple[float, dict[str, float]]] = {}
        pose_cache: dict[float, tuple[float, dict[str, float]]] = {}

        def aggregate_for(angle: float) -> tuple[float, dict[str, float]]:
            key = round(wrap_360(angle), 6)
            if key not in aggregate_cache:
                aggregate_cache[key] = compare_features(
                    template,
                    features_for(key),
                    recipe["discriminative"],
                    size_score,
                    recipe.get("common_mask"),
                    pointcloud_surface_weight=float(
                        recipe.get("pointcloud_surface_weight", 0.0)
                    ),
                    shape_metric_cache=shape_metric_cache,
                    shape_metric_key=("common", key),
                )
            return aggregate_cache[key]

        def pose_for(angle: float) -> tuple[float, dict[str, float]]:
            key = round(wrap_360(angle), 6)
            if key not in pose_cache:
                # Pose uses this face's own asymmetric outline.  The final
                # front/back score still uses the common outline so imperfect
                # enrollment masks cannot bias the business side label.
                pose_cache[key] = compare_features(
                    template,
                    features_for(key),
                    recipe["discriminative"],
                    size_score,
                    None,
                    compute_appearance=False,
                    pointcloud_surface_weight=0.0,
                    shape_metric_cache=shape_metric_cache,
                    shape_metric_key=(side, key),
                )
            return pose_cache[key]

        def evaluate(angle: float, *, include_gallery: bool) -> dict[str, Any]:
            angle = wrap_360(angle)
            features = features_for(angle)
            if not include_gallery:
                pose_score, pose_channels = pose_for(angle)
                channels = dict(pose_channels)
                channels["aggregate"] = round(float(pose_score), 6)
                channels["gallery_best"] = None
                channels["gallery_count"] = 0
                channels["total"] = round(float(pose_score), 6)
                return {
                    "side": side,
                    "angle_image_deg": angle,
                    "score": pose_score,
                    "appearance_score": float(channels.get("image_appearance", pose_score)),
                    "channels": channels,
                }
            aggregate_score, channels = aggregate_for(angle)
            channels = dict(channels)
            def compare_gallery_sample(
                sample: dict[str, np.ndarray],
            ) -> tuple[float, dict[str, float]]:
                return compare_features(
                    sample,
                    features,
                    recipe["discriminative"],
                    size_score,
                    recipe.get("common_mask"),
                    pointcloud_surface_weight=float(
                        recipe.get("pointcloud_surface_weight", 0.0)
                    ),
                    shape_metric_cache=shape_metric_cache,
                    shape_metric_key=("common", round(wrap_360(angle), 6)),
                )
            samples = bundle.get("samples", [])
            if gallery_executor is not None and samples:
                # Worker threads only read these two candidate caches. Build
                # them once on the calling thread so scheduling cannot race on
                # lazy dictionary writes.
                _prepare_comparison_cache(features)
                _feature_edge_data(features)
            gallery_comparisons = (
                list(gallery_executor.map(compare_gallery_sample, samples))
                if gallery_executor is not None and len(samples) > 1
                else [compare_gallery_sample(sample) for sample in samples]
            )
            projection_score, projection_reliability, projection_channels = (
                _orientation_projection_similarity(samples, features)
            )
            silhouette_score, silhouette_reliability = (
                _orientation_silhouette_similarity(samples, features)
            )
            landmark_score, landmark_reliability = (
                _orientation_landmark_similarity(samples, features)
            )
            gallery_scores = [comparison[0] for comparison in gallery_comparisons]
            gallery_best = max(gallery_scores, default=aggregate_score)
            score = 0.72 * aggregate_score + 0.28 * gallery_best
            aggregate_appearance = float(channels.get("image_appearance", aggregate_score))
            gallery_appearance_values = sorted(
                (
                    float(comparison[1].get("image_appearance", comparison[0]))
                    for comparison in gallery_comparisons
                ),
                reverse=True,
            )
            gallery_top_count = min(2, len(gallery_appearance_values))
            gallery_appearance = (
                float(np.mean(gallery_appearance_values[:gallery_top_count]))
                if gallery_top_count
                else aggregate_appearance
            )
            appearance_score = 0.48 * aggregate_appearance + 0.52 * gallery_appearance
            gallery_global_values = sorted(
                (
                    float(comparison[1]["dense_global_appearance"])
                    for comparison in gallery_comparisons
                    if comparison[1].get("dense_global_appearance") is not None
                ),
                reverse=True,
            )
            gallery_global_count = min(3, len(gallery_global_values))
            dense_global_appearance = (
                float(np.mean(gallery_global_values[:gallery_global_count]))
                if gallery_global_count
                else channels.get("dense_global_appearance")
            )
            face_spatial_score = _face_spatial_gallery_similarity(
                samples, features
            )
            channels["aggregate"] = round(float(aggregate_score), 6)
            channels["gallery_best"] = round(float(gallery_best), 6)
            channels["gallery_count"] = len(gallery_scores)
            channels["appearance_aggregate"] = round(aggregate_appearance, 6)
            channels["appearance_gallery"] = round(gallery_appearance, 6)
            channels["appearance_gallery_count"] = gallery_top_count
            channels["image_appearance"] = round(float(appearance_score), 6)
            channels["dense_global_gallery"] = (
                round(float(dense_global_appearance), 6)
                if dense_global_appearance is not None
                else None
            )
            channels["dense_global_gallery_count"] = gallery_global_count
            channels["face_spatial_gallery"] = round(
                float(face_spatial_score), 6
            )
            channels["total"] = round(float(score), 6)
            gallery_direction_details = [
                0.55 * float(comparison[1].get("local_texture") or 0.5)
                + 0.30
                * float(
                    comparison[1].get("discriminative_gradient") or 0.5
                )
                + 0.15 * float(comparison[1].get("relative_depth") or 0.5)
                for comparison in gallery_comparisons
            ]
            gallery_direction_detail = float(
                np.median(gallery_direction_details)
                if gallery_direction_details
                else 0.5
            )
            # Head-tail direction is intentionally independent from the global
            # appearance score used for front/back classification. Most of
            # that appearance score is rotation-invariant, so tiny histogram
            # noise used to override real spatial evidence and randomly flip
            # otherwise identical frames by 180 degrees.
            orientation_projection_detail_score = float(
                0.90 * projection_score + 0.10 * gallery_direction_detail
            )
            return {
                "side": side,
                "angle_image_deg": angle,
                "score": score,
                "appearance_score": appearance_score,
                "orientation_projection_score": projection_score,
                "orientation_projection_reliability": projection_reliability,
                "orientation_projection_channels": projection_channels,
                "orientation_silhouette_score": silhouette_score,
                "orientation_silhouette_reliability": silhouette_reliability,
                "orientation_landmark_score": landmark_score,
                "orientation_landmark_reliability": landmark_reliability,
                "orientation_gallery_detail_score": gallery_direction_detail,
                "orientation_projection_detail_score": (
                    orientation_projection_detail_score
                ),
                "channels": channels,
            }

        coarse_angles = [base] if trusted_complete_outline_pose else _angle_candidates(base)
        coarse_records = (
            list(
                angle_executor.map(
                    lambda angle: evaluate(angle, include_gallery=False),
                    coarse_angles,
                )
            )
            if angle_executor is not None
            else [
                evaluate(angle, include_gallery=False)
                for angle in coarse_angles
            ]
        )
        aggregate_best = max(coarse_records, key=lambda item: item["score"])
        coarse_angle = float(aggregate_best["angle_image_deg"])
        fine_offsets = (
            range(-1, 2) if trusted_complete_outline_pose else range(-5, 6)
        )
        fine_records = (
            list(
                angle_executor.map(
                    lambda offset: evaluate(
                        coarse_angle + offset, include_gallery=False
                    ),
                    fine_offsets,
                )
            )
            if angle_executor is not None
            else [
                evaluate(coarse_angle + offset, include_gallery=False)
                for offset in fine_offsets
            ]
        )
        for record in fine_records:
            if record["score"] > aggregate_best["score"]:
                aggregate_best = record
        # Compare both 180-degree hypotheses with the aggregate and the raw
        # enrollment gallery.  This retains local face texture that may be
        # averaged away in a multi-sample template and guarantees that the
        # returned angle is genuinely the more likely of the two directions.
        chosen_angle = float(aggregate_best["angle_image_deg"])
        half_turn_records = [
            evaluate(chosen_angle, include_gallery=True),
            evaluate(chosen_angle + 180.0, include_gallery=True),
        ]
        def orientation_detail_score(record: dict[str, Any]) -> float:
            channels = record.get("channels", {})
            return float(
                0.55 * float(channels.get("local_texture") or 0.5)
                + 0.30
                * float(channels.get("discriminative_gradient") or 0.5)
                + 0.15 * float(channels.get("relative_depth") or 0.5)
            )
        for record in half_turn_records:
            record["orientation_detail_score"] = orientation_detail_score(record)
        # Keep the historical classification rank unchanged so front/back,
        # acceptance and rejection cannot regress.  Head-versus-tail is
        # selected independently below from repeatable spatial evidence; for
        # dense_rgbd_v2 this also prevents a completed taught outline from
        # deciding the direction circularly.
        orientation_rank_key = (
            (
                lambda item: (
                    float(item.get("appearance_score", 0.0)),
                    float(item.get("orientation_detail_score", 0.0)),
                )
            )
            if dense_rgbd_v2
            else (lambda item: float(item["score"]))
        )
        classification_records = sorted(
            half_turn_records, key=orientation_rank_key, reverse=True
        )
        classification_best, classification_alternative = classification_records
        silhouette_gap = abs(
            float(
                half_turn_records[0].get("orientation_silhouette_score", 0.5)
            )
            - float(
                half_turn_records[1].get("orientation_silhouette_score", 0.5)
            )
        )
        silhouette_reliability = min(
            float(
                half_turn_records[0].get(
                    "orientation_silhouette_reliability", 0.0
                )
            ),
            float(
                half_turn_records[1].get(
                    "orientation_silhouette_reliability", 0.0
                )
            ),
        )
        strong_silhouette = bool(
            silhouette_reliability >= 0.08 and silhouette_gap >= 0.10
        )
        landmark_gap = abs(
            float(
                half_turn_records[0].get("orientation_landmark_score", 0.5)
            )
            - float(
                half_turn_records[1].get("orientation_landmark_score", 0.5)
            )
        )
        landmark_reliability = min(
            float(
                half_turn_records[0].get(
                    "orientation_landmark_reliability", 0.0
                )
            ),
            float(
                half_turn_records[1].get(
                    "orientation_landmark_reliability", 0.0
                )
            ),
        )
        strong_landmark = bool(
            landmark_reliability >= 0.20 and landmark_gap >= 0.15
        )
        spatial_calibration = (
            recipe.get("face_spatial_calibration", {})
            if recipe.get("face_landmark_calibration", {}).get("enabled")
            else {}
        )
        face_spatial_values = [
            float(
                record.get("channels", {}).get(
                    "face_spatial_gallery", 0.5
                )
            )
            for record in half_turn_records
        ]
        face_spatial_gap = abs(
            face_spatial_values[0] - face_spatial_values[1]
        )
        strong_face_spatial = bool(
            spatial_calibration.get("enabled")
            and float(spatial_calibration.get("weight", 0.0)) >= 0.04
            and face_spatial_gap >= 0.025
        )
        silhouette_prefers_first = bool(
            float(half_turn_records[0].get("orientation_silhouette_score", 0.5))
            >= float(half_turn_records[1].get("orientation_silhouette_score", 0.5))
        )
        landmark_prefers_first = bool(
            float(half_turn_records[0].get("orientation_landmark_score", 0.5))
            >= float(half_turn_records[1].get("orientation_landmark_score", 0.5))
        )
        face_spatial_prefers_first = bool(
            face_spatial_values[0] >= face_spatial_values[1]
        )
        unresolved_direction_conflict = bool(
            spatial_calibration.get("enabled")
            and strong_silhouette
            and strong_landmark
            and silhouette_prefers_first != landmark_prefers_first
            and not strong_face_spatial
        )
        face_resolves_for_landmark = bool(
            strong_face_spatial
            and strong_silhouette
            and strong_landmark
            and silhouette_prefers_first != landmark_prefers_first
            and face_spatial_prefers_first == landmark_prefers_first
        )
        direction_score_key = (
            "face_spatial_score"
            if face_resolves_for_landmark
            else "orientation_silhouette_score"
            if strong_silhouette
            else "face_spatial_score"
            if strong_face_spatial
            else "orientation_landmark_score"
            if strong_landmark
            else "orientation_projection_detail_score"
        )
        if strong_face_spatial:
            for record, value in zip(half_turn_records, face_spatial_values):
                record["face_spatial_score"] = value
        direction_records = sorted(
            half_turn_records,
            key=lambda item: float(item.get(direction_score_key, 0.5)),
            reverse=True,
        )
        direction_best, direction_alternative = direction_records
        # Preserve every classification and rejection input from the validated
        # matcher. Only the reported head-tail angle comes from the independent
        # spatial direction decision.
        side_best = dict(classification_best)
        side_best["angle_image_deg"] = float(direction_best["angle_image_deg"])
        side_best["orientation_evidence_source"] = (
            "conflicting_direction_evidence"
            if unresolved_direction_conflict
            else "validated_spatial_face_gallery"
            if face_resolves_for_landmark
            else "strong_asymmetric_silhouette"
            if strong_silhouette
            else "validated_spatial_face_gallery"
            if strong_face_spatial
            else "strong_spatial_landmarks"
            if strong_landmark
            else "directional_projection_gallery"
        )
        side_alternative = direction_alternative
        side_best["orientation_half_turn_margin"] = round(
            0.0
            if unresolved_direction_conflict
            else float(
                direction_best.get(direction_score_key, 0.5)
                - direction_alternative.get(direction_score_key, 0.5)
            ),
            6,
        )
        side_best["orientation_structural_half_turn_margin"] = round(
            float(
                classification_best["score"]
                - classification_alternative["score"]
            ),
            6,
        )
        side_best["orientation_alternative_angle_image_deg"] = round(
            float(side_alternative["angle_image_deg"]), 6
        )
        side_best["orientation_candidate_scores"] = {
            "selected": round(float(direction_best["score"]), 6),
            "opposite_180": round(float(direction_alternative["score"]), 6),
            "selected_appearance": round(
                float(
                    direction_best.get(
                        "appearance_score", direction_best["score"]
                    )
                ),
                6,
            ),
            "opposite_180_appearance": round(
                float(
                    direction_alternative.get(
                        "appearance_score", direction_alternative["score"]
                    )
                ),
                6,
            ),
            "selected_dense_global": direction_best.get("channels", {}).get(
                "dense_global_gallery"
            ),
            "opposite_180_dense_global": direction_alternative.get(
                "channels", {}
            ).get("dense_global_gallery"),
            "selected_face_spatial": direction_best.get("channels", {}).get(
                "face_spatial_gallery"
            ),
            "opposite_180_face_spatial": direction_alternative.get(
                "channels", {}
            ).get("face_spatial_gallery"),
            "selected_detail": round(
                float(direction_best.get("orientation_detail_score", 0.0)), 6
            ),
            "opposite_180_detail": round(
                float(
                    direction_alternative.get("orientation_detail_score", 0.0)
                ),
                6,
            ),
            "selected_spatial": round(
                float(
                    direction_best.get(
                        "orientation_projection_detail_score", 0.5
                    )
                ),
                6,
            ),
            "opposite_180_spatial": round(
                float(
                    direction_alternative.get(
                        "orientation_projection_detail_score", 0.5
                    )
                ),
                6,
            ),
            "decision_source": side_best["orientation_evidence_source"],
            "selected_projection": round(
                float(
                    direction_best.get("orientation_projection_score", 0.5)
                ),
                6,
            ),
            "opposite_180_projection": round(
                float(
                    direction_alternative.get(
                        "orientation_projection_score", 0.5
                    )
                ),
                6,
            ),
            "selected_silhouette": round(
                float(
                    direction_best.get("orientation_silhouette_score", 0.5)
                ),
                6,
            ),
            "opposite_180_silhouette": round(
                float(
                    direction_alternative.get(
                        "orientation_silhouette_score", 0.5
                    )
                ),
                6,
            ),
            "silhouette_reliability": round(
                float(
                    min(
                        direction_best.get(
                            "orientation_silhouette_reliability", 0.0
                        ),
                        direction_alternative.get(
                            "orientation_silhouette_reliability", 0.0
                        ),
                    )
                ),
                6,
            ),
            "selected_landmark": round(
                float(direction_best.get("orientation_landmark_score", 0.5)),
                6,
            ),
            "opposite_180_landmark": round(
                float(
                    direction_alternative.get(
                        "orientation_landmark_score", 0.5
                    )
                ),
                6,
            ),
            "landmark_reliability": round(
                float(
                    min(
                        direction_best.get(
                            "orientation_landmark_reliability", 0.0
                        ),
                        direction_alternative.get(
                            "orientation_landmark_reliability", 0.0
                        ),
                    )
                ),
                6,
            ),
            "projection_reliability": round(
                float(
                    min(
                        direction_best.get(
                            "orientation_projection_reliability", 0.0
                        ),
                        direction_alternative.get(
                            "orientation_projection_reliability", 0.0
                        ),
                    )
                ),
                6,
            ),
        }
        side_best["orientation_projection_channels"] = direction_best.get(
            "orientation_projection_channels", {}
        )
        appearance_weight = float(recipe.get("side_appearance_weight", 0.55))
        base_side_decision_score = float(
            appearance_weight * side_best["appearance_score"]
            + (1.0 - appearance_weight) * side_best["score"]
        )
        dense_global_score = side_best.get("channels", {}).get("dense_global_gallery")
        if dense_rgbd_v2 and dense_global_score is not None:
            # Bhattacharyya similarities occupy a narrow high-valued interval.
            # Calibrate that interval before fusion so its learned class margin
            # is comparable with the existing structural/texture margin.
            calibrated_global = float(
                np.clip(0.5 + 4.0 * (float(dense_global_score) - 0.94), 0.0, 1.0)
            )
            side_best["side_decision_score"] = float(
                0.55 * base_side_decision_score + 0.45 * calibrated_global
            )
            side_best["dense_global_appearance_score"] = round(
                float(dense_global_score), 6
            )
            side_best["dense_global_appearance_calibrated"] = round(
                calibrated_global, 6
            )
        else:
            side_best["side_decision_score"] = base_side_decision_score
        raw_spatial_calibration = recipe.get("face_spatial_calibration", {})
        spatial_calibration = (
            raw_spatial_calibration
            if recipe.get("face_landmark_calibration", {}).get("enabled")
            else {}
        )
        spatial_score = side_best.get("channels", {}).get(
            "face_spatial_gallery"
        )
        spatial_weight = (
            float(spatial_calibration.get("weight", 0.0))
            if spatial_calibration.get("enabled") and spatial_score is not None
            else 0.0
        )
        if spatial_weight > 0.0:
            side_best["side_decision_score"] = float(
                (1.0 - spatial_weight) * side_best["side_decision_score"]
                + spatial_weight * float(spatial_score)
            )
        side_best["face_spatial_score"] = (
            round(float(spatial_score), 6)
            if spatial_score is not None
            else None
        )
        side_best["face_spatial_class_score"] = round(
            max(face_spatial_values), 6
        )
        chosen_features = features_for(chosen_angle)
        side_best["face_landmark_signature"] = (
            _face_landmark_signature(chosen_features).astype(float).tolist()
        )
        side_best["face_ring_count"] = raw_face_ring_count
        side_best["face_ring_signature"] = (
            raw_face_ring_signature.astype(float).tolist()
        )
        side_best["face_spatial_weight"] = round(spatial_weight, 6)
        # Absolute recipe matching also benefits from the photographed face,
        # but keeps most weight on geometry/size so a visually similar fragment
        # cannot pass as a complete part.
        side_best["match_evidence_score"] = float(
            max(
                side_best["score"],
                0.65 * side_best["score"] + 0.35 * side_best["appearance_score"],
            )
        )
        side_best["side_appearance_weight"] = round(appearance_weight, 6)
        per_side[side] = side_best
        best_records.append(side_best)
    if gallery_executor is not None:
        gallery_executor.shutdown(wait=True)
    if angle_executor is not None:
        angle_executor.shutdown(wait=True)
    landmark_calibration = recipe.get("face_landmark_calibration", {})
    spatial_calibration = recipe.get("face_spatial_calibration", {})
    morphology_calibration = recipe.get("face_morphology_calibration", {})
    if (
        not landmark_calibration.get("enabled")
        and _face_spatial_calibration_is_production_validated(
            spatial_calibration
        )
    ):
        signatures = np.asarray(
            [
                per_side[side].get("face_landmark_signature", [0.0] * 4)
                for side in SIDE_NAMES
            ],
            np.float64,
        )
        topology_side, topology_diagnostic = _face_topology_classification(
            landmark_calibration,
            np.median(signatures, axis=0),
        )
        ring_signature = np.median(
            np.asarray(
                [
                    per_side[side].get("face_ring_signature", [0.0] * 3)
                    for side in SIDE_NAMES
                ],
                np.float64,
            ),
            axis=0,
        )
        morphology_side, morphology_diagnostic = (
            _face_morphology_consensus_decision(
                morphology_calibration,
                np.median(signatures, axis=0),
                ring_signature,
            )
        )
        front_spatial = float(
            per_side["front"].get("face_spatial_class_score", 0.5)
        )
        back_spatial = float(
            per_side["back"].get("face_spatial_class_score", 0.5)
        )
        spatial_side = "front" if front_spatial >= back_spatial else "back"
        topology_agrees = bool(morphology_side == spatial_side)
        validated_spatial_weight = (
            float(spatial_calibration.get("weight", 0.0))
            if topology_agrees
            else 0.0
        )
        for side in SIDE_NAMES:
            record = per_side[side]
            record["face_topology_side"] = topology_side
            record["face_topology_margin"] = float(
                topology_diagnostic.get("margin", 0.0)
            )
            record["face_topology_diagnostic"] = topology_diagnostic
            record["face_morphology_side"] = morphology_side
            record["face_morphology_diagnostic"] = morphology_diagnostic
            record["face_spatial_topology_agrees"] = topology_agrees
            record["face_spatial_weight"] = round(
                validated_spatial_weight, 6
            )
            if validated_spatial_weight > 0.0:
                record["side_decision_score"] = float(
                    (1.0 - validated_spatial_weight)
                    * record["side_decision_score"]
                    + validated_spatial_weight
                    * float(record.get("face_spatial_score", 0.5))
                )
        morphology_scores = {
            side: float(per_side[side]["side_decision_score"])
            for side in SIDE_NAMES
        }
        morphology_ranked = sorted(
            SIDE_NAMES,
            key=lambda side: morphology_scores[side],
            reverse=True,
        )
        morphology_base_gap = (
            morphology_scores[morphology_ranked[0]]
            - morphology_scores[morphology_ranked[1]]
        )
        morphology_override = bool(
            morphology_side is not None
            and morphology_side != morphology_ranked[0]
            and morphology_base_gap <= 0.08
        )
        if morphology_override:
            midpoint = 0.5 * sum(morphology_scores.values())
            morphology_margin = 0.025
            for side in SIDE_NAMES:
                per_side[side]["side_decision_score"] = midpoint + (
                    0.5 * morphology_margin
                    if side == morphology_side
                    else -0.5 * morphology_margin
                )
        for side in SIDE_NAMES:
            per_side[side]["face_morphology_override"] = morphology_override
            per_side[side]["face_morphology_base_gap"] = round(
                morphology_base_gap, 6
            )
    if landmark_calibration.get("enabled"):
        landmark_side = str(landmark_calibration["landmark_side"])
        other_side = str(landmark_calibration["other_side"])
        threshold = float(landmark_calibration["spatial_threshold"])
        topology_threshold = float(
            landmark_calibration["spatial_topology_threshold"]
        )
        landmark_score = float(
            per_side[landmark_side].get("face_spatial_class_score", 0.0)
        )
        signature = np.asarray(
            per_side[landmark_side].get("face_landmark_signature", [0.0] * 4),
            np.float64,
        )
        signature_mean = np.asarray(
            landmark_calibration["signature_mean"], np.float64
        )
        signature_scale = np.asarray(
            landmark_calibration["signature_scale"], np.float64
        )
        normalized_signature = (signature - signature_mean) / np.maximum(
            signature_scale, 1e-4
        )
        centroids = landmark_calibration["signature_centroids"]
        signature_distances = {
            side: float(
                np.linalg.norm(
                    normalized_signature
                    - np.asarray(centroids[side], np.float64)
                )
            )
            for side in SIDE_NAMES
        }
        topology_side = min(signature_distances, key=signature_distances.get)
        color_margins: list[float] = []
        for channel_name in ("surface_color", "lab_histogram"):
            landmark_value = per_side[landmark_side].get("channels", {}).get(
                channel_name
            )
            other_value = per_side[other_side].get("channels", {}).get(
                channel_name
            )
            if landmark_value is not None and other_value is not None:
                color_margins.append(
                    float(landmark_value) - float(other_value)
                )
        color_margin = (
            float(np.median(color_margins)) if color_margins else None
        )
        landmark_present, gate_source, decision_boundary = (
            _face_landmark_gate_decision(
                landmark_calibration,
                landmark_score,
                topology_side,
                float(signature[0]),
                color_margin,
            )
        )
        detected_side = landmark_side if landmark_present else other_side
        gate_margin = float(
            np.clip(0.04 + abs(landmark_score - decision_boundary), 0.04, 0.18)
        )
        midpoint = float(
            0.5
            * sum(per_side[side]["side_decision_score"] for side in SIDE_NAMES)
        )
        for side in SIDE_NAMES:
            record = per_side[side]
            record["face_landmark_gate_enabled"] = True
            record["face_landmark_detected_side"] = detected_side
            record["face_landmark_spatial_score"] = round(landmark_score, 6)
            record["face_landmark_spatial_threshold"] = round(threshold, 6)
            record["face_landmark_topology_threshold"] = round(
                topology_threshold, 6
            )
            record["face_landmark_topology_side"] = topology_side
            record["face_landmark_gate_source"] = gate_source
            record["face_landmark_color_margin"] = (
                round(color_margin, 6) if color_margin is not None else None
            )
            record["face_landmark_contrast"] = round(float(signature[0]), 6)
            record["face_landmark_contrast_threshold"] = round(
                float(landmark_calibration["landmark_contrast_threshold"]), 6
            )
            record["face_landmark_signature_distances"] = {
                name: round(value, 6)
                for name, value in signature_distances.items()
            }
            record["side_decision_score"] = midpoint + (
                0.5 * gate_margin if side == detected_side else -0.5 * gate_margin
            )
    else:
        spatial_calibration = recipe.get("face_spatial_calibration", {})
        spatial_side, spatial_diagnostic = (
            _validated_face_spatial_consensus_decision(
                spatial_calibration, per_side
            )
        )
        if spatial_diagnostic:
            for side in SIDE_NAMES:
                per_side[side]["face_spatial_consensus"] = spatial_diagnostic
        if spatial_side is not None:
            midpoint = 0.5 * sum(
                float(per_side[side]["side_decision_score"])
                for side in SIDE_NAMES
            )
            spatial_margin = float(
                np.clip(
                    0.25 * abs(spatial_diagnostic["spatial_delta"]),
                    0.025,
                    0.05,
                )
            )
            for side in SIDE_NAMES:
                per_side[side]["side_decision_score"] = midpoint + (
                    0.5 * spatial_margin
                    if side == spatial_side
                    else -0.5 * spatial_margin
                )
        else:
            tie_side, tie_consensus, tie_channels = (
                _face_multichannel_tie_decision(
                    spatial_calibration, per_side
                )
            )
            base_gap = abs(
                float(per_side["front"]["side_decision_score"])
                - float(per_side["back"]["side_decision_score"])
            )
            tie_applied = bool(tie_side is not None and base_gap <= 0.018)
            if tie_applied:
                midpoint = 0.5 * sum(
                    float(per_side[side]["side_decision_score"])
                    for side in SIDE_NAMES
                )
                tie_margin = float(
                    np.clip(
                        0.02 + 0.02 * abs(tie_consensus), 0.02, 0.04
                    )
                )
                for side in SIDE_NAMES:
                    per_side[side]["side_decision_score"] = midpoint + (
                        0.5 * tie_margin
                        if side == tie_side
                        else -0.5 * tie_margin
                    )
            if tie_channels:
                for side in SIDE_NAMES:
                    per_side[side]["face_multichannel_tie_applied"] = (
                        tie_applied
                    )
                    per_side[side]["face_multichannel_tie_side"] = tie_side
                    per_side[side]["face_multichannel_consensus"] = round(
                        tie_consensus, 6
                    )
                    per_side[side]["face_multichannel_channels"] = {
                        name: round(value, 6)
                        for name, value in tie_channels.items()
                    }
    best_records.sort(key=lambda item: item["side_decision_score"], reverse=True)
    best, other = best_records
    margin = float(best["side_decision_score"] - other["side_decision_score"])
    manifest = recipe["manifest"]
    symmetry_order = max(1, int(manifest.get("symmetry_order", 1)))
    period = float(manifest.get("angle_period_deg", 360.0 / symmetry_order))
    zero_reference = (
        table_zero_image_deg
        + float(manifest.get("enrollment_zero_image_deg", 0.0))
        - float(manifest.get("output_angle_offset_deg", 0.0))
    )
    raw_theta = float(best["angle_image_deg"]) - zero_reference
    theta = wrap_period_closed(raw_theta, period)
    absolute_ok = best["match_evidence_score"] >= min_score
    margin_ok = margin >= min_margin
    orientation_margin = float(best.get("orientation_half_turn_margin", 0.0))
    orientation_required_margin = (
        0.04 if trusted_complete_outline_pose else ORIENTATION_180_MIN_MARGIN
    )
    orientation_reliable = bool(
        symmetry_order > 1 or orientation_margin >= orientation_required_margin
    )
    orientation_best_effort = bool(symmetry_order == 1 and not orientation_reliable)
    accepted = bool(absolute_ok and margin_ok)
    confidence_abs = 1.0 / (
        1.0 + math.exp(-(best["match_evidence_score"] - min_score) * 14.0)
    )
    confidence_margin = 1.0 / (1.0 + math.exp(-(margin - min_margin) * 28.0))
    orientation_confidence = (
        1.0
        if symmetry_order > 1
        else float(
            1.0
            / (
                1.0
                + math.exp(
                    -(orientation_margin - orientation_required_margin) * 45.0
                )
            )
        )
    )
    confidence = float(
        confidence_abs
        * confidence_margin
        * (1.0 if symmetry_order > 1 else 0.4 + 0.6 * orientation_confidence)
    )
    reasons: list[str] = []
    warning_reasons: list[str] = []
    if not absolute_ok:
        reasons.append("absolute_match_below_threshold")
    if not margin_ok:
        reasons.append("front_back_margin_too_small")
    if orientation_best_effort:
        warning_reasons.append("orientation_180_best_effort")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    center = {
        "x": float(moments["m10"] / max(moments["m00"], 1e-6)),
        "y": float(moments["m01"] / max(moments["m00"], 1e-6)),
    }
    points = xyz_mm[mask > 0]
    valid_points = points[np.all(np.isfinite(points), axis=1) & (points[:, 2] > 0)]
    position = None
    if len(valid_points) >= 50:
        median_xyz = np.median(valid_points, axis=0)
        position = {"x": float(median_xyz[0]), "y": float(median_xyz[1]), "z": float(median_xyz[2])}
    alternative_theta = None
    if symmetry_order == 1:
        alternative_angle = float(
            best.get("orientation_alternative_angle_image_deg", best["angle_image_deg"] + 180.0)
        )
        alternative_theta = wrap_period_closed(alternative_angle - zero_reference, period)
    return {
        "recipe_id": manifest["recipe_id"],
        "side": best["side"] if accepted else "unknown",
        "best_side": best["side"],
        "accepted": accepted,
        "confidence": round(confidence, 6),
        "score": round(float(best["match_evidence_score"]), 6),
        "structural_match_score": round(float(best["score"]), 6),
        "side_decision_score": round(float(best["side_decision_score"]), 6),
        "side_appearance_score": round(float(best["appearance_score"]), 6),
        "side_shape_similarity": round(float(recipe.get("side_shape_similarity", 0.0)), 6),
        "side_appearance_weight": round(float(recipe.get("side_appearance_weight", 0.55)), 6),
        "side_margin": round(margin, 6),
        "theta_table_deg": round(theta, 3),
        "theta_recipe_deg": round(theta, 3),
        "theta_image_deg": round(wrap_180(float(best["angle_image_deg"])), 3),
        "symmetry_order": symmetry_order,
        "angle_period_deg": period,
        "orientation_ambiguous": symmetry_order > 1 or orientation_best_effort,
        "orientation_best_effort": orientation_best_effort,
        "orientation_resolution": (
            "declared_symmetry"
            if symmetry_order > 1
            else "best_effort_180"
            if orientation_best_effort
            else "unique_180_evidence"
        ),
        "orientation_evidence_source": best.get(
            "orientation_evidence_source", "legacy_direction_score"
        ),
        "orientation_alternative_theta_recipe_deg": (
            round(alternative_theta, 3) if alternative_theta is not None else None
        ),
        "orientation_half_turn_margin": round(orientation_margin, 6),
        "orientation_required_margin": orientation_required_margin,
        "orientation_confidence": round(orientation_confidence, 6),
        "pca_axis_ratio": round(pca_ratio, 5),
        "center_color_px": center,
        "position_camera_mm": position,
        "physical_size_mm": {"major": candidate_size[0], "minor": candidate_size[1]} if candidate_size else None,
        "sensor_fusion": {
            "rgb": True,
            "aligned_depth": bool(np.count_nonzero((match_mask > 0) & (match_depth > 0)) >= 100),
            "pointcloud_metric_size": candidate_size is not None,
            "pointcloud_surface": bool(
                pointcloud_template_available
                and np.count_nonzero(match_surface_valid) >= 100
                and best.get("channels", {}).get("pointcloud_surface") is not None
            ),
            "pointcloud_surface_weight": round(pointcloud_surface_weight, 6),
            "pointcloud_surface_discriminability": round(
                float(recipe.get("pointcloud_surface_discriminability", 0.0)), 6
            ),
        },
        "surface_lab_median": surface_lab_median,
        "scores_by_side": per_side,
        "reject_reasons": reasons,
        "warning_reasons": warning_reasons,
        "contour": contour[:, 0, :].astype(float).tolist(),
    }


def _match_process_worker(payload: tuple[Any, ...]) -> dict[str, Any]:
    """Run the unchanged matcher in an isolated process on a local crop."""
    global _MATCH_WORKER_MODE
    _MATCH_WORKER_MODE = True
    (
        recipes_root,
        recipe_id,
        cache_token,
        color,
        depth_mm,
        xyz_mm,
        mask,
        offset_x,
        offset_y,
        table_zero_image_deg,
        min_score,
        min_margin,
        trusted_complete_outline_pose,
        gallery_threads_override,
    ) = payload
    worker_key = (recipes_root, recipe_id, cache_token)
    if worker_key not in _WORKER_RECIPES:
        cv2.setNumThreads(1)
        _WORKER_RECIPES[worker_key] = load_recipe(
            Path(recipes_root), str(recipe_id)
        )
    item = match_instance(
        color,
        depth_mm,
        xyz_mm,
        mask,
        _WORKER_RECIPES[worker_key],
        table_zero_image_deg=float(table_zero_image_deg),
        min_score=float(min_score),
        min_margin=float(min_margin),
        trusted_complete_outline_pose=bool(trusted_complete_outline_pose),
        gallery_threads_override=int(gallery_threads_override),
    )
    item["center_color_px"]["x"] += float(offset_x)
    item["center_color_px"]["y"] += float(offset_y)
    for point in item["contour"]:
        point[0] += float(offset_x)
        point[1] += float(offset_y)
    return item


def _match_process_pool() -> ProcessPoolExecutor:
    global _MATCH_PROCESS_POOL
    with _MATCH_PROCESS_POOL_LOCK:
        if _MATCH_PROCESS_POOL is None:
            workers = max(
                1,
                min(
                    int(os.environ.get("PART_POSE_MATCH_PROCESSES", "12")),
                    os.cpu_count() or 1,
                ),
            )
            _MATCH_PROCESS_POOL = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        return _MATCH_PROCESS_POOL


def _worker_gallery_threads_for_batch(instance_count: int) -> int:
    """Use spare host cores only when outer instance parallelism is small."""
    if instance_count <= 0 or instance_count > 8:
        return 1
    return max(
        1,
        int(os.environ.get("PART_POSE_LOW_COUNT_WORKER_GALLERY_THREADS", "1")),
    )


def shutdown_match_processes() -> None:
    """Release persistent matcher workers when the Web process exits."""
    global _MATCH_PROCESS_POOL
    with _MATCH_PROCESS_POOL_LOCK:
        pool, _MATCH_PROCESS_POOL = _MATCH_PROCESS_POOL, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def warm_match_processes(recipe: dict[str, Any]) -> None:
    """Load the selected recipe into every persistent matcher process."""
    if not recipe.get("_recipes_root"):
        return
    pool = _match_process_pool()
    workers = int(getattr(pool, "_max_workers", 1))
    recipe_id = recipe["manifest"]["recipe_id"]
    cache_token = recipe.get("_cache_token")
    warmed_pids: set[int] = set()
    # ProcessPoolExecutor schedules very short tasks onto the first few ready
    # children, so submitting exactly N instant warmups does not guarantee that
    # all N workers loaded the recipe. Make each warmup live briefly and repeat
    # bounded batches until every persistent PID has confirmed the cache. This
    # moves recipe deserialization entirely out of the first recognition click.
    for _ in range(6):
        futures = [
            pool.submit(
                _warm_match_process_worker,
                recipe["_recipes_root"],
                recipe_id,
                cache_token,
                0.02,
            )
            for _ in range(max(workers, 2 * (workers - len(warmed_pids))))
        ]
        warmed_pids.update(int(future.result()) for future in futures)
        if len(warmed_pids) >= workers:
            break
    if len(warmed_pids) < workers:
        raise RuntimeError(
            f"匹配进程预热不完整：{len(warmed_pids)}/{workers}"
        )


def _warm_match_process_worker(
    recipes_root: str,
    recipe_id: str,
    cache_token: Any,
    hold_seconds: float = 0.0,
) -> int:
    worker_key = (recipes_root, recipe_id, cache_token)
    if worker_key not in _WORKER_RECIPES:
        cv2.setNumThreads(1)
        _WORKER_RECIPES[worker_key] = load_recipe(
            Path(recipes_root), recipe_id
        )
    if hold_seconds > 0:
        time.sleep(float(hold_seconds))
    return int(os.getpid())


def _match_process_payload(
    color: np.ndarray,
    depth_mm: np.ndarray,
    xyz_mm: np.ndarray,
    mask: np.ndarray,
    recipe: dict[str, Any],
    table_zero_image_deg: float,
    min_score: float,
    min_margin: float,
    trusted_complete_outline_pose: bool = False,
    gallery_threads_override: int = 1,
) -> tuple[Any, ...]:
    nonzero = cv2.findNonZero(mask)
    if nonzero is None:
        raise ValueError("实例掩码有效像素不足")
    x, y, width, height = cv2.boundingRect(nonzero)
    padding = 2
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(mask.shape[1], x + width + padding)
    y1 = min(mask.shape[0], y + height + padding)
    return (
        recipe["_recipes_root"],
        recipe["manifest"]["recipe_id"],
        recipe.get("_cache_token"),
        np.ascontiguousarray(color[y0:y1, x0:x1]),
        np.ascontiguousarray(depth_mm[y0:y1, x0:x1]),
        np.ascontiguousarray(xyz_mm[y0:y1, x0:x1]),
        np.ascontiguousarray(mask[y0:y1, x0:x1]),
        x0,
        y0,
        table_zero_image_deg,
        min_score,
        min_margin,
        bool(trusted_complete_outline_pose),
        max(1, int(gallery_threads_override)),
    )


def _recipe_surface_l(recipe: dict[str, Any], side: str) -> float | None:
    features = recipe["sides"][side]["features"]
    valid = features["mask"] > 0
    if np.count_nonzero(valid) < 100:
        return None
    if "lab_l" in features:
        return float(np.median(features["lab_l"][valid]))
    # Schema-2 recipes stored contrast-normalised grayscale but no Lab planes.
    # Its absolute level is not compared with the live frame; only the enrolled
    # front/back ordering is used, and accepted live anchors must confirm it.
    if "gray" in features:
        return float(np.median(features["gray"][valid]))
    return None


def _two_cluster_1d(values: list[float]) -> dict[str, Any] | None:
    """Deterministically find two populated luminance modes."""
    if len(values) < 4 or not np.all(np.isfinite(values)):
        return None
    ordered = np.sort(np.asarray(values, np.float64))
    total_sse = float(np.sum(np.square(ordered - np.mean(ordered))))
    if total_sse < 1e-6:
        return None
    best: tuple[float, int, float, float] | None = None
    for split in range(2, len(ordered) - 1):
        low = ordered[:split]
        high = ordered[split:]
        low_center = float(np.mean(low))
        high_center = float(np.mean(high))
        sse = float(
            np.sum(np.square(low - low_center))
            + np.sum(np.square(high - high_center))
        )
        if best is None or sse < best[0]:
            best = (sse, split, low_center, high_center)
    if best is None:
        return None
    sse, split, low_center, high_center = best
    low_std = float(np.std(ordered[:split]))
    high_std = float(np.std(ordered[split:]))
    return {
        "low_center": low_center,
        "high_center": high_center,
        "low_count": split,
        "high_count": len(ordered) - split,
        "separation": high_center - low_center,
        "within_std_max": max(low_std, high_std),
        "variance_explained": 1.0 - sse / total_sse,
    }


def _batch_calibrate_surface_l(
    detections: list[dict[str, Any]],
    recipe: dict[str, Any],
    *,
    min_score: float,
    min_margin: float,
    table_zero_image_deg: float,
) -> dict[str, Any]:
    """Use a learned, gated batch colour cue without forcing a one-sided batch apart."""
    diagnostic: dict[str, Any] = {"applied": False, "reason": "not_evaluated"}
    if len(detections) < 4:
        diagnostic["reason"] = "fewer_than_four_instances"
        return diagnostic
    template_l = {side: _recipe_surface_l(recipe, side) for side in SIDE_NAMES}
    native_lab = all("lab_l" in recipe["sides"][side]["features"] for side in SIDE_NAMES)
    if any(value is None for value in template_l.values()):
        diagnostic["reason"] = "recipe_has_no_surface_luminance_feature"
        return diagnostic
    template_separation = abs(float(template_l["front"]) - float(template_l["back"]))
    if template_separation < 12.0:
        diagnostic["reason"] = "recipe_surface_luminance_not_discriminative"
        return diagnostic
    values = [float(item["surface_lab_median"]["l"]) for item in detections]
    clusters = _two_cluster_1d(values)
    if clusters is None:
        diagnostic["reason"] = "batch_has_no_two_luminance_modes"
        return diagnostic
    observed_separation = float(clusters["separation"])
    if (
        observed_separation < 12.0
        or float(clusters["variance_explained"]) < 0.62
        or observed_separation < 1.45 * max(float(clusters["within_std_max"]), 1.0)
    ):
        diagnostic.update({"reason": "batch_luminance_modes_not_reliable", "clusters": clusters})
        return diagnostic

    low_side, high_side = (
        ("front", "back")
        if float(template_l["front"]) < float(template_l["back"])
        else ("back", "front")
    )
    midpoint = 0.5 * (float(clusters["low_center"]) + float(clusters["high_center"]))

    # Require an already accepted appearance match on both modes.  This prevents
    # dust, shadows, or illumination gradients in an all-front/all-back batch
    # from manufacturing the missing side.
    anchor_counts = {low_side: 0, high_side: 0}
    strict_anchor_counts = {low_side: 0, high_side: 0}
    anchor_totals = {low_side: 0, high_side: 0}
    for item, value in zip(detections, values):
        cluster_side = low_side if value < midpoint else high_side
        quality_passed = bool(item.get("quality", {}).get("passed", True))
        raw_side_scores = [
            float(
                item["scores_by_side"][side].get(
                    "side_decision_score", item["scores_by_side"][side]["score"]
                )
            )
            for side in SIDE_NAMES
        ]
        item_score = float(item.get("score", max(raw_side_scores)))
        item_margin = float(item.get("side_margin", abs(raw_side_scores[0] - raw_side_scores[1])))
        near_anchor = bool(
            quality_passed
            and item_score >= min_score - 0.03
            and item_margin >= min_margin + 0.01
        )
        if item["accepted"] or near_anchor:
            anchor_totals[cluster_side] += 1
            if item["best_side"] == cluster_side:
                anchor_counts[cluster_side] += 1
                if item["accepted"]:
                    strict_anchor_counts[cluster_side] += 1
    if sum(strict_anchor_counts.values()) < 1:
        diagnostic.update(
            {
                "reason": "missing_strictly_accepted_anchor",
                "clusters": clusters,
                "anchor_counts": anchor_counts,
                "strict_anchor_counts": strict_anchor_counts,
            }
        )
        return diagnostic
    if any(anchor_counts[side] < 1 for side in (low_side, high_side)):
        diagnostic.update(
            {
                "reason": "missing_accepted_anchor_for_both_sides",
                "clusters": clusters,
                "anchor_counts": anchor_counts,
                "strict_anchor_counts": strict_anchor_counts,
            }
        )
        return diagnostic
    if any(
        anchor_counts[side] / max(anchor_totals[side], 1) < 0.8
        for side in (low_side, high_side)
    ):
        diagnostic.update(
            {
                "reason": "accepted_anchors_conflict_with_luminance_modes",
                "clusters": clusters,
                "anchor_counts": anchor_counts,
                "strict_anchor_counts": strict_anchor_counts,
            }
        )
        return diagnostic

    separation_strength = float(np.clip((observed_separation - 10.0) / 15.0, 0.0, 1.0))
    template_strength = float(np.clip((template_separation - 10.0) / 15.0, 0.0, 1.0))
    # New recipes already spend 18% of the pairwise score on Lab colour.  The
    # legacy grayscale fallback needs a somewhat larger gated batch contribution
    # to replace that missing channel.
    # Luminance is useful, but a worn/reflective friction face can become as
    # bright as the metal face.  When the recipe already relies heavily on
    # image appearance, batch brightness is only a small calibration term and
    # must not override texture/gradient evidence.
    appearance_weight = float(recipe.get("side_appearance_weight", 0.55))
    has_explicit_appearance = any(
        "side_decision_score" in item["scores_by_side"][side]
        for item in detections
        for side in SIDE_NAMES
    )
    if not has_explicit_appearance:
        max_weight = 0.24 if native_lab else 0.36
    elif native_lab:
        max_weight = 0.08 if appearance_weight >= 0.65 else 0.14
    else:
        max_weight = 0.18 if appearance_weight >= 0.65 else 0.28
    weight = max_weight * min(separation_strength, template_strength)
    sigmoid_scale = max(3.0, observed_separation * 0.18)
    threshold_reasons = {
        "absolute_match_below_threshold",
        "front_back_margin_too_small",
        "orientation_180_margin_too_small",
    }
    adjusted_count = 0
    for item, value in zip(detections, values):
        p_high = 1.0 / (1.0 + math.exp(-(value - midpoint) / sigmoid_scale))
        probabilities = {low_side: 1.0 - p_high, high_side: p_high}
        adjusted: dict[str, float] = {}
        for side in SIDE_NAMES:
            record = item["scores_by_side"][side]
            base_score = float(record.get("side_decision_score", record["score"]))
            adjusted_score = (1.0 - weight) * base_score + weight * probabilities[side]
            record["batch_surface_probability"] = round(float(probabilities[side]), 6)
            record["batch_adjusted_score"] = round(float(adjusted_score), 6)
            adjusted[side] = adjusted_score
        ranked = sorted(SIDE_NAMES, key=lambda side: adjusted[side], reverse=True)
        best_side, other_side = ranked
        best_decision_score = adjusted[best_side]
        margin = best_decision_score - adjusted[other_side]
        selected_record = item["scores_by_side"][best_side]
        absolute_score = float(
            max(
                selected_record.get("match_evidence_score", selected_record["score"]),
                best_decision_score,
            )
        )
        absolute_ok = absolute_score >= min_score
        margin_ok = margin >= min_margin
        orientation_margin = float(
            item["scores_by_side"][best_side].get("orientation_half_turn_margin", 0.0)
        )
        symmetry_order = int(item.get("symmetry_order", 1))
        orientation_required_margin = float(
            item.get("orientation_required_margin", ORIENTATION_180_MIN_MARGIN)
        )
        orientation_reliable = bool(
            symmetry_order > 1 or orientation_margin >= orientation_required_margin
        )
        orientation_best_effort = bool(symmetry_order == 1 and not orientation_reliable)
        remaining_reasons = [
            reason for reason in item["reject_reasons"] if reason not in threshold_reasons
        ]
        accepted = bool(absolute_ok and margin_ok and not remaining_reasons)
        if not absolute_ok:
            remaining_reasons.append("absolute_match_below_threshold")
        if not margin_ok:
            remaining_reasons.append("front_back_margin_too_small")
        angle_image = float(item["scores_by_side"][best_side]["angle_image_deg"])
        period = float(item.get("angle_period_deg", 360.0))
        manifest = recipe["manifest"]
        zero_reference = (
            table_zero_image_deg
            + float(manifest.get("enrollment_zero_image_deg", 0.0))
            - float(manifest.get("output_angle_offset_deg", 0.0))
        )
        theta = wrap_period_closed(angle_image - zero_reference, period)
        alternative_theta = None
        if symmetry_order == 1:
            alternative_angle = float(
                item["scores_by_side"][best_side].get(
                    "orientation_alternative_angle_image_deg", angle_image + 180.0
                )
            )
            alternative_theta = wrap_period_closed(alternative_angle - zero_reference, period)
        confidence_abs = 1.0 / (1.0 + math.exp(-(absolute_score - min_score) * 14.0))
        confidence_margin = 1.0 / (1.0 + math.exp(-(margin - min_margin) * 28.0))
        orientation_confidence = (
            1.0
            if symmetry_order > 1
            else float(
                1.0
                / (
                    1.0
                    + math.exp(
                        -(orientation_margin - orientation_required_margin) * 45.0
                    )
                )
            )
        )
        warning_reasons = [
            reason
            for reason in item.get("warning_reasons", [])
            if reason != "orientation_180_best_effort"
        ]
        if orientation_best_effort:
            warning_reasons.append("orientation_180_best_effort")
        item.update(
            {
                "side": best_side if accepted else "unknown",
                "best_side": best_side,
                "accepted": accepted,
                "confidence": round(
                    float(
                        confidence_abs
                        * confidence_margin
                        * (1.0 if symmetry_order > 1 else 0.4 + 0.6 * orientation_confidence)
                    ),
                    6,
                ),
                "score": round(absolute_score, 6),
                "structural_match_score": round(
                    float(selected_record.get("score", absolute_score)), 6
                ),
                "side_decision_score": round(float(best_decision_score), 6),
                "side_appearance_score": round(
                    float(item["scores_by_side"][best_side].get("appearance_score", absolute_score)),
                    6,
                ),
                "side_margin": round(float(margin), 6),
                "theta_table_deg": round(theta, 3),
                "theta_recipe_deg": round(theta, 3),
                "theta_image_deg": round(wrap_180(angle_image), 3),
                "orientation_ambiguous": symmetry_order > 1 or orientation_best_effort,
                "orientation_best_effort": orientation_best_effort,
                "orientation_resolution": (
                    "declared_symmetry"
                    if symmetry_order > 1
                    else "best_effort_180"
                    if orientation_best_effort
                    else "unique_180_evidence"
                ),
                "orientation_alternative_theta_recipe_deg": (
                    round(alternative_theta, 3) if alternative_theta is not None else None
                ),
                "orientation_half_turn_margin": round(orientation_margin, 6),
                "orientation_confidence": round(orientation_confidence, 6),
                "reject_reasons": remaining_reasons,
                "warning_reasons": warning_reasons,
                "batch_surface_calibrated": True,
            }
        )
        adjusted_count += 1
    diagnostic.update(
        {
            "applied": True,
            "reason": "reliable_two_mode_surface_luminance",
            "template_l": {side: round(float(value), 3) for side, value in template_l.items()},
            "template_l_source": "lab" if native_lab else "legacy_gray_order",
            "template_separation": round(template_separation, 3),
            "low_side": low_side,
            "high_side": high_side,
            "midpoint": round(midpoint, 3),
            "weight": round(weight, 6),
            "clusters": {key: round(float(value), 6) for key, value in clusters.items()},
            "anchor_counts": anchor_counts,
            "strict_anchor_counts": strict_anchor_counts,
            "adjusted_count": adjusted_count,
        }
    )
    return diagnostic


def expected_area_for_recipe(recipe: dict[str, Any], current_depth_mm: float | None = None) -> float:
    values: list[float] = []
    for side in SIDE_NAMES:
        meta = recipe["sides"][side]["meta"]
        area = float(meta["source_area_px"])
        if current_depth_mm and current_depth_mm > 0:
            area *= (float(meta["source_median_depth_mm"]) / current_depth_mm) ** 2
        values.append(area)
    return float(np.median(values))


def _accelerated_instance_proposals(
    color: np.ndarray,
    depth_mm: np.ndarray,
    roi_mask: np.ndarray,
    recipe: dict[str, Any],
    background_depth: np.ndarray,
    min_height_mm: float,
    max_height_mm: float,
    expected_pca_offsets_deg: list[float],
    expected_area_depth_samples: list[tuple[float, float]],
    *,
    floor_adjusted: bool = False,
    diagnostics: dict[str, Any],
) -> tuple[list[np.ndarray], dict[str, Any]] | None:
    """Validate FastSAM proposals with independent taught RGB-D evidence.

    The network is only a high-speed boundary proposer. It cannot decide the
    recipe, expected count, front/back, angle, or acceptance. Every retained
    mask must independently match the temporary taught silhouette, PCA shape,
    current height foreground, face colour, ROI, and source RGB-D boundary.
    """
    if os.environ.get("PART_POSE_ACCELERATED_SEGMENTATION", "0") != "1":
        return None
    accelerated_started = time.perf_counter()
    if background_depth.shape != depth_mm.shape:
        return None
    try:
        from accelerated_segmenter import propose_instances

        roi_points = cv2.findNonZero(roi_mask)
        if roi_points is None:
            return None
        roi_x, roi_y, roi_width, roi_height = cv2.boundingRect(roi_points)
        # Keep the complete working area at the model's input resolution.  On
        # the fixed overhead camera the bin occupies only part of the full RGB
        # frame; full-frame inference shrank two tightly touching top parts
        # into one proposal even though ROI-crop inference separated both.
        # This is layout-independent and also removes irrelevant floor/tripod
        # proposals before the authoritative RGB-D checks below.
        crop = color[roi_y : roi_y + roi_height, roi_x : roi_x + roi_width]
        accelerated = propose_instances(crop)
        if floor_adjusted:
            # A displaced bin changes projection and specular edges. Pool a
            # mirrored view before the same RGB-D validation and overlap tests.
            mirrored = propose_instances(cv2.flip(crop, 1))
            for proposal in mirrored["proposals"]:
                for point in proposal["contour"]:
                    point[0] = roi_width - 1 - point[0]
            accelerated["proposals"].extend(mirrored["proposals"])
            accelerated["inference_ms"] += mirrored["inference_ms"]
    except Exception as exc:
        diagnostics["accelerator_error"] = f"{type(exc).__name__}: {exc}"
        return None

    proposal_roundtrip_ms = (time.perf_counter() - accelerated_started) * 1000.0
    validation_started = time.perf_counter()
    common_mask = recipe.get("common_mask")
    if common_mask is None or np.asarray(common_mask).shape != (
        CANVAS_SIZE,
        CANVAS_SIZE,
    ):
        return None
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_centers: list[np.ndarray] = []
    expected_pca_ratios: list[float] = []
    for side in SIDE_NAMES:
        bundle = recipe["sides"][side]
        features = bundle["features"]
        valid_template = features["mask"] > 0
        if not all(name in features for name in ("lab_l", "lab_a", "lab_b")):
            return None
        lab_centers.append(
            np.asarray(
                [
                    np.median(features["lab_l"][valid_template]),
                    np.median(features["lab_a"][valid_template]),
                    np.median(features["lab_b"][valid_template]),
                ],
                np.float32,
            )
        )
        expected_pca_ratios.append(
            float(bundle["meta"].get("pca_axis_ratio", 1.0))
        )
    lab_distance = np.min(
        np.stack(
            [np.linalg.norm(lab - center, axis=2) for center in lab_centers]
        ),
        axis=0,
    )
    height = background_depth.astype(np.float32) - depth_mm.astype(np.float32)
    foreground = (
        (roi_mask > 0)
        & (background_depth > 0)
        & (depth_mm > 0)
        & (height >= float(min_height_mm))
        & (height <= float(max_height_mm))
    )
    source_boundary = _source_contour_support(
        color, depth_mm, np.uint8(foreground) * 255
    )
    expected_pca_ratio = float(np.median(expected_pca_ratios))
    candidates: list[dict[str, Any]] = []
    for proposal in accelerated.get("proposals", []):
        contour = np.asarray(proposal.get("contour", []), np.int32)
        if contour.ndim != 2 or contour.shape[0] < 3 or contour.shape[1] != 2:
            continue
        contour = contour + np.asarray([roi_x, roi_y], np.int32)
        confidence = float(proposal.get("confidence", 0.0))
        # Cheap gates precede any rasterization/canonical warp.  FastSAM emits
        # many confident hole and background masks at a low proposal threshold;
        # none can become a valid part below this confidence contract.
        # Low-contrast top faces can be valid full-instance proposals even
        # when the generic network confidence is below 0.25. Keep confidence
        # only as a cheap floor; the taught silhouette, RGB-D foreground,
        # appearance and source-boundary gates below remain authoritative.
        if confidence < 0.15:
            continue
        mask = np.zeros(depth_mm.shape, np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        area = int(np.count_nonzero(mask))
        if area < 150:
            continue
        roi_ratio = float(
            np.count_nonzero((mask > 0) & (roi_mask > 0)) / area
        )
        if roi_ratio < 0.98:
            continue
        local_depth_values = depth_mm[(mask > 0) & (depth_mm > 0)]
        local_depth = (
            float(np.median(local_depth_values))
            if local_depth_values.size >= 50
            else 0.0
        )
        local_target_areas = [
            float(source_area) * (float(source_depth) / local_depth) ** 2
            for source_area, source_depth in expected_area_depth_samples
            if source_area > 0
            and source_depth > 0
            and local_depth > 0
            and np.isfinite(source_area)
            and np.isfinite(source_depth)
        ]
        target_area = (
            float(np.median(local_target_areas))
            if local_target_areas
            else None
        )
        local_area_ratio = (
            float(area / max(target_area, 1.0))
            if target_area is not None
            else None
        )
        # This is not a scene-area/count prior.  It is a per-proposal metric
        # scale check obtained from the taught part at the proposal's current
        # depth.  Its only purpose here is to reject a network mask that spans
        # several physical parts before that composite can hide the individual
        # masks during NMS.  Partial visible cores remain deliberately allowed.
        if local_area_ratio is not None and not 0.25 <= local_area_ratio <= 1.75:
            continue
        try:
            _, pca_ratio = mask_pca_angle(mask)
        except ValueError:
            continue
        pca_ratio_score = float(
            math.exp(
                -abs(
                    math.log(
                        max(float(pca_ratio), 1e-6)
                        / max(expected_pca_ratio, 1e-6)
                    )
                )
            )
        )
        foreground_ratio = float(
            np.count_nonzero((mask > 0) & foreground) / area
        )
        foreground_pixels = int(
            np.count_nonzero((mask > 0) & foreground)
        )
        appearance_ratio = float(
            np.count_nonzero((mask > 0) & (lab_distance <= 72.0)) / area
        )
        edge = cv2.morphologyEx(
            np.uint8(mask > 0), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
        ) > 0
        boundary_support = float(
            np.count_nonzero(edge & source_boundary)
            / max(int(np.count_nonzero(edge)), 1)
        )
        # The canonical warp is the most expensive proposal check.  Run it
        # only after confidence, ROI, PCA, height, appearance and source-edge
        # evidence have independently passed.
        silhouette_iou = _canonical_silhouette_iou(
            mask,
            np.asarray(common_mask),
            expected_pca_offsets_deg,
        )
        ordinary_core = bool(
            pca_ratio_score >= 0.55
            and foreground_ratio >= 0.25
            and appearance_ratio >= 0.55
            and boundary_support >= 0.45
            and silhouette_iou >= 0.32
        )
        # A tightly occluded real top part may expose a narrow but very clean
        # core.  Accept that core only when current RGB-D evidence is much
        # stronger than the ordinary gate; the taught-outline fusion then
        # completes it from the original image.  This recovers unseen layouts
        # without lowering the final recognition/side/orientation thresholds.
        strong_partial_core = bool(
            pca_ratio_score >= 0.40
            and foreground_ratio >= 0.80
            and appearance_ratio >= 0.80
            and boundary_support >= 0.70
            and silhouette_iou >= 0.28
        )
        strong_geometry_core = bool(
            confidence >= 0.50
            and pca_ratio_score >= 0.65
            and foreground_ratio >= 0.90
            and boundary_support >= 0.75
            and silhouette_iou >= 0.33
            and (
                local_area_ratio is None
                or 0.60 <= local_area_ratio <= 1.40
            )
        )
        # A pale, flat face can have little height contrast against a warped
        # plastic bin even though the network found its exact perimeter. Do
        # not lower the ordinary depth gate: admit this special case only when
        # six independent current-frame/taught-shape checks are all strong.
        # The minimum foreground still requires a real aligned-depth seed.
        strong_rgb_shape_core = bool(
            confidence >= 0.75
            and pca_ratio_score >= 0.80
            and foreground_ratio >= 0.15
            and appearance_ratio >= 0.90
            and boundary_support >= 0.85
            and silhouette_iou >= 0.75
            and local_area_ratio is not None
            and 0.65 <= local_area_ratio <= 1.35
        )
        # Dark or low-relief parts can sit almost level with a warped bin
        # bottom. Their aligned-depth foreground may cover only a few percent
        # even when the network perimeter is exact. Keep this path independent
        # of colour polarity and require high network confidence, metric scale,
        # PCA shape, taught silhouette and near-perfect current-image boundary
        # support before accepting the sparse depth seed.
        strong_source_outline_core = bool(
            confidence >= 0.85
            and pca_ratio_score >= 0.70
            and foreground_pixels >= 40
            and foreground_ratio >= 0.02
            and appearance_ratio >= 0.68
            and boundary_support >= 0.97
            and silhouette_iou >= 0.74
            and local_area_ratio is not None
            and 0.65 <= local_area_ratio <= 1.20
        )
        if not (
            ordinary_core
            or strong_partial_core
            or strong_geometry_core
            or strong_rgb_shape_core
            or strong_source_outline_core
        ):
            continue
        candidates.append(
            {
                "mask": mask,
                "area_px": area,
                "target_area_px": target_area,
                "confidence": confidence,
                "silhouette_iou": silhouette_iou,
                "pca_ratio_score": pca_ratio_score,
                "foreground_ratio": foreground_ratio,
                "appearance_ratio": appearance_ratio,
                "boundary_support": boundary_support,
                "local_area_ratio": local_area_ratio,
                "strong_partial_core": strong_partial_core and not ordinary_core,
                "strong_geometry_core": (
                    strong_geometry_core and not ordinary_core
                ),
                "strong_rgb_shape_core": (
                    strong_rgb_shape_core
                    and not ordinary_core
                    and not strong_partial_core
                    and not strong_geometry_core
                ),
                "strong_source_outline_core": (
                    strong_source_outline_core
                    and not ordinary_core
                    and not strong_partial_core
                    and not strong_geometry_core
                    and not strong_rgb_shape_core
                ),
            }
        )

    selected: list[dict[str, Any]] = []
    covered = np.zeros(depth_mm.shape, bool)
    for candidate in sorted(
        candidates,
        key=lambda item: (
            float(item["confidence"]),
            float(item["boundary_support"]),
            float(item["silhouette_iou"]),
        ),
        reverse=True,
    ):
        support = candidate["mask"] > 0
        novel_ratio = float(
            np.count_nonzero(support & ~covered)
            / max(int(np.count_nonzero(support)), 1)
        )
        local_area_ratio = candidate.get("local_area_ratio")
        # A low-confidence proposal can be the union of two touching parts.
        # If one constituent has already been selected, recover only the
        # dominant residual component and re-run independent RGB-D/shape
        # evidence. This fixes the object boundary instead of weakening the
        # physical-size rejection for an oversized composite.
        if (
            np.any(covered)
            and local_area_ratio is not None
            and 1.35 < float(local_area_ratio) <= 1.75
            and 0.32 <= novel_ratio <= 0.75
            and float(candidate["confidence"]) >= 0.20
        ):
            covered_band = cv2.dilate(
                np.uint8(covered) * 255, np.ones((5, 5), np.uint8)
            ) > 0
            residual = np.uint8(support & ~covered_band) * 255
            component_count, component_labels, component_stats, _ = (
                cv2.connectedComponentsWithStats(residual)
            )
            if component_count > 1:
                residual_index = 1 + int(
                    np.argmax(component_stats[1:, cv2.CC_STAT_AREA])
                )
                residual_mask = np.uint8(
                    component_labels == residual_index
                ) * 255
                residual_area = int(np.count_nonzero(residual_mask))
                residual_total = max(int(np.count_nonzero(residual)), 1)
                residual_ratio = float(
                    residual_area
                    / max(float(candidate["target_area_px"] or 1.0), 1.0)
                )
                residual_dominance = float(residual_area / residual_total)
                try:
                    _, residual_pca_ratio = mask_pca_angle(residual_mask)
                    residual_pca_score = float(
                        math.exp(
                            -abs(
                                math.log(
                                    max(residual_pca_ratio, 1e-6)
                                    / max(expected_pca_ratio, 1e-6)
                                )
                            )
                        )
                    )
                except ValueError:
                    residual_pca_score = 0.0
                residual_foreground_pixels = int(
                    np.count_nonzero((residual_mask > 0) & foreground)
                )
                residual_foreground_ratio = float(
                    residual_foreground_pixels / max(residual_area, 1)
                )
                residual_appearance_ratio = float(
                    np.count_nonzero(
                        (residual_mask > 0) & (lab_distance <= 72.0)
                    )
                    / max(residual_area, 1)
                )
                residual_edge = cv2.morphologyEx(
                    residual_mask,
                    cv2.MORPH_GRADIENT,
                    np.ones((3, 3), np.uint8),
                ) > 0
                residual_boundary_support = float(
                    np.count_nonzero(residual_edge & source_boundary)
                    / max(int(np.count_nonzero(residual_edge)), 1)
                )
                residual_silhouette_iou = _canonical_silhouette_iou(
                    residual_mask,
                    np.asarray(common_mask),
                    expected_pca_offsets_deg,
                )
                residual_valid = bool(
                    residual_dominance >= 0.90
                    and 0.65 <= residual_ratio <= 1.20
                    and residual_pca_score >= 0.78
                    and residual_foreground_pixels >= 40
                    and residual_foreground_ratio >= 0.02
                    and residual_appearance_ratio >= 0.72
                    and residual_boundary_support >= 0.97
                    and residual_silhouette_iou >= 0.78
                )
                if residual_valid:
                    candidate.update(
                        {
                            "mask": residual_mask,
                            "area_px": residual_area,
                            "silhouette_iou": residual_silhouette_iou,
                            "pca_ratio_score": residual_pca_score,
                            "foreground_ratio": residual_foreground_ratio,
                            "appearance_ratio": residual_appearance_ratio,
                            "boundary_support": residual_boundary_support,
                            "local_area_ratio": residual_ratio,
                            "overlap_residual_core": True,
                            "overlap_parent_area_ratio": local_area_ratio,
                            "overlap_residual_dominance": residual_dominance,
                        }
                    )
                    support = residual_mask > 0
                    novel_ratio = float(
                        np.count_nonzero(support & ~covered)
                        / max(int(np.count_nonzero(support)), 1)
                    )
        if novel_ratio < 0.45:
            continue
        candidate["novel_ratio"] = novel_ratio
        selected.append(candidate)
        covered |= support

    if not selected:
        return None
    scene_evidence = foreground & (lab_distance <= 72.0)
    evidence_coverage = float(
        np.count_nonzero(covered & scene_evidence)
        / max(int(np.count_nonzero(scene_evidence)), 1)
    )
    # Coverage alone cannot distinguish a missing part from the many small,
    # disconnected lower-layer/rim fragments that remain visible around a
    # complete set of top instances.  Measure the largest *connected* current
    # RGB-D residual against one taught part at the current metric scale.  This
    # remains count-free and layout-free: it asks only whether the uncovered
    # source pixels contain enough contiguous support to be another physical
    # instance.
    uncovered = np.uint8(scene_evidence & ~covered) * 255
    uncovered = cv2.morphologyEx(
        uncovered, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        uncovered
    )
    largest_uncovered_area = int(
        np.max(component_stats[1:, cv2.CC_STAT_AREA])
        if component_count > 1
        else 0
    )
    selected_target_areas = [
        float(item["target_area_px"])
        for item in selected
        if item.get("target_area_px") is not None
        and float(item["target_area_px"]) > 0
    ]
    taught_target_areas = [
        float(source_area)
        for source_area, _ in expected_area_depth_samples
        if float(source_area) > 0
    ]
    current_target_area = float(
        np.median(selected_target_areas)
        if selected_target_areas
        else np.median(taught_target_areas)
        if taught_target_areas
        else 1.0
    )
    uncovered_component_area_ratio = float(
        largest_uncovered_area / max(current_target_area, 1.0)
    )
    missing_instance_evidence = bool(uncovered_component_area_ratio >= 0.25)
    # Do not turn a set of independently validated physical instances into a
    # complete accelerator failure merely because uncovered scene foreground
    # crosses a global coverage threshold.  That foreground can be a lower
    # stacked edge, a depth speckle, or a genuinely missed part.  The caller
    # already routes incomplete evidence through taught-outline/RGB-D
    # reconciliation (coverage < 0.84), where every completed outline is
    # checked against the current source image.  Returning ``None`` here used
    # to make otherwise correct 7-part scenes at 0.715--0.719 coverage silently
    # fall back to the multi-second legacy search.
    masks = [item.pop("mask") for item in selected]
    return masks, {
        "segmentation_mode": "accelerated_rgbd_evidence",
        "proposal_method": "fastsam_rgbd_taught_shape",
        "candidate_count_before_filter": len(accelerated.get("proposals", [])),
        "candidate_count": len(masks),
        "accelerated_inference_ms": float(accelerated.get("inference_ms", 0.0)),
        "accelerated_proposal_roundtrip_ms": round(proposal_roundtrip_ms, 3),
        "accelerated_validation_ms": round(
            (time.perf_counter() - validation_started) * 1000.0, 3
        ),
        "accelerated_total_ms": round(
            (time.perf_counter() - accelerated_started) * 1000.0, 3
        ),
        "accelerated_roi_crop_px": {
            "x": int(roi_x),
            "y": int(roi_y),
            "width": int(roi_width),
            "height": int(roi_height),
        },
        "accelerated_scene_evidence_coverage": round(evidence_coverage, 6),
        "accelerated_scene_evidence_incomplete": bool(evidence_coverage < 0.84),
        "accelerated_largest_uncovered_component_area_px": largest_uncovered_area,
        "accelerated_uncovered_component_area_ratio": round(
            uncovered_component_area_ratio, 6
        ),
        "accelerated_missing_instance_evidence": missing_instance_evidence,
        "accelerated_proposal_diagnostics": [
            {
                key: (
                    round(float(value), 6)
                    if value is not None
                    else None
                )
                for key, value in item.items()
            }
            for item in selected
        ],
        "partial_dense_outline_fit_diagnostics": [],
        "partial_dense_recovery_active": False,
        "partial_dense_rgb_hole_recovery_active": False,
        "partial_dense_selected_layout": None,
    }


def _blue_bin_background(
    color: np.ndarray, depth: np.ndarray, roi: np.ndarray, recorded: np.ndarray,
    max_height_mm: float,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Track a displaced blue bin using exposed floor, never the part depths."""
    valid = (roi > 0) & (recorded > 0)
    minimum = max(2000, int(0.08 * np.count_nonzero(roi)))
    if np.count_nonzero(valid) < minimum:
        return recorded, None
    level = float(np.median(recorded[valid]))
    blue, green, red = cv2.split(color.astype(np.int16))
    samples = (
        valid & (depth > 0) & (blue - red > 45) & (blue - green > 12)
        & (np.abs(depth.astype(np.float32) - level) < 65)
    )
    if np.count_nonzero(samples) < minimum:
        return recorded, None
    median = float(np.median(depth[samples]))
    inliers = samples & (np.abs(depth.astype(np.float32) - median) <= 7)
    y, x = np.nonzero(inliers)
    if len(x) < max(minimum, 0.55 * np.count_nonzero(samples)):
        return recorded, None
    # A strip of sidewall is not enough support for a plane across the ROI.
    hull = cv2.convexHull(np.column_stack((x, y)).astype(np.int32))
    if cv2.contourArea(hull) < 0.25 * np.count_nonzero(roi):
        return recorded, None
    design = np.column_stack((x, y, np.ones(len(x))))
    coeff = np.linalg.lstsq(design, depth[inliers], rcond=None)[0]
    fitted = design @ coeff
    offset = float(np.median(fitted - recorded[inliers]))
    if (not 6 <= abs(offset) <= 60 or np.linalg.norm(coeff[:2]) > 0.06
            or np.median(np.abs(fitted - depth[inliers])) > 3):
        return recorded, None
    # Preserve all invalid pixels, raw XYZ, recipe and on-disk calibration.
    yy, xx = np.ogrid[:depth.shape[0], :depth.shape[1]]
    plane = coeff[0] * xx + coeff[1] * yy + coeff[2]
    # Tall stacks crossing the configured upper gate are not a reliable
    # floor-relative scene. Keep their original calibrated segmentation.
    neutral = valid & (depth > 0) & (blue - red < 30)
    if np.count_nonzero(neutral) < minimum:
        return recorded, None
    height_p90 = float(np.percentile(plane[neutral] - depth[neutral], 90))
    if height_p90 > max_height_mm:
        return recorded, {"height_out_of_range_mm": round(height_p90, 1)}
    return np.where(valid, plane, recorded).astype(np.float32), {
        "offset_mm": round(offset, 2), "support_pixels": len(x),
        "floor_depth_mm": median,
    }


def _detect_parts_full_frame(
    color: np.ndarray,
    depth_mm: np.ndarray,
    xyz_mm: np.ndarray,
    roi_mask: np.ndarray,
    recipe: dict[str, Any],
    *,
    background_depth: np.ndarray | None,
    min_height_mm: float,
    max_height_mm: float,
    table_zero_image_deg: float,
    min_score: float,
    min_margin: float,
) -> dict[str, Any]:
    _detect_started = time.perf_counter()
    # The production camera is rigidly mounted.  Scaling by the ROI median is
    # unsafe in a bin because that median often belongs to the bin bottom rather
    # than to a part; use the enrolled pixel footprint for proposal splitting and
    # let the later millimetre-size score handle moderate distance changes.
    expected_area = expected_area_for_recipe(recipe, None)
    recognition_profile = str(recipe["manifest"].get("recognition_profile", "legacy_v1"))
    dense_rgbd_v2 = recognition_profile == RECOGNITION_PROFILE_DENSE_RGBD_V2
    top_stack_mode = bool(
        dense_rgbd_v2
        and recipe["manifest"].get("instance_selection_mode") == "top_per_stack"
    )
    size_samples: list[tuple[float, float]] = []
    area_depth_samples: list[tuple[float, float]] = []
    for side in SIDE_NAMES:
        meta = recipe["sides"][side]["meta"]
        records = list(meta.get("samples") or [meta])
        for record in records:
            source_area = record.get("source_area_px")
            source_depth = record.get("source_median_depth_mm")
            if (
                source_area
                and source_depth
                and np.isfinite(source_area)
                and np.isfinite(source_depth)
            ):
                area_depth_samples.append((float(source_area), float(source_depth)))
            major = record.get("size_major_mm")
            minor = record.get("size_minor_mm")
            if major and minor and np.isfinite(major) and np.isfinite(minor):
                size_samples.append((float(major), float(minor)))
    physical_size_bounds: dict[str, float] | None = None
    if dense_rgbd_v2 and size_samples:
        sizes = np.asarray(size_samples, np.float64)
        if len(sizes) >= 4:
            low = np.percentile(sizes, 5, axis=0) * 0.78
            high = np.percentile(sizes, 95, axis=0) * 1.22
        else:
            median = np.median(sizes, axis=0)
            low, high = median * 0.65, median * 1.50
        physical_size_bounds = {
            "major_min": float(low[0]),
            "major_max": float(high[0]),
            "minor_min": float(low[1]),
            "minor_max": float(high[1]),
        }
    expected_pca_ratio = float(
        np.median(
            [
                float(recipe["sides"][side]["meta"].get("pca_axis_ratio", 1.0))
                for side in SIDE_NAMES
            ]
        )
    )
    expected_pca_offsets_deg = [
        float(recipe["sides"][side]["meta"].get("pca_axis_offset_deg", 0.0))
        for side in SIDE_NAMES
    ]
    expected_lab_ab: list[tuple[float, float, float]] = []
    enrolled_lab_radius_90: list[float] = []
    for side in SIDE_NAMES:
        features = recipe["sides"][side]["features"]
        if all(name in features for name in ("lab_a", "lab_b")):
            valid = features["mask"] > 0
            if np.count_nonzero(valid) >= 100:
                lab_center = np.asarray(
                    [
                        float(np.median(features["lab_l"][valid])),
                        float(np.median(features["lab_a"][valid])),
                        float(np.median(features["lab_b"][valid])),
                    ],
                    np.float32,
                )
                expected_lab_ab.append(tuple(float(value) for value in lab_center))
                enrolled_lab = np.column_stack(
                    [
                        features["lab_l"][valid],
                        features["lab_a"][valid],
                        features["lab_b"][valid],
                    ]
                ).astype(np.float32)
                enrolled_lab_radius_90.append(
                    float(
                        np.percentile(
                            np.linalg.norm(enrolled_lab - lab_center, axis=1), 90
                        )
                    )
                )
    # Retain the real intra-part illumination range, while capping extreme
    # enrollment outliers so a displaced blue-bin wall cannot become a part.
    boundary_drift_lab_tolerance = float(
        np.clip(max(enrolled_lab_radius_90, default=72.0), 60.0, 72.0)
    )
    suppress_boundary_drift = bool(
        not dense_rgbd_v2
        and expected_pca_ratio >= 3.0
        and expected_lab_ab
        and background_depth is not None
    )
    diagnostics: dict[str, Any] = {}
    floor_adjustment = None
    if suppress_boundary_drift and background_depth.shape == depth_mm.shape:
        background_depth, floor_adjustment = _blue_bin_background(
            color, depth_mm, roi_mask, background_depth, max_height_mm
        )
        if floor_adjustment and "height_out_of_range_mm" in floor_adjustment:
            diagnostics.update(floor_adjustment)
            floor_adjustment = None
    accelerated_seed_masks: list[np.ndarray] = []
    accelerated_seed_match_futures: list[Any] = []
    accelerated_proposals = (
        _accelerated_instance_proposals(
            color,
            depth_mm,
            roi_mask,
            recipe,
            background_depth,
            min_height_mm,
            max_height_mm,
            expected_pca_offsets_deg,
            area_depth_samples,
            floor_adjusted=floor_adjustment is not None,
            diagnostics=diagnostics,
        )
        if background_depth is not None
        else None
    )
    if accelerated_proposals is not None:
        masks, segmentation = accelerated_proposals
        accelerated_seed_masks = [mask.copy() for mask in masks]
        # Matching the network's independently validated RGB-D cores does not
        # depend on the later complete-outline reconciliation. Start those
        # process jobs now so the CPU gallery comparison overlaps the local
        # source-boundary search. Only byte-identical final semantic masks are
        # allowed to consume a prefetched result below, preserving exact
        # recognition output; recovered or modified masks are matched normally.
        if (
            len(accelerated_seed_masks) >= 4
            and recipe.get("_recipes_root")
            and os.environ.get("PART_POSE_PROCESS_MATCHING", "0") == "1"
        ):
            seed_pool = _match_process_pool()
            seed_gallery_threads = _worker_gallery_threads_for_batch(
                len(accelerated_seed_masks)
            )
            accelerated_seed_match_futures = [
                seed_pool.submit(
                    _match_process_worker,
                    _match_process_payload(
                        color,
                        depth_mm,
                        xyz_mm,
                        seed_mask,
                        recipe,
                        table_zero_image_deg,
                        min_score,
                        min_margin,
                        True,
                        seed_gallery_threads,
                    ),
                )
                for seed_mask in accelerated_seed_masks
            ]
        accelerated_evidence_coverage = float(
            segmentation.get("accelerated_scene_evidence_coverage", 0.0)
        )
        accelerated_missing_instance_evidence = bool(
            segmentation.get("accelerated_missing_instance_evidence")
        )
        accelerated_partial_core_evidence = any(
            bool(item.get("strong_partial_core"))
            for item in segmentation.get("accelerated_proposal_diagnostics", [])
        )
        needs_seed_reconciliation = bool(
            (top_stack_mode or suppress_boundary_drift)
            and accelerated_evidence_coverage < 0.84
            and (
                accelerated_missing_instance_evidence
                or accelerated_partial_core_evidence
            )
        )
        if needs_seed_reconciliation and masks:
            accelerated_diagnostics = dict(segmentation)
            masks, segmentation = segment_instances(
                color,
                depth_mm,
                roi_mask,
                background_depth=background_depth,
                min_height_mm=min_height_mm,
                max_height_mm=max_height_mm,
                expected_area_px=expected_area,
                expected_pca_ratio=expected_pca_ratio,
                expected_lab_ab=expected_lab_ab or None,
                appearance_dense_fill=dense_rgbd_v2,
                top_surface_only=True,
                expected_area_depth_samples=area_depth_samples,
                suppress_boundary_drift=suppress_boundary_drift,
                boundary_drift_lab_tolerance=boundary_drift_lab_tolerance,
                recover_partial_dense=True,
                expected_shape_mask=recipe.get("common_mask"),
                expected_outline_masks=[
                    recipe["sides"][side]["features"]["mask"]
                    for side in SIDE_NAMES
                ],
                expected_pca_offsets_deg=expected_pca_offsets_deg,
                initial_instance_masks=masks,
            )
            segmentation["accelerated_seed_diagnostics"] = accelerated_diagnostics
            segmentation["accelerated_inference_ms"] = accelerated_diagnostics.get(
                "accelerated_inference_ms"
            )
            segmentation["accelerated_scene_evidence_coverage"] = (
                accelerated_diagnostics.get("accelerated_scene_evidence_coverage")
            )
            segmentation["accelerated_candidate_count"] = (
                accelerated_diagnostics.get("candidate_count")
            )
            segmentation["accelerated_seed_reconciliation"] = True
            segmentation["accelerated_seed_reconciliation_reason"] = (
                "top_stack_surface_selection"
                if top_stack_mode
                else "proposal_evidence_coverage_incomplete"
            )
            segmentation["proposal_method"] = "accelerated_" + str(
                segmentation.get("proposal_method", "cores")
            )
        else:
            segmentation["accelerated_seed_reconciliation"] = False
            segmentation["accelerated_seed_reconciliation_reason"] = (
                "direct_current_frame_evidence_complete"
            )
    else:
        masks, segmentation = segment_instances(
            color,
            depth_mm,
            roi_mask,
            background_depth=background_depth,
            min_height_mm=min_height_mm,
            max_height_mm=max_height_mm,
            expected_area_px=expected_area,
            expected_pca_ratio=expected_pca_ratio,
            expected_lab_ab=expected_lab_ab or None,
            appearance_dense_fill=dense_rgbd_v2,
            top_surface_only=top_stack_mode,
            expected_area_depth_samples=area_depth_samples,
            suppress_boundary_drift=suppress_boundary_drift,
            boundary_drift_lab_tolerance=boundary_drift_lab_tolerance,
            recover_partial_dense=suppress_boundary_drift,
            # The legacy elongated dense path also needs the taught outline when
            # deciding whether a full-area proposal is a real top part or merely a
            # gap/lower-rim cell. Passing it is read-only; ordinary component and
            # structured-grid outputs are unchanged unless partial recovery is
            # actually evaluated.
            expected_shape_mask=(
                recipe.get("common_mask")
                if (top_stack_mode or suppress_boundary_drift)
                else None
            ),
            expected_outline_masks=(
                [recipe["sides"][side]["features"]["mask"] for side in SIDE_NAMES]
                if suppress_boundary_drift
                else None
            ),
            expected_pca_offsets_deg=(
                expected_pca_offsets_deg
                if (top_stack_mode or suppress_boundary_drift)
                else None
            ),
        )
    if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
        print(f"[detect-timing] segmentation_ms={(time.perf_counter()-_detect_started)*1000.0:.1f}", flush=True)
    recognition_masks = segmentation.pop("_recognition_masks", masks)
    if len(recognition_masks) != len(masks):
        recognition_masks = masks
    segmentation.update(diagnostics)
    if floor_adjustment:
        segmentation["blue_bin_floor"] = floor_adjustment
    segmentation["recognition_profile"] = recognition_profile
    complete_outline_masks: list[np.ndarray] | None = None
    complete_outline_diagnostics: list[dict[str, Any]] = []
    if top_stack_mode and masks:
        # Dense-v2 recipes are used in arbitrary production layouts.  The
        # mutually-exclusive RGB-D masks are reliable recognition cores, but
        # an adjacent top stack can occlude half of a part and make that core
        # a visibly incomplete physical contour.  Fit the taught rigid outline
        # independently around every local core; do not assume rows, a fixed
        # count, or exclusive full-outline ownership.
        fused_hypotheses = sorted(
            (
                item
                for item in segmentation.get(
                    "layout_free_outline_hypotheses", []
                )
                if item.get("selected_for_fusion")
                and item.get("fusion_output_index") is not None
            ),
            key=lambda item: int(item["fusion_output_index"]),
        )
        fused_count = len(fused_hypotheses)
        accelerated_direct_diagnostics = segmentation.get(
            "accelerated_proposal_diagnostics", []
        )
        accelerated_complete_source_masks = bool(
            segmentation.get("proposal_method") == "fastsam_rgbd_taught_shape"
            and not segmentation.get("accelerated_seed_reconciliation")
            and len(accelerated_direct_diagnostics) == len(masks)
            and all(
                not item.get("strong_partial_core")
                and 0.72 <= float(item.get("local_area_ratio") or 0.0) <= 1.30
                and float(item.get("silhouette_iou", 0.0)) >= 0.40
                and float(item.get("boundary_support", 0.0)) >= 0.70
                for item in accelerated_direct_diagnostics
            )
        )
        if accelerated_complete_source_masks:
            # These are complete contours extracted from this exact RGB-D
            # frame, not generated template outlines.  Re-fitting the taught
            # silhouette would both repeat hundreds of local pose trials and
            # risk moving a correct source boundary toward a neighbouring
            # edge.  The strict checks above are per instance and deliberately
            # fall back to the fitter for every partial or ambiguous core.
            complete_outline_masks = [mask.copy() for mask in masks]
            complete_outline_diagnostics = [
                {
                    "applied": True,
                    "source_edge_fit_score": float(
                        item.get("silhouette_iou", 0.0)
                    ),
                    "source_edge_support_ratio": float(
                        item.get("boundary_support", 0.0)
                    ),
                    "input_coverage_ratio": 1.0,
                    "target_area_ratio": float(item.get("local_area_ratio", 0.0)),
                    "source": "accelerated_current_rgbd_complete_contour",
                }
                for item in accelerated_direct_diagnostics
            ]
        elif (
            segmentation.get("accelerated_seed_reconciliation")
            and segmentation.get("layout_free_fusion_applied")
            and 0 < fused_count <= len(masks)
        ):
            # These first masks are already complete rigid taught outlines
            # selected by independent current RGB-D perimeter and interior
            # evidence. Re-fitting all of them repeats the same search and used
            # about 200 ms. Only any retained heavily-occluded fallback cores
            # still need the local completion fitter.
            complete_outline_masks = [mask.copy() for mask in masks[:fused_count]]
            complete_outline_diagnostics = [
                {
                    "applied": True,
                    "source_edge_fit_score": float(item.get("score", 0.0)),
                    "source_edge_support_ratio": float(
                        item.get("strict_edge_support_ratio", 0.0)
                    ),
                    "input_coverage_ratio": 1.0,
                    "target_area_ratio": 1.0,
                    "source": "layout_free_rgbd_taught_outline",
                }
                for item in fused_hypotheses
            ]
            fallback_masks = masks[fused_count:]
            if fallback_masks:
                fitted_fallbacks, fallback_diagnostics = (
                    _fit_taught_outlines_to_source_edges(
                        fallback_masks,
                        color,
                        depth_mm,
                        [
                            recipe["sides"][side]["features"]["mask"]
                            for side in SIDE_NAMES
                        ],
                        tuple(1 for _ in fallback_masks),
                        area_depth_samples,
                        preserve_overlaps=True,
                        anchor_each_mask=True,
                    )
                )
                complete_outline_masks.extend(fitted_fallbacks)
                complete_outline_diagnostics.extend(fallback_diagnostics)
        else:
            complete_outline_masks, complete_outline_diagnostics = (
                _fit_taught_outlines_to_source_edges(
                    masks,
                    color,
                    depth_mm,
                    [
                        recipe["sides"][side]["features"]["mask"]
                        for side in SIDE_NAMES
                    ],
                    tuple(1 for _ in masks),
                    area_depth_samples,
                    preserve_overlaps=True,
                    anchor_each_mask=True,
                )
            )
        if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
            print(f"[detect-timing] outline_fit_total_ms={(time.perf_counter()-_detect_started)*1000.0:.1f}", flush=True)
        for diagnostic in complete_outline_diagnostics:
            diagnostic["trusted_for_reporting"] = bool(
                diagnostic.get("applied")
                and float(diagnostic.get("source_edge_fit_score", 0.0)) >= 0.25
                and float(diagnostic.get("source_edge_support_ratio", 0.0)) >= 0.50
                and float(diagnostic.get("input_coverage_ratio", 0.0)) >= 0.84
                and 0.84 <= float(diagnostic.get("target_area_ratio", 0.0)) <= 1.10
            )
        incomplete_core_indices = [
            index
            for index, diagnostic in enumerate(complete_outline_diagnostics)
            if not diagnostic.get("trusted_for_reporting")
            and float(diagnostic.get("target_area_ratio", 0.0)) < 0.42
        ]
        if incomplete_core_indices and len(incomplete_core_indices) < len(masks):
            discarded = set(incomplete_core_indices)
            retained = [index for index in range(len(masks)) if index not in discarded]
            masks = [masks[index] for index in retained]
            recognition_masks = [recognition_masks[index] for index in retained]
            complete_outline_masks = [
                complete_outline_masks[index] for index in retained
            ]
            complete_outline_diagnostics = [
                complete_outline_diagnostics[index] for index in retained
            ]
        segmentation["incomplete_outline_core_discarded_count"] = len(
            incomplete_core_indices
        )
        segmentation["incomplete_outline_core_discarded_indices"] = (
            incomplete_core_indices
        )
        segmentation["independent_complete_outline_fit_enabled"] = True
        segmentation["independent_complete_outline_fit_diagnostics"] = (
            complete_outline_diagnostics
        )
        segmentation["independent_complete_outline_fit_count"] = sum(
            bool(item.get("trusted_for_reporting"))
            for item in complete_outline_diagnostics
        )
    else:
        segmentation["incomplete_outline_core_discarded_count"] = 0
        segmentation["incomplete_outline_core_discarded_indices"] = []
        segmentation["independent_complete_outline_fit_enabled"] = False
        segmentation["independent_complete_outline_fit_diagnostics"] = []
        segmentation["independent_complete_outline_fit_count"] = 0
    roi_inner = cv2.erode(roi_mask, np.ones((7, 7), np.uint8))
    roi_border = (roi_mask > 0) & (roi_inner == 0)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    trusted_accelerated_pose = bool(
        segmentation.get("proposal_method") == "fastsam_rgbd_taught_shape"
        or str(segmentation.get("proposal_method", "")).startswith("accelerated_")
    )
    accelerated_core_semantics = bool(
        segmentation.get("accelerated_seed_reconciliation")
        and segmentation.get("layout_free_fusion_applied")
    )
    semantic_outline_masks: list[np.ndarray | None] = [None] * len(masks)
    spatial_calibration = recipe.get("face_spatial_calibration", {})
    semantic_outline_recipe_eligible = bool(
        not spatial_calibration.get("enabled")
        and int(spatial_calibration.get("sample_count", 0)) >= 8
        and float(spatial_calibration.get("leave_one_out_accuracy", 0.0)) >= 0.75
        and float(spatial_calibration.get("median_margin", 0.0)) >= 0.06
    )
    if (
        semantic_outline_recipe_eligible
        and trusted_accelerated_pose
        and not accelerated_core_semantics
        and masks
    ):
        all_instance_cores = np.zeros_like(roi_mask, np.uint8)
        for instance_mask in masks:
            all_instance_cores[instance_mask > 0] = 255
        for mask_index, instance_mask in enumerate(masks):
            outline_mask = None
            if (
                complete_outline_masks is not None
                and mask_index < len(complete_outline_masks)
                and mask_index < len(complete_outline_diagnostics)
                and complete_outline_diagnostics[mask_index].get(
                    "trusted_for_reporting"
                )
                and not np.array_equal(
                    complete_outline_masks[mask_index], instance_mask
                )
            ):
                outline_mask = complete_outline_masks[mask_index].copy()
            else:
                outline_mask = cv2.dilate(
                    instance_mask, np.ones((5, 5), np.uint8)
                )
            outline_mask[roi_mask == 0] = 0
            outline_mask[
                (all_instance_cores > 0) & (instance_mask == 0)
            ] = 0
            base_area = max(int(np.count_nonzero(instance_mask)), 1)
            expansion_ratio = float(
                np.count_nonzero(outline_mask) / base_area
            )
            if (
                1.05 <= expansion_ratio <= 1.35
                and not np.array_equal(outline_mask, instance_mask)
            ):
                semantic_outline_masks[mask_index] = outline_mask
    prefetched_match_futures: list[Any | None] = [None] * len(masks)
    if accelerated_seed_match_futures:
        unused_seed_indices = set(range(len(accelerated_seed_masks)))
        for final_index, recognition_mask in enumerate(recognition_masks):
            for seed_index in tuple(unused_seed_indices):
                if np.array_equal(
                    recognition_mask, accelerated_seed_masks[seed_index]
                ):
                    prefetched_match_futures[final_index] = (
                        accelerated_seed_match_futures[seed_index]
                    )
                    unused_seed_indices.remove(seed_index)
                    break

    def evaluate_mask(
        bundle: tuple[int, np.ndarray, np.ndarray, np.ndarray | None],
        matched: tuple[
            dict[str, Any], dict[str, Any] | None, dict[str, Any] | None
        ]
        | None = None,
    ) -> dict[str, Any]:
        mask_index, mask, recognition_mask, semantic_outline_mask = bundle
        semantic_mask = (
            recognition_mask if accelerated_core_semantics else mask
        )
        item = (
            matched[0]
            if matched is not None
            else match_instance(
                color,
                depth_mm,
                xyz_mm,
                semantic_mask,
                recipe,
                table_zero_image_deg=table_zero_image_deg,
                min_score=min_score,
                min_margin=min_margin,
                trusted_complete_outline_pose=trusted_accelerated_pose,
            )
        )
        source_outline_item = None
        if (
            semantic_outline_mask is not None
            and float(item.get("side_margin", 1.0)) <= 0.01
        ):
            source_outline_item = (
                matched[2]
                if matched is not None
                else match_instance(
                    color,
                    depth_mm,
                    xyz_mm,
                    semantic_outline_mask,
                    recipe,
                    table_zero_image_deg=table_zero_image_deg,
                    min_score=min_score,
                    min_margin=min_margin,
                    trusted_complete_outline_pose=trusted_accelerated_pose,
                )
            )
        if source_outline_item is not None:
            expansion_ratio = float(
                np.count_nonzero(semantic_outline_mask)
                / max(int(np.count_nonzero(semantic_mask)), 1)
            )
            outline_preferred = _prefer_source_outline_semantics(
                item,
                source_outline_item,
                spatial_calibration,
                expansion_ratio,
            )
            diagnostic = {
                "evaluated": True,
                "applied": outline_preferred,
                "expansion_ratio": round(expansion_ratio, 6),
                "primary_side": item.get("best_side"),
                "primary_margin": item.get("side_margin"),
                "primary_score": item.get("score"),
                "source_outline_side": source_outline_item.get("best_side"),
                "source_outline_margin": source_outline_item.get("side_margin"),
                "source_outline_score": source_outline_item.get("score"),
            }
            if outline_preferred:
                for key in (
                    "contour",
                    "center_color_px",
                    "position_camera_mm",
                    "physical_size_mm",
                    "sensor_fusion",
                    "surface_lab_median",
                ):
                    if key in item:
                        source_outline_item[key] = item[key]
                item = source_outline_item
            item["source_outline_semantic_recheck"] = diagnostic
        recognition_area_ratio = float(
            np.count_nonzero(recognition_mask) / max(expected_area, 1.0)
        )
        pose_source = "complete_outline"
        if accelerated_core_semantics:
            pose_source = "accelerated_rgbd_visible_core"
        if (
            not accelerated_core_semantics
            and
            not np.array_equal(recognition_mask, mask)
            and 0.55 <= recognition_area_ratio <= 1.45
        ):
            recognition_item = (
                matched[1]
                if matched is not None
                else match_instance(
                    color,
                    depth_mm,
                    xyz_mm,
                    recognition_mask,
                    recipe,
                    table_zero_image_deg=table_zero_image_deg,
                    min_score=min_score,
                    min_margin=min_margin,
                    trusted_complete_outline_pose=trusted_accelerated_pose,
                )
            )
            if recognition_item is None:
                raise RuntimeError("缺少可见核心匹配结果")
            # Complete taught outlines are the stable support for side and
            # acceptance.  Only direction comes from the source-derived RGB-D
            # core, and only when that core independently retains most of one
            # part.  This prevents a generated outline from injecting its
            # proposal angle while refusing to let a small fragment corrupt
            # front/back or physical-size decisions.
            for side in SIDE_NAMES:
                source_record = recognition_item["scores_by_side"][side]
                target_record = item["scores_by_side"][side]
                if float(source_record.get("score", 0.0)) + 0.08 < float(
                    target_record.get("score", 0.0)
                ):
                    continue
                for key in (
                    "angle_image_deg",
                    "orientation_half_turn_margin",
                    "orientation_alternative_angle_image_deg",
                    "orientation_candidate_scores",
                    "orientation_evidence_source",
                ):
                    if key in source_record:
                        target_record[key] = source_record[key]
                pose_source = "rgbd_visible_core"
        item["orientation_pose_source"] = pose_source
        item["orientation_core_area_ratio"] = round(
            recognition_area_ratio, 6
        )
        mask_area = int(np.count_nonzero(mask))
        area_ratio = mask_area / max(expected_area, 1.0)
        depth_valid_ratio = float(np.count_nonzero((mask > 0) & (depth_mm > 0)) / max(mask_area, 1))
        blur_values = laplacian[mask > 0]
        blur_score = float(np.var(blur_values)) if blur_values.size else 0.0
        roi_border_contact_px = int(np.count_nonzero((mask > 0) & roi_border))
        roi_border_contact_ratio = roi_border_contact_px / max(mask_area, 1)
        contacts_roi = roi_border_contact_px > 0
        # A three-pixel ROI safety band may catch a harmless end-cap or a thin
        # bin-wall bridge.  Reject only substantial contact, or a border contact
        # combined with a clearly incomplete footprint.
        touches_roi = bool(
            contacts_roi
            and (roi_border_contact_ratio >= 0.06 or area_ratio < 0.60)
        )
        quality_reasons: list[str] = []
        if touches_roi:
            quality_reasons.append("instance_touches_roi_border")
        if not 0.28 <= area_ratio <= 2.0:
            quality_reasons.append("instance_area_out_of_recipe_range")
        minimum_depth_valid_ratio = 0.45 if top_stack_mode else 0.65
        if depth_valid_ratio < minimum_depth_valid_ratio:
            quality_reasons.append("depth_valid_ratio_too_low")
        if blur_score < 8.0:
            quality_reasons.append("rgb_too_blurry")
        physical_size = item.get("physical_size_mm")
        physical_size_in_range = None
        physical_size_assessment = None
        if physical_size_bounds and physical_size:
            selected_side_record = item.get("scores_by_side", {}).get(
                item.get("best_side"), {}
            )
            taught_shape_iou = float(
                selected_side_record.get("channels", {}).get(
                    "silhouette_iou", 0.0
                )
            )
            local_depth_values = depth_mm[(mask > 0) & (depth_mm > 0)]
            local_depth = (
                float(np.median(local_depth_values))
                if local_depth_values.size
                else None
            )
            physical_size_assessment = _assess_physical_size(
                (float(physical_size["major"]), float(physical_size["minor"])),
                physical_size_bounds,
                mask_area_px=mask_area,
                current_depth_mm=local_depth,
                expected_area_depth_samples=area_depth_samples,
                depth_valid_ratio=depth_valid_ratio,
                allow_area_fallback=bool(top_stack_mode and item["accepted"]),
                # The learned silhouette is independent of metric XYZ. A
                # complete visible RGB outline can score in the low 0.60s
                # when the aligned-depth core loses one end in a dense stack;
                # the fallback below still requires a valid minor axis and
                # can never excuse an oversized proposal.
                shape_consistent=bool(taught_shape_iou >= 0.60),
                allow_shape_fallback=bool(top_stack_mode and item["accepted"]),
            )
            physical_size_in_range = physical_size_assessment["axis_in_range"]
            if physical_size_assessment["area_fallback_applied"]:
                item["warning_reasons"].append(
                    "physical_size_axis_unreliable_area_consistent"
                )
            elif physical_size_assessment["shape_fallback_applied"]:
                item["warning_reasons"].append(
                    "physical_size_major_axis_partial_shape_consistent"
                )
            elif not physical_size_assessment["passed"]:
                quality_reasons.append("physical_size_out_of_recipe_range")
        if quality_reasons:
            item["accepted"] = False
            item["side"] = "unknown"
            item["reject_reasons"].extend(quality_reasons)
        item["mask_area_px"] = mask_area
        item["quality"] = {
            "area_ratio_to_recipe": round(area_ratio, 5),
            "depth_valid_ratio": round(depth_valid_ratio, 5),
            "minimum_depth_valid_ratio": minimum_depth_valid_ratio,
            "blur_score": round(blur_score, 3),
            "touches_roi_border": touches_roi,
            "contacts_roi_border": contacts_roi,
            "roi_border_contact_px": roi_border_contact_px,
            "roi_border_contact_ratio": round(roi_border_contact_ratio, 6),
            "physical_size_in_range": physical_size_in_range,
            "physical_size_gate_passed": (
                physical_size_assessment["passed"]
                if physical_size_assessment is not None
                else None
            ),
            "physical_size_area_ratio_to_recipe": (
                round(physical_size_assessment["normalized_area_ratio"], 6)
                if physical_size_assessment is not None
                and physical_size_assessment["normalized_area_ratio"] is not None
                else None
            ),
            "physical_size_area_fallback_applied": bool(
                physical_size_assessment is not None
                and physical_size_assessment["area_fallback_applied"]
            ),
            "physical_size_shape_fallback_applied": bool(
                physical_size_assessment is not None
                and physical_size_assessment["shape_fallback_applied"]
            ),
            "physical_size_bounds_mm": (
                {key: round(value, 3) for key, value in physical_size_bounds.items()}
                if physical_size_bounds
                else None
            ),
            "passed": not quality_reasons,
        }
        return item

    process_matching = bool(
        len(masks) >= 4
        and recipe.get("_recipes_root")
        and os.environ.get("PART_POSE_PROCESS_MATCHING", "0") == "1"
    )
    if process_matching:
        _match_started = time.perf_counter()
        if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
            print(f"[detect-timing] before_matching_ms={(time.perf_counter()-_detect_started)*1000.0:.1f}", flush=True)
        pool = _match_process_pool()
        worker_gallery_threads = _worker_gallery_threads_for_batch(len(masks))
        match_futures: list[tuple[Any, Any | None, Any | None]] = []
        for mask_index, (mask, recognition_mask, semantic_outline_mask) in enumerate(
            zip(masks, recognition_masks, semantic_outline_masks)
        ):
            semantic_mask = (
                recognition_mask if accelerated_core_semantics else mask
            )
            primary = prefetched_match_futures[mask_index]
            if primary is None:
                primary = pool.submit(
                    _match_process_worker,
                    _match_process_payload(
                        color,
                        depth_mm,
                        xyz_mm,
                        semantic_mask,
                        recipe,
                        table_zero_image_deg,
                        min_score,
                        min_margin,
                        trusted_accelerated_pose,
                        worker_gallery_threads,
                    ),
                )
            recognition_area_ratio = float(
                np.count_nonzero(recognition_mask) / max(expected_area, 1.0)
            )
            secondary = None
            if (
                not accelerated_core_semantics
                and
                not np.array_equal(recognition_mask, mask)
                and 0.55 <= recognition_area_ratio <= 1.45
            ):
                secondary = pool.submit(
                    _match_process_worker,
                    _match_process_payload(
                        color,
                        depth_mm,
                        xyz_mm,
                        recognition_mask,
                        recipe,
                        table_zero_image_deg,
                        min_score,
                        min_margin,
                        trusted_accelerated_pose,
                        worker_gallery_threads,
                    ),
                )
            match_futures.append((primary, secondary, None))
        resolved_matches: list[
            tuple[dict[str, Any], dict[str, Any] | None, Any | None]
        ] = []
        for mask_index, (primary, secondary, _) in enumerate(match_futures):
            primary_result = primary.result()
            secondary_result = (
                secondary.result() if secondary is not None else None
            )
            semantic_outline_future = None
            semantic_outline_mask = semantic_outline_masks[mask_index]
            if (
                semantic_outline_mask is not None
                and float(primary_result.get("side_margin", 1.0)) <= 0.01
            ):
                semantic_outline_future = pool.submit(
                    _match_process_worker,
                    _match_process_payload(
                        color,
                        depth_mm,
                        xyz_mm,
                        semantic_outline_mask,
                        recipe,
                        table_zero_image_deg,
                        min_score,
                        min_margin,
                        trusted_accelerated_pose,
                        worker_gallery_threads,
                    ),
                )
            resolved_matches.append(
                (primary_result, secondary_result, semantic_outline_future)
            )
        detections = [
            evaluate_mask(
                bundle,
                (
                    primary_result,
                    secondary_result,
                    (
                        semantic_outline_future.result()
                        if semantic_outline_future is not None
                        else None
                    ),
                ),
            )
            for bundle, (
                primary_result,
                secondary_result,
                semantic_outline_future,
            ) in zip(
                zip(
                    range(len(masks)),
                    masks,
                    recognition_masks,
                    semantic_outline_masks,
                ),
                resolved_matches,
            )
        ]
        if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
            print(f"[detect-timing] matching_wait_ms={(time.perf_counter()-_match_started)*1000.0:.1f}", flush=True)
    # Matching has no shared mutable model state.  The production workstation
    # has enough cores to evaluate up to eight instances concurrently, while
    # OpenCV itself remains single-threaded to avoid nested oversubscription.
    elif len(masks) >= 4:
        with ThreadPoolExecutor(max_workers=min(8, len(masks))) as executor:
            detections = list(
                executor.map(
                    evaluate_mask,
                    zip(
                        range(len(masks)),
                        masks,
                        recognition_masks,
                        semantic_outline_masks,
                    ),
                )
            )
    else:
        detections = [
            evaluate_mask(bundle)
            for bundle in zip(
                range(len(masks)),
                masks,
                recognition_masks,
                semantic_outline_masks,
            )
        ]
    batch_calibration = _batch_calibrate_surface_l(
        detections,
        recipe,
        min_score=min_score,
        min_margin=min_margin,
        table_zero_image_deg=table_zero_image_deg,
    )
    if os.environ.get("PART_POSE_MATCH_TIMING") == "1":
        print(f"[detect-timing] after_calibration_total_ms={(time.perf_counter()-_detect_started)*1000.0:.1f}", flush=True)
    if top_stack_mode:
        # Matching uses the conservative RGB-D top-surface core. For the
        # reported physical outline, restore two pixels lost to D2C resampling
        # without feeding that safety band back into side/angle decisions.
        # This fixed image-space tolerance is independent of part area.
        all_core = np.zeros_like(roi_mask, np.uint8)
        for mask in masks:
            all_core[mask > 0] = 255
        for mask_index, (item, mask) in enumerate(zip(detections, masks)):
            fit_diagnostic = (
                complete_outline_diagnostics[mask_index]
                if mask_index < len(complete_outline_diagnostics)
                else None
            )
            use_complete_outline = bool(
                fit_diagnostic is not None
                and fit_diagnostic.get("trusted_for_reporting")
                and complete_outline_masks is not None
                and mask_index < len(complete_outline_masks)
            )
            if use_complete_outline:
                outline_mask = complete_outline_masks[mask_index].copy()
            else:
                outline_mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
            outline_mask[roi_mask == 0] = 0
            if not use_complete_outline:
                outline_mask[(all_core > 0) & (mask == 0)] = 0
            contours, _ = cv2.findContours(
                outline_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                contour = max(contours, key=cv2.contourArea)
                item["recognition_contour"] = item["contour"]
                item["contour"] = contour[:, 0, :].astype(float).tolist()
                item["contour_source"] = (
                    "independent_taught_outline_rgbd_edge_fit"
                    if use_complete_outline
                    else "rgbd_core_plus_2px_d2c_band"
                )
                item["contour_fit_quality"] = fit_diagnostic
    # Keep recognition and acceptance untouched, then apply the presentation
    # order shared with the Gemini locator: minimum-Z 8 mm layers for the
    # object ranking, and match-descending box numbers for the result panel.
    detections.sort(key=lambda item: (not item["accepted"], -item["score"]))
    result = {
        "count": len(detections),
        "accepted_count": sum(item["accepted"] for item in detections),
        "rejected_count": sum(not item["accepted"] for item in detections),
        "segmentation": segmentation,
        "batch_surface_calibration": batch_calibration,
        "thresholds": {"min_score": min_score, "min_margin": min_margin},
        "detections": detections,
    }
    return apply_detection_presentation_order(result)


def _shift_detection_result_coordinates(
    result: dict[str, Any], offset_x: int, offset_y: int
) -> None:
    """Map a cropped recognition result back into the original color frame."""
    for item in result.get("detections", []):
        center = item.get("center_color_px")
        if isinstance(center, dict):
            center["x"] = float(center["x"]) + offset_x
            center["y"] = float(center["y"]) + offset_y
        for contour_name in ("contour", "recognition_contour"):
            contour = item.get(contour_name)
            if not isinstance(contour, list):
                continue
            for point in contour:
                if isinstance(point, list) and len(point) >= 2:
                    point[0] = float(point[0]) + offset_x
                    point[1] = float(point[1]) + offset_y

    segmentation = result.get("segmentation", {})
    for center in segmentation.get("layout_free_core_centers", []):
        if isinstance(center, list) and len(center) >= 2:
            center[0] = float(center[0]) + offset_x
            center[1] = float(center[1]) + offset_y
    for hypothesis in segmentation.get("layout_free_outline_hypotheses", []):
        center = hypothesis.get("center") if isinstance(hypothesis, dict) else None
        if isinstance(center, list) and len(center) >= 2:
            center[0] = float(center[0]) + offset_x
            center[1] = float(center[1]) + offset_y


def detect_parts(
    color: np.ndarray,
    depth_mm: np.ndarray,
    xyz_mm: np.ndarray,
    roi_mask: np.ndarray,
    recipe: dict[str, Any],
    *,
    background_depth: np.ndarray | None,
    min_height_mm: float,
    max_height_mm: float,
    table_zero_image_deg: float,
    min_score: float,
    min_margin: float,
) -> dict[str, Any]:
    """Recognize inside a bounded ROI crop, preserving full-frame coordinates."""
    roi_points = cv2.findNonZero(np.uint8(roi_mask > 0))
    disable_crop = os.environ.get("PART_POSE_DISABLE_ROI_CROP", "0") == "1"
    if roi_points is None or disable_crop:
        return _detect_parts_full_frame(
            color,
            depth_mm,
            xyz_mm,
            roi_mask,
            recipe,
            background_depth=background_depth,
            min_height_mm=min_height_mm,
            max_height_mm=max_height_mm,
            table_zero_image_deg=table_zero_image_deg,
            min_score=min_score,
            min_margin=min_margin,
        )

    roi_x, roi_y, roi_width, roi_height = cv2.boundingRect(roi_points)
    # The largest full-frame operation touching the ROI boundary uses a 17 px
    # morphology kernel.  A 24 px zero/background halo therefore preserves its
    # exact border context while removing most irrelevant camera pixels.
    halo = max(24, int(os.environ.get("PART_POSE_ROI_CROP_HALO_PX", "24")))
    x0 = max(0, roi_x - halo)
    y0 = max(0, roi_y - halo)
    x1 = min(color.shape[1], roi_x + roi_width + halo)
    y1 = min(color.shape[0], roi_y + roi_height + halo)
    if x0 == 0 and y0 == 0 and x1 == color.shape[1] and y1 == color.shape[0]:
        return _detect_parts_full_frame(
            color,
            depth_mm,
            xyz_mm,
            roi_mask,
            recipe,
            background_depth=background_depth,
            min_height_mm=min_height_mm,
            max_height_mm=max_height_mm,
            table_zero_image_deg=table_zero_image_deg,
            min_score=min_score,
            min_margin=min_margin,
        )

    cropped_result = _detect_parts_full_frame(
        np.ascontiguousarray(color[y0:y1, x0:x1]),
        np.ascontiguousarray(depth_mm[y0:y1, x0:x1]),
        np.ascontiguousarray(xyz_mm[y0:y1, x0:x1]),
        np.ascontiguousarray(roi_mask[y0:y1, x0:x1]),
        recipe,
        background_depth=(
            np.ascontiguousarray(background_depth[y0:y1, x0:x1])
            if background_depth is not None
            else None
        ),
        min_height_mm=min_height_mm,
        max_height_mm=max_height_mm,
        table_zero_image_deg=table_zero_image_deg,
        min_score=min_score,
        min_margin=min_margin,
    )
    _shift_detection_result_coordinates(cropped_result, x0, y0)
    cropped_result.setdefault("segmentation", {})["processing_crop_px"] = {
        "x": x0,
        "y": y0,
        "width": x1 - x0,
        "height": y1 - y0,
        "halo": halo,
    }
    return cropped_result


def annotate(color: np.ndarray, result: dict[str, Any]) -> np.ndarray:
    image = color.copy()
    for item in result["detections"]:
        contour = np.rint(np.asarray(item["contour"], np.float32)).astype(np.int32)
        side = item.get("side") if bool(item.get("accepted")) else "unknown"
        color_value = {
            "front": (146, 211, 66),   # #42d392
            "back": (255, 179, 79),    # #4fb3ff
            "unknown": (84, 180, 255), # #ffb454
        }.get(side, (84, 180, 255))
        cv2.polylines(image, [contour], True, color_value, 3, cv2.LINE_AA)
        label = str(item.get("display_number", item["index"]))
        x, y, _, _ = cv2.boundingRect(contour)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness = 0.68, 2
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
        box_x = max(0, x + 4)
        box_y = max(0, y + 4)
        box_w = text_width + 12
        box_h = text_height + baseline + 10
        cv2.rectangle(image, (box_x, box_y), (box_x + box_w, box_y + box_h), color_value, -1)
        cv2.putText(
            image,
            label,
            (box_x + 6, box_y + text_height + 5),
            font,
            scale,
            (8, 16, 23),
            thickness,
            cv2.LINE_AA,
        )
    return image
