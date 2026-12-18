#!/usr/bin/env python3
"""Validate loose-polygon white-paper enrollment on recorded Gemini RGB-D frames."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import load_capture
from core import (
    angular_error,
    enroll_side,
    extract_white_paper_part_mask,
    load_recipe,
    match_instance,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_REPORT = ROOT / "data" / "validation" / "white_paper_latest.json"
OVERLAY_ROOT = ROOT / "data" / "validation" / "white_paper_overlays"
SAMPLES = {
    "front": (
        "20260812_183423_052033",
        "20260812_183651_944059",
        "20260812_183817_431873",
    ),
    "back": (
        "20260812_183557_411263",
        "20260812_183730_893645",
        "20260812_183902_465925",
    ),
}
LOOSE_POLYGONS = (
    ((0.46, 0.37), (0.61, 0.37), (0.61, 0.62), (0.46, 0.62)),
    ((0.43, 0.35), (0.64, 0.35), (0.64, 0.65), (0.43, 0.65)),
    ((0.445, 0.36), (0.625, 0.355), (0.635, 0.635), (0.45, 0.645)),
)
ROTATIONS_DEG = (37.0, -53.0)
MIN_MASK_IOU = 0.93
MAX_AREA_VARIATION = 0.12
MAX_ANGLE_ERROR_DEG = 3.0
MIN_SCORE = 0.55
MIN_MARGIN = 0.025


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first = first > 0
    second = second > 0
    return float(np.count_nonzero(first & second) / max(1, np.count_nonzero(first | second)))


def rotate_rgbd(
    color: np.ndarray,
    depth: np.ndarray,
    xyz: np.ndarray,
    mask: np.ndarray,
    rotation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    moments = cv2.moments(mask)
    center = (
        moments["m10"] / max(moments["m00"], 1e-6),
        moments["m01"] / max(moments["m00"], 1e-6),
    )
    matrix = cv2.getRotationMatrix2D(center, -rotation_deg, 1.0)
    size = (color.shape[1], color.shape[0])
    rotated_color = cv2.warpAffine(
        color, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    rotated_depth = cv2.warpAffine(
        depth, matrix, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    )
    rotated_mask = cv2.warpAffine(
        mask, matrix, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    )
    rotated_xyz = np.stack(
        [
            cv2.warpAffine(
                xyz[:, :, channel],
                matrix,
                size,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
            )
            for channel in range(3)
        ],
        axis=2,
    )
    return rotated_color, rotated_depth, rotated_xyz, rotated_mask


def validate_segmentation() -> tuple[list[dict], dict[str, np.ndarray]]:
    checks: list[dict] = []
    holdout_masks: dict[str, np.ndarray] = {}
    OVERLAY_ROOT.mkdir(parents=True, exist_ok=True)
    colours = ((0, 255, 0), (0, 210, 255), (255, 90, 220))
    for side, capture_ids in SAMPLES.items():
        for sample_index, capture_id in enumerate(capture_ids):
            color, depth, _, _ = load_capture(capture_id)
            masks = []
            diagnostics = []
            overlay = color.copy()
            for polygon, colour in zip(LOOSE_POLYGONS, colours):
                mask, diagnostic = extract_white_paper_part_mask(color, depth, polygon)
                masks.append(mask)
                diagnostics.append(diagnostic)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, colour, 2)
            cv2.imwrite(str(OVERLAY_ROOT / f"{capture_id}.jpg"), overlay)
            pair_ious = [
                mask_iou(masks[first], masks[second])
                for first in range(len(masks))
                for second in range(first + 1, len(masks))
            ]
            areas = [int(np.count_nonzero(mask)) for mask in masks]
            area_variation = float((max(areas) - min(areas)) / max(1, min(areas)))
            passed = bool(min(pair_ious) >= MIN_MASK_IOU and area_variation <= MAX_AREA_VARIATION)
            checks.append(
                {
                    "passed": passed,
                    "side": side,
                    "capture_id": capture_id,
                    "areas_px": areas,
                    "minimum_pair_iou": round(min(pair_ious), 6),
                    "area_variation": round(area_variation, 6),
                    "anchor_sources": [item["anchor_source"] for item in diagnostics],
                    "depth_foreground_ratios": [item["depth_foreground_ratio"] for item in diagnostics],
                    "overlay_path": str((OVERLAY_ROOT / f"{capture_id}.jpg").resolve()),
                }
            )
            if sample_index == len(capture_ids) - 1:
                holdout_masks[side] = masks[-1]
    return checks, holdout_masks


def validate_holdout(holdout_masks: dict[str, np.ndarray]) -> list[dict]:
    checks: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="part-pose-white-paper-") as directory:
        recipes_root = Path(directory) / "recipes"
        for side, capture_ids in SAMPLES.items():
            for sample_index, capture_id in enumerate(capture_ids[:2]):
                color, depth, xyz, _ = load_capture(capture_id)
                enroll_side(
                    recipes_root,
                    "real-white-paper-auto",
                    side,
                    color,
                    depth,
                    xyz,
                    LOOSE_POLYGONS[sample_index],
                    [],
                    capture_id,
                    append=True,
                    mask_mode="white_paper_auto",
                )
        recipe = load_recipe(recipes_root, "real-white-paper-auto")
        for side, capture_ids in SAMPLES.items():
            capture_id = capture_ids[-1]
            color, depth, xyz, _ = load_capture(capture_id)
            mask = holdout_masks[side]
            variants = [(0.0, color, depth, xyz, mask)]
            variants.extend(
                (rotation, *rotate_rgbd(color, depth, xyz, mask, rotation))
                for rotation in ROTATIONS_DEG
            )
            for expected_angle, item_color, item_depth, item_xyz, item_mask in variants:
                result = match_instance(
                    item_color,
                    item_depth,
                    item_xyz,
                    item_mask,
                    recipe,
                    min_score=MIN_SCORE,
                    min_margin=MIN_MARGIN,
                )
                angle_error = angular_error(result["theta_recipe_deg"], expected_angle)
                passed = bool(
                    result["accepted"]
                    and result["best_side"] == side
                    and angle_error <= MAX_ANGLE_ERROR_DEG
                )
                checks.append(
                    {
                        "passed": passed,
                        "side": side,
                        "capture_id": capture_id,
                        "expected_angle_deg": expected_angle,
                        "actual_angle_deg": result["theta_recipe_deg"],
                        "angle_error_deg": round(angle_error, 6),
                        "accepted": result["accepted"],
                        "best_side": result["best_side"],
                        "score": result["score"],
                        "side_margin": result["side_margin"],
                        "reject_reasons": result["reject_reasons"],
                    }
                )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    segmentation_checks, holdout_masks = validate_segmentation()
    holdout_checks = validate_holdout(holdout_masks)
    passed = all(item["passed"] for item in (*segmentation_checks, *holdout_checks))
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "passed": passed,
        "capture_source": "Gemini 335Le synchronized RGB-D",
        "segmentation_contract": {
            "loose_polygon_count_per_capture": len(LOOSE_POLYGONS),
            "minimum_mask_iou": MIN_MASK_IOU,
            "maximum_area_variation": MAX_AREA_VARIATION,
        },
        "matching_contract": {
            "holdout_samples_per_side": 1,
            "training_samples_per_side": 2,
            "rotations_deg": list(ROTATIONS_DEG),
            "minimum_score": MIN_SCORE,
            "minimum_margin": MIN_MARGIN,
            "maximum_angle_error_deg": MAX_ANGLE_ERROR_DEG,
        },
        "segmentation_checks": segmentation_checks,
        "holdout_checks": holdout_checks,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "passed": passed,
        "segmentation_passed": sum(item["passed"] for item in segmentation_checks),
        "segmentation_total": len(segmentation_checks),
        "holdout_passed": sum(item["passed"] for item in holdout_checks),
        "holdout_total": len(holdout_checks),
        "report": str(args.report.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
