#!/usr/bin/env python3
"""Replay the two checked RGB-D scenes and write a machine-readable report."""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app import BACKGROUND_PATH, DATA_ROOT, RECIPES_ROOT, load_scene, recipe_roi, recipe_scene_value
from camera import capture_dir, load_capture
from core import (
    angular_error,
    annotate,
    detect_parts,
    expected_area_for_recipe,
    load_recipe,
    match_instance,
    normalized_polygon_mask,
    segment_instances,
)


CASES = (
    {
        "name": "narrow_dense_14_safe_pose",
        "recipe_id": "窄型刹车片_现场临时",
        "capture_id": "legacy-20260811_154445_112898",
        "angle_period_deg": 360.0,
        "angle_tolerance_deg": 12.0,
        "expected": (
            (512, 323, "front", None, False),
            (771, 312, "front", -2.0),
            (719, 322, "back", -1.3),
            (562, 323, "back", -0.9),
            (449, 323, "back", 173.1),
            (619, 323, "front", -4.8),
            (670, 325, "front", -0.7),
            (776, 453, "front", 0.6),
            (452, 464, "front", 5.2),
            (625, 467, "front", 0.7),
            (679, 468, "back", 1.9),
            (727, 464, "front", -2.5),
            (505, 476, "front", None, False),
            (574, 491, "back", -3.2),
        ),
    },
    {
        "name": "wide_5",
        "recipe_id": "宽型刹车片_现场临时",
        "capture_id": "20260811_182642_055693",
        "angle_period_deg": 180.0,
        "angle_tolerance_deg": 15.0,
        "expected": (
            (764, 327, "back", 2.4),
            (635, 332, "front", -3.8),
            (786, 446, "front", 89.3),
            (597, 447, "front", -77.5),
            (685, 458, "back", 84.7),
        ),
    },
    {
        "name": "wide_live_exposure_shift_5",
        "recipe_id": "宽型刹车片_现场临时",
        "capture_id": "20260812_095740_598335",
        "angle_period_deg": 180.0,
        "angle_tolerance_deg": 15.0,
        "expected": (
            (758, 327, "back", -2.0),
            (635, 333, "front", -4.2),
            (783, 445, "front", 88.5),
            (594, 445, "front", -87.8),
            (683, 436, "back", 89.7),
        ),
    },
)

# Frozen parameters make historical replay independent of mutable Web scene
# settings.  Production continues to use data/scene.json.
HISTORICAL_REPLAY_THRESHOLDS = {
    "min_height_mm": 5.0,
    "max_height_mm": 250.0,
    "min_score": 0.55,
    "min_margin": 0.025,
}

HOLDOUT_ROTATION_CASE = {
    "name": "narrow_unseen_instances_rotation_37deg",
    "recipe_id": "窄型刹车片_现场临时",
    "capture_id": "legacy-20260811_164430_220773",
    "rotation_deg": 37.0,
    "instances": (
        {"side": "front", "box": (0.335, 0.72, 0.405, 0.94), "center": (470, 684)},
        {"side": "back", "box": (0.405, 0.70, 0.46, 0.94), "center": (555, 661)},
    ),
}

SHAPE_SIMILAR_APPEARANCE_CASE = {
    "name": "shape_similar_worn_surface_appearance_and_fragment_merge_8",
    "recipe_id": "刹车片白测试",
    "capture_id": "20260813_101642_899339",
    "background_capture_id": "20260812_183328_481139",
    "expected": (
        (803, 322, "back"),
        (833, 465, "back"),
        (661, 321, "back"),
        (767, 467, "front"),
        (723, 328, "front"),
        (689, 466, "front"),
        (526, 467, "front"),
        (608, 455, "back"),
    ),
}

DENSE_CONTOUR_INTEGRITY_CASE = {
    "name": "dense_14_no_cross_part_contours",
    "recipe_id": "光源",
    "capture_id": "20260814_104438_200305",
    "background_capture_id": "20260813_092359_797758",
    "expected_centers": (
        (507, 331), (555, 345), (605, 328), (655, 323), (709, 328), (763, 326), (818, 329),
        (511, 473), (558, 472), (607, 465), (658, 472), (711, 475), (770, 462), (824, 470),
    ),
}


def run_case(case: dict) -> dict:
    color, depth, xyz, _ = load_capture(case["capture_id"])
    recipe = load_recipe(RECIPES_ROOT, case["recipe_id"])
    scene = load_scene()
    roi_points, roi_source = recipe_roi(recipe, scene)
    roi = normalized_polygon_mask(color.shape[:2], roi_points)
    # These recorded captures span different bin poses and camera/table
    # configurations.  The live background file is mutable operator state and
    # must never be applied retrospectively to historical validation frames.
    background = None
    result = detect_parts(
        color,
        depth,
        xyz,
        roi,
        recipe,
        background_depth=background,
        min_height_mm=HISTORICAL_REPLAY_THRESHOLDS["min_height_mm"],
        max_height_mm=HISTORICAL_REPLAY_THRESHOLDS["max_height_mm"],
        table_zero_image_deg=float(scene["table_zero_image_deg"]),
        min_score=HISTORICAL_REPLAY_THRESHOLDS["min_score"],
        min_margin=HISTORICAL_REPLAY_THRESHOLDS["min_margin"],
    )
    unmatched = set(range(len(result["detections"])))
    checks = []
    for expected_record in case["expected"]:
        expected_x, expected_y, expected_side, expected_angle = expected_record[:4]
        expect_unique_orientation = bool(expected_record[4]) if len(expected_record) >= 5 else True
        if not unmatched:
            checks.append({"passed": False, "error": "missing_detection"})
            continue
        detection_index = min(
            unmatched,
            key=lambda index: math.hypot(
                result["detections"][index]["center_color_px"]["x"] - expected_x,
                result["detections"][index]["center_color_px"]["y"] - expected_y,
            ),
        )
        unmatched.remove(detection_index)
        item = result["detections"][detection_index]
        center_error = math.hypot(
            item["center_color_px"]["x"] - expected_x,
            item["center_color_px"]["y"] - expected_y,
        )
        angle_error = (
            angular_error(item["theta_table_deg"], expected_angle, float(case["angle_period_deg"]))
            if expected_angle is not None
            else None
        )
        if expect_unique_orientation:
            passed = bool(
                item["accepted"]
                and item["side"] == expected_side
                and center_error <= 25.0
                and angle_error is not None
                and angle_error <= float(case["angle_tolerance_deg"])
            )
        else:
            passed = bool(
                item["accepted"]
                and item["side"] == expected_side
                and center_error <= 25.0
                and item.get("orientation_best_effort")
                and "orientation_180_best_effort" in item.get("warning_reasons", [])
                and "orientation_180_margin_too_small" not in item["reject_reasons"]
            )
        checks.append(
            {
                "passed": passed,
                "expected": {
                    "center": [expected_x, expected_y],
                    "side": expected_side,
                    "theta_table_deg": expected_angle,
                    "unique_orientation_expected": expect_unique_orientation,
                },
                "actual": {
                    "center": [
                        round(item["center_color_px"]["x"], 3),
                        round(item["center_color_px"]["y"], 3),
                    ],
                    "side": item["side"],
                    "best_side": item["best_side"],
                    "pose_accepted": item["accepted"],
                    "orientation_best_effort": item.get("orientation_best_effort"),
                    "orientation_alternative_theta_recipe_deg": item.get(
                        "orientation_alternative_theta_recipe_deg"
                    ),
                    "theta_table_deg": item["theta_table_deg"],
                    "score": item["score"],
                    "side_margin": item["side_margin"],
                },
                "center_error_px": round(center_error, 3),
                "angle_error_deg": round(angle_error, 3) if angle_error is not None else None,
            }
        )
    passed = bool(
        len(result["detections"]) == len(case["expected"])
        and not unmatched
        and all(check["passed"] for check in checks)
    )
    annotated_path = capture_dir(case["capture_id"]) / "annotated.jpg"
    cv2.imwrite(str(annotated_path), annotate(color, result), [cv2.IMWRITE_JPEG_QUALITY, 94])
    return {
        "name": case["name"],
        "passed": passed,
        "recipe_id": case["recipe_id"],
        "capture_id": case["capture_id"],
        "provisional_semantics": bool(recipe["manifest"].get("provisional", False)),
        "roi_source": roi_source,
        "background_source": "adaptive_historical_replay",
        "replay_thresholds": HISTORICAL_REPLAY_THRESHOLDS,
        "detected_count": result["count"],
        "accepted_count": result["accepted_count"],
        "side_correct_count": sum(
            check.get("actual", {}).get("best_side") == check.get("expected", {}).get("side")
            for check in checks
        ),
        "segmentation": result["segmentation"],
        "batch_surface_calibration": result["batch_surface_calibration"],
        "checks": checks,
        "annotated_path": str(annotated_path.resolve()),
    }


def run_holdout_rotation_case(case: dict) -> dict:
    color, depth, xyz, _ = load_capture(case["capture_id"])
    recipe = load_recipe(RECIPES_ROOT, case["recipe_id"])
    enrolled_capture_ids = {
        str(sample.get("capture_id"))
        for side in ("front", "back")
        for sample in recipe["sides"][side]["meta"].get("samples", [])
    }
    is_true_holdout = case["capture_id"] not in enrolled_capture_ids
    expected_area = float(
        np.median(
            [recipe["sides"][side]["meta"]["source_area_px"] for side in ("front", "back")]
        )
    )
    expected_ratio = float(
        np.median(
            [recipe["sides"][side]["meta"]["pca_axis_ratio"] for side in ("front", "back")]
        )
    )
    lab_models = []
    for side in ("front", "back"):
        features = recipe["sides"][side]["features"]
        valid = features["mask"] > 0
        lab_models.append(
            tuple(float(np.median(features[name][valid])) for name in ("lab_l", "lab_a", "lab_b"))
        )
    checks = []
    for instance in case["instances"]:
        x0, y0, x1, y1 = instance["box"]
        roi = normalized_polygon_mask(
            color.shape[:2], [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        )
        masks, _ = segment_instances(
            color,
            depth,
            roi,
            min_height_mm=3.0,
            max_height_mm=250.0,
            expected_area_px=expected_area,
            expected_pca_ratio=expected_ratio,
            expected_lab_ab=lab_models,
        )
        target_center = instance["center"]
        mask = min(
            masks,
            key=lambda candidate: math.dist(
                target_center,
                (
                    cv2.moments(candidate)["m10"] / max(cv2.moments(candidate)["m00"], 1e-6),
                    cv2.moments(candidate)["m01"] / max(cv2.moments(candidate)["m00"], 1e-6),
                ),
            ),
        )
        base = match_instance(color, depth, xyz, mask, recipe, min_score=0.55, min_margin=0.025)
        moments = cv2.moments(mask)
        center = (
            moments["m10"] / max(moments["m00"], 1e-6),
            moments["m01"] / max(moments["m00"], 1e-6),
        )
        matrix = cv2.getRotationMatrix2D(center, -float(case["rotation_deg"]), 1.0)
        size = (color.shape[1], color.shape[0])
        rotated_color = cv2.warpAffine(color, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        rotated_depth = cv2.warpAffine(depth, matrix, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        rotated_mask = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        rotated_xyz = np.stack(
            [
                cv2.warpAffine(xyz[:, :, channel], matrix, size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                for channel in range(3)
            ],
            axis=2,
        )
        rotated = match_instance(
            rotated_color,
            rotated_depth,
            rotated_xyz,
            rotated_mask,
            recipe,
            min_score=0.55,
            min_margin=0.025,
        )
        observed_delta = (rotated["theta_image_deg"] - base["theta_image_deg"] + 180.0) % 360.0 - 180.0
        delta_error = angular_error(observed_delta, float(case["rotation_deg"]))
        passed = bool(
            base["accepted"]
            and rotated["accepted"]
            and base["side"] == instance["side"]
            and rotated["side"] == instance["side"]
            and delta_error <= 3.0
        )
        checks.append(
            {
                "passed": passed,
                "side": instance["side"],
                "base_theta_image_deg": base["theta_image_deg"],
                "rotated_theta_image_deg": rotated["theta_image_deg"],
                "expected_delta_deg": case["rotation_deg"],
                "observed_delta_deg": round(observed_delta, 3),
                "delta_error_deg": round(delta_error, 3),
            }
        )
    return {
        "name": case["name"],
        "passed": bool(is_true_holdout and all(check["passed"] for check in checks)),
        "recipe_id": case["recipe_id"],
        "capture_id": case["capture_id"],
        "capture_was_not_enrolled": is_true_holdout,
        "checked_instance_count": len(checks),
        "checks": checks,
    }


def run_shape_similar_appearance_case(case: dict) -> dict:
    """Check worn bright friction faces without relying on outline differences."""
    color, depth, xyz, _ = load_capture(case["capture_id"])
    _, background, _, _ = load_capture(case["background_capture_id"])
    recipe = load_recipe(RECIPES_ROOT, case["recipe_id"])
    scene = load_scene()
    roi_points, roi_source = recipe_roi(recipe, scene)
    result = detect_parts(
        color,
        depth,
        xyz,
        normalized_polygon_mask(color.shape[:2], roi_points),
        recipe,
        background_depth=background,
        min_height_mm=8.0,
        max_height_mm=100.0,
        table_zero_image_deg=float(scene["table_zero_image_deg"]),
        min_score=0.55,
        min_margin=0.025,
    )
    unmatched = set(range(len(result["detections"])))
    checks = []
    for expected_x, expected_y, expected_side in case["expected"]:
        detection_index = min(
            unmatched,
            key=lambda index: math.hypot(
                result["detections"][index]["center_color_px"]["x"] - expected_x,
                result["detections"][index]["center_color_px"]["y"] - expected_y,
            ),
        )
        unmatched.remove(detection_index)
        item = result["detections"][detection_index]
        center_error = math.hypot(
            item["center_color_px"]["x"] - expected_x,
            item["center_color_px"]["y"] - expected_y,
        )
        passed = bool(
            item["accepted"]
            and item["side"] == expected_side
            and center_error <= 25.0
            and item.get("side_appearance_weight", 0.0) >= 0.65
            and item.get("side_appearance_score", 0.0) > 0.60
        )
        checks.append(
            {
                "passed": passed,
                "expected": {"center": [expected_x, expected_y], "side": expected_side},
                "actual": {
                    "center": [
                        round(item["center_color_px"]["x"], 3),
                        round(item["center_color_px"]["y"], 3),
                    ],
                    "side": item["side"],
                    "accepted": item["accepted"],
                    "score": item["score"],
                    "side_margin": item["side_margin"],
                    "side_appearance_score": item.get("side_appearance_score"),
                    "side_appearance_weight": item.get("side_appearance_weight"),
                },
                "center_error_px": round(center_error, 3),
            }
        )
    annotated_path = capture_dir(case["capture_id"]) / "annotated.jpg"
    cv2.imwrite(str(annotated_path), annotate(color, result), [cv2.IMWRITE_JPEG_QUALITY, 94])
    return {
        "name": case["name"],
        "passed": bool(
            len(result["detections"]) == len(case["expected"])
            and all(check["passed"] for check in checks)
            and result["segmentation"].get("fragment_merge_count") == 1
        ),
        "recipe_id": case["recipe_id"],
        "capture_id": case["capture_id"],
        "background_capture_id": case["background_capture_id"],
        "roi_source": roi_source,
        "side_shape_similarity": recipe.get("side_shape_similarity"),
        "side_appearance_weight": recipe.get("side_appearance_weight"),
        "checked_complete_instance_count": len(checks),
        "segmentation": result["segmentation"],
        "checks": checks,
        "annotated_path": str(annotated_path.resolve()),
    }


def run_dense_contour_integrity_case(case: dict) -> dict:
    """A dense proposal must never join regions from different physical parts."""
    color, depth, _, _ = load_capture(case["capture_id"])
    _, background, _, _ = load_capture(case["background_capture_id"])
    recipe = load_recipe(RECIPES_ROOT, case["recipe_id"])
    scene = load_scene()
    roi_points, roi_source = recipe_roi(recipe, scene)
    expected_area = expected_area_for_recipe(recipe, None)
    expected_ratio = float(
        np.median(
            [recipe["sides"][side]["meta"]["pca_axis_ratio"] for side in ("front", "back")]
        )
    )
    lab_models = []
    for side in ("front", "back"):
        features = recipe["sides"][side]["features"]
        valid = features["mask"] > 0
        lab_models.append(
            tuple(
                float(np.median(features[name][valid]))
                for name in ("lab_l", "lab_a", "lab_b")
            )
        )
    masks, segmentation = segment_instances(
        color,
        depth,
        normalized_polygon_mask(color.shape[:2], roi_points),
        background_depth=background,
        min_height_mm=8.0,
        max_height_mm=100.0,
        expected_area_px=expected_area,
        expected_pca_ratio=expected_ratio,
        expected_lab_ab=lab_models,
    )
    unmatched = set(range(len(masks)))
    checks = []
    for expected_x, expected_y in case["expected_centers"]:
        if not unmatched:
            checks.append({"passed": False, "error": "missing_detection"})
            continue
        index = min(
            unmatched,
            key=lambda candidate: math.dist(
                (expected_x, expected_y),
                tuple(
                    reversed(
                        [float(np.mean(axis)) for axis in np.nonzero(masks[candidate])]
                    )
                ),
            ),
        )
        unmatched.remove(index)
        mask = masks[index]
        ys, xs = np.nonzero(mask)
        center = (float(np.mean(xs)), float(np.mean(ys)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        _, _, width, height = cv2.boundingRect(contours[0])
        center_error = math.dist(center, (expected_x, expected_y))
        area_ratio = len(xs) / expected_area
        connected_count = cv2.connectedComponents(mask, 8)[0] - 1
        passed = bool(
            center_error <= 20.0
            and len(contours) == 1
            and connected_count == 1
            and height <= 155
            and width <= 65
            and 0.45 <= area_ratio <= 1.20
        )
        checks.append(
            {
                "passed": passed,
                "expected_center": [expected_x, expected_y],
                "actual_center": [round(center[0], 3), round(center[1], 3)],
                "center_error_px": round(center_error, 3),
                "area_ratio": round(area_ratio, 5),
                "bbox": [width, height],
                "external_contour_count": len(contours),
                "connected_component_count": connected_count,
            }
        )
    return {
        "name": case["name"],
        "passed": bool(
            len(masks) == len(case["expected_centers"])
            and not unmatched
            and all(check["passed"] for check in checks)
        ),
        "recipe_id": case["recipe_id"],
        "capture_id": case["capture_id"],
        "background_capture_id": case["background_capture_id"],
        "roi_source": roi_source,
        "detected_count": len(masks),
        "segmentation": segmentation,
        "checks": checks,
    }


def main() -> int:
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "正反面与 0° 采用当前临时定义，仅用于技术回归，不代表工艺签字。",
        "cases": (
            [run_case(case) for case in CASES]
            + [run_holdout_rotation_case(HOLDOUT_ROTATION_CASE)]
            + [run_shape_similar_appearance_case(SHAPE_SIMILAR_APPEARANCE_CASE)]
            + [run_dense_contour_integrity_case(DENSE_CONTOUR_INTEGRITY_CASE)]
        ),
    }
    report["all_passed"] = all(case["passed"] for case in report["cases"])
    report_path = DATA_ROOT / "validation" / "latest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告：{report_path.resolve()}", file=sys.stderr)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
