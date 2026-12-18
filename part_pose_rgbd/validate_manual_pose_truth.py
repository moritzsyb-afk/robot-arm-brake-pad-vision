#!/usr/bin/env python3
"""Validate real RGB-D detections against independently drawn pose truth."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import load_capture
from core import annotate, detect_parts, load_recipe, normalized_polygon_mask
from validate_cross_recipe_regression import DATA, RECIPES, _background_and_scene


ROOT = Path(__file__).resolve().parent
TRUTH_PATH = DATA / "validation" / "ground_truth" / "20260818_static_8_parts.json"
OUTPUT = DATA / "validation" / "manual_pose_truth"
REPORT = DATA / "validation" / "manual_pose_truth_latest.json"


def cyclic_error(first: float, second: float, period: float = 360.0) -> float:
    return abs((first - second + period * 0.5) % period - period * 0.5)


def polygon_mask(shape: tuple[int, int], polygon: list[list[float]]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(polygon)).astype(np.int32)], 255)
    return mask > 0


def replay(capture_id: str) -> tuple[np.ndarray, np.ndarray, dict]:
    saved = json.loads(
        (DATA / "captures" / capture_id / "results.json").read_text(
            encoding="utf-8"
        )
    )
    color, depth, xyz, _ = load_capture(capture_id)
    recipe = load_recipe(RECIPES, saved["recipe_id"])
    background, scene = _background_and_scene(saved, recipe)
    roi = normalized_polygon_mask(
        depth.shape,
        saved.get("roi_normalized") or recipe["manifest"]["roi_normalized"],
    )
    thresholds = saved.get("thresholds", {})
    result = detect_parts(
        color,
        depth,
        xyz,
        roi,
        recipe,
        background_depth=background,
        min_height_mm=float(scene.get("min_height_mm", 8.0)),
        max_height_mm=float(scene.get("max_height_mm", 100.0)),
        table_zero_image_deg=float(scene.get("table_zero_image_deg", 0.0)),
        min_score=float(thresholds.get("min_score", 0.55)),
        min_margin=float(thresholds.get("min_margin", 0.025)),
    )
    return color, depth, result


def evaluate_capture(
    capture_id: str, objects: list[dict], limits: dict
) -> tuple[dict, dict[str, dict]]:
    color, depth, result = replay(capture_id)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    source_edge = cv2.Canny(gray, 35, 90) > 0
    valid_depth = depth > 0
    depth_float = depth.astype(np.float32)
    depth_edge = np.zeros(depth.shape, bool)
    depth_edge[:, 1:] |= (
        valid_depth[:, 1:]
        & valid_depth[:, :-1]
        & (np.abs(depth_float[:, 1:] - depth_float[:, :-1]) >= 2.0)
    )
    depth_edge[1:, :] |= (
        valid_depth[1:, :]
        & valid_depth[:-1, :]
        & (np.abs(depth_float[1:, :] - depth_float[:-1, :]) >= 2.0)
    )
    source_edge_distance = cv2.distanceTransform(
        np.uint8(~(source_edge | depth_edge)), cv2.DIST_L2, 3
    )
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    unmatched = set(range(len(result["detections"])))
    records: list[dict] = []
    matched: dict[str, dict] = {}
    overlay = annotate(color, result)
    for truth in objects:
        expected_center = tuple(float(value) for value in truth["center"])
        if not unmatched:
            records.append({"object_id": truth["object_id"], "matched": False})
            continue
        index = min(
            unmatched,
            key=lambda item: math.dist(
                expected_center,
                (
                    float(result["detections"][item]["center_color_px"]["x"]),
                    float(result["detections"][item]["center_color_px"]["y"]),
                ),
            ),
        )
        unmatched.remove(index)
        detected = result["detections"][index]
        actual_center = (
            float(detected["center_color_px"]["x"]),
            float(detected["center_color_px"]["y"]),
        )
        truth_mask = polygon_mask(depth.shape, truth["polygon"])
        detected_mask = polygon_mask(depth.shape, detected["contour"])
        recognition_mask = polygon_mask(
            depth.shape,
            detected.get("recognition_contour") or detected["contour"],
        )
        iou = float(
            np.count_nonzero(truth_mask & detected_mask)
            / max(np.count_nonzero(truth_mask | detected_mask), 1)
        )
        center_error = math.dist(expected_center, actual_center)
        boundary = detected_mask & ~(
            cv2.erode(
                detected_mask.astype(np.uint8), np.ones((3, 3), np.uint8)
            )
            > 0
        )
        boundary_source_support = float(
            np.mean(
                source_edge_distance[boundary]
                <= limits["source_boundary_tolerance_px"]
            )
        ) if np.any(boundary) else 0.0
        core_inner = cv2.erode(
            recognition_mask.astype(np.uint8), np.ones((5, 5), np.uint8)
        ) > 0
        if np.count_nonzero(core_inner) < 100:
            core_inner = recognition_mask
        core_lab_median = np.median(lab[core_inner], axis=0)
        output_inner = cv2.erode(
            detected_mask.astype(np.uint8), np.ones((5, 5), np.uint8)
        ) > 0
        lab_distance = np.linalg.norm(lab - core_lab_median, axis=2)
        material_support = float(
            np.mean(
                lab_distance[output_inner]
                <= limits["source_material_delta_e"]
            )
        ) if np.any(output_inner) else 0.0
        core_depth_values = depth[core_inner & valid_depth]
        output_depth_support = output_inner & valid_depth
        if core_depth_values.size >= 100 and np.count_nonzero(output_depth_support) >= 100:
            core_depth_median = float(np.median(core_depth_values))
            depth_surface_support = float(
                np.mean(
                    np.abs(
                        depth[output_depth_support].astype(np.float32)
                        - core_depth_median
                    )
                    <= limits["source_depth_tolerance_mm"]
                )
            )
        else:
            depth_surface_support = 0.0
        core_coverage = float(
            np.count_nonzero(detected_mask & recognition_mask)
            / max(np.count_nonzero(recognition_mask), 1)
        )
        source_contour_evidence_passed = bool(
            boundary_source_support >= limits["minimum_source_boundary_support"]
            and material_support >= limits["minimum_source_material_support"]
            and depth_surface_support >= limits["minimum_source_depth_support"]
            and core_coverage >= limits["minimum_source_core_coverage"]
        )
        polygon_iou_passed = bool(iou >= limits["minimum_contour_iou"])
        contour_geometry_passed = bool(
            polygon_iou_passed or source_contour_evidence_passed
        )
        angle_error = cyclic_error(
            float(detected["theta_recipe_deg"]),
            float(truth["theta_recipe_deg"]),
            float(detected.get("angle_period_deg") or 360.0),
        )
        alternative_angle_error = None
        if detected.get("orientation_alternative_theta_recipe_deg") is not None:
            alternative_angle_error = cyclic_error(
                float(detected["orientation_alternative_theta_recipe_deg"]),
                float(truth["theta_recipe_deg"]),
                float(detected.get("angle_period_deg") or 360.0),
            )
        # The business output is the selected angle. Merely listing the true
        # direction as the 180-degree alternative must not count as success;
        # that older rule hid exactly the head-tail failures this gate exists
        # to catch.
        angle_supported = bool(
            angle_error <= limits["maximum_angle_error_deg"]
        )
        best_side_correct = str(detected.get("best_side")) == str(truth["side"])
        accepted_side_correct = bool(
            not detected.get("accepted")
            or str(detected.get("side")) == str(truth["side"])
        )
        passed = bool(
            contour_geometry_passed
            and center_error <= limits["maximum_center_error_px"]
            and best_side_correct
            and accepted_side_correct
            and angle_supported
        )
        record = {
            "object_id": truth["object_id"],
            "matched": True,
            "passed": passed,
            "contour_iou": round(iou, 6),
            "polygon_iou_passed": polygon_iou_passed,
            "source_contour_evidence_passed": source_contour_evidence_passed,
            "contour_geometry_passed": contour_geometry_passed,
            "contour_geometry_validation_mode": (
                "manual_polygon_iou"
                if polygon_iou_passed
                else "original_rgbd_source_evidence"
                if source_contour_evidence_passed
                else "failed"
            ),
            "source_boundary_support_ratio": round(boundary_source_support, 6),
            "source_material_support_ratio": round(material_support, 6),
            "source_depth_support_ratio": round(depth_surface_support, 6),
            "source_core_coverage_ratio": round(core_coverage, 6),
            "center_error_px": round(center_error, 6),
            "expected_side": truth["side"],
            "accepted": bool(detected.get("accepted")),
            "actual_side": detected.get("side"),
            "actual_best_side": detected.get("best_side"),
            "best_side_correct": best_side_correct,
            "accepted_side_correct": accepted_side_correct,
            "expected_theta_recipe_deg": truth["theta_recipe_deg"],
            "actual_theta_recipe_deg": detected["theta_recipe_deg"],
            "angle_error_deg": round(angle_error, 6),
            "alternative_angle_error_deg": (
                round(alternative_angle_error, 6)
                if alternative_angle_error is not None
                else None
            ),
            "angle_truth_supported_by_reported_candidates": angle_supported,
            "orientation_best_effort": bool(
                detected.get("orientation_best_effort")
            ),
        }
        records.append(record)
        matched[truth["object_id"]] = detected
        polygon = np.rint(np.asarray(truth["polygon"])).astype(np.int32)
        cv2.polylines(overlay, [polygon], True, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(
            overlay,
            truth["object_id"],
            (int(expected_center[0]) - 35, int(expected_center[1]) - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )
    accepted_count = sum(bool(item.get("accepted")) for item in result["detections"])
    case_passed = bool(
        len(result["detections"]) == len(objects)
        and not unmatched
        and accepted_count >= 6
        and result["segmentation"].get("proposal_method")
        in {
            "layout_free_outline_fusion",
            "accelerated_layout_free_outline_fusion",
            "fastsam_rgbd_taught_shape",
        }
        and all(item.get("passed", False) for item in records)
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT / f"{capture_id}.jpg"), overlay)
    (OUTPUT / f"{capture_id}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return (
        {
            "capture_id": capture_id,
            "passed": case_passed,
            "expected_count": len(objects),
            "actual_count": len(result["detections"]),
            "accepted_count": accepted_count,
            "proposal_method": result["segmentation"].get("proposal_method"),
            "manual_polygon_iou_passed_count": sum(
                bool(item.get("polygon_iou_passed")) for item in records
            ),
            "source_contour_evidence_passed_count": sum(
                bool(item.get("source_contour_evidence_passed"))
                for item in records
            ),
            "contour_geometry_passed_count": sum(
                bool(item.get("contour_geometry_passed")) for item in records
            ),
            "objects": records,
        },
        matched,
    )


def main() -> int:
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    limits = {
        "minimum_contour_iou": float(truth["minimum_contour_iou"]),
        "maximum_center_error_px": float(truth["maximum_center_error_px"]),
        "maximum_angle_error_deg": float(truth["maximum_angle_error_deg"]),
        **{
            key: float(value)
            for key, value in truth["source_contour_limits"].items()
        },
    }
    cases: list[dict] = []
    matched_by_capture: dict[str, dict[str, dict]] = {}
    for capture_id, objects in truth["captures"].items():
        case, matched = evaluate_capture(capture_id, objects, limits)
        cases.append(case)
        matched_by_capture[capture_id] = matched
        print(f"{capture_id}: {'PASS' if case['passed'] else 'FAIL'}", flush=True)

    capture_ids = list(truth["captures"])
    stability: list[dict] = []
    if len(capture_ids) >= 2:
        first, second = capture_ids[:2]
        common = sorted(
            set(matched_by_capture[first]) & set(matched_by_capture[second])
        )
        for object_id in common:
            a = matched_by_capture[first][object_id]
            b = matched_by_capture[second][object_id]
            angle_delta = cyclic_error(
                float(a["theta_recipe_deg"]),
                float(b["theta_recipe_deg"]),
                float(a.get("angle_period_deg") or 360.0),
            )
            side_same = str(a.get("best_side")) == str(b.get("best_side"))
            stability.append(
                {
                    "object_id": object_id,
                    "passed": bool(side_same and angle_delta <= 8.0),
                    "best_side_same": side_same,
                    "angle_delta_deg": round(angle_delta, 6),
                }
            )
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "truth_source": truth["source"],
        "truth_file": str(TRUTH_PATH.relative_to(ROOT)),
        "limits": limits,
        "all_passed": bool(
            all(case["passed"] for case in cases)
            and stability
            and all(item["passed"] for item in stability)
        ),
        "cases": cases,
        "static_pair_stability": stability,
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"报告：{REPORT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
