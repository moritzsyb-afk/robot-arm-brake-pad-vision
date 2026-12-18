#!/usr/bin/env python3
"""Validate selected 0-360 degree direction against original-image truth."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

from accelerated_segmenter import (
    shutdown_accelerated_segmenter,
    warm_accelerated_segmenter,
)
from camera import load_capture
from core import (
    detect_parts,
    load_recipe,
    normalized_polygon_mask,
    shutdown_match_processes,
    warm_match_processes,
)
from validate_cross_recipe_regression import _background_and_scene


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RECIPES = DATA / "recipes"
TRUTH_PATH = (
    DATA
    / "validation"
    / "ground_truth"
    / "20260825_wide_static_5_parts.json"
)
REPORT = DATA / "validation" / "orientation_truth_latest.json"


def cyclic_error(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def replay(capture_id: str, recipe: dict) -> dict:
    saved = json.loads(
        (DATA / "captures" / capture_id / "results.json").read_text(
            encoding="utf-8"
        )
    )
    color, depth, xyz, _ = load_capture(capture_id)
    background, scene = _background_and_scene(saved, recipe)
    roi = normalized_polygon_mask(
        depth.shape,
        saved.get("roi_normalized") or recipe["manifest"]["roi_normalized"],
    )
    thresholds = saved.get("thresholds", {})
    return detect_parts(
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


def main() -> int:
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    first_capture = next(iter(truth["captures"]))
    saved = json.loads(
        (DATA / "captures" / first_capture / "results.json").read_text(
            encoding="utf-8"
        )
    )
    recipe = load_recipe(RECIPES, str(saved["recipe_id"]))
    warm_accelerated_segmenter()
    warm_match_processes(recipe)
    cases = []
    try:
        for capture_id, expected_objects in truth["captures"].items():
            result = replay(capture_id, recipe)
            unmatched = set(range(len(result["detections"])))
            objects = []
            for expected in expected_objects:
                if not unmatched:
                    objects.append(
                        {"object_id": expected["object_id"], "passed": False}
                    )
                    continue
                index = min(
                    unmatched,
                    key=lambda item: math.dist(
                        expected["center"],
                        (
                            result["detections"][item]["center_color_px"]["x"],
                            result["detections"][item]["center_color_px"]["y"],
                        ),
                    ),
                )
                unmatched.remove(index)
                actual = result["detections"][index]
                center_error = math.dist(
                    expected["center"],
                    (
                        actual["center_color_px"]["x"],
                        actual["center_color_px"]["y"],
                    ),
                )
                angle_error = cyclic_error(
                    float(actual["theta_recipe_deg"]),
                    float(expected["theta_recipe_deg"]),
                )
                passed = bool(
                    center_error <= float(truth["maximum_center_error_px"])
                    and str(actual["best_side"]) == str(expected["side"])
                    and angle_error <= float(truth["maximum_angle_error_deg"])
                )
                objects.append(
                    {
                        "object_id": expected["object_id"],
                        "passed": passed,
                        "expected_side": expected["side"],
                        "actual_best_side": actual["best_side"],
                        "expected_theta_recipe_deg": expected[
                            "theta_recipe_deg"
                        ],
                        "actual_theta_recipe_deg": actual["theta_recipe_deg"],
                        "angle_error_deg": round(angle_error, 6),
                        "center_error_px": round(center_error, 6),
                        "orientation_best_effort": bool(
                            actual.get("orientation_best_effort")
                        ),
                    }
                )
            case_passed = bool(
                len(result["detections"]) == len(expected_objects)
                and not unmatched
                and all(item["passed"] for item in objects)
            )
            cases.append(
                {
                    "capture_id": capture_id,
                    "passed": case_passed,
                    "expected_count": len(expected_objects),
                    "actual_count": len(result["detections"]),
                    "objects": objects,
                }
            )
            print(
                f"{capture_id}: {'PASS' if case_passed else 'FAIL'}",
                flush=True,
            )
    finally:
        shutdown_match_processes()
        shutdown_accelerated_segmenter()
    objects = [item for case in cases for item in case["objects"]]
    evaluated_objects = [
        item for item in objects if item.get("angle_error_deg") is not None
    ]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "truth_source": truth["source"],
        "truth_file": str(TRUTH_PATH.relative_to(ROOT)),
        "selected_direction_only": True,
        "all_passed": all(case["passed"] for case in cases),
        "capture_count": len(cases),
        "object_count": len(objects),
        "passed_object_count": sum(bool(item.get("passed")) for item in objects),
        "maximum_angle_error_deg": round(
            max(
                (float(item["angle_error_deg"]) for item in evaluated_objects),
                default=0.0,
            ),
            6,
        ),
        "cases": cases,
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"报告：{REPORT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
