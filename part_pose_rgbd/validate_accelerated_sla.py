#!/usr/bin/env python3
"""Changed-frame latency gate for the production accelerated detector.

The Web service performs an explicit disposable full recognition whenever a
recipe/scene configuration is selected.  This replay gate mirrors that
contract: it warms each recipe once, then times every independently stored
RGB-D frame.  No result cache or stable-scene reuse is involved.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import load_capture
from accelerated_segmenter import (
    accelerated_segmenter_status,
    shutdown_accelerated_segmenter,
    warm_accelerated_segmenter,
)
from core import (
    detect_parts,
    _canonical_silhouette_iou,
    load_recipe,
    normalized_polygon_mask,
    shutdown_match_processes,
    warm_match_processes,
)
import validate_cross_recipe_regression as regression


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "data" / "validation" / "accelerated_changed_frame_sla_latest.json"
LIMIT_MS = float(os.environ.get("PART_POSE_ACCELERATED_SLA_MS", "1000"))


def main() -> int:
    if os.environ.get("PART_POSE_ACCELERATED_SEGMENTATION", "0") != "1":
        raise SystemExit("必须设置 PART_POSE_ACCELERATED_SEGMENTATION=1")

    # CASES already contains every non-duplicate layout-matrix entry.
    cases = list(regression.CASES)
    by_recipe: dict[str, list[dict]] = defaultdict(list)
    recipe_cache: dict[str, dict] = {}
    for case in cases:
        saved = json.loads(
            (regression.DATA / "captures" / case[0] / "results.json").read_text(
                encoding="utf-8"
            )
        )
        recipe_override = case[9] if len(case) > 9 else None
        recipe_id = str(saved.get("recipe_id") or recipe_override or "")
        if not recipe_id:
            raise KeyError(f"{case[0]} 缺少 recipe_id")
        saved["recipe_id"] = recipe_id
        recipe = recipe_cache.setdefault(
            recipe_id, load_recipe(regression.RECIPES, recipe_id)
        )
        color, depth, xyz, _ = load_capture(case[0])
        background, scene = regression._background_and_scene(saved, recipe)
        roi = normalized_polygon_mask(
            depth.shape,
            saved.get("roi_normalized") or recipe["manifest"]["roi_normalized"],
        )
        thresholds = saved.get("thresholds", {})
        by_recipe[recipe_id].append(
            {
                "case": case,
                "color": color,
                "depth": depth,
                "xyz": xyz,
                "roi": roi,
                "recipe": recipe,
                "background": background,
                "scene": scene,
                "min_score": float(thresholds.get("min_score", 0.55)),
                "min_margin": float(thresholds.get("min_margin", 0.025)),
            }
        )

    def recognize(prepared: dict) -> dict:
        scene = prepared["scene"]
        return detect_parts(
            prepared["color"],
            prepared["depth"],
            prepared["xyz"],
            prepared["roi"],
            prepared["recipe"],
            background_depth=prepared["background"],
            min_height_mm=float(scene.get("min_height_mm", 8.0)),
            max_height_mm=float(scene.get("max_height_mm", 100.0)),
            table_zero_image_deg=float(scene.get("table_zero_image_deg", 0.0)),
            min_score=prepared["min_score"],
            min_margin=prepared["min_margin"],
        )

    def original_contour_evidence(prepared: dict, result: dict) -> dict:
        color = prepared["color"]
        depth = prepared["depth"]
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        rgb_edge = cv2.Canny(gray, 35, 90) > 0
        valid = depth > 0
        depth_f = depth.astype(np.float32)
        depth_edge = np.zeros(depth.shape, bool)
        depth_edge[:, 1:] |= (
            valid[:, 1:]
            & valid[:, :-1]
            & (np.abs(depth_f[:, 1:] - depth_f[:, :-1]) >= 2.0)
        )
        depth_edge[1:, :] |= (
            valid[1:, :]
            & valid[:-1, :]
            & (np.abs(depth_f[1:, :] - depth_f[:-1, :]) >= 2.0)
        )
        edge_distance = cv2.distanceTransform(
            np.uint8(~(rgb_edge | depth_edge)), cv2.DIST_L2, 3
        )
        recipe = prepared["recipe"]
        offsets = [
            float(recipe["sides"][side]["meta"]["pca_axis_offset_deg"])
            for side in ("front", "back")
        ]
        records: list[dict] = []
        for detection in result.get("detections", []):
            mask = np.zeros(depth.shape, np.uint8)
            contour = np.rint(np.asarray(detection["contour"])).astype(np.int32)
            cv2.fillPoly(mask, [contour], 255)
            boundary = (mask > 0) & (
                cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0
            )
            support = float(
                np.mean(edge_distance[boundary] <= 2.0)
                if np.any(boundary)
                else 0.0
            )
            shape = float(
                _canonical_silhouette_iou(
                    mask, recipe["common_mask"], offsets
                )
            )
            records.append(
                {
                    "index": int(detection["index"]),
                    "source_boundary_support_ratio": round(support, 6),
                    "taught_silhouette_iou": round(shape, 6),
                    "passed": bool(support >= 0.75 and shape >= 0.28),
                }
            )
        return {
            "passed": bool(records and all(item["passed"] for item in records)),
            "minimum_source_boundary_support_ratio": min(
                (item["source_boundary_support_ratio"] for item in records),
                default=0.0,
            ),
            "minimum_taught_silhouette_iou": min(
                (item["taught_silhouette_iou"] for item in records),
                default=0.0,
            ),
            "instances": records,
        }

    records: list[dict] = []
    warmups: list[dict] = []
    backend_status: dict = {}
    try:
        warm_accelerated_segmenter()
        for recipe_id, recipe_cases in by_recipe.items():
            warm_match_processes(recipe_cache[recipe_id])
            warm_started = time.perf_counter()
            warm_result = recognize(recipe_cases[0])
            warmups.append(
                {
                    "recipe_id": recipe_id,
                    "capture_id": recipe_cases[0]["case"][0],
                    "discarded_full_recognition_ms": round(
                        (time.perf_counter() - warm_started) * 1000.0, 3
                    ),
                    "count": int(warm_result["count"]),
                    "proposal_method": warm_result["segmentation"].get(
                        "proposal_method"
                    ),
                }
            )
            for prepared in recipe_cases:
                case = prepared["case"]
                started = time.perf_counter()
                result = recognize(prepared)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                contour_evidence = original_contour_evidence(prepared, result)
                proposal_method = result["segmentation"].get("proposal_method")
                accelerated = str(proposal_method).startswith(
                    ("fastsam_", "accelerated_")
                )
                count_correct = int(result["count"]) == int(case[1])
                passed = bool(
                    elapsed_ms <= LIMIT_MS
                    and accelerated
                    and count_correct
                    and contour_evidence["passed"]
                )
                record = {
                    "capture_id": case[0],
                    "recipe_id": recipe_id,
                    "passed": passed,
                    "elapsed_ms": round(elapsed_ms, 3),
                    "limit_ms": LIMIT_MS,
                    "expected_original_image_count": int(case[1]),
                    "actual_count": int(result["count"]),
                    "proposal_method": proposal_method,
                    "accelerated_path": accelerated,
                    "original_contour_evidence": contour_evidence,
                }
                records.append(record)
                print(
                    f"{case[0]} {recipe_id}: {elapsed_ms:.1f} ms "
                    f"count={result['count']} "
                    f"{'PASS' if passed else 'FAIL'}",
                    flush=True,
                )
        backend_status = accelerated_segmenter_status()
    finally:
        shutdown_match_processes()
        shutdown_accelerated_segmenter()

    times = [float(item["elapsed_ms"]) for item in records]
    ordered = sorted(times)
    percentile_95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "contract": "full_current_rgbd_frame_after_disposable_recipe_warmup",
        "stable_scene_result_reuse": False,
        "capture_and_file_loading_timed": False,
        "limit_ms": LIMIT_MS,
        "all_passed": all(item["passed"] for item in records),
        "completed_cases": len(records),
        "maximum_elapsed_ms": round(max(times), 3),
        "mean_elapsed_ms": round(sum(times) / len(times), 3),
        "p95_elapsed_ms": round(percentile_95, 3),
        "under_limit_count": sum(value <= LIMIT_MS for value in times),
        "accelerated_path_count": sum(item["accelerated_path"] for item in records),
        "count_correct_count": sum(
            item["actual_count"] == item["expected_original_image_count"]
            for item in records
        ),
        "original_contour_evidence_passed_count": sum(
            item["original_contour_evidence"]["passed"] for item in records
        ),
        "minimum_source_boundary_support_ratio": min(
            item["original_contour_evidence"][
                "minimum_source_boundary_support_ratio"
            ]
            for item in records
        ),
        "minimum_taught_silhouette_iou": min(
            item["original_contour_evidence"]["minimum_taught_silhouette_iou"]
            for item in records
        ),
        "backend": backend_status,
        "discarded_recipe_warmups": warmups,
        "cases": records,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, ensure_ascii=False, indent=2))
    print(f"报告：{REPORT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
