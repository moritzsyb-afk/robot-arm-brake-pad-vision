#!/usr/bin/env python3
"""在同一批真实掩码上比较 RGB、RGB-D 和轻量点云融合。"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app import DATA_ROOT, RECIPES_ROOT
from camera import load_capture
from core import (
    enroll_side,
    expected_area_for_recipe,
    load_recipe,
    match_instance,
    normalized_polygon_mask,
    segment_instances,
)


SOURCE_RECIPE = "刹车片白测试"
HOLDOUT_CAPTURE = "20260813_101642_899339"
BACKGROUND_CAPTURE = "20260812_183328_481139"
EXPECTED = (
    (803, 322, "back"),
    (833, 465, "back"),
    (661, 321, "back"),
    (767, 467, "front"),
    (723, 328, "front"),
    (689, 466, "front"),
    (526, 467, "front"),
    (608, 455, "back"),
)


def _recipe_without_surface(recipe: dict) -> dict:
    result = copy.deepcopy(recipe)
    for side in ("front", "back"):
        bundles = [result["sides"][side]["features"]] + list(
            result["sides"][side].get("samples", [])
        )
        for features in bundles:
            features.pop("surface_residual", None)
            features.pop("surface_valid", None)
    return result


def _build_pointcloud_recipe(root: Path) -> dict:
    source = RECIPES_ROOT / SOURCE_RECIPE
    for side in ("front", "back"):
        for meta_path in sorted((source / f"{side}_samples").glob("*.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            contour = meta.get("source_contour_normalized")
            if not contour:
                raise RuntimeError(f"示教样本缺少真实轮廓：{meta_path}")
            color, depth, xyz, _ = load_capture(str(meta["capture_id"]))
            enroll_side(
                root,
                "点云消融临时配方",
                side,
                color,
                depth,
                xyz,
                contour,
                [],
                str(meta["capture_id"]),
                append=True,
                mask_mode="manual_contour",
            )
    recipe = load_recipe(root, "点云消融临时配方")
    # This report is a frozen historical ablation.  enroll_side() assigns the
    # newest production profile to newly built temporary recipes, but changing
    # the classifier here would invalidate the checked 2026-08-13 baseline and
    # confound the point-cloud-only comparison.
    recipe["manifest"]["recognition_profile"] = "legacy_v1"
    recipe["manifest"]["symmetry_order"] = 1
    recipe["manifest"]["angle_period_deg"] = 360.0
    return recipe


def _holdout_masks(recipe_for_segmentation: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    color, depth, xyz, _ = load_capture(HOLDOUT_CAPTURE)
    _, background, _, _ = load_capture(BACKGROUND_CAPTURE)
    source_manifest = json.loads(
        (RECIPES_ROOT / SOURCE_RECIPE / "recipe.json").read_text(encoding="utf-8")
    )
    roi = normalized_polygon_mask(color.shape[:2], source_manifest["roi_normalized"])
    expected_ratio = float(
        np.median(
            [
                recipe_for_segmentation["sides"][side]["meta"]["pca_axis_ratio"]
                for side in ("front", "back")
            ]
        )
    )
    lab_models = []
    for side in ("front", "back"):
        features = recipe_for_segmentation["sides"][side]["features"]
        valid = features["mask"] > 0
        lab_models.append(
            tuple(
                float(np.median(features[name][valid]))
                for name in ("lab_l", "lab_a", "lab_b")
            )
        )
    masks, _ = segment_instances(
        color,
        depth,
        roi,
        background_depth=background,
        min_height_mm=8.0,
        max_height_mm=100.0,
        expected_area_px=expected_area_for_recipe(recipe_for_segmentation),
        expected_pca_ratio=expected_ratio,
        expected_lab_ab=lab_models,
    )
    ordered = []
    remaining = set(range(len(masks)))
    for expected_x, expected_y, _ in EXPECTED:
        index = min(
            remaining,
            key=lambda candidate: math.dist(
                (expected_x, expected_y),
                tuple(
                    reversed(
                        [float(np.mean(axis)) for axis in np.nonzero(masks[candidate])]
                    )
                ),
            ),
        )
        remaining.remove(index)
        ordered.append(masks[index])
    return color, depth, xyz, ordered


def _run_mode(
    name: str,
    recipe: dict,
    color: np.ndarray,
    depth: np.ndarray,
    xyz: np.ndarray,
    masks: list[np.ndarray],
) -> dict:
    started = time.perf_counter()
    checks = []
    for mask, (_, _, expected_side) in zip(masks, EXPECTED):
        result = match_instance(
            color,
            depth,
            xyz,
            mask,
            recipe,
            min_score=0.0,
            min_margin=0.0,
        )
        best_channels = result["scores_by_side"][result["best_side"]]["channels"]
        checks.append(
            {
                "expected_side": expected_side,
                "actual_side": result["best_side"],
                "correct": result["best_side"] == expected_side,
                "side_margin": result["side_margin"],
                "pointcloud_surface_score": best_channels.get("pointcloud_surface"),
                "pointcloud_surface_used": result["sensor_fusion"]["pointcloud_surface"],
            }
        )
    elapsed = time.perf_counter() - started
    return {
        "mode": name,
        "count": len(checks),
        "correct_count": sum(item["correct"] for item in checks),
        "accuracy_on_fixed_masks": round(
            sum(item["correct"] for item in checks) / max(len(checks), 1), 6
        ),
        "mean_side_margin": round(
            float(np.mean([item["side_margin"] for item in checks])), 6
        ),
        "matching_elapsed_seconds": round(elapsed, 6),
        "mean_seconds_per_part": round(elapsed / max(len(checks), 1), 6),
        "checks": checks,
    }


def main() -> int:
    source_recipe = load_recipe(RECIPES_ROOT, SOURCE_RECIPE)
    with tempfile.TemporaryDirectory(prefix="part-pose-pointcloud-") as directory:
        pointcloud_recipe = _build_pointcloud_recipe(Path(directory) / "recipes")
        rgbd_recipe = _recipe_without_surface(pointcloud_recipe)
        color, depth, xyz, masks = _holdout_masks(source_recipe)
        zero_depth = np.zeros_like(depth)
        zero_xyz = np.zeros_like(xyz)
        modes = [
            _run_mode("rgb_only_matching", rgbd_recipe, color, zero_depth, zero_xyz, masks),
            _run_mode("rgb_aligned_depth", rgbd_recipe, color, depth, zero_xyz, masks),
            _run_mode("rgb_aligned_depth_pointcloud", pointcloud_recipe, color, depth, xyz, masks),
        ]

    rgbd_time = modes[1]["matching_elapsed_seconds"]
    fused_time = modes[2]["matching_elapsed_seconds"]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_recipe": SOURCE_RECIPE,
        "holdout_capture": HOLDOUT_CAPTURE,
        "background_capture": BACKGROUND_CAPTURE,
        "scope": "同一组 RGB-D 分割掩码上的正反面/朝向匹配消融；不把 8 件样本当作量产准确率",
        "pointcloud_strategy": "按实例一次拟合 XYZ 平面并去倾斜，角度搜索只重映射单通道毫米残差；不运行全场 PLY/法线重建",
        "pointcloud_auto_gate": {
            "within_similarity": pointcloud_recipe.get(
                "pointcloud_surface_within_similarity"
            ),
            "cross_similarity": pointcloud_recipe.get(
                "pointcloud_surface_cross_similarity"
            ),
            "discriminability": pointcloud_recipe.get(
                "pointcloud_surface_discriminability"
            ),
            "decision_weight": pointcloud_recipe.get("pointcloud_surface_weight"),
        },
        "modes": modes,
        "pointcloud_matching_time_ratio_vs_rgbd": round(
            fused_time / max(rgbd_time, 1e-9), 6
        ),
        "all_modes_side_correct": all(
            mode["correct_count"] == len(EXPECTED) for mode in modes
        ),
        "pointcloud_channel_exercised": all(
            item["pointcloud_surface_used"] for item in modes[2]["checks"]
        ),
    }
    target = DATA_ROOT / "validation" / "pointcloud_ablation_latest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"报告：{target.resolve()}")
    return 0 if report["all_modes_side_correct"] and report["pointcloud_channel_exercised"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
