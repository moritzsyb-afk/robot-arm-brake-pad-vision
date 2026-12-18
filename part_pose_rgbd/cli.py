#!/usr/bin/env python3
"""Command-line capture and replay interface for the RGB-D part-pose system."""

from __future__ import annotations

import argparse
import json

import cv2

from app import (
    RECIPES_ROOT,
    detection_height_range,
    load_detection_background,
    load_scene,
    recipe_roi,
)
from camera import capture_dir, capture_rgbd, load_capture, probe_camera
from core import annotate, detect_parts, list_recipes, load_recipe, normalized_polygon_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini 335Le 零件正反面与朝向识别")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--probe", action="store_true", help="枚举相机")
    action.add_argument("--capture", action="store_true", help="抓取一组同步 RGB-D")
    action.add_argument("--list-recipes", action="store_true", help="列出配方")
    action.add_argument("--detect", action="store_true", help="识别正反面和角度")
    parser.add_argument("--recipe", help="识别使用的完整配方名")
    parser.add_argument("--capture-id", help="复用已有抓拍；省略则实时抓拍")
    parser.add_argument("--min-score", type=float, help="覆盖场景默认最低匹配分")
    parser.add_argument("--min-margin", type=float, help="覆盖场景默认正反最小分差")
    parser.add_argument("--min-height", type=float, help="覆盖配方/回放默认最小前景高度 mm")
    parser.add_argument("--max-height", type=float, help="覆盖配方/回放默认最大前景高度 mm")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.probe:
        print(json.dumps(probe_camera(), ensure_ascii=False, indent=2))
        return 0
    if args.list_recipes:
        print(json.dumps(list_recipes(RECIPES_ROOT), ensure_ascii=False, indent=2))
        return 0
    if args.capture:
        capture_id, metadata = capture_rgbd()
        print(json.dumps({"capture_id": capture_id, "metadata": metadata}, ensure_ascii=False, indent=2))
        return 0
    if not args.recipe:
        raise ValueError("--detect 必须同时指定 --recipe")
    capture_id = args.capture_id
    if not capture_id:
        capture_id, _ = capture_rgbd(warmup_frames=5)
    color, depth, xyz, metadata = load_capture(capture_id)
    recipe = load_recipe(RECIPES_ROOT, args.recipe)
    scene = load_scene()
    roi_points, roi_source = recipe_roi(recipe, scene)
    roi = normalized_polygon_mask(color.shape[:2], roi_points)
    background, background_source, background_capture_id = load_detection_background(
        recipe, scene, capture_id, depth.shape
    )
    min_height, max_height = detection_height_range(
        recipe,
        scene,
        background_source,
        args.min_height,
        args.max_height,
    )
    result = detect_parts(
        color,
        depth,
        xyz,
        roi,
        recipe,
        background_depth=background,
        min_height_mm=min_height,
        max_height_mm=max_height,
        table_zero_image_deg=float(scene["table_zero_image_deg"]),
        min_score=float(args.min_score if args.min_score is not None else scene["min_score"]),
        min_margin=float(args.min_margin if args.min_margin is not None else scene["min_margin"]),
    )
    result.update(
        {
            "capture_id": capture_id,
            "recipe_id": args.recipe,
            "device": metadata.get("device"),
            "roi_source": roi_source,
            "roi_normalized": roi_points,
            "background_source": background_source,
            "background_capture_id": background_capture_id,
            "height_range_mm": {"min": min_height, "max": max_height},
            "recipe_provisional": bool(recipe["manifest"].get("provisional", False)),
            "semantic_definition": recipe["manifest"].get("semantic_definition"),
            "zero_definition": recipe["manifest"].get("zero_definition"),
        }
    )
    target = capture_dir(capture_id)
    cv2.imwrite(str(target / "annotated.jpg"), annotate(color, result), [cv2.IMWRITE_JPEG_QUALITY, 94])
    (target / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"错误：{exc}")
        raise SystemExit(2)
