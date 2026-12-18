#!/usr/bin/env python3
"""End-to-end Web gate for current-frame direction, contour and latency."""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from camera import load_capture
from core import load_recipe
from validate_cross_recipe_regression import _original_contour_evidence


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TRUTH_PATH = (
    DATA
    / "validation"
    / "ground_truth"
    / "20260825_wide_static_5_parts.json"
)
REPORT = DATA / "validation" / "web_orientation_live_latest.json"


def cyclic_error(first: float, second: float) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def post_json(url: str, payload: dict, timeout: float = 15.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:5002")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--recipe-id", default="宽")
    parser.add_argument(
        "--scene-config-id", default="cfg-20260817-095235-232881"
    )
    args = parser.parse_args()
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    expected = list(truth["captures"].values())[-1]
    recipe = load_recipe(DATA / "recipes", args.recipe_id)
    payload = {
        "recipe_id": args.recipe_id,
        "scene_config_id": args.scene_config_id,
        "min_score": 0.55,
        "min_margin": 0.025,
        "warmup_frames": 1,
    }
    cases = []
    for iteration in range(args.iterations):
        started = time.perf_counter()
        result = post_json(f"{args.base_url}/api/detect", payload)
        wall_ms = (time.perf_counter() - started) * 1000.0
        unmatched = set(range(len(result.get("detections", []))))
        objects = []
        for reference in expected:
            if not unmatched:
                objects.append(
                    {"object_id": reference["object_id"], "passed": False}
                )
                continue
            index = min(
                unmatched,
                key=lambda item: math.dist(
                    reference["center"],
                    (
                        result["detections"][item]["center_color_px"]["x"],
                        result["detections"][item]["center_color_px"]["y"],
                    ),
                ),
            )
            unmatched.remove(index)
            actual = result["detections"][index]
            center_error = math.dist(
                reference["center"],
                (
                    actual["center_color_px"]["x"],
                    actual["center_color_px"]["y"],
                ),
            )
            angle_error = cyclic_error(
                float(actual["theta_recipe_deg"]),
                float(reference["theta_recipe_deg"]),
            )
            objects.append(
                {
                    "object_id": reference["object_id"],
                    "passed": bool(
                        center_error <= 18.0
                        and str(actual["best_side"]) == str(reference["side"])
                        and angle_error <= 15.0
                    ),
                    "expected_side": reference["side"],
                    "actual_best_side": actual["best_side"],
                    "actual_theta_recipe_deg": actual["theta_recipe_deg"],
                    "angle_error_deg": round(angle_error, 6),
                    "center_error_px": round(center_error, 6),
                    "orientation_evidence_source": actual.get(
                        "orientation_evidence_source"
                    ),
                }
            )
        capture_id = str(result["capture_id"])
        color, depth, _, _ = load_capture(capture_id)
        contour_evidence = _original_contour_evidence(
            color, depth, result, recipe
        )
        total_ms = float(result["timing_ms"]["total"])
        passed = bool(
            len(result.get("detections", [])) == len(expected)
            and int(result.get("accepted_count", 0)) == len(expected)
            and not unmatched
            and not result.get("stable_scene_reuse")
            and total_ms < 1000.0
            and contour_evidence["passed"]
            and all(item["passed"] for item in objects)
        )
        cases.append(
            {
                "iteration": iteration + 1,
                "capture_id": capture_id,
                "passed": passed,
                "wall_ms": round(wall_ms, 3),
                "total_ms": total_ms,
                "count": len(result.get("detections", [])),
                "accepted_count": int(result.get("accepted_count", 0)),
                "stable_scene_reuse": bool(result.get("stable_scene_reuse")),
                "contour_evidence": contour_evidence,
                "objects": objects,
            }
        )
        print(
            f"[{iteration + 1}/{args.iterations}] "
            f"{total_ms:.1f} ms "
            f"max-angle={max(item.get('angle_error_deg', 999.0) for item in objects):.3f} "
            f"{'PASS' if passed else 'FAIL'}",
            flush=True,
        )
    totals = [float(case["total_ms"]) for case in cases]
    angle_errors = [
        float(item["angle_error_deg"])
        for case in cases
        for item in case["objects"]
        if item.get("angle_error_deg") is not None
    ]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "contract": "live_synchronized_rgbd_selected_direction_and_source_contour",
        "iterations": args.iterations,
        "all_passed": all(case["passed"] for case in cases),
        "maximum_total_ms": round(max(totals, default=0.0), 3),
        "maximum_wall_ms": round(
            max((float(case["wall_ms"]) for case in cases), default=0.0), 3
        ),
        "maximum_angle_error_deg": round(max(angle_errors, default=0.0), 6),
        "cases": cases,
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, ensure_ascii=False, indent=2))
    print(f"报告：{REPORT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
