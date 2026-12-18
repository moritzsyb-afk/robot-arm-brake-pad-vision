#!/usr/bin/env python3
"""End-to-end Web/camera latency gate using fresh synchronized RGB-D frames."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def request_json(url: str, body: dict | None = None) -> dict:
    data = None
    headers: dict[str, str] = {}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5002")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("--min-margin", type=float, default=0.025)
    args = parser.parse_args()

    body = {
        "recipe_id": args.recipe,
        "scene_config_id": args.scene,
        "min_score": args.min_score,
        "min_margin": args.min_margin,
    }
    request_json(f"{args.url}/api/detect/live-prepare", body)
    prepare_status: dict = {}
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        prepare_status = request_json(
            f"{args.url}/api/detect/live-prepare/status"
        )
        if (
            prepare_status.get("ready")
            and prepare_status.get("recipe_id") == args.recipe
            and prepare_status.get("scene_config_id") == args.scene
        ):
            break
        time.sleep(0.25)
    else:
        raise RuntimeError(f"Web 后台预热未就绪：{prepare_status}")

    rows: list[dict] = []
    for index in range(args.runs):
        started = time.perf_counter()
        result = request_json(
            f"{args.url}/api/detect", {**body, "warmup_frames": 1}
        )
        wall_ms = (time.perf_counter() - started) * 1000.0
        timing = result.get("timing_ms", {})
        proposal_method = result.get("segmentation", {}).get("proposal_method")
        passed = bool(
            result.get("count") == args.expected_count
            and wall_ms < 1000.0
            and str(proposal_method).startswith(("fastsam_", "accelerated_"))
            and not result.get("stable_scene_reuse")
        )
        row = {
            "index": index + 1,
            "capture_id": result.get("capture_id"),
            "passed": passed,
            "wall_ms": round(wall_ms, 3),
            "server_total_ms": timing.get("total"),
            "capture_ms": timing.get("capture"),
            "recognition_ms": timing.get("recognition"),
            "count": result.get("count"),
            "accepted_count": result.get("accepted_count"),
            "proposal_method": proposal_method,
            "stable_scene_reuse": bool(result.get("stable_scene_reuse")),
        }
        rows.append(row)
        print(
            f"[{index + 1}/{args.runs}] {wall_ms:.1f} ms "
            f"count={row['count']} {'PASS' if passed else 'FAIL'}",
            flush=True,
        )

    wall_times = [float(row["wall_ms"]) for row in rows]
    ordered = sorted(wall_times)
    server_status = request_json(f"{args.url}/api/status")
    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "contract": "fresh_synchronized_rgbd_web_request_no_result_reuse",
        "recipe_id": args.recipe,
        "scene_config_id": args.scene,
        "expected_original_image_count": args.expected_count,
        "all_passed": all(row["passed"] for row in rows),
        "completed_runs": len(rows),
        "under_one_second_count": sum(value < 1000.0 for value in wall_times),
        "maximum_wall_ms": round(max(wall_times), 3),
        "mean_wall_ms": round(statistics.mean(wall_times), 3),
        "p95_wall_ms": round(
            ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 3
        ),
        "prepare_status": prepare_status,
        "server_status": {
            "camera": server_status.get("camera"),
            "accelerated_segmentation": server_status.get(
                "accelerated_segmentation"
            ),
        },
        "runs": rows,
    }
    report_path = (
        ROOT / "data" / "validation" / "web_live_changed_frame_sla_latest.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"runs", "server_status"}
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"报告：{report_path}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
