"""Offline Mac launcher for the Gemini RGB-D application and FastSAM worker."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

import cv2
from flask import Flask, abort, jsonify, render_template, send_file

import accelerated_segmenter as segmenter
import app as vision
import camera
import core

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT.parent / ".runtime"
FRAMES = ("20260903_163836_017000", "20260907_100538_183179")
web = Flask(__name__)
lock = threading.Lock()


def configure_accelerator(device):
    for name in ("config", "mpl"):
        (RUNTIME / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(RUNTIME / "config"),
        MPLCONFIGDIR=str(RUNTIME / "mpl"),
        YOLO_OFFLINE="true",
        PART_POSE_ACCELERATED_SEGMENTATION="1",
        PART_POSE_ACCELERATED_PYTHON=sys.executable,
        PART_POSE_ACCELERATED_WORKER=str(ROOT / "accelerated_segmenter_worker.py"),
        PART_POSE_ACCELERATED_MODEL=str(ROOT / "models/FastSAM-s.pt"),
        PART_POSE_ACCELERATED_DEVICE=device,
    )
    os.environ.setdefault("PART_POSE_PROCESS_MATCHING", "1")
    os.environ.setdefault("PART_POSE_MATCH_PROCESSES", "4")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")


def configure(device):
    configure_accelerator(device)
    (RUNTIME / "captures").mkdir(exist_ok=True)
    # Keep the archived results immutable, including when Flask writes annotations.
    camera.CAPTURES_ROOT = vision.CAPTURES_ROOT = RUNTIME / "captures"
    for frame in FRAMES:
        camera.import_capture(ROOT / "data/captures" / frame, frame)


def sample(frame):
    if frame not in FRAMES:
        abort(404)
    archived = json.loads((ROOT / "data/captures" / frame / "results.json").read_text())
    return dict(capture_id=frame, recipe_id=archived["recipe_id"],
                scene_config_id=archived["scene_config_id"], **archived["thresholds"])


def replay(frame):
    body = sample(frame)
    result = vision._run_detection_for_capture(body, frame)
    diag = result["segmentation"]
    if diag.get("accelerator_error"):
        raise RuntimeError(diag["accelerator_error"])
    result.update(frame_source="frozen_capture", fresh_capture=False,
                  accelerator=segmenter.accelerated_segmenter_status())
    out = camera.capture_dir(frame)
    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result


def sample_crops():
    crops = {}
    for frame in FRAMES:
        color, depth, _, _ = camera.load_capture(frame)
        scene = vision.load_scene(sample(frame)["scene_config_id"])
        roi = core.normalized_polygon_mask(depth.shape, scene["roi_normalized"])
        x, y, w, h = cv2.boundingRect(roi)
        crops[frame] = color[y:y+h, x:x+w]
    return crops


def benchmark(runs):
    crops = sample_crops()
    report = {}
    for device in ("cpu", "mps"):
        segmenter.shutdown_accelerated_segmenter()
        os.environ["PART_POSE_ACCELERATED_DEVICE"] = device
        status = segmenter.warm_accelerated_segmenter()
        if status["device"] != device:
            raise RuntimeError(status)
        report[device] = {}
        for frame, image in crops.items():
            times, counts = [], []
            for i in range(runs + 2):
                start = time.perf_counter()
                result = segmenter.propose_instances(image)
                elapsed = (time.perf_counter() - start) * 1000
                if i >= 2:
                    times.append(round(elapsed, 2))
                    counts.append(len(result["proposals"]))
            report[device][frame] = dict(median_ms=round(statistics.median(times), 2),
                                         times_ms=times, proposals=counts)
            print(device, frame, "分割往返中位数", statistics.median(times), "ms", flush=True)
    (RUNTIME / "benchmark.json").write_text(json.dumps(report, indent=2))


@web.get("/")
def index():
    return render_template("mac.html", samples=[sample(f) for f in FRAMES],
                           backend=segmenter.accelerated_segmenter_status())


@web.get("/api/capture/<frame>/<name>")
def image(frame, name):
    if frame not in FRAMES or name not in {"color.jpg", "annotated.jpg", "results.json"}:
        abort(404)
    with lock:
        path = camera.capture_dir(frame) / name
        if not path.is_file():
            abort(404)
        return send_file(path, max_age=0)


@web.post("/replay/<frame>")
def run_frame(frame):
    if frame not in FRAMES:
        abort(404)
    with lock:
        try:
            return jsonify(replay(frame))
        except Exception as error:
            web.logger.exception("Replay failed")
            return jsonify(error=str(error)), 500


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("web", "replay", "benchmark"), nargs="?", default="web")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--port", type=int, default=5002)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    configure(args.device)
    try:
        if args.mode == "benchmark":
            benchmark(args.runs)
            return
        print("FastSAM", segmenter.warm_accelerated_segmenter(), flush=True)
        if args.mode == "web":
            # Prepare the non-square ROI graphs before the first interactive request.
            for crop in sample_crops().values():
                segmenter.propose_instances(crop)
            web.run(host="127.0.0.1", port=args.port, use_reloader=False)
        else:
            for frame in FRAMES:
                result = replay(frame)
                print(result["recipe_id"], result["segmentation"].get("proposal_method"),
                      result["accelerator"], result["timing_ms"],
                      "检出", result["count"], "接受", result["accepted_count"],
                      camera.capture_dir(frame), flush=True)
    finally:
        segmenter.shutdown_accelerated_segmenter()
        core.shutdown_match_processes()


if __name__ == "__main__":
    main()
