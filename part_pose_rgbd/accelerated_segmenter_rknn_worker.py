#!/usr/bin/env python3
"""RK3588 RKNN backend for the persistent instance-proposal protocol."""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np

from worker_lifetime import start_parent_watchdog


def emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    scale = min(size / max(width, 1), size / max(height, 1))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), scale, left, top


def box_iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(x1 - x0, 0.0) * np.maximum(y1 - y0, 0.0)
    first_area = max(float((box[2] - box[0]) * (box[3] - box[1])), 0.0)
    other_area = np.maximum(
        (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 0.0
    )
    return intersection / np.maximum(first_area + other_area - intersection, 1e-6)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    while order.size:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        order = remaining[box_iou_one(boxes[current], boxes[remaining]) <= threshold]
    return kept


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def decode(
    outputs: list[np.ndarray],
    original_shape: tuple[int, int],
    scale: float,
    left: int,
    top: int,
    confidence: float,
    iou: float,
    image_size: int,
) -> list[dict]:
    prediction = np.asarray(outputs[0])
    prototype = np.asarray(outputs[1])
    prediction = np.squeeze(prediction, axis=0)
    if prediction.shape[0] < prediction.shape[1]:
        prediction = prediction.T
    if prediction.shape[1] < 37:
        raise RuntimeError(f"unexpected RKNN prediction shape: {prediction.shape}")
    prototype = np.squeeze(prototype, axis=0)
    if prototype.shape[0] != 32 and prototype.shape[-1] == 32:
        prototype = np.transpose(prototype, (2, 0, 1))
    scores = prediction[:, 4]
    valid = scores >= float(confidence)
    prediction = prediction[valid]
    scores = scores[valid]
    if prediction.size == 0:
        return []
    xywh = prediction[:, :4]
    boxes = np.column_stack(
        (
            xywh[:, 0] - xywh[:, 2] * 0.5,
            xywh[:, 1] - xywh[:, 3] * 0.5,
            xywh[:, 0] + xywh[:, 2] * 0.5,
            xywh[:, 1] + xywh[:, 3] * 0.5,
        )
    ).astype(np.float32)
    keep = nms(boxes, scores, float(iou))
    boxes = boxes[keep]
    scores = scores[keep]
    coefficients = prediction[keep, 5:37]
    masks = sigmoid(coefficients @ prototype.reshape(32, -1)).reshape(
        -1, prototype.shape[1], prototype.shape[2]
    )
    original_height, original_width = original_shape
    resized_width = max(1, int(round(original_width * scale)))
    resized_height = max(1, int(round(original_height * scale)))
    proposals: list[dict] = []
    for mask, box, score in zip(masks, boxes, scores):
        full = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        # Suppress mask coefficients outside their decoded detection box before
        # removing letterbox padding, matching YOLOv8/FastSAM retina masks.
        x0, y0, x1, y1 = np.clip(np.rint(box).astype(int), 0, image_size)
        cropped = np.zeros_like(full)
        if x1 > x0 and y1 > y0:
            cropped[y0:y1, x0:x1] = full[y0:y1, x0:x1]
        unpadded = cropped[top : top + resized_height, left : left + resized_width]
        source_mask = cv2.resize(
            np.uint8(unpadded >= 0.5),
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )
        contours, _ = cv2.findContours(
            source_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        proposals.append(
            {
                "confidence": round(float(score), 7),
                "contour": contour[:, 0, :].astype(int).tolist(),
            }
        )
    return proposals


def main() -> None:
    from rknnlite.api import RKNNLite

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()
    start_parent_watchdog(args.parent_pid)
    started = time.perf_counter()
    runtime = RKNNLite()
    if runtime.load_rknn(args.model) != 0:
        raise RuntimeError("RKNN model load failed")
    core_mask = getattr(RKNNLite, "NPU_CORE_0_1_2", RKNNLite.NPU_CORE_AUTO)
    if runtime.init_runtime(core_mask=core_mask) != 0:
        raise RuntimeError("RK3588 NPU runtime initialization failed")
    runtime.inference(
        inputs=[np.zeros((1, args.imgsz, args.imgsz, 3), np.uint8)]
    )
    emit({"ready": True, "startup_ms": round((time.perf_counter() - started) * 1000, 1)})

    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get("command") == "stop":
                    emit({"ok": True, "stopped": True})
                    return
                shape = tuple(int(value) for value in request["shape"])
                shm = shared_memory.SharedMemory(name=str(request["shared_memory"]))
                try:
                    image = np.ndarray(shape, dtype=np.uint8, buffer=shm.buf).copy()
                finally:
                    shm.close()
                    resource_tracker.unregister(shm._name, "shared_memory")
                input_image, scale, left, top = letterbox(image, args.imgsz)
                infer_started = time.perf_counter()
                outputs = runtime.inference(inputs=[input_image[None]])
                proposals = decode(
                    outputs,
                    image.shape[:2],
                    scale,
                    left,
                    top,
                    float(request.get("confidence", 0.15)),
                    float(request.get("iou", 0.70)),
                    args.imgsz,
                )
                emit(
                    {
                        "ok": True,
                        "inference_ms": round(
                            (time.perf_counter() - infer_started) * 1000, 1
                        ),
                        "proposals": proposals,
                    }
                )
            except Exception as error:
                emit({"ok": False, "error": f"{type(error).__name__}: {error}"})
    finally:
        runtime.release()


if __name__ == "__main__":
    main()
