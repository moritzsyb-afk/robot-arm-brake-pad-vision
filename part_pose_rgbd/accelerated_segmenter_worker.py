#!/usr/bin/env python3
"""Persistent FastSAM worker used by the RGB-D recognition service."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import sys
import time
from multiprocessing import resource_tracker, shared_memory

import cv2
import numpy as np


from worker_lifetime import start_parent_watchdog


def emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="auto" if sys.platform == "darwin" else "0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()
    start_parent_watchdog(args.parent_pid)
    started = time.perf_counter()
    # stdout is reserved for the line-based IPC protocol, even on first launch.
    with redirect_stdout(sys.stderr):
        from ultralytics import FastSAM
        from ultralytics.utils import LOGGER
        LOGGER.setLevel("ERROR")
        if sys.platform == "darwin":
            from mac_fastsam import MacFastSAM
            model = MacFastSAM(args.model, args.device)
            predict = model.predict
            status = model.status
        else:
            model = FastSAM(args.model)

            def predict(image, **options):
                return model.predict(image, device=args.device, **options)[0]

            def status():
                return {"device": str(model.predictor.device)}

        predict(np.zeros((args.imgsz, args.imgsz, 3), np.uint8),
                imgsz=args.imgsz, conf=0.15, iou=0.7, retina_masks=True, verbose=False)
    emit({"ready": True, "startup_ms": round((time.perf_counter() - started) * 1000, 1),
          **status()})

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
                # The creating Web process owns unlinking this segment.
                resource_tracker.unregister(shm._name, "shared_memory")
            infer_started = time.perf_counter()
            with redirect_stdout(sys.stderr):
                result = predict(
                    image,
                    imgsz=args.imgsz,
                    conf=float(request.get("confidence", 0.15)),
                    iou=float(request.get("iou", 0.7)),
                    retina_masks=True,
                    verbose=False,
                )
            proposals = []
            if result.masks is not None:
                masks = result.masks.data.detach().cpu().numpy() > 0.5
                confidences = result.boxes.conf.detach().cpu().numpy()
                for mask, confidence in zip(masks, confidences):
                    if mask.shape != image.shape[:2]:
                        mask = cv2.resize(
                            np.uint8(mask),
                            (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ) > 0
                    contours, _ = cv2.findContours(
                        np.uint8(mask) * 255,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    if not contours:
                        continue
                    contour = max(contours, key=cv2.contourArea)
                    proposals.append(
                        {
                            "confidence": round(float(confidence), 7),
                            "contour": contour[:, 0, :].astype(int).tolist(),
                        }
                    )
            emit(
                {
                    "ok": True,
                    "inference_ms": round(
                        (time.perf_counter() - infer_started) * 1000, 1
                    ),
                    "proposals": proposals,
                    **status(),
                }
            )
        except Exception as error:
            emit({"ok": False, "error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        emit({"ready": False, "error": f"{type(error).__name__}: {error}"})
        raise
