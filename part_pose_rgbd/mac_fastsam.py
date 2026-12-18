"""FastSAM inference on Apple Silicon. Imported only by the inference worker."""

from __future__ import annotations

import torch
from ultralytics import FastSAM


class MacFastSAM:
    """Keep the model resident, retrying the same image on CPU in auto mode."""

    def __init__(self, weights: str, device: str):
        self.weights = weights
        self.auto = device == "auto"
        self.fallback_reason = None
        if device not in {"auto", "cpu", "mps"}:
            raise ValueError(f"Unknown Mac device: {device}")
        self.device = "mps" if self.auto else device
        if self.device == "mps" and not torch.backends.mps.is_available():
            if not self.auto:
                raise RuntimeError("PyTorch MPS unavailable. Use --device auto or cpu.")
            self.device = "cpu"
            self.fallback_reason = "PyTorch MPS unavailable"
        self.model = FastSAM(weights)

    @torch.inference_mode()
    def predict(self, image, **settings):
        try:
            return self._predict(image, settings)
        except (RuntimeError, NotImplementedError) as exc:
            if not self.auto or self.device != "mps":
                raise
            self.fallback_reason = f"{type(exc).__name__}: {exc}"[:500]
            self.device = "cpu"
            # Ultralytics caches the predictor and its device on first use.
            self.model = FastSAM(self.weights)
            return self._predict(image, settings)

    def _predict(self, image, settings):
        result = self.model.predict(image, device=self.device, **settings)[0]
        actual = self.model.predictor.device.type
        if actual != self.device:
            raise RuntimeError(f"Requested {self.device}, predictor uses {actual}")
        if actual == "mps":
            # Surface asynchronous errors before declaring success or timing a frame.
            torch.mps.synchronize()
        return result

    def status(self):
        return {"device": self.device, "fallback_reason": self.fallback_reason}
