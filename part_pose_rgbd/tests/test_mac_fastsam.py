"""Test device policy without loading model weights or allocating GPU buffers."""
import os
import sys
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(sys.platform == "darwin", "Mac device selection")
class MacFastSAMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, YOLO_OFFLINE="true"):
            import mac_fastsam
        cls.module = mac_fastsam

    def setUp(self):
        self.available = self.enterContext(patch.object(
            self.module.torch.backends.mps, "is_available", return_value=True
        ))
        self.factory = self.enterContext(patch.object(self.module, "FastSAM"))
        self.sync = self.enterContext(patch.object(self.module.torch.mps, "synchronize"))

    def test_cpu_only_host(self):
        self.available.return_value = False
        model = self.module.MacFastSAM("test.pt", "auto")
        self.assertEqual(model.device, "cpu")
        self.assertTrue(model.fallback_reason)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.module.MacFastSAM("test.pt", "mps")

    def test_runtime_fallback_retries_same_image_and_stays_on_cpu(self):
        gpu, cpu = Mock(), Mock()
        gpu.predict.side_effect = RuntimeError("unsupported MPS operation")
        cpu.predictor.device.type = "cpu"
        cpu.predict.return_value = ["ok"]
        self.factory.side_effect = [gpu, cpu]
        model = self.module.MacFastSAM("test.pt", "auto")
        image = object()
        self.assertEqual(model.predict(image, imgsz=640), "ok")
        cpu.predict.assert_called_once_with(image, device="cpu", imgsz=640)
        self.assertEqual(model.predict(image), "ok")
        self.assertIn("unsupported", model.fallback_reason)
        self.assertEqual(gpu.predict.call_count, 1)

    def test_forced_mps_detects_silent_cpu_substitution(self):
        predictor = self.factory.return_value
        predictor.predict.return_value = ["ok"]
        predictor.predictor.device.type = "cpu"
        model = self.module.MacFastSAM("test.pt", "mps")
        with self.assertRaisesRegex(RuntimeError, "predictor uses cpu"):
            model.predict(object())
        predictor.predictor.device.type = "mps"
        self.assertEqual(model.predict(object()), "ok")
        self.sync.assert_called_once()

    def test_cpu_error_is_propagated(self):
        self.factory.return_value.predict.side_effect = RuntimeError("bad image")
        with self.assertRaisesRegex(RuntimeError, "bad image"):
            self.module.MacFastSAM("test.pt", "cpu").predict(object())
        self.assertEqual(self.factory.call_count, 1)
