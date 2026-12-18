import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import accelerated_segmenter as accelerator
from core import _blue_bin_background


class FloorTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((120, 160), 836, np.uint16)
        self.recorded = np.full_like(self.depth, 792)
        self.recorded[0] = 0
        self.color = np.full((*self.depth.shape, 3), (190, 134, 91), np.uint8)
        self.roi = np.full_like(self.depth, 255, np.uint8)
        self.color[20:100, 40:120] = 165
        self.depth[20:100, 40:120] = 816

    def fit(self):
        return _blue_bin_background(self.color, self.depth, self.roi, self.recorded, 100)

    def test_displaced_floor_only_changes_working_background(self):
        bg, info = self.fit()
        self.assertEqual(info["offset_mm"], 44)
        self.assertAlmostEqual(bg[60, 80] - self.depth[60, 80], 20)
        self.assertEqual(self.recorded[60, 80], 792)
        self.assertFalse(bg[0].any())

    def test_no_correction_without_support(self):
        self.color[10:] = 165
        self.assertIs(self.fit()[0], self.recorded)

    def test_unchanged_and_excessive_shift(self):
        for level in (793, 900):
            self.depth[:] = level
            self.assertIs(self.fit()[0], self.recorded)

    def test_high_stack_retains_original_calibration(self):
        self.depth[20:100, 40:120] = 700
        background, warning = self.fit()
        self.assertIs(background, self.recorded)
        self.assertGreater(warning["height_out_of_range_mm"], 100)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        worker = Path(temp.name) / "test_worker.py"
        worker.write_text("""
import json, os, sys
from pathlib import Path
marker = Path(__file__).with_suffix('.failed')
print(json.dumps({'ready': True}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if not marker.exists() or os.getenv('ALWAYS_FAIL'):
        marker.write_text(request['shared_memory'])
        print(json.dumps({'ok': False, 'error': 'CUDA launch failure'}), flush=True)
    else:
        print(json.dumps({'ok': True, 'same_frame': marker.read_text() == request['shared_memory']}), flush=True)
""")
        env = patch.dict(os.environ, PART_POSE_ACCELERATED_PYTHON=sys.executable,
                         PART_POSE_ACCELERATED_WORKER=str(worker),
                         PART_POSE_ACCELERATED_MODEL=str(worker),
                         PART_POSE_ACCELERATED_SEGMENTATION="1")
        env.start()
        self.addCleanup(env.stop)
        for name, val in [("_PROCESS", None), ("_RETRY_AFTER", 0.0),
                          ("_DISABLED_REASON", None), ("_SUSPENDED_AT_START", 0.0)]:
            guard = patch.object(accelerator, name, val)
            guard.start()
            self.addCleanup(guard.stop)
        self.addCleanup(accelerator.shutdown_accelerated_segmenter)
        self.image = np.zeros((20, 20, 3), np.uint8)

    def test_launch_failure_retries_exact_frame_on_new_worker(self):
        first = accelerator.warm_accelerated_segmenter()
        with self.assertLogs(accelerator.__name__, 'WARNING'):
            result = accelerator.propose_instances(self.image)
        self.assertTrue(result["same_frame"])
        status = accelerator.accelerated_segmenter_status()
        self.assertNotEqual(first["pid"], status["pid"])
        self.assertIsNone(status["error"])

    def test_persistent_failure_has_bounded_retries(self):
        with patch.dict(os.environ, ALWAYS_FAIL="1"), self.assertLogs(accelerator.__name__, 'WARNING') as logs:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "CUDA launch failure"):
                    accelerator.propose_instances(self.image)
        self.assertEqual(len(logs.output), 2)
        self.assertFalse(accelerator.accelerated_segmenter_status()["running"])

    def test_resume_discards_old_worker(self):
        with patch.object(accelerator, "_suspended_seconds", side_effect=[1, 1, 100]):
            a, b, c = [accelerator.warm_accelerated_segmenter()["pid"] for _ in range(3)]
        self.assertEqual(a, b)
        self.assertNotEqual(b, c)
