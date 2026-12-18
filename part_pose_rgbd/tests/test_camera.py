from __future__ import annotations

import unittest
from unittest.mock import Mock, patch
import time

import numpy as np

from camera import PersistentRgbdCamera, normalize_xyz_coordinates


class CameraRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.camera = PersistentRgbdCamera()
        self.process = Mock()
        self.process.poll.return_value = None
        self.camera._process = self.process
        self.camera._started_at = time.monotonic()

    @patch("camera.prepare_camera_network")
    def test_cold_start_and_recent_frames_are_left_alone(self, prepare):
        self.camera._ensure_running()
        self.camera._last_frame_at = time.monotonic()
        self.camera._ensure_running()
        prepare.assert_not_called()
        self.process.terminate.assert_not_called()

    @patch("camera.prepare_camera_network", side_effect=RuntimeError("offline"))
    def test_stalled_bridge_discards_cached_frame_and_retries(self, prepare):
        self.camera._latest_jpeg = b"old"
        self.camera._last_frame_at = time.monotonic() - 10
        with self.assertRaises(RuntimeError):
            self.camera.wait_for_frame(timeout=0)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.camera._ensure_running()
        self.assertEqual(prepare.call_count, 2)
        self.process.terminate.assert_called_once()
        self.assertIsNone(self.camera._latest_jpeg)



class CoordinateContractTests(unittest.TestCase):
    def test_left_hand_bridge_cloud_is_normalized_to_official_right_hand_axes(self):
        xyz = np.array([[[10.0, 20.0, 800.0], [-10.0, -30.0, 810.0]]], np.float32)
        actual = normalize_xyz_coordinates(
            xyz,
            {
                "coordinate_system": (
                    "color optical left-handed: +X right, +Y up, +Z forward"
                )
            },
        )
        np.testing.assert_allclose(
            actual,
            np.array([[[10.0, -20.0, 800.0], [-10.0, 30.0, 810.0]]], np.float32),
        )
        np.testing.assert_array_equal(xyz[:, :, 1], np.array([[20.0, -30.0]], np.float32))

    def test_right_hand_cloud_is_not_copied_or_flipped(self):
        xyz = np.ones((2, 2, 3), np.float32)
        actual = normalize_xyz_coordinates(
            xyz,
            {"coordinate_system": "color optical right-handed: +X right, +Y down, +Z forward"},
        )
        self.assertIs(actual, xyz)


if __name__ == "__main__":
    unittest.main()
