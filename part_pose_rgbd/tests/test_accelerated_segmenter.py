from __future__ import annotations

import unittest

import numpy as np

from accelerated_segmenter_rknn_worker import decode, letterbox


class AcceleratedSegmenterPostprocessTests(unittest.TestCase):
    def test_letterbox_preserves_aspect_and_reports_padding(self):
        image = np.zeros((200, 400, 3), np.uint8)
        output, scale, left, top = letterbox(image, 640)
        self.assertEqual(output.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 1.6)
        self.assertEqual(left, 0)
        self.assertEqual(top, 160)

    def test_rknn_yolov8_seg_decode_returns_source_contour(self):
        prediction = np.zeros((1, 37, 8400), np.float32)
        prediction[0, 0:4, 0] = (320.0, 320.0, 200.0, 120.0)
        prediction[0, 4, 0] = 0.9
        prediction[0, 5, 0] = 8.0
        prototype = np.zeros((1, 32, 160, 160), np.float32)
        prototype[0, 0, 55:105, 45:115] = 1.0
        proposals = decode(
            [prediction, prototype],
            (320, 640),
            1.0,
            0,
            160,
            0.25,
            0.7,
            640,
        )
        self.assertEqual(len(proposals), 1)
        self.assertAlmostEqual(proposals[0]["confidence"], 0.9, places=5)
        contour = np.asarray(proposals[0]["contour"])
        self.assertGreater(len(contour), 3)
        self.assertTrue(np.all(contour[:, 0] >= 0))
        self.assertTrue(np.all(contour[:, 0] < 640))
        self.assertTrue(np.all(contour[:, 1] >= 0))
        self.assertTrue(np.all(contour[:, 1] < 320))


if __name__ == "__main__":
    unittest.main()
