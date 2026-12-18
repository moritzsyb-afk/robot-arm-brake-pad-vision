from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from core import (
    _assess_physical_size,
    _batch_calibrate_surface_l,
    _fit_taught_outlines_to_source_edges,
    _face_landmark_calibration,
    _face_landmark_gate_decision,
    _face_multichannel_tie_decision,
    _face_morphology_consensus_decision,
    _face_topology_classification,
    _validated_face_spatial_consensus_decision,
    _prefer_source_outline_semantics,
    _face_spatial_calibration,
    _face_spatial_gallery_similarity,
    _initialized_stack_grid_masks,
    _layout_boundary_evidence,
    _merge_fragmented_instances,
    _orientation_projection_similarity,
    _orientation_landmark_similarity,
    _orientation_silhouette_similarity,
    _refine_top_stack_masks,
    _robust_axial_angle,
    _worker_gallery_threads_for_batch,
    apply_detection_presentation_order,
    assign_display_numbers_by_match,
    annotate,
    angular_error,
    detect_parts,
    enroll_side,
    extract_rgbd_part_mask,
    extract_white_paper_part_mask,
    list_recipes,
    list_recipe_samples,
    limit_detection_results,
    load_recipe,
    match_instance,
    pointcloud_surface_residual,
    segment_instances,
    set_recipe_sample_active,
    sort_detections_by_z_layers,
    swap_recipe_sides,
    wrap_180,
)


HEIGHT, WIDTH = 480, 640


def transform_points(points: np.ndarray, center: tuple[float, float], angle_deg: float) -> np.ndarray:
    angle = math.radians(angle_deg)
    matrix = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return points @ matrix.T + np.asarray(center)


def synthetic_scene(side: str, angle_deg: float, center=(320, 240)):
    color = np.full((HEIGHT, WIDTH, 3), 34, np.uint8)
    depth = np.full((HEIGHT, WIDTH), 820, np.uint16)
    local_outline = np.array(
        [[-78, -40], [40, -40], [40, -29], [76, -29], [82, 0], [67, 35], [-62, 35], [-82, 12]],
        np.float32,
    )
    outline = np.rint(transform_points(local_outline, center, angle_deg)).astype(np.int32)
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(mask, [outline], 255)
    color[mask > 0] = (142, 148, 153)
    depth[mask > 0] = 775

    def point(local):
        return tuple(np.rint(transform_points(np.asarray([local], np.float32), center, angle_deg)[0]).astype(int))

    if side == "front":
        for local, radius in [((-38, -10), 11), ((25, 12), 8), ((56, -12), 6)]:
            cv2.circle(color, point(local), radius, (220, 222, 218), -1, cv2.LINE_AA)
            cv2.circle(depth, point(local), radius, 768, -1)
        cv2.line(color, point((-58, 24)), point((45, 24)), (76, 80, 82), 5, cv2.LINE_AA)
    else:
        box_local = np.array([[-54, -19], [-12, -19], [-12, 17], [-54, 17]], np.float32)
        box = np.rint(transform_points(box_local, center, angle_deg)).astype(np.int32)
        cv2.fillPoly(color, [box], (73, 77, 81), cv2.LINE_AA)
        cv2.fillPoly(depth, [box], 786)
        cv2.circle(color, point((43, 1)), 13, (80, 84, 88), 4, cv2.LINE_AA)

    grid_y, grid_x = np.indices((HEIGHT, WIDTH), np.float32)
    z = depth.astype(np.float32)
    xyz = np.dstack(((grid_x - WIDTH / 2) * z / 580.0, (grid_y - HEIGHT / 2) * z / 580.0, z))
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    polygon = contour[:, 0, :].astype(np.float64) / [WIDTH - 1, HEIGHT - 1]
    arrow_local = np.array([[-55, 0], [55, 0]], np.float32)
    arrow = transform_points(arrow_local, center, angle_deg) / [WIDTH - 1, HEIGHT - 1]
    return color, depth, xyz.astype(np.float32), mask, polygon.tolist(), arrow.tolist()


def white_paper_scene(side: str, angle_deg: float = 0.0, center=(320, 240)):
    color, depth, xyz, mask, _, arrow = synthetic_scene(side, angle_deg, center)
    color[mask == 0] = (245, 245, 245)
    ys, xs = np.nonzero(mask)
    margin = 34
    x0, x1 = max(0, int(xs.min()) - margin), min(WIDTH - 1, int(xs.max()) + margin)
    y0, y1 = max(0, int(ys.min()) - margin), min(HEIGHT - 1, int(ys.max()) + margin)
    rough = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    rough /= [WIDTH - 1, HEIGHT - 1]
    return color, depth, xyz, mask, rough.tolist(), arrow


class RecipeAndPoseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.recipes = Path(self.temp.name) / "recipes"
        for side in ("front", "back"):
            color, depth, xyz, _, polygon, arrow = synthetic_scene(side, 0)
            enroll_side(self.recipes, "测试零件", side, color, depth, xyz, polygon, arrow, f"enroll-{side}")
        self.recipe = load_recipe(self.recipes, "测试零件")

    def tearDown(self):
        self.temp.cleanup()

    def test_recipe_is_ready(self):
        recipes = list_recipes(self.recipes)
        self.assertEqual(len(recipes), 1)
        self.assertTrue(recipes[0]["ready"])
        self.assertEqual(recipes[0]["recognition_profile"], "dense_rgbd_v2")
        self.assertEqual(recipes[0]["instance_selection_mode"], "top_per_stack")
        for side in ("front", "back"):
            features = self.recipe["sides"][side]["features"]
            self.assertIn("surface_residual", features)
            self.assertIn("surface_valid", features)

    def test_low_count_gallery_threads_use_only_spare_outer_parallelism(self):
        with patch.dict(
            "os.environ",
            {"PART_POSE_LOW_COUNT_WORKER_GALLERY_THREADS": "2"},
        ):
            self.assertEqual(_worker_gallery_threads_for_batch(1), 2)
            self.assertEqual(_worker_gallery_threads_for_batch(8), 2)
            self.assertEqual(_worker_gallery_threads_for_batch(9), 1)
            self.assertEqual(_worker_gallery_threads_for_batch(0), 1)

    def test_pointcloud_plane_removal_retains_local_relief(self):
        yy, xx = np.indices((180, 240), np.float32)
        mask = np.zeros((180, 240), np.uint8)
        cv2.rectangle(mask, (25, 20), (215, 160), 255, -1)
        base_z = 760.0 + 0.08 * xx - 0.05 * yy
        xyz = np.dstack((xx * 0.9, yy * 0.9, base_z)).astype(np.float32)
        flat, flat_valid = pointcloud_surface_residual(xyz, mask)
        self.assertGreater(np.count_nonzero(flat_valid), 25000)
        self.assertLess(float(np.percentile(np.abs(flat[flat_valid > 0]), 95)), 0.05)

        ridge = ((xx - 130.0) ** 2 + (yy - 85.0) ** 2) < 18.0 ** 2
        xyz[:, :, 2][ridge] += 6.0
        relief, relief_valid = pointcloud_surface_residual(xyz, mask)
        self.assertGreater(float(np.median(relief[ridge & (relief_valid > 0)])), 4.0)

    def test_multiple_samples_build_stability_aggregate(self):
        color, depth, xyz, _, polygon, arrow = synthetic_scene("front", 0)
        color = np.clip(color.astype(np.int16) + 18, 0, 255).astype(np.uint8)
        manifest = enroll_side(
            self.recipes,
            "测试零件",
            "front",
            color,
            depth,
            xyz,
            polygon,
            arrow,
            "enroll-front-second-instance",
            append=True,
        )
        self.assertEqual(manifest["sides"]["front"]["sample_count"], 2)
        recipe = load_recipe(self.recipes, "测试零件")
        self.assertEqual(len(recipe["sides"]["front"]["samples"]), 2)
        self.assertIn("stability", recipe["sides"]["front"]["features"])
        stability = recipe["sides"]["front"]["features"]["stability"]
        self.assertGreater(float(np.max(stability)), 0.2)

    def test_directional_projection_prefers_spatial_head_tail_landmark(self):
        def features(flipped: bool = False) -> dict[str, np.ndarray]:
            mask = np.zeros((64, 64), np.uint8)
            cv2.rectangle(mask, (17, 10), (47, 54), 255, -1)
            cv2.rectangle(mask, (8, 22), (19, 31), 255, -1)
            magnitude = np.zeros((64, 64), np.float32)
            cv2.line(magnitude, (11, 23), (11, 30), 1.0, 2)
            cv2.circle(magnitude, (25, 19), 4, 0.8, 2)
            gray = np.zeros((64, 64), np.uint8)
            gray[mask > 0] = 110
            cv2.circle(gray, (25, 19), 4, 210, -1)
            depth = np.zeros((64, 64), np.float32)
            depth[20:29, 10:20] = 4.0
            item = {
                "mask": mask,
                "mag": magnitude,
                "gray": gray,
                "depth_rel": depth,
                "depth_valid": (mask > 0).astype(np.uint8),
            }
            if flipped:
                return {
                    name: np.ascontiguousarray(value[::-1, ::-1])
                    for name, value in item.items()
                }
            return item

        samples = [features(), features()]
        correct, reliability, _ = _orientation_projection_similarity(
            samples, features()
        )
        opposite, _, _ = _orientation_projection_similarity(
            samples, features(flipped=True)
        )
        self.assertGreater(reliability, 0.03)
        self.assertGreater(correct - opposite, 0.10)
        silhouette_correct, silhouette_reliability = (
            _orientation_silhouette_similarity(samples, features())
        )
        silhouette_opposite, _ = _orientation_silhouette_similarity(
            samples, features(flipped=True)
        )
        self.assertGreater(silhouette_reliability, 0.08)
        self.assertGreater(silhouette_correct - silhouette_opposite, 0.20)
        landmark_correct, landmark_reliability = (
            _orientation_landmark_similarity(samples, features())
        )
        landmark_opposite, _ = _orientation_landmark_similarity(
            samples, features(flipped=True)
        )
        self.assertGreater(landmark_reliability, 0.20)
        self.assertGreater(landmark_correct - landmark_opposite, 0.15)

    def test_spatial_face_gallery_requires_sample_proven_separation(self):
        def face_features(side: str, shift: int = 0) -> dict[str, np.ndarray]:
            mask = np.zeros((128, 128), np.uint8)
            cv2.rectangle(mask, (36, 14), (92, 114), 255, -1)
            gray = np.full(mask.shape, 110, np.uint8)
            gray[mask == 0] = 0
            if side == "back":
                cv2.circle(gray, (56 + shift, 48), 9, 35, -1)
                cv2.circle(gray, (72 + shift, 80), 9, 35, -1)
            else:
                ramp = np.tile(
                    np.linspace(85 + shift, 145 + shift, 128, dtype=np.uint8),
                    (128, 1),
                )
                gray[mask > 0] = ramp[mask > 0]
            return {"gray": gray, "mask": mask}

        front = [face_features("front", shift) for shift in (-2, -1, 0, 1, 2)]
        back = [face_features("back", shift) for shift in (-2, -1, 0, 1, 2)]
        sides = {
            "front": {"samples": front},
            "back": {"samples": back},
        }
        calibration = _face_spatial_calibration(sides)
        self.assertTrue(calibration["enabled"], calibration)
        landmark = _face_landmark_calibration(sides, calibration)
        self.assertTrue(landmark["enabled"], landmark)
        self.assertEqual(landmark["landmark_side"], "back")
        self.assertGreater(
            landmark["within_p10"], landmark["spatial_threshold"]
        )
        candidate = face_features("back", 1)
        self.assertGreater(
            _face_spatial_gallery_similarity(back, candidate)
            - _face_spatial_gallery_similarity(front, candidate),
            0.04,
        )

        inconsistent = {
            "front": {"samples": front + back},
            "back": {"samples": front + back},
        }
        inconsistent_calibration = _face_spatial_calibration(inconsistent)
        self.assertFalse(inconsistent_calibration["enabled"])
        self.assertFalse(
            _face_landmark_calibration(
                inconsistent, inconsistent_calibration
            )["enabled"]
        )

    def test_face_landmark_gate_survives_bright_or_low_contrast_recesses(self):
        calibration = {
            "landmark_side": "back",
            "spatial_threshold": 0.77,
            "spatial_topology_threshold": 0.70,
            "landmark_contrast_threshold": 0.47,
            "separation": 0.052,
        }
        # A pale/specular recess no longer has to look dark when both its
        # learned spatial placement and Lab appearance support the rich face.
        present, source, _ = _face_landmark_gate_decision(
            calibration, 0.75, "back", 0.39, 0.07
        )
        self.assertTrue(present)
        self.assertEqual(source, "topology_multimodal")

        # Partial visibility may slightly lower spatial correlation, but a
        # strong compact recess still supplies independent evidence.
        present, source, _ = _face_landmark_gate_decision(
            calibration, 0.69, "back", 0.76, -0.02
        )
        self.assertTrue(present)
        self.assertEqual(source, "strong_topology_multimodal")

        # Rough front-face texture can resemble compact topology. It must not
        # flip the result without either taught colour or sufficient contrast.
        present, source, _ = _face_landmark_gate_decision(
            calibration, 0.72, "back", 0.43, -0.08
        )
        self.assertFalse(present)
        self.assertEqual(source, "landmark_absent")

        # Even a P90-crossing spatial outlier is vetoed when taught Lab
        # evidence clearly identifies the opposite face.
        present, source, _ = _face_landmark_gate_decision(
            calibration, 0.79, "back", 0.44, -0.08
        )
        self.assertFalse(present)
        self.assertEqual(source, "landmark_absent")

    def test_face_multichannel_tie_requires_three_sample_proven_votes(self):
        calibration = {
            "enabled": False,
            "sample_count": 10,
            "leave_one_out_accuracy": 0.8,
            "median_margin": 0.08,
        }
        per_side = {
            "front": {
                "face_spatial_class_score": 0.74,
                "channels": {
                    "surface_color": 0.62,
                    "lab_histogram": 0.91,
                    "local_texture": 0.51,
                },
            },
            "back": {
                "face_spatial_class_score": 0.70,
                "channels": {
                    "surface_color": 0.60,
                    "lab_histogram": 0.86,
                    "local_texture": 0.52,
                },
            },
        }
        side, consensus, channels = _face_multichannel_tie_decision(
            calibration, per_side
        )
        self.assertEqual(side, "front")
        self.assertGreater(consensus, 0.35)
        self.assertEqual(len(channels), 4)

        # Two votes against two votes are intentionally left unresolved.
        per_side["back"]["channels"]["local_texture"] = 0.58
        per_side["back"]["channels"]["surface_color"] = 0.65
        side, _, _ = _face_multichannel_tie_decision(calibration, per_side)
        self.assertIsNone(side)

        # A recipe that did not prove repeatability cannot use the tie-breaker.
        weak = dict(calibration, leave_one_out_accuracy=0.6)
        side, _, channels = _face_multichannel_tie_decision(weak, per_side)
        self.assertIsNone(side)
        self.assertFalse(channels)

    def test_source_outline_semantics_requires_better_near_tie_evidence(self):
        calibration = {
            "enabled": False,
            "sample_count": 10,
            "leave_one_out_accuracy": 0.8,
            "median_margin": 0.08,
        }
        primary = {
            "best_side": "back",
            "side_margin": 0.004,
            "score": 0.63,
        }
        improved = {
            "best_side": "front",
            "side_margin": 0.024,
            "score": 0.68,
        }
        self.assertTrue(
            _prefer_source_outline_semantics(
                primary, improved, calibration, 1.22
            )
        )
        self.assertFalse(
            _prefer_source_outline_semantics(
                dict(primary, side_margin=0.04),
                improved,
                calibration,
                1.22,
            )
        )
        self.assertFalse(
            _prefer_source_outline_semantics(
                primary,
                dict(improved, score=0.64),
                calibration,
                1.22,
            )
        )
        self.assertFalse(
            _prefer_source_outline_semantics(
                primary, improved, calibration, 1.50
            )
        )

    def test_face_spatial_consensus_requires_strong_calibration_and_rgbd_votes(self):
        calibration = {
            "enabled": True,
            "sample_count": 12,
            "leave_one_out_accuracy": 1.0,
            "median_margin": 0.19,
        }
        per_side = {
            "front": {
                "side_decision_score": 0.526,
                "face_spatial_class_score": 0.65,
                "face_morphology_side": "back",
                "face_topology_margin": 1.2,
                "channels": {
                    "discriminative_gradient": 0.50,
                    "relative_depth": 0.45,
                    "pointcloud_surface": 0.55,
                },
            },
            "back": {
                "side_decision_score": 0.512,
                "face_spatial_class_score": 0.83,
                "face_morphology_side": "back",
                "face_topology_margin": 1.2,
                "channels": {
                    "discriminative_gradient": 0.66,
                    "relative_depth": 0.58,
                    "pointcloud_surface": 0.65,
                },
            },
        }
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, per_side
        )
        self.assertEqual(side, "back")
        self.assertTrue(diagnostic["applied"])
        self.assertEqual(diagnostic["support_votes"], 3)

        # Agreement between correlated spatial/RGB-D template channels is not
        # sufficient when independent compact-landmark topology identifies the
        # opposite face (for example a worn but genuinely smooth friction face).
        topology_conflict = {
            name: {**record, "channels": {**record["channels"]}}
            for name, record in per_side.items()
        }
        for record in topology_conflict.values():
            record["face_morphology_side"] = "front"
            record["face_topology_margin"] = 1.2
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, topology_conflict
        )
        self.assertIsNone(side)
        self.assertFalse(diagnostic["applied"])
        self.assertFalse(diagnostic["topology_agrees"])

        # Mild exposure/depth variation can reduce the spatial gap for a
        # genuinely structured face. All three independent RGB-D cues must
        # then reinforce even the weakest vote before a decision is allowed.
        moderate = {
            name: {
                **record,
                "channels": {**record["channels"]},
            }
            for name, record in per_side.items()
        }
        moderate["front"]["side_decision_score"] = 0.571
        moderate["back"]["side_decision_score"] = 0.55
        moderate["front"]["face_spatial_class_score"] = 0.69
        moderate["back"]["face_spatial_class_score"] = 0.76
        moderate["front"]["channels"] = {
            "discriminative_gradient": 0.50,
            "relative_depth": 0.44,
            "pointcloud_surface": 0.48,
        }
        moderate["back"]["channels"] = {
            "discriminative_gradient": 0.57,
            "relative_depth": 0.60,
            "pointcloud_surface": 0.62,
        }
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, moderate
        )
        self.assertEqual(side, "back")
        self.assertEqual(
            diagnostic["evidence_mode"], "full_rgbd_structural"
        )

        # A rotation-invariant colour histogram can move substantially under
        # exposure or part-to-part finish variation. It cannot veto a gallery-
        # proven spatial face when all RGB-D structural channels still agree.
        moderate["front"]["side_decision_score"] = 0.64
        moderate["back"]["side_decision_score"] = 0.52
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, moderate
        )
        self.assertEqual(side, "back")
        self.assertEqual(diagnostic["evidence_mode"], "full_rgbd_structural")

        # The same three structural votes are insufficient when face layout
        # itself is neutral, which protects rough but valid front surfaces.
        moderate["front"]["face_spatial_class_score"] = 0.71
        moderate["back"]["face_spatial_class_score"] = 0.73
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, moderate
        )
        self.assertIsNone(side)
        self.assertFalse(diagnostic["applied"])

        # A strong existing decision is not reconsidered when one of the three
        # structural channels contradicts the spatial winner.
        strong = {
            name: {**record, "channels": {**record["channels"]}}
            for name, record in per_side.items()
        }
        strong["front"]["side_decision_score"] = 0.62
        strong["back"]["channels"]["pointcloud_surface"] = 0.57
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, strong
        )
        self.assertIsNone(side)
        self.assertFalse(diagnostic["applied"])

        # Correlated spatial evidence alone is insufficient without two
        # independent RGB-D structural votes.
        conflict = {
            name: {
                **record,
                "channels": {**record["channels"]},
            }
            for name, record in per_side.items()
        }
        conflict["back"]["channels"]["relative_depth"] = 0.43
        conflict["back"]["channels"]["pointcloud_surface"] = 0.53
        side, diagnostic = _validated_face_spatial_consensus_decision(
            calibration, conflict
        )
        self.assertIsNone(side)
        self.assertFalse(diagnostic["applied"])

        weak_gallery = dict(calibration, sample_count=10)
        side, diagnostic = _validated_face_spatial_consensus_decision(
            weak_gallery, per_side
        )
        self.assertIsNone(side)
        self.assertFalse(diagnostic)

    def test_face_topology_is_a_reliable_veto_not_a_weak_decision(self):
        calibration = {
            "signature_mean": [0.0, 0.0],
            "signature_scale": [1.0, 2.0],
            "signature_centroids": {
                "front": [-1.0, 0.0],
                "back": [1.0, 0.0],
            },
        }
        side, diagnostic = _face_topology_classification(
            calibration, [0.9, 0.2]
        )
        self.assertEqual(side, "back")
        self.assertTrue(diagnostic["reliable"])
        weak_side, weak_diagnostic = _face_topology_classification(
            calibration, [0.05, 0.2]
        )
        self.assertIsNone(weak_side)
        self.assertFalse(weak_diagnostic["reliable"])

    def test_face_morphology_requires_ring_and_topology_agreement(self):
        calibration = {
            "enabled": True,
            "signature_mean": [0.0, 0.0],
            "signature_scale": [1.0, 1.0],
            "signature_centroids": {
                "front": [-1.0, 0.0],
                "back": [1.0, 0.0],
            },
            "ring_mean": [0.0, 0.0],
            "ring_scale": [1.0, 1.0],
            "ring_centroids": {
                "front": [-1.0, 0.0],
                "back": [1.0, 0.0],
            },
        }
        side, diagnostic = _face_morphology_consensus_decision(
            calibration, [-0.9, 0.0], [-0.9, 0.0]
        )
        self.assertEqual(side, "front")
        self.assertTrue(diagnostic["applied"])
        side, diagnostic = _face_morphology_consensus_decision(
            calibration, [-0.9, 0.0], [0.9, 0.0]
        )
        self.assertIsNone(side)
        self.assertFalse(diagnostic["applied"])

    def test_sample_soft_delete_and_restore_rebuilds_active_gallery(self):
        color, depth, xyz, _, polygon, arrow = synthetic_scene("front", 0)
        enroll_side(
            self.recipes,
            "测试零件",
            "front",
            color,
            depth,
            xyz,
            polygon,
            arrow,
            "enroll-front-second",
            append=True,
        )
        set_recipe_sample_active(self.recipes, "测试零件", "front", "000", False)
        history = list_recipe_samples(self.recipes, "测试零件")
        first = next(item for item in history if item["side"] == "front" and item["sample_id"] == "000")
        self.assertFalse(first["active"])
        recipe = load_recipe(self.recipes, "测试零件")
        self.assertEqual(len(recipe["sides"]["front"]["samples"]), 1)
        self.assertEqual(recipe["sides"]["front"]["meta"]["sample_count"], 1)

        set_recipe_sample_active(self.recipes, "测试零件", "front", "000", True)
        restored = load_recipe(self.recipes, "测试零件")
        self.assertEqual(len(restored["sides"]["front"]["samples"]), 2)

    def test_deleting_last_side_sample_marks_recipe_incomplete_until_restore(self):
        set_recipe_sample_active(self.recipes, "测试零件", "back", "000", False)
        self.assertFalse(list_recipes(self.recipes)[0]["ready"])
        with self.assertRaisesRegex(ValueError, "尚未完成正反两面"):
            load_recipe(self.recipes, "测试零件")
        set_recipe_sample_active(self.recipes, "测试零件", "back", "000", True)
        self.assertTrue(list_recipes(self.recipes)[0]["ready"])
        load_recipe(self.recipes, "测试零件")

    def test_manual_contour_is_used_as_the_final_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            color, depth, xyz, expected, polygon, arrow = synthetic_scene("front", 0)
            manifest = enroll_side(
                Path(directory) / "recipes",
                "手工轮廓零件",
                "front",
                color,
                depth,
                xyz,
                polygon,
                arrow,
                "manual-contour",
                mask_mode="manual_contour",
            )
            sample = manifest["sides"]["front"]["samples"][0]
            self.assertEqual(sample["segmentation_mode"], "manual_contour")
            self.assertEqual(sample["source_contour_normalized"], polygon)
            self.assertIsNone(sample["rough_polygon_normalized"])
            self.assertAlmostEqual(
                sample["source_area_px"], int(np.count_nonzero(expected)), delta=5
            )

    def test_manual_contour_can_append_to_auto_extracted_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            color, depth, xyz, _, rough, arrow = white_paper_scene("front")
            enroll_side(
                recipes,
                "兼容真实轮廓",
                "front",
                color,
                depth,
                xyz,
                rough,
                arrow,
                "auto-first",
                mask_mode="white_paper_auto",
            )
            color, depth, xyz, _, polygon, arrow = synthetic_scene("front", 0)
            manifest = enroll_side(
                recipes,
                "兼容真实轮廓",
                "front",
                color,
                depth,
                xyz,
                polygon,
                arrow,
                "manual-second",
                append=True,
                mask_mode="manual_contour",
            )
            self.assertEqual(manifest["sides"]["front"]["sample_count"], 2)
            self.assertEqual(
                manifest["sides"]["front"]["samples"][1]["segmentation_mode"],
                "manual_contour",
            )

    def test_front_and_rotation(self):
        color, depth, xyz, mask, _, _ = synthetic_scene("front", 37)
        result = match_instance(color, depth, xyz, mask, self.recipe, min_score=0.35, min_margin=0.01)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(result["side"], "front")
        self.assertLess(angular_error(result["theta_image_deg"], 37), 3.1)
        self.assertTrue(result["sensor_fusion"]["pointcloud_metric_size"])
        self.assertTrue(self.recipe["pointcloud_surface_available"])
        self.assertEqual(self.recipe["pointcloud_surface_weight"], 0.0)
        self.assertFalse(result["sensor_fusion"]["pointcloud_surface"])

    def test_back_and_rotation(self):
        color, depth, xyz, mask, _, _ = synthetic_scene("back", 128)
        result = match_instance(color, depth, xyz, mask, self.recipe, min_score=0.35, min_margin=0.01)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(result["side"], "back")
        self.assertLess(angular_error(result["theta_image_deg"], 128), 3.1)

    def test_shape_similar_side_uses_image_texture_under_brightness_shift(self):
        color, depth, xyz, mask, _, _ = synthetic_scene("front", 37)
        # Simulate a worn/reflective friction face whose absolute brightness is
        # close to the opposite metal face while preserving its local texture.
        shifted = color.astype(np.int16)
        shifted[mask > 0] = np.clip(shifted[mask > 0] + 48, 0, 255)
        result = match_instance(
            shifted.astype(np.uint8),
            depth,
            xyz,
            mask,
            self.recipe,
            min_score=0.35,
            min_margin=0.01,
        )
        self.assertGreater(result["side_shape_similarity"], 0.70)
        self.assertGreater(result["side_appearance_weight"], 0.60)
        self.assertEqual(result["side"], "front", result)
        front_channels = result["scores_by_side"]["front"]["channels"]
        self.assertIn("texture_lbp", front_channels)
        self.assertIn("local_texture", front_channels)
        self.assertGreater(result["side_appearance_score"], 0.40)

    def test_ambiguous_margin_rejects(self):
        color, depth, xyz, mask, _, _ = synthetic_scene("front", 20)
        result = match_instance(color, depth, xyz, mask, self.recipe, min_score=0.0, min_margin=1.0)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["side"], "unknown")
        self.assertIn("front_back_margin_too_small", result["reject_reasons"])

    def test_declared_half_turn_symmetry_normalizes_angle(self):
        self.recipe["manifest"]["symmetry_order"] = 2
        self.recipe["manifest"]["angle_period_deg"] = 180.0
        color, depth, xyz, mask, _, _ = synthetic_scene("front", 128)
        result = match_instance(color, depth, xyz, mask, self.recipe, min_score=0.35, min_margin=0.01)
        self.assertTrue(result["orientation_ambiguous"])
        self.assertGreaterEqual(result["theta_table_deg"], -90.0)
        self.assertLess(result["theta_table_deg"], 90.0)
        self.assertLess(angular_error(result["theta_table_deg"], -52.0, 180.0), 3.1)

    def test_weak_unique_orientation_returns_more_likely_direction_instead_of_rejecting(self):
        color, depth, xyz, mask, _, _ = synthetic_scene("front", 20)
        constant_channels = {
            "total": 0.7,
            "silhouette_iou": 0.7,
            "contour_chamfer": 0.7,
            "discriminative_gradient": 0.7,
            "surface_color": 0.7,
            "relative_depth": 0.7,
            "physical_size": 0.7,
        }
        with patch(
            "core.compare_features", return_value=(0.7, constant_channels)
        ), patch(
            "core._orientation_projection_similarity",
            return_value=(0.5, 0.0, {}),
        ), patch(
            "core._orientation_silhouette_similarity",
            return_value=(0.5, 0.0),
        ), patch(
            "core._orientation_landmark_similarity",
            return_value=(0.5, 0.0),
        ):
            result = match_instance(
                color,
                depth,
                xyz,
                mask,
                self.recipe,
                min_score=0.0,
                min_margin=0.0,
            )
        self.assertTrue(result["accepted"], result)
        self.assertIn(result["side"], ("front", "back"))
        self.assertTrue(result["orientation_ambiguous"])
        self.assertTrue(result["orientation_best_effort"])
        self.assertEqual(result["orientation_resolution"], "best_effort_180")
        self.assertIn("orientation_180_best_effort", result["warning_reasons"])
        self.assertNotIn("orientation_180_margin_too_small", result["reject_reasons"])
        self.assertAlmostEqual(result["orientation_half_turn_margin"], 0.0, places=6)
        self.assertLess(
            angular_error(
                result["theta_recipe_deg"],
                result["orientation_alternative_theta_recipe_deg"],
            ),
            181.0,
        )
        self.assertGreater(
            angular_error(
                result["theta_recipe_deg"],
                result["orientation_alternative_theta_recipe_deg"],
            ),
            179.0,
        )

    def test_recipe_side_swap_changes_business_label(self):
        color, depth, xyz, mask, _, _ = synthetic_scene("front", 20)
        before = match_instance(color, depth, xyz, mask, self.recipe, min_score=0.35, min_margin=0.01)
        self.assertEqual(before["side"], "front")
        swap_recipe_sides(self.recipes, "测试零件")
        swapped = load_recipe(self.recipes, "测试零件")
        after = match_instance(color, depth, xyz, mask, swapped, min_score=0.35, min_margin=0.01)
        self.assertEqual(after["side"], "back")

    def test_angle_contract_is_open_at_minus_180_closed_at_plus_180(self):
        self.assertEqual(wrap_180(-180.0), 180.0)
        self.assertEqual(wrap_180(180.0), 180.0)
        self.assertEqual(wrap_180(540.0), 180.0)

    def test_enrollment_image_pose_is_zero_without_arrow(self):
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            for side in ("front", "back"):
                color, depth, xyz, _, polygon, _ = synthetic_scene(side, 37)
                enroll_side(
                    recipes,
                    "无箭头零位",
                    side,
                    color,
                    depth,
                    xyz,
                    polygon,
                    [],
                    f"zero-{side}",
                )
            recipe = load_recipe(recipes, "无箭头零位")
            same_color, same_depth, same_xyz, same_mask, _, _ = synthetic_scene("front", 37)
            same = match_instance(
                same_color, same_depth, same_xyz, same_mask, recipe, min_score=0.35, min_margin=0.01
            )
            rotated_color, rotated_depth, rotated_xyz, rotated_mask, _, _ = synthetic_scene("front", 74)
            rotated = match_instance(
                rotated_color,
                rotated_depth,
                rotated_xyz,
                rotated_mask,
                recipe,
                min_score=0.35,
                min_margin=0.01,
            )
            self.assertLess(angular_error(same["theta_recipe_deg"], 0.0), 3.1)
            self.assertLess(angular_error(rotated["theta_recipe_deg"], 37.0), 3.1)

    def test_recipe_rejects_mixed_zero_reference_modes(self):
        color, depth, xyz, _, polygon, arrow = synthetic_scene("front", 0)
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            enroll_side(recipes, "零位模式", "front", color, depth, xyz, polygon, [], "first")
            with self.assertRaisesRegex(ValueError, "不能混用零位方式"):
                enroll_side(
                    recipes,
                    "零位模式",
                    "back",
                    color,
                    depth,
                    xyz,
                    polygon,
                    arrow,
                    "second",
                )

    def test_white_paper_loose_polygon_recovers_true_mask(self):
        color, depth, _, expected, rough, _ = white_paper_scene("front")
        actual, diagnostic = extract_white_paper_part_mask(color, depth, rough)
        intersection = np.count_nonzero((actual > 0) & (expected > 0))
        union = np.count_nonzero((actual > 0) | (expected > 0))
        self.assertGreater(intersection / union, 0.97)
        self.assertEqual(diagnostic["segmentation_mode"], "white_paper_rgbd_auto")
        self.assertLess(diagnostic["boundary_contact_ratio"], 0.01)

    def test_rgbd_auto_accepts_dark_textured_background(self):
        color, depth, _, expected, rough, _ = white_paper_scene("front")
        yy, xx = np.indices((HEIGHT, WIDTH))
        texture = np.empty_like(color)
        texture[:, :, 0] = 24 + (xx % 31)
        texture[:, :, 1] = 38 + (yy % 47)
        texture[:, :, 2] = 55 + ((xx + yy) % 53)
        color[expected == 0] = texture[expected == 0]
        background = np.full_like(depth, 820)

        for reference, expected_mode in (
            (background, "rgbd_background_auto"),
            (None, "rgbd_local_surface_auto"),
        ):
            with self.subTest(background=expected_mode):
                actual, diagnostic = extract_rgbd_part_mask(
                    color,
                    depth,
                    rough,
                    background_depth=reference,
                    min_height_mm=4.0,
                    max_height_mm=100.0,
                )
                intersection = np.count_nonzero((actual > 0) & (expected > 0))
                union = np.count_nonzero((actual > 0) | (expected > 0))
                self.assertGreater(intersection / union, 0.97)
                self.assertEqual(diagnostic["segmentation_mode"], expected_mode)
                self.assertLess(diagnostic["boundary_contact_ratio"], 0.01)

    def test_rgbd_auto_enrollment_does_not_require_white_background(self):
        with tempfile.TemporaryDirectory() as directory:
            color, depth, xyz, expected, rough, arrow = white_paper_scene("front")
            color[expected == 0] = (28, 64, 91)
            background = np.full_like(depth, 820)
            manifest = enroll_side(
                Path(directory) / "recipes",
                "任意背景零件",
                "front",
                color,
                depth,
                xyz,
                rough,
                arrow,
                "dark-background",
                mask_mode="rgbd_auto",
                background_depth=background,
                min_height_mm=4.0,
                max_height_mm=100.0,
            )
            sample = manifest["sides"]["front"]["samples"][0]
            self.assertEqual(sample["segmentation_mode"], "rgbd_background_auto")
            self.assertAlmostEqual(
                sample["source_area_px"], int(np.count_nonzero(expected)), delta=60
            )

    def test_white_paper_depth_recovers_nearly_white_part(self):
        color, depth, _, expected, rough, _ = white_paper_scene("front")
        color[expected > 0] = (239, 239, 239)
        actual, diagnostic = extract_white_paper_part_mask(color, depth, rough)
        intersection = np.count_nonzero((actual > 0) & (expected > 0))
        union = np.count_nonzero((actual > 0) | (expected > 0))
        self.assertGreater(intersection / union, 0.96)
        self.assertGreater(diagnostic["depth_foreground_ratio"], 0.95)

    def test_white_paper_result_is_stable_for_different_loose_boxes(self):
        color, depth, _, _, rough, _ = white_paper_scene("back")
        first, _ = extract_white_paper_part_mask(color, depth, rough)
        second_rough = np.asarray(rough, np.float64)
        second_rough += np.array([[-0.025, -0.015], [0.020, -0.010], [0.025, 0.020], [-0.015, 0.025]])
        second, _ = extract_white_paper_part_mask(color, depth, second_rough.tolist())
        intersection = np.count_nonzero((first > 0) & (second > 0))
        union = np.count_nonzero((first > 0) | (second > 0))
        self.assertGreater(intersection / union, 0.98)

    def test_white_paper_auto_enrollment_uses_texture_not_rough_box(self):
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            masks = {}
            for side in ("front", "back"):
                color, depth, xyz, mask, rough, arrow = white_paper_scene(side)
                manifest = enroll_side(
                    recipes,
                    "白纸粗框零件",
                    side,
                    color,
                    depth,
                    xyz,
                    rough,
                    arrow,
                    f"white-{side}",
                    mask_mode="white_paper_auto",
                )
                masks[side] = (color, depth, xyz, mask)
                sample = manifest["sides"][side]["samples"][-1]
                self.assertEqual(sample["segmentation_mode"], "white_paper_rgbd_auto")
                self.assertLess(sample["segmentation_diagnostic"]["foreground_ratio"], 0.8)
            recipe = load_recipe(recipes, "白纸粗框零件")
            for expected_side in ("front", "back"):
                result = match_instance(*masks[expected_side], recipe, min_score=0.40, min_margin=0.01)
                self.assertEqual(result["best_side"], expected_side, result)

    def test_white_paper_samples_cannot_append_to_legacy_manual_side(self):
        color, depth, xyz, _, rough, arrow = white_paper_scene("front")
        with tempfile.TemporaryDirectory() as directory:
            recipes = Path(directory) / "recipes"
            enroll_side(
                recipes,
                "禁止混合掩码",
                "front",
                color,
                depth,
                xyz,
                rough,
                arrow,
                "legacy-manual",
                mask_mode="manual_polygon",
            )
            with self.assertRaisesRegex(ValueError, "不能把历史 manual_polygon 粗框样本"):
                enroll_side(
                    recipes,
                    "禁止混合掩码",
                    "front",
                    color,
                    depth,
                    xyz,
                    rough,
                    arrow,
                    "white-auto",
                    append=True,
                    mask_mode="white_paper_auto",
                )
            manifest = enroll_side(
                recipes,
                "禁止混合掩码",
                "front",
                color,
                depth,
                xyz,
                rough,
                arrow,
                "white-auto",
                append=False,
                mask_mode="white_paper_auto",
            )
            sample = manifest["sides"]["front"]["samples"][0]
            self.assertEqual(sample["segmentation_mode"], "white_paper_rgbd_auto")

    def test_white_paper_mode_rejects_dark_background(self):
        color, depth, _, _, polygon, _ = synthetic_scene("front", 0)
        with self.assertRaisesRegex(ValueError, "白纸"):
            extract_white_paper_part_mask(color, depth, polygon)

    def test_reliable_batch_surface_modes_rescue_ambiguous_items(self):
        for side, luminance in (("front", 140.0), ("back", 190.0)):
            features = self.recipe["sides"][side]["features"]
            features["lab_l"][features["mask"] > 0] = luminance

        def item(luminance, front_score, back_score, accepted, best_side):
            margin = abs(front_score - back_score)
            return {
                "surface_lab_median": {"l": luminance, "a": 128.0, "b": 128.0},
                "accepted": accepted,
                "side": best_side if accepted else "unknown",
                "best_side": best_side,
                "score": max(front_score, back_score),
                "side_margin": margin,
                "confidence": 0.5,
                "theta_image_deg": 0.0,
                "theta_table_deg": 0.0,
                "reject_reasons": [] if accepted else ["front_back_margin_too_small"],
                "scores_by_side": {
                    "front": {"score": front_score, "angle_image_deg": 10.0, "orientation_half_turn_margin": 0.08},
                    "back": {"score": back_score, "angle_image_deg": 190.0, "orientation_half_turn_margin": 0.08},
                },
            }

        detections = [
            item(140, 0.72, 0.50, True, "front"),
            item(145, 0.68, 0.51, True, "front"),
            item(150, 0.59, 0.60, False, "back"),
            item(190, 0.50, 0.69, True, "back"),
            item(195, 0.49, 0.70, True, "back"),
            item(200, 0.43, 0.50, False, "back"),
        ]
        diagnostic = _batch_calibrate_surface_l(
            detections,
            self.recipe,
            min_score=0.55,
            min_margin=0.025,
            table_zero_image_deg=0.0,
        )
        self.assertTrue(diagnostic["applied"], diagnostic)
        self.assertTrue(detections[2]["accepted"], detections[2])
        self.assertEqual(detections[2]["side"], "front")
        self.assertTrue(detections[5]["accepted"], detections[5])
        self.assertEqual(detections[5]["side"], "back")

    def test_batch_surface_calibration_does_not_split_one_sided_anchors(self):
        for side, luminance in (("front", 140.0), ("back", 190.0)):
            features = self.recipe["sides"][side]["features"]
            features["lab_l"][features["mask"] > 0] = luminance
        detections = []
        for luminance in (135.0, 140.0, 145.0, 185.0, 190.0, 195.0):
            detections.append(
                {
                    "surface_lab_median": {"l": luminance},
                    "accepted": True,
                    "best_side": "front",
                    "reject_reasons": [],
                    "scores_by_side": {
                        "front": {"score": 0.70, "angle_image_deg": 0.0},
                        "back": {"score": 0.50, "angle_image_deg": 180.0},
                    },
                }
            )
        diagnostic = _batch_calibrate_surface_l(
            detections,
            self.recipe,
            min_score=0.55,
            min_margin=0.025,
            table_zero_image_deg=0.0,
        )
        self.assertFalse(diagnostic["applied"], diagnostic)
        self.assertEqual(diagnostic["reason"], "missing_accepted_anchor_for_both_sides")


class PresentationOrderingTests(unittest.TestCase):
    def test_z_layers_restart_from_each_remaining_minimum_then_sort_by_match(self):
        z_values = [1, 2, 3, 5, 16, 18, 20, 32, 32, 33]
        scores = [.50, .80, .60, .70, .55, .95, .65, .40, .90, .75]
        detections = [
            {
                "score": score,
                "position_camera_mm": {"x": 0, "y": 0, "z": z},
            }
            for z, score in zip(z_values, scores)
        ]
        ordered = sort_detections_by_z_layers(detections)
        self.assertEqual(
            [
                [
                    item["position_camera_mm"]["z"]
                    for item in ordered
                    if item["z_layer"] == layer
                ]
                for layer in (1, 2, 3)
            ],
            [[2, 5, 3, 1], [18, 20, 16], [32, 33, 32]],
        )
        self.assertEqual(
            [item["z_layer"] for item in ordered],
            [1] * 4 + [2] * 3 + [3] * 3,
        )
        self.assertEqual([item["sort_rank"] for item in ordered], list(range(1, 11)))

    def test_result_numbers_follow_match_score_not_z_rank(self):
        detections = [
            {"score": .55},
            {"score": .95},
            {"score": .65},
            {"score": .40},
        ]
        numbered = assign_display_numbers_by_match(detections)
        self.assertEqual(
            [item["display_number"] for item in numbered],
            [3, 1, 2, 4],
        )

    def test_presentation_metadata_keeps_missing_z_after_all_valid_layers(self):
        result = {
            "detections": [
                {"score": .5, "position_camera_mm": None},
                {"score": .4, "position_camera_mm": {"x": 1, "y": 2, "z": 100}},
                {"score": .9, "position_camera_mm": None},
            ]
        }
        apply_detection_presentation_order(result)
        self.assertEqual(result["z_layer_tolerance_mm"], 8.0)
        self.assertEqual(result["z_layer_count"], 1)
        self.assertEqual([item["z_layer"] for item in result["detections"]], [1, None, None])
        self.assertEqual([item["score"] for item in result["detections"]], [.4, .9, .5])

    def test_result_limit_keeps_strongest_matches_then_rebuilds_counts_and_layers(self):
        result = {
            "detections": [
                {"score": .55, "accepted": True, "position_camera_mm": {"z": 90}},
                {"score": .95, "accepted": False, "position_camera_mm": {"z": 130}},
                {"score": .85, "accepted": True, "position_camera_mm": {"z": 100}},
            ]
        }
        limit_detection_results(result, 2)
        self.assertEqual(result["detections_before_limit"], 3)
        self.assertEqual(result["results_truncated"], 1)
        self.assertEqual(result["max_results"], 2)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["accepted_count"], 1)
        self.assertEqual(result["rejected_count"], 1)
        self.assertEqual([item["score"] for item in result["detections"]], [.85, .95])
        self.assertEqual([item["display_number"] for item in result["detections"]], [2, 1])


class AnnotationTests(unittest.TestCase):
    def test_annotation_contains_only_number_and_uses_side_colors(self):
        image = np.zeros((160, 240, 3), np.uint8)
        detections = []
        for index, (side, accepted, x) in enumerate(
            (("front", True, 10), ("back", True, 90), ("unknown", False, 170)), 1
        ):
            detections.append(
                {
                    "index": index,
                    "display_number": 4 - index,
                    "side": side,
                    "accepted": accepted,
                    "contour": [[x, 30], [x + 50, 30], [x + 50, 120], [x, 120]],
                }
            )
        original_polylines = cv2.polylines
        original_put_text = cv2.putText
        with (
            patch("core.cv2.polylines", wraps=original_polylines) as polylines,
            patch("core.cv2.putText", wraps=original_put_text) as put_text,
            patch("core.cv2.arrowedLine") as arrowed_line,
        ):
            output = annotate(image, {"detections": detections})
        self.assertEqual(output.shape, image.shape)
        arrowed_line.assert_not_called()
        self.assertEqual([call.args[1] for call in put_text.call_args_list], ["3", "2", "1"])
        colors = [call.args[3] for call in polylines.call_args_list]
        self.assertEqual(len(set(colors)), 3)


class SegmentationTests(unittest.TestCase):
    def test_random_scattered_top_stacks_do_not_gain_an_area_count_instance(self):
        background = np.full((HEIGHT, WIDTH), 830, np.uint16)
        depth = background.copy()
        color = np.full((HEIGHT, WIDTH, 3), (30, 65, 130), np.uint8)
        foreground = np.zeros((HEIGHT, WIDTH), np.uint8)
        placements = [
            ((155, 125), 25.0),
            ((340, 105), -38.0),
            ((485, 210), 72.0),
            ((285, 275), 5.0),
            ((135, 370), -62.0),
            ((440, 390), 31.0),
        ]
        for index, (center, angle) in enumerate(placements):
            part = np.zeros_like(foreground)
            cv2.ellipse(part, center, (35, 70), angle, 0, 360, 255, -1)
            foreground |= part
            depth[part > 0] = 770 + index % 2 * 2
            color[part > 0] = (155 + index * 3,) * 3
        # Narrow lower-layer/registration bridges make one connected mass and
        # inflate its total area, but do not create another top part.
        for first, second in zip(placements[:-1], placements[1:]):
            cv2.line(foreground, first[0], second[0], 255, 3)
        depth[foreground > 0] = np.minimum(depth[foreground > 0], 775)
        color[foreground > 0] = np.maximum(color[foreground > 0], 145)
        recipe_shape = np.zeros((256, 256), np.uint8)
        cv2.ellipse(recipe_shape, (128, 128), (35, 70), 0, 0, 360, 255, -1)
        expected_area = float(np.pi * 35 * 70)
        lab = cv2.cvtColor(
            np.uint8([[[160, 165, 170]]]), cv2.COLOR_BGR2LAB
        )[0, 0]

        masks, diagnostic = segment_instances(
            color,
            depth,
            np.full((HEIGHT, WIDTH), 255, np.uint8),
            background_depth=background,
            min_height_mm=5.0,
            max_height_mm=100.0,
            expected_area_px=expected_area,
            expected_pca_ratio=4.0,
            expected_lab_ab=[tuple(float(value) for value in lab)],
            appearance_dense_fill=True,
            top_surface_only=True,
            expected_area_depth_samples=[(expected_area, 770.0)],
            expected_shape_mask=recipe_shape,
            expected_pca_offsets_deg=[0.0],
        )

        self.assertEqual(len(masks), len(placements), diagnostic)
        self.assertEqual(
            diagnostic["proposal_method"], "layout_free_outline_fusion"
        )

    def test_complete_outline_fit_is_layout_free_and_preserves_projection_overlap(self):
        template = np.zeros((256, 256), np.uint8)
        polygon = np.array(
            [[70, 34], [186, 34], [202, 64], [195, 205], [168, 224], [73, 216], [56, 183], [60, 63]],
            np.int32,
        )
        cv2.fillPoly(template, [polygon], 255)
        template_area = float(np.count_nonzero(template))
        color = np.full((HEIGHT, WIDTH, 3), 25, np.uint8)
        depth = np.full((HEIGHT, WIDTH), 820, np.uint16)

        def placed(center, angle):
            matrix = cv2.getRotationMatrix2D((128.0, 128.0), angle, 1.0)
            matrix[:, 2] += np.asarray(center, np.float64) - 128.0
            return cv2.warpAffine(
                template,
                matrix,
                (WIDTH, HEIGHT),
                flags=cv2.INTER_NEAREST,
            )

        # Deliberately neither a row nor a grid.  The final two physical
        # outlines overlap in the camera projection, which is legal for two
        # adjacent stacks and must not clip either outline into a sliver.
        ground_truth = [
            placed((155, 135), 23.0),
            placed((435, 165), -31.0),
            placed((275, 315), 72.0),
            placed((275, 395), 72.0),
        ]
        for index, mask in enumerate(ground_truth):
            color[mask > 0] = (145 + 7 * index,) * 3
            depth[mask > 0] = 770

        cores = []
        for index, mask in enumerate(ground_truth):
            core = cv2.erode(mask, np.ones((7, 7), np.uint8))
            ys, xs = np.nonzero(core)
            if index == 2:
                core[: int(np.percentile(ys, 35)), :] = 0
            elif index == 3:
                core[int(np.percentile(ys, 65)) :, :] = 0
            cores.append(core)

        fitted, diagnostics = _fit_taught_outlines_to_source_edges(
            cores,
            color,
            depth,
            [template],
            (1, 1, 1, 1),
            [(template_area, 770.0)],
            preserve_overlaps=True,
            anchor_each_mask=True,
        )

        self.assertEqual(len(fitted), 4)
        self.assertEqual(len(diagnostics), 4, [np.count_nonzero(mask) for mask in cores])
        self.assertTrue(all(item["applied"] for item in diagnostics), diagnostics)
        for index, (actual, expected) in enumerate(zip(fitted, ground_truth)):
            intersection = np.count_nonzero((actual > 0) & (expected > 0))
            union = np.count_nonzero((actual > 0) | (expected > 0))
            self.assertGreater(
                intersection / max(union, 1),
                0.64,
                (index, diagnostics[index]),
            )
        self.assertGreater(np.count_nonzero((fitted[2] > 0) & (fitted[3] > 0)), 500)
        self.assertTrue(
            all(item["complete_outline_preserved"] for item in diagnostics),
            diagnostics,
        )

    def test_layout_boundary_evidence_prefers_real_three_by_five_edges(self):
        foreground = np.zeros((HEIGHT, WIDTH), np.uint8)
        color = np.full((HEIGHT, WIDTH, 3), (35, 80, 145), np.uint8)
        depth = np.full((HEIGHT, WIDTH), 850, np.uint16)
        cv2.rectangle(foreground, (60, 80), (580, 400), 255, -1)
        # A deterministic connected mass with real material/depth transitions
        # at the 3+5 dividers. Wrong 2+6 cuts pass through uniform cells.
        palettes = [(130, 135, 140), (175, 180, 185)]
        for row_y0, row_y1, count in ((80, 240, 3), (240, 401, 5)):
            for column in range(count):
                x0 = 60 + round(520 * column / count)
                x1 = 60 + round(520 * (column + 1) / count)
                color[row_y0:row_y1, x0:x1] = palettes[column % 2]
                depth[row_y0:row_y1, x0:x1] = 772 + 7 * (column % 2)

        def grid_masks(layout):
            output = []
            for row, count in enumerate(layout):
                y0, y1 = ((80, 240) if row == 0 else (240, 401))
                for column in range(count):
                    x0 = 60 + round(520 * column / count)
                    x1 = 60 + round(520 * (column + 1) / count)
                    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
                    mask[y0:y1, x0:x1] = 255
                    output.append(mask)
            return output

        correct = grid_masks((3, 5))
        wrong = grid_masks((2, 6))
        correct_evidence = _layout_boundary_evidence(correct, color, depth)
        wrong_evidence = _layout_boundary_evidence(wrong, color, depth)

        self.assertGreater(correct_evidence, wrong_evidence + 0.05)

    def test_physical_size_axis_fallback_requires_metric_area_agreement(self):
        bounds = {
            "major_min": 110.0,
            "major_max": 178.0,
            "minor_min": 51.0,
            "minor_max": 84.0,
        }
        samples = [(5143.0, 770.0), (5200.0, 772.0)]
        recovered = _assess_physical_size(
            (136.0, 122.0),
            bounds,
            mask_area_px=5150,
            current_depth_mm=770.0,
            expected_area_depth_samples=samples,
            depth_valid_ratio=0.97,
            allow_area_fallback=True,
        )
        historical_outlier = _assess_physical_size(
            (89.0, 79.0),
            bounds,
            mask_area_px=6557,
            current_depth_mm=650.0,
            expected_area_depth_samples=[(7700.0, 775.0)],
            depth_valid_ratio=0.98,
            allow_area_fallback=True,
        )
        disabled = _assess_physical_size(
            (136.0, 122.0),
            bounds,
            mask_area_px=5150,
            current_depth_mm=770.0,
            expected_area_depth_samples=samples,
            depth_valid_ratio=0.97,
            allow_area_fallback=False,
        )

        self.assertTrue(recovered["area_fallback_applied"])
        self.assertTrue(recovered["passed"])
        self.assertFalse(historical_outlier["area_fallback_applied"])
        self.assertFalse(historical_outlier["passed"])
        self.assertFalse(disabled["area_fallback_applied"])
        self.assertFalse(disabled["passed"])

    def test_partial_major_axis_can_use_taught_shape_without_area(self):
        bounds = {
            "major_min": 90.0,
            "major_max": 145.0,
            "minor_min": 36.0,
            "minor_max": 66.0,
        }
        partial = _assess_physical_size(
            (80.0, 48.0),
            bounds,
            mask_area_px=1,
            current_depth_mm=None,
            expected_area_depth_samples=[],
            depth_valid_ratio=0.98,
            allow_area_fallback=False,
            shape_consistent=True,
            allow_shape_fallback=True,
        )
        composite = _assess_physical_size(
            (175.0, 48.0),
            bounds,
            mask_area_px=1,
            current_depth_mm=None,
            expected_area_depth_samples=[],
            depth_valid_ratio=0.98,
            allow_area_fallback=False,
            shape_consistent=True,
            allow_shape_fallback=True,
        )
        self.assertTrue(partial["shape_fallback_applied"])
        self.assertTrue(partial["passed"])
        self.assertFalse(composite["shape_fallback_applied"])
        self.assertFalse(composite["passed"])

    def test_dense_axis_consensus_ignores_tray_and_cross_row_outliers(self):
        angle, inlier_count = _robust_axial_angle(
            [
                (81.5, 3.28),
                (103.8, 1.76),
                (104.3, 3.01),
                (84.0, 1.34),
                (78.1, 1.83),
                (88.1, 3.80),
                (95.7, 1.48),
                # Malformed connected regions from the tray and two rows.
                (157.1, 3.69),
                (182.7, 3.61),
                (196.8, 1.23),
            ]
        )
        self.assertLess(abs(angle - 90.0), 2.0)
        self.assertEqual(inlier_count, 7)

    def test_split_part_is_merged_without_merging_side_by_side_part(self):
        color = np.full((HEIGHT, WIDTH, 3), 30, np.uint8)
        depth = np.full((HEIGHT, WIDTH), 820, np.uint16)
        first = np.zeros((HEIGHT, WIDTH), np.uint8)
        second = np.zeros_like(first)
        neighbour = np.zeros_like(first)
        cv2.ellipse(first, (240, 240), (34, 86), 0, 0, 360, 255, -1)
        first[240:, :] = 0
        cv2.ellipse(second, (240, 240), (34, 86), 0, 0, 360, 255, -1)
        second[:242, :] = 0
        cv2.ellipse(neighbour, (318, 240), (34, 86), 0, 0, 360, 255, -1)
        for mask in (first, second, neighbour):
            color[mask > 0] = (170, 175, 180)
            depth[mask > 0] = 775

        masks, merges = _merge_fragmented_instances(
            [first, second, neighbour],
            color,
            depth,
            expected_area_px=float(np.count_nonzero(first) + np.count_nonzero(second)),
            expected_pca_ratio=6.0,
        )

        self.assertEqual(len(masks), 2)
        self.assertEqual(len(merges), 1)
        self.assertEqual(merges[0]["source_indices"], [0, 1])
        centers = []
        for mask in masks:
            moments = cv2.moments(mask)
            centers.append((moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]))
        self.assertLess(min(math.dist((240, 240), center) for center in centers), 3.0)
        self.assertLess(min(math.dist((318, 240), center) for center in centers), 3.0)

    def test_recorded_background_separates_two_parts(self):
        background = np.full((HEIGHT, WIDTH), 820, np.uint16)
        depth = background.copy()
        color = np.full((HEIGHT, WIDTH, 3), 30, np.uint8)
        cv2.ellipse(depth, (210, 240), (55, 85), 0, 0, 360, 775, -1)
        cv2.ellipse(depth, (420, 240), (55, 85), 0, 0, 360, 775, -1)
        cv2.ellipse(color, (210, 240), (55, 85), 0, 0, 360, (150, 150, 150), -1)
        cv2.ellipse(color, (420, 240), (55, 85), 0, 0, 360, (150, 150, 150), -1)
        roi = np.full((HEIGHT, WIDTH), 255, np.uint8)
        masks, info = segment_instances(color, depth, roi, background_depth=background, expected_area_px=14500)
        self.assertEqual(info["segmentation_mode"], "recorded_background")
        self.assertEqual(len(masks), 2)

    def test_appearance_dense_fill_is_explicitly_version_gated(self):
        background = np.full((HEIGHT, WIDTH), 820, np.uint16)
        depth = background.copy()
        color = np.full((HEIGHT, WIDTH, 3), (25, 65, 135), np.uint8)
        part = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.ellipse(part, (320, 240), (105, 62), 0, 0, 360, 255, -1)
        color[part > 0] = (165, 170, 175)
        depth[part > 0] = 775
        # Reproduce an RGB-visible metallic strip whose depth falls back to the
        # empty-bin value.  The legacy profile must remain unchanged, while the
        # new profile may recover it from enrolled Lab appearance.
        depth[215:266, 302:339] = 820
        roi = np.full((HEIGHT, WIDTH), 255, np.uint8)
        lab = cv2.cvtColor(np.uint8([[[165, 170, 175]]]), cv2.COLOR_BGR2LAB)[0, 0]
        expected_lab = [(float(lab[0]), float(lab[1]), float(lab[2]))]

        _, legacy = segment_instances(
            color,
            depth,
            roi,
            background_depth=background,
            expected_area_px=8000,
            expected_lab_ab=expected_lab,
        )
        _, current = segment_instances(
            color,
            depth,
            roi,
            background_depth=background,
            expected_area_px=8000,
            expected_lab_ab=expected_lab,
            appearance_dense_fill=True,
        )

        self.assertEqual(legacy["appearance_fill_pixels"], 0)
        self.assertIsNone(legacy["appearance_fill_kernel_px"])
        self.assertGreater(current["appearance_fill_pixels"], 500)
        self.assertIsNotNone(current["appearance_fill_kernel_px"])

    def test_boundary_drift_filter_is_evidence_gated(self):
        background = np.full((HEIGHT, WIDTH), 820, np.uint16)
        depth = background.copy()
        color = np.full((HEIGHT, WIDTH, 3), (25, 65, 135), np.uint8)
        roi = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.rectangle(roi, (80, 40), (560, 440), 255, -1)
        part_color = (175, 175, 175)
        for center in ((240, 230), (400, 230)):
            cv2.ellipse(depth, center, (34, 58), 0, 0, 360, 775, -1)
            cv2.ellipse(color, center, (34, 58), 0, 0, 360, part_color, -1)
        # Simulate a displaced dark bin wall.  Its neutral chroma passes the
        # legacy a/b gate, but its full Lab appearance and boundary location
        # identify it as coherent scene drift rather than a taught part.
        cv2.rectangle(depth, (160, 48), (480, 62), 775, -1)
        cv2.rectangle(color, (160, 48), (480, 62), (75, 75, 75), -1)
        lab = cv2.cvtColor(np.uint8([[part_color]]), cv2.COLOR_BGR2LAB)[0, 0]
        expected_lab = [(float(lab[0]), float(lab[1]), float(lab[2]))]

        _, disabled = segment_instances(
            color,
            depth,
            roi,
            background_depth=background,
            expected_area_px=4000,
            expected_pca_ratio=4.0,
            expected_lab_ab=expected_lab,
        )
        _, enabled = segment_instances(
            color,
            depth,
            roi,
            background_depth=background,
            expected_area_px=4000,
            expected_pca_ratio=4.0,
            expected_lab_ab=expected_lab,
            suppress_boundary_drift=True,
            boundary_drift_lab_tolerance=72.0,
        )

        self.assertFalse(disabled["boundary_drift_filter_enabled"])
        self.assertTrue(enabled["boundary_drift_filter_enabled"])
        self.assertTrue(enabled["boundary_drift_filter_applied"])
        self.assertGreater(enabled["boundary_drift_removed_pixels"], 4000)
        self.assertLess(enabled["foreground_pixels"], disabled["foreground_pixels"] - 4000)

        # A small outlier near the ROI is ordinary noise.  It must not activate
        # the filter or alter the original foreground path.
        quiet_depth = background.copy()
        quiet_color = color.copy()
        quiet_color[48:63, 160:481] = (25, 65, 135)
        for center in ((240, 230), (400, 230)):
            cv2.ellipse(quiet_depth, center, (34, 58), 0, 0, 360, 775, -1)
        cv2.rectangle(quiet_depth, (160, 48), (175, 58), 775, -1)
        cv2.rectangle(quiet_color, (160, 48), (175, 58), (75, 75, 75), -1)
        _, quiet = segment_instances(
            quiet_color,
            quiet_depth,
            roi,
            background_depth=background,
            expected_area_px=4000,
            expected_pca_ratio=4.0,
            expected_lab_ab=expected_lab,
            suppress_boundary_drift=True,
            boundary_drift_lab_tolerance=72.0,
        )
        self.assertFalse(quiet["boundary_drift_filter_applied"])
        self.assertEqual(quiet["boundary_drift_removed_pixels"], 0)

    def test_top_stack_refinement_recovers_depth_hole_and_removes_lower_rim(self):
        top = np.zeros((HEIGHT, WIDTH), np.uint8)
        lower_rim = np.zeros_like(top)
        cv2.ellipse(top, (320, 240), (80, 55), 0, 0, 360, 255, -1)
        cv2.ellipse(lower_rim, (320, 247), (87, 62), 0, 0, 360, 255, -1)
        depth = np.full((HEIGHT, WIDTH), 820, np.uint16)
        depth[lower_rim > 0] = 795
        depth[top > 0] = 775
        depth[220:243, 245:396] = 0
        original = np.uint8(((lower_rim > 0) | (top > 0)) & (depth > 0)) * 255
        roi = np.full((HEIGHT, WIDTH), 255, np.uint8)

        refined, diagnostics = _refine_top_stack_masks(
            [original],
            depth,
            roi,
            top > 0,
            [(float(np.count_nonzero(top)), 775.0)],
        )

        self.assertTrue(diagnostics[0]["applied"])
        self.assertGreater(diagnostics[0]["recovered_invalid_depth_px"], 1000)
        self.assertGreater(diagnostics[0]["deeper_layer_pixels_removed"], 300)
        overlap = np.count_nonzero((refined[0] > 0) & (top > 0))
        union = np.count_nonzero((refined[0] > 0) | (top > 0))
        self.assertGreater(overlap / union, 0.88)

    def test_initialized_stack_grid_preserves_two_by_three_layout(self):
        foreground = np.zeros((HEIGHT, WIDTH), np.uint8)
        for center in ((250, 175), (390, 175)):
            cv2.ellipse(foreground, center, (72, 58), 0, 0, 360, 255, -1)
        for center in ((210, 310), (320, 310), (430, 310)):
            cv2.ellipse(foreground, center, (58, 73), 0, 0, 360, 255, -1)
        # Reproduce depth/appearance bridges where adjacent pile silhouettes
        # become one connected foreground mass.
        cv2.rectangle(foreground, (245, 225), (395, 260), 255, -1)
        cv2.rectangle(foreground, (260, 292), (380, 328), 255, -1)

        masks = _initialized_stack_grid_masks(foreground, (2, 3))

        self.assertEqual(len(masks), 5)
        centers = []
        ownership = np.zeros_like(foreground, np.uint8)
        for mask in masks:
            moments = cv2.moments(mask)
            centers.append(
                (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
            )
            self.assertEqual(np.count_nonzero((ownership > 0) & (mask > 0)), 0)
            ownership[mask > 0] = 1
        upper = sorted(x for x, y in centers if y < 245)
        lower = sorted(x for x, y in centers if y >= 245)
        self.assertEqual(len(upper), 2)
        self.assertEqual(len(lower), 3)
        self.assertGreater(min(np.diff(upper)), 70)
        self.assertGreater(min(np.diff(lower)), 60)

    def test_dense_connected_five_parts_are_not_dropped(self):
        background = np.full((HEIGHT, WIDTH), 850, np.uint16)
        depth = background.copy()
        color = np.full((HEIGHT, WIDTH, 3), (150, 70, 25), np.uint8)
        centers = [(230, 165), (350, 165), (190, 300), (310, 300), (430, 300)]
        for center in centers:
            cv2.ellipse(depth, center, (48, 34), 0, 0, 360, 780, -1)
            cv2.ellipse(color, center, (48, 34), 0, 0, 360, (155, 160, 165), -1)
        # Thin depth bridges reproduce the dense-bin failure mode where all
        # objects become one connected foreground component.
        for first, second in zip(centers, centers[1:]):
            cv2.line(depth, first, second, 780, 5)
        roi = np.full((HEIGHT, WIDTH), 255, np.uint8)
        masks, _ = segment_instances(
            color,
            depth,
            roi,
            background_depth=background,
            expected_area_px=5000,
        )
        self.assertEqual(len(masks), 5)
        found = []
        for mask in masks:
            moments = cv2.moments(mask)
            found.append((moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]))
        for expected in centers:
            self.assertLess(min(math.dist(expected, actual) for actual in found), 25)


if __name__ == "__main__":
    unittest.main()
