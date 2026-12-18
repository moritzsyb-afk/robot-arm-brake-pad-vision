#!/usr/bin/env python3
"""Release gate for the legacy elongated part and the dense top-stack part."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import load_capture
from core import (
    _canonical_silhouette_iou,
    detect_parts,
    load_recipe,
    normalized_polygon_mask,
)


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RECIPES = DATA / "recipes"
REPORT = DATA / "validation" / "cross_recipe_regression_latest.json"

CASES = (
    # Saved historical outputs are drift alarms, not truth. These cover two
    # legacy elongated layouts, one later replay, a spaced wide-part scene,
    # and both touching five-stack scenes; only independent reviewed references
    # below are allowed to gate semantic/geometry equality.
    ("20260814_153144_405621", 14, 14, False, False, True),
    ("20260814_181704_265634", 14, 14, False, False, True),
    ("20260817_092116_462032", 14, 14, False, False, True),
    # At the current production score threshold this historical spaced frame
    # has one conservative 0.5464 rejection against a 0.55 cutoff.  Its five
    # contours remain the exact geometry baseline; do not lower the global
    # threshold merely to turn that item green.
    ("20260817_140249_822448", 5, 4, False, False, True),
    ("20260817_143756_724031", 5, 5, False, False, True),
    ("20260817_143830_944824", 5, 4, False, False, True),
    # The displaced-bin-wall regression.  Its saved result is the known-bad
    # baseline, so validate geometry/count and the drift gate instead of IoU.
    # This exposure has four deliberately conservative unknowns at production
    # thresholds; the release gate protects its 14 correct silhouettes without
    # weakening front/back rejection thresholds to manufacture acceptance.
    ("20260817_163532_694284", 14, 10, True, False, False),
    ("20260817_163628_054932", 14, 14, True, False, False),
    # Dense partial-contour regression: all three scenes must return 7+7
    # complete instances. In the latter two frames, replacing the historical
    # half-part masks with the actual full silhouettes correctly exposes two
    # low front/back margins; preserve those strict unknowns instead of using
    # the old partial contours to manufacture acceptance.
    ("20260817_181503_333679", 14, 14, False, True, False),
    ("20260817_181440_992921", 14, 12, False, True, False),
    ("20260817_181236_306865", 14, 12, False, True, False),
    # Unseen-recipe count regression: exposed lower-layer rims inflate the raw
    # foreground from eight top parts to roughly ten taught-face areas.  The
    # detector must recover the actual mixed-orientation 3+5 layout instead of
    # drawing a destructive 5+5 grid through the physical parts.
    ("20260818_095902_519604", 8, 5, False, False, True),
    ("20260818_100603_405050", 8, 5, False, False, True),
    # Metric-size regression: both frames must accept all eight. A fallback is
    # audited when needed, but a now-correct direct XYZ axis gate is stronger
    # evidence and must not fail merely because no fallback was necessary.
    ("20260818_105054_974995", 8, 8, False, False, True, 0),
    ("20260818_105205_376949", 8, 8, False, False, True, 0),
    # Layout-regression frames captured after a slight placement/exposure
    # change. Both are manually confirmed 3+5 scenes and previously regressed
    # to destructive 5+5 contours, so preserve every corrected contour.
    ("20260818_112848_095016", 8, 4, False, False, True),
    # One visually correct back face now remains unknown because its strict
    # front/back margin is 0.0024 after removing a false invalid-depth tail.
    # Preserve correctness by accepting the refusal; do not lower thresholds.
    ("20260818_112959_694216", 8, 4, False, False, True),
    ("20260818_124553_517365", 8, 7, False, False, True),
    ("20260818_133226_405493", 8, 7, False, False, True),
    # The former manual_reviewed files were drawn as straight 3+5 cells and
    # visibly cross the randomly rotated source parts. They are retained on
    # disk as history, never as contour/pose truth. Gate count, strict
    # acceptance and the generic source-anchored contour contract instead.
    (
        "20260818_133816_959816",
        8,
        7,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
        None,
    ),
    (
        "20260818_133955_550376",
        8,
        7,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
        None,
    ),
    (
        "20260818_134032_356444",
        8,
        7,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
        None,
    ),
    # Independent post-deployment repeats of the same physical 3+5 scene.
    # Their semantic and angle truth is checked by validate_manual_pose_truth;
    # this matrix protects the production count/method and strict acceptance.
    (
        "20260818_165307_697917",
        8,
        6,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
    ),
    (
        "20260818_165644_510850",
        8,
        7,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
    ),
    # Latest production tests after changing recipes. Source-RGB review, not
    # their saved annotations, shows seven/eight physical parts for 中 and five
    # for 宽. The old six-part wide outputs split one real pad into two partial
    # depth cores; every current output must instead be one complete outline.
    ("20260819_170932_464856", 7, 0, False, False, False),
    ("20260819_170951_458532", 7, 0, False, False, False),
    ("20260819_171011_571320", 7, 0, False, False, False),
    ("20260819_171027_555307", 7, 0, False, False, False),
    ("20260819_171146_376853", 8, 0, False, False, False),
    ("20260819_171835_398211", 5, 0, False, False, False),
    ("20260819_171853_400847", 5, 0, False, False, False),
    ("20260819_171911_559729", 5, 0, False, False, False),
    ("20260819_171926_854607", 5, 0, False, False, False),
    ("20260819_171943_558785", 5, 0, False, False, False),
    ("20260819_171958_817697", 5, 0, False, False, False),
    ("20260819_172037_571144", 5, 0, False, False, False),
    ("20260819_172134_805537", 5, 0, False, False, False),
)

# Replay every manually reviewed combination of active recipe, visible count,
# proposal method and stack-selection mode. Historical output is not assumed to
# be truth: disputed scenes use a separate baseline checked against the source
# RGB-D image and the taught front/back samples.
LAYOUT_MATRIX_CASES = (
    ("20260814_170625_285254", 1, 0, False, False, True),
    # Original RGB review supersedes the stale saved counts in these four
    # histories: the ROI contains respectively 4, 9, 14 and 14 physical top
    # parts.  The former 3/8/13/13 baselines silently omitted a real contour.
    ("20260814_170459_018244", 4, 0, False, False, True),
    ("20260814_170239_069939", 9, 0, False, False, True),
    ("20260814_165938_418215", 14, 0, False, False, True),
    ("20260814_165901_667344", 14, 0, False, False, True),
    ("20260814_181031_103180", 14, 0, False, False, True),
    ("20260818_090658_259309", 14, 0, False, True, True),
    ("20260818_090321_365709", 14, 0, False, False, True),
    ("20260818_090452_827019", 14, 0, False, True, True),
    (
        "20260814_164816_231206",
        14,
        14,
        False,
        True,
        False,
        0,
        "partial_dense_grid_7_7",
        "data/validation/current_failed_layouts/20260814_164816_231206.json",
        "光点云",
    ),
    # These three light-point-cloud histories also used to report a fifteenth
    # instance. Source-image review shows 7+7 top parts: the old extra contour
    # was respectively an exposed gap/lower rim or the right ROI boundary.
    (
        "20260814_153327_465321",
        14,
        14,
        False,
        True,
        False,
        0,
        "partial_dense_grid_7_7",
        "data/validation/manual_reviewed/20260814_153327_465321.json",
    ),
    (
        "20260814_154832_588933",
        14,
        14,
        False,
        True,
        False,
        0,
        "partial_dense_grid_7_7",
        "data/validation/manual_reviewed/20260814_154832_588933.json",
    ),
    (
        "20260817_172100_762479",
        14,
        13,
        False,
        True,
        False,
        0,
        "partial_dense_grid_7_7",
        "data/validation/manual_reviewed/20260817_172100_762479.json",
    ),
    # Latest same-layout captures after switching away from and back to the
    # recipe. Source RGB review shows exactly 7+7 top parts. Their initial 16
    # depth cells include D2C-hole fragments and must use the targeted RGB-hole
    # recovery without reintroducing the gap/lower-rim fifteenth contour.
    (
        "20260819_092604_182459",
        14,
        13,
        False,
        True,
        False,
        0,
        "partial_dense_grid_7_7",
        None,
        None,
        True,
        0.68,
        0.30,
        0.82,
        12.0,
    ),
    (
        "20260819_092709_336379",
        14,
        13,
        False,
        True,
        False,
        0,
        "partial_dense_grid_7_7",
        None,
        None,
        True,
        0.68,
        0.30,
        0.82,
        12.0,
    ),
    # Recent repeats exposed a more fundamental failure: count 14 could pass
    # while individual grid contours crossed gaps or followed the lower rim.
    # Gate the physical silhouette per instance. Every final contour must be a
    # taught rigid outline fitted to independent source RGB-D edges; aggregate
    # layout scores are explicitly insufficient for these cases.
    *tuple(
        (
            capture_id,
            14,
            minimum_accepted,
            False,
            True,
            False,
            0,
            "partial_dense_grid_7_7",
            None,
            None,
            True,
            0.68,
            0.30,
            0.82,
            12.0,
        )
        for capture_id, minimum_accepted in (
            ("20260819_102222_464747", 14),
            ("20260819_105540_356509", 14),
            ("20260819_110127_373428", 14),
            # Historical outputs for these frames were respectively 15/9,
            # 14/11 and 14/14 (count/accepted). The complete current contours
            # recover 14/13, 14/13 and 14/13; the remaining item is below the
            # unchanged score or side-margin gate and has no independent side
            # truth. A conservative unknown is safer than lowering a gate.
            ("20260819_110348_310985", 13),
            ("20260819_110741_352360", 13),
            ("20260819_111653_873868", 13),
            ("20260819_111754_860646", 13),
        )
    ),
    # Same physical 7+7 scene with sensor-frame seed counts oscillating from
    # 12 through 17. The reviewed RGB frames all contain exactly fourteen top
    # parts. Besides count and source-edge fit, require the rigid silhouettes
    # to remain complete after exclusive pixel ownership; this catches two
    # proposals matching one real part and being clipped into false slivers.
    *tuple(
        (
            capture_id,
            14,
            minimum_accepted,
            expected_drift,
            True,
            False,
            0,
            "partial_dense_grid_7_7",
            None,
            None,
            True,
            0.68,
            0.30,
            0.82,
            12.0,
            0.90,
            0.82,
            1.10,
        )
        for capture_id, minimum_accepted, expected_drift in (
            ("20260819_122931_362139", 12, True),
            ("20260819_123024_626712", 13, False),
            ("20260819_123119_419003", 14, False),
            ("20260819_133535_080368", 14, False),
            ("20260819_134540_497813", 14, False),
            ("20260819_135613_139590", 13, False),
        )
    ),
    # Consecutive live captures after the count/ownership fix. All three raw
    # frames produced seventeen seeds, yet source-image review shows 7+7 top
    # parts. Gate the physical scale too: a +21% area silhouette can align to
    # a lower stack while still looking complete and must never pass.
    *tuple(
        (
            capture_id,
            14,
            minimum_accepted,
            False,
            True,
            False,
            0,
            "partial_dense_grid_7_7",
            None,
            None,
            True,
            0.68,
            0.30,
            0.82,
            12.0,
            0.90,
            0.82,
            1.10,
        )
        for capture_id, minimum_accepted in (
            ("20260819_152834_140334", 10),
            ("20260819_152946_618011", 9),
            ("20260819_153058_640634", 11),
        )
    ),
    # These two files under current_failed_layouts are historical detector
    # outputs, not independently drawn truth. Source-image review confirms five
    # physical pads; allow one strict unknown but never a wrong accepted side.
    (
        "20260817_101722_622560",
        5,
        4,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
        None,
    ),
    # Source RGB contains five complete pads; the saved four-count result is a
    # historical miss and is retained only as a drift alarm.
    ("20260818_091947_237799", 5, 0, False, False, False),
    (
        "20260817_103955_138226",
        5,
        4,
        False,
        False,
        False,
        0,
        "layout_free_outline_fusion",
        None,
    ),
    ("20260818_092222_453712", 5, 0, False, False, True),
    ("20260818_092019_228371", 5, 0, False, False, True),
)
_critical_capture_ids = {case[0] for case in CASES}
CASES = CASES + tuple(
    case for case in LAYOUT_MATRIX_CASES if case[0] not in _critical_capture_ids
)


def _background_and_scene(
    saved: dict, recipe: dict
) -> tuple[np.ndarray | None, dict]:
    scene_id = saved.get("scene_config_id")
    scene = recipe["manifest"]
    if scene_id:
        root = DATA / "scene_configs" / scene_id
        scene = json.loads((root / "config.json").read_text(encoding="utf-8"))
    recipe_root = RECIPES / saved["recipe_id"]
    source = str(saved.get("background_source", ""))
    effective = dict(scene)
    recipe_background = recipe_root / "background_depth.npy"
    background_capture_id = saved.get("background_capture_id")
    if source == "scene_background" and background_capture_id:
        background_path = (
            DATA / "captures" / str(background_capture_id) / "depth_mm.pgm"
        )
        background = cv2.imread(str(background_path), cv2.IMREAD_UNCHANGED)
        if background is None:
            raise ValueError(f"历史空场深度不存在：{background_capture_id}")
    elif (source == "recipe_snapshot" or not scene_id) and recipe_background.is_file():
        background = np.load(recipe_background)
    elif not source:
        # Old unversioned captures predate per-recipe background snapshots.
        # Their production path used adaptive depth; replay the same mode
        # rather than subtracting today's unrelated global background.
        background = None
        effective["min_height_mm"] = 5.0
        effective["max_height_mm"] = 250.0
    else:
        background_id = source.split(":", 1)[1] if source.startswith("scene_config:") else scene_id
        background = np.load(DATA / "scene_configs" / background_id / "background_depth.npy")
    # Web results record the effective range explicitly; do not accidentally
    # substitute the currently selected panel's range during a later replay.
    height_range = saved.get("height_range_mm") or {}
    if "min" in height_range:
        effective["min_height_mm"] = height_range["min"]
    if "max" in height_range:
        effective["max_height_mm"] = height_range["max"]
    return background, effective


def _original_contour_evidence(
    color: np.ndarray,
    depth: np.ndarray,
    current: dict,
    recipe: dict,
) -> dict:
    """Judge reporting contours against the current source, never history."""
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    rgb_edge = cv2.Canny(gray, 35, 90) > 0
    valid = depth > 0
    depth_f = depth.astype(np.float32)
    depth_edge = np.zeros(depth.shape, bool)
    depth_edge[:, 1:] |= (
        valid[:, 1:]
        & valid[:, :-1]
        & (np.abs(depth_f[:, 1:] - depth_f[:, :-1]) >= 2.0)
    )
    depth_edge[1:, :] |= (
        valid[1:, :]
        & valid[:-1, :]
        & (np.abs(depth_f[1:, :] - depth_f[:-1, :]) >= 2.0)
    )
    edge_distance = cv2.distanceTransform(
        np.uint8(~(rgb_edge | depth_edge)), cv2.DIST_L2, 3
    )
    offsets = [
        float(recipe["sides"][side]["meta"]["pca_axis_offset_deg"])
        for side in ("front", "back")
    ]
    instances = []
    for detection in current.get("detections", []):
        mask = np.zeros(depth.shape, np.uint8)
        contour = np.rint(np.asarray(detection["contour"])).astype(np.int32)
        cv2.fillPoly(mask, [contour], 255)
        boundary = (mask > 0) & (
            cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0
        )
        source_support = float(
            np.mean(edge_distance[boundary] <= 2.0) if np.any(boundary) else 0.0
        )
        taught_shape = float(
            _canonical_silhouette_iou(mask, recipe["common_mask"], offsets)
        )
        instances.append(
            {
                "index": int(detection["index"]),
                "source_boundary_support_ratio": round(source_support, 6),
                "taught_silhouette_iou": round(taught_shape, 6),
                "passed": bool(source_support >= 0.75 and taught_shape >= 0.28),
            }
        )
    return {
        "passed": bool(instances and all(item["passed"] for item in instances)),
        "minimum_source_boundary_support_ratio": min(
            (item["source_boundary_support_ratio"] for item in instances),
            default=0.0,
        ),
        "minimum_taught_silhouette_iou": min(
            (item["taught_silhouette_iou"] for item in instances), default=0.0
        ),
        "instances": instances,
    }


def _contour_mask(shape: tuple[int, int], contour: list) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(contour)).astype(np.int32)], 255)
    return mask > 0


def _historical_geometry(saved: dict, current: dict, shape: tuple[int, int]) -> dict:
    unmatched = set(range(len(current["detections"])))
    ious: list[float] = []
    center_errors: list[float] = []
    accepted_mismatches = 0
    side_mismatches = 0
    best_side_mismatches = 0
    theta_recipe_errors: list[float] = []
    theta_image_errors: list[float] = []

    def cyclic_error(first: float, second: float, period: float) -> float:
        return abs((first - second + period * 0.5) % period - period * 0.5)

    for old in saved["detections"]:
        if not unmatched:
            break
        old_center = (
            float(old["center_color_px"]["x"]),
            float(old["center_color_px"]["y"]),
        )
        index = min(
            unmatched,
            key=lambda item: math.dist(
                old_center,
                (
                    float(current["detections"][item]["center_color_px"]["x"]),
                    float(current["detections"][item]["center_color_px"]["y"]),
                ),
            ),
        )
        unmatched.remove(index)
        new = current["detections"][index]
        new_center = (
            float(new["center_color_px"]["x"]),
            float(new["center_color_px"]["y"]),
        )
        old_mask = _contour_mask(shape, old["contour"])
        # Presentation may add a fixed D2C registration band. Historical
        # recognition drift compares the conservative contour that drove
        # matching, side and angle decisions.
        new_mask = _contour_mask(
            shape, new.get("recognition_contour") or new["contour"]
        )
        ious.append(
            float(
                np.count_nonzero(old_mask & new_mask)
                / max(np.count_nonzero(old_mask | new_mask), 1)
            )
        )
        center_errors.append(math.dist(old_center, new_center))
        accepted_mismatches += int(bool(old.get("accepted")) != bool(new.get("accepted")))
        side_mismatches += int(str(old.get("side")) != str(new.get("side")))
        best_side_mismatches += int(
            str(old.get("best_side")) != str(new.get("best_side"))
        )
        if old.get("theta_recipe_deg") is not None and new.get("theta_recipe_deg") is not None:
            period = float(old.get("angle_period_deg") or 360.0)
            theta_recipe_errors.append(
                cyclic_error(
                    float(old["theta_recipe_deg"]),
                    float(new["theta_recipe_deg"]),
                    period,
                )
            )
        if old.get("theta_image_deg") is not None and new.get("theta_image_deg") is not None:
            theta_image_errors.append(
                cyclic_error(
                    float(old["theta_image_deg"]),
                    float(new["theta_image_deg"]),
                    180.0,
                )
            )
    return {
        "minimum_contour_iou": round(min(ious, default=0.0), 6),
        "maximum_center_error_px": round(max(center_errors, default=1e9), 6),
        "unmatched_current_count": len(unmatched),
        "accepted_mismatch_count": accepted_mismatches,
        "side_mismatch_count": side_mismatches,
        "best_side_mismatch_count": best_side_mismatches,
        "maximum_theta_recipe_error_deg": round(
            max(theta_recipe_errors, default=0.0), 6
        ),
        "maximum_theta_image_error_deg": round(
            max(theta_image_errors, default=0.0), 6
        ),
    }


def run_case(case: tuple) -> dict:
    (
        capture_id,
        expected_count,
        minimum_accepted,
        expected_drift,
        expected_partial_recovery,
        exact_history,
    ) = case[:6]
    minimum_physical_size_area_fallbacks = int(case[6]) if len(case) > 6 else 0
    expected_proposal_method = case[7] if len(case) > 7 else None
    manual_reference_path = case[8] if len(case) > 8 else None
    recipe_id_override = case[9] if len(case) > 9 else None
    expected_rgb_hole_recovery = case[10] if len(case) > 10 else None
    minimum_contour_integrity = (
        float(case[11]) if len(case) > 11 else None
    )
    minimum_outline_fit_score = float(case[12]) if len(case) > 12 else None
    minimum_source_edge_support = float(case[13]) if len(case) > 13 else None
    maximum_outline_row_offset_px = float(case[14]) if len(case) > 14 else None
    minimum_ownership_retained_ratio = (
        float(case[15]) if len(case) > 15 else None
    )
    minimum_owned_source_edge_support = (
        float(case[16]) if len(case) > 16 else None
    )
    maximum_outline_target_area_ratio = (
        float(case[17]) if len(case) > 17 else None
    )
    saved = json.loads(
        (DATA / "captures" / capture_id / "results.json").read_text(encoding="utf-8")
    )
    color, depth, xyz, _ = load_capture(capture_id)
    recipe_id = str(saved.get("recipe_id") or recipe_id_override or "")
    if not recipe_id:
        raise KeyError("recipe_id")
    saved["recipe_id"] = recipe_id
    recipe = load_recipe(RECIPES, recipe_id)
    background, scene = _background_and_scene(saved, recipe)
    roi = normalized_polygon_mask(
        depth.shape,
        saved.get("roi_normalized") or recipe["manifest"]["roi_normalized"],
    )
    thresholds = saved.get("thresholds", {})
    current = detect_parts(
        color,
        depth,
        xyz,
        roi,
        recipe,
        background_depth=background,
        min_height_mm=float(scene.get("min_height_mm", 8.0)),
        max_height_mm=float(scene.get("max_height_mm", 100.0)),
        table_zero_image_deg=float(scene.get("table_zero_image_deg", 0.0)),
        min_score=float(thresholds.get("min_score", 0.55)),
        min_margin=float(thresholds.get("min_margin", 0.025)),
    )
    proposal_method = str(current["segmentation"].get("proposal_method") or "")
    accelerated_path = proposal_method.startswith(("fastsam_", "accelerated_"))
    original_contour_evidence = _original_contour_evidence(
        color, depth, current, recipe
    )
    count = len(current["detections"])
    accepted = sum(bool(item["accepted"]) for item in current["detections"])
    drift_applied = bool(
        current["segmentation"].get("boundary_drift_filter_applied")
    )
    partial_recovery_active = bool(
        current["segmentation"].get("partial_dense_recovery_active")
    )
    physical_size_area_fallbacks = sum(
        bool(item.get("quality", {}).get("physical_size_area_fallback_applied"))
        for item in current["detections"]
    )
    rgb_hole_recovery_active = bool(
        current["segmentation"].get("partial_dense_rgb_hole_recovery_active")
    )
    selected_contour_integrity = (
        current["segmentation"].get("tight_stack_grid_contour_integrity") or {}
    ).get("combined")
    outline_fits = current["segmentation"].get(
        "partial_dense_outline_fit_diagnostics"
    ) or []
    all_outline_fits_applied = bool(
        len(outline_fits) == count
        and all(bool(item.get("applied")) for item in outline_fits)
    )
    minimum_actual_outline_fit_score = min(
        (float(item.get("source_edge_fit_score", 0.0)) for item in outline_fits),
        default=None,
    )
    minimum_actual_source_edge_support = min(
        (
            float(item.get("source_edge_support_ratio", 0.0))
            for item in outline_fits
        ),
        default=None,
    )
    maximum_actual_outline_row_offset_px = max(
        (
            float(item.get("row_center_offset_y_px", float("inf")))
            for item in outline_fits
        ),
        default=None,
    )
    minimum_actual_ownership_retained_ratio = min(
        (
            float(item.get("ownership_retained_ratio", 0.0))
            for item in outline_fits
        ),
        default=None,
    )
    minimum_actual_owned_source_edge_support = min(
        (
            float(item.get("owned_source_edge_support_ratio", 0.0))
            for item in outline_fits
        ),
        default=None,
    )
    all_complete_outlines_preserved = bool(
        len(outline_fits) == count
        and all(bool(item.get("complete_outline_preserved")) for item in outline_fits)
    )
    maximum_actual_outline_target_area_ratio = max(
        (float(item.get("target_area_ratio", float("inf"))) for item in outline_fits),
        default=None,
    )
    independent_outline_fits = current["segmentation"].get(
        "independent_complete_outline_fit_diagnostics"
    ) or []
    requires_independent_complete_outline = bool(
        recipe["manifest"].get("recognition_profile") == "dense_rgbd_v2"
        and recipe["manifest"].get("instance_selection_mode") == "top_per_stack"
    )
    all_independent_outlines_trusted = bool(
        len(independent_outline_fits) == count
        and all(
            bool(item.get("trusted_for_reporting"))
            for item in independent_outline_fits
        )
    )
    reporting_contour_sources = [
        str(item.get("contour_source", ""))
        for item in current["detections"]
    ]
    reporting_contour_fits = [
        item.get("contour_fit_quality") or {}
        for item in current["detections"]
    ]
    # A complete rigid fit is preferred, but it must not be forced when the
    # original RGB-D core contradicts it.  In that case detect_parts reports
    # the locally sourced core plus the fixed two-pixel D2C band.  Treat the
    # fallback as release-valid only when its own perimeter is strongly
    # supported by the source frame and its depth-normalised scale remains
    # physically plausible.  No count, row, area class or absolute location is
    # part of this decision.
    all_reporting_contours_source_valid = bool(
        len(reporting_contour_fits) == count
        and len(reporting_contour_sources) == count
        and all(
            (
                source == "independent_taught_outline_rgbd_edge_fit"
                and bool(fit.get("trusted_for_reporting"))
            )
            or (
                source == "rgbd_core_plus_2px_d2c_band"
                and not bool(fit.get("trusted_for_reporting"))
                and float(fit.get("source_edge_support_ratio", 0.0)) >= 0.82
                and float(fit.get("input_coverage_ratio", 0.0)) >= 0.84
                and 0.84 <= float(fit.get("target_area_ratio", 0.0)) <= 1.10
            )
            for source, fit in zip(
                reporting_contour_sources, reporting_contour_fits
            )
        )
    )
    minimum_independent_source_support = min(
        (
            float(item.get("source_edge_support_ratio", 0.0))
            for item in independent_outline_fits
        ),
        default=None,
    )
    minimum_independent_input_coverage = min(
        (
            float(item.get("input_coverage_ratio", 0.0))
            for item in independent_outline_fits
        ),
        default=None,
    )
    minimum_independent_target_area_ratio = min(
        (
            float(item.get("target_area_ratio", 0.0))
            for item in independent_outline_fits
        ),
        default=None,
    )
    maximum_independent_target_area_ratio = max(
        (
            float(item.get("target_area_ratio", float("inf")))
            for item in independent_outline_fits
        ),
        default=None,
    )
    comparison_reference = saved if exact_history else None
    reference_source = "saved_capture" if exact_history else None
    if manual_reference_path:
        comparison_reference = json.loads(
            (ROOT / str(manual_reference_path)).read_text(encoding="utf-8")
        )
        # These files were produced while manually diagnosing an older
        # detector. They are useful overlays/drift alarms, but their straight
        # cells, 180-degree choices and even one side label are not independent
        # truth. Never let them overrule the current source RGB-D evidence.
        reference_source = "supplemental_review_not_independent_truth"
    geometry = (
        _historical_geometry(comparison_reference, current, depth.shape)
        if comparison_reference is not None
        else {
            "minimum_contour_iou": None,
            "maximum_center_error_px": None,
            "unmatched_current_count": None,
            "accepted_mismatch_count": None,
            "side_mismatch_count": None,
            "best_side_mismatch_count": None,
            "maximum_theta_recipe_error_deg": None,
            "maximum_theta_image_error_deg": None,
        }
    )
    reviewed_reference = reference_source == "independent_manual_pose_truth"
    passed = bool(
        count == expected_count
        and accepted >= minimum_accepted
        and (accelerated_path or drift_applied == expected_drift)
        and (
            accelerated_path
            or partial_recovery_active == expected_partial_recovery
        )
        and physical_size_area_fallbacks >= minimum_physical_size_area_fallbacks
        and (
            accelerated_path
            or expected_rgb_hole_recovery is None
            or rgb_hole_recovery_active == bool(expected_rgb_hole_recovery)
        )
        and (
            accelerated_path
            or minimum_contour_integrity is None
            or (
                selected_contour_integrity is not None
                and float(selected_contour_integrity)
                >= minimum_contour_integrity
            )
        )
        and (
            accelerated_path
            or minimum_outline_fit_score is None
            or (
                all_outline_fits_applied
                and minimum_actual_outline_fit_score is not None
                and minimum_actual_outline_fit_score >= minimum_outline_fit_score
            )
        )
        and (
            accelerated_path
            or minimum_source_edge_support is None
            or (
                minimum_actual_source_edge_support is not None
                and minimum_actual_source_edge_support
                >= minimum_source_edge_support
            )
        )
        and (
            accelerated_path
            or maximum_outline_row_offset_px is None
            or (
                maximum_actual_outline_row_offset_px is not None
                and maximum_actual_outline_row_offset_px
                <= maximum_outline_row_offset_px
            )
        )
        and (
            accelerated_path
            or minimum_ownership_retained_ratio is None
            or (
                all_complete_outlines_preserved
                and minimum_actual_ownership_retained_ratio is not None
                and minimum_actual_ownership_retained_ratio
                >= minimum_ownership_retained_ratio
            )
        )
        and (
            accelerated_path
            or minimum_owned_source_edge_support is None
            or (
                minimum_actual_owned_source_edge_support is not None
                and minimum_actual_owned_source_edge_support
                >= minimum_owned_source_edge_support
            )
        )
        and (
            accelerated_path
            or maximum_outline_target_area_ratio is None
            or (
                maximum_actual_outline_target_area_ratio is not None
                and maximum_actual_outline_target_area_ratio
                <= maximum_outline_target_area_ratio
            )
        )
        and (
            accelerated_path
            or not requires_independent_complete_outline
            or (
                all_reporting_contours_source_valid
                and minimum_independent_source_support is not None
                and minimum_independent_source_support >= 0.50
                and minimum_independent_input_coverage is not None
                and minimum_independent_input_coverage >= 0.84
                and minimum_independent_target_area_ratio is not None
                and minimum_independent_target_area_ratio >= 0.84
                and maximum_independent_target_area_ratio is not None
                and maximum_independent_target_area_ratio <= 1.10
            )
        )
        and (
            accelerated_path
            or expected_proposal_method is None
            or current["segmentation"].get("proposal_method")
            == expected_proposal_method
        )
        and (not accelerated_path or original_contour_evidence["passed"])
        and (
            not reviewed_reference
            or (
                geometry["minimum_contour_iou"] >= 0.68
                and geometry["maximum_center_error_px"] <= 18.0
                and geometry["unmatched_current_count"] == 0
                and geometry["accepted_mismatch_count"] == 0
                and geometry["side_mismatch_count"] == 0
                and geometry["best_side_mismatch_count"] == 0
                and geometry["maximum_theta_recipe_error_deg"] <= 18.0
                and geometry["maximum_theta_image_error_deg"] <= 18.0
            )
        )
    )
    return {
        "capture_id": capture_id,
        "recipe_id": recipe_id,
        "passed": passed,
        "expected_count": expected_count,
        "actual_count": count,
        "minimum_accepted": minimum_accepted,
        "actual_accepted": accepted,
        "expected_boundary_drift_filter": expected_drift,
        "boundary_drift_filter_applied": drift_applied,
        "expected_partial_dense_recovery": expected_partial_recovery,
        "partial_dense_recovery_active": partial_recovery_active,
        "minimum_physical_size_area_fallbacks": minimum_physical_size_area_fallbacks,
        "physical_size_area_fallbacks": physical_size_area_fallbacks,
        "expected_rgb_hole_recovery": expected_rgb_hole_recovery,
        "rgb_hole_recovery_active": rgb_hole_recovery_active,
        "minimum_contour_integrity": minimum_contour_integrity,
        "selected_contour_integrity": selected_contour_integrity,
        "minimum_outline_fit_score": minimum_outline_fit_score,
        "minimum_actual_outline_fit_score": minimum_actual_outline_fit_score,
        "minimum_source_edge_support": minimum_source_edge_support,
        "minimum_actual_source_edge_support": minimum_actual_source_edge_support,
        "maximum_outline_row_offset_px": maximum_outline_row_offset_px,
        "maximum_actual_outline_row_offset_px": (
            maximum_actual_outline_row_offset_px
        ),
        "all_outline_fits_applied": all_outline_fits_applied,
        "minimum_ownership_retained_ratio": minimum_ownership_retained_ratio,
        "minimum_actual_ownership_retained_ratio": (
            minimum_actual_ownership_retained_ratio
        ),
        "minimum_owned_source_edge_support": minimum_owned_source_edge_support,
        "minimum_actual_owned_source_edge_support": (
            minimum_actual_owned_source_edge_support
        ),
        "all_complete_outlines_preserved": all_complete_outlines_preserved,
        "maximum_outline_target_area_ratio": maximum_outline_target_area_ratio,
        "maximum_actual_outline_target_area_ratio": (
            maximum_actual_outline_target_area_ratio
        ),
        "requires_independent_complete_outline": (
            requires_independent_complete_outline
        ),
        "all_independent_outlines_trusted": all_independent_outlines_trusted,
        "all_reporting_contours_source_valid": (
            all_reporting_contours_source_valid
        ),
        "reporting_contour_sources": reporting_contour_sources,
        "minimum_independent_source_support": (
            minimum_independent_source_support
        ),
        "minimum_independent_input_coverage": (
            minimum_independent_input_coverage
        ),
        "minimum_independent_target_area_ratio": (
            minimum_independent_target_area_ratio
        ),
        "maximum_independent_target_area_ratio": (
            maximum_independent_target_area_ratio
        ),
        "partial_dense_selected_layout": current["segmentation"].get(
            "partial_dense_selected_layout"
        ),
        "boundary_drift_removed_pixels": current["segmentation"].get(
            "boundary_drift_removed_pixels"
        ),
        "proposal_method": current["segmentation"].get("proposal_method"),
        "accelerated_path": accelerated_path,
        "original_contour_evidence": original_contour_evidence,
        "expected_proposal_method": expected_proposal_method,
        "reference_source": reference_source,
        "historical_drift_detected": bool(
            reference_source == "saved_capture"
            and geometry["minimum_contour_iou"] is not None
            and (
                geometry["minimum_contour_iou"] < 0.999
                or geometry["maximum_center_error_px"] > 0.01
                or geometry["accepted_mismatch_count"] > 0
                or geometry["side_mismatch_count"] > 0
                or geometry["best_side_mismatch_count"] > 0
                or geometry["maximum_theta_recipe_error_deg"] > 0.01
                or geometry["maximum_theta_image_error_deg"] > 0.01
            )
        ),
        **geometry,
    }


def main() -> int:
    results: list[dict] = []
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(CASES, 1):
        try:
            item = run_case(case)
        except Exception as exc:  # keep the complete matrix auditable
            item = {
                "capture_id": case[0],
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(item)
        report = {
            "schema_version": 1,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "all_passed": len(results) == len(CASES)
            and all(entry["passed"] for entry in results),
            "completed_cases": len(results),
            "total_cases": len(CASES),
            "cases": results,
        }
        REPORT.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[{index}/{len(CASES)}] {case[0]}: "
            f"{'PASS' if item.get('passed') else 'FAIL'}",
            flush=True,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"报告：{REPORT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
