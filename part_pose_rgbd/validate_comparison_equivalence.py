#!/usr/bin/env python3
"""Read-only CPU comparison against a local Git baseline; no camera/model use.

Checks every stored feature archive and newly taught synthetic part poses.
Outputs exact-equality counts and alternating-order warm microbenchmarks.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
import types
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

import core
from tests.test_core import synthetic_scene


ROOT = Path(__file__).resolve().parent


def canonical_fingerprint(canonical):
    return tuple((key, value.shape, value.dtype.str, hashlib.sha256(value.tobytes()).digest())
                 if isinstance(value, np.ndarray) else (key, value)
                 for key, value in sorted(canonical.items()))


def check_new_part_match(baseline, inputs, recipe):
    """Replay identical feature planes to isolate matching from SIMD noise.

    Repeating the unchanged baseline feature extractor itself can produce
    tiny floating differences. Record it once, require identical canonical
    input pixels/search sequence, then compare ALL matching fields exactly.
    This does not claim independent end-to-end runs are bitwise reproducible.
    """
    trace = []
    extract = baseline.feature_planes

    def record(canonical):
        features = extract(canonical)
        trace.append((canonical_fingerprint(canonical), copy.deepcopy(features)))
        return features

    with patch.object(baseline, "feature_planes", side_effect=record):
        expected = baseline.match_instance(*inputs, copy.deepcopy(recipe), gallery_threads_override=1)
    iterator = iter(trace)

    def replay(canonical):
        fingerprint, features = next(iterator)
        if canonical_fingerprint(canonical) != fingerprint:
            raise AssertionError("Canonical image/search sequence changed")
        return copy.deepcopy(features)

    with patch.object(core, "feature_planes", side_effect=replay):
        actual = core.match_instance(*inputs, copy.deepcopy(recipe), gallery_threads_override=1)
    if next(iterator, None) is not None or actual != expected:
        raise AssertionError("Matching output or feature search count changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="02e0304")
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.baseline}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{revision}:core.py"], cwd=ROOT, text=True
    )
    baseline = types.ModuleType("comparison_baseline")
    baseline.__file__ = str(ROOT / "core.py")
    sys.modules[baseline.__name__] = baseline
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)
    cv2.setNumThreads(1)
    archives = sorted((ROOT / "data/recipes").rglob("*.npz"))
    if not archives:
        raise RuntimeError("No stored feature archives; real-feature validation unavailable")
    cases = []
    recipe_names = set()
    for archive_index, path in enumerate(archives, 1):
        features = core._npz_dict(path)
        if "gray" not in features:
            raise RuntimeError(f"Not a feature archive: {path}")
        recipe_names.add(path.relative_to(ROOT / "data/recipes").parts[0])
        mask = np.ones_like(features["mask"], np.uint8)
        for variant in ("self", "rotated", "no_lab", "no_depth", "unstable", "coarse"):
            first = dict(features)
            second = {
                key: np.ascontiguousarray(np.rot90(value, 2))
                for key, value in features.items()
            }
            if variant == "self":
                second = dict(features)
            elif variant == "no_lab":
                second = {key: value for key, value in second.items() if not key.startswith("lab_")}
            elif variant == "no_depth":
                second["depth_valid"] = np.zeros_like(mask)
            elif variant == "unstable":
                first["stability"] = np.zeros_like(mask, np.float32)
            kwargs = {"compute_appearance": variant != "coarse", "pointcloud_surface_weight": 0.12}
            expected = baseline.compare_features(dict(first), dict(second), mask, 0.83, **kwargs)
            actual = core.compare_features(dict(first), dict(second), mask, 0.83, **kwargs)
            if actual != expected:
                raise AssertionError(f"Comparison changed: {path}, {variant}\n{expected}\n{actual}")
            if variant == "rotated" and len(cases) < 32:
                cases.append((dict(first), dict(second), mask, kwargs))
        if archive_index % 25 == 0:
            print(f"Validated {archive_index} archives", file=sys.stderr, flush=True)

    timings = {"baseline": [], "optimized": []}
    # Both implementations get their own warm caches; interleave order to
    # reduce thermal/scheduling bias. This times comparisons, not recognition.
    bench_cases = cases
    for round_index in range(6):
        order = [("baseline", baseline), ("optimized", core)]
        if round_index % 2:
            order.reverse()
        for name, module in order:
            started = time.perf_counter()
            for first, second, mask, kwargs in bench_cases:
                module.compare_features(first, second, mask, 0.83, **kwargs)
            elapsed = (time.perf_counter() - started) * 1000 / len(bench_cases)
            if round_index:
                timings[name].append(elapsed)

    pose_count = 0
    with tempfile.TemporaryDirectory(prefix="part-pose-equivalence-") as directory:
        root = Path(directory)
        for side in core.SIDE_NAMES:
            color, depth, xyz, _, polygon, arrow = synthetic_scene(side, 0)
            core.enroll_side(root, "临时新零件", side, color, depth, xyz, polygon, arrow, f"teach-{side}")
        recipe = core.load_recipe(root, "临时新零件")
        for side in core.SIDE_NAMES:
            for angle in (0, 37, -53, 180):
                color, depth, xyz, mask, _, _ = synthetic_scene(side, angle)
                check_new_part_match(baseline, (color, depth, xyz, mask), recipe)
                pose_count += 1
                print(f"Validated new-part pose {side} {angle}", file=sys.stderr, flush=True)
    before, after = (statistics.median(timings[key]) for key in ("baseline", "optimized"))
    print(json.dumps({
        "baseline": revision,
        "recipes": sorted(recipe_names),
        "feature_archives": len(archives),
        "exact_feature_comparisons": len(archives) * 6,
        "exact_new_part_matches_with_identical_feature_planes": pose_count,
        "comparison_median_ms": {"baseline": before, "optimized": after},
        "comparison_reduction_percent": (1 - after / before) * 100,
        "timing_samples_ms": timings,
        "scope": "Exact feature scores and synthetic matching; not live end-to-end timing or unseen physical-part accuracy certification",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
