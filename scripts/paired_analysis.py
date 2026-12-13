"""Reproduce the headline comparison by resampling paired image groups."""

import csv
import json
from pathlib import Path

import numpy as np


def estimate(path, draws=10_000, seed=5901108):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    groups = np.array([int(row["image_group"]) for row in rows])
    native = np.array([float(row["native_score"]) for row in rows])
    fps = np.array([float(row["fps64_score"]) for row in rows])
    _, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.bincount(inverse, weights=fps - native)
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for i in range(0, draws, 100):
        block = boot[i:i + 100]
        sample = rng.integers(len(sizes), size=(len(block), len(sizes)))
        block[:] = sums[sample].sum(axis=1) / sizes[sample].sum(axis=1)
    return len(rows), len(sizes), 100 * np.array([
        native.mean(), fps.mean(), (fps-native).mean(), *np.quantile(boot, [.025, .975])
    ])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "evidence"
    for dataset in ("textvqa", "gqa"):
        questions, images, estimates = estimate(root / f"{dataset}-paired.csv")
        reference = json.loads((root / f"{dataset}.json").read_text())
        assert (questions, images) == (reference["questions"], reference["images"])
        np.testing.assert_allclose(estimates, [
            reference["scores_pct"]["Native ApET"], reference["scores_pct"]["FPS64"],
            reference["fps64_minus_native_pp"], *reference["ci95_pp"]
        ], rtol=0, atol=1e-8)
        native, fps, diff, low, high = estimates
        print(f"{dataset} ({questions} questions, {images} images): native {native:.2f}, "
              f"FPS64 {fps:.2f}, difference {diff:+.2f} pp [{low:+.2f}, {high:+.2f}]")
