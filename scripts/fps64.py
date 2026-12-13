"""CPU example of the study's one-stage Euclidean FPS selector."""

import numpy as np


def select_positions(features, count, start):
    """Return source positions in FPS pick order, using a recorded first pick."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty token-by-feature matrix")
    if not 0 < count <= len(x) or not 0 <= start < len(x):
        raise ValueError("Invalid count or starting position")

    nearest = np.full(len(x), np.inf, dtype=np.float32)
    picks = [start]
    for _ in range(count - 1):
        delta = x - x[picks[-1]]
        squared = np.sum(delta * delta, axis=1)
        if not np.isfinite(squared).all() or squared.max() >= 1e10:
            raise ValueError("Distances exceed the study's numerical range")
        nearest = np.minimum(nearest, squared)
        candidate = int(nearest.argmax())
        if nearest[candidate] == 0:
            raise ValueError("Too few distinct feature vectors")
        picks.append(candidate)
    return np.asarray(picks)


def gather_in_image_order(values, picks):
    """Gather original token values in raster order, preserving their dtype."""
    positions = np.sort(picks)
    return positions, values[positions]


def example_features():
    """Synthetic 24-by-24 patch grid with eight feature channels per patch."""
    rng = np.random.default_rng(590)
    return rng.integers(-96, 97, size=(576, 8)).astype(np.float16)


if __name__ == "__main__":
    features = example_features()
    picks = select_positions(features, 64, start=426)
    positions, kept = gather_in_image_order(features, picks)
    print(f"Kept {len(kept)} of {len(features)} patches ({kept.dtype}).")
    print("Source positions in image order:", positions.tolist())
