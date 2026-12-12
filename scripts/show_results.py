"""Print the paired FPS64 comparison from the released aggregate summaries."""

import json
from math import isclose
from pathlib import Path


def main():
    evidence = Path(__file__).resolve().parents[1] / "evidence"
    print("Dataset  Questions  Images  Native ApET   FPS64   Difference [95% CI], pp")
    for dataset in ("textvqa", "gqa"):
        path = evidence / f"{dataset}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        native = data["scores_pct"]["Native ApET"]
        fps = data["scores_pct"]["FPS64"]
        delta = fps - native
        if not isclose(delta, data["fps64_minus_native_pp"], abs_tol=1e-8):
            raise ValueError(f"{path.name}: paired difference disagrees with scores")
        low, high = data["ci95_pp"]
        print(
            f"{dataset:7}  {data['questions']:9}  {data['images']:6}  "
            f"{native:10.2f}  {fps:6.2f}   {delta:+.2f} [{low:+.2f}, {high:+.2f}]"
        )


if __name__ == "__main__":
    main()
