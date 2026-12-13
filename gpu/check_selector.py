"""Exercise the demo adapter on CPU with the upstream Torch FPS operator."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from run_textvqa import fps64_input


def check(upstream):
    sys.path.insert(0, str(upstream.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from fps64 import example_features, select_positions
    features = torch.from_numpy(example_features())[None]
    sequence = torch.cat((features[:, :1], features), dim=1)
    projector = lambda raw: raw[:, :, :3].clone()
    previous = object()
    model = SimpleNamespace(encode_images=previous,
                            get_vision_tower=lambda: lambda pixels: (sequence, None),
                            get_model=lambda: SimpleNamespace(mm_projector=projector))
    torch.manual_seed(590)
    start = int(torch.randint(0, 576, (1,)))
    torch.manual_seed(590)
    positions = []
    with fps64_input(model, positions):
        values, mask = model.encode_images(None)
    expected = sorted(select_positions(features[0].numpy(), 64, start).tolist())
    assert positions == expected == mask[0].nonzero().flatten().tolist()
    assert values.dtype == features.dtype and torch.equal(values[:, mask[0]], projector(features)[:, expected])
    assert model.encode_images is previous
    print("FPS64 positions, source order, projected values and adapter restoration passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    check(parser.parse_args().upstream)
