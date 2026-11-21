"""Qualify two actual expert banks when the caller supplies the checkpoint directory."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    model = os.environ.get("NINFER_INKLING2_CHECKPOINT")
    if not model:
        return 77
    from safetensors import safe_open
    import torch

    root = Path(model)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with tempfile.TemporaryDirectory(prefix="expert-checkpoint-") as directory:
        for layer in [0, 20]:
            for bank in ["w13", "w2"]:
                prefix = f"model.llm.layers.{layer}.mlp.experts.{bank}_weight"
                planes = [("", "codes"), ("_scale", "scales")]
                if layer == 0:
                    planes += [("_amax", "amax"), ("_outer_scale_denominator", "denominator")]
                for suffix, name in planes:
                    key = prefix + suffix
                    with safe_open(root / index[key], framework="pt") as f:
                        plane = f.get_slice(key)[:8]
                        plane.view(torch.uint8).numpy().tofile(Path(directory) / f"{layer}.{bank}.{name}")
        return subprocess.run([sys.argv[1], "--fixture", directory], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
