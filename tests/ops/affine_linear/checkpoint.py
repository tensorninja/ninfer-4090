"""Exercise the matrix Ops on actual checkpoint planes, when available."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    root = os.getenv("NINFER_MUSE_GLIMMER_CHECKPOINT")
    if not root:
        return 77
    import torch
    from safetensors import safe_open

    from tools.artifact.layouts import encode_row_split
    from tools.convert.common.affine import pack_q4g32, pack_q4g256

    with tempfile.TemporaryDirectory() as tmp:
        for shard, prefix, name in (
            (1, "model.language_model.layers.0.self_attn.k_proj.", "k"),
            (4, "model.vision_tower.layers.0.attn.q_proj.", "q"),
            (4, "model.vision_tower.layers.0.attn.v_proj.", "v"),
        ):
            path = Path(root) / f"model-{shard:05d}-of-00004.safetensors"
            if not path.exists():
                return 77
            with safe_open(path, framework="pt") as model:

                def get(key, stem=prefix + "weight"):
                    return model.get_tensor(stem + key)

                scale = get("_scale")
                if name == "v":
                    w = get("")
                    assert w.dtype == torch.int8 and w.min() >= -127
                    payload = encode_row_split(
                        w.reshape(*scale.shape, 32), scale, "W8G32_F16S", w.shape
                    )
                else:
                    if name == "k":
                        data = pack_q4g256(get("_packed"), scale, get("_offset"))
                    else:
                        data = pack_q4g32(get("_packed"), scale, get("_min"))
                    payload = data.numpy().tobytes()
                (Path(tmp) / name).write_bytes(payload)
        return subprocess.run([sys.argv[1], tmp], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
