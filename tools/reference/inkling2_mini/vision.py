"""FP32 vision oracle, from packed RGB8 through merged decoder rows (one image).

Run with ``python -m tools.reference.inkling2_mini.vision --image file.png --output rows.npy``.
No vLLM/transformers kernels or NInfer weights/implementations are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .config import DEFAULT_CHECKPOINT


def test_rgb(width: int, height: int) -> np.ndarray:
    y, x = np.indices((height, width))
    return np.stack((x + y // 7, y + x // 11, (x ^ y) + (x * y) // 41), axis=-1).astype(
        np.uint8
    )


def preprocess(rgb: np.ndarray) -> torch.Tensor:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected HWC RGB8")
    h, w = rgb.shape[:2]
    raw = F.pad(
        torch.from_numpy(rgb.copy()).float(), (0, 0, 0, -w % 40, 0, -h % 40), value=-1
    )
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])
    clip_std = torch.tensor([0.26862954, 0.2613026, 0.2757771])
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711])
    clip = ((raw / 255 - mean) / clip_std).bfloat16().float()
    return ((clip * std + mean) * 2 - 1).bfloat16()


@torch.inference_mode()
def vision_embeddings(
    rgb: np.ndarray,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    device: str = "cpu",
    represented: bool = False,
) -> torch.Tensor:
    """FP32 operations with IEEE matmul. Optional BF16 public activation boundaries for diagnostics."""
    torch.set_float32_matmul_precision("highest")
    pixels = preprocess(rgb)
    h, w = pixels.shape[0] // 20, pixels.shape[1] // 20
    patches = (
        pixels.reshape(h, 20, w, 20, 3)
        .transpose(1, 2)
        .reshape(h * w, 1200)
        .to(device)
        .float()
    )
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def weight(key):
        key = "model.visual." + key
        with safe_open(checkpoint / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(device=device, dtype=torch.float32)

    def cast(x):
        return x.bfloat16().float() if represented else x

    def affine(x, key, bias=True):
        return cast(
            F.linear(
                x, weight(key + ".weight"), weight(key + ".bias") if bias else None
            )
        )

    def norm(x, key):
        return cast(
            F.layer_norm(
                x, (1024,), weight(key + ".weight"), weight(key + ".bias"), 1e-5
            )
        )

    emb = "backbone.embeddings."
    pos = weight(emb + "position_embedding").T.reshape(1, 1024, 32, 32)
    pos = (
        F.interpolate(pos, (h, w), mode="bilinear", align_corners=False)
        .reshape(1024, -1)
        .T
    )
    patch = affine(patches, emb + "patch_embedding", False) + pos.bfloat16().float()
    cls = weight(emb + "class_embedding") + weight(emb + "cls_position_embedding")
    x = norm(cast(torch.cat((cls.reshape(1, -1), patch))), "backbone.ln_pre")

    y, col = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    inv = torch.tensor([10000 ** (-i / 16) for i in range(16)], device=device)
    coords = torch.stack((col.flatten() + 1, y.flatten() + 1), dim=1)
    angles = (F.pad(coords, (0, 0, 1, 0)).unsqueeze(-1) * inv).reshape(-1, 1, 32)
    cos, sin = angles.cos(), angles.sin()

    def rotate(a):
        a, b = a.reshape(-1, 16, 32, 2).unbind(-1)
        return cast(
            torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
        )

    for i in range(23):
        layer = f"backbone.layers.{i}."
        normalized = norm(x, layer + "ln_1")
        q, k, v = (
            affine(normalized, layer + "self_attn." + p + "_proj") for p in "qkv"
        )
        q, k, v = (
            rotate(q).transpose(0, 1),
            rotate(k).transpose(0, 1),
            v.view(-1, 16, 64).transpose(0, 1),
        )
        # Each query attends to every key. Slicing queries only keeps the oracle below 2 GiB.
        attended = torch.cat(
            [
                (torch.softmax((rows @ k.transpose(1, 2)) * 0.125, dim=-1) @ v)
                for rows in q.split(128, dim=1)
            ],
            dim=1,
        )
        attn = affine(
            cast(attended.transpose(0, 1).reshape(-1, 1024)),
            layer + "self_attn.out_proj",
        )
        x = cast(x + cast(attn * weight(layer + "ls_1.gamma")))
        fc = affine(norm(x, layer + "ln_2"), layer + "mlp.c_fc")
        update = affine(cast(F.gelu(fc, approximate="none")), layer + "mlp.c_proj")
        x = cast(x + cast(update * weight(layer + "ls_2.gamma")))
    merged = x[1:].reshape(h // 2, 2, w // 2, 2, 1024).transpose(1, 2).reshape(-1, 4096)
    return affine(
        cast(F.gelu(affine(merged, "proj_in", False))), "proj_out", False
    ).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path)
    group.add_argument("--test-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--represented", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.image:
        from PIL import Image

        with Image.open(args.image) as image:
            if image.mode != "RGB":
                raise ValueError("supply decoded RGB; composite alpha before encoding")
            rgb = np.asarray(image)
    else:
        rgb = test_rgb(*args.test_size)
    if args.device == "cuda":
        # Limit allocator reservation; leave room for the CUDA context/libraries.
        torch.cuda.set_per_process_memory_fraction(
            1.4 * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    result = vision_embeddings(rgb, args.checkpoint, args.device, args.represented)
    np.save(args.output, result.numpy())


if __name__ == "__main__":
    main()
