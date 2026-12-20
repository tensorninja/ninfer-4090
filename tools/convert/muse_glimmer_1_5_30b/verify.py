"""Check a muse-glimmer-1.5-30b/int4 artifact word for word against Meta's packed checkpoint.

Each affine object is decoded back to its checkpoint planes by addressing every stored nibble
and binary16 word (tools.artifact.layouts.decode_affine_words); each W8 object is split into its
signed code and scale planes; each BF16 tensor and frontend resource is compared byte for byte
with the serialized source. Every comparison is bitwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from tools.artifact.container import Artifact
from tools.artifact.layouts import decode_affine_words, encoded_size, row_split_geometry

from . import inventory


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.uint8)


def decode(binding, data: memoryview | torch.Tensor, device) -> dict[str, torch.Tensor]:
    """The source tensors one object stores, recovered from its payload (bytes or a uint8
    tensor)."""
    src, shape = binding.source, binding.spec.shape
    if not isinstance(data, torch.Tensor):
        data = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    if binding.kind == "bf16":
        return {src: data.view(torch.bfloat16).view(shape)}
    if binding.kind == "w8":
        n, k = shape
        g = row_split_geometry("W8G32_F16S", shape)
        raw = data
        if g.k_pad != k or bool(raw[g.base_bytes : g.scale_offset].any()):
            raise ValueError(f"{binding.spec.name}: unexpected row-split padding")
        return {
            src + ".weight": raw[: g.base_bytes].view(torch.int8).view(n, k),
            src + ".weight_scale": raw[g.scale_offset :].view(torch.float16).view(n, k // 32),
        }
    packed, scale, second = decode_affine_words(
        data, binding.spec.layout, binding.spec.format, shape, device
    )
    name = ".weight_min" if binding.kind == "q4g32" else ".weight_offset"
    return {src + ".weight_packed": packed, src + ".weight_scale": scale, src + name: second}


def verify(model: Path, artifact: Path, assistant: Path | None = None, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def source(binding, name):
        if binding.region == "assistant":
            if assistant is None:
                raise ValueError("the artifact has an assistant region; pass --assistant")
            path = assistant / inventory.ASSISTANT_FILE
        else:
            path = model / index[name]
        if path not in handles:
            handles[path] = safe_open(path, framework="pt", device="cpu")
        return handles[path].get_tensor(name)

    counts = {"objects": 0, "source_tensors": 0, "bytes": 0}
    with Artifact(artifact) as stored:
        if stored.identity != inventory.IDENTITY:
            raise ValueError(f"expected {inventory.IDENTITY}, found {stored.identity}")
        names = {obj.name for obj in stored.objects}
        for filename in inventory.RESOURCES:
            name = "frontend/" + filename
            if bytes(stored.payload(name)) != (model / filename).read_bytes():
                raise ValueError(f"{name}: resource differs from {filename}")
            names.remove(name)
            counts["objects"] += 1
        regions = {
            "assistant": inventory.ASSISTANT_PROBE in names,
            "vision": inventory.VISION_PROBE in names,
        }
        for b in inventory.bindings(**regions):
            obj = stored.find(b.spec.name)
            expected = encoded_size(b.spec.layout, b.spec.format, b.spec.shape)
            if (obj.format, obj.layout, tuple(obj.shape), obj.bytes) != (
                b.spec.format, b.spec.layout, b.spec.shape, expected
            ):
                raise ValueError(f"{b.spec.name}: descriptor mismatch")
            decoded = decode(b, stored.payload(obj), device)
            for name, (_, shape) in b.sources().items():
                want = source(b, name)
                got = decoded.pop(name)
                if tuple(got.shape) != shape or not torch.equal(
                    _bits(got.to(device)), _bits(want.to(device))
                ):
                    raise ValueError(f"{b.spec.name}: {name} differs from the checkpoint")
                counts["source_tensors"] += 1
            names.remove(b.spec.name)
            counts["objects"] += 1
            counts["bytes"] += obj.bytes
        if names:
            raise ValueError(f"unexpected artifact objects: {sorted(names)[:8]}")
    handles.clear()
    return counts, regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assistant", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    counts, regions = verify(args.model, args.artifact, args.assistant, args.device)
    present = ", ".join(r for r, on in regions.items() if on) or "none"
    print(
        f"{counts['objects']} objects ({counts['source_tensors']} source tensors, "
        f"{counts['bytes']} tensor bytes) match the checkpoint bitwise; optional regions: {present}"
    )


if __name__ == "__main__":
    main()
