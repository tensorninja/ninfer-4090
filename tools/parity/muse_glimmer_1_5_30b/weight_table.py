"""Check a live Muse Glimmer weight table against Meta's packed checkpoint.

`check` takes `ninfer.Engine.weight_table()`. Every object must be one binding of the regions the
table holds, with the plane names, dtypes and shapes a trainer views (affine codes
`U8 [N/8,K/128,8,64]` and words `F16 [N/8,K/G,8,2]`, token-table rows `U8 [V,K/2]` and
`F16 [V,K/256,2]`, W8 `codes`/`scales`, BF16 tensors whole). Each object's payload is reassembled
from its planes alone (offset and row pitch, which must tile the object), decoded back to its
checkpoint tensors by `tools.convert.muse_glimmer_1_5_30b.verify.decode`, and compared bitwise with
the safetensors source.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from tools.convert.muse_glimmer_1_5_30b import inventory
from tools.convert.muse_glimmer_1_5_30b.verify import decode

_DTYPES = {
    "bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32,
    "float16": torch.float16, "int8": torch.int8, "uint8": torch.uint8,
}


def expected_planes(binding) -> list[tuple[str, str, list[int]]]:
    """(suffix, dtype, shape) of each plane of one binding's object, in offset order."""
    shape = list(binding.spec.shape)
    if binding.kind == "bf16":
        return [("", "bfloat16", shape)]
    n, k = shape
    g = inventory.GROUP[binding.kind]
    if binding.kind == "w8":
        return [("codes", "int8", [n, k]), ("scales", "float16", [n, k // g])]
    words = "scale_min" if binding.kind == "q4g32" else "scale_offset"
    if binding.kind == "q4g256-row":
        return [("codes", "uint8", [n, k // 2]), (words, "float16", [n, k // g, 2])]
    return [
        ("codes", "uint8", [n // 8, k // 128, 8, 64]),
        (words, "float16", [n // 8, k // g, 8, 2]),
    ]


def payload_from_planes(obj, device) -> torch.Tensor:
    """The object's bytes, written from its planes alone; raises when they do not tile it."""
    payload = torch.zeros(obj.bytes, dtype=torch.uint8, device=device)
    end = 0
    for plane in sorted(obj.planes, key=lambda p: p.offset_bytes):
        view = torch.from_dlpack(plane)
        rows = plane.shape[0] if len(plane.shape) > 1 else 1
        if plane.offset_bytes < end:
            raise ValueError(f"{plane.key}: overlapping planes")
        end = plane.offset_bytes + rows * plane.row_pitch_bytes
        if end > obj.bytes:
            raise ValueError(f"{plane.key}: plane extends past its object")
        data = view.to(device).contiguous().view(torch.uint8).view(rows, -1)
        target = payload[plane.offset_bytes : end].view(rows, plane.row_pitch_bytes)
        target[:, : data.shape[1]] = data
    if end != obj.bytes:
        raise ValueError(f"{obj.name}: planes do not reach the object's end")
    return payload


def check(table, model: Path, assistant: Path | None = None, device="cuda") -> dict:
    """Counts of the checked objects and source tensors; raises on the first mismatch."""
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    objects = {obj.name: obj for obj in table}
    if len(objects) != len(table):
        raise ValueError("duplicate weight table objects")
    regions = {
        "assistant": inventory.ASSISTANT_PROBE in objects,
        "vision": inventory.VISION_PROBE in objects,
    }
    if regions["assistant"] and assistant is None:
        raise ValueError("the table holds the assistant; pass its checkpoint directory")
    handles = {}

    def source(binding, name):
        path = (
            assistant / inventory.ASSISTANT_FILE
            if binding.region == "assistant"
            else model / index[name]
        )
        if path not in handles:
            handles[path] = safe_open(path, framework="pt", device="cpu")
        return handles[path].get_tensor(name)

    counts = {"objects": 0, "source_tensors": 0, "bytes": 0, **regions}
    for b in inventory.bindings(**regions):
        obj = objects.pop(b.spec.name, None)
        if obj is None:
            raise ValueError(f"table lacks {b.spec.name}")
        placement = "mapped_host" if b.spec.name == "text/embedding" else "device"
        if (obj.format, list(obj.shape), obj.placement) != (
            b.spec.format, list(b.spec.shape), placement
        ):
            raise ValueError(f"{b.spec.name}: wrong format, shape or placement")
        planes = [
            (p.suffix, p.dtype, list(p.shape))
            for p in sorted(obj.planes, key=lambda p: p.offset_bytes)
        ]
        if planes != expected_planes(b):
            raise ValueError(f"{b.spec.name}: unexpected planes {planes}")
        for plane in obj.planes:
            view = torch.from_dlpack(plane)
            if view.dtype != _DTYPES[plane.dtype] or list(view.shape) != plane.shape:
                raise ValueError(f"{plane.key}: DLPack view disagrees with its description")
        decoded = decode(b, payload_from_planes(obj, device), device)
        for name, (_, shape) in b.sources().items():
            got, want = decoded.pop(name), source(b, name).to(device)
            if tuple(got.shape) != shape or not torch.equal(
                got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)
            ):
                raise ValueError(f"{b.spec.name}: {name} differs from the checkpoint")
            counts["source_tensors"] += 1
        counts["objects"] += 1
        counts["bytes"] += obj.bytes
    if objects:
        raise ValueError(f"unexpected table objects: {sorted(objects)[:8]}")
    return counts
