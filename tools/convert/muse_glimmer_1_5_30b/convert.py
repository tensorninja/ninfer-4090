"""Convert Meta's packed Muse Glimmer 1.5 30B INT4 checkpoint to muse-glimmer-1.5-30b/int4.

Every source word is preserved: Q4 codes, binary16 scales and fractional offsets (or Vision
minimums) are reordered into their registered affine layout, Vision INT8 codes and scales into
row-split-k128-v1, and BF16 tensors are copied verbatim. No weight is requantized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from tools.artifact.container import ArtifactWriter, ResourceSpec
from tools.artifact.layouts import encode_row_split
from tools.convert.common.affine import pack_q4g32, pack_q4g256
from tools.convert.common.conversion import check_members, object_statistics

from . import inventory

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "U8": torch.uint8, "I8": torch.int8}


def _pinned(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} differs from the pinned revision")
    return data


def _headers(root: Path, shards) -> dict[str, tuple[str, str, tuple[int, ...]]]:
    """name -> (shard, dtype, shape) from the safetensors headers alone."""
    out = {}
    for shard in shards:
        with (root / shard).open("rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(length))
        header.pop("__metadata__", None)
        for name, entry in header.items():
            if name in out:
                raise ValueError(f"{name} appears in more than one shard")
            out[name] = (shard, entry["dtype"], tuple(entry["shape"]))
    return out


def _check_sources(region, bindings, headers, consumed):
    for b in bindings:
        for name, expected in b.sources().items():
            if name not in headers:
                raise ValueError(f"{region}: missing source tensor {name}")
            if name in consumed:
                raise ValueError(f"{name} is consumed twice")
            consumed.add(name)
            _, dtype, shape = headers[name]
            if (dtype, shape) != expected:
                raise ValueError(f"{name}: expected {expected[0]}{expected[1]}, found {dtype}{shape}")


def _finite_f16(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} holds a non-finite binary16 word")


def encode(binding: inventory.Binding, tensors: dict[str, torch.Tensor], device) -> memoryview:
    """The registered payload of one object from its source tensors."""
    kind, src = binding.kind, binding.source
    if kind == "bf16":
        tensor = tensors[src].contiguous()
        return memoryview(tensor.view(torch.uint8).reshape(-1).numpy())
    if kind == "w8":
        codes, scale = tensors[src + ".weight"], tensors[src + ".weight_scale"]
        n, k = codes.shape
        bits = scale.view(torch.int16)
        if bool((codes == -128).any()):
            raise ValueError(f"{src}: INT8 code -128 is outside W8G32_F16S")
        if bool((bits < 0).any()) or not bool(torch.isfinite(scale).all()):
            raise ValueError(f"{src}: W8G32_F16S scales must be +0 or finite positive")
        zero = scale == 0
        if bool(zero.any()) and bool((codes.view(n, k // 32, 32)[zero] != 0).any()):
            raise ValueError(f"{src}: a zero-scale group has nonzero codes")
        return memoryview(encode_row_split(codes.view(n, k // 32, 32), scale, "W8G32_F16S", (n, k)))
    second = ".weight_min" if kind == "q4g32" else ".weight_offset"
    planes = [tensors[src + suffix] for suffix in (".weight_packed", ".weight_scale", second)]
    for suffix, plane in zip((".weight_scale", second), planes[1:]):
        _finite_f16(plane, src + suffix)
    planes = [plane.to(device) for plane in planes]
    if kind == "q4g32":
        payload = pack_q4g32(*planes)
    else:
        payload = pack_q4g256(*planes, embedding=kind == "q4g256-row")
    return memoryview(payload.cpu().numpy())


def convert(model_dir, out_path, *, assistant_dir=None, vision=True, device="cuda"):
    if sys.byteorder != "little":
        raise ValueError("conversion requires a little-endian host")
    started = time.perf_counter()
    model, out = Path(model_dir), Path(out_path)
    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

    configs = {n: json.loads(_pinned(model / n, d)) for n, d in inventory.CONFIGS.items()}
    config = configs["config.json"]
    check_members("config", config, inventory.ROOT_CONFIG)
    check_members("text_config", config["text_config"], inventory.TEXT_CONFIG)
    check_members("vision_config", config["vision_config"], inventory.VISION_CONFIG)
    resources = {
        "frontend/" + n: _pinned(model / n, d) for n, d in inventory.RESOURCES.items()
    }

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    headers = _headers(model, sorted(set(index.values())))
    if set(headers) != set(index):
        raise ValueError(f"index/header mismatch: {sorted(set(headers) ^ set(index))[:8]}")
    regions = {
        "text": inventory.text_bindings() + [inventory.embedding_binding()],
        "vision": inventory.vision_bindings(),
    }
    consumed: set[str] = set()
    for region, table in regions.items():
        _check_sources(region, table, headers, consumed)
    unexpected = sorted(set(headers) - consumed)
    if unexpected:
        raise ValueError(f"unexpected target tensors: {unexpected[:8]} ({len(unexpected)})")
    sources = {name: (model, entry[0]) for name, entry in headers.items()}
    preflight = {"target_tensors": len(headers), "target_dtypes": Counter(e[1] for e in headers.values())}

    assistant_report = None
    if assistant_dir is not None:
        root = Path(assistant_dir)
        a_configs = {
            n: json.loads(_pinned(root / n, d)) for n, d in inventory.ASSISTANT_CONFIGS.items()
        }
        check_members("assistant config", a_configs["config.json"], inventory.ASSISTANT_CONFIG)
        check_members(
            "assistant dflash_config",
            a_configs["config.json"]["dflash_config"],
            inventory.ASSISTANT_DFLASH_CONFIG,
        )
        a_headers = _headers(root, [inventory.ASSISTANT_FILE])
        regions["assistant"] = inventory.assistant_bindings()
        a_consumed: set[str] = set()
        _check_sources("assistant", regions["assistant"], a_headers, a_consumed)
        unexpected = sorted(set(a_headers) - a_consumed)
        if unexpected:
            raise ValueError(f"unexpected assistant tensors: {unexpected}")
        for name, entry in a_headers.items():
            sources["assistant:" + name] = (root, entry[0])
        preflight["assistant_tensors"] = len(a_headers)
        preflight["assistant_dtypes"] = Counter(e[1] for e in a_headers.values())
        assistant_report = {
            "path": str(root.resolve()),
            "revision": inventory.ASSISTANT_REVISION,
            "dflash_config": a_configs["config.json"]["dflash_config"],
        }

    bound = inventory.bindings(assistant=assistant_dir is not None, vision=vision)
    specs = [ResourceSpec(name, "raw-bytes-v1", len(data)) for name, data in resources.items()]
    specs += [b.spec for b in bound]
    out.parent.mkdir(parents=True, exist_ok=True)

    region_bytes: dict[str, int] = defaultdict(int)
    handles: dict[Path, object] = {}

    def tensors_of(binding):
        values = {}
        for name in binding.sources():
            key = ("assistant:" + name) if binding.region == "assistant" else name
            root, shard = sources[key]
            path = root / shard
            if path not in handles:
                handles[path] = safe_open(path, framework="pt", device="cpu")
            values[name] = handles[path].get_tensor(name)
        return values

    with ArtifactWriter(out, inventory.IDENTITY, specs) as writer:
        for name, data in resources.items():
            writer.write(name, data)
        for i, b in enumerate(bound):
            payload = encode(b, tensors_of(b), device)
            writer.write(b.spec.name, payload)
            region_bytes[b.region] += len(payload)
            if i % 200 == 0:
                print(f"[{i}/{len(bound)}] {b.spec.name}", flush=True)
        objects = writer.objects
    handles.clear()

    report = {
        "identity": {"model_id": inventory.IDENTITY.model_id, "weights_id": inventory.IDENTITY.weights_id},
        "target_key": "muse_glimmer_1_5_30b",
        "recipe_id": "muse_glimmer_1_5_30b-exact-v1",
        "source": {"model_path": str(model.resolve()), "revision": inventory.REVISION},
        "assistant": assistant_report,
        "arguments": {
            "model": str(model),
            "assistant": None if assistant_dir is None else str(assistant_dir),
            "out": str(out),
            "vision": vision,
            "device": str(device),
        },
        "regions": {
            "text": True,
            "vision": vision,
            "assistant": assistant_dir is not None,
        },
        "region_tensor_bytes": dict(region_bytes),
        "source_preflight": preflight,
        "omitted": [] if vision else ["vision"],
        "resources": inventory.RESOURCES,
        "objects": object_statistics(objects),
        "converter": {
            "environment": {
                "device": str(device),
                "python": platform.python_version(),
                "torch": str(torch.__version__),
            }
        },
        "elapsed_seconds": time.perf_counter() - started,
        "artifact": {"path": str(out), "bytes": out.stat().st_size},
    }
    report_path = Path(str(out) + ".conversion.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--assistant", type=Path, help="the DFlash-2 assistant checkpoint")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--without-vision", action="store_true")
    parser.add_argument("--device", default="cuda", help="device for the affine reorder")
    args = parser.parse_args()
    print(
        convert(
            args.model,
            args.out,
            assistant_dir=args.assistant,
            vision=not args.without_vision,
            device=args.device,
        )
    )


if __name__ == "__main__":
    main()
