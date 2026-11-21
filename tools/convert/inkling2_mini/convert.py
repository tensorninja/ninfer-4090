"""Convert the pinned Inkling 2 Mini checkpoint to a native .ninfer artifact."""

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open

from tools.artifact.container import ArtifactWriter, ResourceSpec

from . import inventory


def _pinned_file(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from revision {inventory.REVISION}")
    return data


def pack_expert(binding, tensor):
    """The native consumer reads these planes in checkpoint order, without swizzling."""
    return _words(tensor)


def _words(tensor):
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


def convert(model_dir, out_path, *, dspark=True, vision=True):
    if sys.byteorder != "little":
        raise ValueError("Inkling conversion requires a little-endian host")
    started = time.perf_counter()
    model, out = Path(model_dir), Path(out_path)
    configs = {
        name: json.loads(_pinned_file(model / name, digest))
        for name, digest in inventory.CONFIGS.items()
    }
    resources = {
        "frontend/" + name: _pinned_file(model / name, digest)
        for name, digest in inventory.RESOURCES.items()
    }
    specs = [
        ResourceSpec(name, "raw-bytes-v1", len(data))
        for name, data in resources.items()
    ]
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    by_shard = defaultdict(set)
    for name, shard in weight_map.items():
        if Path(shard).name != shard or shard == "mtp.safetensors":
            raise ValueError(f"invalid main shard {shard!r}")
        by_shard[shard].add(name)
    enabled = {"text": True, "dspark": dspark, "vision": vision}
    bound, rejected, dtypes = [], [], Counter()
    expected = {(b.region == "dspark", b.source): b for b in inventory.bindings()}
    handles = {}
    with ExitStack() as stack:
        for shard in [*sorted(by_shard), "mtp.safetensors"]:
            handle = stack.enter_context(
                safe_open(model / shard, framework="pt", device="cpu")
            )
            handles[shard] = handle
            names = set(handle.keys())
            draft = shard == "mtp.safetensors"
            if not draft and names != by_shard[shard]:
                raise ValueError(
                    f"{shard}: index/header mismatch: {sorted(names ^ by_shard[shard])}"
                )
            for name in sorted(names):
                binding = expected.pop((draft, name), None)
                ref = {"shard": shard, "source": name}
                tensor = handle.get_slice(name)
                dtype, shape = tensor.get_dtype(), tuple(tensor.get_shape())
                dtypes[dtype] += 1
                if binding is None:
                    rejected.append(
                        {
                            **ref,
                            "reason": "no binding in the registered native inventory",
                        }
                    )
                    continue
                if (dtype, shape) != (binding.source_dtype, binding.source_shape):
                    raise ValueError(
                        f"{name}: expected {binding.source_dtype}{binding.source_shape}, "
                        f"found {dtype}{shape}"
                    )
                if not enabled[binding.region]:
                    rejected.append(
                        {**ref, "reason": f"{binding.region} region omitted by request"}
                    )
                    continue
                bound.append((shard, binding))
        if expected:
            raise ValueError(f"missing registered tensors: {sorted(expected)}")
        region_order = {"text": 0, "dspark": 1, "vision": 2}
        bound.sort(key=lambda item: (region_order[item[1].region], item[1].spec.name))
        specs.extend(b.spec for _, b in bound)
        out.parent.mkdir(parents=True, exist_ok=True)
        with ArtifactWriter(out, inventory.IDENTITY, specs) as writer:
            for name, data in resources.items():
                writer.write(name, data)
            for shard, b in bound:
                source = handles[shard].get_tensor(b.source)
                expert = "/mlp/experts/" in b.spec.name
                writer.write(
                    b.spec.name, pack_expert(b, source) if expert else _words(source)
                )
                del source
    with out.open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    report = {
        "identity": asdict(inventory.IDENTITY),
        "target_key": "inkling2_mini",
        "recipe_id": "inkling2_mini-native-v1",
        "source": {"model_path": str(model.resolve()), "revision": inventory.REVISION},
        "arguments": {"model": str(model), "out": str(out), **enabled},
        "config_summary": configs["config.json"],
        "hf_quant_config": configs["hf_quant_config.json"],
        "source_preflight": {
            "tensors": sum(dtypes.values()),
            "dtypes": dtypes,
            "shards": len(handles),
            "bound": len(bound),
            "rejected": len(rejected),
        },
        "bound": [
            {"shard": shard, "source": b.source, "region": b.region, **asdict(b.spec)}
            for shard, b in bound
        ],
        "rejected": rejected,
        "resources": inventory.RESOURCES,
        "objects": {
            "count": len(specs),
            "resources": len(resources),
            "tensors": len(bound),
            "formats": Counter(b.spec.format for _, b in bound),
            "layouts": Counter(b.spec.layout for _, b in bound),
        },
        "converter": {
            "environment": {
                "device": "cpu",
                "python": platform.python_version(),
                "torch": str(torch.__version__),
            }
        },
        "elapsed_seconds": time.perf_counter() - started,
        "artifact": {"path": str(out), "bytes": out.stat().st_size, "sha256": sha256},
    }
    report_path = Path(str(out) + ".conversion.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--without-dspark", action="store_true")
    parser.add_argument("--without-vision", action="store_true")
    args = parser.parse_args()
    print(
        convert(
            args.model,
            args.out,
            dspark=not args.without_dspark,
            vision=not args.without_vision,
        )
    )


if __name__ == "__main__":
    main()
