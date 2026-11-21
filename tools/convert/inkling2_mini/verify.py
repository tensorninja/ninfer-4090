"""Compare native artifact payloads directly to their serialized checkpoint bytes."""

import argparse
import json
import struct
from contextlib import ExitStack
from pathlib import Path

from tools.artifact.container import Artifact

from . import inventory


def verify(model: Path, artifact: Path) -> tuple[int, int]:
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    count, total = 0, 0
    with Artifact(artifact) as stored, ExitStack() as stack:
        if stored.identity != inventory.IDENTITY:
            raise ValueError("expected inkling-2-mini/native")
        names = {obj.name for obj in stored.objects}
        for filename in inventory.RESOURCES:
            name = "frontend/" + filename
            data = (model / filename).read_bytes()
            if bytes(stored.payload(name)) != data:
                raise ValueError(f"{name}: resource mismatch")
            names.remove(name)
            count += 1
            total += len(data)
        optional = {
            region: any(name.startswith(region + "/") for name in names)
            for region in ("vision", "dspark")
        }
        shards = {}
        for b in inventory.bindings():
            if b.region in optional and not optional[b.region]:
                continue
            shard = "mtp.safetensors" if b.region == "dspark" else weight_map[b.source]
            if shard not in shards:
                handle = stack.enter_context((model / shard).open("rb"))
                (length,) = struct.unpack("<Q", handle.read(8))
                shards[shard] = handle, json.loads(handle.read(length)), 8 + length
            handle, header, base = shards[shard]
            start, stop = header[b.source]["data_offsets"]
            name = b.spec.name
            obj = stored.find(name)
            if (obj.format, obj.layout, obj.shape, obj.bytes) != (
                b.spec.format,
                b.spec.layout,
                b.spec.shape,
                stop - start,
            ):
                raise ValueError(f"{name}: descriptor mismatch")
            handle.seek(base + start)
            with stored.payload(obj) as data:
                chunk_size = 4 << 20
                for offset in range(0, len(data), chunk_size):
                    size = min(chunk_size, len(data) - offset)
                    if handle.read(size) != bytes(data[offset : offset + size]):
                        raise ValueError(
                            f"{name}: payload differs within chunk at byte {offset}"
                        )
            names.remove(name)
            count += 1
            total += stop - start
        if names:
            raise ValueError(f"unexpected artifact objects: {sorted(names)}")
    return count, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    count, total = verify(args.model, args.artifact)
    print(f"{count} objects, {total} payload bytes match the checkpoint exactly")
