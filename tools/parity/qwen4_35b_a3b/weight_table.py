"""Compare resident Qwen4 weights from weight_table_runner with the training-base export."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from tools.convert.qwen4_35b_a3b.inventory import PLE_TABLE_OBJECT


def export_planes(root: Path, manifest: dict) -> dict:
    planes = {}
    for filename in sorted(set(manifest["weight_map"].values())):
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if manifest["weight_map"].get(key) != filename:
                    raise ValueError(f"unexpected tensor {key} in {filename}")
                tensor = shard.get_tensor(key)
                planes[key] = {
                    "dtype": shard.get_slice(key).get_dtype(),
                    "shape": list(tensor.shape),
                    "pitch": tensor.nbytes // (tensor.shape[0] if tensor.ndim > 1 else 1),
                    "sha256": hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest(),
                }
    table = manifest["ple_table"]
    with (root / table["file"]).open("rb") as records:
        planes[f"{PLE_TABLE_OBJECT}.records"] = {
            "dtype": "U8",
            "shape": [table["shape"][0], table["record_bytes"]],
            "pitch": table["record_bytes"],
            "sha256": hashlib.file_digest(records, "sha256").hexdigest(),
        }
    return planes


def check(dump: dict, root: Path) -> bool:
    manifest = json.loads((root / "qwen4_export.json").read_text())
    if not manifest["complete"] or dump["sha256"] != manifest["source_artifact"]["sha256"]:
        raise ValueError("incomplete export or wrong source artifact fingerprint")
    print(f"source SHA-256 matches: {dump['sha256']}")
    objects = manifest["objects"] | {PLE_TABLE_OBJECT: manifest["ple_table"]}
    expected = export_planes(root, manifest)
    resident = {}
    seen = set()
    errors = []
    for obj in dump["objects"]:
        name = obj["name"]
        if name in seen:
            errors.append(f"duplicate object: {name}")
        seen.add(name)
        if name not in objects:
            errors.append(f"export lacks object: {name}")
        else:
            for field in ("format", "shape"):
                if obj[field] != objects[name][field]:
                    errors.append(f"{name}: wrong {field}: {obj[field]}")
        if obj["mapped"] != (name == PLE_TABLE_OBJECT):
            errors.append(f"{name}: wrong placement")
        end = 0
        for plane in sorted(obj["planes"], key=lambda p: p["offset"]):
            key = f"{name}.{plane['suffix']}" if plane["suffix"] else name
            if key in resident:
                errors.append(f"duplicate plane: {key}")
            resident[key] = plane
            if plane["offset"] < end:
                errors.append(f"{key}: overlapping planes")
            rows = plane["shape"][0] if len(plane["shape"]) > 1 else 1
            end = plane["offset"] + rows * plane["pitch"]
        if end != obj["bytes"]:
            errors.append(f"{name}: incorrect object extent")
    for name in sorted(objects.keys() - seen):
        errors.append(f"table lacks object: {name}")
    matched = 0
    keys = resident.keys() | expected.keys() | manifest["weight_map"].keys()
    for key in sorted(keys):
        if key not in resident:
            errors.append(f"table lacks plane: {key}")
        elif key not in expected:
            errors.append(f"export lacks plane: {key}")
        else:
            wrong = [k for k, v in expected[key].items() if resident[key][k] != v]
            if wrong:
                errors.append(f"{key}: mismatched {', '.join(wrong)}")
            else:
                matched += 1
    for error in errors:
        print(error)
    print(
        f"{len(seen)} resident objects, {len(objects)} exported objects; "
        f"{matched}/{len(keys)} planes matched, {len(keys) - matched} mismatched"
    )
    return not errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    raise SystemExit(not check(json.loads(args.dump.read_text()), args.export))
