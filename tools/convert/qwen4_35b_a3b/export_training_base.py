"""Export the text model of a Qwen4-35B-A3B ``.ninfer`` artifact as a quantized training base.

    python3 -m tools.convert.qwen4_35b_a3b.export_training_base \
        --artifact /volume/models/qwen4_35b_a3b.v4.ninfer \
        --checkpoint /volume/models/Qwen4-35B-A3B --out DIR

An adapter trained against the BF16 checkpoint learns corrections to weights the engine does not
serve. This export carries the served weights: every stored value comes from the artifact, split
into plain integer planes that a trainer decodes on the device without this repository.

The output directory holds:

* ``config.json``, copied from the BF16 checkpoint directory (``--checkpoint``);
* the artifact's frontend resources ``tokenizer.json``, ``tokenizer_config.json`` and
  ``generation_config.json``, byte for byte, and the checkpoint's native chat encoder
  ``encoding_qwen4.py`` with the ``tiktoken.model`` ranks its segment tokenizer reads, byte for
  byte (the engine's frontend reimplements that encoder; it is not an artifact object);
* ``model-NNNNN.safetensors`` shards with every Text object except the n-gram table;
* ``ple_table.records``: the n-gram table's ``row-record-k128-v1`` bytes, unchanged;
* ``qwen4_export.json``: the format, the source artifact's identity, byte size and SHA-256, every
  object with its shape, format and tensors, the weight map and each file's SHA-256.

Tensor names are the artifact's object names (``text/layers/3/attention/output`` ...), so the fused
row orders of the artifact reference (Section 3.3) hold unchanged: QSA
``query_key_gate_value_index`` is ``[query 4096 | key 512 | gate 4096 | value 512 | index query 512
| index key 128]`` with query and gate head-major, GDN ``query_key_value_z`` is ``[q,k,v,z]``,
``a_b_projection`` is ``[a,b]``, ``router_shared_gate`` is the router then the shared gate, and
``shared_gate_up`` is ``[gate,up]``. Convolutions stay tap-major ``[4,8192]``. There is no MTP
layer and no Vision tower.

A ``BF16`` or ``FP32`` object is one tensor under its own name, in its own dtype. A quantized
object ``P`` of logical shape ``[N, K]`` becomes planes under ``P``:

* ``W8G32_F16S``: ``P.codes`` int8 ``[N, K]``, ``P.scales`` float16 ``[N, K / 32]``;
* ``Q5G64_F16S`` and ``Q6G64_F16S``: ``P.codes_low`` uint8 ``[N, K / 2]`` (bits 0-3 of column ``2j``
  in the low nibble of byte ``j``, of column ``2j + 1`` in the high nibble), ``P.codes_high`` uint8
  ``[N, K * (bits - 4) / 8]`` (the ``w = bits - 4`` upper bits of column ``c`` at bit positions
  ``[c * w, c * w + w)`` of the row's little-endian bit stream) and ``P.scales`` float16
  ``[N, K / 64]``. The unsigned code ``u = low | (high << 4)`` is two's-complement: the code is
  ``u - 2**bits`` when ``u >= 2**(bits - 1)``;
* every row-split codec decodes as ``W[n, k] = fp32(code[n, k]) * fp32(scales[n, k // G])``;
* ``NL4B256_F16S`` (routed gate/up): ``P.codes`` uint8 ``[N, K / 2]`` of 4-bit codebook indices in
  the same nibble order, and ``P.records`` uint8 ``[N, K / 256, 8]``, one record per 256 columns:
  bytes 0-1 the binary16 super-scale ``d``, bytes 2-7 a little-endian 48-bit word holding eight
  6-bit fields, field ``s`` at bits ``[6s, 6s + 6)``; sub-block ``s`` (columns ``32s .. 32s + 31`` of
  the block) has the signed sub-scale ``ls = field - 32``. The value is
  ``W[n, k] = fp32(d) * ls * codebook[c]`` with the codebook
  ``(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)``.

Every product above is exact in FP32. Routed gate/up ``[262144, 2048]`` holds expert ``e``'s gate
rows at ``e*1024 + [0,512)`` and up rows at ``e*1024 + [512,1024)``; routed down ``[524288, 512]``
holds expert ``e`` at ``e*2048 + [0,2048)``.

``ple_table.records`` is ``[160003584, 68]`` bytes for ``Q4G64_F16S``: 64 code bytes (128 signed
4-bit codes, column ``2j`` in the low nibble) then two binary16 scales, one per 64 columns
(``W8G32_F16S``: 128 int8 codes then four scales, 136 bytes). Row ``r`` is n-gram table row ``r``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from tools.artifact.container import Artifact
from tools.artifact.layouts import (
    decode_row_records,
    decode_row_split_codes,
    decode_superblock_words,
    row_record_bytes,
    row_split_geometry,
    superblock_geometry,
)
from tools.artifact.numeric import QuantFormat, SuperBlockFormat, get_format
from tools.convert.qwen4_35b_a3b import inventory

FORMAT = "ninfer-qwen4-export"
FORMAT_VERSION = 1
MANIFEST = "qwen4_export.json"
TABLE_FILE = "ple_table.records"
SHARD_BYTES = 4 << 30
RESOURCES = {
    "frontend/tokenizer.json": "tokenizer.json",
    "frontend/tokenizer_config.json": "tokenizer_config.json",
    "frontend/generation_config.json": "generation_config.json",
}
ENCODER_FILES = ("encoding_qwen4.py", "tiktoken.model")
_DTYPES = {"BF16": torch.bfloat16, "FP32": torch.float32}


def _bytes(view: memoryview) -> torch.Tensor:
    return torch.frombuffer(bytearray(view), dtype=torch.uint8)


def planes(artifact: Artifact, name: str) -> dict[str, torch.Tensor]:
    """The documented planes of one tensor object, suffix (empty for a direct tensor) to tensor."""

    obj = artifact.find(name)
    raw = _bytes(artifact.payload(obj))
    if obj.format in _DTYPES:
        return {"": raw.view(_DTYPES[obj.format]).reshape(obj.shape).clone()}
    spec = get_format(obj.format)
    if isinstance(spec, SuperBlockFormat):
        g = superblock_geometry(spec, obj.shape)
        return {
            "codes": raw[: g.code_bytes].reshape(g.n, g.code_row_bytes).clone(),
            "records": raw[g.scale_offset : g.scale_offset + g.scale_bytes]
            .reshape(g.n, g.blocks_per_row, 8)
            .clone(),
        }
    if not isinstance(spec, QuantFormat):
        raise ValueError(f"{name}: unexpected format {obj.format}")
    g = row_split_geometry(spec, obj.shape)
    if g.k_pad != g.k:
        raise ValueError(f"{name}: K {g.k} is not a multiple of 128")
    base = raw[g.base_offset : g.base_offset + g.base_bytes].reshape(g.n, g.base_row_bytes)
    scales = raw[g.scale_offset : g.scale_offset + g.scale_bytes].view(torch.float16)
    scales = scales.reshape(g.n, g.groups_per_row).clone()
    if spec.bits == 8:
        return {"codes": base.view(torch.int8).clone(), "scales": scales}
    out = {"codes_low": base.clone()}
    if g.high_bytes:
        out["codes_high"] = raw[g.high_offset : g.high_offset + g.high_bytes].reshape(
            g.n, g.high_row_bytes
        ).clone()
    out["scales"] = scales
    return out


def _unpack(tensors: dict[str, torch.Tensor], spec) -> tuple[torch.Tensor, ...]:
    """Re-derive the decoder's words from the planes, as a trainer reads them."""

    if isinstance(spec, SuperBlockFormat):
        codes = tensors["codes"].to(torch.int32)
        indices = torch.stack((codes & 15, codes >> 4), -1).reshape(codes.shape[0], -1)
        records = tensors["records"]
        d = records[..., :2].contiguous().view(torch.float16).reshape(records.shape[0], -1)
        word = sum(records[..., 2 + i].to(torch.int64) << (8 * i) for i in range(6))
        fields = torch.stack([(word >> (6 * s)) & 63 for s in range(8)], -1)
        return indices, (fields + spec.sub_min).reshape(records.shape[0], -1).to(torch.int32), d
    if spec.bits == 8:
        return tensors["codes"].to(torch.int32), tensors["scales"]
    low = tensors["codes_low"].to(torch.int32)
    unsigned = torch.stack((low & 15, low >> 4), -1).reshape(low.shape[0], -1)
    width = spec.bits - 4
    high = tensors["codes_high"].to(torch.int32)
    per_byte = 8 // width
    upper = torch.stack(
        [(high >> (i * width)) & ((1 << width) - 1) for i in range(per_byte)], -1
    ).reshape(high.shape[0], -1)
    unsigned = unsigned | (upper << 4)
    return unsigned - ((unsigned >> (spec.bits - 1)) << spec.bits), tensors["scales"]


def check(artifact: Artifact, name: str, tensors: dict[str, torch.Tensor]) -> None:
    """The planes decode to exactly the words the artifact's own decoders read."""

    obj = artifact.find(name)
    if obj.format in _DTYPES:
        return
    spec = get_format(obj.format)
    payload = artifact.payload(obj)
    mine = _unpack(tensors, spec)
    if isinstance(spec, SuperBlockFormat):
        codes, subs, scales = decode_superblock_words(payload, spec, obj.shape)
        reference = (codes.to(torch.int32), subs, scales)
    else:
        scales, codes = decode_row_split_codes(payload, spec, obj.shape)
        reference = (codes.reshape(obj.shape).to(torch.int32), scales)
    for a, b in zip(mine, reference, strict=True):
        if not torch.equal(a.view(torch.int16) if a.dtype == torch.float16 else a,
                           b.view(torch.int16) if b.dtype == torch.float16 else b):
            raise ValueError(f"{name}: exported planes do not decode to the artifact's words")


def text_objects(artifact: Artifact) -> list[str]:
    names = [
        spec.name
        for spec in inventory.TEXT_CORE_TENSOR_SPECS
        if spec.name.startswith("text/") and spec.name != inventory.PLE_TABLE_OBJECT
    ]
    for name in names:
        artifact.find(name)
    return names


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def export(artifact_path: Path, checkpoint: Path, out: Path, *, verify: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    shutil.copyfile(checkpoint / "config.json", out / "config.json")
    for file_name in ENCODER_FILES:
        shutil.copyfile(checkpoint / file_name, out / file_name)
    objects, weight_map, files = {}, {}, {}
    shard: dict[str, torch.Tensor] = {}
    shard_bytes = 0

    def flush() -> None:
        nonlocal shard, shard_bytes
        if not shard:
            return
        file_name = f"model-{len(files) + 1:05d}.safetensors"
        save_file(shard, str(out / file_name), metadata={"format": FORMAT})
        files[file_name] = {"bytes": (out / file_name).stat().st_size,
                            "sha256": _sha256(out / file_name)}
        weight_map.update({key: file_name for key in shard})
        shard, shard_bytes = {}, 0

    # Every plane and payload view borrows the artifact's mapping; they live only in this
    # function's frame so the mapping can close once it returns.
    def write(artifact: Artifact) -> dict:
        nonlocal shard_bytes
        for name in text_objects(artifact):
            obj = artifact.find(name)
            tensors = planes(artifact, name)
            if verify:
                check(artifact, name, tensors)
            keys = {suffix: f"{name}.{suffix}" if suffix else name for suffix in tensors}
            objects[name] = {
                "shape": list(obj.shape),
                "format": obj.format,
                "layout": obj.layout,
                "tensors": sorted(keys.values()),
            }
            for suffix, tensor in tensors.items():
                shard[keys[suffix]] = tensor
                shard_bytes += tensor.numel() * tensor.element_size()
            if shard_bytes >= SHARD_BYTES:
                flush()
        flush()
        for resource, file_name in RESOURCES.items():
            (out / file_name).write_bytes(bytes(artifact.payload(resource)))
        table = artifact.find(inventory.PLE_TABLE_OBJECT)
        record = row_record_bytes(table.format)
        payload = artifact.payload(table)
        with (out / TABLE_FILE).open("wb") as handle:
            for begin in range(0, table.bytes, 256 << 20):
                handle.write(payload[begin : begin + (256 << 20)])
        if verify:
            sample = np.random.default_rng(0).integers(0, table.shape[0], 4096)
            stored = np.memmap(out / TABLE_FILE, dtype=np.uint8, mode="r").reshape(-1, record)
            codes, scales = decode_row_records(
                np.ascontiguousarray(stored[sample]).tobytes(), table.format,
                (len(sample), table.shape[1]),
            )
            whole = np.frombuffer(payload, dtype=np.uint8).reshape(-1, record)
            ref_codes, ref_scales = decode_row_records(
                np.ascontiguousarray(whole[sample]).tobytes(), table.format,
                (len(sample), table.shape[1]),
            )
            if not (torch.equal(codes, ref_codes) and torch.equal(scales.view(torch.int16),
                                                                    ref_scales.view(torch.int16))):
                raise ValueError("ple_table.records differs from the artifact")
        files[TABLE_FILE] = {"bytes": table.bytes, "sha256": _sha256(out / TABLE_FILE)}
        return {"shape": list(table.shape), "format": table.format,
                "layout": table.layout, "record_bytes": record, "file": TABLE_FILE}

    with Artifact.open(artifact_path) as artifact:
        identity = artifact.identity
        table_entry = write(artifact)

    for file_name in (*RESOURCES.values(), *ENCODER_FILES, "config.json"):
        files[file_name] = {"bytes": (out / file_name).stat().st_size,
                            "sha256": _sha256(out / file_name)}
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "source_artifact": {
            "model_id": identity.model_id,
            "weights_id": identity.weights_id,
            "bytes": artifact_path.stat().st_size,
            "sha256": _sha256(artifact_path),
        },
        "complete": True,
        "decode": "see tools/convert/qwen4_35b_a3b/export_training_base.py",
        "objects": objects,
        "ple_table": table_entry,
        "weight_map": dict(sorted(weight_map.items())),
        "files": files,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--artifact", required=True, type=Path, help="Qwen4-35B-A3B .ninfer")
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="checkpoint directory: config.json and the native chat encoder")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--no-verify", action="store_true",
                        help="skip decoding every plane against the artifact's decoders")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    for file_name in ("config.json", *ENCODER_FILES):
        if not (args.checkpoint / file_name).is_file():
            parser.error(f"{args.checkpoint} holds no {file_name}")
    manifest = export(args.artifact, args.checkpoint, args.out, verify=not args.no_verify)
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(f"wrote {args.out}: {len(manifest['objects'])} objects and the n-gram table, "
          f"{total / 2**30:.2f} GiB in {len(manifest['files'])} files, {manifest['seconds']}s")


if __name__ == "__main__":
    main()
