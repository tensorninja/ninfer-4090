"""Export the text backbone of a Qwen3.8-27B ``.ninfer`` artifact as a quantized training base.

    python3 -m tools.convert.qwen3_8_27b.export_training_base \
        --artifact models/qwen3_8_27b.ninfer --checkpoint /path/to/Qwen3.8-27B \
        --out models/qwen3_8_27b.training-base

An adapter trained against the BF16 checkpoint, or against another quantization of it, learns
corrections to weights the engine does not serve. This export carries the served weights instead:
every stored value comes from the artifact, so a trainer that decodes it as described here computes
on exactly the weights the reference evaluator (``tools/reference/qwen3_8_27b``) decodes.

The output directory holds:

* ``config.json``, copied from the BF16 checkpoint directory (``--checkpoint``);
* the artifact's frontend resources (``tokenizer.json``, ``tokenizer_config.json``,
  ``chat_template.jinja``, ``generation_config.json``), byte for byte;
* ``model-NNNNN.safetensors`` shards;
* ``groupwise_int.json``: the format, the source artifact's identity, byte size and SHA-256, every
  tensor with its source object, the weight map, and each shard's SHA-256.

The export holds the text model: the token embedding, the 64 decoder layers, the final norm and the
output head (``lm_head``). The embedding and the head are the artifact's own tables, so an adapter
that trains ``embed_tokens`` or ``lm_head`` corrects the tables the engine serves. There is no MTP
layer or Vision tower.

Tensor names are the Hugging Face names under ``model.language_model``, with ``lm_head`` at the top
level as in the checkpoint. A parameter the artifact stores directly (norms,
``linear_attn.A_log``/``dt_bias``, ``conv1d``, ``in_proj_a``/``in_proj_b``) keeps its name and the
artifact's dtype: BF16, or FP32 for ``A_log`` and ``dt_bias``. ``conv1d`` returns to the
checkpoint's ``[10240, 1, 4]`` shape.

A quantized linear ``P.weight`` of logical shape ``[N, K]`` is replaced by integer codes and
scales under ``P``:

* ``P.scales``: float16 ``[N, K / G]``, one scale per group of ``G`` consecutive inputs in a row;
* for ``bits`` 4, 5 and 6, ``P.codes_low``: uint8 ``[N, K / 2]``. Byte ``j`` of a row holds bits
  0-3 of the code at column ``2j`` in its low nibble and of column ``2j + 1`` in its high nibble;
* for ``bits`` 5 and 6, ``P.codes_high``: uint8 ``[N, K * (bits - 4) / 8]``. The ``w = bits - 4``
  upper bits of column ``c`` occupy bit positions ``[c * w, c * w + w)`` of the row's
  little-endian bit stream, so a byte holds ``8 / w`` consecutive columns, the lowest column in
  the lowest bits;
* for ``bits`` 8, ``P.codes``: int8 ``[N, K]``, the code itself.

The unsigned code ``u = low | (high << 4)`` is a ``bits``-bit two's-complement integer: the code is
``u - 2**bits`` when ``u >= 2**(bits - 1)``. The weight is
``W[n, k] = bf16(fp32(code[n, k]) * fp32(scales[n, k // G]))``. That product is exact in FP32,
so a decoder agrees with the reference decode bit for bit. The token embedding
(``embed_tokens``) is a quantized table in the same form; look up rows, then decode them. The output
head (``lm_head``) is a quantized linear like any other.

``groupwise_int.json`` gives ``bits``, ``group_size`` and the code range of every quantized tensor.
The artifact stores the Q4 and Q5 codecs with ``G = 64`` and W8 with ``G = 32``. The artifact's
fused objects split back into checkpoint names, exactly, because groups never cross rows. A
checkpoint tensor assembled from a Q4 and a Q5 object (``q_proj``, ``in_proj_qkv``) is stored
with 5-bit codes: every Q4 code is also a 5-bit code, and the scales are unchanged.

* ``attention/query_key`` becomes ``q``/``k``, and ``attention/gate_value`` becomes ``gate``/``v``.
  ``q_proj`` re-interleaves ``q`` and ``gate`` per head, 256 rows each, as in the checkpoint;
* ``gdn/query_key`` with the value rows of ``gdn/value_z`` is ``in_proj_qkv``, and the rest of
  ``value_z`` is ``in_proj_z``;
* ``mlp/gate_up`` becomes ``gate_proj`` and ``up_proj``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.artifact import (
    QuantFormat,
    decode_direct,
    decode_row_split_codes,
    get_format,
    row_split_geometry,
)
from tools.reference.qwen3_8_27b.bindings import (
    FULL_ATTENTION_LAYERS,
    ArtifactBinding,
    PhysicalBlock,
)

FORMAT = "ninfer-groupwise-int-export"
FORMAT_VERSION = 1
MANIFEST = "groupwise_int.json"
HEADS = 24
HEAD_DIM = 256
SHARD_BYTES = 4 << 30


@dataclass(frozen=True, slots=True)
class Quantized:
    """Signed codes ``[N, K]`` (int8) with their float16 group scales ``[N, K / G]``."""

    codes: torch.Tensor
    scales: torch.Tensor
    format: QuantFormat
    source: str

    def rows(self, begin: int, end: int) -> Quantized:
        return Quantized(
            self.codes[begin:end], self.scales[begin:end], self.format,
            f"{self.source}[{begin}:{end}]",
        )


@dataclass(frozen=True, slots=True)
class Direct:
    tensor: torch.Tensor
    source: str


def _quantized(binding: ArtifactBinding, block: PhysicalBlock) -> Quantized:
    geometry = row_split_geometry(block.format, block.shape)
    if geometry.k_pad != geometry.k:
        raise ValueError(f"{block.descriptor.name}: K {geometry.k} is not a multiple of 128")
    scales, codes = decode_row_split_codes(binding.payload(block), block.format, block.shape)
    return Quantized(
        codes.reshape(geometry.n, geometry.k), scales.contiguous(), get_format(block.format),
        block.descriptor.name,
    )


def _direct(binding: ArtifactBinding, block: PhysicalBlock) -> Direct:
    tensor = decode_direct(binding.payload(block), block.format, block.shape).clone()
    return Direct(tensor, block.descriptor.name)


def pack(q: Quantized) -> dict[str, torch.Tensor]:
    """The documented code planes of ``q``, suffix to tensor."""

    bits = q.format.bits
    if bits == 8:
        return {"codes": q.codes.contiguous(), "scales": q.scales}
    unsigned = (q.codes.to(torch.int16) & ((1 << bits) - 1)).to(torch.uint8)
    low = unsigned & 0x0F
    planes = {"codes_low": (low[:, 0::2] | (low[:, 1::2] << 4)).contiguous()}
    width = bits - 4
    if width:
        per_byte = 8 // width
        high = unsigned >> 4
        packed = torch.zeros((high.shape[0], high.shape[1] // per_byte), dtype=torch.uint8)
        for index in range(per_byte):
            packed |= high[:, index::per_byte] << (index * width)
        planes["codes_high"] = packed
    planes["scales"] = q.scales
    return planes


def _common_format(first: Quantized, second: Quantized) -> QuantFormat:
    """The wider of two codecs with one group size: a narrower code is a value of the wider one."""

    if first.format.group_size != second.format.group_size:
        raise ValueError(f"{first.source} and {second.source} use different group sizes")
    return max(first.format, second.format, key=lambda spec: spec.bits)


def _interleave_heads(query: Quantized, gate: Quantized) -> Quantized:
    def merge(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (a.reshape(HEADS, HEAD_DIM, -1), b.reshape(HEADS, HEAD_DIM, -1)), dim=1
        ).reshape(HEADS * 2 * HEAD_DIM, -1)

    return Quantized(
        merge(query.codes, gate.codes), merge(query.scales, gate.scales),
        _common_format(query, gate),
        f"{query.source} and {gate.source} interleaved per head",
    )


def _concat(first: Quantized, second: Quantized) -> Quantized:
    return Quantized(
        torch.cat((first.codes, second.codes)), torch.cat((first.scales, second.scales)),
        _common_format(first, second), f"{first.source} then {second.source}",
    )


def text_tensors(
    binding: ArtifactBinding,
    layers: Iterable[int] | None = None,
    *,
    embedding: bool = True,
    output_head: bool = True,
) -> Iterator[tuple[str, Quantized | Direct]]:
    """Every exported parameter as ``(name, value)``. A quantized linear is named by its module
    prefix, a direct tensor by its parameter name."""

    text = binding.text
    root = "model.language_model."
    if embedding:
        yield root + "embed_tokens", _quantized(binding, text.token_embedding)
    if output_head:
        yield "lm_head", _quantized(binding, text.output_head)
    for index in range(64) if layers is None else layers:
        layer = text.layers[index]
        prefix = f"{root}layers.{index}."
        yield prefix + "input_layernorm.weight", _direct(binding, layer.input_norm)
        if index in FULL_ATTENTION_LAYERS:
            attention = layer.attention
            query_key = _quantized(binding, attention.query_key)
            gate_value = _quantized(binding, attention.gate_value)
            yield prefix + "self_attn.q_proj", _interleave_heads(
                query_key.rows(0, 6144), gate_value.rows(0, 6144)
            )
            yield prefix + "self_attn.k_proj", query_key.rows(6144, 7168)
            yield prefix + "self_attn.v_proj", gate_value.rows(6144, 7168)
            yield prefix + "self_attn.q_norm.weight", _direct(binding, attention.query_norm)
            yield prefix + "self_attn.k_norm.weight", _direct(binding, attention.key_norm)
            yield prefix + "self_attn.o_proj", _quantized(binding, attention.output)
        else:
            gdn = layer.gdn
            value_z = _quantized(binding, gdn.value_z)
            yield prefix + "linear_attn.in_proj_qkv", _concat(
                _quantized(binding, gdn.query_key), value_z.rows(0, 6144)
            )
            yield prefix + "linear_attn.in_proj_z", value_z.rows(6144, 12288)
            yield prefix + "linear_attn.in_proj_a.weight", _direct(binding, gdn.a_projection)
            yield prefix + "linear_attn.in_proj_b.weight", _direct(binding, gdn.b_projection)
            stored = _direct(binding, gdn.convolution_storage)
            yield prefix + "linear_attn.conv1d.weight", Direct(
                stored.tensor.T.contiguous().reshape(10240, 1, 4), stored.source + " transposed"
            )
            yield prefix + "linear_attn.A_log", _direct(binding, gdn.a_log)
            yield prefix + "linear_attn.dt_bias", _direct(binding, gdn.dt_bias)
            yield prefix + "linear_attn.norm.weight", _direct(binding, gdn.norm)
            yield prefix + "linear_attn.out_proj", _quantized(binding, gdn.output)
        yield prefix + "post_attention_layernorm.weight", _direct(binding, layer.post_attention_norm)
        gate_up = _quantized(binding, layer.mlp.gate_up)
        yield prefix + "mlp.gate_proj", gate_up.rows(0, 17408)
        yield prefix + "mlp.up_proj", gate_up.rows(17408, 34816)
        yield prefix + "mlp.down_proj", _quantized(binding, layer.mlp.down)
    if layers is None:
        yield root + "norm.weight", _direct(binding, text.final_norm)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def export(
    artifact: Path,
    checkpoint: Path,
    out: Path,
    *,
    layers: Iterable[int] | None = None,
    embedding: bool = True,
    output_head: bool = True,
) -> dict:
    """Write the export into the new directory ``out``; returns its manifest. ``layers``,
    ``embedding`` and ``output_head`` select a partial export (the final norm comes only with every
    layer)."""

    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(checkpoint / "config.json", out / "config.json")
    started = time.perf_counter()
    linears, direct, weight_map, files = {}, {}, {}, {}
    shard: dict[str, torch.Tensor] = {}
    shard_bytes = 0

    def flush() -> None:
        nonlocal shard, shard_bytes
        if not shard:
            return
        name = f"model-{len(files) + 1:05d}.safetensors"
        save_file(shard, str(out / name), metadata={"format": FORMAT})
        files[name] = {"bytes": (out / name).stat().st_size, "sha256": _sha256(out / name)}
        for key in shard:
            weight_map[key] = name
        shard, shard_bytes = {}, 0

    with ArtifactBinding.open(artifact) as binding:
        identity = binding.identity
        for name, value in text_tensors(
            binding, layers, embedding=embedding, output_head=output_head
        ):
            if isinstance(value, Quantized):
                planes = pack(value)
                spec = value.format
                linears[name] = {
                    "shape": list(value.codes.shape),
                    "bits": spec.bits,
                    "group_size": spec.group_size,
                    "code_min": spec.qmin,
                    "code_max": spec.qmax,
                    "source_format": spec.name,
                    "source": value.source,
                    "tensors": sorted(f"{name}.{suffix}" for suffix in planes),
                }
                tensors = {f"{name}.{suffix}": tensor for suffix, tensor in planes.items()}
            else:
                direct[name] = {
                    "shape": list(value.tensor.shape),
                    "dtype": str(value.tensor.dtype).removeprefix("torch."),
                    "source": value.source,
                }
                tensors = {name: value.tensor}
            for key, tensor in tensors.items():
                shard[key] = tensor
                shard_bytes += tensor.numel() * tensor.element_size()
            if shard_bytes >= SHARD_BYTES:
                flush()
        flush()
        frontend = binding.frontend
        for resource, file_name in (
            (frontend.tokenizer_json, "tokenizer.json"),
            (frontend.tokenizer_config_json, "tokenizer_config.json"),
            (frontend.chat_template_jinja, "chat_template.jinja"),
            (frontend.generation_config_json, "generation_config.json"),
        ):
            (out / file_name).write_bytes(binding.resource_bytes(resource))

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "source_artifact": {
            "model_id": identity.model_id,
            "weights_id": identity.weights_id,
            "bytes": artifact.stat().st_size,
            "sha256": _sha256(artifact),
        },
        "complete": layers is None and embedding and output_head,
        "decode": "W[n, k] = bf16(fp32(code[n, k]) * fp32(scales[n, k // group_size])); "
        "see tools/convert/qwen3_8_27b/export_training_base.py",
        "linears": linears,
        "direct": direct,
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
    parser.add_argument("--artifact", required=True, type=Path, help="Qwen3.8-27B .ninfer artifact")
    parser.add_argument(
        "--checkpoint", required=True, type=Path,
        help="the BF16 checkpoint directory whose config.json is copied",
    )
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    if not (args.checkpoint / "config.json").is_file():
        parser.error(f"{args.checkpoint} holds no config.json")
    manifest = export(args.artifact, args.checkpoint, args.out)
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(
        f"wrote {args.out}: {len(manifest['linears'])} quantized and {len(manifest['direct'])} "
        f"direct tensors, {total / 2**30:.2f} GiB in {len(manifest['files'])} shards, "
        f"{manifest['seconds']}s"
    )


if __name__ == "__main__":
    main()
