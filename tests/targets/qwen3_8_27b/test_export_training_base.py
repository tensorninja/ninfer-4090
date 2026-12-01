"""The training-base export decodes, by its documented layout, to the artifact's own decode."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tools.artifact import (
    decode_direct,
    dequantize_row_split,
    row_split_geometry,
    split_row_planes,
)
from tools.convert.qwen3_8_27b.export_training_base import MANIFEST, export
from tools.reference.qwen3_8_27b.bindings import ArtifactBinding

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LAYERS = (0, 3)  # one GDN layer and one full-attention layer
EMBEDDING_ROWS = ((0, 2048), (124_000, 1024), (248_320 - 2048, 2048))


@pytest.fixture(scope="module")
def artifact() -> Path:
    path = Path(
        os.environ.get("NINFER_QWEN3_8_27B_ARTIFACT", PROJECT_ROOT / "out/qwen3_8_27b.ninfer")
    )
    if not path.is_file():
        pytest.skip(f"real Qwen3.8-27B artifact is not available at {path}")
    return path


@pytest.fixture(scope="module")
def exported(artifact: Path, tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("export")
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    export(artifact, checkpoint, root / "base", layers=LAYERS)
    return root / "base"


def _decode(tensors: dict[str, torch.Tensor], bits: int, group: int) -> torch.Tensor:
    """The documented decode, written independently of the exporter's packer."""

    if bits == 8:
        codes = tensors["codes"].to(torch.int32)
    else:
        packed = tensors["codes_low"].to(torch.int32)
        n, half = packed.shape
        unsigned = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, 2 * half)
        width = bits - 4
        if width:
            high = tensors["codes_high"].to(torch.int32)
            position = torch.arange(2 * half) * width
            upper = (high[:, position // 8] >> (position % 8)) & ((1 << width) - 1)
            unsigned = unsigned | (upper << 4)
        codes = torch.where(unsigned >= 1 << (bits - 1), unsigned - (1 << bits), unsigned)
    scales = tensors["scales"].float().repeat_interleave(group, dim=1)
    return (codes.float() * scales).to(torch.bfloat16)


def _artifact_rows(binding: ArtifactBinding, name: str, begin: int, count: int) -> torch.Tensor:
    block = next(t for t in binding.tensors if t.descriptor.name == name)
    geometry = row_split_geometry(block.format, block.shape)
    planes = split_row_planes(binding.payload(block), geometry, begin, count)
    return dequantize_row_split(planes, block.format, (count, block.shape[1]))


def _expected(binding: ArtifactBinding, name: str) -> torch.Tensor:
    """The artifact decode of one exported linear, assembled from the stored objects."""

    layer = int(name.split(".layers.")[1].split(".")[0])
    stored = f"text/layers/{layer}/"
    module = name.split(".")[-1]
    rows = {
        "k_proj": [("attention/query_key", 6144, 1024)],
        "v_proj": [("attention/gate_value", 6144, 1024)],
        "o_proj": [("attention/output", 0, 5120)],
        "in_proj_qkv": [("gdn/query_key", 0, 4096), ("gdn/value_z", 0, 6144)],
        "in_proj_z": [("gdn/value_z", 6144, 6144)],
        "out_proj": [("gdn/output", 0, 5120)],
        "gate_proj": [("mlp/gate_up", 0, 17408)],
        "up_proj": [("mlp/gate_up", 17408, 17408)],
        "down_proj": [("mlp/down", 0, 5120)],
    }
    if module == "q_proj":
        query = _artifact_rows(binding, stored + "attention/query_key", 0, 6144)
        gate = _artifact_rows(binding, stored + "attention/gate_value", 0, 6144)
        return torch.cat(
            (query.reshape(24, 256, -1), gate.reshape(24, 256, -1)), dim=1
        ).reshape(12288, -1)
    return torch.cat(
        [_artifact_rows(binding, stored + part, begin, count) for part, begin, count in rows[module]]
    )


def _load(base: Path, manifest: dict, keys: list[str]) -> dict[str, torch.Tensor]:
    result = {}
    for key in keys:
        with safe_open(str(base / manifest["weight_map"][key]), "pt") as handle:
            result[key] = handle.get_tensor(key)
    return result


def test_export_decodes_bitwise_to_the_artifact(artifact: Path, exported: Path) -> None:
    manifest = json.loads((exported / MANIFEST).read_text())
    assert manifest["source_artifact"]["bytes"] == artifact.stat().st_size
    assert not manifest["complete"]
    codecs = set()
    with ArtifactBinding.open(artifact) as binding:
        for name, spec in manifest["linears"].items():
            planes = _load(exported, manifest, spec["tensors"])
            planes = {key.rsplit(".", 1)[1]: tensor for key, tensor in planes.items()}
            codecs.add(spec["source_format"])
            table = {
                "model.language_model.embed_tokens": "text/token_embedding",
                "lm_head": "text/output_head",
            }.get(name)
            if table is not None:
                assert spec["source"] == table, name
                for begin, count in EMBEDDING_ROWS:
                    window = {key: t[begin : begin + count] for key, t in planes.items()}
                    actual = _decode(window, spec["bits"], spec["group_size"])
                    expected = _artifact_rows(binding, table, begin, count)
                    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), name
                continue
            actual = _decode(planes, spec["bits"], spec["group_size"])
            assert list(actual.shape) == spec["shape"], name
            expected = _expected(binding, name)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), name

        blocks = {t.descriptor.name: t for t in binding.tensors}
        for name, spec in manifest["direct"].items():
            (tensor,) = _load(exported, manifest, [name]).values()
            source = spec["source"].removesuffix(" transposed")
            block = blocks[source]
            stored = decode_direct(binding.payload(block), block.format, block.shape)
            if name.endswith("conv1d.weight"):
                stored = stored.T.reshape(10240, 1, 4)
            assert tensor.dtype == stored.dtype and torch.equal(tensor, stored), name
    assert codecs == {"Q4G64_F16S", "Q5G64_F16S", "W8G32_F16S"}
    # embedding, output head, GDN layer, attention layer
    assert len(manifest["linears"]) == 2 + 6 + 7
