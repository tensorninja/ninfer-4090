"""The embedding head a converter adds to a LoRA adapter (``--embedding-head``).

The trainer hands off ``embedding_head.safetensors``: FP32 or BF16 tensors ``weight`` [D, hidden]
and ``bias`` [D], with string metadata describing the layout the head was trained on.  The head is
rounded to BF16 and stored as ``embedding/head/weight`` and ``embedding/head/bias``; its metadata
is validated against the target's hidden size, D envelope, readout and pooling token and stored
as the ``embedding/metadata`` JSON resource the engine reads (``src/runtime/lora/bank.cpp``).
The readout names the hidden state the head reads: ``final_norm`` on Qwen3.8 and Inkling,
``final_mixer`` on Qwen4.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from tools.artifact.container import RAW_BYTES_V1, ResourceSpec, TensorSpec

HEAD_FILE = "embedding_head.safetensors"
HANDOFF_FORMAT = "embedding-head"
HANDOFF_FORMAT_VERSION = "1"

FORMAT = "ninfer-embedding-head"
FORMAT_VERSION = 1
ESCAPE = "kev-v1"
WEIGHT_OBJECT = "embedding/head/weight"
BIAS_OBJECT = "embedding/head/bias"
METADATA_OBJECT = "embedding/metadata"
MAXIMUM_MATRYOSHKA_DIMS = 16
METADATA_KEYS = frozenset(
    {
        "format",
        "format_version",
        "embedding_dim",
        "hidden_size",
        "matryoshka_dims",
        "readout",
        "pooling_token",
        "escape",
        "default_instruction",
        "max_item_tokens",
        "description",
        "release_date",
        "base_model",
    }
)


@dataclass(frozen=True, slots=True)
class EmbeddingHead:
    """A validated embedding head: BF16 tensors by object name and the metadata resource."""

    tensors: dict[str, torch.Tensor]
    metadata: dict[str, object]
    source: Path

    def metadata_bytes(self) -> bytes:
        return json.dumps(
            self.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    def specs(self) -> tuple[TensorSpec | ResourceSpec, ...]:
        """The head's container objects, in the order the converter writes them."""

        return (
            *(
                TensorSpec(name, tuple(tensor.shape), "BF16", "contiguous-le-v1")
                for name, tensor in self.tensors.items()
            ),
            ResourceSpec(METADATA_OBJECT, RAW_BYTES_V1, len(self.metadata_bytes())),
        )


def _release_date(value: str) -> str:
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError:
        parsed = None
    if parsed is None or parsed.isoformat() != value:
        raise ValueError(f"embedding head release date {value!r} is not a YYYY-MM-DD calendar date")
    return value


def load_embedding_head(
    path: Path,
    *,
    hidden: int,
    max_dim: int,
    readout: str,
    pooling_token: str,
    description: str | None = None,
    release_date: str | None = None,
) -> EmbeddingHead:
    """Read and validate the trainer's ``embedding_head.safetensors`` for one target."""

    if path.name != HEAD_FILE:
        raise ValueError(f"--embedding-head must name a {HEAD_FILE} file, not {path.name!r}")
    if not path.is_file():
        raise ValueError(f"{path} is missing")
    with safe_open(str(path), framework="pt") as handle:
        header = dict(handle.metadata() or {})
        stored = {key: handle.get_tensor(key) for key in handle.keys()}

    def field(name: str) -> str:
        if name not in header:
            raise ValueError(f"{path} metadata lacks {name!r}")
        return header[name]

    if field("format") != HANDOFF_FORMAT or field("format_version") != HANDOFF_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {HANDOFF_FORMAT} version {HANDOFF_FORMAT_VERSION} file")
    if set(stored) != {"weight", "bias"}:
        raise ValueError(f"{path} holds tensors {sorted(stored)}; an embedding head holds "
                         "exactly ['bias', 'weight']")
    dim = int(field("embedding_dim"))
    if not 1 <= dim <= max_dim:
        raise ValueError(f"embedding_dim {dim} is outside [1, {max_dim}]")
    if int(field("hidden_size")) != hidden:
        raise ValueError(f"hidden_size {field('hidden_size')} is not {hidden}")
    if field("readout") != readout:
        raise ValueError(f"readout {field('readout')!r} is not {readout!r}")
    if field("escape") != ESCAPE:
        raise ValueError(f"escape {field('escape')!r} is not {ESCAPE!r}")
    if field("pooling_token") != pooling_token:
        raise ValueError(f"pooling_token {field('pooling_token')!r} is not {pooling_token!r}")
    widths = json.loads(field("matryoshka_dims"))
    if (
        not isinstance(widths, list)
        or not 1 <= len(widths) <= MAXIMUM_MATRYOSHKA_DIMS
        or any(type(width) is not int or width < 1 for width in widths)
        or any(b <= a for a, b in zip(widths, widths[1:]))
        or widths[-1] != dim
    ):
        raise ValueError(
            f"matryoshka_dims {widths} must be 1 to {MAXIMUM_MATRYOSHKA_DIMS} strictly ascending "
            "positive widths ending at embedding_dim"
        )
    max_item_tokens = int(field("max_item_tokens"))
    if not 2 <= max_item_tokens < 2**31:
        raise ValueError(f"max_item_tokens {max_item_tokens} is not an int32 of at least 2")

    date = release_date if release_date is not None else header.get("release_date", "")
    if not date:
        date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    metadata: dict[str, object] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "embedding_dim": dim,
        "hidden_size": hidden,
        "matryoshka_dims": widths,
        "readout": readout,
        "pooling_token": pooling_token,
        "escape": ESCAPE,
        "default_instruction": field("default_instruction"),
        "max_item_tokens": max_item_tokens,
        "description": description if description is not None else header.get("description", ""),
        "release_date": _release_date(date),
        "base_model": header.get("base_model", ""),
    }
    if set(metadata) != METADATA_KEYS:
        raise AssertionError("embedding metadata disagrees with the registered member set")

    tensors: dict[str, torch.Tensor] = {}
    for key, name, shape in (
        ("weight", WEIGHT_OBJECT, (dim, hidden)),
        ("bias", BIAS_OBJECT, (dim,)),
    ):
        tensor = stored[key]
        if tensor.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{key} is {tensor.dtype}; the embedding head converts from FP32 or BF16")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{key} has shape {tuple(tensor.shape)}, expected {shape}")
        tensors[name] = tensor.to(torch.bfloat16).contiguous()
        if not bool(torch.isfinite(tensors[name]).all()):
            raise ValueError(f"{key} holds a non-finite BF16 value")
    return EmbeddingHead(tensors=tensors, metadata=metadata, source=path)


def write_synthetic_head(
    path: Path,
    *,
    hidden: int,
    dim: int,
    readout: str,
    pooling_token: str,
    seed: int,
    sigma: float,
    matryoshka_dims: list[int] | None = None,
    default_instruction: str = "Represent this text for retrieval.",
    max_item_tokens: int = 8192,
) -> None:
    """Write a seeded Gaussian FP32 ``embedding_head.safetensors`` in the trainer's hand-off form."""

    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(seed)
    widths = matryoshka_dims or sorted({min(width, dim) for width in (64, 256)} | {dim})
    save_file(
        {
            "weight": torch.randn(dim, hidden, generator=generator) * sigma,
            "bias": torch.randn(dim, generator=generator) * sigma,
        },
        str(path),
        metadata={
            "format": HANDOFF_FORMAT,
            "format_version": HANDOFF_FORMAT_VERSION,
            "embedding_dim": str(dim),
            "hidden_size": str(hidden),
            "matryoshka_dims": json.dumps(widths),
            "readout": readout,
            "pooling_token": pooling_token,
            "escape": ESCAPE,
            "default_instruction": default_instruction,
            "max_item_tokens": str(max_item_tokens),
            "description": f"synthetic embedding adapter (seed {seed})",
            "release_date": "2026-11-28",
            "base_model": "",
        },
    )
