"""The System One pointer head a converter adds to a LoRA adapter (``--decision-head``).

The trainer hands off ``decision_head.safetensors``: FP32 or BF16 ``query``/``key`` Linear
weights [pointer_dim, hidden] and biases [pointer_dim], with string metadata describing the
contract the head was trained against.  The head is rounded to BF16 and stored as the four
``decision/head/*`` objects; its metadata is validated against the target's hidden size, readout
point and delimiters and stored as the ``decision/metadata`` JSON resource the engine reads
(``src/runtime/lora/bank.cpp``).  Every target shares the pointer geometry, the logit scale and the
escape rule; the hidden size, the readout name and the delimiter tokens are the target's.
"""

from __future__ import annotations

import datetime
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from tools.artifact.container import RAW_BYTES_V1, ResourceSpec, TensorSpec

HEAD_FILE = "decision_head.safetensors"
HANDOFF_FORMAT = "systemone-pointer-head"
HANDOFF_FORMAT_VERSION = "1"

FORMAT = "ninfer-decision-head"
FORMAT_VERSION = 1
POINTER_DIM = 256
LOGIT_SCALE = 1.0 / math.sqrt(POINTER_DIM)
ESCAPE = "kev-v1"
METADATA_OBJECT = "decision/metadata"
# The trainer's safetensors key of each head tensor and the object it becomes.
HANDOFF_OBJECTS = {
    "query.weight": "decision/head/query/weight",
    "query.bias": "decision/head/query/bias",
    "key.weight": "decision/head/key/weight",
    "key.bias": "decision/head/key/bias",
}
METADATA_KEYS = frozenset(
    {
        "format",
        "format_version",
        "pointer_dim",
        "hidden_size",
        "logit_scale",
        "temperature",
        "readout",
        "escape",
        "delimiters",
        "description",
        "release_date",
        "base_model",
    }
)


def head_tensors(hidden: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """The pointer head's objects and shapes, in the order an adapter stores them."""

    return (
        ("decision/head/query/weight", (POINTER_DIM, hidden)),
        ("decision/head/query/bias", (POINTER_DIM,)),
        ("decision/head/key/weight", (POINTER_DIM, hidden)),
        ("decision/head/key/bias", (POINTER_DIM,)),
    )


@dataclass(frozen=True, slots=True)
class DecisionHead:
    """A validated pointer head: BF16 tensors by object name and the metadata resource."""

    tensors: dict[str, torch.Tensor]
    metadata: dict[str, object]
    source: Path
    source_dtype: str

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


def _float32(value: float, source: str) -> float:
    """The nearest FP32 value, as the Python float that represents it exactly."""

    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError as error:
        raise ValueError(f"{source} temperature {value} exceeds the FP32 range") from error


def _release_date(value: str) -> str:
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError:
        parsed = None
    if parsed is None or parsed.isoformat() != value:
        raise ValueError(f"the decision head release date {value!r} is not a YYYY-MM-DD calendar date")
    return value


def load_decision_head(
    path: Path,
    *,
    hidden: int,
    readout: str,
    delimiters: dict[str, str],
    delimiter_ids: dict[str, int],
    description: str | None = None,
    release_date: str | None = None,
    temperature: float | None = None,
) -> DecisionHead:
    """Read and validate the trainer's ``decision_head.safetensors`` for one target.

    ``description``, ``release_date`` and ``temperature`` override the values the file carries.
    Raises ValueError naming the violated field.
    """

    if path.name != HEAD_FILE:
        raise ValueError(f"--decision-head must name a {HEAD_FILE} file, not {path.name!r}")
    if not path.is_file():
        raise ValueError(f"{path} is missing")
    with safe_open(str(path), framework="pt") as handle:
        header = dict(handle.metadata() or {})
        stored = {key: handle.get_tensor(key) for key in handle.keys()}

    if set(stored) != set(HANDOFF_OBJECTS):
        raise ValueError(
            f"{path} holds tensors {sorted(stored)}; a pointer head holds exactly "
            f"{sorted(HANDOFF_OBJECTS)}"
        )

    def field(name: str) -> str:
        if name not in header:
            raise ValueError(f"{path} metadata lacks {name!r}")
        return header[name]

    if field("format") != HANDOFF_FORMAT or field("format_version") != HANDOFF_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {HANDOFF_FORMAT} version {HANDOFF_FORMAT_VERSION} file")
    if int(field("pointer_dim")) != POINTER_DIM:
        raise ValueError(f"pointer_dim {field('pointer_dim')} is not {POINTER_DIM}")
    if int(field("hidden_size")) != hidden:
        raise ValueError(f"hidden_size {field('hidden_size')} is not {hidden}")
    if float(field("logit_scale")) != LOGIT_SCALE:
        raise ValueError(f"logit_scale {field('logit_scale')} is not 1/sqrt(pointer_dim)")
    if field("readout") != readout:
        raise ValueError(f"readout {field('readout')!r} is not {readout!r}")
    if field("escape") != ESCAPE:
        raise ValueError(f"escape {field('escape')!r} is not {ESCAPE!r}")
    stored_delimiters = json.loads(field("delimiters"))
    if stored_delimiters != delimiters:
        raise ValueError(f"delimiters {stored_delimiters} are not the registered {delimiters}")
    if "delimiter_ids" in header:
        ids = json.loads(header["delimiter_ids"])
        if ids != delimiter_ids:
            raise ValueError(f"delimiter ids {ids} are not the base vocabulary's {delimiter_ids}")

    value = float(field("temperature")) if temperature is None else float(temperature)
    value = _float32(value, "the decision head")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"temperature {value} is not a positive finite FP32 number")
    date = release_date if release_date is not None else header.get("release_date", "")
    if not date:
        date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    metadata: dict[str, object] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "pointer_dim": POINTER_DIM,
        "hidden_size": hidden,
        "logit_scale": LOGIT_SCALE,
        "temperature": value,
        "readout": readout,
        "escape": ESCAPE,
        "delimiters": dict(delimiters),
        "description": description if description is not None else header.get("description", ""),
        "release_date": _release_date(date),
        "base_model": header.get("base_model", ""),
    }
    if set(metadata) != METADATA_KEYS:
        raise AssertionError("decision metadata disagrees with the registered member set")

    shapes = dict(head_tensors(hidden))
    dtypes = {str(tensor.dtype).removeprefix("torch.") for tensor in stored.values()}
    tensors: dict[str, torch.Tensor] = {}
    for key, name in HANDOFF_OBJECTS.items():
        tensor = stored[key]
        if tensor.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{key} is {tensor.dtype}; the pointer head converts from FP32 or BF16")
        if tuple(tensor.shape) != shapes[name]:
            raise ValueError(f"{key} has shape {tuple(tensor.shape)}, expected {shapes[name]}")
        tensors[name] = tensor.to(torch.bfloat16).contiguous()
        if not bool(torch.isfinite(tensors[name]).all()):
            raise ValueError(f"{key} holds a non-finite BF16 value")
    return DecisionHead(
        tensors=tensors, metadata=metadata, source=path, source_dtype=",".join(sorted(dtypes))
    )


def write_synthetic_head(
    path: Path,
    *,
    hidden: int,
    readout: str,
    delimiters: dict[str, str],
    seed: int,
    sigma: float,
    temperature: float,
    base_model: str,
) -> None:
    """Write a seeded Gaussian FP32 ``decision_head.safetensors`` in the trainer's hand-off form."""

    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(seed + 0x5E1F)
    tensors = {
        key: torch.empty(shape, dtype=torch.float32).normal_(0.0, sigma, generator=generator)
        for key, (_, shape) in zip(HANDOFF_OBJECTS, head_tensors(hidden), strict=True)
    }
    save_file(
        tensors,
        str(path),
        metadata={
            "format": HANDOFF_FORMAT,
            "format_version": HANDOFF_FORMAT_VERSION,
            "pointer_dim": str(POINTER_DIM),
            "hidden_size": str(hidden),
            "logit_scale": repr(LOGIT_SCALE),
            "temperature": repr(float(temperature)),
            "readout": readout,
            "escape": ESCAPE,
            "delimiters": json.dumps(delimiters),
            "base_model": base_model,
            "description": f"synthetic decision adapter (seed {seed})",
            "release_date": "2026-01-01",
        },
    )


__all__ = [
    "ESCAPE",
    "FORMAT",
    "FORMAT_VERSION",
    "HANDOFF_FORMAT",
    "HANDOFF_FORMAT_VERSION",
    "HANDOFF_OBJECTS",
    "HEAD_FILE",
    "LOGIT_SCALE",
    "METADATA_KEYS",
    "METADATA_OBJECT",
    "POINTER_DIM",
    "DecisionHead",
    "head_tensors",
    "load_decision_head",
    "write_synthetic_head",
]
