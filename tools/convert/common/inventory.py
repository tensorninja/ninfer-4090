"""Storage vocabulary and passive inventory records shared by every converter.

This module owns only numeric-format and storage-layout names and the passive
records a target inventory is built from. Each target owns its complete ordered
object inventory, frontend resources, and geometry.
"""

from __future__ import annotations

from dataclasses import dataclass


CONTIGUOUS_LAYOUT = "contiguous-le-v1"
ROW_SPLIT_LAYOUT = "row-split-k128-v1"
ROW_RECORD_LAYOUT = "row-record-k128-v1"
SUPERBLOCK_LAYOUT = "superblock-k256-v1"
RESOURCE_ENCODING = "raw-bytes-v1"

BF16 = "BF16"
FP32 = "FP32"
I32 = "I32"
Q4 = "Q4G64_F16S"
Q5 = "Q5G64_F16S"
Q6 = "Q6G64_F16S"
W8 = "W8G32_F16S"
NL4 = "NL4B256_F16S"

DIRECT_FORMATS = frozenset((BF16, FP32, I32))
ROW_RECORD_FORMATS = frozenset((Q4, W8))
SUPERBLOCK_FORMATS = frozenset((NL4,))
FORMAT_NAMES = (BF16, FP32, I32, Q4, Q5, Q6, W8)
LAYOUT_NAMES = (CONTIGUOUS_LAYOUT, ROW_SPLIT_LAYOUT, ROW_RECORD_LAYOUT)


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    format: str
    layout: str

    @property
    def kind(self) -> str:
        return "tensor"


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    name: str
    encoding: str = RESOURCE_ENCODING

    @property
    def kind(self) -> str:
        return "resource"


@dataclass(frozen=True, slots=True)
class LogicalRowViewSpec:
    name_pattern: str
    parent_pattern: str
    row_begin: int
    row_end: int
    shape: tuple[int, int]
    layers: tuple[int, ...] | None

    @property
    def row_count(self) -> int:
        return self.row_end - self.row_begin


@dataclass(frozen=True, slots=True)
class LogicalAliasSpec:
    role_pattern: str
    object_patterns: tuple[str, ...]
    layers: tuple[int, ...] | None = None
    axis_order: tuple[int, ...] | None = None


StoredObjectSpec = TensorSpec | ResourceSpec


def tensor_spec(
    name: str,
    shape: tuple[int, ...],
    numeric_format: str,
) -> TensorSpec:
    """Build a tensor spec with the canonical layout for its numeric format."""

    if numeric_format in DIRECT_FORMATS:
        layout = CONTIGUOUS_LAYOUT
    elif numeric_format in SUPERBLOCK_FORMATS:
        layout = SUPERBLOCK_LAYOUT
    else:
        layout = ROW_SPLIT_LAYOUT
    return TensorSpec(name=name, shape=shape, format=numeric_format, layout=layout)


def row_record_spec(
    name: str,
    shape: tuple[int, int],
    numeric_format: str,
) -> TensorSpec:
    """Build a ``row-record-k128-v1`` lookup-table spec (Q4 or W8, ``K == 128``)."""

    if numeric_format not in ROW_RECORD_FORMATS:
        raise ValueError(f"{name}: {numeric_format} cannot use {ROW_RECORD_LAYOUT}")
    if len(shape) != 2 or shape[0] <= 0 or shape[1] != 128:
        raise ValueError(f"{name}: {ROW_RECORD_LAYOUT} requires shape [N,128]")
    return TensorSpec(name=name, shape=shape, format=numeric_format, layout=ROW_RECORD_LAYOUT)


__all__ = [
    "BF16",
    "CONTIGUOUS_LAYOUT",
    "DIRECT_FORMATS",
    "FORMAT_NAMES",
    "FP32",
    "I32",
    "LAYOUT_NAMES",
    "LogicalAliasSpec",
    "LogicalRowViewSpec",
    "NL4",
    "Q4",
    "Q5",
    "Q6",
    "RESOURCE_ENCODING",
    "ROW_RECORD_FORMATS",
    "ROW_RECORD_LAYOUT",
    "ROW_SPLIT_LAYOUT",
    "SUPERBLOCK_FORMATS",
    "SUPERBLOCK_LAYOUT",
    "ResourceSpec",
    "StoredObjectSpec",
    "TensorSpec",
    "W8",
    "row_record_spec",
    "tensor_spec",
]
