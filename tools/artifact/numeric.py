"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class SuperBlockFormat:
    """Codebook indices in sub-blocks with signed integer sub-scales and one binary16 super-scale.

    A super-block of ``block_size`` values holds ``block_size // sub_block`` sub-blocks. The
    value at index ``i`` of sub-block ``s`` is ``d * ls[s] * codebook[c[i]]``, with ``d`` the
    super-block's binary16 multiplier, ``ls`` a signed integer in ``[sub_min, sub_max]`` and
    ``c`` a ``bits``-wide index into the fixed signed-integer ``codebook``.
    """

    name: str
    bits: int
    block_size: int
    sub_block: int
    sub_bits: int
    sub_min: int
    sub_max: int
    codebook: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AffineFormat:
    """Unsigned 4-bit codes with a binary16 scale and a second binary16 word per K-axis group.

    ``second`` names that word: ``"offset"`` gives ``BF16((q + offset) * scale)``, ``"min"``
    gives ``BF16(q * scale + min)``, both evaluated in binary32.
    """

    name: str
    bits: int
    group_size: int
    second: str


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class ExpertPlaneFormat:
    """Individual code or scale words, not a complete scaled weight."""

    name: str
    bits: int


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | SuperBlockFormat
    | AffineFormat
    | Nvfp4Format
    | ExpertPlaneFormat
)


BF16 = DirectFormat("BF16", 2)
FP32 = DirectFormat("FP32", 4)
I32 = DirectFormat("I32", 4)

Q4G64_F16S = QuantFormat("Q4G64_F16S", 4, 64, -8, 7)
Q5G64_F16S = QuantFormat("Q5G64_F16S", 5, 64, -16, 15)
Q6G64_F16S = QuantFormat("Q6G64_F16S", 6, 64, -32, 31)
W8G32_F16S = QuantFormat("W8G32_F16S", 8, 32, -127, 127)
NVFP4 = Nvfp4Format("NVFP4", 16)
# The 16-entry non-linear codebook of NL4 (the values of llama.cpp's ``kvalues_iq4nl``).
NL4_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
NL4B256_F16S = SuperBlockFormat("NL4B256_F16S", 4, 256, 32, 6, -32, 31, NL4_CODEBOOK)
Q4G256_F16SO = AffineFormat("Q4G256_F16SO", 4, 256, "offset")
Q4G32_F16SM = AffineFormat("Q4G32_F16SM", 4, 32, "min")


DIRECT_FORMATS = MappingProxyType(
    {item.name: item for item in (BF16, FP32, I32)}
)
QUANT_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (Q4G64_F16S, Q5G64_F16S, Q6G64_F16S, W8G32_F16S)
    }
)
SUPER_BLOCK_FORMATS = MappingProxyType({NL4B256_F16S.name: NL4B256_F16S})
AFFINE_FORMATS = MappingProxyType(
    {item.name: item for item in (Q4G256_F16SO, Q4G32_F16SM)}
)
NVFP4_FORMATS = MappingProxyType({NVFP4.name: NVFP4})
EXPERT_PLANE_FORMATS = MappingProxyType({
    item.name: item for item in (
        ExpertPlaneFormat("E2M1", 4), ExpertPlaneFormat("E4M3FN", 8),
        ExpertPlaneFormat("UE8M0", 8),
    )
})
NUMERIC_FORMATS = MappingProxyType(
    {**DIRECT_FORMATS, **QUANT_FORMATS, **SUPER_BLOCK_FORMATS, **AFFINE_FORMATS,
     **NVFP4_FORMATS, **EXPERT_PLANE_FORMATS}
)


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return (
        type(word) is int
        and 0 <= word <= 0xFF
        and word & 0x80 == 0
        and word != 0x7F
    )


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "AFFINE_FORMATS",
    "AffineFormat",
    "BF16",
    "DIRECT_FORMATS",
    "DirectFormat",
    "FP32",
    "I32",
    "NL4B256_F16S",
    "NL4_CODEBOOK",
    "NUMERIC_FORMATS",
    "NVFP4",
    "NVFP4_FORMATS",
    "Nvfp4Format",
    "NumericFormat",
    "Q4G256_F16SO",
    "Q4G32_F16SM",
    "Q4G64_F16S",
    "Q5G64_F16S",
    "Q6G64_F16S",
    "QUANT_FORMATS",
    "QuantFormat",
    "SUPER_BLOCK_FORMATS",
    "SuperBlockFormat",
    "W8G32_F16S",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "get_format",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
]
