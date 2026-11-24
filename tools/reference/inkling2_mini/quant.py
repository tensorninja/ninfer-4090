"""Exact NVFP4 / MXFP8 codecs of the Inkling 2 Mini experts.

Every function here is an exact transform: it reproduces the pinned
activation-quantization recipe (`docs/maintainer/inkling-2-mini-model.md`,
"Expert quantization") bit for bit, evaluated as a sequence of individually
rounded IEEE FP32 operations. Rounding to E2M1 and E4M3 uses nearest-value
search over the format's value table with ties to the even code, written
independently of any production kernel's threshold or bit tricks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

FLT_MAX = torch.finfo(torch.float32).max
# Python doubles rounded once to FP32 where the recipe multiplies by them.
INV_1536 = float(torch.tensor(1.0 / 1536.0, dtype=torch.float32))
INV_6 = float(torch.tensor(1.0 / 6.0, dtype=torch.float32))
INV_448 = float(torch.tensor(1.0 / 448.0, dtype=torch.float32))
E4M3_MAX = 448.0
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32

# E2M1 magnitudes by 3-bit code; code | 8 is the negative value.
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@lru_cache(maxsize=None)
def _e4m3_table(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-negative finite E4M3 (fn) values in increasing order and their codes."""
    codes = torch.arange(0, 0x7F, dtype=torch.int64)  # 0x7F is NaN
    exponent = codes >> 3
    mantissa = (codes & 7).double()
    values = torch.where(
        exponent == 0,
        mantissa / 8.0 * 2.0**-6,
        (1.0 + mantissa / 8.0) * torch.exp2((exponent - 7).double()),
    )
    return values.to(device), codes.to(device)


def _nearest_even(magnitude: torch.Tensor, values: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Index into `values` (sorted, non-negative) of the nearest value to each
    non-negative float64 `magnitude`, ties to the even code; saturates."""
    upper = torch.searchsorted(values, magnitude).clamp(max=values.numel() - 1)
    lower = (upper - 1).clamp(min=0)
    d_lower = (magnitude - values[lower]).abs()
    d_upper = (values[upper] - magnitude).abs()
    take_upper = (d_upper < d_lower) | ((d_upper == d_lower) & (codes[upper] % 2 == 0))
    index = torch.where(take_upper, upper, lower)
    # Saturate: anything past the largest value maps to it.
    return torch.where(magnitude >= values[-1], values.numel() - 1, index)


def e4m3_round(x: torch.Tensor) -> torch.Tensor:
    """RNE rounding of non-negative FP32 `x` to E4M3 (satfinite), as FP32."""
    if (x < 0).any() or torch.isnan(x).any():
        raise ValueError("e4m3_round takes non-negative finite inputs")
    values, codes = _e4m3_table(str(x.device))
    index = _nearest_even(x.double(), values, codes)
    return values[index].float()


def e4m3_bits(x: torch.Tensor) -> torch.Tensor:
    """E4M3 bit pattern (uint8) of non-negative FP32 values already on the grid."""
    values, codes = _e4m3_table(str(x.device))
    index = torch.searchsorted(values, x.double())
    if not torch.equal(values[index.clamp(max=values.numel() - 1)], x.double()):
        raise ValueError("value is not an E4M3 number")
    return codes[index].to(torch.uint8)


def e4m3_decode(bits: torch.Tensor) -> torch.Tensor:
    """FP32 value of E4M3 (fn) bit patterns (uint8 or float8_e4m3fn storage)."""
    if bits.dtype == torch.float8_e4m3fn:
        bits = bits.view(torch.uint8)
    b = bits.to(torch.int64)
    sign = torch.where((b & 0x80) != 0, -1.0, 1.0).double()
    exponent = (b >> 3) & 0xF
    mantissa = (b & 7).double()
    value = torch.where(
        exponent == 0,
        mantissa / 8.0 * 2.0**-6,
        (1.0 + mantissa / 8.0) * torch.exp2((exponent - 7).double()),
    )
    value = torch.where((b & 0x7F) == 0x7F, float("nan"), value)
    return (sign * value).float()


def e2m1_round(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RNE satfinite rounding of FP32 `x` to E2M1.

    Returns the 4-bit codes (sign in bit 3, taken from the sign bit of `x`, so
    negative inputs that round to zero give code 8) and their FP32 values.
    """
    values = torch.tensor(E2M1_VALUES, dtype=torch.float64, device=x.device)
    codes = torch.arange(8, device=x.device)
    magnitude = _nearest_even(x.abs().double(), values, codes)
    negative = torch.signbit(x)
    code = magnitude | (negative.to(torch.int64) << 3)
    value = values[magnitude].float()
    return code.to(torch.uint8), torch.where(negative, -value, value)


def e2m1_decode(code: torch.Tensor) -> torch.Tensor:
    """FP32 value of 4-bit E2M1 codes."""
    values = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=code.device)
    c = code.to(torch.int64)
    magnitude = values[c & 7]
    return torch.where((c & 8) != 0, -magnitude, magnitude)


def pack_nibbles(code: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit codes along the last axis: element 2j low nibble, 2j+1 high."""
    c = code.to(torch.uint8)
    return c[..., 0::2] | (c[..., 1::2] << 4)


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    p = packed.to(torch.uint8)
    return torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2)


@dataclass(frozen=True)
class Nvfp4Activation:
    """Per-row NVFP4 activation: 4-bit codes `[..., K]`, E4M3 block scales
    `[..., K/16]` (FP32 values) and the FP32 row amax `[...]`."""

    codes: torch.Tensor
    scales: torch.Tensor
    amax: torch.Tensor

    def block_values(self) -> torch.Tensor:
        """`code * block_scale` (exact in FP32), without the row scale."""
        v = e2m1_decode(self.codes)
        s = self.scales.repeat_interleave(NVFP4_BLOCK, dim=-1)
        return v * s

    def dequantize(self) -> torch.Tensor:
        outer = self.amax * INV_1536
        return self.block_values() * outer[..., None]


def _pairwise_block_sum(error: torch.Tensor) -> torch.Tensor:
    """Sum the last axis (16) as an adjacent-pair tree: 16 -> 8 -> 4 -> 2 -> 1."""
    while error.shape[-1] > 1:
        error = error.reshape(*error.shape[:-1], error.shape[-1] // 2, 2).sum(-1)
    return error.squeeze(-1)


def nvfp4_quantize(x: torch.Tensor) -> Nvfp4Activation:
    """The "fouroversix_mae" per-token NVFP4 quantization of BF16 rows `x`.

    FP32 throughout, one rounding per operation, no contraction:
    `enc = min(1536 / amax, FLT_MAX)`, `dec = 1 / enc`, `outer = amax * fp32(1/1536)`;
    per 16-element block, candidates `s6 = e4m3(min(bmax * (enc * fp32(1/6)), 448))`
    and `s4 = e4m3(min(bmax * (enc * 0.25), 448))`, inverse `min(1 / (s * dec), FLT_MAX)`,
    codes `e2m1(x * inverse)`, error `sum |(v * s) * outer - x|` as an adjacent-pair
    tree; `s4` wins only with a strictly smaller error.
    """
    if x.dtype != torch.bfloat16:
        raise ValueError("NVFP4 activations quantize BF16 rows")
    if x.shape[-1] % NVFP4_BLOCK:
        raise ValueError("row length must be a multiple of 16")
    xf = x.float()
    amax = xf.abs().amax(dim=-1)
    enc = torch.clamp(torch.tensor(1536.0, device=x.device) / amax, max=FLT_MAX)
    dec = torch.tensor(1.0, device=x.device) / enc
    outer = amax * INV_1536
    blocks = xf.reshape(*xf.shape[:-1], -1, NVFP4_BLOCK)
    bmax = blocks.abs().amax(dim=-1)
    enc_b, dec_b, outer_b = enc[..., None], dec[..., None], outer[..., None]
    candidates = []
    for factor in (INV_6, 0.25):
        s = e4m3_round(torch.clamp(bmax * (enc_b * factor), max=E4M3_MAX))
        inverse = torch.clamp(torch.tensor(1.0, device=x.device) / (s * dec_b), max=FLT_MAX)
        code, value = e2m1_round(blocks * inverse[..., None])
        recon = (value * s[..., None]) * outer_b[..., None]
        error = _pairwise_block_sum((recon - blocks).abs())
        candidates.append((s, code, error))
    (s6, c6, e6), (s4, c4, e4) = candidates
    choose4 = e4 < e6
    scales = torch.where(choose4, s4, s6)
    codes = torch.where(choose4[..., None], c4, c6).reshape(xf.shape)
    return Nvfp4Activation(codes=codes, scales=scales, amax=amax)


@dataclass(frozen=True)
class Mxfp8Activation:
    """MXFP8 activation: E4M3 values `[..., K]` (FP32) and UE8M0 exponents
    `[..., K/32]` (int64, 0..255)."""

    values: torch.Tensor
    exponents: torch.Tensor

    def dequantize(self) -> torch.Tensor:
        scale = torch.exp2(self.exponents.double() - 127.0)
        return (self.values.double() * scale.repeat_interleave(MXFP8_BLOCK, dim=-1)).float()


def ue8m0_round_up(raw: torch.Tensor) -> torch.Tensor:
    """Biased exponent of the smallest power of two >= FP32 `raw` (> 0), with
    0 for `raw <= 2**-127`, at most 254 (also for +inf), and 255 for NaN."""
    finite = torch.where(torch.isinf(raw), torch.full_like(raw, FLT_MAX), raw)
    mantissa, exponent = torch.frexp(finite.double())  # raw = m * 2**k, m in [0.5, 1)
    log2_ceil = torch.where(mantissa == 0.5, exponent - 1, exponent)
    biased = (log2_ceil + 127).clamp(max=254)
    biased = torch.where(raw <= 2.0**-127, torch.zeros_like(biased), biased)
    return torch.where(torch.isnan(raw), torch.full_like(biased, 255), biased).to(torch.int64)


def mxfp8_quantize(x: torch.Tensor) -> Mxfp8Activation:
    """MXFP8 quantization of BF16 rows per 32-element block:
    `raw = amax * fp32(1/448)`, exponent rounded up to a power of two,
    `values = e4m3(clamp(x * 2**(127 - e), -448, 448))`."""
    if x.dtype != torch.bfloat16:
        raise ValueError("MXFP8 activations quantize BF16 rows")
    xf = x.float()
    blocks = xf.reshape(*xf.shape[:-1], -1, MXFP8_BLOCK)
    raw = blocks.abs().amax(dim=-1) * INV_448
    exponent = ue8m0_round_up(raw)
    inverse = torch.exp2((127 - exponent).clamp(max=127).double()).float()
    scaled = torch.clamp(blocks * inverse[..., None], -E4M3_MAX, E4M3_MAX)
    magnitude = e4m3_round(scaled.abs())
    values = torch.where(torch.signbit(scaled), -magnitude, magnitude)
    return Mxfp8Activation(values=values.reshape(xf.shape), exponents=exponent)


# ---------------------------------------------------------------- weights


def nvfp4_weight_block_values(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP32 `code * block_scale` of checkpoint NVFP4 weights `[N, K/2]` with
    E4M3 scales `[N, K/16]` (the per-expert global scale is applied separately)."""
    v = e2m1_decode(unpack_nibbles(packed))
    return v * e4m3_decode(scales).repeat_interleave(NVFP4_BLOCK, dim=-1)


def mxfp8_weight_values(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    """FP32 decoded MXFP8 weights `[N, K]` from E4M3 codes and UE8M0 `[N, K/32]`."""
    scale = torch.exp2(exponents.to(torch.float64) - 127.0).float()
    return values.float() * scale.repeat_interleave(MXFP8_BLOCK, dim=-1)
