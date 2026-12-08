"""Grouped symmetric and super-block codebook quantization used by NInfer artifact converters.

The persistent numeric format fixes the code range, group size, and binary16
scale.  Model-specific recipes decide which tensors use those formats and which
importance vector weights each matrix; this module performs the one registered
encoder profile, ``WEIGHTED_SCALE_SEARCH_F16_RECIP_RNE_V2``.

For every group the encoder evaluates a fixed, ordered list of binary16 scale
candidates and keeps the one with the smallest importance-weighted squared
reconstruction error.  Codes are always round-to-nearest against the stored
scale, so the stored scale alone determines them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.artifact.layouts import (
    encode_row_records,
    encode_row_split,
    encode_superblock,
    row_split_geometry,
)
from tools.artifact.numeric import QuantFormat, SuperBlockFormat, get_format


_FP16_MIN_SUBNORMAL = 2.0**-24

# Shrink/stretch factors applied to the smallest non-clipping scale, in order.
SEARCH_FACTORS = tuple((70 + 2 * index) / 100 for index in range(21))
# Every logical column keeps this fraction of the mean importance so a column
# that calibration never excited still counts.
IMPORTANCE_FLOOR = 1.0e-3
# Elements per working chunk; groups are independent, so chunking is exact.
_CHUNK_ELEMENTS = 1 << 24


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """Physical code groups and binary16 scales for one logical matrix."""

    codes: torch.Tensor
    scales: torch.Tensor


def pick_device(preferred: str | torch.device = "cuda") -> torch.device:
    device = torch.device(preferred)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def column_weights(
    importance: torch.Tensor | None,
    k: int,
    k_pad: int,
    device: torch.device,
) -> torch.Tensor:
    """Return binary64 per-column error weights, zero on physical padding."""

    weights = torch.zeros(k_pad, dtype=torch.float64, device=device)
    if importance is None:
        weights[:k] = 1.0
        return weights
    if tuple(importance.shape) != (k,):
        raise ValueError(
            f"importance must have shape ({k},), got {tuple(importance.shape)}"
        )
    values = importance.detach().to(device=device, dtype=torch.float64)
    if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
        raise ValueError("importance must be finite and nonnegative")
    mean = float(values.mean())
    if mean <= 0.0:
        weights[:k] = 1.0
        return weights
    weights[:k] = values + IMPORTANCE_FLOOR * mean
    return weights


def _binary16_scale(value: torch.Tensor) -> torch.Tensor:
    """Round nonnegative binary64 scale values through binary32 to binary16.

    An overflowing candidate becomes infinity and is never selected.
    """

    scale = value.to(torch.float32).to(torch.float16)
    rescue = (scale == 0) & (value > 0)
    return torch.where(
        rescue, torch.full_like(scale, _FP16_MIN_SUBNORMAL), scale
    )


def _codes(grouped: torch.Tensor, scale: torch.Tensor, spec: QuantFormat) -> torch.Tensor:
    """Round-to-nearest codes for binary32 groups against binary16 scales."""

    positive = scale > 0
    reciprocal = torch.where(
        positive,
        (1.0 / scale.to(torch.float64)).to(torch.float32),
        torch.zeros_like(scale, dtype=torch.float32),
    )
    return torch.clamp(
        torch.round(grouped * reciprocal.unsqueeze(-1)), spec.qmin, spec.qmax
    )


def _search_chunk(
    grouped: torch.Tensor,
    weights: torch.Tensor,
    spec: QuantFormat,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select codes and binary16 scales for ``[rows, groups, G]`` binary32 values."""

    x64 = grouped.to(torch.float64)
    # Adding +0 turns a -0 maximum into +0, so an all-zero group stores +0.
    positive_max = grouped.amax(dim=-1).clamp(min=0).to(torch.float64) + 0.0
    negative_max = (-grouped).amax(dim=-1).clamp(min=0).to(torch.float64) + 0.0
    absmax = torch.maximum(positive_max, negative_max)
    base = torch.maximum(positive_max / spec.qmax, negative_max / -spec.qmin)

    best_scale = torch.zeros_like(absmax, dtype=torch.float16)
    best_error = torch.full_like(absmax, float("inf"))

    def consider(candidate: torch.Tensor) -> torch.Tensor:
        nonlocal best_scale, best_error
        scale = _binary16_scale(candidate)
        finite = torch.isfinite(scale)
        scale = torch.where(finite, scale, torch.zeros_like(scale))
        codes = _codes(grouped, scale, spec).to(torch.float64)
        residual = x64 - scale.to(torch.float64).unsqueeze(-1) * codes
        error = (weights * residual * residual).sum(dim=-1)
        better = finite & (error < best_error)
        best_error = torch.where(better, error, best_error)
        best_scale = torch.where(better, scale, best_scale)
        return codes

    if not bool(torch.isfinite(_binary16_scale(absmax / spec.qmax)).all()):
        raise ValueError("grouped quantization scale is not finite and positive")
    consider(absmax / spec.qmax)
    for factor in SEARCH_FACTORS:
        candidate = base * factor
        codes = consider(candidate)
        numerator = (weights * x64 * codes).sum(dim=-1)
        denominator = (weights * codes * codes).sum(dim=-1)
        refit = torch.where(
            denominator > 0, numerator / denominator.clamp(min=1e-300), candidate
        )
        consider(refit.clamp(min=0))

    return _codes(grouped, best_scale, spec).to(torch.int8), best_scale


def quantize_matrix(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    importance: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> QuantizedMatrix:
    """Quantize logical ``[N,K]`` values, including registered K padding.

    ``importance`` is an optional nonnegative ``[K]`` vector, normally the mean
    squared calibration activation of each input column.  ``None`` weights
    every column equally.  A ``[B,K]`` importance splits the rows into ``B``
    equal consecutive blocks (the experts of a stacked expert matrix) and weights
    block ``b`` by row ``b``.  Padding values are zero, carry zero weight, and do
    not affect a partially populated final group.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    if weight.dim() != 2:
        raise ValueError(f"grouped quantization requires rank 2, got {tuple(weight.shape)}")
    if not weight.dtype.is_floating_point:
        raise TypeError(f"weight must be floating point, got {weight.dtype}")

    geometry = row_split_geometry(spec, weight.shape)
    target = pick_device() if device is None else pick_device(device)
    if importance is not None and importance.dim() == 2:
        blocks = importance.shape[0]
        if blocks == 0 or geometry.n % blocks:
            raise ValueError(f"{blocks} importance blocks do not divide {geometry.n} rows")
        block_rows = geometry.n // blocks
        weights = torch.stack(
            [column_weights(row, geometry.k, geometry.k_pad, target) for row in importance]
        ).reshape(blocks, geometry.groups_per_row, spec.group_size)
    else:
        block_rows = geometry.n
        weights = column_weights(importance, geometry.k, geometry.k_pad, target).reshape(
            1, geometry.groups_per_row, spec.group_size
        )
    codes = torch.empty(
        (geometry.n, geometry.groups_per_row, spec.group_size),
        dtype=torch.int8,
        device=target,
    )
    scales = torch.empty(
        (geometry.n, geometry.groups_per_row), dtype=torch.float16, device=target
    )
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // geometry.k_pad)
    for start in range(0, geometry.n, rows_per_chunk):
        stop = min(start + rows_per_chunk, geometry.n)
        logical = weight[start:stop].detach().to(device=target, dtype=torch.float32)
        if not bool(torch.isfinite(logical).all()):
            raise ValueError("grouped quantization source contains NaN or infinity")
        if geometry.k_pad != geometry.k:
            padded = torch.zeros(
                (stop - start, geometry.k_pad), dtype=torch.float32, device=target
            )
            padded[:, : geometry.k].copy_(logical)
            logical = padded
        grouped = logical.reshape(stop - start, geometry.groups_per_row, spec.group_size)
        if weights.shape[0] == 1:
            chunk_weights = weights[0]
        else:
            rows = torch.arange(start, stop, device=target) // block_rows
            chunk_weights = weights[rows]
        codes[start:stop], scales[start:stop] = _search_chunk(grouped, chunk_weights, spec)
    return QuantizedMatrix(codes=codes, scales=scales)


@dataclass(frozen=True, slots=True)
class SuperBlockMatrix:
    """Codebook indices, signed sub-scales and binary16 super-scales of one matrix."""

    codes: torch.Tensor
    sub_scales: torch.Tensor
    scales: torch.Tensor


# Sub-block search: the signed extreme value maps to codebook entries offset by -7..7 from
# either end of the codebook. Super-scale search: factors applied to the extreme sub-scale
# mapped onto the negative (-32) end, then onto the positive (+31) end.
SUPERBLOCK_SUB_TRIES = 7
SUPERBLOCK_NEGATIVE_FACTORS = (0.94, 0.97, 1.0, 1.03)
SUPERBLOCK_POSITIVE_FACTORS = (0.97, 1.0, 1.03)
_SUPERBLOCK_CHUNK_ROWS = 8192


def _nearest(values: torch.Tensor, midpoints: torch.Tensor) -> torch.Tensor:
    """Index of the nearest codebook entry; a midpoint tie takes the lower entry."""

    return torch.bucketize(values, midpoints)


def _superblock_chunk(
    x: torch.Tensor, w: torch.Tensor, spec: SuperBlockFormat
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[R,B,S,G]`` binary32 values with weights of the same shape."""

    codebook = torch.tensor(spec.codebook, dtype=torch.float32, device=x.device)
    midpoints = (codebook[1:] + codebook[:-1]) / 2
    first, last = codebook[0], codebook[-1]

    # 1. Per sub-block: weighted least-squares scale over candidate index assignments.
    extreme = torch.gather(x, -1, x.abs().argmax(dim=-1, keepdim=True))
    safe = torch.where(extreme == 0, torch.ones_like(extreme), extreme)
    best = torch.full_like(extreme, -1.0)
    sub = torch.zeros_like(extreme)
    for offset in range(-SUPERBLOCK_SUB_TRIES, SUPERBLOCK_SUB_TRIES + 1):
        for anchor in (first + offset, last + offset):
            q = codebook[_nearest(x * (anchor / safe), midpoints)]
            sqx = (w * q * x).sum(-1, keepdim=True)
            sq2 = (w * q * q).sum(-1, keepdim=True)
            positive = sq2 > 0
            denominator = torch.where(positive, sq2, torch.ones_like(sq2))
            score = torch.where(positive, sqx * sqx / denominator, torch.zeros_like(sq2))
            better = score > best
            best = torch.where(better, score, best)
            sub = torch.where(better, sqx / denominator, sub)
    sub = torch.where(extreme == 0, torch.zeros_like(sub), sub)[..., 0]  # [R,B,S]

    # 2. Per super-block: binary16 super-scale, integer sub-scales and re-chosen indices with
    # the smallest weighted error. Each sub-block also tries its rounded sub-scale +-1.
    top = torch.gather(sub, -1, sub.abs().argmax(dim=-1, keepdim=True))  # [R,B,1]
    candidates = [-top / -spec.sub_min * f for f in SUPERBLOCK_NEGATIVE_FACTORS]
    candidates += [top / spec.sub_max * f for f in SUPERBLOCK_POSITIVE_FACTORS]
    best_error = best_scale = best_sub = best_codes = None
    for candidate in candidates:
        scale = candidate.to(torch.float16)
        if not bool(torch.isfinite(scale).all()):
            raise ValueError("super-block scale overflows binary16")
        d = scale.to(torch.float32)
        inverse = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)),
                              torch.zeros_like(d))
        rounded = torch.round(sub * inverse)
        sub_error = sub_level = sub_codes = None
        for step in (0.0, -1.0, 1.0):
            level = (rounded + step).clamp(spec.sub_min, spec.sub_max)
            multiplier = (d * level).unsqueeze(-1)
            reciprocal = torch.where(
                multiplier != 0,
                1.0 / torch.where(multiplier != 0, multiplier, torch.ones_like(multiplier)),
                torch.zeros_like(multiplier),
            )
            codes = _nearest(x * reciprocal, midpoints)
            error = (w * (x - multiplier * codebook[codes]) ** 2).sum(-1)
            if sub_error is None:
                sub_error, sub_level, sub_codes = error, level, codes
            else:
                better = error < sub_error
                sub_error = torch.where(better, error, sub_error)
                sub_level = torch.where(better, level, sub_level)
                sub_codes = torch.where(better.unsqueeze(-1), codes, sub_codes)
        total = sub_error.sum(-1, keepdim=True)
        if best_error is None:
            best_error, best_scale, best_sub, best_codes = total, scale, sub_level, sub_codes
        else:
            better = total < best_error
            best_error = torch.where(better, total, best_error)
            best_scale = torch.where(better, scale, best_scale)
            best_sub = torch.where(better, sub_level, best_sub)
            best_codes = torch.where(better.unsqueeze(-1), sub_codes, best_codes)
    return best_codes.to(torch.uint8), best_sub.to(torch.int8), best_scale[..., 0]


def quantize_superblock_matrix(
    weight: torch.Tensor,
    format: str | SuperBlockFormat,
    *,
    importance: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> SuperBlockMatrix:
    """Quantize logical ``[N,K]`` values to a super-block codebook format.

    Encoder profile ``SUPERBLOCK_CODEBOOK_SEARCH_V1``. ``importance`` follows
    :func:`quantize_matrix`: ``None``, ``[K]``, or ``[B,K]`` for ``B`` equal row blocks.
    Every sub-block selects the importance-weighted least-squares scale of the best of
    30 index assignments (the signed extreme mapped near either codebook end). Every
    super-block then selects, over seven binary16 super-scales, the integer sub-scales
    (rounded, and rounded +-1) and nearest codebook indices with the smallest weighted
    squared error.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, SuperBlockFormat):
        raise ValueError("super-block quantization requires a super-block format")
    if weight.dim() != 2:
        raise ValueError(f"super-block quantization requires rank 2, got {tuple(weight.shape)}")
    n, k = weight.shape
    if k % spec.block_size:
        raise ValueError(f"K={k} is not a multiple of {spec.block_size}")
    target = pick_device() if device is None else pick_device(device)
    if importance is not None and importance.dim() == 2:
        blocks = importance.shape[0]
        if blocks == 0 or n % blocks:
            raise ValueError(f"{blocks} importance blocks do not divide {n} rows")
        block_rows = n // blocks
        weights = torch.stack([column_weights(row, k, k, target) for row in importance])
    else:
        block_rows = n
        weights = column_weights(importance, k, k, target).unsqueeze(0)
    weights = weights.to(torch.float32)
    blocks_per_row = k // spec.block_size
    subs = spec.block_size // spec.sub_block
    codes = torch.empty((n, k), dtype=torch.uint8, device=target)
    sub_scales = torch.empty((n, blocks_per_row * subs), dtype=torch.int8, device=target)
    scales = torch.empty((n, blocks_per_row), dtype=torch.float16, device=target)
    for start in range(0, n, _SUPERBLOCK_CHUNK_ROWS):
        stop = min(start + _SUPERBLOCK_CHUNK_ROWS, n)
        x = weight[start:stop].detach().to(device=target, dtype=torch.float32)
        if not bool(torch.isfinite(x).all()):
            raise ValueError("super-block quantization source contains NaN or infinity")
        rows = torch.arange(start, stop, device=target) // block_rows
        w = weights[rows] if weights.shape[0] > 1 else weights.expand(stop - start, k)
        shape = (stop - start, blocks_per_row, subs, spec.sub_block)
        c, s, d = _superblock_chunk(x.reshape(shape), w.reshape(shape), spec)
        codes[start:stop] = c.reshape(stop - start, k)
        sub_scales[start:stop] = s.reshape(stop - start, -1)
        scales[start:stop] = d
    return SuperBlockMatrix(codes=codes, sub_scales=sub_scales, scales=scales)


def quantize_and_encode(
    weight: torch.Tensor,
    format: str | QuantFormat | SuperBlockFormat,
    *,
    importance: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> bytes:
    """Quantize a logical matrix and encode its registered layout's bytes.

    Grouped formats encode ``row-split-k128-v1``; super-block formats ``superblock-k256-v1``.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if isinstance(spec, SuperBlockFormat):
        matrix = quantize_superblock_matrix(weight, spec, importance=importance, device=device)
        return encode_superblock(
            matrix.codes, matrix.sub_scales, matrix.scales, spec
        ).cpu().numpy().tobytes()
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    quantized = quantize_matrix(weight, spec, importance=importance, device=device)
    return encode_row_split(quantized.codes, quantized.scales, spec, weight.shape)


def quantize_and_encode_records(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Quantize ``[N,128]`` rows with equal column weights and encode ``row-record-k128-v1``.

    Returns the contiguous uint8 payload on the quantization device so a caller
    can stream large tables chunk by chunk.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    quantized = quantize_matrix(weight, spec, device=device)
    return encode_row_records(quantized.codes, quantized.scales, spec)


__all__ = [
    "IMPORTANCE_FLOOR",
    "QuantizedMatrix",
    "SEARCH_FACTORS",
    "SuperBlockMatrix",
    "column_weights",
    "pick_device",
    "quantize_and_encode",
    "quantize_and_encode_records",
    "quantize_matrix",
    "quantize_superblock_matrix",
]
