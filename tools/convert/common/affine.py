"""Lossless layout conversion of low-nibble-even affine uint4 matrices."""

import torch


def _pack(packed, scale, second, group, row_layout):
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise TypeError("expected a uint8 [N,K/2] code plane")
    n, half_k = packed.shape
    k = 2 * half_k
    if not n or not k or k % group or (not row_layout and (n % 8 or k % 128)):
        raise ValueError(f"invalid affine matrix shape [{n},{k}]")
    for plane in (scale, second):
        if plane.dtype != torch.float16 or plane.shape != (n, k // group):
            raise TypeError(f"expected binary16 [{n},{k // group}] metadata")
        if plane.device != packed.device:
            raise ValueError("affine planes must be on the same device")
    size = packed.numel()
    payload = packed.new_empty(size + 4 * scale.numel())
    words = torch.stack((scale, second), dim=-1)
    if row_layout:
        payload[:size].view(n, half_k).copy_(packed)
    else:
        # At most 16 MiB per temporary even for a full vocabulary projection.
        rows = max(8, (1 << 24) // (8 * half_k) * 8)
        codes = payload[:size].view(n // 8, k // 128, 8, 4, 4, 2, 2)
        for start in range(0, n, rows):
            src = packed[start : start + rows].reshape(-1, 8, k // 128, 4, 2, 4, 2)
            lo, hi = src.permute(0, 2, 1, 5, 3, 6, 4).unbind(-1)
            dst = codes[start // 8 : (start + rows) // 8]
            dst[..., 0] = (lo & 15) | (hi << 4)
            dst[..., 1] = (lo >> 4) | (hi & 240)
        words = words.view(n // 8, 8, k // group, 2).transpose(1, 2)
    payload[size:].view(torch.float16).view(words.shape).copy_(words)
    return payload


def pack_q4g256(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    *,
    embedding: bool = False,
) -> torch.Tensor:
    """Return Q4G256_F16SO payload bytes, row layout only for embedding tables."""
    return _pack(weight_packed, weight_scale, weight_offset, 256, embedding)


def pack_q4g32(
    weight_packed: torch.Tensor, weight_scale: torch.Tensor, weight_min: torch.Tensor
) -> torch.Tensor:
    """Return Q4G32_F16SM payload bytes in affine-n8-k128-v1 layout."""
    return _pack(weight_packed, weight_scale, weight_min, 32, False)
