"""Meta's Muse Glimmer 1.5 QAT codecs, written from `qat_quantization_spec.json` and
`packed_quant_config.json` (checkpoint revision a40eef96).

- weights: fractional_q4, group 256 along K, codes uint4 (low nibble = even column),
  `w = bf16((q + offset) * scale)` with FP16 scale and fractional offset;
- activations: dynamic per-token symmetric INT8 over the whole row,
  `scale = fp16(max(amax / 127, 2^-24))`, `q = rtne(x / scale).clamp(-127, 127)`;
- global-layer KV: fractional_q4, group 32 along head_dim, per token and KV head,
  `span = high - low > 0 ? high - low : |high|`, `scale = fp16(max(span / 15, 2^-24))`,
  `offset = fp16(low / scale)`, `q = rtne(x / scale - offset).clamp(0, 15)`,
  `x' = (q + offset) * scale`.

Everything is evaluated in FP32 from the given input (`torch.round` is round-half-even).
The constant divisions `amax / 127` and `span / 15` are evaluated as products with the
FP32 reciprocal: that is what PyTorch's CUDA division by a scalar computes (so what the QAT
graph trained with), and what Meta's ExecuTorch reference writes explicitly
(`examples/models/muse-glimmer/model/{torchao_8da4w_reference,model}.py` at executorch
3c0b0e2a). A true FP32 division differs in the last bit for ~4% (127) / ~60% (15) of
inputs, which can move the FP16 scale.
The fake-quantized activations are returned as exact FP32 values `q * scale`: an 8-bit
code times an FP16 scale fits FP32 exactly, so a matmul on them equals the integer
product scaled by the token scale.
"""

from __future__ import annotations

import torch

TINY = 2.0**-24
INV127 = 1.0 / 127.0  # rounded to FP32 when it multiplies an FP32 tensor
INV15 = 1.0 / 15.0


def unpack_q4(packed: torch.Tensor) -> torch.Tensor:
    """uint8 `[N, K/2]` -> codes `[N, K]` (int16), low nibble = even column."""
    p = packed.view(torch.uint8).to(torch.int16)
    return torch.stack((p & 0xF, p >> 4), -1).reshape(p.shape[0], 2 * p.shape[1])


def decode_weight(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor, group: int) -> torch.Tensor:
    """Trained BF16 weight `[N, K]` of one fractional_q4 matrix (bit-exact per the spec)."""
    q = unpack_q4(packed).float()
    n, k = q.shape
    w = (q.view(n, k // group, group) + offset.float()[..., None]) * scale.float()[..., None]
    return w.view(n, k).to(torch.bfloat16)


def fake_quant_activation(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric INT8 fake-quant of `x [..., K]` (the whole last axis is one token)."""
    x = x.float()
    amax = x.abs().amax(-1, keepdim=True)
    scale = torch.clamp(amax * INV127, min=TINY).half().float()
    return torch.round(x / scale).clamp(-127, 127) * scale


def fake_quant_kv(x: torch.Tensor, group: int) -> torch.Tensor:
    """fractional_q4 fake-quant of `x [..., head_dim]` in groups of `group` along the last axis."""
    shape = x.shape
    g = x.float().reshape(*shape[:-1], shape[-1] // group, group)
    low = g.amin(-1, keepdim=True)
    high = g.amax(-1, keepdim=True)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = torch.clamp(span * INV15, min=TINY).half().float()
    offset = (low / scale).half().float()
    q = torch.round(g / scale - offset).clamp(0, 15)
    return ((q + offset) * scale).reshape(shape)
