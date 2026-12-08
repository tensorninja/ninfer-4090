"""Layer-major batched text forward over fixed token windows.

Calibration and weight-quantization parity both push many independent windows
through the text stack one layer at a time, so only one layer's weights is
resident.  Every window starts at position 0 with empty recurrent state. The
operators are the reference operators in ``ops.py``; the weights are a mapping
from artifact object name to a device tensor, so callers can supply source BF16
values or decoded artifact values.

The hidden stream's dtype selects the arithmetic. A BF16 stream rounds every
operator output to BF16 and runs the GDN recurrence with FLA, as the engine's
BF16 reference does. An FP32 stream keeps weights, activations and every
operator output in FP32 and runs the recurrence with the PyTorch chunked
gated-delta rule (``transformers``' torch path, never FLA's TF32 Triton dots);
callers set ``torch.set_float32_matmul_precision("highest")``.

``observe(site, activations)`` receives the input of every projection matrix:

=============  ===========================================================
site           consumers
=============  ===========================================================
``attn_in``    ``attention/query_key``, ``attention/gate_value``
``attn_out``   ``attention/output``
``gdn_in``     ``gdn/query_key``, ``gdn/value_z``
``gdn_out``    ``gdn/output``
``mlp_in``     ``mlp/gate_up``
``mlp_mid``    ``mlp/down``
=============  ===========================================================
"""

from __future__ import annotations

from typing import Callable, Mapping

import torch
import torch.nn.functional as F

from .config import ATTN_SCALE, CFG, GDN_SCALE
from .ops import (
    apply_rope,
    gdn_gating,
    l2norm,
    linear,
    residual_add,
    rmsnorm,
    sigmoid_mul,
    silu_mul,
)

Observer = Callable[[str, torch.Tensor], None]
Weights = Mapping[str, torch.Tensor]

SITE_OF_MATRIX = {
    "attention/query_key": "attn_in",
    "attention/gate_value": "attn_in",
    "attention/output": "attn_out",
    "gdn/query_key": "gdn_in",
    "gdn/value_z": "gdn_in",
    "gdn/output": "gdn_out",
    "mlp/gate_up": "mlp_in",
    "mlp/down": "mlp_mid",
}


def ignore(_site: str, _activations: torch.Tensor) -> None:
    pass


def layer_object_names(layer: int) -> tuple[str, ...]:
    prefix = f"text/layers/{layer}/"
    mixer = (
        ("attention/query_key", "attention/gate_value", "attention/query_norm",
         "attention/key_norm", "attention/output")
        if CFG.is_full(layer)
        else ("gdn/convolution", "gdn/a_projection", "gdn/b_projection", "gdn/query_key",
              "gdn/value_z", "gdn/a_log", "gdn/dt_bias", "gdn/norm", "gdn/output")
    )
    shared = ("input_norm", "post_attention_norm", "mlp/gate_up", "mlp/down")
    return tuple(prefix + name for name in shared[:1] + mixer + shared[1:])


def _attention(w: Weights, prefix: str, x: torch.Tensor, observe: Observer) -> torch.Tensor:
    b, t, _ = x.shape
    dt = x.dtype
    positions = torch.arange(t, device=x.device).repeat(b)
    h = rmsnorm(x, w[prefix + "input_norm"], dtype=dt)
    observe("attn_in", h)
    qk = linear(h, w[prefix + "attention/query_key"], dtype=dt)
    gv = linear(h, w[prefix + "attention/gate_value"], dtype=dt)
    q = qk[..., : CFG.q_size].reshape(b * t, CFG.q_heads, CFG.head_dim)
    k = qk[..., CFG.q_size:].reshape(b * t, CFG.kv_heads, CFG.head_dim)
    gate = gv[..., : CFG.q_size].reshape(b, t, CFG.q_heads, CFG.head_dim)
    v = gv[..., CFG.q_size:].reshape(b, t, CFG.kv_heads, CFG.head_dim)
    q = apply_rope(rmsnorm(q, w[prefix + "attention/query_norm"], dtype=dt), positions, dtype=dt)
    k = apply_rope(rmsnorm(k, w[prefix + "attention/key_norm"], dtype=dt), positions, dtype=dt)
    out = F.scaled_dot_product_attention(
        q.reshape(b, t, CFG.q_heads, -1).transpose(1, 2),
        k.reshape(b, t, CFG.kv_heads, -1).transpose(1, 2),
        v.transpose(1, 2),
        is_causal=True,
        scale=ATTN_SCALE,
        enable_gqa=True,
    ).transpose(1, 2).to(dt)
    mixed = sigmoid_mul(gate, out, dtype=dt).reshape(b, t, CFG.q_size)
    observe("attn_out", mixed)
    return residual_add(x, linear(mixed, w[prefix + "attention/output"], dtype=dt), dtype=dt)


def _recurrence(q, k, v, g, beta):
    """Chunked gated-delta rule from zero state: FLA for BF16, the PyTorch path for FP32."""

    if q.dtype == torch.float32:
        import inspect

        from transformers.models.qwen3_next.modeling_qwen3_next import (
            torch_chunk_gated_delta_rule,
        )

        # Value head h reads key head h // (HV / HK), as in FLA. transformers wraps the
        # PyTorch path in a kernel dispatcher that prefers FLA.
        group = CFG.gdn_v_heads // CFG.gdn_k_heads
        out, _ = inspect.unwrap(torch_chunk_gated_delta_rule)(
            q.repeat_interleave(group, dim=2), k.repeat_interleave(group, dim=2), v,
            g.float(), beta.float(), output_final_state=False,
        )
        return out
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    # FLA's Triton kernels need independent aligned base pointers.
    out, _ = chunk_gated_delta_rule(
        q.clone(), k.clone(), v.clone(), g.clone(), beta.clone(),
        scale=GDN_SCALE, output_final_state=False,
    )
    return out


def _gdn(w: Weights, prefix: str, x: torch.Tensor, observe: Observer) -> torch.Tensor:
    b, t, _ = x.shape
    dt = x.dtype
    h = rmsnorm(x, w[prefix + "input_norm"], dtype=dt)
    observe("gdn_in", h)
    qk = linear(h, w[prefix + "gdn/query_key"], dtype=dt)
    vz = linear(h, w[prefix + "gdn/value_z"], dtype=dt)
    value, z = vz[..., : CFG.value_dim], vz[..., CFG.value_dim:]
    a = linear(h, w[prefix + "gdn/a_projection"], dtype=dt)
    beta_logit = linear(h, w[prefix + "gdn/b_projection"], dtype=dt)
    qkv = torch.cat((qk, value), dim=-1)
    # Stored [width, channels]; depthwise conv1d wants [channels, 1, width].
    kernel = w[prefix + "gdn/convolution"].t().float().unsqueeze(1)
    sequence = F.pad(qkv.float().transpose(1, 2), (CFG.conv_width - 1, 0))
    qkv = (
        F.silu(F.conv1d(sequence, kernel, groups=CFG.conv_dim))
        .transpose(1, 2)
        .to(dt)
    )
    g, beta = gdn_gating(a, beta_logit, w[prefix + "gdn/a_log"], w[prefix + "gdn/dt_bias"])
    q = l2norm(qkv[..., : CFG.key_dim].reshape(b, t, CFG.gdn_k_heads, CFG.gdn_k_dim), dtype=dt)
    k = l2norm(
        qkv[..., CFG.key_dim: 2 * CFG.key_dim].reshape(b, t, CFG.gdn_k_heads, CFG.gdn_k_dim),
        dtype=dt,
    )
    v = qkv[..., 2 * CFG.key_dim:].reshape(b, t, CFG.gdn_v_heads, CFG.gdn_v_dim)
    out = rmsnorm(
        _recurrence(q, k, v, g, beta).to(dt),
        w[prefix + "gdn/norm"],
        unit_offset=False,
        z=z.reshape(b, t, CFG.gdn_v_heads, CFG.gdn_v_dim),
        dtype=dt,
    )
    mixed = out.reshape(b, t, CFG.value_dim)
    observe("gdn_out", mixed)
    return residual_add(x, linear(mixed, w[prefix + "gdn/output"], dtype=dt), dtype=dt)


def _mlp(w: Weights, prefix: str, x: torch.Tensor, observe: Observer) -> torch.Tensor:
    dt = x.dtype
    h = rmsnorm(x, w[prefix + "post_attention_norm"], dtype=dt)
    observe("mlp_in", h)
    gate, up = linear(h, w[prefix + "mlp/gate_up"], dtype=dt).split(CFG.intermediate, dim=-1)
    activated = silu_mul(gate, up, dtype=dt)
    observe("mlp_mid", activated)
    return residual_add(x, linear(activated, w[prefix + "mlp/down"], dtype=dt), dtype=dt)


def run_layer(
    weights: Weights,
    layer: int,
    hidden: torch.Tensor,
    observe: Observer = ignore,
    micro_batch: int = 4,
) -> None:
    """Advance BF16 or FP32 ``hidden[windows, tokens, 5120]`` through one layer in place."""

    prefix = f"text/layers/{layer}/"
    mixer = _attention if CFG.is_full(layer) else _gdn
    for start in range(0, hidden.shape[0], micro_batch):
        x = mixer(weights, prefix, hidden[start: start + micro_batch], observe)
        hidden[start: start + micro_batch] = _mlp(weights, prefix, x, observe)


def final_hidden(hidden: torch.Tensor, final_norm: torch.Tensor) -> torch.Tensor:
    """Input of ``text/output_head`` and ``text/draft_head``, in the stream's dtype."""

    return rmsnorm(hidden, final_norm, dtype=hidden.dtype)


__all__ = [
    "SITE_OF_MATRIX",
    "final_hidden",
    "ignore",
    "layer_object_names",
    "run_layer",
]
