"""Explicit Qwen3.8 text-core layer schedule."""

from __future__ import annotations

import torch

from tools.reference.qwen3_8.common.tap import NullTap

from .config import CFG
from .ops import (
    apply_rope,
    causal_conv1d,
    gated_delta_net,
    gdn_gating,
    l2norm,
    linear,
    residual_add,
    rmsnorm,
    sigmoid_mul,
    silu_mul,
)


def attention_mixer(model, layer, x, positions, start, tap, context) -> torch.Tensor:
    layer_weights = model.binding.text.layers[layer]
    attention_weights = layer_weights.attention
    h = rmsnorm(x, model.weight(layer_weights.input_norm))
    qk = linear(h, model.block_weight(attention_weights.query_key))
    gatev = linear(h, model.block_weight(attention_weights.gate_value))
    if model.lora is not None:
        model.lora.apply_attention_input(layer, h, qk, gatev)
    q = qk[:, :CFG.q_size].reshape(-1, CFG.q_heads, CFG.head_dim)
    k = qk[:, CFG.q_size:].reshape(-1, CFG.kv_heads, CFG.head_dim)
    gate = gatev[:, :CFG.q_size].reshape(-1, CFG.q_heads, CFG.head_dim)
    v = gatev[:, CFG.q_size:].reshape(-1, CFG.kv_heads, CFG.head_dim)
    q = apply_rope(
        rmsnorm(q, model.weight(attention_weights.query_norm)), positions
    )
    k = apply_rope(
        rmsnorm(k, model.weight(attention_weights.key_norm)), positions
    )
    if tap.level == "op":
        for name, value in (("q", q), ("k", k), ("v", v), ("gate", gate)):
            model._tap(tap, f"layer_{layer:02d}/op/{name}", value, **context)
    attended = model._gqa(q, k, v, CFG.full_index(layer), start)
    mixed = sigmoid_mul(gate, attended).reshape(-1, CFG.q_size)
    out = linear(mixed, model.weight(attention_weights.output))
    if model.lora is not None:
        out = model.lora.apply_attention_output(layer, mixed, out)
    return residual_add(x, out)


def gdn_mixer(model, layer, x, tap, context) -> torch.Tensor:
    _, state = model._ready()
    layer_weights = model.binding.text.layers[layer]
    gdn_weights = layer_weights.gdn
    index = CFG.gdn_index(layer)
    h = rmsnorm(x, model.weight(layer_weights.input_norm))
    qk = linear(h, model.block_weight(gdn_weights.query_key))
    value = linear(h, model.block_weight(gdn_weights.value))
    qkv = torch.cat((qk[:, :CFG.key_dim], qk[:, CFG.key_dim:], value), dim=-1)
    if model.lora is not None:
        qkv = model.lora.apply_gdn_input(layer, h, qkv)
    a = linear(h, model.weight(gdn_weights.a_projection))
    b = linear(h, model.weight(gdn_weights.b_projection))
    if model.lora is not None:
        a, b = model.lora.apply_gdn_control(layer, h, a, b)
    qkv, state.conv[index] = causal_conv1d(
        qkv,
        model.weight(gdn_weights.convolution),
        state.conv[index],
    )
    g, beta = gdn_gating(
        a,
        b,
        model.weight(gdn_weights.a_log),
        model.weight(gdn_weights.dt_bias),
    )
    q = l2norm(qkv[:, :CFG.key_dim].reshape(-1, CFG.gdn_k_heads, CFG.gdn_k_dim))
    k = l2norm(
        qkv[:, CFG.key_dim:2 * CFG.key_dim].reshape(
            -1, CFG.gdn_k_heads, CFG.gdn_k_dim
        )
    )
    value = qkv[:, 2 * CFG.key_dim:].reshape(-1, CFG.gdn_v_heads, CFG.gdn_v_dim)
    out, state.ssm[index] = gated_delta_net(q, k, value, g, beta, state.ssm[index])
    z = linear(h, model.weight(gdn_weights.z))
    if model.lora is not None:
        z = model.lora.apply_gdn_z(layer, h, z)
    z = z.reshape(-1, CFG.gdn_v_heads, CFG.gdn_v_dim)
    if tap.level == "op":
        for name, tensor in (("conv", qkv), ("g", g), ("beta", beta), ("gdn", out)):
            model._tap(tap, f"layer_{layer:02d}/op/{name}", tensor, **context)
    out = rmsnorm(
        out,
        model.weight(gdn_weights.norm),
        unit_offset=False,
        z=z,
    )
    mixed = out.reshape(-1, CFG.value_dim)
    projected = linear(mixed, model.weight(gdn_weights.output))
    if model.lora is not None:
        projected = model.lora.apply_gdn_output(layer, mixed, projected)
    return residual_add(x, projected)


def mlp(model, layer, x) -> torch.Tensor:
    layer_weights = model.binding.text.layers[layer]
    h = rmsnorm(x, model.weight(layer_weights.post_attention_norm))
    gate_up = linear(h, model.block_weight(layer_weights.mlp.gate_up))
    gate, up = gate_up.split(CFG.intermediate, dim=-1)
    if model.lora is not None:
        gate, up = model.lora.apply_mlp_gate_up(layer, h, gate, up)
    activated = silu_mul(gate, up)
    out = linear(activated, model.weight(layer_weights.mlp.down))
    if model.lora is not None:
        out = model.lora.apply_mlp_down(layer, activated, out)
    return residual_add(x, out)


def run(
    model,
    x: torch.Tensor,
    positions: torch.Tensor,
    start: int,
    *,
    phase: str,
    step: int,
    chunk: int,
    tap=None,
) -> torch.Tensor:
    tap = tap or NullTap()
    context = dict(phase=phase, step=step, chunk=chunk, position=start)
    for layer in range(CFG.layers):
        x = (
            attention_mixer(model, layer, x, positions, start, tap, context)
            if CFG.is_full(layer)
            else gdn_mixer(model, layer, x, tap, context)
        )
        model._tap(tap, f"layer_{layer:02d}/mixer", x, **context)
        x = mlp(model, layer, x)
        model._tap(tap, f"layer_{layer:02d}/mlp", x, **context)
    return x
