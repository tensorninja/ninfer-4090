"""Inkling 2 Mini dimensions and the fixed 48-visit schedule.

Values are read from the checkpoint's `config.json` and checked against the
constants this reference is written for (`docs/maintainer/inkling-2-mini-model.md`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CHECKPOINT = Path("/volume/models/Inkling-2-Mini")


@dataclass(frozen=True)
class TextConfig:
    hidden: int = 2304
    layers: int = 24
    vocab_padded: int = 201024
    vocab: int = 200058
    eos: int = 200006
    heads: int = 24
    kv_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    window: int = 1024
    global_layers: tuple[int, ...] = (5, 11, 17, 23)
    block_size: int = 6
    core_start: int = 6
    core_end: int = 18
    passes: int = 3
    gate_rank: int = 64
    sconv: int = 4
    experts: int = 128
    topk: int = 8
    expert_inter: int = 1152
    route_scale: float = 8.0
    gate_cap: float = 4.0
    up_cap: float = 25.0
    logit_cap: float = 30.0
    eps: float = 1e-6
    qk_clip: float = 22.627416997969522
    rel_clip: float = 8.0
    tau_floor: float = 8192.0
    tau_alpha: float = 0.1
    mxfp8_layers: tuple[int, ...] = (20, 21, 22, 23)
    dspark_taps: tuple[int, ...] = (5, 23, 41, 48)

    def is_global(self, layer: int) -> bool:
        return layer in self.global_layers

    def is_core(self, layer: int) -> bool:
        return self.core_start <= layer < self.core_end

    @property
    def visits(self) -> tuple[tuple[int, int], ...]:
        """`(layer, pass)` of each of the 48 visits; prelude and coda are pass 0."""
        core = range(self.core_start, self.core_end)
        out = [(i, 0) for i in range(self.core_start)]
        out += [(i, p) for p in range(self.passes) for i in core]
        out += [(i, 0) for i in range(self.core_end, self.layers)]
        return tuple(out)


CFG = TextConfig()


def check_checkpoint_config(checkpoint: Path = DEFAULT_CHECKPOINT) -> dict:
    """Load `config.json` and fail if it disagrees with `CFG`."""
    raw = json.loads((checkpoint / "config.json").read_text())
    text = raw["text_config"]
    loop = text["loop_config"]
    expected = {
        "hidden_size": CFG.hidden,
        "num_hidden_layers": CFG.layers,
        "vocab_size": CFG.vocab_padded,
        "unpadded_vocab_size": CFG.vocab,
        "num_attention_heads": CFG.heads,
        "num_key_value_heads": CFG.kv_heads,
        "swa_num_attention_heads": CFG.heads,
        "swa_num_key_value_heads": CFG.kv_heads,
        "head_dim": CFG.head_dim,
        "swa_head_dim": CFG.head_dim,
        "d_rel": CFG.d_rel,
        "rel_extent": CFG.rel_extent,
        "sliding_window_size": CFG.window,
        "n_layers_per_attn_res_block": CFG.block_size,
        "sconv_kernel_size": CFG.sconv,
        "n_routed_experts": CFG.experts,
        "num_experts_per_tok": CFG.topk,
        "intermediate_size": CFG.expert_inter,
        "route_scale": CFG.route_scale,
        "mlp_gate_softcap": CFG.gate_cap,
        "mlp_up_softcap": CFG.up_cap,
        "final_logit_softcapping": CFG.logit_cap,
        "rms_norm_eps": CFG.eps,
        "qk_l2_clip_threshold": CFG.qk_clip,
        "rel_l2_clip_threshold": CFG.rel_clip,
        "log_scaling_n_floor": CFG.tau_floor,
        "log_scaling_alpha": CFG.tau_alpha,
        "attn_res_normalize_values": True,
        "use_value_norm_no_gamma": True,
        "use_gate_bias": True,
        "n_shared_experts": 0,
    }
    for key, value in expected.items():
        if text[key] != value:
            raise ValueError(f"config.json {key}={text[key]!r}, reference expects {value!r}")
    local = set(range(CFG.layers)) - set(CFG.global_layers)
    if set(text["local_layer_ids"]) != local:
        raise ValueError("config.json local_layer_ids differ from the reference")
    if (loop["core_start"], loop["core_end"], loop["num_passes"], loop["gate_rank"]) != (
        CFG.core_start,
        CFG.core_end,
        CFG.passes,
        CFG.gate_rank,
    ) or loop["is_varloop"]:
        raise ValueError(f"config.json loop_config {loop} differs from the reference")
    if raw["eos_token_id"] != CFG.eos:
        raise ValueError("config.json eos_token_id differs from the reference")
    if tuple(raw["mtp_config"]["target_layer_ids"]) != CFG.dspark_taps:
        raise ValueError("config.json mtp target_layer_ids differ from the reference")
    return raw
