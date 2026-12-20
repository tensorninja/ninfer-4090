"""Muse Glimmer 1.5 30B text-decoder constants, checked against the checkpoint's config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CHECKPOINT = Path("/volume/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4")


@dataclass(frozen=True)
class Config:
    layers: int = 52
    hidden: int = 6656
    ffn: int = 19968
    heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128
    vocab: int = 202048
    window: int = 2048  # a sliding query at p sees keys k with p - k < window
    rope_theta: float = 500000.0
    eps: float = 1e-5  # embedding norm, input/pre-FFN norms, q/k norm, final norm
    post_eps: float = 1e-8  # post-attention and post-FFN norms
    qk_scale: float = 3.87
    output_multiplier: float = 0.19611613513818404
    softcap: float = 20.0
    weight_group: int = 256  # fractional_q4 weight group along K
    kv_group: int = 32  # fractional_q4 global-layer KV group along head_dim
    global_layers: tuple[int, ...] = field(default_factory=lambda: tuple(range(3, 52, 4)))
    bos: int = 200000
    eos: tuple[int, ...] = (200001, 200008)

    def is_global(self, layer: int) -> bool:
        return layer % 4 == 3


CFG = Config()


def check_checkpoint_config(checkpoint: Path) -> None:
    """Refuse a checkpoint whose text config differs from the constants above."""
    text = json.loads((checkpoint / "config.json").read_text())["text_config"]
    expected = {
        "num_hidden_layers": CFG.layers,
        "hidden_size": CFG.hidden,
        "intermediate_size": CFG.ffn,
        "num_attention_heads": CFG.heads,
        "num_key_value_heads": CFG.kv_heads,
        "head_dim": CFG.head_dim,
        "vocab_size": CFG.vocab,
        "sliding_window": CFG.window,
        "rms_norm_eps": CFG.eps,
        "post_norm_eps": CFG.post_eps,
        "qk_scale_factor": CFG.qk_scale,
        "output_multiplier": CFG.output_multiplier,
        "final_logit_softcapping": CFG.softcap,
        "hidden_activation": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
    }
    wrong = {k: (text.get(k), v) for k, v in expected.items() if text.get(k) != v}
    types = ["full_attention" if CFG.is_global(i) else "sliding_attention" for i in range(CFG.layers)]
    thetas = [0 if CFG.is_global(i) else CFG.rope_theta for i in range(CFG.layers)]
    if text.get("layer_types") != types:
        wrong["layer_types"] = (text.get("layer_types"), types)
    if text.get("layer_rope_theta") != thetas:
        wrong["layer_rope_theta"] = (text.get("layer_rope_theta"), thetas)
    if text.get("rope_parameters") != {"rope_theta": CFG.rope_theta, "rope_type": "default"}:
        wrong["rope_parameters"] = text.get("rope_parameters")
    if wrong:
        raise ValueError(f"{checkpoint} text config differs from the reference: {wrong}")
