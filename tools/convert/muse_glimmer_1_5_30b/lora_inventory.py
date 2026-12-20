"""Registered LoRA adapter object contract for the Muse Glimmer 1.5 30B target.

An adapter artifact is a normal ``.ninfer`` v2 container of BF16 ``contiguous-le-v1``
tensors under the identity ``{muse-glimmer-1.5-30b, lora-bf16}``. It restates no frontend
resource. A generative adapter carries only rank-two factors.

Every one of the 52 decoder layers serves eight sites, one per projection. Each reads the BF16
projection input before the per-token INT8 activation codec and adds ``B (A x)`` to the
projection output before its BF16 rounding:

* ``self_attn.q_proj``, ``k_proj``, ``v_proj`` and ``self_attn.gate_proj`` (the attention
  output gate) read the attention-input-normed hidden state; ``q_proj`` and ``k_proj`` rows stay
  in the checkpoint's half-split order, as in the base artifact;
* ``self_attn.o_proj`` reads the sigmoid-gated attention output;
* ``mlp.gate_proj`` and ``mlp.up_proj`` read the pre-feedforward-normed hidden state and add
  their FP32 deltas to gate and up before ``silu(gate) * up``;
* ``mlp.down_proj`` reads the SwiGLU product.

Two modules share the leaf name ``gate_proj``, so modules are matched by their full dotted path
inside a layer. The vocabulary endpoints, the norms, the DFlash-2 assistant (which drafts on
base weights) and the Vision tower carry no site, and the converter rejects each by name.

``SITE_SPECS`` order is a format contract shared with the engine's site table
(``src/targets/muse_glimmer_1_5_30b/impl/load/lora_bindings.cpp``): objects are layer-major and
follow it inside a layer, and the engine lays out a slot's slab in the same order. New sites are
appended.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.convert.common.inventory import BF16, TensorSpec, tensor_spec


MODEL_ID = "muse-glimmer-1.5-30b"
WEIGHTS_ID = "lora-bf16"
RECIPE_ID = "muse_glimmer_1_5_30b_lora-v1"

HIDDEN = 6656
INTERMEDIATE = 19968
LAYERS = 52
QUERY = 32 * 128
KV = 2 * 128

SUPPORTED_RANKS = (8, 16, 32, 64)
MAXIMUM_RANK = 64

# Every Text projection lives under this module path in the checkpoint and in the trainer's export.
TEXT_PREFIX = "model.language_model."


@dataclass(frozen=True, slots=True)
class LoraSiteSpec:
    """One registered low-rank correction site."""

    key: str
    hf_module: str
    in_features: int
    out_features: int

    @property
    def a_object(self) -> str:
        return f"{self.key}/lora_a"

    @property
    def b_object(self) -> str:
        return f"{self.key}/lora_b"


# Ordered exactly as the artifact stores them inside one layer (the format contract above).
SITE_SPECS: tuple[LoraSiteSpec, ...] = (
    LoraSiteSpec("attention/query", "self_attn.q_proj", HIDDEN, QUERY),
    LoraSiteSpec("attention/key", "self_attn.k_proj", HIDDEN, KV),
    LoraSiteSpec("attention/value", "self_attn.v_proj", HIDDEN, KV),
    LoraSiteSpec("attention/gate", "self_attn.gate_proj", HIDDEN, QUERY),
    LoraSiteSpec("attention/output", "self_attn.o_proj", QUERY, HIDDEN),
    LoraSiteSpec("mlp/gate", "mlp.gate_proj", HIDDEN, INTERMEDIATE),
    LoraSiteSpec("mlp/up", "mlp.up_proj", HIDDEN, INTERMEDIATE),
    LoraSiteSpec("mlp/down", "mlp.down_proj", INTERMEDIATE, HIDDEN),
)

SITE_BY_KEY: dict[str, LoraSiteSpec] = {spec.key: spec for spec in SITE_SPECS}
SITE_KEYS: tuple[str, ...] = tuple(spec.key for spec in SITE_SPECS)
ALL_SITE_KEYS: frozenset[str] = frozenset(SITE_KEYS)
# Served decoder modules, by full dotted path inside one layer.
SITE_BY_MODULE: dict[str, LoraSiteSpec] = {spec.hf_module: spec for spec in SITE_SPECS}

# Module path parts that carry no site, each with the reason the converter names.
VISION_PARTS = frozenset({"vision_tower", "vision_adapter", "vision_projection", "visual"})
ASSISTANT_PARTS = frozenset({"assistant", "draft", "drafter", "dflash", "fc", "hidden_norm",
                             "attention_conv", "mlp_conv", "candidate_selector"})
UNSERVED_PARTS: tuple[tuple[str, str], ...] = (
    ("embed_tokens", "the token embedding carries no adapter site"),
    ("lm_head", "the output head carries no adapter site"),
)
VISION_REASON = "the Vision tower carries no adapter site"
ASSISTANT_REASON = ("the DFlash-2 assistant carries no adapter site; it drafts on base weights "
                    "from the corrected target taps")


def storage_rank(rank: int) -> int:
    """The registered bank rank an adapter trained at ``rank`` is stored at, zero-padded."""

    if rank < 1:
        raise ValueError(f"LoRA rank {rank} must be positive")
    for registered in SUPPORTED_RANKS:
        if rank <= registered:
            return registered
    raise ValueError(
        f"LoRA rank {rank} exceeds the served maximum {MAXIMUM_RANK}; retrain at rank "
        f"{MAXIMUM_RANK} or lower"
    )


def require_sites(site_keys: frozenset[str]) -> frozenset[str]:
    if not site_keys:
        raise ValueError("a LoRA adapter must target at least one registered site")
    unknown = sorted(site_keys - ALL_SITE_KEYS)
    if unknown:
        raise ValueError(f"unknown LoRA sites: {unknown}")
    return site_keys


def a_object_name(layer: int, spec: LoraSiteSpec) -> str:
    return f"text/layers/{layer}/{spec.a_object}"


def b_object_name(layer: int, spec: LoraSiteSpec) -> str:
    return f"text/layers/{layer}/{spec.b_object}"


def build_tensor_specs(rank: int, site_keys: frozenset[str]) -> tuple[TensorSpec, ...]:
    """Ordered tensor inventory: layer-major, ``SITE_SPECS`` order inside a layer, ``lora_a``
    before ``lora_b``."""

    if rank not in SUPPORTED_RANKS:
        raise ValueError(f"LoRA rank {rank} is not registered; supported {list(SUPPORTED_RANKS)}")
    require_sites(site_keys)
    specs: list[TensorSpec] = []
    for layer in range(LAYERS):
        for site in SITE_SPECS:
            if site.key not in site_keys:
                continue
            specs.append(tensor_spec(a_object_name(layer, site), (rank, site.in_features), BF16))
            specs.append(tensor_spec(b_object_name(layer, site), (site.out_features, rank), BF16))
    return tuple(specs)


def parameter_count(rank: int, site_keys: frozenset[str]) -> int:
    """Factor parameters of ``site_keys`` at ``rank``."""

    require_sites(site_keys)
    return LAYERS * rank * sum(
        SITE_BY_KEY[key].in_features + SITE_BY_KEY[key].out_features for key in site_keys
    )


# Decision adapters: the pointer head reads the final RMSNorm's output with its plain gain, the
# output head's input, 6656 wide. The delimiters are the checkpoint's `<|begin_of_text|>` and four
# reserved special tokens, inserted by id.
DECISION_READOUT = "final_norm"
DECISION_DELIMITERS: dict[str, str] = {
    "state": "<|begin_of_text|>",
    "question": "<|reserved_special_token_9|>",
    "option_open": "<|reserved_special_token_10|>",
    "option_close": "<|reserved_special_token_11|>",
    "decide": "<|reserved_special_token_12|>",
}
DECISION_DELIMITER_IDS: dict[str, int] = {
    "state": 200000,
    "question": 200009,
    "option_open": 200010,
    "option_close": 200011,
    "decide": 200012,
}

# Embedding adapters: a linear head [D, 6656] plus bias reads the same final-norm output at each
# item's pooling token, ``<|end_of_text|>`` (200001).
EMBEDDING_READOUT = "final_norm"
EMBEDDING_POOLING_TOKEN = "<|end_of_text|>"
