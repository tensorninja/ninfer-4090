"""Registered LoRA adapter object contract for the Qwen3.8-27B target.

An adapter artifact is a normal ``.ninfer`` v2 container carrying BF16
``contiguous-le-v1`` tensors.  It introduces no numeric format and no storage
layout, and restates no frontend resource: the tokenizer, chat template and
preprocessor configs belong to the base artifact.  A generative adapter
carries only rank-two factors; a System One decision adapter additionally
carries the pointer head and its ``decision/metadata`` resource (below).

The registered site table below is the whole contract.  A site exists only
where NInfer's schedule exposes a plain BF16 destination that a low-rank delta
can accumulate into after the projection has run, or where the Op that owns
the projection takes the correction itself.  The Gated DeltaNet input
projections qualify on the ``groupwise-int`` artifact because every one of its
routes writes the BF16 pre-convolution plane and ``z`` before the convolution
and the gated RMSNorm read them.  ``gate_proj`` and ``up_proj`` qualify there
because the Q4 ``ops::linear_swiglu`` adds both deltas to its FP32 gate and up
before ``silu(g) * u``.  ``in_proj_a`` and ``in_proj_b`` qualify because
``ops::gdn_norm_gating_proj`` adds both deltas to its FP32 ``a`` and ``b``
before softplus and sigmoid.  The ``nvfp4`` artifact's fused routes have no
LoRA form, and its engine refuses those six sites at discovery.  The
``groupwise-int`` artifact serves every decoder linear of the text model.

The vocabulary endpoints are two model-level sites outside the layer stack,
stored once under ``text/`` rather than per layer.  ``lm_head`` qualifies
because ``ops::linear`` adds the delta to its FP32 logit accumulators before
the BF16 rounding; ``embed_tokens`` because ``ops::embedding`` adds
``B @ A[:, id]`` to the decoded row before its one rounding.  Their factors keep
PEFT's orientation: ``lora_A [r, 5120]``/``lora_B [248320, r]`` for the head and
``lora_embedding_A [r, 248320]``/``lora_embedding_B [5120, r]`` for the table,
which is the head's form applied to a one-hot input.  ``all-linear`` never
selects either, as in PEFT.  The serving policy is documented in
``docs/maintainer/qwen3.8-27b-lora-adapters.md``; training-side module roles and
experiments are outside this repository.

Every site is described in *stored* terms.  ``hf_heads`` and ``hf_head_rows``
describe the source ``lora_B`` row space, and ``hf_row_begin``/``hf_row_end``
select the rows this site owns inside one head:

    B_site = B_hf.reshape(hf_heads, hf_head_rows, rank)[:, begin:end, :]
                 .reshape(out_features, rank)

For every projection except the fused query/gate parent this degenerates to the
identity (``hf_heads == 1``).  The Qwen3.8 attention parent stores 256 query
rows followed by 256 output-gate rows for each of its 24 heads, so query and
gate are two row selections of one source module and share one ``lora_A``.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.convert.common.inventory import BF16, TensorSpec, tensor_spec


MODEL_ID = "qwen3.8-27b"
WEIGHTS_ID = "lora-bf16"
RECIPE_ID = "qwen3_8_27b_lora-v1"

HIDDEN = 5120
LAYERS = 64
FULL_ATTENTION_LAYERS = tuple(range(3, 64, 4))
GDN_LAYERS = tuple(layer for layer in range(64) if layer not in FULL_ATTENTION_LAYERS)

QUERY_HEADS = 24
QUERY_HEAD_ROWS = 512
QUERY_ROWS_PER_HEAD = 256
QUERY_SIZE = QUERY_HEADS * QUERY_ROWS_PER_HEAD
KV_SIZE = 1024
ATTENTION_VALUE_DIM = 6144
GDN_VALUE_DIM = 6144
# The convolution input in HF `in_proj_qkv` row order: query 2048, key 2048, value 6144. The
# artifact's Q4 `gdn/query_key` parent holds rows [0, 4096) and the value half of the Q5
# `gdn/value_z` parent rows [4096, 10240), and every route concatenates them in that order.
GDN_CONVOLUTION_DIM = 10240
# Value heads: the rows of the `in_proj_a` and `in_proj_b` control projections.
GDN_HEADS = 48
INTERMEDIATE = 17408
VOCAB = 248320

# Bank ranks. A trained rank below a registered one is stored zero-padded to the next registered
# rank, which leaves `B @ A` exactly unchanged.
SUPPORTED_RANKS = (8, 16, 32, 64)
MAXIMUM_RANK = 64

FULL = "full"
GDN = "gdn"
ALL = "all"
# One model-level instance outside the layer stack; its "layer" is None.
MODEL = "model"


@dataclass(frozen=True, slots=True)
class LoraSiteSpec:
    """One registered low-rank correction site."""

    key: str
    hf_module: str
    layer_group: str
    in_features: int
    hf_heads: int
    hf_head_rows: int
    hf_row_begin: int
    hf_row_end: int
    a_object: str
    b_object: str

    @property
    def out_features(self) -> int:
        return self.hf_heads * (self.hf_row_end - self.hf_row_begin)

    @property
    def hf_out_features(self) -> int:
        return self.hf_heads * self.hf_head_rows

    @property
    def is_row_selection(self) -> bool:
        return self.hf_heads != 1 or self.hf_row_begin != 0 or self.hf_row_end != self.hf_head_rows

    @property
    def is_model_level(self) -> bool:
        return self.layer_group == MODEL

    def layers(self) -> tuple[int | None, ...]:
        """The layers holding this site; ``(None,)`` for the one model-level instance."""

        if self.layer_group == FULL:
            return FULL_ATTENTION_LAYERS
        if self.layer_group == GDN:
            return GDN_LAYERS
        if self.layer_group == MODEL:
            return (None,)
        return tuple(range(LAYERS))


def _site(
    key: str,
    hf_module: str,
    layer_group: str,
    in_features: int,
    out_features: int,
    a_object: str,
    b_object: str,
    *,
    hf_heads: int = 1,
    hf_head_rows: int | None = None,
    hf_row_begin: int = 0,
    hf_row_end: int | None = None,
) -> LoraSiteSpec:
    head_rows = hf_head_rows if hf_head_rows is not None else out_features
    row_end = hf_row_end if hf_row_end is not None else head_rows
    spec = LoraSiteSpec(
        key=key,
        hf_module=hf_module,
        layer_group=layer_group,
        in_features=in_features,
        hf_heads=hf_heads,
        hf_head_rows=head_rows,
        hf_row_begin=hf_row_begin,
        hf_row_end=row_end,
        a_object=a_object,
        b_object=b_object,
    )
    if spec.out_features != out_features:
        raise ValueError(
            f"site {key}: row selection yields {spec.out_features} rows, expected {out_features}"
        )
    return spec


# Ordered exactly as the artifact stores them inside one layer.
SITE_SPECS: tuple[LoraSiteSpec, ...] = (
    _site(
        "attention/query",
        "self_attn.q_proj",
        FULL,
        HIDDEN,
        QUERY_SIZE,
        "attention/query_gate/lora_a",
        "attention/query/lora_b",
        hf_heads=QUERY_HEADS,
        hf_head_rows=QUERY_HEAD_ROWS,
        hf_row_begin=0,
        hf_row_end=QUERY_ROWS_PER_HEAD,
    ),
    _site(
        "attention/gate",
        "self_attn.q_proj",
        FULL,
        HIDDEN,
        QUERY_SIZE,
        "attention/query_gate/lora_a",
        "attention/gate/lora_b",
        hf_heads=QUERY_HEADS,
        hf_head_rows=QUERY_HEAD_ROWS,
        hf_row_begin=QUERY_ROWS_PER_HEAD,
        hf_row_end=QUERY_HEAD_ROWS,
    ),
    _site(
        "attention/key",
        "self_attn.k_proj",
        FULL,
        HIDDEN,
        KV_SIZE,
        "attention/key/lora_a",
        "attention/key/lora_b",
    ),
    _site(
        "attention/value",
        "self_attn.v_proj",
        FULL,
        HIDDEN,
        KV_SIZE,
        "attention/value/lora_a",
        "attention/value/lora_b",
    ),
    _site(
        "attention/output",
        "self_attn.o_proj",
        FULL,
        ATTENTION_VALUE_DIM,
        HIDDEN,
        "attention/output/lora_a",
        "attention/output/lora_b",
    ),
    _site(
        "gdn/output",
        "linear_attn.out_proj",
        GDN,
        GDN_VALUE_DIM,
        HIDDEN,
        "gdn/output/lora_a",
        "gdn/output/lora_b",
    ),
    _site(
        "mlp/down",
        "mlp.down_proj",
        ALL,
        INTERMEDIATE,
        HIDDEN,
        "mlp/down/lora_a",
        "mlp/down/lora_b",
    ),
    # Appended after the original table so the per-site canary coordinates of the existing sites
    # stay where they were.
    _site(
        "gdn/query_key_value",
        "linear_attn.in_proj_qkv",
        GDN,
        HIDDEN,
        GDN_CONVOLUTION_DIM,
        "gdn/query_key_value/lora_a",
        "gdn/query_key_value/lora_b",
    ),
    _site(
        "gdn/z",
        "linear_attn.in_proj_z",
        GDN,
        HIDDEN,
        GDN_VALUE_DIM,
        "gdn/z/lora_a",
        "gdn/z/lora_b",
    ),
    # Appended after the GDN input sites for the same reason. They correct the gate and up halves
    # of the artifact's fused Q4 `mlp/gate_up` parent before SiLU(gate) * up.
    _site(
        "mlp/gate",
        "mlp.gate_proj",
        ALL,
        HIDDEN,
        INTERMEDIATE,
        "mlp/gate/lora_a",
        "mlp/gate/lora_b",
    ),
    _site(
        "mlp/up",
        "mlp.up_proj",
        ALL,
        HIDDEN,
        INTERMEDIATE,
        "mlp/up/lora_a",
        "mlp/up/lora_b",
    ),
    # Appended after MLP gate/up for the same reason. They correct the BF16 `gdn/a_projection` and
    # `gdn/b_projection` inside ops::gdn_norm_gating_proj, before softplus and sigmoid.
    _site(
        "gdn/a",
        "linear_attn.in_proj_a",
        GDN,
        HIDDEN,
        GDN_HEADS,
        "gdn/a/lora_a",
        "gdn/a/lora_b",
    ),
    _site(
        "gdn/b",
        "linear_attn.in_proj_b",
        GDN,
        HIDDEN,
        GDN_HEADS,
        "gdn/b/lora_a",
        "gdn/b/lora_b",
    ),
    # The vocabulary endpoints, appended last. Each is one model-level instance stored after every
    # layer's objects.
    _site(
        "output_head",
        "lm_head",
        MODEL,
        HIDDEN,
        VOCAB,
        "output_head/lora_a",
        "output_head/lora_b",
    ),
    _site(
        "token_embedding",
        "embed_tokens",
        MODEL,
        VOCAB,
        HIDDEN,
        "token_embedding/lora_a",
        "token_embedding/lora_b",
    ),
)

SITE_BY_KEY: dict[str, LoraSiteSpec] = {spec.key: spec for spec in SITE_SPECS}
SITE_KEYS: tuple[str, ...] = tuple(spec.key for spec in SITE_SPECS)

# The pinned decoder-layer linear inventory of the text model, by dotted module path inside one
# layer. Every leaf name is unique across the three parents, so a leaf alone names one module.
TEXT_LAYER_MODULES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
TEXT_MODULE_BY_LEAF: dict[str, str] = {
    module.rsplit(".", 1)[-1]: module for module in TEXT_LAYER_MODULES
}

# The model-level vocabulary modules, by leaf name.
VOCAB_MODULES: tuple[str, ...] = ("lm_head", "embed_tokens")

# Served text modules and the sites each one feeds.
SITES_BY_MODULE: dict[str, tuple[str, ...]] = {}
for _spec in SITE_SPECS:
    SITES_BY_MODULE.setdefault(_spec.hf_module, ())
    SITES_BY_MODULE[_spec.hf_module] += (_spec.key,)

# Object layers in artifact order: the decoder stack, then the model-level sites.
OBJECT_LAYERS: tuple[int | None, ...] = (*range(LAYERS), None)


def storage_rank(rank: int) -> int:
    """The registered bank rank an adapter trained at ``rank`` is stored at.

    A rank below a registered one is zero-padded up to it: the added rows of ``A`` and columns of
    ``B`` are zero, so ``B @ A`` is exactly the trained delta.
    """

    if rank < 1:
        raise ValueError(f"LoRA rank {rank} must be positive")
    for registered in SUPPORTED_RANKS:
        if rank <= registered:
            return registered
    raise ValueError(
        f"LoRA rank {rank} exceeds the served maximum {MAXIMUM_RANK}; retrain at rank "
        f"{MAXIMUM_RANK} or lower"
    )


def require_rank(rank: int) -> int:
    if rank not in SUPPORTED_RANKS:
        raise ValueError(
            f"LoRA rank {rank} is not registered; supported ranks are {list(SUPPORTED_RANKS)}"
        )
    return rank


def require_sites(site_keys: frozenset[str]) -> frozenset[str]:
    if not site_keys:
        raise ValueError("a LoRA adapter must target at least one registered site")
    unknown = sorted(site_keys - set(SITE_KEYS))
    if unknown:
        raise ValueError(f"unknown LoRA sites: {unknown}")
    return site_keys


def _object_prefix(layer: int | None) -> str:
    return "text/" if layer is None else f"text/layers/{layer}/"


def a_object_name(layer: int | None, spec: LoraSiteSpec) -> str:
    return _object_prefix(layer) + spec.a_object


def b_object_name(layer: int | None, spec: LoraSiteSpec) -> str:
    return _object_prefix(layer) + spec.b_object


def build_tensor_specs(rank: int, site_keys: frozenset[str]) -> tuple[TensorSpec, ...]:
    """Ordered complete tensor inventory for one adapter.

    Objects are layer-major, and inside a layer follow ``SITE_SPECS`` order; the
    model-level sites follow the last layer.  A shared ``lora_A`` (query and
    gate) is emitted once, at its first use.
    """

    require_rank(rank)
    require_sites(site_keys)
    specs: list[TensorSpec] = []
    emitted: set[str] = set()
    for layer in OBJECT_LAYERS:
        for site in SITE_SPECS:
            if site.key not in site_keys or layer not in site.layers():
                continue
            a_name = a_object_name(layer, site)
            if a_name not in emitted:
                specs.append(tensor_spec(a_name, (rank, site.in_features), BF16))
                emitted.add(a_name)
            specs.append(tensor_spec(b_object_name(layer, site), (site.out_features, rank), BF16))
    return tuple(specs)


def parameter_count(rank: int, site_keys: frozenset[str]) -> int:
    """Factor parameters of ``site_keys`` at any positive ``rank``, trained or stored.

    Every object has one rank extent, so the count is linear in the rank.
    """

    if rank < 1:
        raise ValueError(f"LoRA rank {rank} must be positive")
    unit = SUPPORTED_RANKS[0]
    per_unit = sum(spec.shape[0] * spec.shape[1] for spec in build_tensor_specs(unit, site_keys))
    return per_unit // unit * rank


ALL_SITE_KEYS: frozenset[str] = frozenset(SITE_KEYS)
# The sites PEFT's all-linear wraps: every decoder-layer site, never the vocabulary endpoints.
DECODER_SITE_KEYS: frozenset[str] = frozenset(
    spec.key for spec in SITE_SPECS if not spec.is_model_level
)


# System One decision adapters.  A decision adapter is a generative adapter's
# factors plus a pointer head (kev's ``PointerHead``) read from the final-norm
# hidden states at each option's closing delimiter and at the decide delimiter:
#
#     q = Wq h_decide + bq,  k_i = Wk h_option_i + bk,
#     p = softmax_i((k_i . q) * logit_scale / temperature)
#
# The head is four BF16 tensors; everything the engine publishes about the
# model (temperature, description, release date) and the framing it must
# reproduce (readout, escape rule, delimiters) is one JSON resource.  All five
# objects are present together or not at all.
# The token whose final-norm hidden state an embedding head reads (src/targets/qwen3_8 embedding.h).
EMBEDDING_POOLING_TOKEN = "<|endoftext|>"
EMBEDDING_READOUT = "final_norm"
DECISION_POINTER_DIM = 256
DECISION_LOGIT_SCALE = 0.0625
DECISION_FORMAT = "ninfer-decision-head"
DECISION_FORMAT_VERSION = 1
DECISION_READOUT = "final_norm"
DECISION_ESCAPE = "kev-v1"
DECISION_METADATA_OBJECT = "decision/metadata"
DECISION_HEAD_TENSORS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("decision/head/query/weight", (DECISION_POINTER_DIM, HIDDEN)),
    ("decision/head/query/bias", (DECISION_POINTER_DIM,)),
    ("decision/head/key/weight", (DECISION_POINTER_DIM, HIDDEN)),
    ("decision/head/key/bias", (DECISION_POINTER_DIM,)),
)
# Delimiters by role, in encoding order, and their ids in the registered base
# vocabulary.  The engine resolves the names through the base tokenizer at load.
DECISION_DELIMITERS: dict[str, str] = {
    "state": "<|fim_prefix|>",
    "question": "<|fim_middle|>",
    "option_open": "<|box_start|>",
    "option_close": "<|box_end|>",
    "decide": "<|fim_suffix|>",
}
DECISION_DELIMITER_IDS: dict[str, int] = {
    "state": 248060,
    "question": 248061,
    "option_open": 248049,
    "option_close": 248050,
    "decide": 248062,
}
DECISION_METADATA_KEYS = frozenset(
    {
        "format",
        "format_version",
        "pointer_dim",
        "hidden_size",
        "logit_scale",
        "temperature",
        "readout",
        "escape",
        "delimiters",
        "description",
        "release_date",
        "base_model",
    }
)


def decision_head_specs() -> tuple[TensorSpec, ...]:
    """The pointer head's tensors, in the order a decision adapter stores them."""

    return tuple(tensor_spec(name, shape, BF16) for name, shape in DECISION_HEAD_TENSORS)


__all__ = [
    "ALL_SITE_KEYS",
    "DECISION_DELIMITERS",
    "DECISION_DELIMITER_IDS",
    "DECISION_ESCAPE",
    "DECISION_FORMAT",
    "DECISION_FORMAT_VERSION",
    "DECISION_HEAD_TENSORS",
    "DECISION_LOGIT_SCALE",
    "DECISION_METADATA_KEYS",
    "DECISION_METADATA_OBJECT",
    "DECISION_POINTER_DIM",
    "DECISION_READOUT",
    "DECODER_SITE_KEYS",
    "EMBEDDING_POOLING_TOKEN",
    "EMBEDDING_READOUT",
    "FULL_ATTENTION_LAYERS",
    "GDN_CONVOLUTION_DIM",
    "GDN_HEADS",
    "GDN_LAYERS",
    "LAYERS",
    "LoraSiteSpec",
    "MAXIMUM_RANK",
    "MODEL_ID",
    "OBJECT_LAYERS",
    "RECIPE_ID",
    "SITE_BY_KEY",
    "SITE_KEYS",
    "SITE_SPECS",
    "SITES_BY_MODULE",
    "SUPPORTED_RANKS",
    "TEXT_LAYER_MODULES",
    "TEXT_MODULE_BY_LEAF",
    "VOCAB",
    "VOCAB_MODULES",
    "WEIGHTS_ID",
    "a_object_name",
    "b_object_name",
    "build_tensor_specs",
    "decision_head_specs",
    "parameter_count",
    "require_rank",
    "require_sites",
    "storage_rank",
]
