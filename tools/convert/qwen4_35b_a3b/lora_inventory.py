"""Registered LoRA adapter object contract for the Qwen4-35B-A3B target.

An adapter artifact is a normal ``.ninfer`` v2 container of BF16
``contiguous-le-v1`` tensors under the identity ``{qwen4-35b-a3b, lora-bf16}``.
It restates no frontend resource.  A generative adapter carries only rank-two
factors; a decision adapter also carries the pointer head and its
``decision/metadata`` resource (:mod:`tools.convert.common.decision_head`).

Every served site corrects a plain BF16 destination or an FP32 value inside the
Op that owns the projection:

* QSA ``q_proj`` (query and output gate, two row selections of one module that
  share one ``lora_A``), ``k_proj``, ``v_proj`` and ``o_proj`` add their delta
  to the materialized BF16 projection outputs before RMSNorm, RoPE, the cache
  write and the residual combine read them;
* GDN ``in_proj_qkv`` and ``in_proj_z`` add theirs to the BF16 convolution
  input and output gate before the convolution and the gated RMSNorm read them;
  ``in_proj_a`` and ``in_proj_b`` correct the FP32 control projections inside
  ``ops::gdn_gating_proj`` before softplus and sigmoid; ``out_proj`` corrects
  the BF16 sublayer output;
* the shared expert's ``gate_proj`` and ``up_proj`` correct the FP32 gate and
  up inside ``ops::sparse_moe`` before SwiGLU, and ``down_proj`` the shared
  expert's FP32 output before the sigmoid gate and the combine.

The indexer projection, the PLE projections, routed experts, the router, the
shared-expert gate, the hyper-connection maps, the vocabulary endpoints, the
MTP layer and the Vision tower carry no site, and the converter rejects each by
name (``UNSERVED_MODULES``).

Sites are described in stored terms as in the Qwen3.8 contract:
``hf_heads``/``hf_head_rows`` describe the source ``lora_B`` row space and
``hf_row_begin``/``hf_row_end`` the rows this site owns inside one head.  Qwen4
``q_proj`` stores 256 query rows followed by 256 gate rows for each of its 16
heads.

``SITE_SPECS`` order is a format contract shared with the engine's site table
(``src/targets/qwen4_35b_a3b/impl/load/lora_bindings.cpp``): objects are
layer-major and follow it inside a layer, and the engine lays out a slot's slab
in the same order.  New sites are appended.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.convert.common.inventory import BF16, TensorSpec, tensor_spec


MODEL_ID = "qwen4-35b-a3b"
WEIGHTS_ID = "lora-bf16"
RECIPE_ID = "qwen4_35b_a3b_lora-v1"

HIDDEN = 2048
LAYERS = 40
QSA_LAYERS = tuple(range(3, LAYERS, 4))
GDN_LAYERS = tuple(layer for layer in range(LAYERS) if layer not in QSA_LAYERS)

QUERY_HEADS = 16
QUERY_HEAD_ROWS = 512
QUERY_ROWS_PER_HEAD = 256
QUERY_SIZE = QUERY_HEADS * QUERY_ROWS_PER_HEAD
KV_SIZE = 512
ATTENTION_VALUE_DIM = 4096
GDN_CONVOLUTION_DIM = 8192
GDN_VALUE_DIM = 4096
GDN_HEADS = 32
SHARED_INTERMEDIATE = 512

SUPPORTED_RANKS = (8, 16, 32, 64)
MAXIMUM_RANK = 64

QSA = "qsa"
GDN = "gdn"
ALL = "all"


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

    def layers(self) -> tuple[int, ...]:
        if self.layer_group == QSA:
            return QSA_LAYERS
        if self.layer_group == GDN:
            return GDN_LAYERS
        return tuple(range(LAYERS))


def _site(
    key: str,
    hf_module: str,
    layer_group: str,
    in_features: int,
    out_features: int,
    *,
    a_object: str | None = None,
    hf_heads: int = 1,
    hf_head_rows: int | None = None,
    hf_row_begin: int = 0,
    hf_row_end: int | None = None,
) -> LoraSiteSpec:
    head_rows = hf_head_rows if hf_head_rows is not None else out_features
    spec = LoraSiteSpec(
        key=key,
        hf_module=hf_module,
        layer_group=layer_group,
        in_features=in_features,
        hf_heads=hf_heads,
        hf_head_rows=head_rows,
        hf_row_begin=hf_row_begin,
        hf_row_end=hf_row_end if hf_row_end is not None else head_rows,
        a_object=a_object if a_object is not None else f"{key}/lora_a",
        b_object=f"{key}/lora_b",
    )
    if spec.out_features != out_features:
        raise ValueError(f"site {key}: row selection yields {spec.out_features} rows")
    return spec


_QUERY_GATE_A = "attention/query_gate/lora_a"

# Ordered exactly as the artifact stores them inside one layer (the format contract above).
SITE_SPECS: tuple[LoraSiteSpec, ...] = (
    _site("attention/query", "self_attn.q_proj", QSA, HIDDEN, QUERY_SIZE, a_object=_QUERY_GATE_A,
          hf_heads=QUERY_HEADS, hf_head_rows=QUERY_HEAD_ROWS, hf_row_begin=0,
          hf_row_end=QUERY_ROWS_PER_HEAD),
    _site("attention/gate", "self_attn.q_proj", QSA, HIDDEN, QUERY_SIZE, a_object=_QUERY_GATE_A,
          hf_heads=QUERY_HEADS, hf_head_rows=QUERY_HEAD_ROWS, hf_row_begin=QUERY_ROWS_PER_HEAD,
          hf_row_end=QUERY_HEAD_ROWS),
    _site("attention/key", "self_attn.k_proj", QSA, HIDDEN, KV_SIZE),
    _site("attention/value", "self_attn.v_proj", QSA, HIDDEN, KV_SIZE),
    _site("attention/output", "self_attn.o_proj", QSA, ATTENTION_VALUE_DIM, HIDDEN),
    _site("gdn/query_key_value", "linear_attn.in_proj_qkv", GDN, HIDDEN, GDN_CONVOLUTION_DIM),
    _site("gdn/z", "linear_attn.in_proj_z", GDN, HIDDEN, GDN_VALUE_DIM),
    _site("gdn/a", "linear_attn.in_proj_a", GDN, HIDDEN, GDN_HEADS),
    _site("gdn/b", "linear_attn.in_proj_b", GDN, HIDDEN, GDN_HEADS),
    _site("gdn/output", "linear_attn.out_proj", GDN, GDN_VALUE_DIM, HIDDEN),
    _site("moe/shared_gate", "mlp.shared_expert.gate_proj", ALL, HIDDEN, SHARED_INTERMEDIATE),
    _site("moe/shared_up", "mlp.shared_expert.up_proj", ALL, HIDDEN, SHARED_INTERMEDIATE),
    _site("moe/shared_down", "mlp.shared_expert.down_proj", ALL, SHARED_INTERMEDIATE, HIDDEN),
)

SITE_BY_KEY: dict[str, LoraSiteSpec] = {spec.key: spec for spec in SITE_SPECS}
SITE_KEYS: tuple[str, ...] = tuple(spec.key for spec in SITE_SPECS)
ALL_SITE_KEYS: frozenset[str] = frozenset(SITE_KEYS)

# Served decoder modules, by dotted path inside one layer, and the sites each feeds.
SITES_BY_MODULE: dict[str, tuple[str, ...]] = {}
for _spec in SITE_SPECS:
    SITES_BY_MODULE[_spec.hf_module] = SITES_BY_MODULE.get(_spec.hf_module, ()) + (_spec.key,)
SERVED_MODULES: tuple[str, ...] = tuple(SITES_BY_MODULE)

# Modules of the checkpoint that carry no site, matched against a dotted module path (a part
# sequence anywhere in the path), each with the reason the converter names.
UNSERVED_MODULES: tuple[tuple[str, str], ...] = (
    ("self_attn.indexer.index_qk_proj",
     "the QSA indexer projection only ranks positions for selection and carries no adapter site"),
    ("ple.key_proj", "the PLE projections carry no adapter site"),
    ("ple.value_proj", "the PLE projections carry no adapter site"),
    ("mlp.experts", "routed experts carry no adapter site (one rank-16 slot would cost ~1.8 GiB)"),
    ("mlp.shared_expert_gate", "the shared expert's sigmoid gate carries no adapter site"),
    ("mlp.gate", "the MoE router carries no adapter site"),
    ("attn_hyper_connection", "the hyper-connection maps carry no adapter site"),
    ("mlp_hyper_connection", "the hyper-connection maps carry no adapter site"),
    ("hyper_connection_mixer", "the hyper-connection maps carry no adapter site"),
    ("embed_tokens", "the token embedding carries no adapter site"),
    ("lm_head", "the Q6 output head carries no adapter site"),
)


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
    """Ordered tensor inventory: layer-major, ``SITE_SPECS`` order inside a layer, a shared
    ``lora_A`` (query and gate) at its first use."""

    if rank not in SUPPORTED_RANKS:
        raise ValueError(f"LoRA rank {rank} is not registered; supported {list(SUPPORTED_RANKS)}")
    require_sites(site_keys)
    specs: list[TensorSpec] = []
    emitted: set[str] = set()
    for layer in range(LAYERS):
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
    """Factor parameters of ``site_keys`` at ``rank``."""

    unit = SUPPORTED_RANKS[0]
    per_unit = sum(spec.shape[0] * spec.shape[1] for spec in build_tensor_specs(unit, site_keys))
    return per_unit // unit * rank


# Decision adapters: the pointer head reads the final mixer's output,
# gated_residual_read(residual, final_mixer), 2048 wide (Qwen4 has no final RMSNorm). The
# delimiters are the Qwen3.8 tokens with the same ids, inserted by id.
DECISION_READOUT = "final_mixer"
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

# Embedding adapters: a linear head [D, 2048] plus bias reads the same final-mixer output at each
# item's pooling token, ``<|endoftext|>`` (248044).
EMBEDDING_READOUT = "final_mixer"
EMBEDDING_POOLING_TOKEN = "<|endoftext|>"
