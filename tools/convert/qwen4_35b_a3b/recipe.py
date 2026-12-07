"""Hugging Face source recipe for Qwen4-35B-A3B.

The checkpoint is one BF16 safetensors set. Three PLE buffers
(``layer_multipliers``, ``ngram_heads_vocab_sizes``, ``ngram_heads_offsets``) are
I64 values the runtime derives from config; they are checked here and not stored.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from tools.convert.common.safetensors import ShardReader
from tools.convert.common.recipe import (
    Cast,
    Concat,
    Expression,
    Reshape,
    SOURCE_DTYPE,
    Slice,
    SourcePreflight,
    SourceTensor,
    TensorRecipe,
    Transpose,
    expression_shape,
    materialize_recipe,
    preflight_source_reader,
    source,
    source_requirements as _common_source_requirements,
    validate_recipe_coverage as _common_validate_recipe_coverage,
)
from tools.convert.qwen_vl.attention import attention_qproj_part
from tools.convert.qwen_vl.vision import build_vision_recipes

from . import inventory


TEXT = "model.language_model."
PLE_SOURCE_PREFIX = f"{TEXT}layers.{inventory.PLE_LAYER}.ple."
PLE_EMBEDDING_PREFIX = PLE_SOURCE_PREFIX + "ple_embedding."
PLE_SHARD_SOURCES = tuple(
    source(
        f"{PLE_EMBEDDING_PREFIX}ngram_embedding.shard_{shard}.weight",
        (inventory.PLE_TABLE_SHARD_ROWS, 128),
    )
    for shard in range(inventory.PLE_TABLE_SHARDS)
)
PLE_BUFFER_NAMES = (
    PLE_EMBEDDING_PREFIX + "layer_multipliers",
    PLE_EMBEDDING_PREFIX + "ngram_heads_vocab_sizes",
    PLE_EMBEDDING_PREFIX + "ngram_heads_offsets",
)


def _attention_part(source_name: str, *, gate: bool) -> Expression:
    return attention_qproj_part(
        source_name, gate, num_heads=16, hidden_size=inventory.HIDDEN
    )


def _residual_recipes(
    source_prefix: str, object_prefix: str, *, inject: bool
) -> tuple[TensorRecipe, ...]:
    recipes = [
        TensorRecipe(
            object_prefix + "norm",
            source(source_prefix + "hc_norm.weight", (inventory.STREAM_HIDDEN,)),
        ),
        TensorRecipe(
            object_prefix + "down",
            source(
                source_prefix + "input_mix_weight_down.weight",
                (inventory.HC_RANK, inventory.STREAM_HIDDEN),
            ),
        ),
        TensorRecipe(
            object_prefix + "up",
            source(
                source_prefix + "input_mix_weight_up.weight",
                (inventory.STREAM_HIDDEN, inventory.HC_RANK),
            ),
        ),
    ]
    if inject:
        recipes.append(
            TensorRecipe(
                object_prefix + "inject",
                source(
                    source_prefix + "block_inject_weight.weight",
                    (inventory.STREAMS, inventory.STREAM_HIDDEN),
                ),
            )
        )
    return tuple(recipes)


def _attention_recipes(source_prefix: str, object_prefix: str) -> tuple[TensorRecipe, ...]:
    """QSA projection rows: query | key | gate | value | index query | index key."""

    q_proj = source_prefix + "q_proj.weight"
    return (
        TensorRecipe(
            object_prefix + "query_key_gate_value_index",
            Concat(
                (
                    _attention_part(q_proj, gate=False),
                    source(source_prefix + "k_proj.weight", (512, 2048)),
                    _attention_part(q_proj, gate=True),
                    source(source_prefix + "v_proj.weight", (512, 2048)),
                    source(source_prefix + "indexer.index_qk_proj.weight", (640, 2048)),
                ),
                0,
            ),
        ),
        TensorRecipe(
            object_prefix + "query_norm",
            source(source_prefix + "q_norm.weight", (256,)),
        ),
        TensorRecipe(
            object_prefix + "key_norm",
            source(source_prefix + "k_norm.weight", (256,)),
        ),
        TensorRecipe(
            object_prefix + "index_query_norm",
            Cast(
                source(source_prefix + "indexer.q_layernorm.weight", (128,)),
                inventory.FP32,
            ),
        ),
        TensorRecipe(
            object_prefix + "index_key_norm",
            Cast(
                source(source_prefix + "indexer.k_layernorm.weight", (128,)),
                inventory.FP32,
            ),
        ),
        TensorRecipe(
            object_prefix + "output",
            source(source_prefix + "o_proj.weight", (2048, 4096)),
        ),
    )


def _gdn_recipes(source_prefix: str, object_prefix: str) -> tuple[TensorRecipe, ...]:
    convolution = source(source_prefix + "conv1d.weight", (8192, 1, 4))
    return (
        TensorRecipe(
            object_prefix + "a_log",
            Cast(source(source_prefix + "A_log", (32,)), inventory.FP32),
        ),
        TensorRecipe(
            object_prefix + "dt_bias",
            Cast(source(source_prefix + "dt_bias", (32,)), inventory.FP32),
        ),
        TensorRecipe(
            object_prefix + "convolution",
            Transpose(Reshape(Slice(convolution, 1, 0, 1), (8192, 4)), (1, 0)),
        ),
        TensorRecipe(
            object_prefix + "a_b_projection",
            Concat(
                (
                    source(source_prefix + "in_proj_a.weight", (32, 2048)),
                    source(source_prefix + "in_proj_b.weight", (32, 2048)),
                ),
                0,
            ),
        ),
        TensorRecipe(
            object_prefix + "query_key_value_z",
            Concat(
                (
                    source(source_prefix + "in_proj_qkv.weight", (8192, 2048)),
                    source(source_prefix + "in_proj_z.weight", (4096, 2048)),
                ),
                0,
            ),
        ),
        TensorRecipe(
            object_prefix + "norm",
            source(source_prefix + "norm.weight", (128,)),
        ),
        TensorRecipe(
            object_prefix + "output",
            source(source_prefix + "out_proj.weight", (2048, 4096)),
        ),
    )


def _moe_recipes(source_prefix: str, object_prefix: str) -> tuple[TensorRecipe, ...]:
    """Expert-major sparse MoE, identical in storage to Qwen3.6-35B-A3B.

    ``stored_row(e,p,r) = e*1024 + p*512 + r`` for gate/up is a contiguous
    reshape of the expert-major, half-split source.
    """

    return (
        TensorRecipe(
            object_prefix + "router_shared_gate",
            Concat(
                (
                    source(source_prefix + "gate.weight", (256, 2048)),
                    source(source_prefix + "shared_expert_gate.weight", (1, 2048)),
                ),
                0,
            ),
        ),
        TensorRecipe(
            object_prefix + "routed_gate_up",
            Reshape(
                source(source_prefix + "experts.gate_up_proj", (256, 1024, 2048)),
                (262144, 2048),
            ),
        ),
        TensorRecipe(
            object_prefix + "routed_down",
            Reshape(
                source(source_prefix + "experts.down_proj", (256, 2048, 512)),
                (524288, 512),
            ),
        ),
        TensorRecipe(
            object_prefix + "shared_gate_up",
            Concat(
                (
                    source(source_prefix + "shared_expert.gate_proj.weight", (512, 2048)),
                    source(source_prefix + "shared_expert.up_proj.weight", (512, 2048)),
                ),
                0,
            ),
        ),
        TensorRecipe(
            object_prefix + "shared_down",
            source(source_prefix + "shared_expert.down_proj.weight", (2048, 512)),
        ),
    )


def _ple_recipes() -> tuple[TensorRecipe, ...]:
    prefix = PLE_SOURCE_PREFIX
    convolution = source(prefix + "conv1d.weight", (8192, 1, 4))
    return (
        TensorRecipe(
            "text/ple/key_projection",
            source(prefix + "key_proj.weight", (8192, 2048)),
        ),
        TensorRecipe(
            "text/ple/value_projection",
            source(prefix + "value_proj.weight", (2048, 2048)),
        ),
        TensorRecipe("text/ple/key_norm", source(prefix + "norm_key.weight", (8192,))),
        TensorRecipe(
            "text/ple/query_norm", source(prefix + "norm_query.weight", (8192,))
        ),
        TensorRecipe("text/ple/conv_norm", source(prefix + "norm_conv.weight", (8192,))),
        TensorRecipe(
            "text/ple/convolution",
            Transpose(Reshape(Slice(convolution, 1, 0, 1), (8192, 4)), (1, 0)),
        ),
    )


def _build_text_core_recipes() -> tuple[TensorRecipe, ...]:
    recipes: list[TensorRecipe] = [
        TensorRecipe(
            "text/token_embedding",
            source(TEXT + "embed_tokens.weight", (inventory.VOCAB_ROWS, 2048)),
        )
    ]
    for layer in inventory.TEXT_LAYERS:
        if layer == inventory.PLE_LAYER:
            recipes.extend(_ple_recipes())
        source_prefix = f"{TEXT}layers.{layer}."
        object_prefix = f"text/layers/{layer}/"
        recipes.extend(
            _residual_recipes(
                source_prefix + "attn_hyper_connection.",
                object_prefix + "attention_hc/",
                inject=True,
            )
        )
        if layer in inventory.QSA_LAYERS:
            recipes.extend(
                _attention_recipes(source_prefix + "self_attn.", object_prefix + "attention/")
            )
        else:
            recipes.extend(
                _gdn_recipes(source_prefix + "linear_attn.", object_prefix + "gdn/")
            )
        recipes.extend(
            _residual_recipes(
                source_prefix + "mlp_hyper_connection.",
                object_prefix + "moe_hc/",
                inject=True,
            )
        )
        recipes.extend(_moe_recipes(source_prefix + "mlp.", object_prefix + "moe/"))

    recipes.extend(
        _residual_recipes(
            TEXT + "hyper_connection_mixer.", "text/final_mixer/", inject=False
        )
    )
    recipes.append(
        TensorRecipe(
            "text/output_head", source("lm_head.weight", (inventory.VOCAB_ROWS, 2048))
        )
    )
    return tuple(recipes)


def _build_mtp_recipes() -> tuple[TensorRecipe, ...]:
    layer = "mtp.layers.0."
    return (
        TensorRecipe(
            "mtp/embedding_norm", source("mtp.pre_fc_norm_embedding.weight", (2048,))
        ),
        TensorRecipe(
            "mtp/hidden_norm", source("mtp.pre_fc_norm_hidden.weight", (8192,))
        ),
        TensorRecipe(
            "mtp/embedding_projection", source("mtp.fc_embedding.weight", (2048, 2048))
        ),
        TensorRecipe(
            "mtp/hidden_projection", source("mtp.fc_hidden.weight", (2048, 2048))
        ),
        *_residual_recipes(
            layer + "attn_hyper_connection.", "mtp/layer/attention_hc/", inject=True
        ),
        *_attention_recipes(layer + "self_attn.", "mtp/layer/attention/"),
        *_residual_recipes(
            layer + "mlp_hyper_connection.", "mtp/layer/moe_hc/", inject=True
        ),
        *_moe_recipes(layer + "mlp.", "mtp/layer/moe/"),
        *_residual_recipes(
            "mtp.hyper_connection_mixer.", "mtp/final_mixer/", inject=False
        ),
    )


def ple_table_recipe(ple_format: str) -> TensorRecipe:
    """The n-gram table is the 128 checkpoint shards concatenated in numeric order.

    This matches the pinned Transformers loader, which concatenates
    ``ngram_embedding.shard_*.weight`` along rows after a numeric-suffix sort.
    The converter streams the shards; this recipe exists for coverage checks.
    """

    inventory.ple_table_spec(ple_format)
    return TensorRecipe(inventory.PLE_TABLE_OBJECT, Concat(PLE_SHARD_SOURCES, 0))


DEVICE_RECIPE_SPECS = (
    _build_text_core_recipes()
    + _build_mtp_recipes()
    + build_vision_recipes(inventory.HIDDEN)
)
DEVICE_RECIPES_BY_NAME = {item.object_name: item for item in DEVICE_RECIPE_SPECS}


def recipe_specs(ple_format: str) -> tuple[TensorRecipe, ...]:
    return DEVICE_RECIPE_SPECS + (ple_table_recipe(ple_format),)


def source_requirements() -> dict[str, SourceTensor]:
    return _common_source_requirements(recipe_specs(inventory.DEFAULT_PLE_FORMAT))


def validate_recipe_coverage() -> None:
    """Every stored object has one recipe and every checkpoint tensor is consumed."""

    for ple_format in inventory.PLE_TABLE_FORMATS:
        _common_validate_recipe_coverage(
            recipe_specs(ple_format), inventory.tensor_specs(ple_format)
        )
    requirements = source_requirements()
    if {item.dtype for item in requirements.values()} != {SOURCE_DTYPE}:
        raise ValueError("Qwen4 source recipes must contain only BF16 tensors")
    if set(requirements) & set(PLE_BUFFER_NAMES):
        raise ValueError("PLE hash buffers are validated, not stored")


# --- PLE hash buffers -------------------------------------------------------

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(value: int) -> int:
    value = (value + _GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _is_prime(value: int) -> bool:
    if value < 2 or value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def expected_ple_buffers(ple_index: int = 0) -> dict[str, list[int]]:
    """Hash constants of PLE index ``ple_index`` from config alone.

    This is the derivation ``ninfer::ops::make_ngram_parameters`` implements.
    """

    half_bound = ((1 << 63) - 1) // inventory.VOCAB_ROWS // 2
    base_seed = inventory.NGRAM_SEED + 10007 * ple_index
    multipliers = [
        2 * (_splitmix64((base_seed + _GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(inventory.NGRAM_SIZE)
    ]
    sizes: list[int] = []
    candidate = inventory.NGRAM_VOCAB_BASE - 1
    for head in range((ple_index + 1) * inventory.NGRAM_HEADS):
        candidate += 1
        while not _is_prime(candidate):
            candidate += 1
        if head // inventory.NGRAM_HEADS == ple_index:
            sizes.append(candidate)
    offsets = [sum(sizes[:head]) for head in range(len(sizes))]
    return {
        PLE_BUFFER_NAMES[0]: multipliers,
        PLE_BUFFER_NAMES[1]: sizes,
        PLE_BUFFER_NAMES[2]: offsets,
    }


def validate_ple_buffers(reader: ShardReader) -> dict[str, object]:
    expected = expected_ple_buffers()
    for name, values in expected.items():
        actual = reader.get(name)
        if actual.dtype != torch.int64 or actual.tolist() != values:
            raise ValueError(f"{name} differs from the config-derived hash constants")
    sizes = expected[PLE_BUFFER_NAMES[1]]
    used = sum(sizes)
    padded = -(-used // inventory.NGRAM_ROW_DIVISOR) * inventory.NGRAM_ROW_DIVISOR
    if padded != inventory.PLE_TABLE_ROWS:
        raise ValueError(f"PLE table rows {inventory.PLE_TABLE_ROWS} != padded {padded}")
    return {
        "multipliers": expected[PLE_BUFFER_NAMES[0]],
        "head_sizes": sizes,
        "used_rows": used,
        "padded_rows": padded,
    }


def preflight_sources(model_dir: str | Path) -> tuple[SourcePreflight, dict[str, object]]:
    """Require the exact checkpoint name set, shapes and dtypes, and the hash buffers."""

    model = Path(model_dir)
    requirements = source_requirements()
    reader = ShardReader.from_index(model / "model.safetensors.index.json")
    with reader:
        actual = set(reader.names)
        required = set(requirements) | set(PLE_BUFFER_NAMES)
        if actual != required:
            missing = sorted(required - actual)[:8]
            extra = sorted(actual - required)[:8]
            raise ValueError(
                f"Qwen4 checkpoint inventory differs: missing={missing!r} extra={extra!r}"
            )
        hashes = validate_ple_buffers(reader)
        return preflight_source_reader(reader, recipe_specs(inventory.DEFAULT_PLE_FORMAT)), hashes


__all__ = [
    "DEVICE_RECIPES_BY_NAME",
    "DEVICE_RECIPE_SPECS",
    "PLE_BUFFER_NAMES",
    "PLE_SHARD_SOURCES",
    "ShardReader",
    "TensorRecipe",
    "expected_ple_buffers",
    "expression_shape",
    "materialize_recipe",
    "ple_table_recipe",
    "preflight_sources",
    "recipe_specs",
    "source_requirements",
    "validate_ple_buffers",
    "validate_recipe_coverage",
]
