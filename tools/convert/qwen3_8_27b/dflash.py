"""Optional DFlash 2 drafter companion of the Qwen3.8-27B artifact.

The z-lab DFlash 2 drafter (``DRAFTER_REPOSITORY`` at ``DRAFTER_REVISION``) is appended after the
base inventory when the converter receives ``--dflash``. Its projections use Q4G64 because the
target verifies every proposal; norms, convolution base kernels and the candidate selector stay
BF16. The selector codebooks are lookup tables and are never quantized.
"""

from __future__ import annotations

from pathlib import Path

from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8.common.recipe import (
    Concat,
    SourcePreflight,
    TensorRecipe,
    preflight_source_reader,
    source,
)

from . import base_inventory as inventory

DRAFTER_REPOSITORY = "z-lab/Qwen3.8-27B-DFlash2"
DRAFTER_REVISION = "50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
SOURCE_FILE = "model.safetensors"

LAYERS = 5
HIDDEN = 5120
INTERMEDIATE = 17408
QUERY = 4096
KV = 1024
FEATURE_ROWS = 5 * HIDDEN
CONVOLUTION_ROWS = 2 * 2 * (HIDDEN // 16)
SELECTOR_RANK = 256
VOCABULARY = 248320

EXPECTED_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "hidden_size": HIDDEN,
    "intermediate_size": INTERMEDIATE,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "sliding_window": 2048,
    "is_causal": False,
    "rms_norm_eps": 1e-06,
    "vocab_size": VOCABULARY,
}
EXPECTED_DFLASH_CONFIG = {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 248070,
    "selector_rank": SELECTOR_RANK,
    "selector_top_k": 16,
    "target_layer_ids": [5, 19, 33, 47, 61],
}

_tensor = inventory.tensor_spec
BF16 = inventory.BF16
Q4 = inventory.Q4


def _build_specs() -> tuple[inventory.TensorSpec, ...]:
    specs = [
        _tensor("dflash/feature_projection", (HIDDEN, FEATURE_ROWS), Q4),
        _tensor("dflash/context_norm", (HIDDEN,), BF16),
    ]
    for layer in range(LAYERS):
        prefix = f"dflash/layers/{layer}/"
        specs.extend(
            (
                _tensor(prefix + "input_norm", (HIDDEN,), BF16),
                _tensor(prefix + "attention_convolution/projection", (CONVOLUTION_ROWS, HIDDEN), Q4),
                _tensor(prefix + "attention_convolution/base", (2, 2, HIDDEN), BF16),
                _tensor(prefix + "attention/query_key_value", (QUERY + 2 * KV, HIDDEN), Q4),
                _tensor(prefix + "attention/query_norm", (128,), BF16),
                _tensor(prefix + "attention/key_norm", (128,), BF16),
                _tensor(prefix + "attention/output", (HIDDEN, QUERY), Q4),
                _tensor(prefix + "post_attention_norm", (HIDDEN,), BF16),
                _tensor(prefix + "mlp_convolution/projection", (CONVOLUTION_ROWS, HIDDEN), Q4),
                _tensor(prefix + "mlp_convolution/base", (2, 2, HIDDEN), BF16),
                _tensor(prefix + "mlp/gate_up", (2 * INTERMEDIATE, HIDDEN), Q4),
                _tensor(prefix + "mlp/down", (HIDDEN, INTERMEDIATE), Q4),
            )
        )
    specs.extend(
        (
            _tensor("dflash/final_norm", (HIDDEN,), BF16),
            _tensor("dflash/selector/hidden_projection", (SELECTOR_RANK, HIDDEN), BF16),
            _tensor("dflash/selector/predecessor_codebook", (VOCABULARY, SELECTOR_RANK), BF16),
            _tensor("dflash/selector/successor_codebook", (VOCABULARY, SELECTOR_RANK), BF16),
        )
    )
    return tuple(specs)


def _build_recipes() -> tuple[TensorRecipe, ...]:
    recipes = [
        TensorRecipe("dflash/feature_projection", source("fc.weight", (HIDDEN, FEATURE_ROWS))),
        TensorRecipe("dflash/context_norm", source("hidden_norm.weight", (HIDDEN,))),
    ]
    for layer in range(LAYERS):
        prefix = f"dflash/layers/{layer}/"
        src = f"layers.{layer}."
        recipes.extend(
            (
                TensorRecipe(prefix + "input_norm", source(src + "input_layernorm.weight", (HIDDEN,))),
                TensorRecipe(
                    prefix + "attention_convolution/projection",
                    source(src + "attention_conv.kernel_projection.weight", (CONVOLUTION_ROWS, HIDDEN)),
                ),
                TensorRecipe(
                    prefix + "attention_convolution/base",
                    source(src + "attention_conv.base_kernel", (2, 2, HIDDEN)),
                ),
                TensorRecipe(
                    prefix + "attention/query_key_value",
                    Concat(
                        (
                            source(src + "self_attn.q_proj.weight", (QUERY, HIDDEN)),
                            source(src + "self_attn.k_proj.weight", (KV, HIDDEN)),
                            source(src + "self_attn.v_proj.weight", (KV, HIDDEN)),
                        ),
                        0,
                    ),
                ),
                TensorRecipe(prefix + "attention/query_norm", source(src + "self_attn.q_norm.weight", (128,))),
                TensorRecipe(prefix + "attention/key_norm", source(src + "self_attn.k_norm.weight", (128,))),
                TensorRecipe(prefix + "attention/output", source(src + "self_attn.o_proj.weight", (HIDDEN, QUERY))),
                TensorRecipe(
                    prefix + "post_attention_norm",
                    source(src + "post_attention_layernorm.weight", (HIDDEN,)),
                ),
                TensorRecipe(
                    prefix + "mlp_convolution/projection",
                    source(src + "mlp_conv.kernel_projection.weight", (CONVOLUTION_ROWS, HIDDEN)),
                ),
                TensorRecipe(prefix + "mlp_convolution/base", source(src + "mlp_conv.base_kernel", (2, 2, HIDDEN))),
                TensorRecipe(
                    prefix + "mlp/gate_up",
                    Concat(
                        (
                            source(src + "mlp.gate_proj.weight", (INTERMEDIATE, HIDDEN)),
                            source(src + "mlp.up_proj.weight", (INTERMEDIATE, HIDDEN)),
                        ),
                        0,
                    ),
                ),
                TensorRecipe(prefix + "mlp/down", source(src + "mlp.down_proj.weight", (HIDDEN, INTERMEDIATE))),
            )
        )
    recipes.extend(
        (
            TensorRecipe("dflash/final_norm", source("norm.weight", (HIDDEN,))),
            TensorRecipe(
                "dflash/selector/hidden_projection",
                source("candidate_selector.hidden_projection.weight", (SELECTOR_RANK, HIDDEN)),
            ),
            TensorRecipe(
                "dflash/selector/predecessor_codebook",
                source("candidate_selector.predecessor_codebook", (VOCABULARY, SELECTOR_RANK)),
            ),
            TensorRecipe(
                "dflash/selector/successor_codebook",
                source("candidate_selector.successor_codebook", (VOCABULARY, SELECTOR_RANK)),
            ),
        )
    )
    return tuple(recipes)


TENSOR_SPECS = _build_specs()
RECIPE_SPECS = _build_recipes()
RECIPES_BY_NAME = {recipe.object_name: recipe for recipe in RECIPE_SPECS}

if tuple(spec.name for spec in TENSOR_SPECS) != tuple(recipe.object_name for recipe in RECIPE_SPECS):
    raise RuntimeError("DFlash inventory and recipes differ")


def validate_config(drafter_dir: str | Path) -> dict[str, object]:
    import json

    config = json.loads((Path(drafter_dir) / "config.json").read_text())
    for key, expected in EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(f"DFlash config {key}={config.get(key)!r}, expected {expected!r}")
    dflash = config.get("dflash_config", {})
    for key, expected in EXPECTED_DFLASH_CONFIG.items():
        if dflash.get(key) != expected:
            raise ValueError(f"DFlash dflash_config.{key}={dflash.get(key)!r}, expected {expected!r}")
    if config.get("layer_types") != ["sliding_attention"] * LAYERS:
        raise ValueError("DFlash layers must all be sliding attention")
    if config.get("rope_parameters", {}).get("rope_theta") != 10000000:
        raise ValueError("DFlash RoPE theta must be 1e7")
    return {"repository": DRAFTER_REPOSITORY, "revision": DRAFTER_REVISION, **EXPECTED_DFLASH_CONFIG}


def open_reader(drafter_dir: str | Path) -> ShardReader:
    return ShardReader.from_file(Path(drafter_dir) / SOURCE_FILE)


def preflight(drafter_dir: str | Path) -> SourcePreflight:
    with open_reader(drafter_dir) as reader:
        return preflight_source_reader(reader, RECIPE_SPECS)
