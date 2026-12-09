"""Vision tower inventory and source recipes shared by Qwen3.8 and Qwen4 targets.

Both families ship the same 27-block, 1152-wide tower with a 2x2 spatial merger;
the merger output width follows the target's text width, and the stored formats of
the tower's matrices are the target's storage choice.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.convert.common.inventory import BF16, Q4, Q5, Q6, W8, TensorSpec, tensor_spec
from tools.convert.common.recipe import Reshape, TensorRecipe, source


VISION_LAYERS = tuple(range(27))


@dataclass(frozen=True)
class VisionFormats:
    """Stored formats of the tower's matrices; every other Vision tensor is BF16."""

    patch_embedding: str  # [1152,1536]
    block_input: str  # attention qkv [3456,1152], mlp fc1 [4304,1152]
    block_output: str  # attention output [1152,1152], mlp fc2 [1152,4304]
    merger: str  # merger fc1 [4608,4608] and fc2 [text_width,4608]


# The Qwen3.6 and Qwen3.8 tower.
GROUPWISE_VISION_FORMATS = VisionFormats(patch_embedding=Q6, block_input=Q4, block_output=Q5,
                                         merger=W8)


def build_vision_specs(text_width: int, formats: VisionFormats) -> tuple[TensorSpec, ...]:
    """Build the shared Vision inventory for a target text width and storage choice."""

    specs: list[TensorSpec] = [
        tensor_spec("vision/patch_embedding", (1152, 1536), formats.patch_embedding),
        tensor_spec("vision/patch_embedding_bias", (1152,), BF16),
        tensor_spec("vision/position_embedding", (2304, 1152), BF16),
    ]

    for layer in VISION_LAYERS:
        prefix = f"vision/layers/{layer}/"
        specs.extend(
            (
                tensor_spec(prefix + "attention/qkv", (3456, 1152), formats.block_input),
                tensor_spec(prefix + "attention/qkv_bias", (3456,), BF16),
                tensor_spec(prefix + "attention/output", (1152, 1152), formats.block_output),
                tensor_spec(prefix + "attention/output_bias", (1152,), BF16),
                tensor_spec(prefix + "mlp/fc1", (4304, 1152), formats.block_input),
                tensor_spec(prefix + "mlp/fc1_bias", (4304,), BF16),
                tensor_spec(prefix + "mlp/fc2", (1152, 4304), formats.block_output),
                tensor_spec(prefix + "mlp/fc2_bias", (1152,), BF16),
                tensor_spec(prefix + "norm1/weight", (1152,), BF16),
                tensor_spec(prefix + "norm1/bias", (1152,), BF16),
                tensor_spec(prefix + "norm2/weight", (1152,), BF16),
                tensor_spec(prefix + "norm2/bias", (1152,), BF16),
            )
        )

    specs.extend(
        (
            tensor_spec("vision/merger/fc1", (4608, 4608), formats.merger),
            tensor_spec("vision/merger/fc1_bias", (4608,), BF16),
            tensor_spec("vision/merger/fc2", (text_width, 4608), formats.merger),
            tensor_spec("vision/merger/fc2_bias", (text_width,), BF16),
            tensor_spec("vision/merger/norm/weight", (1152,), BF16),
            tensor_spec("vision/merger/norm/bias", (1152,), BF16),
        )
    )
    return tuple(specs)


def build_vision_recipes(text_width: int) -> tuple[TensorRecipe, ...]:
    """Build the Vision source recipes for a target text width."""

    source_prefix = "model.visual."
    recipes: list[TensorRecipe] = [
        TensorRecipe(
            "vision/patch_embedding",
            Reshape(
                source(source_prefix + "patch_embed.proj.weight", (1152, 3, 2, 16, 16)),
                (1152, 1536),
            ),
        ),
        TensorRecipe(
            "vision/patch_embedding_bias",
            source(source_prefix + "patch_embed.proj.bias", (1152,)),
        ),
        TensorRecipe(
            "vision/position_embedding",
            source(source_prefix + "pos_embed.weight", (2304, 1152)),
        ),
    ]

    for layer in VISION_LAYERS:
        source_layer = source_prefix + f"blocks.{layer}."
        object_layer = f"vision/layers/{layer}/"
        for object_suffix, source_suffix, shape in (
            ("attention/qkv", "attn.qkv.weight", (3456, 1152)),
            ("attention/qkv_bias", "attn.qkv.bias", (3456,)),
            ("attention/output", "attn.proj.weight", (1152, 1152)),
            ("attention/output_bias", "attn.proj.bias", (1152,)),
            ("mlp/fc1", "mlp.linear_fc1.weight", (4304, 1152)),
            ("mlp/fc1_bias", "mlp.linear_fc1.bias", (4304,)),
            ("mlp/fc2", "mlp.linear_fc2.weight", (1152, 4304)),
            ("mlp/fc2_bias", "mlp.linear_fc2.bias", (1152,)),
            ("norm1/weight", "norm1.weight", (1152,)),
            ("norm1/bias", "norm1.bias", (1152,)),
            ("norm2/weight", "norm2.weight", (1152,)),
            ("norm2/bias", "norm2.bias", (1152,)),
        ):
            recipes.append(
                TensorRecipe(
                    object_layer + object_suffix,
                    source(source_layer + source_suffix, shape),
                )
            )

    for object_suffix, source_suffix, shape in (
        ("fc1", "linear_fc1.weight", (4608, 4608)),
        ("fc1_bias", "linear_fc1.bias", (4608,)),
        ("fc2", "linear_fc2.weight", (text_width, 4608)),
        ("fc2_bias", "linear_fc2.bias", (text_width,)),
        ("norm/weight", "norm.weight", (1152,)),
        ("norm/bias", "norm.bias", (1152,)),
    ):
        recipes.append(
            TensorRecipe(
                "vision/merger/" + object_suffix,
                source(source_prefix + "merger." + source_suffix, shape),
            )
        )
    return tuple(recipes)


__all__ = [
    "GROUPWISE_VISION_FORMATS",
    "VISION_LAYERS",
    "VisionFormats",
    "build_vision_recipes",
    "build_vision_specs",
]
