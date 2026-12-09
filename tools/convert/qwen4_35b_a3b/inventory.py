"""Persistent-object contract for the Qwen4-35B-A3B target.

This module owns the complete ordered inventory. Source-checkpoint names and
transformations live in :mod:`recipe`. The PLE n-gram table is the last object
and is stored in one of two row-record formats; every other object is fixed.
"""

from __future__ import annotations

from tools.convert.common.inventory import (
    BF16,
    CONTIGUOUS_LAYOUT,
    FORMAT_NAMES as _COMMON_FORMAT_NAMES,
    FP32,
    NL4,
    Q4,
    Q5,
    Q6,
    ROW_RECORD_LAYOUT,
    ROW_SPLIT_LAYOUT,
    SUPERBLOCK_LAYOUT,
    ResourceSpec,
    StoredObjectSpec,
    TensorSpec,
    W8,
    row_record_spec,
    tensor_spec,
)
from tools.convert.qwen_vl.vision import VisionFormats, build_vision_specs


MODEL_ID = "qwen4-35b-a3b"
WEIGHTS_ID = "groupwise-int"
TARGET_KEY = "qwen4_35b_a3b"

HIDDEN = 2048
STREAMS = 4
STREAM_HIDDEN = STREAMS * HIDDEN
HC_RANK = 256
VOCAB_ROWS = 248320
TEXT_LAYERS = tuple(range(40))
QSA_LAYERS = tuple(range(3, 40, 4))
GDN_LAYERS = tuple(layer for layer in TEXT_LAYERS if layer not in QSA_LAYERS)
PLE_LAYER = 1
# N-gram hash: n=3, eight heads per n-gram order, PLE index 0 (config ple_layer_ids=[2]).
NGRAM_SIZE = 3
NGRAM_HEADS = 16
NGRAM_VOCAB_BASE = 10_000_000
NGRAM_SEED = 1234
NGRAM_ROW_DIVISOR = 512
# 128 checkpoint shards of 1,250,028 rows: sixteen prime-sized hash heads padded to 512.
PLE_TABLE_SHARDS = 128
PLE_TABLE_SHARD_ROWS = 1_250_028
PLE_TABLE_ROWS = PLE_TABLE_SHARDS * PLE_TABLE_SHARD_ROWS
PLE_TABLE_FORMATS = (Q4, W8)
DEFAULT_PLE_FORMAT = Q4
# Routed experts of every text layer and of the MTP layer: NL4 super-block gate/up and Q5
# down, the allocation Section 14 of the artifact reference selects.
ROUTED_EXPERT_FORMATS = (NL4, Q5)
FORMAT_NAMES = _COMMON_FORMAT_NAMES + (NL4,)
LAYOUT_NAMES = (CONTIGUOUS_LAYOUT, ROW_SPLIT_LAYOUT, ROW_RECORD_LAYOUT, SUPERBLOCK_LAYOUT)

PLE_TABLE_OBJECT = "text/ple/table"

# Frontend resources: artifact name -> (checkpoint-relative source, pinned SHA-256).
# The byte-level BPE vocabulary ships as tokenizer-compat/tokenizer.json, the
# Transformers-compatible form of tiktoken.model.
RESOURCE_SOURCES = {
    "frontend/tokenizer.json": (
        "tokenizer-compat/tokenizer.json",
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    ),
    "frontend/tokenizer_config.json": (
        "tokenizer_config.json",
        "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    ),
    "frontend/generation_config.json": (
        "generation_config.json",
        "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    ),
    "frontend/preprocessor_config.json": (
        "preprocessor_config.json",
        "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b",
    ),
    "frontend/video_preprocessor_config.json": (
        "video_preprocessor_config.json",
        "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a",
    ),
}
RESOURCE_SPECS = tuple(ResourceSpec(name) for name in RESOURCE_SOURCES)


def _residual_specs(prefix: str, *, inject: bool) -> tuple[TensorSpec, ...]:
    specs = [
        tensor_spec(prefix + "norm", (STREAM_HIDDEN,), BF16),
        tensor_spec(prefix + "down", (HC_RANK, STREAM_HIDDEN), W8),
        tensor_spec(prefix + "up", (STREAM_HIDDEN, HC_RANK), W8),
    ]
    if inject:
        specs.append(tensor_spec(prefix + "inject", (STREAMS, STREAM_HIDDEN), BF16))
    return tuple(specs)


def _attention_specs(prefix: str) -> tuple[TensorSpec, ...]:
    return (
        tensor_spec(prefix + "query_key_gate_value_index", (9856, HIDDEN), W8),
        tensor_spec(prefix + "query_norm", (256,), BF16),
        tensor_spec(prefix + "key_norm", (256,), BF16),
        tensor_spec(prefix + "index_query_norm", (128,), FP32),
        tensor_spec(prefix + "index_key_norm", (128,), FP32),
        tensor_spec(prefix + "output", (HIDDEN, 4096), W8),
    )


def _moe_specs(prefix: str, expert_formats: tuple[str, str]) -> tuple[TensorSpec, ...]:
    gate_up, down = expert_formats
    return (
        tensor_spec(prefix + "router_shared_gate", (257, HIDDEN), BF16),
        tensor_spec(prefix + "routed_gate_up", (262144, HIDDEN), gate_up),
        tensor_spec(prefix + "routed_down", (524288, 512), down),
        tensor_spec(prefix + "shared_gate_up", (1024, HIDDEN), W8),
        tensor_spec(prefix + "shared_down", (HIDDEN, 512), W8),
    )


def _ple_specs() -> tuple[TensorSpec, ...]:
    return (
        tensor_spec("text/ple/key_projection", (STREAM_HIDDEN, HIDDEN), W8),
        tensor_spec("text/ple/value_projection", (HIDDEN, HIDDEN), W8),
        tensor_spec("text/ple/key_norm", (STREAM_HIDDEN,), BF16),
        tensor_spec("text/ple/query_norm", (STREAM_HIDDEN,), BF16),
        tensor_spec("text/ple/conv_norm", (STREAM_HIDDEN,), BF16),
        tensor_spec("text/ple/convolution", (4, STREAM_HIDDEN), BF16),
    )


def _build_text_core_specs() -> tuple[TensorSpec, ...]:
    specs: list[TensorSpec] = [
        tensor_spec("text/token_embedding", (VOCAB_ROWS, HIDDEN), W8),
    ]
    for layer in TEXT_LAYERS:
        if layer == PLE_LAYER:
            specs.extend(_ple_specs())
        prefix = f"text/layers/{layer}/"
        specs.extend(_residual_specs(prefix + "attention_hc/", inject=True))
        if layer in QSA_LAYERS:
            specs.extend(_attention_specs(prefix + "attention/"))
        else:
            specs.extend(
                (
                    tensor_spec(prefix + "gdn/a_log", (32,), FP32),
                    tensor_spec(prefix + "gdn/dt_bias", (32,), FP32),
                    tensor_spec(prefix + "gdn/convolution", (4, 8192), BF16),
                    tensor_spec(prefix + "gdn/a_b_projection", (64, HIDDEN), BF16),
                    tensor_spec(prefix + "gdn/query_key_value_z", (12288, HIDDEN), W8),
                    tensor_spec(prefix + "gdn/norm", (128,), BF16),
                    tensor_spec(prefix + "gdn/output", (HIDDEN, 4096), W8),
                )
            )
        specs.extend(_residual_specs(prefix + "moe_hc/", inject=True))
        specs.extend(_moe_specs(prefix + "moe/", ROUTED_EXPERT_FORMATS))

    specs.extend(_residual_specs("text/final_mixer/", inject=False))
    specs.append(tensor_spec("text/output_head", (VOCAB_ROWS, HIDDEN), Q6))
    return tuple(specs)


def _build_mtp_specs() -> tuple[TensorSpec, ...]:
    return (
        tensor_spec("mtp/embedding_norm", (HIDDEN,), BF16),
        tensor_spec("mtp/hidden_norm", (STREAM_HIDDEN,), BF16),
        tensor_spec("mtp/embedding_projection", (HIDDEN, HIDDEN), W8),
        tensor_spec("mtp/hidden_projection", (HIDDEN, HIDDEN), W8),
        *_residual_specs("mtp/layer/attention_hc/", inject=True),
        *_attention_specs("mtp/layer/attention/"),
        *_residual_specs("mtp/layer/moe_hc/", inject=True),
        *_moe_specs("mtp/layer/moe/", ROUTED_EXPERT_FORMATS),
        *_residual_specs("mtp/final_mixer/", inject=False),
    )


def ple_table_spec(numeric_format: str) -> TensorSpec:
    if numeric_format not in PLE_TABLE_FORMATS:
        raise ValueError(f"PLE table format must be one of {PLE_TABLE_FORMATS}")
    return row_record_spec(PLE_TABLE_OBJECT, (PLE_TABLE_ROWS, 128), numeric_format)


TEXT_CORE_TENSOR_SPECS = _build_text_core_specs()
MTP_TENSOR_SPECS = _build_mtp_specs()
# Qwen4 stores Vision at checkpoint BF16: any stored Vision quantization moves video answers past
# the runtime limit (qwen4-35b-a3b-artifact.md Section 14.5).
VISION_FORMATS = VisionFormats(patch_embedding=BF16, block_input=BF16, block_output=BF16,
                               merger=BF16)
VISION_TENSOR_SPECS = build_vision_specs(HIDDEN, VISION_FORMATS)
DEVICE_TENSOR_SPECS = TEXT_CORE_TENSOR_SPECS + MTP_TENSOR_SPECS + VISION_TENSOR_SPECS


def tensor_specs(ple_format: str) -> tuple[TensorSpec, ...]:
    """Every tensor in writer order; the mapped-host PLE table is last."""

    return DEVICE_TENSOR_SPECS + (ple_table_spec(ple_format),)


def object_specs(ple_format: str) -> tuple[StoredObjectSpec, ...]:
    return RESOURCE_SPECS + tensor_specs(ple_format)


def format_counts(ple_format: str) -> dict[str, int]:
    specs = tensor_specs(ple_format)
    return {name: sum(spec.format == name for spec in specs) for name in FORMAT_NAMES}


def layout_counts(ple_format: str) -> dict[str, int]:
    specs = tensor_specs(ple_format)
    return {name: sum(spec.layout == name for spec in specs) for name in LAYOUT_NAMES}


__all__ = [
    "DEFAULT_PLE_FORMAT",
    "DEVICE_TENSOR_SPECS",
    "GDN_LAYERS",
    "MODEL_ID",
    "MTP_TENSOR_SPECS",
    "PLE_LAYER",
    "PLE_TABLE_FORMATS",
    "PLE_TABLE_OBJECT",
    "PLE_TABLE_ROWS",
    "ROUTED_EXPERT_FORMATS",
    "QSA_LAYERS",
    "RESOURCE_SOURCES",
    "RESOURCE_SPECS",
    "TARGET_KEY",
    "TEXT_CORE_TENSOR_SPECS",
    "TEXT_LAYERS",
    "VISION_TENSOR_SPECS",
    "WEIGHTS_ID",
    "format_counts",
    "layout_counts",
    "object_specs",
    "ple_table_spec",
    "tensor_specs",
]
