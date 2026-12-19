"""Closed native inventory of muse-glimmer-1.5-30b/int4, independent of the source headers.

Every object preserves its source words exactly. A Q4 matrix keeps every uint4 code, binary16
scale and fractional offset (or Vision minimum) in a registered affine layout; a Vision INT8
matrix keeps its codes and binary16 scales in ``row-split-k128-v1``; every BF16 tensor is copied
verbatim. q_proj and k_proj rows stay in the checkpoint's half-split (rotate_half) order.
"""

from __future__ import annotations

from dataclasses import dataclass

from tools.artifact.container import ArtifactIdentity, TensorSpec

IDENTITY = ArtifactIdentity("muse-glimmer-1.5-30b", "int4")
REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
ASSISTANT_REVISION = "1966a87abdb368b106ae19d1382667ecf6d0b928"

# Frontend resources the family frontend and Vision preprocessing read, by checkpoint file name.
RESOURCES = {
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
    "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    "generation_config.json": "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9",
    "processor_config.json": "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8",
}
CONFIGS = {
    "config.json": "b528fab55c1add21d3620bd6cb65b5e84d132db9930d1be86ad51563885f2711",
    "packed_quant_config.json": "063f279b034c50326929bfde66c07a1ca3303e14388c5ba735f97a87d63bf791",
    "qat_quantization_spec.json": "2b69af0930bc4a62cf8756f9c9e586fe32a20131d05e2e65ce07030e583fd87a",
}
ASSISTANT_CONFIGS = {
    "config.json": "f513e471699003d152b5bebebe8c79eae13847deb014818500339fa0d6b6cf34",
    "packed_quant_config.json": "825d068c2cc2506fb5ad0335a963bf6013ee655392c0dea5016e8aa65359714d",
}
ASSISTANT_FILE = "model.safetensors"

HIDDEN = 6656
INTERMEDIATE = 19968
VOCABULARY = 202048
LAYERS = 52
QUERY = 32 * 128
KV = 2 * 128

ASSISTANT_LAYERS = 5
ASSISTANT_KV = 8 * 128
ASSISTANT_TAPS = 5
CONVOLUTION_ROWS = 2 * 2 * (HIDDEN // 16)
SELECTOR_RANK = 256

VISION_LAYERS = 50
VISION_WIDTH = 1536
VISION_MLP = 8960
VISION_PATCH = 3 * 2 * 14 * 14
VISION_POSITIONS = 32 * 32
ADAPTER_INPUT = 4 * VISION_WIDTH
ADAPTER_WIDTH = 4096

# Probe objects whose presence decides an optional region (src/targets/muse_glimmer_1_5_30b).
VISION_PROBE = "vision/projection"
ASSISTANT_PROBE = "assistant/feature_projection"

TEXT_CONFIG = {
    "hidden_size": HIDDEN,
    "intermediate_size": INTERMEDIATE,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": VOCABULARY,
    "sliding_window": 2048,
    "rms_norm_eps": 1e-05,
    "post_norm_eps": 1e-08,
    "qk_scale_factor": 3.87,
    "output_multiplier": 0.19611613513818404,
    "final_logit_softcapping": 20.0,
    "attention_bias": False,
    "tie_word_embeddings": False,
    "hidden_activation": "silu",
    "bos_token_id": 200000,
    "eos_token_id": 200001,
    "pad_token_id": 200018,
    "layer_types": [
        "full_attention" if i % 4 == 3 else "sliding_attention" for i in range(LAYERS)
    ],
}
VISION_CONFIG = {
    "hidden_size": VISION_WIDTH,
    "intermediate_size": VISION_MLP,
    "num_hidden_layers": VISION_LAYERS,
    "num_attention_heads": 16,
    "patch_size": 14,
    "patch_temporal": 2,
    "merge_size": 2,
    "pos_emb_height": 32,
    "pos_emb_width": 32,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-05,
}
ROOT_CONFIG = {
    "architectures": ["MuseGlimmerForConditionalGeneration"],
    "image_token_id": 200092,
    "video_token_id": 200091,
    "out_hidden_size": ADAPTER_INPUT,
    "projector_hidden_size": ADAPTER_WIDTH,
}
ASSISTANT_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "hidden_size": HIDDEN,
    "intermediate_size": INTERMEDIATE,
    "num_hidden_layers": ASSISTANT_LAYERS,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": VOCABULARY,
    "sliding_window": 2048,
    "is_causal": False,
    "rms_norm_eps": 1e-05,
    "num_target_layers": LAYERS,
}
ASSISTANT_DFLASH_CONFIG = {
    "block_size": 16,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": SELECTOR_RANK,
    "selector_top_k": 16,
}

# kind -> (format, layout)
STORAGE = {
    "bf16": ("BF16", "contiguous-le-v1"),
    "q4g256": ("Q4G256_F16SO", "affine-n8-k128-v1"),
    "q4g256-row": ("Q4G256_F16SO", "affine-row-v1"),
    "q4g32": ("Q4G32_F16SM", "affine-n8-k128-v1"),
    "w8": ("W8G32_F16S", "row-split-k128-v1"),
}
GROUP = {"q4g256": 256, "q4g256-row": 256, "q4g32": 32, "w8": 32}


@dataclass(frozen=True)
class Binding:
    spec: TensorSpec
    region: str  # "text", "assistant" or "vision"
    kind: str  # a STORAGE key
    source: str  # the tensor name for bf16, else the module prefix

    def sources(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Every source tensor this object consumes, with its safetensors dtype and shape."""
        shape = self.spec.shape
        if self.kind == "bf16":
            return {self.source: ("BF16", shape)}
        n, k = shape
        groups = (n, k // GROUP[self.kind])
        if self.kind == "w8":
            return {
                self.source + ".weight": ("I8", shape),
                self.source + ".weight_scale": ("F16", groups),
            }
        second = "weight_min" if self.kind == "q4g32" else "weight_offset"
        return {
            self.source + ".weight_packed": ("U8", (n, k // 2)),
            self.source + ".weight_scale": ("F16", groups),
            self.source + "." + second: ("F16", groups),
        }


def _binding(name, shape, kind, region, source):
    fmt, layout = STORAGE[kind]
    return Binding(TensorSpec(name, tuple(shape), fmt, layout), region, kind, source)


def text_bindings() -> list[Binding]:
    out = []

    def add(name, shape, kind, source):
        out.append(_binding("text/" + name, shape, kind, "text", source))

    for i in range(LAYERS):
        p, s = f"layers/{i}/", f"model.language_model.layers.{i}."
        add(p + "input_norm", (HIDDEN,), "bf16", s + "input_layernorm.weight")
        add(p + "attention/query", (QUERY, HIDDEN), "q4g256", s + "self_attn.q_proj")
        add(p + "attention/key", (KV, HIDDEN), "q4g256", s + "self_attn.k_proj")
        add(p + "attention/value", (KV, HIDDEN), "q4g256", s + "self_attn.v_proj")
        add(p + "attention/gate", (QUERY, HIDDEN), "q4g256", s + "self_attn.gate_proj")
        add(p + "attention/output", (HIDDEN, QUERY), "q4g256", s + "self_attn.o_proj")
        add(p + "post_attention_norm", (HIDDEN,), "bf16", s + "post_attention_layernorm.weight")
        add(p + "pre_feedforward_norm", (HIDDEN,), "bf16", s + "pre_feedforward_layernorm.weight")
        add(p + "mlp/gate", (INTERMEDIATE, HIDDEN), "q4g256", s + "mlp.gate_proj")
        add(p + "mlp/up", (INTERMEDIATE, HIDDEN), "q4g256", s + "mlp.up_proj")
        add(p + "mlp/down", (HIDDEN, INTERMEDIATE), "q4g256", s + "mlp.down_proj")
        add(p + "post_feedforward_norm", (HIDDEN,), "bf16", s + "post_feedforward_layernorm.weight")
    add("final_norm", (HIDDEN,), "bf16", "model.language_model.norm.weight")
    add("output_head", (VOCABULARY, HIDDEN), "q4g256", "lm_head")
    return out


def embedding_binding() -> Binding:
    """The token table: read row by row in place from mapped host memory, so stored last."""
    return _binding(
        "text/embedding", (VOCABULARY, HIDDEN), "q4g256-row", "text",
        "model.language_model.embed_tokens",
    )


def assistant_bindings() -> list[Binding]:
    out = []

    def add(name, shape, kind, source):
        out.append(_binding("assistant/" + name, shape, kind, "assistant", source))

    add("feature_projection", (HIDDEN, ASSISTANT_TAPS * HIDDEN), "q4g256", "fc")
    add("context_norm", (HIDDEN,), "bf16", "hidden_norm.weight")
    for i in range(ASSISTANT_LAYERS):
        p, s = f"layers/{i}/", f"layers.{i}."
        add(p + "input_norm", (HIDDEN,), "bf16", s + "input_layernorm.weight")
        add(p + "attention_convolution/projection", (CONVOLUTION_ROWS, HIDDEN), "bf16",
            s + "attention_conv.kernel_projection.weight")
        add(p + "attention_convolution/base", (2, 2, HIDDEN), "bf16",
            s + "attention_conv.base_kernel")
        add(p + "attention/query", (QUERY, HIDDEN), "q4g256", s + "self_attn.q_proj")
        add(p + "attention/key", (ASSISTANT_KV, HIDDEN), "q4g256", s + "self_attn.k_proj")
        add(p + "attention/value", (ASSISTANT_KV, HIDDEN), "q4g256", s + "self_attn.v_proj")
        add(p + "attention/query_norm", (128,), "bf16", s + "self_attn.q_norm.weight")
        add(p + "attention/key_norm", (128,), "bf16", s + "self_attn.k_norm.weight")
        add(p + "attention/output", (HIDDEN, QUERY), "q4g256", s + "self_attn.o_proj")
        add(p + "post_attention_norm", (HIDDEN,), "bf16", s + "post_attention_layernorm.weight")
        add(p + "mlp_convolution/projection", (CONVOLUTION_ROWS, HIDDEN), "bf16",
            s + "mlp_conv.kernel_projection.weight")
        add(p + "mlp_convolution/base", (2, 2, HIDDEN), "bf16", s + "mlp_conv.base_kernel")
        add(p + "mlp/gate", (INTERMEDIATE, HIDDEN), "q4g256", s + "mlp.gate_proj")
        add(p + "mlp/up", (INTERMEDIATE, HIDDEN), "q4g256", s + "mlp.up_proj")
        add(p + "mlp/down", (HIDDEN, INTERMEDIATE), "q4g256", s + "mlp.down_proj")
    add("final_norm", (HIDDEN,), "bf16", "norm.weight")
    add("selector/hidden_projection", (SELECTOR_RANK, HIDDEN), "bf16",
        "candidate_selector.hidden_projection.weight")
    add("selector/predecessor_codebook", (VOCABULARY, SELECTOR_RANK), "bf16",
        "candidate_selector.predecessor_codebook")
    add("selector/successor_codebook", (VOCABULARY, SELECTOR_RANK), "bf16",
        "candidate_selector.successor_codebook")
    return out


def vision_bindings() -> list[Binding]:
    out = []

    def add(name, shape, kind, source):
        out.append(_binding("vision/" + name, shape, kind, "vision", source))

    tower = "model.vision_tower."
    add("patch_embedding", (VISION_WIDTH, VISION_PATCH), "bf16",
        tower + "patch_embedder.patch_embedding.weight")
    add("position_embedding", (VISION_POSITIONS, VISION_WIDTH), "bf16",
        tower + "patch_embedder.position_embedding_table.weight")
    add("pre_norm/weight", (VISION_WIDTH,), "bf16", tower + "ln_pre.weight")
    add("pre_norm/bias", (VISION_WIDTH,), "bf16", tower + "ln_pre.bias")
    square = (VISION_WIDTH, VISION_WIDTH)
    for i in range(VISION_LAYERS):
        p, s = f"layers/{i}/", f"{tower}layers.{i}."
        add(p + "norm1/weight", (VISION_WIDTH,), "bf16", s + "norm1.weight")
        add(p + "norm1/bias", (VISION_WIDTH,), "bf16", s + "norm1.bias")
        for name, module, kind in (
            ("query", "q_proj", "q4g32"),
            ("key", "k_proj", "q4g32"),
            ("value", "v_proj", "w8"),
            ("output", "proj", "q4g32"),
        ):
            add(p + "attention/" + name, square, kind, s + "attn." + module)
            add(p + "attention/" + name + "_bias", (VISION_WIDTH,), "bf16",
                s + "attn." + module + ".bias")
        add(p + "norm2/weight", (VISION_WIDTH,), "bf16", s + "norm2.weight")
        add(p + "norm2/bias", (VISION_WIDTH,), "bf16", s + "norm2.bias")
        add(p + "mlp/fc1", (VISION_MLP, VISION_WIDTH), "q4g32", s + "mlp.fc1")
        add(p + "mlp/fc1_bias", (VISION_MLP,), "bf16", s + "mlp.fc1.bias")
        add(p + "mlp/fc2", (VISION_WIDTH, VISION_MLP), "w8", s + "mlp.fc2")
        add(p + "mlp/fc2_bias", (VISION_WIDTH,), "bf16", s + "mlp.fc2.bias")
    add("post_norm/weight", (VISION_WIDTH,), "bf16", tower + "ln_post.weight")
    add("post_norm/bias", (VISION_WIDTH,), "bf16", tower + "ln_post.bias")
    add("adapter/fc1", (ADAPTER_WIDTH, ADAPTER_INPUT), "bf16", "model.vision_adapter.fc1.weight")
    add("adapter/fc2", (ADAPTER_WIDTH, ADAPTER_WIDTH), "bf16", "model.vision_adapter.fc2.weight")
    add("projection", (HIDDEN, ADAPTER_WIDTH), "bf16", "model.vision_projection.weight")
    return out


def bindings(*, assistant: bool = True, vision: bool = True) -> list[Binding]:
    """Every object in artifact order: Text, the optional regions, then the token table."""
    out = text_bindings()
    if assistant:
        out += assistant_bindings()
    if vision:
        out += vision_bindings()
    out.append(embedding_binding())
    return out
