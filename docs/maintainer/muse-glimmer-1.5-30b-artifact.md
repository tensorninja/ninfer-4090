# Muse Glimmer 1.5 30B artifact reference

This reference defines the registered `.ninfer` storage contract for Meta's Muse Glimmer 1.5 30B
INT4 QAT checkpoint and its INT4 DFlash-2 assistant. It covers identity, the object inventory, the
source mapping, conversion, verification and binding. Container framing is defined in
[`artifact-container.md`](artifact-container.md), numeric formats in
[`tensor-formats.md`](tensor-formats.md), and byte layouts in
[`storage-layouts.md`](storage-layouts.md).

## 1. Identity and contents

| Field | Value |
|---|---|
| `model_id` | `muse-glimmer-1.5-30b` |
| `weights_id` | `int4` |
| Recipe | `muse_glimmer_1_5_30b-exact-v1` |
| Target checkpoint | `Muse-Glimmer-1.5-30B-INT4` at revision `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` |
| Assistant checkpoint | `Muse-Glimmer-1.5-30B-INT4-assistant` at revision `1966a87abdb368b106ae19d1382667ecf6d0b928` |
| Package | `src/targets/muse_glimmer_1_5_30b` |
| Converter | `tools/convert/muse_glimmer_1_5_30b` |

The artifact preserves every trained word. It does not dequantize, requantize, fuse, reorder rows
or round anything. Each source module becomes exactly one artifact object. The `q_proj` and
`k_proj` rows stay in the checkpoint's half-split (`rotate_half`) order. The artifact therefore
has one storage profile, and `Package::resolve_weights` accepts only `muse-glimmer-1.5-30b/int4`.

An artifact always holds the Text region and the five frontend resources. The Vision and
assistant regions are optional, and each is all or nothing. The registered product artifact
holds both.

The published artifact in
[tensorninja2/Muse-Glimmer-1.5-30B-NInfer](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer)
is the default conversion of these revisions, with both regions, SHA-256
`ec89e9e5122a0e83946686c9636e545edba7719af679fbe414053abde5af7563`. Download it instead of
converting:

```bash
hf download tensorninja2/Muse-Glimmer-1.5-30B-NInfer muse_glimmer_1_5_30b.ninfer --local-dir models
```

## 2. Storage profile

| Source scheme | Artifact format | Layout | Objects |
|---|---|---|---|
| `fractional_q4`, group 256: uint4 codes, FP16 scale and fractional offset | `Q4G256_F16SO` | `affine-n8-k128-v1` | Text and assistant projections, output head |
| the same, for `embed_tokens` | `Q4G256_F16SO` | `affine-row-v1` | `text/embedding` |
| Vision `int4_affine`, group 32: uint4 codes, FP16 scale and minimum | `Q4G32_F16SM` | `affine-n8-k128-v1` | Vision `q_proj`, `k_proj`, `proj`, `fc1` |
| Vision `int8_symmetric`, group 32: INT8 codes, FP16 scale | `W8G32_F16S` | `row-split-k128-v1` | Vision `v_proj`, `fc2` |
| BF16 | `BF16` | `contiguous-le-v1` | norms, biases, convolution kernels, selector, Vision embeddings, adapter, projection |

The Vision INT8 data fits `W8G32_F16S` exactly. Every code is in `[-127, 127]`, and every scale
is a finite, non-negative binary16 word. No source group has a zero scale. The format's
reconstruction is FP32 `s * q`. Meta's reference casts that product to BF16 before the matmul, so
the BF16 rounding is the consuming Op's step, not a storage property.

Every affine matrix has `N % 8 == 0`, `K % 128 == 0` and `K % G == 0`. Vision `fc2` has
`K = 8960`, which is divisible by 128, so its row-split payload has no padding columns.

## 3. Object namespace and order

The writer stores objects in this order: the five resources, Text (layer by layer, then
`text/final_norm` and `text/output_head`), the assistant region, the Vision region, and last the
token table `text/embedding`. The table stays at the end because the loader maps it in place as
host memory.

### 3.1 Frontend resources

Each resource is the checkpoint file's exact bytes under `raw-bytes-v1`. The converter rejects a
file whose SHA-256 differs from the pinned digest:

| Object | SHA-256 |
|---|---|
| `frontend/tokenizer.json` | `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d` |
| `frontend/tokenizer_config.json` | `69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f` |
| `frontend/chat_template.jinja` | `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3` |
| `frontend/generation_config.json` | `2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9` |
| `frontend/processor_config.json` | `784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8` |

The converter also pins the SHA-256 of `config.json`, `packed_quant_config.json` and
`qat_quantization_spec.json` for the target, and of `config.json` and `packed_quant_config.json`
for the assistant. It checks the configuration members the inventory depends on.

### 3.2 Text

`H = 6656`, `F = 19968`, `V = 202048`, 52 layers, 32 query heads, 2 KV heads, head dimension 128.
For each layer `i` in `0..51`, with source prefix `model.language_model.layers.{i}.`:

| Object `text/layers/{i}/...` | Shape | Format | Source |
|---|---|---|---|
| `input_norm` | `[H]` | BF16 | `input_layernorm.weight` |
| `attention/query` | `[4096,H]` | Q4G256 | `self_attn.q_proj` |
| `attention/key` | `[256,H]` | Q4G256 | `self_attn.k_proj` |
| `attention/value` | `[256,H]` | Q4G256 | `self_attn.v_proj` |
| `attention/gate` | `[4096,H]` | Q4G256 | `self_attn.gate_proj` |
| `attention/output` | `[H,4096]` | Q4G256 | `self_attn.o_proj` |
| `post_attention_norm` | `[H]` | BF16 | `post_attention_layernorm.weight` |
| `pre_feedforward_norm` | `[H]` | BF16 | `pre_feedforward_layernorm.weight` |
| `mlp/gate` | `[F,H]` | Q4G256 | `mlp.gate_proj` |
| `mlp/up` | `[F,H]` | Q4G256 | `mlp.up_proj` |
| `mlp/down` | `[H,F]` | Q4G256 | `mlp.down_proj` |
| `post_feedforward_norm` | `[H]` | BF16 | `post_feedforward_layernorm.weight` |

These are followed by `text/final_norm` `[H]` BF16 from `model.language_model.norm.weight`,
`text/output_head` `[V,H]` Q4G256 from `lm_head`, and `text/embedding` `[V,H]` Q4G256
`affine-row-v1` from `model.language_model.embed_tokens`. A Q4 source module supplies
`.weight_packed` `U8[N,K/2]`, `.weight_scale` `F16[N,K/G]` and `.weight_offset` (Vision:
`.weight_min`) `F16[N,K/G]`. The three parts of one module can sit in different shards.

### 3.3 DFlash-2 assistant

Five layers, 32 query heads, 8 KV heads, five target taps. The source is the assistant's single
`model.safetensors`:

| Object | Shape | Format | Source |
|---|---|---|---|
| `assistant/feature_projection` | `[H,5H]` | Q4G256 | `fc` |
| `assistant/context_norm` | `[H]` | BF16 | `hidden_norm.weight` |
| `assistant/layers/{i}/input_norm` | `[H]` | BF16 | `layers.{i}.input_layernorm.weight` |
| `.../attention_convolution/projection` | `[1664,H]` | BF16 | `attention_conv.kernel_projection.weight` |
| `.../attention_convolution/base` | `[2,2,H]` | BF16 | `attention_conv.base_kernel` |
| `.../attention/{query,key,value}` | `[4096,H]`, `[1024,H]`, `[1024,H]` | Q4G256 | `self_attn.{q,k,v}_proj` |
| `.../attention/{query,key}_norm` | `[128]` | BF16 | `self_attn.{q,k}_norm.weight` |
| `.../attention/output` | `[H,4096]` | Q4G256 | `self_attn.o_proj` |
| `.../post_attention_norm` | `[H]` | BF16 | `post_attention_layernorm.weight` |
| `.../mlp_convolution/{projection,base}` | `[1664,H]`, `[2,2,H]` | BF16 | `mlp_conv.{kernel_projection.weight,base_kernel}` |
| `.../mlp/{gate,up,down}` | `[F,H]`, `[F,H]`, `[H,F]` | Q4G256 | `mlp.{gate,up,down}_proj` |
| `assistant/final_norm` | `[H]` | BF16 | `norm.weight` |
| `assistant/selector/hidden_projection` | `[256,H]` | BF16 | `candidate_selector.hidden_projection.weight` |
| `assistant/selector/{predecessor,successor}_codebook` | `[V,256]` | BF16 | `candidate_selector.{predecessor,successor}_codebook` |

The convolution projection has `2 * 2 * (H / 16) = 1664` rows. The base kernel is
`[site, tap, H]`, where the site is either before attention or before the MLP. The converter pins
the assistant's `dflash_config`: block 16, mask token 201818, `target_layer_ids`
`[1, 13, 25, 37, 49]`, convolution kernel 2 and group 16, selector rank 256 and top-k 16.

### 3.4 Vision

Width `W = 1536`, 50 layers, MLP 8960, patch input `3 * 2 * 14 * 14 = 1176`, a 32 by 32 position
table, adapter input `4W = 6144`, adapter width 4096. Sources are under `model.vision_tower.`
unless the table says otherwise:

| Object | Shape | Format | Source |
|---|---|---|---|
| `vision/patch_embedding` | `[W,1176]` | BF16 | `patch_embedder.patch_embedding.weight` |
| `vision/position_embedding` | `[1024,W]` | BF16 | `patch_embedder.position_embedding_table.weight` |
| `vision/pre_norm/{weight,bias}` | `[W]` | BF16 | `ln_pre.{weight,bias}` |
| `vision/layers/{i}/norm{1,2}/{weight,bias}` | `[W]` | BF16 | `layers.{i}.norm{1,2}.{weight,bias}` |
| `.../attention/{query,key,output}` | `[W,W]` | Q4G32 | `attn.{q_proj,k_proj,proj}` |
| `.../attention/value` | `[W,W]` | W8G32 | `attn.v_proj` |
| `.../attention/{query,key,value,output}_bias` | `[W]` | BF16 | `attn.*.bias` |
| `.../mlp/fc1`, `fc1_bias` | `[8960,W]`, `[8960]` | Q4G32, BF16 | `mlp.fc1` |
| `.../mlp/fc2`, `fc2_bias` | `[W,8960]`, `[W]` | W8G32, BF16 | `mlp.fc2` |
| `vision/post_norm/{weight,bias}` | `[W]` | BF16 | `ln_post.{weight,bias}` |
| `vision/adapter/fc1`, `fc2` | `[4096,6144]`, `[4096,4096]` | BF16 | `model.vision_adapter.fc{1,2}.weight` |
| `vision/projection` | `[H,4096]` | BF16 | `model.vision_projection.weight` |

### 3.5 Inventory summary

| Region | Objects | Tensor bytes |
|---|---:|---:|
| Resources | 5 | 28,228,195 |
| Text, device | 626 | 13,671,257,600 (12.73 GiB) |
| Token table | 1 | 693,428,736 (0.65 GiB) |
| Assistant | 81 | 1,750,399,488 (1.63 GiB) |
| Vision | 809 | 1,655,198,720 (1.54 GiB) |
| Total | 1,522 | 17,798,512,739 object bytes; file 17,798,758,656 bytes (16.58 GiB) |

By format, the artifact holds 763 BF16, 454 `Q4G256_F16SO`, 200 `Q4G32_F16SM` and 100
`W8G32_F16S` tensors. The source holds 2,772 target tensors in four shards (shard 4 is Vision)
and 153 assistant tensors. Every one of them is consumed exactly once.

## 4. Conversion

```bash
python3 -m tools.convert.muse_glimmer_1_5_30b.convert \
  --model "$MUSE_GLIMMER_CHECKPOINT" \
  --assistant "$MUSE_GLIMMER_ASSISTANT" \
  --out /volume/models/muse-glimmer-1.5/muse_glimmer_1_5_30b.ninfer
```

`--without-vision` omits the Vision region. Leaving out `--assistant` omits the assistant region.
`--device` selects where the affine planes are reordered (default `cuda`, CPU fallback). The
converter runs these checks before it writes:

- each pinned resource and configuration digest, and the configuration members of Section 3;
- that the index and shard headers name the same tensors;
- each source tensor's dtype and shape against the closed inventory, with each tensor consumed
  exactly once and no tensor left over in either checkpoint;
- that every affine scale, offset and minimum word is finite, and the `W8G32_F16S` code and
  scale restrictions.

Packing uses `tools.convert.common.affine.pack_q4g256` and `pack_q4g32`, and
`tools.artifact.layouts.encode_row_split` for W8. The conversion report
`<artifact>.conversion.json` records identity, revisions, the assistant's `dflash_config`,
regions and their bytes, source dtype counts, object statistics and the environment. On the RTX
4090 host, conversion of the full artifact takes about six minutes.

## 5. Verification

```bash
python3 -m tools.convert.muse_glimmer_1_5_30b.verify <artifact> \
  --model "$MUSE_GLIMMER_CHECKPOINT" --assistant "$MUSE_GLIMMER_ASSISTANT"
```

The verifier takes the closed inventory and the regions the artifact holds, and checks every
descriptor's format, layout, shape and encoded size. It then decodes each object back to its
source planes independently of the packer. `tools.artifact.layouts.decode_affine_words` reads
every stored nibble and binary16 word, W8 objects are split into codes and scales, and BF16
tensors and resources are read raw. Each recovered plane is compared bitwise with the checkpoint
tensor. A leftover artifact object fails the check.

## 6. Binding

`detail::bind_artifact(binder, StartupFeatures)` (`impl/load/bindings.cpp`) walks one schema twice:
once against the Binder, which checks every name, format, layout and shape, and once against the
materialized artifact to fill the `ModelView`. Placement:

| Objects | Placement |
|---|---|
| frontend resources | host, owned as strings by the loaded model |
| Text projections, norms and output head | `Device` |
| `text/embedding` | `MappedHost`, bound explicitly as `affine-row-v1` |
| assistant region, when `StartupFeatures::assistant` is set | `Device` |
| Vision region, `--vision on` | `Device` |
| Vision region, `--vision dynamic` | `PinnedHost`, bound to a device lease by `RuntimeModelView::bind_vision` |
| a present region the features leave off | `ValidateOnly` |

The probe objects `assistant/feature_projection` and `vision/projection` decide whether a region
is present. A present region must be complete. Requesting a region the artifact lacks is an
`ArtifactError`. The DFlash speculative mode selects the assistant with 1 to 15 draft tokens.
MTP and DSpark are rejected.

Bound Q4 views are `Weight` values with `n = N`, `k = K`, `group = G`, FP16 scales, `qdata` at the
payload start and `scales` at `qdata + N*K/2`. Their `layout` is `QuantLayout::AffineN8K128` or
`QuantLayout::AffineRow`. The package sets `MaterializationPlan::expose_weights`, so
`Engine::weight_table()` lists every device and mapped-host object with its planes (Section 6.2 of
`artifact-container.md`). Pinned dynamic Vision objects are not listed.

With both regions on the device, the load uses 15.90 GiB of device memory and 0.65 GiB of mapped
host memory. Text alone uses 12.73 GiB of device memory.

The real-artifact test `ninfer_muse_glimmer_1_5_30b_load_test` reads `NINFER_MUSE_GLIMMER_WEIGHTS`
and skips without it. It checks the plan for Text only, for every region on the device, and for
dynamic Vision. It loads Text only and then every region on the device, and checks object counts,
arena bytes against the plan, placement, and view addresses against artifact bytes. With
`NINFER_MUSE_GLIMMER_CHECKPOINT` and `NINFER_MUSE_GLIMMER_ASSISTANT` set, it packs sample tiles
and rows from the source safetensors independently and compares them with the resident bytes.
