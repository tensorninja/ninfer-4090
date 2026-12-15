# Qwen4-35B-A3B Artifact Reference

This reference defines the complete `.ninfer` object inventory for `qwen4-35b-a3b`: object names,
order, shapes, numeric formats, storage layouts, placement, fused row order, frontend resources,
source-to-object transforms, the conversion command and its report, the measurement behind the
storage choices, and the artifact's quality qualification. Common framing is defined in
[`artifact-container.md`](artifact-container.md), numeric semantics in
[`tensor-formats.md`](tensor-formats.md), byte packing in [`storage-layouts.md`](storage-layouts.md),
and model mathematics in [`qwen4-35b-a3b-model.md`](qwen4-35b-a3b-model.md). LoRA and decision
adapters are separate `.ninfer` files under their own identity; see
[`qwen4-35b-a3b-lora-adapters.md`](qwen4-35b-a3b-lora-adapters.md).

## 1. Artifact identity and contents

The registered hierarchical artifact identity is:

```text
qwen4-35b-a3b / groupwise-int
```

The source/tool/compiled target key is `qwen4_35b_a3b`. The identity serializes
`model_id = qwen4-35b-a3b` and `weights_id = groupwise-int`.

Every conforming artifact is one complete product image: Text (including the PLE n-gram table),
MTP, Vision, and the five frontend resources in Section 4.2. There is no optimized proposal head and
no DFlash section.

The PLE n-gram table `text/ple/table` is the last object. It is the only object whose numeric
format varies between conforming artifacts: `Q4G64_F16S` or `W8G32_F16S`, both in
`row-record-k128-v1`. Every other object, offset and byte is identical in both variants, so the
table can be re-encoded without touching the rest (Section 12).

## 2. Fixed target facts

All matrix shapes use logical `[N,K] = [output rows,input columns]` notation. Quantization groups
along `K`.

| Fact | Value |
|---|---:|
| vocabulary matrix rows | 248320 |
| tokenizer-addressable IDs | 248077 (`0..248076`) |
| Text hidden width / HC streams / stream residual | 2048 / 4 / 8192 |
| HC low rank | 256 |
| Text layers / QSA layers / GDN layers | 40 / 10 / 30 |
| QSA query heads / KV heads / head width | 16 / 2 / 256 |
| QSA index query heads / index key heads / index width | 4 / 1 / 128 |
| GDN Q/K heads × width / V heads × width | 16 × 128 / 32 × 128 |
| routed experts / selected experts / expert width | 256 / 8 / 512 |
| PLE layer (weights) / n-gram order / hash heads | 1 / 3 / 16 |
| PLE table rows (addressable / stored) / width | 160003086 / 160003584 / 128 |
| MTP layers | 1 QSA sparse-MoE layer |
| Vision depth / hidden / intermediate / merger output | 27 / 1152 / 4304 / 2048 |

QSA Text layers are `3, 7, 11, ..., 39` (every fourth layer). Every other Text layer is GDN.
`config.ple_layer_ids = [2]` names the PLE that runs before decoder layer 1's attention read; its
weights live under `model.language_model.layers.1.ple`.

## 3. Numeric formats, placement and physical row order

### 3.1 Storage profile

| Role | Format | Why |
|---|---|---|
| token embedding | `W8G32_F16S` | as 3.6 |
| output head | `Q6G64_F16S` | as 3.6 |
| QSA and GDN large matrices, shared experts | `W8G32_F16S` | as 3.6 |
| routed gate/up, 40 Text layers and MTP | `NL4B256_F16S` (`superblock-k256-v1`) | Section 14 |
| routed down, 40 Text layers and MTP | `Q5G64_F16S` | Sections 5.4 and 14 |
| HC down/up, every sublayer and both final mixers | `W8G32_F16S` | Section 13.3 |
| PLE key/value projections | `W8G32_F16S` | dense matrices |
| PLE n-gram table | `Q4G64_F16S` (`row-record-k128-v1`) | Section 13.2 |
| router and shared-expert scalar gate | `BF16` | as 3.6 |
| HC norms and inject weights, PLE norms and convolution | `BF16` | small, exact |
| QSA query/key norms, GDN norm, convolution and A/B projection | `BF16` | as 3.6 |
| GDN `A_log`, `dt_bias`, QSA index query/key norms | `FP32` | exact expansion |
| Vision matrices and every other Vision tensor | `BF16` | Sections 7 and 14.5 |

The MTP routed experts use the Text expert formats (`NL4B256_F16S`/`Q5G64_F16S`), not 3.6's W8: W8
MTP experts would cost 0.37 GiB more and break the device budget.

The grouped formats use encoder profile `WEIGHTED_SCALE_SEARCH_F16_RECIP_RNE_V2`; the NL4
super-block gate/up uses `SUPERBLOCK_CODEBOOK_SEARCH_V1` (`tensor-formats.md` Section 3.4). Each
row-split or super-block Text and MTP matrix except the token embedding weights its search by
calibrated per-column importance (Section 12); the stacked routed experts use one importance row per
expert. The token embedding and the PLE table use equal column weights. Routed gate/up uses
`superblock-k256-v1`, the other matrices `row-split-k128-v1`, the PLE table `row-record-k128-v1`,
and every direct tensor `contiguous-le-v1`.

### 3.2 Placement

Placement is a binder decision, not an artifact field (`artifact-container.md` Section 6.2). The
Qwen4 binder places:

- `text/ple/table` as `MappedHost`: page-locked host memory mapped into the device address space.
  The PLE gather reads 16 rows of 68 B (Q4) per token over PCIe from the stored
  `row-record-k128-v1` bytes, without repacking. It needs 10.13 GiB of pinned host memory at Q4 and
  20.27 GiB at W8.
- with `EngineOptions::releasable_weights`, every placed layer's `routed_gate_up` and
  `routed_down` as `ReleasableDevice`: device memory plus an immutable page-locked host copy, so
  `Engine::suspend(true)` can free them. That is 461,373,440 B per layer, 17.19 GiB for the 40
  Text layers, and one more layer with MTP.
- every other tensor as `Device`.

### 3.3 Fused row order

- QSA input `query_key_gate_value_index`, `[9856,2048]`:
  `[query 0..4095 | key 4096..4607 | gate 4608..8703 | value 8704..9215 | index query 9216..9727 | index key 9728..9855]`.
  Query and gate rows are head-major: query head `h` occupies rows `256h..256h+255`, gate head `h`
  occupies rows `4608+256h..4608+256h+255`. The source `q_proj` interleaves them per head as
  `[16 × (256 Q | 256 gate)]`; the converter de-interleaves (Section 10.2). Index rows keep the
  source `index_qk_proj` order: four 128-row query heads, then the 128-row key.
- GDN input `query_key_value_z`: `[query,key,value,z]` (`in_proj_qkv` rows, then `in_proj_z`).
- GDN `a_b_projection`: `[a_0..a_31, b_0..b_31]`.
- MoE `router_shared_gate`: router rows `0..255`, then the shared-expert gate row 256.
- shared expert `shared_gate_up`: `[gate,up]`.
- routed gate/up `[262144,2048]`: `stored_row(e,p,r) = e*1024 + p*512 + r` (`p=0` gate, `p=1` up).
- routed down `[524288,512]`: `stored_row(e,h) = e*2048 + h`.
- HC `down [256,8192]`, `up [8192,256]`: source order; the 8192 axis is four contiguous 2048-wide
  streams.

Expert ids are not permuted.

## 4. Object namespace, order, and frontend resources

### 4.1 Namespace and writer order

1. the five frontend resources in Section 4.2;
2. `text/token_embedding`;
3. Text layers `0..39` (Sections 5.2 and 5.3); the six dense PLE objects (Section 5.5) precede
   layer 1's objects;
4. `text/final_mixer/{norm,down,up}` and `text/output_head`;
5. the 26 MTP tensors in Section 6;
6. the Vision stem, blocks `0..26`, and merger in Section 7;
7. `text/ple/table`.

Readers bind by name. Object names contain no format spelling.

### 4.2 Frontend resources

The artifact contains exactly these `raw-bytes-v1` resources, retained byte for byte. The
converter requires each source file's SHA-256:

| Order | Object name | Source file | SHA-256 prefix |
|---:|---|---|---|
| 0 | `frontend/tokenizer.json` | `tokenizer-compat/tokenizer.json` | `acfb8b5f` |
| 1 | `frontend/tokenizer_config.json` | `tokenizer_config.json` | `905ca410` |
| 2 | `frontend/generation_config.json` | `generation_config.json` | `fd7aeda4` |
| 3 | `frontend/preprocessor_config.json` | `preprocessor_config.json` | `87f21cf5` |
| 4 | `frontend/video_preprocessor_config.json` | `video_preprocessor_config.json` | `c84e9c5e` |

`tokenizer-compat/tokenizer.json` is the checkpoint's Transformers-compatible byte-level BPE form of
`tiktoken.model`. There is no `chat_template.jinja`: the checkpoint's chat rendering is the Python
`encoding_qwen4.py` encoder, which the frontend reimplements. The full hashes are pinned in
`tools/convert/qwen4_35b_a3b/inventory.py` (`RESOURCE_SOURCES`).

## 5. Text inventory

### 5.1 Text-global objects

| Order | Object name | Shape | Format |
|---:|---|---|---|
| 0 | `text/token_embedding` | `[248320,2048]` | `W8G32_F16S` |
| after layer 39 | `text/final_mixer/norm` | `[8192]` | `BF16` |
| next | `text/final_mixer/down` | `[256,8192]` | `W8G32_F16S` |
| next | `text/final_mixer/up` | `[8192,256]` | `W8G32_F16S` |
| next | `text/output_head` | `[248320,2048]` | `Q6G64_F16S` |

There is no final RMSNorm object: the final mixer's grouped norm feeds `lm_head` directly.

### 5.2 Hyper-connection objects

Every Text layer begins with `attention_hc/` and has `moe_hc/` before its MoE. Each is:

| Order | Object-name suffix | Shape | Format |
|---:|---|---|---|
| 0 | `norm` | `[8192]` | `BF16` |
| 1 | `down` | `[256,8192]` | `W8G32_F16S` |
| 2 | `up` | `[8192,256]` | `W8G32_F16S` |
| 3 | `inject` | `[4,8192]` | `BF16` |

The final mixers (`text/final_mixer/`, `mtp/final_mixer/`) have objects 0..2 and no inject.

### 5.3 Text layers

A QSA layer `l` emits 19 objects in this order:

| Order | Object-name pattern | Shape | Format |
|---:|---|---|---|
| 0..3 | `text/layers/{l}/attention_hc/*` | Section 5.2 | |
| 4 | `text/layers/{l}/attention/query_key_gate_value_index` | `[9856,2048]` | `W8G32_F16S` |
| 5 | `text/layers/{l}/attention/query_norm` | `[256]` | `BF16` |
| 6 | `text/layers/{l}/attention/key_norm` | `[256]` | `BF16` |
| 7 | `text/layers/{l}/attention/index_query_norm` | `[128]` | `FP32` |
| 8 | `text/layers/{l}/attention/index_key_norm` | `[128]` | `FP32` |
| 9 | `text/layers/{l}/attention/output` | `[2048,4096]` | `W8G32_F16S` |
| 10..13 | `text/layers/{l}/moe_hc/*` | Section 5.2 | |
| 14 | `text/layers/{l}/moe/router_shared_gate` | `[257,2048]` | `BF16` |
| 15 | `text/layers/{l}/moe/routed_gate_up` | `[262144,2048]` | `NL4B256_F16S` |
| 16 | `text/layers/{l}/moe/routed_down` | `[524288,512]` | `Q5G64_F16S` |
| 17 | `text/layers/{l}/moe/shared_gate_up` | `[1024,2048]` | `W8G32_F16S` |
| 18 | `text/layers/{l}/moe/shared_down` | `[2048,512]` | `W8G32_F16S` |

A GDN layer emits 20 objects: objects 0..3 as above, then

| Order | Object-name pattern | Shape | Format |
|---:|---|---|---|
| 4 | `text/layers/{l}/gdn/a_log` | `[32]` | `FP32` |
| 5 | `text/layers/{l}/gdn/dt_bias` | `[32]` | `FP32` |
| 6 | `text/layers/{l}/gdn/convolution` | `[4,8192]` | `BF16` |
| 7 | `text/layers/{l}/gdn/a_b_projection` | `[64,2048]` | `BF16` |
| 8 | `text/layers/{l}/gdn/query_key_value_z` | `[12288,2048]` | `W8G32_F16S` |
| 9 | `text/layers/{l}/gdn/norm` | `[128]` | `BF16` |
| 10 | `text/layers/{l}/gdn/output` | `[2048,4096]` | `W8G32_F16S` |

followed by the nine `moe_hc/*` and `moe/*` objects as in QSA orders 10..18. Convolutions are stored
tap-major `[4,8192]`. Unlike 3.6, Qwen4 layers have no input or post-attention RMSNorm objects:
each HC read normalizes.

### 5.4 Routed-down precision

Every routed down, in all 40 Text layers and the MTP layer, is `Q5G64_F16S`. No layer uses Q6.

The 3.6 precedent stored Q6 down on the layers where Unsloth's imatrix GGUF did. Unsloth's
`UD-Q4_K_M` Qwen4 GGUF (tensor-info header, `unsloth/Qwen4-35B-A3B-GGUF`) stores `ffn_down_exps` as
`Q6_K` on layers 32..39 and `Q5_K` elsewhere, and raises gate/up to `Q5_K` on the same layers.
That is a contiguous last-eight-layers block, not a per-layer sensitivity finding. With Q5
everywhere the device arena is 20.62 GiB, the plan's ~20.6 GiB (Section 11). Q6 on layers 32..39
would add 256 MiB (32 MiB per layer), and Section 14.2 measured a KLD gain of 0.00006, so it is not
adopted. `ROUTED_EXPERT_FORMATS` in `inventory.py` holds the routed gate/up and down formats of
every Text and MTP layer.

### 5.5 PLE objects

| Order | Object name | Shape | Format | Placement |
|---:|---|---|---|---|
| before layer 1 | `text/ple/key_projection` | `[8192,2048]` | `W8G32_F16S` | Device |
| next | `text/ple/value_projection` | `[2048,2048]` | `W8G32_F16S` | Device |
| next | `text/ple/key_norm` | `[8192]` | `BF16` | Device |
| next | `text/ple/query_norm` | `[8192]` | `BF16` | Device |
| next | `text/ple/conv_norm` | `[8192]` | `BF16` | Device |
| next | `text/ple/convolution` | `[4,8192]` | `BF16` | Device |
| last object | `text/ple/table` | `[160003584,128]` | `Q4G64_F16S` | MappedHost |

The table is the 128 checkpoint shards `ngram_embedding.shard_{0..127}` (`[1250028,128]` each)
concatenated in numeric shard order, the order the pinned Transformers loader uses. Row `r` of
the table is row `r - 1250028*floor(r/1250028)` of shard `floor(r/1250028)`. A record is 64 code
bytes then two binary16 scales (68 B); the W8 variant stores 128 code bytes then four scales
(136 B).

The I64 hash buffers `layer_multipliers [3]`, `ngram_heads_vocab_sizes [16]` and
`ngram_heads_offsets [16]` are not stored. They follow from config (n = 3, eight heads per order,
base 10,000,000, seed 1234, row divisor 512) as `ninfer::ops::make_ngram_parameters` derives them.
The converter recomputes them, requires the checkpoint buffers to be equal, and requires the padded
row count to equal the stored rows.

## 6. MTP inventory

| Order | Object name | Shape | Format |
|---:|---|---|---|
| 0 | `mtp/embedding_norm` | `[2048]` | `BF16` |
| 1 | `mtp/hidden_norm` | `[8192]` | `BF16` |
| 2 | `mtp/embedding_projection` | `[2048,2048]` | `W8G32_F16S` |
| 3 | `mtp/hidden_projection` | `[2048,2048]` | `W8G32_F16S` |
| 4..7 | `mtp/layer/attention_hc/*` | Section 5.2 | |
| 8..13 | `mtp/layer/attention/*` | as QSA orders 4..9 | |
| 14..17 | `mtp/layer/moe_hc/*` | Section 5.2 | |
| 18..22 | `mtp/layer/moe/*` | as QSA orders 14..18 | |
| 23..25 | `mtp/final_mixer/{norm,down,up}` | Section 5.2 | |

The MTP token embedding and output head are aliases of `text/token_embedding` and
`text/output_head`.

## 7. Vision inventory

Vision has the objects, shapes and order of Qwen3.6-35B-A3B's (`qwen3.6-35b-a3b-artifact.md`
Section 7) and is built by the shared `tools/convert/qwen_vl/vision.py`: 333 objects (stem 3, 27
blocks of 12, merger 6). The merger output width is 2048. Every Vision object, including the patch
projection, the block matrices and the merger matrices, is `BF16` in `contiguous-le-v1` and holds
the checkpoint's words. Section 14.5 explains why Qwen4 keeps none of 3.6's quantized formats
(`Q6G64_F16S` patch projection, `Q4G64_F16S`/`Q5G64_F16S` block matrices, `W8G32_F16S` merger).

`VISION_FORMATS` in `tools/convert/qwen4_35b_a3b/inventory.py` and `kVisionFormats` in the Qwen4
binder name this choice. The binder binds each Vision matrix only in that format, so it refuses an
artifact with quantized Vision, such as v3.

## 8. Logical views

| Parent object | Logical role | Stored row selection |
|---|---|---|
| `*/attention/query_key_gate_value_index` | query | `[0,4096)` |
| same | key | `[4096,4608)` |
| same | output gate | `[4608,8704)` |
| same | value | `[8704,9216)` |
| same | index query (4 × 128) | `[9216,9728)` |
| same | index key | `[9728,9856)` |
| `gdn/query_key_value_z` | query / key / value / z | `[0,2048)` / `[2048,4096)` / `[4096,8192)` / `[8192,12288)` |
| `gdn/a_b_projection` | A / B | `[0,32)` / `[32,64)` |
| `moe/router_shared_gate` | router / shared gate | `[0,256)` / `256` |
| `moe/shared_gate_up` | gate / up | `[0,512)` / `[512,1024)` |
| `moe/routed_gate_up`, expert `e` | gate / up | `e*1024 + [0,512)` / `e*1024 + [512,1024)` |
| `moe/routed_down`, expert `e` | down | `e*2048 + [0,2048)` |

## 9. Inventory summary

| Component | Derivation | Tensor objects |
|---|---:|---:|
| Text globals | embedding + final mixer (3) + head | 5 |
| QSA layers | `10 × 19` | 190 |
| GDN layers | `30 × 20` | 600 |
| dense PLE | fixed | 6 |
| Text device tensors | `5 + 190 + 600 + 6` | 801 |
| MTP | fixed | 26 |
| Vision | `3 + 27 × 12 + 6` | 333 |
| PLE table | fixed | 1 |
| all tensors | `801 + 26 + 333 + 1` | 1161 |
| frontend resources | fixed | 5 |
| complete artifact | `1161 + 5` | 1166 |

| Format | Text | MTP | Vision | PLE table | Total |
|---|---:|---:|---:|---:|---:|
| `BF16` | 315 | 10 | 333 | 0 | 658 |
| `FP32` | 80 | 2 | 0 | 0 | 82 |
| `NL4B256_F16S` | 40 | 1 | 0 | 0 | 41 |
| `Q4G64_F16S` | 0 | 0 | 0 | 1 | 1 |
| `Q5G64_F16S` | 40 | 1 | 0 | 0 | 41 |
| `Q6G64_F16S` | 1 | 0 | 0 | 0 | 1 |
| `W8G32_F16S` | 325 | 12 | 0 | 0 | 337 |

The W8 table variant moves one object from `Q4G64_F16S` to `W8G32_F16S`. Layouts: 740
`contiguous-le-v1`, 379 `row-split-k128-v1`, 41 `superblock-k256-v1`, one `row-record-k128-v1`.

## 10. Source mapping

### 10.1 Source identity

`Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`: `model.safetensors.index.json`
and its 33 shards. The converter consumes 1463 BF16 tensors and validates the three I64 PLE buffers
(Section 5.5). Every checkpoint tensor is consumed exactly once. `BF16` objects preserve source
words after the stated concatenate, reshape, or transpose. `FP32` objects expand BF16 exactly.
Quantized objects are formed as contiguous logical `[N,K]` BF16 matrices and then quantized and
encoded.

### 10.2 Text

Let `P(l) = model.language_model.layers.{l}.`.

| Artifact suffix under `text/layers/{l}/` | Source under `P(l)` | Transform |
|---|---|---|
| `{attention,moe}_hc/norm` | `{attn,mlp}_hyper_connection.hc_norm.weight` | preserve BF16 |
| `{attention,moe}_hc/down` | `...input_mix_weight_down.weight [256,8192]` | quantize W8 |
| `{attention,moe}_hc/up` | `...input_mix_weight_up.weight [8192,256]` | quantize W8 |
| `{attention,moe}_hc/inject` | `...block_inject_weight.weight [4,8192]` | preserve BF16 |
| `attention/query_key_gate_value_index` | `self_attn.{q,k,v}_proj.weight`, `self_attn.indexer.index_qk_proj.weight [640,2048]` | form `[q,k,gate,v,index]` (below), quantize W8 |
| `attention/{query,key}_norm` | `self_attn.{q,k}_norm.weight` | preserve BF16 |
| `attention/index_{query,key}_norm` | `self_attn.indexer.{q,k}_layernorm.weight` | expand FP32 |
| `attention/output` | `self_attn.o_proj.weight [2048,4096]` | quantize W8 |
| `gdn/a_log`, `gdn/dt_bias` | `linear_attn.A_log`, `linear_attn.dt_bias` | expand FP32 |
| `gdn/convolution` | `linear_attn.conv1d.weight [8192,1,4]` | `[:,0,:]`, transpose to `[4,8192]` |
| `gdn/a_b_projection` | `linear_attn.in_proj_{a,b}.weight` | concatenate, preserve BF16 |
| `gdn/query_key_value_z` | `linear_attn.in_proj_qkv.weight`, `in_proj_z.weight` | concatenate, quantize W8 |
| `gdn/norm` | `linear_attn.norm.weight` | preserve BF16 |
| `gdn/output` | `linear_attn.out_proj.weight` | quantize W8 |
| `moe/router_shared_gate` | `mlp.gate.weight`, `mlp.shared_expert_gate.weight` | concatenate, preserve BF16 |
| `moe/routed_gate_up` | `mlp.experts.gate_up_proj [256,1024,2048]` | expert-major flatten, quantize NL4 |
| `moe/routed_down` | `mlp.experts.down_proj [256,2048,512]` | expert-major flatten, quantize Q5 |
| `moe/shared_gate_up` | `mlp.shared_expert.{gate,up}_proj.weight` | concatenate, quantize W8 |
| `moe/shared_down` | `mlp.shared_expert.down_proj.weight` | quantize W8 |

The QSA query/gate de-interleave:

```text
qg    = q_proj.reshape(16, 512, 2048)        # per head [256 Q | 256 gate]
query = qg[:, 0:256, :].reshape(4096, 2048)
gate  = qg[:, 256:512, :].reshape(4096, 2048)
row   = concatenate_rows(query, k_proj, gate, v_proj, index_qk_proj)
```

Globals: `text/token_embedding` ← `model.language_model.embed_tokens.weight` (W8);
`text/final_mixer/*` ← `model.language_model.hyper_connection_mixer.*` (as HC);
`text/output_head` ← `lm_head.weight` (Q6). PLE (prefix `P(1) + ple.`): `key_proj`,
`value_proj` → W8; `norm_key`, `norm_query`, `norm_conv` → BF16; `conv1d [8192,1,4]` → tap-major
`[4,8192]` BF16; `ple_embedding.ngram_embedding.shard_{0..127}` → `text/ple/table`.

### 10.3 MTP and Vision

MTP (prefix `mtp.`): `pre_fc_norm_{embedding,hidden}` → `{embedding,hidden}_norm`;
`fc_{embedding,hidden}` → `{embedding,hidden}_projection` (W8); `layers.0.*` → `mtp/layer/*` with the
Text transforms; `hyper_connection_mixer.*` → `mtp/final_mixer/*`. Vision sources under
`model.visual.` map exactly as in `qwen3.6-35b-a3b-artifact.md` Section 13.2, with every matrix
preserved as BF16 instead of quantized.

## 11. Size and residency

| Group | Bytes | GiB |
|---|---:|---:|
| token embedding | 540,344,320 | 0.503 |
| hyper-connections (80 HC + final mixer) | 367,542,272 | 0.342 |
| dense Text (QSA, GDN, shared experts, routers, norms) | 1,558,809,600 | 1.452 |
| routed experts (Text) | 18,454,937,600 | 17.188 |
| dense PLE | 22,396,928 | 0.021 |
| output head | 397,312,000 | 0.370 |
| MTP | 518,612,992 | 0.483 |
| Vision | 893,142,496 | 0.832 |
| **device arena (256 B aligned)** | **22,753,108,480** | **21.191** |
| PLE table, MappedHost, Q4 | 10,880,243,712 | 10.133 |
| PLE table, MappedHost, W8 | 21,760,487,424 | 20.266 |

Without Vision the device arena would be 21,859,965,984 bytes, 20.6 MiB above the converter's
nominal budget constant (`DEVICE_BUDGET_BYTES`, 20.6 GiB). The plan assumed a BF16 token embedding
(about 1.0 GiB). The W8 embedding saves about 0.5 GiB of that, and the hyper-connections and dense
Text objects, larger than the estimate, take it back. BF16 Vision adds 612,477,504 bytes
(0.570 GiB) over v3's quantized Vision. The Q4 artifact file is 33,646,850,304 bytes.

Vision residency follows the Engine's Vision mode. `on` keeps the 0.832 GiB in the device arena.
`dynamic` pins it in host RAM and copies it into the KV pool's leased tail while an image is
encoded, so the lease grows by the same 0.570 GiB. Section 14.5 gives the startup table.

## 12. Conversion

Conversion has two steps, both under `flock /tmp/gpu-big.lock`. Calibration comes first:

```sh
PYTHONPATH=. /volume/venvs/qwen4-ref/bin/python -m tools.convert.qwen4_35b_a3b.calibrate \
  --model /volume/models/Qwen4-35B-A3B \
  --corpus /volume/models/calibration/qwen3_8_27b/corpus-20261112.jsonl \
  --out /volume/models/calibration/qwen4_35b_a3b/importance-20261207.safetensors
```

It takes the calibration windows of `tools.convert.qwen3_8_27b.calibrate.load_corpus`: 64 × 2048
tokens per domain, 524,288 tokens in total, rendered with the checkpoint's compatibility template.
The 48 held-out windows that Section 13 scores never enter calibration. The BF16 oracle
(`tools/reference/qwen4_35b_a3b`) runs layer-streamed over them, then the final mixer and the MTP
layer as `score.stream` runs them. For every row-split Text and MTP matrix except the token
embedding, the file stores the mean squared input activation of each input column, `float32[K]`,
keyed by object name (`ninfer-importance-v1`, with the corpus manifest in the metadata). A fused
object pools the inputs of its sources, which all read the same activation.

The routed experts get one row per expert, `float32[256,K]`. Gate/up reads the tokens routed to
the expert, and down reads that expert's SwiGLU output. Each routed token is weighted by the square
of its renormalized top-8 weight, since that weight scales the expert's output, so the weighted
mean tracks the expected squared output error. An expert with fewer than 256 routed tokens takes
the layer's pooled statistics: the all-token MoE input for gate/up, and the pooled weighted SwiGLU
output for down. The manifest records the token counts and fallbacks per object.

Then the conversion:

```sh
PYTHONPATH=. /volume/venvs/qwen4-ref/bin/python -m tools.convert.qwen4_35b_a3b.convert \
  --model /volume/models/Qwen4-35B-A3B \
  --importance /volume/models/calibration/qwen4_35b_a3b/importance-20261207.safetensors \
  --out /volume/models/qwen4_35b_a3b.ninfer \
  --ple-format Q4G64_F16S \
  --quality /volume/work/qwen4/convert/quality.json
```

`--importance` is required. Every object the file names is encoded with its importance, and the
rest with equal column weights. The encoder needs well over 10 GiB of device memory for the Q6
output head. Shards stream one tensor at a time. The table streams shard by shard, so the
converter never holds the checkpoint or the table in memory.

`--reuse BASE.ninfer` copies byte for byte every object the importance does not weight and `BASE`
stores with the planned descriptor, plus the table when `BASE` stores it in `--ple-format`. It
encodes the rest: weighted objects (v3's routed gate/up changed format from v2's) and objects whose
planned descriptor differs from `BASE`'s, which it counts in its log. v4 was built from v3 this
way: the 111 Vision matrices changed descriptor and were encoded, the weighted objects were encoded
again with the same importance, and the rest were copied. A byte comparison of the two files finds
all 833 non-Vision objects identical. With another `--ple-format` it produces the other table
variant. `--report-only` rewrites the report of an existing artifact, for example after
a later measurement.

Before writing, the converter validates the config facts that fix storage, the object counts and
byte totals, recipe coverage (every checkpoint tensor consumed once), the checkpoint's names,
shapes and dtypes, the PLE hash buffers, and the frontend hashes.

The report `<out>.conversion.json` records:

- identity, recipe id `qwen4_35b_a3b-v4`, converter revision and environment;
- `calibration`: the importance file's path, SHA-256, weighted object count and manifest;
- config summary, source preflight, object, format and layout statistics, and file bytes;
- `storage`: the grouped and super-block encoder profiles, device tensor and arena bytes, the
  budget, per-group bytes, the routed gate/up and down formats, and the GGUF evidence;
- `ple_table`: object, placement, layout, stored format, format selected by the gate, rows, record
  bytes, mapped-host bytes of both formats, and the hash constants;
- `quality`: the measurement in Section 13 for every PLE format and HC arm, with KLD, top-1 and PPL
  ratio overall, per domain and per position bucket, in both the trained and all-token scopes, plus
  the gate decisions.

## 13. Storage-choice measurement

### 13.1 Method and gate

`tools/convert/qwen4_35b_a3b/quality.py` runs the layer-streamed U1 oracle
(`tools/reference/qwen4_35b_a3b`) over the 48 held-out windows of
`calibration/qwen3_8_27b/corpus-20261112.jsonl` (12 × 2048 tokens each from agentic, chat, code and
reasoning). Each arm differs from the BF16 forward in one storage choice, decoded exactly from the
converter's own encoder: PLE rows as Q4 or W8 records; all HC down/up as W8 (`hc-w8`); or all of
them except the final mixer (`hc-w8-final-bf16`). The reference is the FP32 forward. The final
hidden states of every arm are kept, so the arms can be re-scored against another reference
without a forward.

The gate is relative to the FP32 forward. A storage choice passes if its KLD to FP32 is at most
`1.10 × KLD(BF16‖FP32) + 0.002` nats and its top-1 agreement with FP32 is at least BF16's minus
0.5 points. The smallest passing PLE format ships. All HC down/up are W8 if `hc-w8` passes and its
KLD is within 0.001 of `hc-w8-final-bf16`. Otherwise the final mixer stays BF16.

The gate is relative because the BF16 forward itself sits far from FP32, and an absolute gate
measures that instead of the storage choice. The first gate was KLD ≤ 0.005, top-1 ≥ 99% and PPL
ratio ≤ 1.005 against the BF16 forward. It failed for every format, including Gaussian noise of W8
magnitude and FP32 itself (FP32 vs BF16 KLD 0.19). A separate diagnosis found no oracle bug: an
independent CPU FP32 forward matches. The divergence comes from MoE top-8 routing flips. Forcing the
BF16 forward onto FP32's router indices drops a 513-token agentic window from KLD 0.367 to 0.0032.

The primary scope counts only positions whose next token the model was trained to predict: the
labels of `Qwen4ChatEncoder.render_tokens_and_labels` in the checkpoint's `encoding_qwen4.py`,
which reproduces the scored windows token for token. Tool results, user and system text are
loss-masked in Qwen4's SFT. The agentic window above is mostly tool output with perplexity near
592. Changing only the role token at index 213 from `tool` to `assistant` drops perplexity at
positions 256–512 from about 510 to 4.0. Those positions are prefilled, never sampled, so their KLD
says nothing about generation quality. The trained fraction is 4.9% (agentic), 91.3% (chat), 96.4%
(code) and 94.9% (reasoning). All-token figures are reported as secondary.

### 13.2 Results

Measured on 2026-12-07, U1 oracle on CPU and the converter's CUDA encoder, 48 windows. The
gate limits in the trained scope are KLD ≤ 0.016069 and top-1 ≥ 95.89%.

Trained scope (70,641 positions), against the FP32 forward. Each cell is KLD / top-1 / PPL ratio.

| Arm | All | Agentic | Chat | Code | Reasoning | Gate |
|---|---|---|---|---|---|---|
| BF16 floor | 0.01279 / 96.39% / 0.9995 | 0.0438 / 92.97% / 0.981 | 0.0156 / 95.97% / 0.999 | 0.0104 / 96.50% / 1.000 | 0.0110 / 96.86% / 1.001 | — |
| PLE `Q4G64_F16S` | 0.01351 / 96.34% / 1.0000 | 0.0506 / 93.72% / 0.975 | 0.0165 / 95.78% / 1.000 | 0.0109 / 96.55% / 1.000 | 0.0113 / 96.81% / 1.001 | pass |
| PLE `W8G32_F16S` | 0.01285 / 96.40% / 1.0000 | 0.0410 / 94.06% / 0.992 | 0.0159 / 95.91% / 0.998 | 0.0104 / 96.63% / 1.001 | 0.0109 / 96.77% / 1.001 | pass |
| `hc-w8` | 0.01296 / 96.50% / 0.9991 | 0.0518 / 94.31% / 0.988 | 0.0158 / 96.00% / 0.997 | 0.0103 / 96.59% / 1.001 | 0.0110 / 96.99% / 0.999 | pass |
| `hc-w8-final-bf16` | 0.01297 / 96.49% / 0.9991 | 0.0518 / 94.23% / 0.989 | 0.0158 / 95.95% / 0.997 | 0.0103 / 96.61% / 1.001 | 0.0110 / 96.99% / 0.999 | — |

Next-token perplexity on trained positions is 2.2194 for FP32, 2.2184 for BF16, 2.2195 for the Q4
table and 2.2194 for the W8 table. Target top-1 is 77.84%, 77.84%, 77.90% and 77.82%.

All-token scope (98,304 positions, secondary). The gate limits here are KLD ≤ 0.09205 and
top-1 ≥ 93.69%.

| Arm | KLD | Top-1 | PPL ratio | Agentic KLD |
|---|---:|---:|---:|---:|
| BF16 floor | 0.08186 | 94.19% | 0.9955 | 0.2554 |
| PLE `Q4G64_F16S` | 0.08360 | 94.06% | 1.0027 | 0.2573 |
| PLE `W8G32_F16S` | 0.08169 | 94.22% | 0.9923 | 0.2544 |
| `hc-w8` | 0.08186 | 94.22% | 0.9948 | 0.2557 |
| `hc-w8-final-bf16` | 0.08188 | 94.23% | 0.9948 | 0.2558 |

The gate applies to the all-domain figure. Per domain, the agentic trained subset (about 1,200
positions from one document) is the noisiest. There the Q4 table (0.0506) and `hc-w8` (0.0518) sit
above `1.10 × 0.0438 + 0.002 = 0.0502`, while their top-1 rises above BF16's. The W8 table does not.
`quality.json` also holds the per-position-bucket values and the comparison against the BF16
forward.

### 13.3 Decisions

- The PLE table ships as `Q4G64_F16S`, the smallest format that passes in both scopes. The
  `W8G32_F16S` variant was produced with `--reuse` (43,914,621,696 bytes; every non-table payload
  byte-identical), checked, and deleted. Its report stays at
  `/volume/work/qwen4/convert/w8-reuse.conversion.json`. The same command rebuilds it.
- Every hyper-connection down/up, including both final mixers, is `W8G32_F16S`. `hc-w8` passes,
  and its KLD differs from `hc-w8-final-bf16` by −5.3e-6, well inside the 0.001 rule.
- Neither decision changes between the trained and all-token scopes.

## 14. Quality qualification

**Status: v3 storage is under UD-IQ4_NL's KLD with routed-expert and device-arena bytes unchanged
from v2; the runtime gate passes on BF16, INT8, `rk8v4` and `rk4v4` KV.** v3 encodes routed gate/up as
`NL4B256_F16S` and routed down as `Q5G64_F16S`, weighted by activation importance. Its storage KLD
is 0.01999 against UD-IQ4_NL's 0.02008, with top-1 95.55% against 95.53%. Neither passes the
relative rule below, and nor does any 4-bit arm measured here. The first rows of the table are the
unweighted v1 artifact.

### 14.1 Rule

The windows are the 48 held-out windows of Section 13.1. The reference is the FP32 forward of the
checkpoint. Each row reports KL(FP32 ‖ candidate) mean and top-1 agreement on trained positions
(70,641, from `Qwen4ChatEncoder.render_tokens_and_labels`). All-token figures and the agentic,
chat, code and reasoning slices are secondary; the agentic slice is published below. Two gates
apply, each relative to the model's own BF16 floor: KLD ≤ `1.10 × floor + 0.002` and top-1 ≥
`floor − 0.5` points. For Qwen4 that is KLD ≤ 0.01607 and top-1 ≥ 95.89%.

The storage gate scores FP32 arithmetic on the artifact's decoded weights, every signed code times
its stored scale, against the FP32 forward. The runtime gate scores the Text Program's logits
(`ninfer_qwen4_35b_a3b_quality_runner`, one 2,048-token prefill per window) against FP32
arithmetic on the same decoded weights, once per KV codec.

The Qwen3.8-27B precedent applies the same rule to its 48 windows from the same corpus. Its
calibration never reads those windows. Trained positions are the assistant turns its chat template
renders (69,321 positions). Section 13's measurement selects only the PLE table format and the HC
precision; it does not qualify the artifact.

### 14.2 Results

Measured 2026-12-07 on an RTX 4090 (`sm_89`, driver 620.70.10). Software: CUDA 13.5 for the NInfer
Release build; PyTorch 2.14.1+cu130, transformers 5.27.0.dev0 and gguf 0.19 for the Qwen4 reference;
PyTorch 2.14.0, transformers 5.17.0 and fla 0.6.0 for the 27B. FP32 matmul precision is `highest`.

| Row | KLD | Top-1 | × own floor | Agentic KLD / top-1 | Gate |
|---|---:|---:|---:|---|---|
| Qwen4 BF16 floor | 0.01279 | 96.39% | 1.00 | 0.0438 / 92.97% | — |
| Qwen4 storage (`qwen4_35b_a3b.ninfer`) | 0.02591 | 94.82% | 2.03 | 0.0834 / 91.80% | fail |
| Qwen4 storage, routed down Q6 on layers 32–39 | 0.02585 | 94.84% | 2.02 | 0.0841 / 91.30% | fail |
| Qwen4 storage v3 (`qwen4_35b_a3b.v3.ninfer`) | 0.01999 | 95.55% | 1.56 | 0.0758 / 91.46% | fail; under UD-IQ4_NL |
| Unsloth UD-IQ4_NL | 0.02008 | 95.53% | 1.57 | 0.0685 / 91.97% | fail |
| Unsloth UD-Q4_K_M | 0.01651 | 95.90% | 1.29 | 0.0705 / 92.89% | fail (KLD) |
| Qwen3.8-27B BF16 floor | 0.00031 | 99.09% | 1.00 | 0.00041 / 98.58% | — |
| Qwen3.8-27B storage (`qwen3_8_27b` v2) | 0.01098 | 96.51% | 35.6 | 0.0182 / 96.22% | fail (≤ 0.00234, ≥ 98.59%) |
| Qwen4 runtime, BF16 KV | 0.00813 | 97.16% | — | 0.0272 / 94.64% | pass |
| Qwen4 runtime, INT8 KV | 0.00835 | 97.17% | — | 0.0270 / 96.15% | pass |
| Qwen4 runtime, `rk8v4` | 0.01197 | 96.46% | — | 0.0366 / 94.56% | pass |
| Qwen4 runtime, `rk4v4` | 0.01466 | 96.15% | — | 0.0386 / 93.05% | pass |
| Qwen4 runtime, `rk2v4-e8` | 0.05276 | 92.63% | — | 0.1090 / 88.62% | fail |
| Qwen4 end to end, BF16 KV | 0.02594 | 94.79% | 2.03 | 0.0844 / 91.72% | — |
| Qwen4 end to end, `rk4v4` | 0.02936 | 94.40% | 2.30 | 0.0841 / 90.63% | — |
| v3 runtime, BF16 KV | 0.00781 | 97.16% | — | 0.0253 / 95.15% | pass |
| v3 runtime, `rk4v4` | 0.01441 | 96.14% | — | 0.0459 / 92.47% | pass |
| v3 end to end, BF16 KV | 0.02050 | 95.56% | 1.60 | 0.0752 / 92.38% | — |
| v3 end to end, `rk4v4` | 0.02420 | 94.98% | 1.89 | 0.0760 / 91.46% | — |
| v4 runtime, INT8 KV | 0.00784 | 97.13% | — | 0.0266 / 94.48% | pass |
| v4 end to end, INT8 KV | 0.02049 | 95.49% | 1.60 | 0.0770 / 92.47% | — |
| v4 runtime, `rk8v4` | 0.01195 | 96.57% | — | 0.0394 / 93.72% | pass |
| v4 end to end, `rk8v4` | 0.02256 | 95.23% | 1.76 | 0.0773 / 92.13% | — |

Runtime rows compare the Text Program with the decoded artifact. End-to-end rows compare it with
FP32. The agentic slice has 1,195 trained positions for Qwen4 and 846 for the 27B.

The runtime gate passes for BF16, INT8, `rk8v4` and `rk4v4` KV and fails for `rk2v4-e8`, which is
3.3× the KLD limit and 3.3 points under the top-1 limit (end to end 0.06302 / 91.86%). Its error
is largest in the first 256 positions (0.069–0.072) and falls to 0.048 at positions 1,024–2,047.
Each runner chunk reran one window and matched bit for bit, so the error is deterministic. The
Qwen4 Engine therefore refuses `rk2v4-e8` at startup.

v4 (`qwen4_35b_a3b.v4.ninfer`) copies every Text, MTP and table object of v3 byte for byte and
changes only Vision (Section 14.5), so every v3 Text row holds for v4.

v3 was measured on 2026-12-08 with the same software. Its storage error sits 0.00720 above the
floor, 45% less than v1's 0.01312, and its agentic slice is 0.0758 / 91.46%. The Text Program on
v3 stays inside the runtime gate with BF16 and `rk4v4` KV. With `rk4v4` the gate's agentic slice is
0.0459 / 92.47%. INT8 and `rk8v4` were measured on v4 on 2026-12-09 with the same software, against
the same decoded Text arm, and pass with 0.00784 / 97.13% and 0.01195 / 96.57%. Both are within
0.0006 KLD and 0.11 points of v1's rows.

Storage error above each model's floor is 0.01312 for Qwen4 and 0.01067 for the 27B. Qwen4's
excess is 1.23× the 27B's, and its raw KLD is 2.36× the 27B's. As a multiple of its own floor,
Qwen4 storage is 2.03× and the 27B 35.6×. Neither storage passes the relative rule. The 27B's
dense BF16 floor gives it a 0.00234 limit, almost all of it the 0.002 margin. UD-IQ4_NL is smaller
than our text weights and its KLD is 22% lower than ours.

Q6 routed down on layers 32–39 lowers KLD by 0.00006, short of the 0.001 adoption bar, so
`Q6_ROUTED_DOWN_LAYERS` is unchanged.

The Unsloth rows run the same FP32 forward on the weights of `unsloth/Qwen4-35B-A3B-GGUF`, decoded
with gguf-py. Its dequantization matches ggml bit for bit on every quant type these files use.
Tensors the GGUF keeps at F32/BF16 (routers, norms, GDN conv/dt/A, indexer projections) stay at
checkpoint values. Each arm uses its own IQ4_NL n-gram table. The arms differ in text weights:

| Weights (bytes) | Text (no table, no MTP) | n-gram table |
|---|---:|---:|
| ours (Section 11 device arena less MTP and Vision) | 21,341,358,176 | 10,880,243,712 |
| UD-IQ4_NL | 20,976,873,984 | 11,520,258,048 |
| UD-Q4_K_M | 23,059,436,032 | 11,520,258,048 |

UD-IQ4_NL stores routed gate/up as IQ4_XS (24 layers), Q4_K (16) or Q5_K (1). Its routed down is
Q4_K (24) or Q5_K (17), its token embedding IQ4_NL, its dense weights Q8_0 and its head Q6_K.
Unsloth publishes all-token KLD against BF16 (for example UD-Q4_K_M 0.0387 / 93.20%). Those
figures are context only, not this measurement.

### 14.3 INT8 prefill activations

Qwen4 runs every projection with BF16 activations. To decide whether an INT8 activation route for
prefill is worth building, `artifact_arms.py` emulates the production group-64 codec
(`src/ops/common/act_quant_g64.cu`: symmetric, per token, FP32 scale `amax/127`, round half to
even) on the input of each listed linear, at every position, and keeps the decoded v3 weights.
The router, the output head, the lookups, MTP and Vision stay BF16 in every arm. `a8-dense` covers
the QSA, GDN, shared-expert, hyper-connection and PLE projections. `a8-all` adds the routed experts,
and `a8-nohc` is `a8-dense` without the hyper-connection maps.

| Arm | KLD / top-1 vs decoded v3 | End to end vs FP32 | Router top-8 sets changed |
|---|---:|---:|---:|
| `a8-dense` | 0.01216 / 96.54% | 0.02180 / 95.29% | 39.6% |
| `a8-all` | 0.01221 / 96.41% | 0.02151 / 95.34% | 39.9% |
| `a8-nohc` | 0.00840 / 97.15% | 0.02006 / 95.43% | 31.9% |

The adoption rule required the `a8-dense` increment over decoded v3 to fit the `rk4v4` runtime
margin, 0.01607 − 0.01441 = 0.00166. It is 7.3× that margin, and 5.1× without the hyper-connection
maps, so the route is not built. The increment is the size of the BF16 floor and comes mostly from
changed expert selections, which reach 53–57% of tokens in layers 37–39. The routed experts add
almost nothing on top of the dense projections.

### 14.4 Reproduce

All commands run from the repository root with `PYTHONPATH=.` and the Qwen4 reference environment,
under `flock /tmp/gpu-big.lock`. `--work-dir` (default `/volume/work/qwen4/convert/quality`) holds
the Section 13 windows and the FP32 and BF16 hidden states that `tools.convert.qwen4_35b_a3b.quality`
writes. `CORPUS` is the Section 13.1 corpus. Use one `--out` directory per artifact, so a
reconverted artifact is rescored with the same commands.

```sh
# Storage arms: final hidden states of FP32 math on decoded weights.
python -m tools.parity.qwen4_35b_a3b.artifact_arms --artifact ART.ninfer --out ARMS \
  --arms artifact [q6-down] [gguf:LABEL=FIRST-00001-of-0000N.gguf]
# Storage rows (BF16 floor included).
python -m tools.parity.qwen4_35b_a3b.quality --arms ARMS --arm artifact [--arm LABEL] \
  --out storage.json
# Runtime and end-to-end rows, per KV codec (bf16, int8, rk8v4, rk4v4).
NINFER_QWEN4_35B_A3B_WEIGHTS=ART.ninfer python -m tools.parity.qwen4_35b_a3b.quality \
  --arms ARMS --arm artifact --runner BUILD/tests/ninfer_qwen4_35b_a3b_quality_runner \
  --kv CODEC --scratch SCRATCH --out runtime-CODEC.json
# INT8 activation emulation (Section 14.3): arms, then increments against the A16 arm.
python -m tools.parity.qwen4_35b_a3b.artifact_arms --artifact ART.ninfer --out ARMS \
  --arms artifact a8-dense a8-all 'a8:a8-nohc=attention+gdn+shared+ple'
python -m tools.parity.qwen4_35b_a3b.quality --arms ARMS --arm a8-dense --arm a8-all \
  --arm a8-nohc --versus artifact --out a8-quality.json
# Qwen3.8-27B floor and storage (an environment with fla and transformers).
python -m tools.parity.qwen3_8_27b.weight_kld --model QWEN3.8-27B \
  --corpus CORPUS --artifact v2=qwen3_8_27b.ninfer --out weight-kld-27b.json
```

The runner streams 8 windows at a time into `SCRATCH`. Each chunk is scored in a separate process
and deleted, because the Engine needs nearly the whole device. `--tokens-out FILE.npz` keeps the
per-position KLD and agreement of every row.

### 14.5 Vision

**Status: accepted (2026-12-08). v4 stores Vision at checkpoint BF16, so its Vision storage
increment is zero. The image passes the runtime gate. The video passes the tower criterion and
misses the sensitivity rule by 5%. Its error is in the Text path, not in Vision storage, and the
project owner accepted v4 with that miss recorded.**

Two criteria from Qwen4's own BF16 behaviour qualify an image or video answer. The oracle
`tools/parity/qwen4_35b_a3b/vision.py` applies both to a `ninfer_qwen4_35b_a3b_vision_runner` dump:

- Tower: NInfer's merged rows have a relative L2 against the pinned HF tower in FP32 (decoded
  artifact weights, the dump's patches) of at most 1.25 times that of the same tower run in BF16.
- Answer: FP32 Text on the decoded artifact, fed NInfer's merged rows, is scored against NInfer's
  logits over the greedy answer. The answer passes the runtime gate of Section 14.1 (mean KL ≤
  0.01607, top-1 ≥ 95.89%). Failing that, it passes the sensitivity rule: mean KL at most 1.25
  times the sensitivity, with top-1 at most 0.02 below the sensitivity's. The sensitivity is the KL
  between FP32 Text fed the FP32 tower's rows and FP32 Text fed the BF16 tower's rows.

Stored Vision weights must also fit the runtime limit. The storage increment is the KL between FP32
Text (decoded v3 Text) fed the FP32 tower with checkpoint weights and fed it with the artifact's
decoded weights. It must be at most 0.01607 for both media. The media are U8's: `img1.png` with
"Describe this image in detail." (280 patches, 64 answer tokens) and `clip.mp4` with "Describe this
video." (2,640 patches, 160 answer tokens).

U8's rows on v3, from U8's dumps:

| Medium | Tower rel. L2 / BF16 floor / ratio | Answer KL / top-1 | Sensitivity KL / top-1 | Criterion |
|---|---|---|---|---|
| image | 0.0325 / 0.0287 / 1.13 | 0.00895 / 96.88% | 0.00802 / 96.88% | runtime gate |
| video | 0.0694 / 0.0699 / 0.99 | 0.02883 / 94.37% | 0.02847 / 93.13% | sensitivity |

The storage increment, on U8's answer spans, with every arm except v4 measured in the oracle by
re-encoding v3's Vision matrices:

| Vision storage | Image KL / top-1 | Video KL / top-1 | Within 0.01607 |
|---|---|---|---|
| v3: `Q6G64_F16S` patch, `Q4G64_F16S`/`Q5G64_F16S` blocks, `W8G32_F16S` merger | 0.07080 / 87.50% | 0.05459 / 94.37% | no |
| `W8G32_F16S` tower and merger | 0.01079 / 98.44% | 0.03516 / 92.50% | video no |
| BF16 tower, `W8G32_F16S` merger | 0.01058 / 98.44% | 0.02033 / 95.00% | video no |
| `W8G32_F16S` tower, BF16 merger | 0.01165 / 95.31% | 0.02278 / 95.00% | video no |
| v4: BF16 tower and merger | 0 / 100% | 0 / 100% | yes |

Every quantized arm passes the image and fails the video. Video is the more sensitive medium. Its
own sensitivity on these arms is 0.017 to 0.028, above the limit, so the W8 merger alone (0.02033)
or a W8 tower alone (0.02278) misses it. v4 therefore stores every Vision matrix in BF16. FP32 Text
on decoded v3 Text, fed the checkpoint tower, sits at 0.04093 / 95.31% (image) and 0.03612 / 96.25%
(video) from the full FP32 checkpoint. With v3's Vision those were 0.09245 / 92.19% and 0.07953 /
91.87%.

v4's rows, from v4 dumps (each medium's own greedy answer):

| Medium | Tower rel. L2 / BF16 floor / ratio | Answer KL / top-1 | Sensitivity KL / top-1 | Criterion |
|---|---|---|---|---|
| image | 0.0312 / 0.0359 / 0.87 | 0.01124 / 96.88% | 0.01249 / 95.31% | runtime gate |
| video | 0.1033 / 0.0914 / 1.13 | 0.01953 / 98.12% | 0.01486 / 98.12% | none (limit 0.01858), accepted |

The video answer's error is lower than v3's (0.01953 against 0.02883), but the BF16-weight tower's
sensitivity on this answer is lower too. Five of 160 positions exceed 0.1 nats (maximum 1.36). This
row measures the Text path on NInfer's rows, which v4 does not change. NInfer's logits against the
full FP32 checkpoint (checkpoint tower and Text) are 0.06369 / 92.19% (image) and 0.03055 / 95.00%
(video). On U8's v3 dumps they were 0.10215 / 96.88% and 0.09707 / 89.38%.

The encoder is faster with BF16 matrices. It runs the BF16 MMA Linear route (`bf16_gemm_mma`) for
all seven Vision shapes, whose fc1 and fc2 zero-fill their 16-row and 16-column tails. Times are
the minimum of five encodes after a warmup, from `ninfer_qwen4_35b_a3b_vision_runner` with Vision
`on`:

| Medium | Patches | v3 encoder | v4 encoder |
|---|---:|---:|---:|
| image | 280 | 7.91 ms | 7.10 ms |
| video | 2,640 | 34.76 ms | 26.25 ms |

Startup at 262,144 positions with `rk4v4` KV (`ninfer_qwen4_35b_a3b_vision_real_test memory`):

| Vision, lanes, MTP | Weights GiB | KV tokens | Free after startup GiB |
|---|---:|---:|---:|
| `on`, 1, K=0 | 20.71 | 262,144 | 0.43 |
| `on`, 1, K=2 | does not start | | |
| `on`, 8, K=0 | does not start | | |
| `on`, 8, K=2 | does not start | | |
| `dynamic`, 1, K=0 | 19.88 | 262,144 | 1.56 |
| `dynamic`, 1, K=2 | 20.36 | 262,144 | 0.93 |
| `dynamic`, 8, K=0 | 19.88 | 395,584 | 0.29 |
| `dynamic`, 8, K=2 | 20.36 | 274,560 | 0.31 |

The `on` rows that do not start lack 0.35 to 0.95 GiB of runtime reservation and headroom, since
their device weights grew by 0.57 GiB. With v3, `on` started at 1 lane with K=2 and at 8 lanes with
K=0, and failed at 8 lanes with K=2. These limits are accepted: an explicit `--vision on` is
honored exactly and fails at startup, and long-context configurations use `dynamic` or Auto. Under
Auto, 8
lanes at 262,144 resolve to `dynamic` for K=0 and K=2 ("the dynamic Vision lease fits the KV
pool") and answer an image and a video. `dynamic` keeps its weights in host RAM, so its device
weights are unchanged from v3.

`ninfer-serve` with `--max-concurrency 8 --max-context 262144 --kv-capacity auto --kv-dtype rk4v4`
and no `--vision` also resolves `dynamic` for K=0 and K=2. Its pools are larger than the test's:
401,408 tokens at K=0 and 293,696 at K=2, with 265 and 191 MiB free after startup. With
`--vision off` they are 402,112 and 294,336. These pools were remeasured on 2026-12-11 with the
176 MiB headroom of `docs/maintainer/paged-kv-cache.md`.

Measured 2026-12-08 to 2026-12-09 on the RTX 4090 of Section 14.2, with the same Python software.
Reproduce, under `flock /tmp/gpu-big.lock`, with the oracle environment (torch, torchvision, av,
pillow and the pinned transformers):

```sh
# Dumps: prompt, patches, merged rows, greedy answer and its logits.
NINFER_QWEN4_35B_A3B_WEIGHTS=ART.ninfer BUILD/tests/ninfer_qwen4_35b_a3b_vision_runner \
  DUMP 64 image img1.png "Describe this image in detail."
NINFER_QWEN4_35B_A3B_WEIGHTS=ART.ninfer BUILD/tests/ninfer_qwen4_35b_a3b_vision_runner \
  DUMP 160 video clip.mp4 "Describe this video."
# Tower, answer, sensitivity and storage-increment rows of one dump.
PYTHONPATH=. python -m tools.parity.qwen4_35b_a3b.vision --dump DUMP --kind image|video \
  --media MEDIA --question QUESTION --artifact ART.ninfer --out vision.json
# Startup table.
NINFER_QWEN4_35B_A3B_WEIGHTS=ART.ninfer BUILD/tests/ninfer_qwen4_35b_a3b_vision_real_test memory
```
