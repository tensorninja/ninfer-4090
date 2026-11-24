# Inkling 2 Mini artifact contract

## Identity and conversion

`inkling-2-mini/native` is the checkpoint-native weight profile for `inkling2_mini`.
The source is `thinkingmachines/Inkling-2-Mini` at `ed40e7da625f594fc9c4990f5f66be24873c22d7`.
The converter reads the indexed main shards and `mtp.safetensors` on the CPU. It does not
calibrate, quantize, transpose, fuse or cast tensors. Vision is part of the main shards.

The published artifact in [tensorninja2/Inkling-2-Mini-NInfer](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer) is
the default conversion of this revision, SHA-256
`32c785c7d7f91a4445103d8ca5612ca124b859df9378c20494e9c1696ed3c92a`. Download it instead of
converting:

```sh
hf download tensorninja2/Inkling-2-Mini-NInfer inkling2_mini.ninfer --local-dir models
```

To convert and verify it yourself:

```sh
python -m tools.convert.inkling2_mini.convert --model /volume/models/Inkling-2-Mini \
  --out /volume/models/inkling2_mini.ninfer
python -m tools.convert.inkling2_mini.verify /volume/models/inkling2_mini.ninfer \
  --model /volume/models/Inkling-2-Mini
```

The default artifact has 1,298 tensors and seven raw resources (1,305 objects). `--without-vision`
and `--without-dspark` each omit a whole region. Both source files are still inventoried. The
converter validates the source index against the shard keys and checks every registered source
shape and dtype, including optional regions, before opening the output. Unknown indexed or MTP
keys get a rejection reason. Missing registered tensors and index/header disagreements are errors.
`<artifact>.conversion.json` records the source revision, configs, one binding or rejection per
source tensor, region selections, object statistics, artifact size and full-file SHA-256. It is
not part of the `.ninfer` directory.

## Inventory and binding names

| Region | Source | Objects | Artifact name |
|---|---|---:|---|
| Frontend | Files listed below | 7 | `frontend/<relative path>` |
| Text | Main, `model.llm.<suffix>` | 822 | `text/<suffix>` |
| DSpark | `mtp.safetensors`, `<key>` | 54 | `dspark/<key>` |
| Vision | Main, `model.visual.<suffix>` | 422 | `vision/<suffix>` |

The full artifact stores 1,048 BF16, 154 FP32, 40 E2M1, 48 E4M3FN and eight UE8M0 tensors.
Text accounts for 18,889,358,496 tensor bytes, DSpark 635,795,744 and Vision 636,512,256.

For tensors, replace **every dot** in the suffix or key with `/`. For example, the FP32 router in
layer 3 uses `text/layers/3/mlp/gate/weight`; the core does not store separate objects for repeated
passes. The writer emits regions in the order above and sorts tensors by binding name within each
region. The binder must look up names rather than rely on physical order.

The complete [binding table](../../tools/convert/inkling2_mini/bindings.json) lists each name,
artifact format, source dtype and **logical artifact shape**. Substitute each listed layer or
query index for `#`; a pattern with no `#` names a single object. It covers the embed/unembed,
24 stored decoder layers, cross-pass queries, controllers, all expert components, three DSpark
layers and Markov head, and 23 ViT layers, embeddings and projector. It is converter/test data,
not a runtime model graph or a resource embedded in the artifact. The conversion report contains
the fully expanded table for the selected regions.

The seven `raw-bytes-v1` resources are `tokenizer.json`, `tokenizer_config.json`,
`special_tokens_map.json`, `chat_template.jinja`, `generation_config.json`, `processor_config.json`
and `tiktoken/tokenizer.model`. These use the checkpoint filenames and original bytes. Inkling
has no Qwen video processor config. The converter pins the resource and configuration digests in
[`inventory.py`](../../tools/convert/inkling2_mini/inventory.py).

## Weight descriptors

BF16 and FP32 use `contiguous-le-v1`. This preserves signed zeros, subnormals and NaN payloads.
`text/unembed/weight` is BF16 `[201024,2304]`. Attention-residual queries and gate correction
bias are FP32. The pinned shard stores every router `mlp/gate/weight` as **BF16** `[128,2304]`;
FP32 router arithmetic does not make the persistent weight FP32. There are 23 attention queries,
not 24: indices 4, 10, 16 and 22 have shape `[3,2304]`, and the other 19 have shape `[2304]`.
Native expert components are **separate tensors**, not the
Qwen `NVFP4` single-matrix format. All code/scale planes use `expert-plane-row-major-v1`.
See [storage layouts](storage-layouts.md) for byte offsets and [numeric formats](tensor-formats.md)
for code values.

In `text/layers/<layer>/mlp/experts/`, each projection `p` is `w13` or `w2`. Both have `E=128`,
`N=2304`; `K=2304` for `w13`, `1152` for `w2`. Rows `2*j` and `2*j+1` of `w13` are gate and up
for intermediate channel `j`. Do not split at row 1152.

| Layers | Name | Format | Logical shape | Addressing |
|---|---|---|---|---|
| 0–19 | `<p>_weight` | `E2M1` | `[E,N,K]` | Packed `[E,N,K/2]` bytes, low nibble first |
| 0–19 | `<p>_weight_scale` | `E4M3FN` | `[E,N,K/16]` | One scale per contiguous 16 codes |
| 0–19 | `<p>_weight_amax` | `FP32` | `[E]` | One amax per expert |
| 0–19 | `<p>_weight_outer_scale_denominator` | `FP32` | `[1]` | Shared by all experts of that projection |
| 20–23 | `<p>_weight` | `E4M3FN` | `[E,N,K]` | One byte per code |
| 20–23 | `<p>_weight_scale` | `UE8M0` | `[E,N,K/32]` | Row-indexed scale bytes for logical 32×32 blocks |

For NVFP4, `W[e,n,k] = E2M1(code) * E4M3FN(scale[e,n,k//16]) * amax[e] / denominator[0]`.
Keep both FP32 fields. Activation quantization is the 4-over-6 minimum-absolute-error recipe;
the weight blob contains no activation scale. For MXFP8, multiply the E4M3FN code by
`UE8M0(scale[e,n,k//32])`. The file's scale row index is `n`, **not** `n//32`. Do not compress the
rows, expand the scales a second time or swizzle them at load. Despite the `[32,32]` label in
`hf_quant_config.json`, the actual scale words are not constant across all 32 consecutive rows
of a block in any of the eight MXFP8 scale banks.

## Reader and binder boundary

`NINFER_INKLING2_MINI_WEIGHTS` points to the artifact for `ninfer_inkling2_mini_artifact_test`.
Keep its conversion report next to it. The test opens the C++ reader without uploading weights,
checks every selected descriptor and compares the reader's complete-file fingerprint with the
converter's independent SHA-256. This is not an Engine load or numerical inference test.

The package binder must resolve the exact identity pair, require every selected tensor with its
specified format, layout and shape, retain the seven resources on the host, and reject partial
regions or unused objects. Bind the expert planes as individual buffers; a plane is not a dense
`Weight`. Use the single rank-three descriptor for each bank, not a named object per expert.
