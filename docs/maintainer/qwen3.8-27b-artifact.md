# Qwen3.8-27B artifact contract

This document defines the registered `qwen3.8-27b/groupwise-int` artifact: its identity,
persistent inventory, conversion entry point, and Engine binding. Model mathematics, dimensions,
frontend semantics, and state behavior are defined by
[`qwen3.8-27b-model.md`](qwen3.8-27b-model.md).

## 1. Identity

```text
filename   = qwen3_8_27b.ninfer
model_id   = qwen3.8-27b
weights_id = groupwise-int
target_key = qwen3_8_27b
recipe_id  = qwen3_8_27b-v2
```

The artifact contains Text, the optimized MTP draft head, MTP, Vision, and six frontend
resources. It may also carry the optional DFlash 2 drafter (Section 2.1) under the same identity.
The identity is read from the version-2 artifact directory; filenames and object counts do not
select the target or weight profile.

## 2. Persistent inventory

The artifact contains 1118 tensors and six resources, for 1124 objects in total. Tensor format
counts are:

| Format | Tensors |
|---|---:|
| `BF16` | 582 |
| `FP32` | 96 |
| `I32` | 1 |
| `Q4G64_F16S` | 183 |
| `Q5G64_F16S` | 246 |
| `Q6G64_F16S` | 1 |
| `W8G32_F16S` | 9 |

The two vocabulary matrices use `W8G32_F16S` with `row-split-k128-v1`:

| Object | Logical shape |
|---|---|
| `text/token_embedding` | `[248320,5120]` |
| `text/output_head` | `[248320,5120]` |

Text layers use the Q4/Q5/Q6 groupwise assignment, `text/draft_head` uses Q4, the Vision patch
projection uses Q6, and the registered MTP and Vision-merger matrices use W8. Direct tensors use
`contiguous-le-v1`; all quantized tensors use `row-split-k128-v1`. The complete ordered inventory,
logical row views, and aliases are defined by
`tools/convert/qwen3_8_27b/inventory.py`.

### 2.1 Optional DFlash 2 drafter

An artifact converted with `--dflash` appends 66 tensors after the base inventory, for 1184
tensors and 1190 objects. They add 31 `Q4G64_F16S` and 35 `BF16` tensors to the format counts
above and about 1.13 GiB to the file. The source is `z-lab/Qwen3.8-27B-DFlash2` at revision
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4`; its mathematics are in
[`qwen3.8-27b-model.md`](qwen3.8-27b-model.md) Section 8.

| Object | Logical shape | Format |
|---|---|---|
| `dflash/feature_projection` | `[5120,25600]` | `Q4G64_F16S` |
| `dflash/context_norm` | `[5120]` | `BF16` |
| `dflash/layers/{0..4}/input_norm`, `post_attention_norm` | `[5120]` | `BF16` |
| `dflash/layers/{0..4}/attention_convolution/projection`, `mlp_convolution/projection` | `[1280,5120]` | `Q4G64_F16S` |
| `dflash/layers/{0..4}/attention_convolution/base`, `mlp_convolution/base` | `[2,2,5120]` | `BF16` |
| `dflash/layers/{0..4}/attention/query_key_value` | `[6144,5120]` (Q, K, V rows) | `Q4G64_F16S` |
| `dflash/layers/{0..4}/attention/query_norm`, `key_norm` | `[128]` | `BF16` |
| `dflash/layers/{0..4}/attention/output` | `[5120,4096]` | `Q4G64_F16S` |
| `dflash/layers/{0..4}/mlp/gate_up` | `[34816,5120]` (gate, up rows) | `Q4G64_F16S` |
| `dflash/layers/{0..4}/mlp/down` | `[5120,17408]` | `Q4G64_F16S` |
| `dflash/final_norm` | `[5120]` | `BF16` |
| `dflash/selector/hidden_projection` | `[256,5120]` | `BF16` |
| `dflash/selector/predecessor_codebook`, `successor_codebook` | `[248320,256]` | `BF16` |

Every drafter projection uses Q4 because the target verifies each proposal, so drafter
quantization changes acceptance but not output. The projections see no calibration activations
and use equal column weights. Norms, convolution base kernels, the selector projection, and the two
selector codebooks stay BF16; the codebooks are lookup tables. The drafter reuses the target's
`text/token_embedding`, `text/output_head`, and optional `text/draft_head`; it has no embedding or
head of its own.

## 3. Conversion

Conversion has two steps. Calibration runs the BF16 model over a calibration corpus and records the
mean squared input activation of every column of every quantized text matrix. The converter then
quantizes each matrix with the importance-weighted scale search of
[`tensor-formats.md`](tensor-formats.md) Section 7:

```bash
python3 -m tools.convert.qwen3_8_27b.calibrate \
  --model /path/to/Qwen3.8-27B \
  --corpus /path/to/calibration-corpus.jsonl \
  --out out/importance.safetensors

python3 -m tools.convert.qwen3_8_27b.convert \
  --model /path/to/Qwen3.8-27B \
  --importance out/importance.safetensors \
  --out out/qwen3_8_27b.ninfer \
  --device cuda
```

The corpus is JSONL, one conversation per line: `{"domain": ..., "messages": [...]}` in the
official message schema, with `reasoning_content` on assistant turns. Calibration renders each
conversation with the checkpoint's own chat template and packs it into 2048-token windows. Within
each domain, conversations in hash order first fill 12 held-out windows. The following
conversations supply up to 64 calibration windows. Calibration never reads the held-out windows.
`tools.parity.qwen3_8_27b.weight_kld` scores them to compare artifacts with the checkpoint's FP32
forward.
The current corpus has reasoning, code, chat and agentic tool-use domains, about 0.5M calibration
tokens. The model generated its own thinking-mode replies to the reasoning, code and chat prompts.

The importance file holds one `float32[K]` vector per weighted object, keyed by object name, and the
corpus manifest in its metadata:

| Objects | Importance source |
|---|---|
| attention `query_key`, `gate_value` | normalized layer input |
| attention `output` | gated attention output |
| GDN `query_key`, `value_z` | normalized layer input |
| GDN `output` | gated, normalized GDN output |
| MLP `gate_up` | normalized post-attention input |
| MLP `down` | SiLU-gated activation |
| `text/output_head`, `text/draft_head` | final-norm hidden state |

`text/token_embedding` is a lookup table. MTP and Vision matrices see no text calibration
activations. Those tensors use equal column weights.

Before opening the output, the converter validates the following:
- the checkpoint configuration, source tensor shapes and dtypes;
- the frontend resources;
- the conversion recipes and complete object plan;
- the importance file's object set and vector shapes.

Adding `--dflash /path/to/Qwen3.8-27B-DFlash2` appends the drafter. The converter checks the
drafter's `config.json` against the pinned block size, convolution geometry, mask token, selector
rank and top-k, target layer ids, all-sliding layer types and RoPE theta, then preflights its
source tensors before writing. The verifier accepts the artifact with or without the drafter.
The published `qwen3_8_27b.dflash2.ninfer` in [tensorninja2/Qwen3.8-27B-NInfer](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer)
is this conversion of the v2 artifact with the drafter at the revision above. Download it instead
of converting:

```bash
hf download tensorninja2/Qwen3.8-27B-NInfer qwen3_8_27b.dflash2.ninfer --local-dir models
```

It writes the conversion report to `out/qwen3_8_27b.ninfer.conversion.json`. A `--dflash` report
also records the drafter repository, revision and configuration. The report records
the calibration file's SHA-256 and corpus manifest. The verifier needs the same importance file:

```bash
python3 -m tools.convert.qwen3_8_27b.verify out/qwen3_8_27b.ninfer \
  --model /path/to/Qwen3.8-27B --importance out/importance.safetensors
```

The converter owns and pins the official Qwen3.8 six-resource frontend profile. Relative to the
Qwen3.8-27B profile, `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` have
Qwen3.8-specific bytes; `generation_config.json`, `preprocessor_config.json`, and
`video_preprocessor_config.json` are byte-identical.

## 4. Engine binding

The registered mapping is:

```text
ArtifactIdentity(qwen3.8-27b, groupwise-int)
    -> WeightsProfile::GroupwiseIntW8Endpoints
    -> target qwen3_8_27b
```

The profile binds the embedding and output head as W8 and the Text body through the groupwise
binding. When the artifact carries the drafter, the binder validates every `dflash/` object and
places it on the device only for `--spec dflash`. Requesting DFlash from an artifact without the
drafter fails at load. Workspace selection follows the groupwise execution routes. The registry constructs the
27B `LoadedModel`, `SequencePlan`, and `Program`, and reports
`qwen3_8_27b/qwen3.8-27b/groupwise-int` in the load summary.
