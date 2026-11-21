# Inkling 2 Mini LoRA adapters and decisions

`inkling-2-mini/native` serves generative adapters and decision adapters from the same pool.
The [base artifact](inkling-2-mini-artifact.md) supplies the weights, tokenizer and image
processor. The adapter supplies decoder factors and, for decisions only, a pointer head.

## Adapter format

The input is a PEFT directory with `adapter_config.json` and `adapter_model.safetensors`.
Use checkpoint module names under `model.llm.layers.N`, as in vLLM PR 69028 at `fc144315`,
`vllm/models/inkling2/nvidia/lora.py`. For example, the query factors target
`model.llm.layers.0.attn.wq_du`, not vLLM's packed module `qkvr`.
`tools/convert/inkling2_mini/convert_lora.py` checks each pair of `lora_A` and `lora_B`
against the site table, folds `lora_alpha / r` (or `lora_alpha / sqrt(r)` for rsLoRA)
into B in FP32 and writes the factors in BF16. Supported ranks are 8, 16, 32 and 64;
one adapter uses one rank. The optional PEFT key prefix is `base_model.model.`.
Serving reads only the resulting `.lora.ninfer` file. Its header identity is:

```json
{"model_id": "inkling-2-mini", "weights_id": "lora-bf16"}
```

The header identifies the base model, not the served adapter name. A Qwen adapter in an Inkling
pool fails startup even if its filename looks like an Inkling adapter. A generative adapter has
only factors. Conversion with `--decision-head` adds BF16 query and key weights `[256,2304]`,
their biases `[256]` and `decision/metadata`. The metadata records the readout, delimiters,
escape rule, temperature and release information. These head tensors and metadata together
identify a decision adapter; a partial head is invalid. Generation rejects decision adapters;
decisions reject the base model and generative adapters.

```bash
python -m tools.convert.inkling2_mini.convert_lora --adapter "$peft" --out decision.lora.ninfer \
    --decision-head "$peft/decision_head.safetensors"
```

Omit `--decision-head` for generation. For decisions, `--temperature`, `--description` and
`--release-date` override the trainer's metadata. The four head objects are
`decision/head/{query,key}/{weight,bias}`. `decision/metadata` is a `raw-bytes-v1` UTF-8 JSON
object with exactly these fields: `format` (`ninfer-decision-head`), `format_version` (1),
`pointer_dim` (256), `hidden_size` (2304), `logit_scale` (0.0625), `temperature` (positive FP32),
`readout` (`final_norm`), `escape` (`kev-v1`), `delimiters` (the five strings below), `description`,
`release_date` (`YYYY-MM-DD`) and `base_model`.

## Sites and application order

`N` indexes the 24 stored layers. Each targeted module has its own factors, even when several
projections read the same input. Core layers 6 through 17 apply their factors on all three visits.
The checkpoint suffixes below follow `model.llm.layers.N.`. Each artifact pair is named
`text/layers/N/<object path>/lora_a` and `text/layers/N/<object path>/lora_b`.
All factors and head tensors use `BF16` / `contiguous-le-v1`; shapes are logical, before slot padding.

| Checkpoint module | Object path | Input | A | B |
|---|---|---|---|---|
| `attn.wq_du` | `attn/wq_du` | query input | `[r,2304]` | `[3072,r]` |
| `attn.wr_du` | `attn/wr_du` | query input | `[r,2304]` | `[384,r]` |
| `attn.gate_attn` | `attn/gate_attn` | query input | `[r,2304]` | `[3072,r]` |
| `attn.attn_sink_proj` | `attn/attn_sink_proj` | query input | `[r,2304]` | `[24,r]` |
| `attn.wk_dv` | `attn/wk_dv` | key input | `[r,2304]` | `[1024,r]` |
| `attn.wv_dv` | `attn/wv_dv` | value input | `[r,2304]` | `[1024,r]` |
| `attn.wo_ud` | `attn/wo_ud` | gated attention output | `[r,3072]` | `[2304,r]` |
| `mlp.experts.w13_weight` | `mlp/experts/w13_weight` | expert input | `[128,r,2304]` | `[128,2304,r]` |
| `mlp.experts.w2_weight` | `mlp/experts/w2_weight` | weighted SiTU | `[128,r,1152]` | `[128,2304,r]` |

The first six attention sites add `B @ (A @ input)` immediately after the input projection,
before short convolution, clipping or cache writes. `wo_ud` adds its delta after the output
projection, before the attention-output convolution.

The pinned vLLM implementation defines expert LoRA for BF16 experts only. NInfer and its trainer
use the following rule for the native NVFP4 and MXFP8 experts. Each routed row uses its token's
adapter and its selected expert's factors. `w13` reads the BF16 input before quantization. Add
the delta to the FP32 gate/up result before softcapped SwiGLU. Gate and up rows interleave:
rows `2j` and `2j+1` are gate and up for channel `j`. `w2` reads the BF16 `SiTU·γ` row before
re-quantization and adds its delta to the FP32 down result. Do not weight the down delta by `γ`
again. See the [model equations](inkling-2-mini-model.md#91-lora-and-decision-readout).

## Pool, residency and reuse

At startup `--lora-dir` discovers regular adapter files in one directory, without recursion or
later rescans. For `lora/inkling-2-mini/inkling-2-mini-decision-1.lora.ninfer`, point
`--lora-dir` at `lora/inkling-2-mini`; the pool name is `inkling-2-mini-decision-1`. Qwen can
use `lora/` without discovering the Inkling adapter.

`--lora-slots` fixes the number of resident device slabs, not the number of adapters on disk.
Each slab covers the union of the pool's sites at the pool's highest rank. Missing sites and
unused rank rows or columns contribute zero. A pool with a decision adapter also reserves a head
in every slot. At admission a resident adapter keeps its slot. Otherwise the Engine takes a free
slot or evicts the least recently used unpinned adapter. Live requests pin their adapters; if
all slots are pinned the request waits. Slot addresses stay fixed when the occupant changes.

For a BF16 factor pair at padded rank `r`, budget `2r × (in + out)` bytes per targeted layer;
multiply by 128 for an expert pair. At rank 16 across all 24 layers, the two expert sites cost
about 790 MB per slot and all attention sites about 21 MB per slot. Add the costs for a mixed
pool. These are factor sizes before alignment or a decision head. More slots leave less memory
for KV.

Retained lanes, prefix aliases, continuation images and session snapshots distinguish the base
from every adapter by the complete adapter artifact's SHA-256, not its name or slot index.
Changing the head or the temperature changes that identity. For generation with DSpark, the
drafter uses base weights and the target verifies with the selected adapter. Only the target
commits tokens, so speculation remains exact even if the adapter lowers draft acceptance.

## Decision rows and readout

OpenAI `POST /v1/decisions` takes the decision adapter's actual pool name. TypeSafe System One
accepts that name or `jev-latest` when it resolves to the adapter. The [serving contract](../serving.md) specifies
request rendering, typed answers and errors. Both APIs use one kev state followed by a separate
branch per question, without the chat template:

```text
state  = state_token  rendered_state
branch = question_token  instructions  (option_open  option_text  option_close)+  decide

state_token     <|unused_200011|>
question_token  <|unused_200012|>
option_open     <|unused_200013|>
option_close    <|unused_200014|>
decide          <|unused_200015|>
```

Each delimiter is one token. Before tokenizing rendered text, apply the kev-v1 escape:
replace `<|name|>` with `<¦name¦>` for names matching `[A-Za-z0-9_]+`. Insert the delimiters
as IDs so user text cannot start or close a branch.

With `--vision`, OpenAI accepts inline images in order among the state text. Inkling accepts
and ignores `detail`; it keeps the native height `H` and width `W`, padding right and bottom
to multiples of 40 pixels. Each image contributes marker `200005` followed by
`ceil(H/40) × ceil(W/40)` copies of `200054`. Only the latter rows receive Vision embeddings.
All rows, including the marker, count toward the budget. TypeSafe states contain only rendered text.

The state limit is 65,536 tokens including `state_token`. Each state plus one branch must fit
73,728 tokens and the configured lane context. TypeSafe keeps the first 65,536 state tokens and
rejects a row that still does not fit. OpenAI rejects overflow without truncating text or images.

Prefill the state once to frontier `F`, computing Vision once for uncached images. Pack complete
branches within the pass budget. Token `j` of each branch has absolute position `F+j` starting
at `j=0`. Segmented relative attention reads the state's sliding rings or global pages and that
branch's causal suffix. Segmented short convolutions start with the visit's committed K, V,
attention-output and MoE-output histories, then read only that branch's predecessors. Neither
Op writes the state. For a branch too long for one pass, chunk it on scratch copies of the rings
and convolution state, with private page writes above `F`. Discard the scratch and trim those
pages afterwards. Only the state is reusable. It can be retained in L1 or restored from L2/L3.
Its continuation aliases live under `@decision/inkling2/v1/` and bind the adapter and prepared
state, including image identity.

At `decide` and each `option_close`, gather the final normalized BF16 hidden row, width `D=2304`,
after the final attention-residual read and `norm`. For pointer width `P=256` and calibrated
temperature `T > 0`, compute:

```text
q   = Wq @ h_decide + bq
k_i = Wk @ h_option_close_i + bk
z_i = dot(k_i, q) / (sqrt(P) * T)
p   = softmax(z) over this question's options
```

There is no unembed, logit softcap, sampling or DSpark. Both state and branches run the native
A4/A8 expert forward. Unlike Qwen's A16-only `TextPhase::Decision`, Inkling has no A16 expert
execution path.

## Decision qualification

Compare served option probabilities with `tools/reference/inkling2_mini/decision.py`. The
independent FP32 reference applies the adapter and head to one isolated state-plus-branch row
per question, with native A4/A8 quantization. For image requests it prepares the state
independently of the serving frontend.

Qualify BF16 and `rk4v4` KV separately on the kev text set and the image set. For each, report
mean and maximum absolute option-probability difference and the count of questions whose
highest-probability option flips. All three must be no worse than the reference's own
packed-versus-isolated and chunking variation on the same set. Exercise reordered branches,
ring wrap, long-branch chunking and retained or restored state. Identical cold runs must repeat
bit for bit. This tests execution fidelity; it does not establish image-task accuracy or calibration.

## Training hand-off

The `inkling2_mini` target in the training pipeline owns training for `inkling-2-mini-decision-1`.
Use the checkpoint site names, row layout and readout above. Keep the base experts frozen and
packed. The forward pass fake-quantizes activations with the serving NVFP4/MXFP8 recipes;
the backward pass uses straight-through gradients. Apply expert deltas at the same BF16 inputs
and FP32 outputs as serving.

Run two 200-step pilots: rank-16 attention only, and the same attention plus rank-4 to rank-8
expert factors. Compare dev accuracy and expected calibration error. Keep attention only unless
the expert sites clearly improve the result. Train the selected sites and pointer head on
decision-v7, fit the temperature on the calibration split, then evaluate on dev. Hand off the
PEFT directory and `decision_head.safetensors` with the fitted temperature for conversion.
