# Inkling 2 Mini LoRA adapters, decisions and embeddings

`inkling-2-mini/native` serves generative, decision and embedding adapters from the same pool.
The [base artifact](inkling-2-mini-artifact.md) supplies the weights, tokenizer and image
processor. The adapter supplies decoder factors and, for decisions or embeddings, a head.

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

`--embedding-head "$peft/embedding_head.safetensors"` instead makes an embedding adapter, which
serves only `/v1/embeddings`. It adds `embedding/head/weight` BF16 `[D,2304]`,
`embedding/head/bias` `[D]` and `embedding/metadata`, with `D` in `[1, 2304]`. The metadata contract
is the Qwen one ([§4.7](qwen3.8-27b-lora-adapters.md#47-embedding-adapters)) with `hidden_size`
2304 and `pooling_token` `<|content_model_end_sampling|>` (EOS 200006). An adapter carries at most
one head. A pool holding an embedding adapter adds an embedding-head region of its largest `D` to
every slot, (D × 2304 + D) × 2 B, about 10 MiB at D = 2304.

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
later rescans. For `lora/inkling-2-mini/inkling-2-mini-decision-2.lora.ninfer`, point
`--lora-dir` at `lora/inkling-2-mini`; the pool name is `inkling-2-mini-decision-2`. Qwen can
use `lora/` without discovering the Inkling adapter.

`--lora-slots` fixes the number of resident device slabs, not the number of adapters on disk.
Each slab covers the union of the pool's sites at the pool's highest rank. Missing sites and
unused rank rows or columns contribute zero. A pool with a decision or embedding adapter also
reserves that head in every slot. At admission a resident adapter keeps its slot. Otherwise the
Engine takes a free slot or evicts the least recently used unpinned adapter. Live requests pin
their adapters; if all slots are pinned the request waits. Slot addresses stay fixed when the
occupant changes.

[Reload](../serving.md#reload-an-adapter) replaces an existing name after its requests drain.
The replacement must keep its kind and head geometry and fit the original site union and rank,
including any per-expert sites. The worker drops retained lanes for the old weights and switches
to the new SHA-256 for cache aliases and images. DSpark still drafts on the base weights.

A BF16 factor pair at padded rank `r` takes `2r × (in + out)` bytes per targeted layer, and an
expert pair takes 128 times that. Measured slot sizes at rank 16 across all 24 layers:

| Pool | Slot size |
|---|---:|
| seven attention sites | 20.4 MiB |
| attention and both expert sites | 776.4 MiB |
| `inkling-2-mini-decision-1` (attention sites and head) | 22.6 MiB |

The pool sizes every slot for its union, so one expert adapter in the pool makes every slot
776 MiB. A pool with a decision or embedding adapter also reserves a long-branch save region of
161.8 MiB per lane for the scratch copies of rings and convolution state, and about 209 MiB more
workspace. Any pool doubles the CUDA Graph allowance from 192 to 384 MiB, because base and
adapted rows capture separate graph families. All of this comes out of KV capacity; see
[the measured loss](../performance.md#lora-adapters).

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

A state with any non-user item renders after `state_token` as Inkling's chat transcript (role
tokens and tool format, escaped payloads), with no reasoning-effort block; a user-only state
renders as above. Unless Vision is off, OpenAI accepts images in order among the state text, in
tool outputs and in question instructions; a question image lies inside its branch. Inkling accepts
and ignores `detail`; it keeps the native height `H` and width `W`, padding right and bottom
to multiples of 40 pixels. Each image contributes marker `200005` followed by
`ceil(H/40) × ceil(W/40)` copies of `200054`. Only the latter rows receive Vision embeddings.
All rows, including the marker, count toward the budget. TypeSafe states contain only rendered text.

The state limit is 65,536 tokens including `state_token`. Each state plus one branch must fit
73,728 tokens and the configured lane context. Both APIs reject a longer state by default. Only
TypeSafe can keep the first 65,536 state tokens when the server enables `--systemone-truncate-states`.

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
A4/A8 expert forward. Unlike Qwen's A16-only question passes (`TextPhase::Decision`), Inkling has
no A16 expert execution path.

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

With `inkling-2-mini-decision-1`, BF16 KV meets the criterion on both sets. `rk4v4` meets it on
text. On images it misses in mean |Δp|, 0.0263 against 0.0253, and in max |Δp|, 0.366 against
0.3355. The max comes from one question whose four options nearly tie. Branch reordering and
cold repeats are bitwise; asking a question alone instead of packed changes it by up to about
0.05. [Inkling 2 Mini fidelity](../serving.md#inkling-2-mini-fidelity) publishes the tables and the
served task quality.

## Embedding rows and readout

OpenAI `POST /v1/embeddings` takes the embedding adapter's pool name; the
[serving contract](../serving.md#openai-embeddings) specifies the wire format. An embedding is a
prefill-only request on the decision route. Its state is a system message holding the escaped
instruction, which an empty instruction omits, then the user-message opener. Each item is a branch
that continues the state alone:

```text
state = <|message_system|> <|content_text|> instruction <|end_message|>
        <|message_user|> <|content_text|>
item  = parts <|end_message|> <|content_model_end_sampling|>
```

The kev-v1 escape applies to the instruction and item text, and adjacent text parts of an item
form one string. An image part renders as for a question image: marker `200005`, then
`ceil(H/40) × ceil(W/40)` copies of `200054` at native resolution, and `detail` is ignored. Vision
encodes each distinct image once per request. Text and image items pack together into segmented
branch passes of at most 512 readouts each; an item longer than a pass runs alone in chunks over
scratch copies of the rings and convolution state, as a long decision branch does.

The head reads the final normalized BF16 hidden row at EOS 200006, `v = W h + b` in FP32 through
`ops::pointer_head_project`, and the host truncates the vector to the requested width and
L2-normalizes it in FP64. State and items run the native A4/A8 expert forward. Embeddings use no
prefix reuse or continuation cache, and the lane retains nothing after the request. The limits are
8,192 state tokens, 32,768 tokens per item (lowered by `max_item_tokens`) and 262,144 tokens for the
state plus every item.

`tools/reference/inkling2_mini/embedding.py` is the FP32 oracle. It evaluates each item as the
isolated causal row `state + item` with native A4/A8 quantization and the head in FP64. Chunk
boundaries move BF16 roundings, router choices and NVFP4 scales that the 48 visits amplify: on a
synthetic head the oracle's own isolated, chunked and unbatched modes span cosine 0.70 to 0.97 for a
long item. `tests/targets/inkling2_mini/test_engine_embedding_real.cpp` therefore holds packed and
alone executions to cosine 0.99 and long-item chunks only to 0.5, a bar that catches a wrong
readout.

## Shared-weight stack

Generation, decisions and embeddings run on one set of resident base weights in one process. The
legend is the [Qwen one](qwen3.8-27b-lora-adapters.md#69-shared-weight-stack): `███` frozen base
weights, `░L░` the LoRA delta from the request's slot, `[H]` a per-adapter head in the same slot.

```text
                 GENERATION (chat)        DECISION                    EMBEDDING
                 base, or a               decision adapter            embedding adapter
                 generative adapter
                 ──────────────────       ────────────────────────    ─────────────────────────────
 input layout    Inkling chat             state ++ question           state = system message
                 template with            branches (packed),          holding the instruction
                 reasoning effort         delimited by                + user-message opener;
                                          <|unused_200011|> to        items = branches (packed),
                                          <|unused_200015|>           each ending <|end_message|>
                                                                      then EOS 200006 (pooling)
                         │                        │                             │
                         └────────────────────────┼─────────────────────────────┘
                                                  ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────────────┐
 │ ███ Vision: 23-layer ViT (width 1024) → 2×2 merge (4096)            frozen, no LoRA            │
 │     → projector 4096 → 4096 → 2304; images only, native resolution padded to                   │
 │     multiples of 40 px; reads chat images, decision state and question images,                 │
 │     and embedding image items                                                                  │
 ├────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ ███ embed [201024,2304] → RMSNorm (embed_norm) = x0    image rows replace placeholders         │
 ├────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ LOOPED DECODER: 24 stored layers, 48 visits per token, no RoPE                                 │
 │                                                                                                │
 │  visits 0-5    PRELUDE  layers 0-5    ─┐                                                       │
 │  visits 6-17   CORE p0  layers 6-17    │ same weights ×3; each visit has its own               │
 │  visits 18-29  CORE p1  layers 6-17  ◄─┤ KV and conv state; p1 and p2 restart from             │
 │  visits 30-41  CORE p2  layers 6-17  ◄─┤ the saved prelude state and blend messages            │
 │                                        │ from the previous pass through                        │
 │                                        │ ███ loop controllers (rank 64)                        │
 │  visits 42-47  CODA     layers 18-23  ─┘                                                       │
 │  global attention: layers 5, 11, 17, 23 (8 global visits, paged KV codec)                      │
 │  sliding window 1024: the other 20 layers (40 visits, BF16 cyclic rings)                       │
 │                                                                                                │
 │  ONE LAYER VISIT                                                                               │
 │  ┌──────────────────────────────────────────────────────────────────────────────────────┐      │
 │  │ ███ AttnRes read over B + [P] → xq, xk, xv (pseudo-queries, attention norms)         │      │
 │  │                                                                                      │      │
 │  │ ATTENTION (24 query heads, 8 KV heads × 128, relative bias, sinks)                   │      │
 │  │   ███ wq_du          (xq) ──░L░  q     [24×128]                                      │      │
 │  │   ███ wr_du          (xq) ──░L░  r     [24×16]   relative-distance bias              │      │
 │  │   ███ gate_attn      (xq) ──░L░  gate  [24×128]                                      │      │
 │  │   ███ attn_sink_proj (xq) ──░L░  sink  [24]                                          │      │
 │  │   ███ wk_dv          (xk) ──░L░  k     [1024]  → short conv → clip → KV              │      │
 │  │   ███ wv_dv          (xv) ──░L░  v     [1024]  → short conv → RMS norm → KV          │      │
 │  │   ███ relative attention (sliding ring or global paged KV)                           │      │
 │  │   ███ wo_ud ──░L░ → ███ static short conv (attention output)                         │      │
 │  │                                                                                      │      │
 │  │ ███ AttnRes read (MLP input, mlp_norm)                                               │      │
 │  │                                                                                      │      │
 │  │ MoE: 128 routed experts, top-8, no shared expert                                     │      │
 │  │   ███ router gate [128,2304] (BF16, FP32 bias)                                       │      │
 │  │   ███ w13_e [2304 rows, gate/up interleaved] ──░L░ w13,e (per expert,                │      │
 │  │       added to FP32 gate/up before SiTU)                                             │      │
 │  │   ███ SiTU (softcap 4 / 25) · γ                                                      │      │
 │  │   ███ w2_e ──░L░ w2,e (per expert, added to the FP32 down output)                    │      │
 │  │   numerics: layers 0-19 NVFP4 W4A4, layers 20-23 MXFP8 W8A8; the LoRA                │      │
 │  │   deltas read the BF16 rows before activation quantization                           │      │
 │  │ ███ static short conv (MoE output)                                                   │      │
 │  │                                                                                      │      │
 │  │ ███ residual update: P ← (P + attn_out) + y; a new block starts every 6 layers       │      │
 │  └──────────────────────────────────────────────────────────────────────────────────────┘      │
 │  The 9 LoRA sites belong to stored layers, so core layers 6-17 apply the same                  │
 │  factors on all three of their visits.                                                         │
 ├────────────────────────────────────────────────────────────────────────────────────────────────┤
 │ ███ final AttnRes read (output_query) over [E, b0, c², P², d]                                  │
 │ ███ final RMSNorm → hidden [2304, T] BF16             shared readout point                     │
 └───────────────┬─────────────────────────────────┬────────────────────────────────┬─────────────┘
                 │                                 │                                │
                 ▼                                 ▼                                ▼
 ┌───────────────────────────────┐  ┌─────────────────────────────┐  ┌────────────────────────────┐
 │ ███ unembed [201024,2304]     │  │ [H] pointer head, 256×2304  │  │ [H] embedding head, D×2304 │
 │     softcap 30·tanh(z/30)     │  │ q = Wq·h[decide] + bq       │  │ v = W·h[EOS] + b           │
 │ ███ DSpark drafter, 3 layers: │  │ k = Wk·h[option_close] + bk │  │ (about 10 MiB per slot,    │
 │     taps 5/23/41/48, Markov   │  │ softmax(q·k / 16T) → probs  │  │  D = 2304)                 │
 │     head; shares embed and    │  │ prefill only: no unembed,   │  │ truncate to d (Matryoshka) │
 │     unembed; K = 1..7         │  │ no DSpark                   │  │ → L2-normalize → vector    │
 │ sample → decode loop          │  └─────────────────────────────┘  │ prefill only: no unembed,  │
 └───────────────────────────────┘                                   │ no DSpark                  │
                                                                     └────────────────────────────┘
   ops::linear_fp32                   ops::pointer_head_project        ops::pointer_head_project
   + ops::tanh_softcap                + ops::pointer_head_score        (same Op, other weights)
```

What each request type reuses:

| Component | Generation | Decision | Embedding |
|---|:-:|:-:|:-:|
| Vision tower, embed and `embed_norm`, 24 layers in 48 visits, AttnRes, loop controllers, MoE experts, short convolutions, final read and norm | ✔ | ✔ | ✔ |
| Expert numerics (native NVFP4 A4, MXFP8 A8) | ✔ | ✔ (no A16 path) | ✔ (no A16 path) |
| LoRA sites (7 attention sites and per-expert `w13`/`w2`, from a slot) | optional | ✔ | ✔ |
| Chunked state prefill (sliding rings, global KV, convolution slots) | ✔ | ✔ | ✔ |
| Packed segmented branch passes (segmented relative attention and short convolutions) | – | ✔ | ✔ |
| Readout from the final-norm hidden state | last column → unembed | `decide` and `option_close` columns | EOS column |
| Head | unembed (frozen) | pointer head (in slot) | embedding head (in slot) |
| Decode, DSpark drafting, sampling | ✔ | – | – |
| State after the request | retained lane, continuation cache | state retained, continuation cache under `@decision/inkling2/v1/` | none; the lane retains nothing |

How it differs from Qwen:

- The decoder loops: its 12 core layers run three times, so one set of LoRA factors per stored layer
  acts on three visits.
- There are no GDN layers and no dense MLP. The LoRA set instead includes the routed per-expert
  `w13` and `w2` sites.
- Decisions and embeddings keep the native A4/A8 experts. Qwen runs decision state chunks and
  embeddings with the INT8 activation routes of prefill, and decision question passes with BF16
  activations.
- The hidden size is 2304, so the embedding head takes about 10 MiB per slot at D = 2304, against
  about 40 MiB on Qwen at D = 4096. A pool with an embedding adapter also reserves the 161.8 MiB
  long-branch save region per lane that a decision adapter needs.
- Vision ignores `detail`. Images keep their native resolution, padded to multiples of 40 pixels.

## Training

Adapter training is outside this repository. The training pipeline uses the checkpoint site names, row layout and readout above, and keeps the base experts
frozen and packed. The forward pass fake-quantizes activations with the serving NVFP4/MXFP8
recipes, and the backward pass uses straight-through gradients. Expert deltas use the same
BF16 inputs and FP32 outputs as serving.

Three 200-step pilots chose the sites, scored on the decision-v7 development split:

| Sites | Rank | Accuracy | ECE |
|---|---:|---:|---:|
| attention | 16 | 0.6052 | 0.045 |
| attention | 8 | 0.5530 | 0.047 |
| attention and experts | 8 | 0.5759 | 0.066 |

Attention only at rank 16 led on both measures, and expert factors would also make every slot
776 MiB. `inkling-2-mini-decision-1` is therefore LoRA rank 16, alpha 32 on the seven attention
sites, plus the pointer head. It trained for one epoch on decision-v7 (12,576 records,
1,572 steps, seed 0) in 1 h 15 min with a 17.17 GiB peak. The temperature 1.289 minimizes NLL on the calibration split.
The converted file is `lora/inkling-2-mini/inkling-2-mini-decision-1.lora.ninfer`, 23.8 MB. Its
[model card](../../model-cards/inkling-2-mini-decision-1/README.md) gives its served quality.

The current adapter, [inkling-2-mini-decision-2](../../model-cards/inkling-2-mini-decision-2/README.md),
continued training the same seven attention sites and pointer head for one epoch on 26,539 records.
On 2026-11-23, hard-v1 and devtools-v1 development accuracy rose by 14.1 percentage points over
decision-1 on an RTX 4090 with BF16 KV. No unknowable record drew an answer at 0.9 confidence or
higher. On short states, high-confidence errors rose by 1.2 points. The upper bound of 3.0 points
exceeded the 1-point limit.

## Cost

Measured on an RTX 4090 at a 4k context with `rk4v4` KV, a rank-16 attention adapter lowers B=1
decode from 131.0 to 121.6 tok/s (−7.2%), and attention plus experts lowers it to 118.5 tok/s
(−9.5%). Prefill of 4,096 tokens is 7.9% slower. Rows without an adapter skip the LoRA kernels.
Kernel time is not most of the cost. The six pre-attention sites share one grouped shrink and
one expand call, but the adapted decode graph still adds about 240 nodes that run in series,
and `sm_89` has no programmatic dependent launch to overlap them. The remaining lever is fusing
the LoRA products into the base projection kernels. [Performance](../performance.md#lora-adapters)
has the tables.
