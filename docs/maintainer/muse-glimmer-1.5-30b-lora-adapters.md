# Muse Glimmer 1.5 30B LoRA, decision and embedding adapters

`muse-glimmer-1.5-30b/int4` serves generative, decision and embedding adapters from one pool. The
[base artifact](muse-glimmer-1.5-30b-artifact.md) supplies the weights, tokenizer, image processor
and DFlash-2 assistant. The adapter supplies decoder factors and, for decisions, a pointer head or,
for embeddings, a linear embedding head. The test adapter `caveman-1`
(`model-cards/muse-glimmer-1.5-30b-caveman-1`) qualifies the generative path,
`muse-glimmer-1.5-30b-decision-1` (`model-cards/muse-glimmer-1.5-30b-decision-1`) the decision
path, and `muse-glimmer-1.5-30b-embedding-1` (`model-cards/muse-glimmer-1.5-30b-embedding-1`) the
embedding path. Adapter training lives outside this repository.

## Adapter format

The input is a PEFT directory with `adapter_config.json` and `adapter_model.safetensors`. Factor
keys name the checkpoint's own modules under `model.language_model.layers.N.`, optionally
prefixed by `base_model.model.`. `tools/convert/muse_glimmer_1_5_30b/convert_lora.py` needs no
base checkpoint: every shape is a constant in
`tools/convert/muse_glimmer_1_5_30b/lora_inventory.py`. It folds `lora_alpha / r` (or
`lora_alpha / sqrt(r)` for rsLoRA) into B in FP32 and writes the factors in BF16. Registered ranks
are 8, 16, 32 and 64. A lower rank is zero-padded up to the next registered rank. One file holds
one PEFT adapter at one rank. The converter rejects DoRA magnitudes, trained biases, per-module
rank or alpha patterns, layer subsets and residual-base initializations such as PiSSA. A site
must cover all 52 layers. `base_model_name_or_path`, when set, must name a Muse Glimmer 1.5 30B
base. Serving reads only the resulting `.lora.ninfer` file. Its header identity is:

```json
{"model_id": "muse-glimmer-1.5-30b", "weights_id": "lora-bf16"}
```

The header names the base model, so a Qwen or Inkling adapter in a Muse pool fails startup.

```bash
python3 -m tools.convert.muse_glimmer_1_5_30b.convert_lora --adapter "$peft" --out NAME.lora.ninfer \
    [--decision-head "$peft/decision_head.safetensors" |
     --embedding-head "$peft/embedding_head.safetensors"]
```

A generative adapter has only factors. `--decision-head` adds BF16 query and key weights
`[256,6656]`, their biases `[256]` and `decision/metadata`, through the hand-off reader shared by
every converter, `tools/convert/common/decision_head.py`. The metadata follows the
[Qwen3.8 contract](qwen3.8-27b-lora-adapters.md#46-decision-adapters) with `hidden_size` 6656,
`readout` `final_norm` and the five delimiter strings below. `--temperature`, `--description` and
`--release-date` override the trainer's values.

`--embedding-head` instead adds the BF16 head weight `[D,6656]`, its bias `[D]` and
`embedding/metadata`, through `tools/convert/common/embedding_head.py`. The metadata follows the
[Qwen3.8 contract](qwen3.8-27b-lora-adapters.md#47-embedding-adapters) with `hidden_size` 6656,
`readout` `final_norm` and `pooling_token` `<|end_of_text|>`. D is 1 to 6656.
`muse-glimmer-1.5-30b-embedding-1` uses D = 4096 with Matryoshka widths 64 to 4096. An adapter
carries one head or none, and the converter rejects both together.

`tools/convert/muse_glimmer_1_5_30b/make_synthetic_lora.py` writes synthetic PEFT directories for
tests and bring-up: `zero`, `canary` (one known entry per layer and site), `random` and a
`distinct` pair. `--sites` limits the sites and `--layers` confines the correction to some
layers. `--decision-head` adds a seeded pointer head in hand-off form, and `--embedding-head D` a
seeded embedding head of D rows with power-of-two widths from 64 and the default instruction
`Represent this document for retrieval.`.

## Sites and application order

Every one of the 52 layers has eight sites, one per Text projection. Each artifact pair is named
`text/layers/N/<object path>/lora_a` and `.../lora_b`, and shapes are logical, before rank
padding:

| Checkpoint module | Object path | A | B |
|---|---|---|---|
| `self_attn.q_proj` | `attention/query` | `[r,6656]` | `[4096,r]` |
| `self_attn.k_proj` | `attention/key` | `[r,6656]` | `[256,r]` |
| `self_attn.v_proj` | `attention/value` | `[r,6656]` | `[256,r]` |
| `self_attn.gate_proj` | `attention/gate` | `[r,6656]` | `[4096,r]` |
| `self_attn.o_proj` | `attention/output` | `[r,4096]` | `[6656,r]` |
| `mlp.gate_proj` | `mlp/gate` | `[r,6656]` | `[19968,r]` |
| `mlp.up_proj` | `mlp/up` | `[r,6656]` | `[19968,r]` |
| `mlp.down_proj` | `mlp/down` | `[r,19968]` | `[6656,r]` |

Two modules share the leaf name `gate_proj`: `self_attn.gate_proj` is the attention output gate
and `mlp.gate_proj` the SwiGLU gate. The converter matches each module by its full dotted path
inside the layer. `q_proj` and `k_proj` rows keep the checkpoint's half-split RoPE order, as in the
base artifact. The table has 416 sites, layer-major in the order above, and the bank lays out a
slot in the same order (`impl/load/lora_bindings.cpp`).

Each delta is `B @ (A @ x)`. Every site reads the BF16 projection input that the
[per-token INT8 codec](muse-glimmer-1.5-30b-model.md#42-target-activations-per-token-symmetric-int8)
encodes, never the INT8 codes, and adds its delta to the projection output before that output is
rounded to BF16:

- `q_proj`, `k_proj`, `v_proj` and the attention gate read the attention-input-normed hidden
  state. Their deltas add to the FP32 query, key, value and gate before the BF16 store, the q/k
  RMSNorm, RoPE, the cache write and the sigmoid gate.
- `o_proj` reads the sigmoid-gated attention output. Its delta adds to the FP32 sublayer output
  before the BF16 store, the post-attention norm and the residual add.
- `mlp.gate_proj` and `mlp.up_proj` read the pre-feedforward-normed hidden state. Their FP32
  deltas add to the FP32 gate and up inside the fused `fractional_linear_swiglu` LoRA form, before
  `silu(gate) * up` and the product's INT8 codec.
- `down_proj` reads the BF16 SwiGLU product. Its delta adds to the FP32 down output before the
  BF16 store, the post-feedforward norm and the residual add.

The six sites outside the FFN gate and up add their correction in the `fractional_linear`
epilogue, so each output is rounded to BF16 once. The fused gate/up form never materializes gate
and up separately. Both forms live in `src/ops/affine_linear`. Columns with no adapter, and calls
with no active site, are bit-identical to the plain leaf.

These modules carry no site, and the converter rejects each by name with its reason:
`embed_tokens`, `lm_head`, the norms, the DFlash-2 assistant (it drafts on base weights) and the
Vision tower.

## Pool, residency and reuse

`--lora-dir` discovers adapters at startup, as on the other targets. A generative adapter
`NAME.lora.ninfer` serves as chat model `muse-glimmer-1.5-30b-NAME`, so `caveman-1` serves as
`muse-glimmer-1.5-30b-caveman-1`. A decision adapter serves under its bare name on OpenAI
Decisions and System One, and the generation endpoints return 404 for it. An embedding adapter
serves under its bare name on OpenAI Embeddings only.

`--lora-slots` fixes the device slabs. Each slab holds the pool's site union at its highest rank,
with missing sites and unused rank rows zero. A rank-16 slot with all eight sites is 209,584,128
bytes (199.88 MiB). The attention sites alone take 56.06 MiB with query, key, value and output,
73.12 MiB with the gate, and 115.38 MiB with `down_proj` added. A pool with a decision adapter adds
the pointer head, 6.5 MiB, to every slot, and a pool with an embedding adapter adds the embedding
head at the pool's largest D, 52.0 MiB at D = 4096. Admission keeps a resident adapter in its slot.
Otherwise it takes a free slot or evicts the least recently used slot that no running lane pins.
Slot addresses never move.

Lanes, prefix aliases, continuation images and decision-state images are scoped by the adapter's
content fingerprint, the SHA-256 of its container, so state computed under one adapter never
continues under another. Continuation image version 3 records that fingerprint, all zero for the
base weights.

[Reload](../serving.md#reload-an-adapter) keeps the adapter kind, the head geometry and an
embedding adapter's request metadata fixed. On a serving Engine, the worker waits for earlier
submissions on that adapter, discards its retained lanes and overwrites its slot between rounds.
On a suspended Engine, the reload empties the slot and the first request after resume stages the
new file. The new SHA-256 scopes cache lookups. Neither decode nor DFlash-2 verify
needs graph recapture.

## Program integration

The Muse family Program carries one adapter slot per row, `-1` for the base weights, in prefill,
decode and DFlash-2 verify ingress, and drives `runtime::lora::SlotResidency` with its lane facts.
Without a pool, capture is unchanged: there is no LoRA leaf, workspace or graph node. With a pool,
each decode or verify graph captures every corrected leaf twice inside one executable, the base
leaf and the LoRA leaf, behind a node switch. The host flips the switch only when a round's adapter
use changes, that is, when the round goes from no adapter rows to some or back. Base rows in a
mixed round run the corrected leaves with slot `-1` and stay bit-identical to the base leaf. A
prefill chunk runs one lane's adapter eagerly and evaluates only the sites that adapter trained, at
its own rank. A graph round evaluates every site of the union at the bank rank, because its
selectors live on the device and the graph replays across occupants.

DFlash-2 runs with adapters. The assistant has no site: it drafts on base weights from the taps of
the corrected target layers, and the verify pass applies each row's adapter. Only the target
commits tokens, so speculation stays exact. An adapter that moves the output distribution lowers
acceptance. With `caveman-1` at K = 7, 11.3% of drafts were accepted against 27.0% for the base
weights, and a round committed 1.81 tokens against 2.89. DFlash-2 still decoded the adapter 1.46
times as fast as plain decode, against 2.3 times for the base
([Muse LoRA adapters](../performance.md#muse-lora-adapters)). The Qwen3.8 family still refuses
DFlash with an adapter pool at startup.

A Muse row's tokens do not depend on the batch it shares a round with
([batch invariance](muse-glimmer-1.5-30b-model.md#102-dflash-2)). That holds for adapter rows too,
so the Engine test compares each lane of a mixed batch with the same request alone.

## Decision rows and readout

OpenAI `POST /v1/decisions` and System One take the decision adapter's pool name; System One also
accepts `jev-latest` when it resolves to the adapter. The [serving contract](../serving.md) owns
rendering, typed answers and errors. Muse has no trained delimiter tokens. The state delimiter is
the checkpoint's own `<|begin_of_text|>`, so BOS sits at position 0 and is never a readout. The
other four are reserved special tokens, whose embedding rows are distinct and nonzero (norm 5.11 to
5.17, against 5.17 for ordinary tokens, and pairwise |cos| at most 0.03). The frontend inserts them
by id:

```text
state  = state_token  system_turn  rendered_state
branch = question_token  instructions  (option_open  option_text  option_close)+  decide

state_token     <|begin_of_text|>              200000
question_token  <|reserved_special_token_9|>   200009
option_open     <|reserved_special_token_10|>  200010
option_close    <|reserved_special_token_11|>  200011
decide          <|reserved_special_token_12|>  200012
system_turn     <|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs
```

The system turn is the chat template's identity line alone, without the knowledge cutoff, date,
reasoning strength or recipient guide. A user-only state, including every TypeSafe state, closes
it with `<|eot|><|start|>user<|message|>` and continues with the state text, escaped with the
kev-v1 rule and tokenized with added-token parsing. That prefix is 22 tokens including BOS. A
state with any other item renders as the chat template renders its messages. A leading developer
message joins the system turn after `\n\n`, the turn closes with `<|eot|>`, and each later message
is a closed turn: user and developer turns, assistant text as `to=user`, tool calls in the
assistant's recipient form, and tool outputs as `tool` turns holding `<tool_output>`. Caller text
in a transcript is kev-v1 escaped too. Each run of adjacent text parts is escaped as one string,
so a control token split across parts, such as `<` followed by `|eot|>`, cannot form. Tool-call
arguments are escaped the same way, and arguments that are not a valid JSON object render as `{}`.
Images render as `<|image_start|>`, one `<|patch|>` per row and `<|image_end|>`, through the
checkpoint's processor at its own resolution, up to 4,096 visual tokens each. `detail` is accepted
and ignored, and video is rejected. Every image counts against `--vision-max-tokens` across the
request. The distinct question images of one decision also share one Vision output of 4,096 rows,
so their visual tokens together may not exceed 4,096. A decision over that limit is rejected with
a media budget error, never downscaled. Each state row plus one branch must fit 73,728 tokens and
the lane context, and the state alone 65,536.

Execution is eager and prefill-only: no logits, sampling, CUDA Graph, DFlash-2 draft, assistant
context or turn checkpoint. The state prefills in `--prefill-chunk` spans, with Vision for its
uncached images. Each distinct question image is then encoded once, even when the state shows the
same image. Short branches pack into passes of up to one chunk. Token `j` of a branch sits at
position `state_length + j`. On the 13 global layers, `ops::gqa_attention_segmented` reads the
state's pages plus the branch's own keys and values, which it first encodes through the cache
codec into private workspace pages, so a branch key equals what a continuation prefill would read
back. On the 39 sliding layers, `ops::causal_swa_segmented` reads the state's ring plus the
branch's own columns. Neither writes the state. A branch longer than a pass runs chunk by chunk as
an ordinary continuation: the Program saves the state's 39 sliding rings, about 78 MiB, to the
lane's pinned checkpoint buffer before the first chunk and restores them after each, and the
branch's global K/V lands above the state and is trimmed afterwards. Only the state is reusable,
and it publishes as a `muse-glimmer-decision-state` image under an `@decision/muse_glimmer/v1/`
alias scoped by the decision adapter.

At `decide` and at each `option_close`, the head reads `final_norm`: the final RMSNorm with its
plain gain, the BF16 row of width `D = 6656` that `lm_head` reads. For pointer width `P = 256` and
temperature `T > 0`:

```text
q   = Wq @ h_decide + bq
k_i = Wk @ h_option_close_i + bk
p   = softmax_i(dot(k_i, q) / (sqrt(P) * T))
```

Muse's per-token INT8 activations are the model's semantics, not the `AllowA8` profile, so the
state, every branch pass and every long-branch chunk run the one W4A8 profile that chat prefill
runs. There is no decision `TextPhase` of its own: the leaves ignore the phase.

## Decision qualification

Every BF16 rounding difference flips some INT8 activation codes, and 52 layers amplify the flips.
Every served readout therefore sits far from the FP32 oracle, and as far from any other
decomposition of the same decision. With synthetic rank-16 adapters (σ 0.003) and a zero adapter,
on BF16 and `fq4g32` KV, one cold prefill's median readout relative L2 against FP32 was 0.41 to
0.47, and two cold prefills of the same sequences at chunk 256 and 2048 sat 0.37 to 0.46 apart.
With `muse-glimmer-1.5-30b-decision-1` the cold prefill sits 0.32 to 0.33 from FP32. kev's 0.03
per-question tolerance is not a target for this model.

`tools/parity/muse_glimmer_1_5_30b/decision.py` is the oracle. It runs each state-plus-branch
sequence alone through `tools/reference/muse_glimmer_1_5_30b` in the trained profile at FP32
(per-token INT8 fake quantization of every projection input and `fq4g32` fake quantization of
global K/V) on the checkpoint's exactly decoded weights. It applies the PEFT factors rounded to BF16
as the converter stores them, on the unquantized projection input, and evaluates the BF16-rounded
pointer head in FP64. It scores a directory that
`ninfer_muse_glimmer_1_5_30b_decision_runner OUT bf16|fq4g32 CHUNK [DECISIONS]` writes. The
runner asks the same four questions, one with 48 options, of `DECISIONS` ticket states of 20 to 59
sentences, which gives 60 readouts per decision. It writes the packed route, the alone route (each
question as its own decision), and, as the control, one cold prefill of each sequence with the
same adapter. `--gate 1.15` holds each decision route's median relative L2 over all option and
decide readouts to at most 1.15 times the control's. The report adds a 95% interval from 2,000
paired resamples of whole decisions. A BF16 KV run is still compared with the trained profile, so
its distance includes the absent `fq4g32` codec.

On synthetic adapters with one decision (60 readouts), the packed and alone routes measured 0.95
to 1.16 times the control. The alone route on BF16 KV at chunk 2048 measured 1.158, with an
interval of 0.99 to 1.27 that 60 readouts could not narrow. With
`muse-glimmer-1.5-30b-decision-1`, measured on 2026-12-20 on an RTX 4090 over 24 decisions with
1,440 readouts and states of 298 to 714 tokens, every arm sits at the control:

| KV | Chunk | Control median relL2 | Packed / control | Alone / control |
|---|---:|---:|---|---|
| `bf16` | 256 | 0.325 | 1.000 [0.998, 1.003] | 1.000 [0.997, 1.003] |
| `fq4g32` | 256 | 0.330 | 0.999 [0.995, 1.003] | 0.999 [0.995, 1.003] |
| `bf16` | 2,048 | 0.324 | 0.999 [0.995, 1.003] | 0.998 [0.994, 1.003] |
| `fq4g32` | 2,048 | 0.330 | 1.000 [0.993, 1.005] | 1.002 [0.997, 1.007] |

The earlier 1.158 came from the single-decision sample. At chunk 256 the 48-option branch runs as
four long-branch chunks.

`decision.py` also checks the served head. It recomputes every served probability of the packed
and alone routes in FP64 from that route's own captured readouts at the served temperature, and
requires agreement within 1e-5. The largest measured difference was 4.8e-7 with the trained
adapter. The oracle cache is keyed by a SHA-256 of the exact token layout, the checkpoint files
and the PEFT adapter, so a changed input recomputes the oracle instead of reusing a stale one.

Question by question, served probabilities stay outside kev's bar against the trainer's own rows.
On decision-v7's 1,468 development questions, served with `fq4g32` KV at the trainer's
temperature of 1.447, the median |Δp| per option is 0.0001, the p95 0.018 and the max 0.25, with
22 changed answers. The trainer's own check of packed against alone on the same weights reaches a
max of 0.11 in 8 questions. On the 1,264 clean questions, served accuracy is 0.879 and the
trainer's 0.873.

The segmented Ops were checked against FP64 oracles that read the state through the cache codec,
at Muse shapes (32 query and 2 KV heads of 128, window 2048) and on both KV storages: relative L2
1.4e-3 to 1.78e-3, under the 2.3e-3 limit of the ordinary head-128 attention. A one-segment call
equals the ordinary call of the same width bit for bit. A packed segment equals the same segment
called alone to within one BF16 ulp, not bitwise, because the split partition follows the call
width. A decision answer may therefore depend at rounding level on what it was packed with.

`tests/targets/muse_glimmer_1_5_30b/test_engine_decision_real.cpp` checks the observable contract
on a real artifact:

- A repeated cold decision and a decision on a state restored from L2 are bit-identical.
- A merged decision equals its question in one decision that asks all the merged questions, bit
  for bit.
- Alone, long-branch and prefix-continued decisions stay within max |Δp| 0.75 of the packed run.
- Question images are encoded once and never reach the state.
- A state with two small images that fits one nominal chunk still ends a prefill step at the
  second image's Vision batch. The request's step budget covers that step, and the next decision
  is served.
- Two 2,304-row question images fit the 8,192-token image budget but not the 4,096-row Vision
  output. The Engine rejects that decision as over its media budget and serves the next one.
- A user-only state opens with BOS and the fixed system turn.
- Chat under DFlash-2 is bit-identical while decisions prefill beside it.
- Adapter kinds and decision states do not cross adapters.

The 0.75 bar comes from the untrained synthetic head. Through it a cold prefill already sits up to
0.61 max |Δp| from the FP32 oracle, and a question alone up to 0.73. The bar catches a wrong
readout, not a calibration error. With `muse-glimmer-1.5-30b-decision-1` as the decider, the same
test measures at most 0.13, on the prefix-continued decision, and 0.029 for packed against alone.
A trained head has its own probability floor, measured with `decision.py` and against its
trainer's rows.

## Decision task quality

`muse-glimmer-1.5-30b-decision-1` trained one epoch on the decision-2 mix from a cold start, at
rank 16 on all eight sites with a pointer width of 256. It serves at temperature 1.866, fitted on
kev's 648-question held-out pool with a 90% interval of 1.70 to 2.05. The trainer's own
calibration-split fit was 1.447. The table compares its reads through `/v1/decisions` with
`fq4g32` KV against the reads of the two Qwen decision adapters, each side at its own pool
temperature, on development panels only:

| Panel | Questions | Muse accuracy | Qwen4 accuracy | Qwen3.8-27B accuracy | Muse − Qwen4 | Muse − Qwen3.8-27B | Muse ECE |
|---|---:|---:|---:|---:|---|---|---:|
| primary (hard + devtools) | 1,855 | 0.883 | 0.862 | 0.858 | +2.0 [+0.6, +3.5] | +2.5 [+0.9, +4.0] | 0.024 |
| hard-v1 | 1,083 | 0.923 | 0.890 | 0.863 | +3.3 [+1.5, +5.2] | +6.0 [+4.0, +7.9] | 0.017 |
| devtools-v1 | 772 | 0.825 | 0.823 | 0.850 | +0.3 [−1.8, +2.2] | −2.5 [−4.9, −0.1] | 0.037 |
| documents-v1 | 920 | 0.930 | 0.913 | 0.913 | +1.7 [+0.2, +3.3] | +1.7 [+0.0, +3.5] | 0.024 |
| decision-v7 | 1,264 | 0.879 | 0.872 | 0.881 | +0.7 [−0.6, +2.1] | −0.2 [−1.4, +1.1] | 0.033 |
| transfer-v4 (short) | 576 | 0.858 | 0.879 | 0.887 | −2.1 [−5.0, +0.7] | −3.0 [−5.4, −0.5] | 0.038 |
| breadth-v1 | 2,475 | 0.815 | 0.806 | 0.819 | +0.9 [−0.4, +2.3] | −0.4 [−1.5, +0.7] | 0.016 |

Differences are accuracy points with 95% paired bootstrap intervals over source-stratified
clusters. Qwen4 is `qwen4-35b-a3b-decision-1` and Qwen3.8-27B is `qwen3.8-27b-decision-2`, both
served with BF16 KV. At 0.9 confidence or more, Muse answers 2 of transfer-v9's 110 unknowable
questions, Qwen4 none and Qwen3.8-27B 25.5%. Muse trails both Qwen adapters on the short panel.
Against either one it fails all three of kev's short guards, on accuracy, Brier score and
confident errors.

## Embedding rows and readout

OpenAI `POST /v1/embeddings` takes the embedding adapter's pool name; generation and decisions
reject it, and embeddings reject every other kind. The
[serving contract](../serving.md#openai-embeddings) owns the wire format. An embedding uses the
shared layout of `src/runtime/embedding` with the Muse framing from
`ninfer/targets/muse_glimmer/embedding.h`:

```text
state = preamble  [system_open  instruction  system_close]  user_open
item  = text_and_images  item_close  pooling

preamble      <|begin_of_text|>           200000
system_open   <|start|>system<|message|>
system_close  <|eot|>                     200008
user_open     <|start|>user<|message|>
item_close    <|eot|>                     200008
pooling       <|end_of_text|>             200001
```

The embedding state has no identity line: the instruction is the whole system turn. An empty
instruction omits the bracketed system turn. The frontend escapes caller text with the kev-v1 rule
and tokenizes it with added-token parsing, as the other families do. Under the instruction
`Represent this document for retrieval.` the state is these 14 ids, and the item `hello` is
`[25681, 200008, 200001]`:

```text
200000 200022 15651 200023 84357 544 3286 393 64459 26 200008 200022 1556 200023
```

`tests/targets/muse_glimmer/test_frontend.cpp` asserts these layouts against
`tests/fixtures/muse_glimmer_frontend.json`, which
`tools/parity/muse_glimmer_1_5_30b/frontend_fixtures.py` writes from the contract's own encoding.
Images follow the decision image policy, including the shared 4,096-row limit on the distinct
images of one request; video is rejected.

Execution is the decision route's. The state prefills in `--prefill-chunk` spans and short items
pack into segmented passes of at most 512 readouts each; an item longer than a pass runs alone in
chunks, as a long decision branch does. Everything runs the W4A8 profile, eagerly, never in a CUDA
Graph or under DFlash-2. At each item's pooling token the head reads `final_norm`, the same BF16
row of width 6656 a decision reads. `ops::pointer_head_project` applies `v = W h + b` with the
leading `dimensions` rows of the slot's head into FP32, and the host truncates and L2-normalizes
each vector in FP64. Embeddings use no prefix reuse or continuation cache, and the lane retains
nothing after the request.

## Embedding qualification

`tools/parity/muse_glimmer_1_5_30b/embedding.py` is the oracle. It runs each state-plus-item
sequence alone through the FP32 trained-profile reference, with the adapter applied as for
decisions, and evaluates the BF16-rounded head in FP64. It scores a directory written by
`ninfer_muse_glimmer_1_5_30b_embedding_runner`, which embeds forty items packed and then each item
alone and, as the control, prefills each sequence cold with the same adapter. `--gate 1.15` holds
each route's median relative L2, over every item position and over the full-width unit vectors, to
at most 1.15 times the control's. The pooled hidden of one item swings with that item's code flips,
so the script reports it without gating it.

On a synthetic adapter (rank 16, σ 0.003, all eight sites, D = 4096), the packed and alone routes
measured 0.998 to 1.002 times the control on BF16 and `fq4g32` KV. The control's unit vector sits
at cosine 0.815 (minimum) and 0.854 (median) from the oracle's. That floor is high: through the
synthetic head two distinct items already sit at cosine about 0.88.

`embedding.py` also checks the served head. It applies the head in FP64 to each served item's own
pooled hidden state and requires every served head output of the packed and alone routes to match
within relative L2 1e-5. The largest measured difference was 2.4e-7. A run without served outputs
for both routes fails. The oracle cache is keyed like the decision cache.

`muse-glimmer-1.5-30b-embedding-1` passes the same gate, measured on 2026-12-25 with a prefill chunk
of 256. Each ratio is a route's median relative L2 over the control's:

| KV | Route | Item positions | Full-width unit vectors |
|---|---|---:|---:|
| BF16 | packed | 0.998 | 0.997 |
| BF16 | alone | 1.001 | 1.005 |
| `fq4g32` | packed | 0.996 | 0.992 |
| `fq4g32` | alone | 1.000 | 1.000 |

The control's unit vectors sit at cosine 0.989 (median) from the oracle's on both KV storages, with
a minimum of 0.980. The served head outputs match within relative L2 3.2e-7.

`muse-glimmer-1.5-30b-embedding-1` scores this MRR@10 on the 2,808 development queries, each ranked
against 14,561 documents. The served column was measured on 2026-12-25 with `fq4g32` KV:

| Width | Trainer, last step | Served |
|---:|---:|---:|
| 64 | 0.9065 | 0.9087 |
| 128 | 0.9303 | 0.9305 |
| 256 | 0.9394 | 0.9393 |
| 512 | 0.9448 | 0.9448 |
| 1,024 | 0.9472 | 0.9469 |
| 2,048 | 0.9495 | 0.9480 |
| 4,096 | 0.9495 | 0.9499 |

The widest gap at any width is 0.0022.

`tests/targets/muse_glimmer_1_5_30b/test_engine_embedding_real.cpp` checks the observable contract
on a real artifact:

- A repeated cold embedding is bit-identical.
- Vectors are unit-norm, and a narrower width is the renormalized prefix of the full one.
- A merged request equals its slice of one request that holds the same items in queue order. The
  match is bit for bit at full width and within 1e-6 at a narrower width. This includes the
  members that remain after one member is cancelled.
- Alone and long-item executions of an item stay within cosine 0.7 of the packed one.
- Image items run through Vision, and lanes retain nothing.
- Chat under plain decode and DFlash-2, and decisions, are unchanged beside embeddings.
- Adapter kinds do not cross, cancellation releases the lane, and over-limit items and widths are
  rejected.

An item alone and packed reached cosine 0.825, so the 0.7 bar catches only gross failures. The
bitwise checks hold for every head.

## Memory and cost

The bank is one device arena committed at startup, sized by the slot bytes above. A long decision
branch or embedding item takes no device memory of its own: it uses the lane's pinned checkpoint
buffer. On an RTX 4090 with a 4,096-token prompt and CUDA Graphs, an adapter pool that serves only
base requests costs about 0.4 ms per round, about 2%, in plain decode and in DFlash-2. That cost
has not been attributed. Over such a pool, a request on `caveman-1` costs 1.10, 1.13 and 1.38 ms
per plain decode round and 1.19, 1.80 and 3.33 ms per K = 7 DFlash-2 round at one, four and eight
lanes. At four lanes on `fq4g32` KV, cold decisions with a state of about 970 tokens and 8
questions answered 39 to 40 questions/s, and embeddings with a
synthetic adapter ran at 62 items/s. `muse-glimmer-1.5-30b-embedding-1` ran at 72.0 items/s on three
lanes.
[Muse LoRA adapters](../performance.md#muse-lora-adapters) has the tables.

## Verification

| Check | File |
|---|---|
| Converter: key mapping, the two `gate_proj` paths, rank padding, rejections by name, decision and embedding head round trips | `tests/targets/muse_glimmer_1_5_30b/test_lora_convert.py` |
| Pool: the 416-site table, union slab staging, zero padding and restaging | `tests/targets/muse_glimmer_1_5_30b/test_lora_pool.cpp` |
| Leaves at real shapes: every site against its complete FP64 formula on the decoded INT4 weights and the represented INT8 codec, mixed selectors per column and per DFlash-2 verify run, base columns bit-identical, call-width invariance | `tests/targets/muse_glimmer_1_5_30b/test_lora_leaves.cpp` |
| Segmented head-128 attention against FP64 | `tests/ops/test_gqa_attention_d128_segmented.cpp` |
| Engine: zero adapter equals base, a one-site adapter's residual shift is linear in alpha, mixed batches under plain decode and DFlash-2 equal each request alone, prefix and slot isolation | `tests/targets/muse_glimmer_1_5_30b/test_engine_lora_real.cpp` |
| Decisions | `tests/targets/muse_glimmer_1_5_30b/test_engine_decision_real.cpp`, `tools/parity/muse_glimmer_1_5_30b/decision.py` |
| Embeddings: framing ids, engine contract, FP32 oracle | `tests/targets/muse_glimmer/test_frontend.cpp`, `tests/targets/muse_glimmer_1_5_30b/test_engine_embedding_real.cpp`, `tools/parity/muse_glimmer_1_5_30b/embedding.py` |
| Served logits under an adapter | `ninfer_muse_glimmer_1_5_30b_program_runner --lora-dir DIR --adapter NAME` |

## Training hand-off

Training lives outside this repository. A trainer saves one PEFT adapter whose FP32 factors are
named

```text
base_model.model.model.language_model.layers.{i}.{self_attn.{q_proj,k_proj,v_proj,gate_proj,o_proj},mlp.{gate_proj,up_proj,down_proj}}.lora_{A,B}.weight
```

for `i` in 0 to 51, with A `[r, in]` and B `[out, r]` and scaling `lora_alpha / r`. It keeps the
assistant, Vision, `embed_tokens`, `lm_head` and the norms frozen. Its forward pass must match the
served profile above. Each site reads the BF16 projection input before the per-token INT8
activation codec and adds `B (A x) * alpha / r` to the projection output before its BF16 rounding;
the FFN gate and up deltas add before `silu(gate) * up`. The trainer this contract was written with
freezes the packed INT4 weights, fake-quantizes every projection input to per-token INT8 with an
identity straight-through estimator, and fake-quantizes global K/V to `fq4g32`. With a zero
adapter, its forward pass scored mean KL 0.0724, top-1 0.9008 and ΔNLL +0.0027 against the FP32
oracle on the 25 frozen Text cases, inside the Program's own gate (mean KL ≤ 0.080, top-1 ≥ 0.897,
|ΔNLL| ≤ 0.008, [Text qualification](muse-glimmer-1.5-30b-model.md#101-text)).

A decision trainer must also build rows exactly as above, with BOS, the identity system turn and
the user opener on user-only states, read `final_norm` at the same positions, and hand off
`decision_head.safetensors` with `hidden_size` 6656, `readout` `final_norm`, the kev-v1 escape and
the five delimiter strings (optionally their ids). An embedding trainer must build the state and
items exactly as above, read `final_norm` at each item's `<|end_of_text|>`, and hand off
`embedding_head.safetensors` with `hidden_size` 6656, `readout` `final_norm`, `pooling_token`
`<|end_of_text|>`, the kev-v1 escape, its Matryoshka widths, `default_instruction` and
`max_item_tokens`.

`caveman-1` (rank 16, alpha 32, all eight sites, 120 steps at effort `low`) checks the hand-off
end to end. Teacher-forced on 107 held-out rows (9,655 supervised tokens) rendered by the
trainer's own chat encoder, the trainer ran in FP32 and the served arm was one cold prefill per row
through `ninfer_muse_glimmer_1_5_30b_program_runner` on `fq4g32` KV. KL is KL(trainer ‖ served) in
nats:

| Arm | Mean KL | KL p99 | Top-1 | Trainer NLL | Served NLL | ΔNLL served − trainer (± SE) |
|---|---:|---:|---:|---:|---:|---:|
| zero adapter (floor) | 0.0704 | 0.451 | 0.8753 | 3.0982 | 3.1033 | +0.0051 ± 0.0050 |
| `caveman-1` | 0.0368 | 0.226 | 0.9126 | 1.5958 | 1.5967 | +0.0010 ± 0.0031 |

The served adapter's gap to the trainer is no larger than the zero-adapter gap: KL halves, top-1
rises, and ΔNLL is within one standard error of zero. Served NLL on the gold answers falls from
3.103 to 1.597, as the trainer's does. The table predates the LoRA epilogue fusion. After it, the
`caveman-1` mean KL measured 0.0372, a paired difference of 0.0004 ± 0.0006 from the value above.

### Training on the served weights

A trainer in the Engine's process can train on the weights the Engine serves instead of loading a
second copy. It starts the server with [`ninfer.serve`](../python.md#server), views the frozen
planes through `engine.weight_table()` ([weight views](../python.md#weight-views)), and suspends
the Engine while it runs a pass. Muse has no releasable weights, so the planes stay resident and
readable throughout. The trainer reads what the Engine executes:

| Objects | Layout | Planes |
|---|---|---|
| `text/layers/{i}/attention/{query,key,value,gate,output}`, `text/layers/{i}/mlp/{gate,up,down}`, `text/output_head` | `affine-n8-k128-v1`, device | `codes` `uint8 [N/8, K/128, 8, 64]`, `scale_offset` `float16 [N/8, K/256, 8, 2]` |
| `text/layers/{i}/{input_norm,post_attention_norm,pre_feedforward_norm,post_feedforward_norm}`, `text/final_norm` | BF16, device | one plane keyed by the object name |
| `text/embedding` | `affine-row-v1`, mapped host | `codes` `uint8 [202048, 3328]`, `scale_offset` `float16 [202048, 26, 2]` |
| `assistant/...` projections | `affine-n8-k128-v1`, device | as the text projections |

The trainer decodes a matrix into BF16 for each matmul, as `fractional_q4` defines
([storage](muse-glimmer-1.5-30b-artifact.md)), and gathers token rows from the mapped table. A
trainer that did so matched one that loaded the checkpoint. All 417 text matrices had the same
stored bytes and decoded values, and the token table and all 209 norms were byte-equal. A
1,915-token pass gave the same hidden states and loss bit for bit. The 832 LoRA gradients differed
by at most 0.0165 relative L2 (median 0.0065). Two runs of the checkpoint trainer differ from each
other by up to 0.0191 (median 0.0070).

The trainer's memory is what suspend frees: the KV pool, workspace and CUDA Graphs. It was
measured on an RTX 4090 on 2026-12-21, with the server started with `--spec dflash --draft-tokens
15 --vision dynamic --kv-dtype fq4g32 --kv-capacity auto --max-concurrency 8 --lora-slots 1`.
That server held 532,736 KV positions and left 5.04 GB free after startup. A rank-16 SFT run on
all eight sites, with 1,024-token rows and batch 1, peaked at 4.59 GiB allocated and 5.84 GiB
reserved by PyTorch. At least 2.65 GiB stayed free while it trained, and 4.60 GiB while the
Engine served. After a resume, the Engine sets aside what each CUDA Graph took at startup plus an
eighth, 0.69 GB against the 0.59 GB the graphs use, until the graph is captured. Free memory was
4.59 GiB right after resume and 4.69 GiB, as at startup, once the idle Engine had captured every
graph. The same recipe loading its own checkpoint peaks at 18.03 GiB allocated, more than the
card has beside a resident Engine.

On that server, suspend took a median 0.13 s and resume 0.018 s over 30 cycles. Resume keeps the
pinned host staging the Engine held before suspend and captures no CUDA Graph, so its time no
longer grows with lanes times decode frontiers. The first request after resume captures the
graphs its rounds need and then replays them: 16 tokens took a median 0.34 s, against 0.30 s once
every graph was captured. Over two live SFT runs, a request that arrived during a training pass
waited a median 1.78 s and 2.13 s. Nearly all of it was the rest of the pass; resume took 0.02 s.
The trainer's median step took 4.49 s and 4.50 s, against 4.40 s for the trainer that loads its
own checkpoint.
