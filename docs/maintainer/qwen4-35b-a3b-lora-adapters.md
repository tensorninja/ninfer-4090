# Qwen4-35B-A3B LoRA and decision adapters

`qwen4-35b-a3b/groupwise-int` serves generative and decision adapters from one pool. The
[base artifact](qwen4-35b-a3b-artifact.md) supplies the weights, tokenizer and image processor.
The adapter supplies decoder factors and, for decisions, a pointer head. Embedding adapters are
outside the Qwen4 product. The trained adapters are the generative `qwen4-35b-a3b-caveman-1`
(`model-cards/qwen4-35b-a3b-caveman-1`) and the decision adapter `qwen4-35b-a3b-decision-1`
(`model-cards/qwen4-35b-a3b-decision-1`). Adapter training lives outside this repository.

## Adapter format

The input is a PEFT directory with `adapter_config.json` and `adapter_model.safetensors`. Factor
keys name checkpoint modules under `layers.N.`, optionally prefixed by `base_model.model.`,
`model.` and `language_model.`. `tools/convert/qwen4_35b_a3b/convert_lora.py` needs no base
checkpoint: every shape is a constant in `tools/convert/qwen4_35b_a3b/lora_inventory.py`. It folds
`lora_alpha / r` (or `lora_alpha / sqrt(r)` for rsLoRA) into B in FP32 and writes the factors in
BF16. Registered ranks are 8, 16, 32 and 64. A lower rank is zero-padded up to the next
registered rank. One file holds one PEFT adapter at one rank. The converter rejects DoRA
magnitudes. A site must cover every layer of its group, for example all 10 QSA layers. Serving
reads only the resulting `.lora.ninfer` file. Its header identity is:

```json
{"model_id": "qwen4-35b-a3b", "weights_id": "lora-bf16"}
```

The header names the base model, so a Qwen3.8 or Inkling adapter in a Qwen4 pool fails startup.

```bash
python3 -m tools.convert.qwen4_35b_a3b.convert_lora --adapter "$peft" --out NAME.lora.ninfer \
    [--decision-head "$peft/decision_head.safetensors"]
```

A generative adapter has only factors. `--decision-head` adds BF16 query and key weights
`[256,2048]`, their biases `[256]` and `decision/metadata`, through the hand-off reader shared by
all three converters, `tools/convert/common/decision_head.py`. The metadata follows the
[Qwen3.8 contract](qwen3.8-27b-lora-adapters.md#46-decision-adapters) with `hidden_size` 2048,
`readout` `final_mixer` and the five delimiter strings below. `--temperature`, `--description`
and `--release-date` override the trainer's values. There is no `--embedding-head`, and a pool
fails startup on an adapter that carries embedding objects.

`tools/convert/qwen4_35b_a3b/make_synthetic_lora.py` writes synthetic PEFT directories for tests
and bring-up: `zero`, `canary` (one known entry per layer and site), `random` and a `distinct`
pair. `--sites` limits the sites, and `--decision-head` adds a seeded pointer head in hand-off
form.

## Sites and application order

QSA layers are 3, 7, ..., 39. The other 30 layers are GDN layers. Every layer has the shared
expert. Each artifact pair is named `text/layers/N/<object path>/lora_a` and `.../lora_b`, and
shapes are logical, before rank padding:

| Checkpoint module | Object path | Layers | A | B |
|---|---|---|---|---|
| `self_attn.q_proj`, query rows | `attention/query` | QSA | `[r,2048]`, shared | `[4096,r]` |
| `self_attn.q_proj`, gate rows | `attention/gate` | QSA | `[r,2048]`, shared | `[4096,r]` |
| `self_attn.k_proj` | `attention/key` | QSA | `[r,2048]` | `[512,r]` |
| `self_attn.v_proj` | `attention/value` | QSA | `[r,2048]` | `[512,r]` |
| `self_attn.o_proj` | `attention/output` | QSA | `[r,4096]` | `[2048,r]` |
| `linear_attn.in_proj_qkv` | `gdn/query_key_value` | GDN | `[r,2048]` | `[8192,r]` |
| `linear_attn.in_proj_z` | `gdn/z` | GDN | `[r,2048]` | `[4096,r]` |
| `linear_attn.in_proj_a` | `gdn/a` | GDN | `[r,2048]` | `[32,r]` |
| `linear_attn.in_proj_b` | `gdn/b` | GDN | `[r,2048]` | `[32,r]` |
| `linear_attn.out_proj` | `gdn/output` | GDN | `[r,4096]` | `[2048,r]` |
| `mlp.shared_expert.gate_proj` | `moe/shared_gate` | all | `[r,2048]` | `[512,r]` |
| `mlp.shared_expert.up_proj` | `moe/shared_up` | all | `[r,2048]` | `[512,r]` |
| `mlp.shared_expert.down_proj` | `moe/shared_down` | all | `[r,512]` | `[2048,r]` |

`q_proj` stores 256 query rows and then 256 gate rows for each of its 16 heads. The converter
de-interleaves its `lora_B` into the query and gate sites, which share one A stored as
`attention/query_gate/lora_a`. An adapter carries both or neither. With all 13 sites the table
has 320 site entries: 50 QSA, 150 GDN and 120 shared-expert.

Each delta is `B @ (A @ x)` on the projection's input `x`:

- The QSA query, gate, key and value deltas add to the BF16 projection outputs before the q/k
  RMSNorm, RoPE and the cache write. The output delta adds to the BF16 sublayer output before the
  residual combine reads it.
- The GDN `in_proj_qkv` and `in_proj_z` deltas add to the BF16 convolution input and output gate,
  before the convolution and the gated RMSNorm. `in_proj_a` and `in_proj_b` correct the FP32
  control projections inside `ops::gdn_gating_proj`, before softplus and sigmoid. `out_proj`
  corrects the BF16 sublayer output.
- The shared expert's gate and up deltas add to its FP32 gate and up inside `ops::sparse_moe`,
  before SwiGLU. The down delta adds to its FP32 output before the sigmoid shared-expert gate and
  the combine.

The BF16 sites use `ops::lora_delta_add`. The GDN control and shared-expert sites use the LoRA
forms of `gdn_gating_proj` and `sparse_moe` on the decode, small-T and prefill routes. Columns
with no adapter, and calls with no active site, are bit-identical to the plain Op.

These modules carry no site, and the converter rejects each by name with its reason: the QSA
indexer projection `index_qk_proj`, the PLE key and value projections, the routed experts (one
rank-16 slot would cost about 1.8 GiB), the router, the shared-expert gate, the hyper-connection
maps, `embed_tokens`, the Q6 `lm_head`, the MTP layer and the Vision tower.

## Pool, residency and reuse

`--lora-dir` discovers adapters at startup, as on the other targets. A generative adapter
`NAME.lora.ninfer` serves as chat model `qwen4-35b-a3b-NAME`. A decision adapter serves under its
bare name on OpenAI Decisions and System One, and the generation endpoints return 404 for it.

`--lora-slots` fixes the device slabs. Each slab holds the pool's site union at its highest rank,
with missing sites and unused rank rows zero. A rank-16 slot with all 13 sites is 42,332,160
bytes (40.37 MiB). A pool with a decision adapter adds the pointer head, 2.0 MiB, to every slot.
Admission keeps a resident adapter in its slot. Otherwise it takes a free slot or evicts the least
recently used slot that no running lane pins. Slot addresses never move.

Lanes, prefix aliases, continuation images and decision-state images are scoped by the adapter's
content fingerprint, the SHA-256 of its container, so state computed under one adapter never
continues under another. Continuation image version 4 records that fingerprint, all zero for the
base weights ([Qwen4 continuation images](../continuation-cache.md#qwen4-continuation-images)).

## Program integration

The Qwen4 family Program carries one adapter selector per row, `-1` for the base weights, in
prefill, decode and MTP verify ingress, and drives `runtime::lora::SlotResidency` with its lane
facts. Decode keeps one CUDA Graph family. Without a pool, capture is unchanged: there is no LoRA
leaf, workspace or graph node. With a pool, each corrected step is captured twice inside one
executable, the base leaves and the LoRA leaves, behind a node switch that
`cudaGraphNodeSetEnabled` flips. The host flips it only when a round's adapter use changes, that
is, when the round goes from no adapter rows to some or back. Base rows in a mixed round run the
corrected leaves with selector `-1` and stay bit-identical to the base path. Over eight batch sizes
at K = 2 the graphs grew from 138 to 172 MiB, so the allowance grows by 9 MiB per batch size.

The MTP draft layer always runs base weights. The verify pass runs the corrected main layers, and
only the target commits tokens, so speculation stays exact. A trained adapter may lower draft
acceptance; no trained adapter has measured it yet.

## Decision rows and readout

OpenAI `POST /v1/decisions` and System One take the decision adapter's pool name; System One also
accepts `jev-latest` when it resolves to the adapter. The [serving contract](../serving.md) owns
rendering, typed answers and errors. The delimiters are the Qwen3.8 tokens with the same ids,
inserted by id because the native encoder recognizes special tokens only in its own scaffolding:

```text
state  = state_token  preamble  rendered_state
branch = question_token  instructions  (option_open  option_text  option_close)+  decide

state_token     <|fim_prefix|>   248060
question_token  <|fim_middle|>   248061
option_open     <|box_start|>    248049
option_close    <|box_end|>      248050
decide          <|fim_suffix|>   248062
preamble        <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n  (13 tokens)
```

Text is escaped with the kev-v1 rule before tokenizing. A user-only state, including every
TypeSafe state, is the preamble followed by the state text: the system turn the native encoder
writes at effort `off`. A state with any other item renders as the encoder's own transcript at
effort `off`, which opens with the same preamble, so both forms share a prefix. Images follow the
Qwen detail profiles; video is rejected. Each state row plus one branch must fit 73,728 tokens
and the lane context, and the state alone 65,536.

Execution is eager and prefill-only: no sampling, CUDA Graph, MTP draft or turn checkpoint. The
state prefills in `--prefill-chunk` spans, with Vision for its uncached images. Each distinct
question image is encoded once into a separate store. Short branches pack into passes of up to
one chunk. Token `j` of a branch continues the state's MRoPE position. The segmented QSA indexer
and sparse grouped-query attention read the state's pages plus the branch's own BF16 K/V and index
records. The segmented GDN and convolution forms and the PLE n-gram hash and mix read the state's
lane state and one shared history. None of them writes the state. A branch longer than a pass
saves the lane state to the lane's pinned host buffer, runs chunk by chunk through ordinary
spans, then restores the state and trims the pages it wrote. Only the state is reusable, and it
publishes as a `qwen4-decision-state` image
([Qwen4 decision states](../continuation-cache.md#qwen4-35b-a3b-decision-states)).

At `decide` and at each `option_close`, the head reads the final mixer's output,
`gated_residual_read(residual, final_mixer)`, a BF16 row of width `D = 2048`. Qwen4 has no final
RMSNorm, so this is the row `lm_head` would read. For pointer width `P = 256` and temperature
`T > 0`:

```text
q   = Wq @ h_decide + bq
k_i = Wk @ h_option_close_i + bk
p   = softmax_i(dot(k_i, q) / (sqrt(P) * T))
```

Qwen4 admits no INT8 activation route, so the state and every branch run A16. There is no
decision `TextPhase` of its own: the leaves ignore the phase.

## Decision qualification

BF16 rounding of the residual stream changes at least one of a token's top-8 experts on up to 90%
of tokens by layer 30. Every BF16 readout therefore sits about 0.3 relative L2 from the FP32
oracle, and from any other BF16 decomposition of the same decision. With the routers forced onto
FP32's choices, the same distance is about 0.011. kev's 0.03 per-question tolerance is not a
target for this model.

`tools/parity/qwen4_35b_a3b/decision.py` is the oracle. It runs each state-plus-branch sequence
alone through the pinned Transformers modules in FP32 on the artifact's decoded weights, with the
PEFT adapter merged in FP32, and evaluates the BF16-rounded pointer head in FP64. With
`--served DIR` it scores the Engine's readout hidden rows instead. The control is one cold prefill
of each sequence, and `--gate 1.15` holds each decision route's median relative L2, over option
readouts and over every branch position, to at most 1.15 times the control's. The control runs
with the same adapter as the decision. On synthetic adapters the packed and alone routes measured
0.97 to 1.07 times the control, and on `qwen4-35b-a3b-decision-1` 0.94 to 1.02 on `bf16` and
`rk4v4` KV. That adapter's served probabilities, against the trainer's rows on 1,468
decision-v7 development questions, have p95 |Δp| 0.017, max 0.25 and 31 changed answers
([Qwen4-35B-A3B fidelity](../serving.md#qwen4-35b-a3b-fidelity)).

`tests/targets/qwen4_35b_a3b/test_engine_decision_real.cpp` checks the observable contract on a
real artifact: a repeated cold decision and a decision on a state restored from L2 are
bit-identical; alone, long-branch, prefix-continued and merged decisions stay within max |Δp| 0.6
of the packed run; question images are encoded once and never reach the state; a user-only state
opens with the preamble; chat under MTP is bit-identical while decisions prefill beside it; and
adapter kinds do not cross. The 0.6 bar is the measured spread of untrained synthetic heads,
0.53, plus margin. It catches a wrong readout, not a calibration error. With
`qwen4-35b-a3b-decision-1` the same test measures at most 0.041. A trained head has its own
probability floor, measured as above with `decision.py` and against its trainer's rows.

## Memory and cost

At `--max-context 262144 --max-concurrency 8 --kv-dtype rk4v4 --spec mtp --draft-tokens 2`, the
default KV pool, Auto Vision and `--lora-slots 2`, a pool with a decision adapter starts with
238.75 MiB free: an 84.74 MiB bank and graphs at 172 of 224 MiB. Without a pool the same server
starts with 390.75 MiB free and graphs at 138 of 152 MiB. An applied adapter adds about 1 to 2 ms
per decode round at one lane and at eight lanes without MTP, and 3 to 4 ms per K = 2 round at
eight lanes. A pool serving only base requests costs nothing measurable. A cold decision with a
7,180-token state and 20 questions takes about 0.84 s.
[Qwen4 LoRA adapters](../performance.md#qwen4-lora-adapters) has the tables.

## Verification

| Check | File |
|---|---|
| Converter: key mapping, `q_proj` de-interleave, rank padding, rejections by name, head round trip | `tests/targets/qwen4_35b_a3b/test_lora_convert.py` |
| Pool: site table, union slab staging and readback | `tests/targets/qwen4_35b_a3b/test_lora_pool.cpp` |
| Leaves at real shapes against FP64, mixed selectors, base columns bit-identical | `tests/targets/qwen4_35b_a3b/test_lora_leaves.cpp` |
| Op forms against FP64 | `tests/ops/test_gdn_gating_proj_parent_lora.cpp`, `tests/ops/test_sparse_moe.cpp` |
| Engine: zero adapter equals base, a one-site adapter's logit shift is linear in alpha, mixed MTP batches, prefix and slot isolation | `tests/targets/qwen4_35b_a3b/test_engine_lora_real.cpp` |
| Decisions | `tests/targets/qwen4_35b_a3b/test_engine_decision_real.cpp`, `tools/parity/qwen4_35b_a3b/decision.py` |

Each lane of a mixed decode batch is compared with the same batch run with that lane's adapter on
every lane, not with a run alone: a token's bits may depend on the round's width.

## Training hand-off

Training lives outside this repository. A trainer must use the checkpoint module names and site
set above, keep routed experts, the router, MTP and Vision frozen, and save one PEFT adapter.
A decision trainer must also build rows exactly as above, including the `<|fim_prefix|>` and
effort-`off` preamble on user-only states, read the final mixer's output at the same positions,
and hand off `decision_head.safetensors` with `hidden_size` 2048, `readout` `final_mixer`, the
kev-v1 escape and the five delimiter strings (optionally their ids).

A trainer should freeze the weights the engine serves, not the BF16 checkpoint.
`tools/convert/qwen4_35b_a3b/export_training_base.py` writes them from the artifact:

```bash
python3 -m tools.convert.qwen4_35b_a3b.export_training_base \
    --artifact /volume/models/qwen4_35b_a3b.v4.ninfer \
    --checkpoint /volume/models/Qwen4-35B-A3B --out /volume/models/qwen4-35b-a3b-base
```

The export copies every text object in its stored format as safetensors planes. Its docstring
gives each format's exact decode. It writes the n-gram table's raw row records to
`ple_table.records` and adds the tokenizer resources, `config.json` and the native chat encoder.
`qwen4_export.json` records the source artifact's identity and SHA-256, each object's format and
tensors, and each file's size and hash. Unless `--no-verify` is given, the export checks every
plane and a sample of table rows against the artifact's own decoders. The v4 export is 30.0 GiB
and takes about ten minutes. `convert_lora` checks the adapter's `base_model_name_or_path` leaf,
so the output directory name must contain `qwen4-35b-a3b`.
