# Runtime LoRA adapters — Qwen3.8-27B

## Status and scope

Opened 2026-08-19; delivered 2026-08-20; the adapter pool replaced the fixed eight-adapter bank on
2026-08-30. This file **is** the current implementation map for Qwen3.8-27B LoRA conversion and
runtime serving. Its boundary begins at a standard PEFT adapter directory produced outside NInfer.
It owns conversion into `.lora.ninfer`, artifact validation, banking and slot residency, execution,
adapter-scoped state, and request routing.

It remains a transitional document. Its stable contracts still owe migration into the permanent
authorities listed at the end of this section, after which this file is deleted.

Deliverable: external PEFT adapters converted to `.ninfer`, discovered from a directory alongside
the base artifact, and selected **per request by the OpenAI/Anthropic `model` string** —
`qwen3.8-27b` runs the unmodified base, `qwen3.8-27b-qlora-math` runs the base plus the `math`
adapter, with no reload between requests.

The pool of servable adapters is unbounded and costs only host memory. Device residency is a
separate, bounded resource: `--lora-slots` slabs are allocated at load and an adapter is swapped
into one at admission, LRU by last use, so a pool of a hundred adapters serves from two slots.

In scope:

- the adapter `.ninfer` contract and its converter;
- one new Op family that applies a low-rank correction with per-token adapter routing;
- directory discovery, bounded slot residency with admission-time swapping, request routing, and
  prefix-reuse isolation;
- serving-side model-name routing and `/v1/models`;
- a synthetic-adapter bring-up ladder that validates all of the above without a trained adapter.

Out of scope: adapter training, target profiles, corpora, training reports, adapters for
`qwen3.6-35b-a3b`, adapter merging into base weights, rescanning the directory after startup, and
target-module sets outside the registered contract. Adapter training is outside this repository.
Adding a name requires a restart. [Reloading a known name](../serving.md#reload-an-adapter)
uses the startup site union and slab rank. The caller verifies the artifact and assembles a
separate host slab. Once earlier submissions on that adapter finish, the worker drops retained
lanes and replaces the slot at its captured address. The bank publishes the new fingerprint
and decision temperature through the same views that the Program uses for restore and readout.

Pending migration: the adapter inventory belongs in `qwen3.8-27b-artifact.md`, the Op contract in
`op-development.md`, routing and prefix keying in `concurrent-inference-architecture.md`, and the
served surfaces in `serving.md` and `cli.md`. Once those absorb the contracts below, delete this
file.

## 1. Product-contract change

`AGENTS.md` currently states that the registered identities are `qwen3.8-27b/groupwise-int`,
`qwen3.8-27b/nvfp4`, and `qwen3.6-35b-a3b/groupwise-int`, and that `.ninfer` is the only C++ product
artifact. This work adds a **second artifact role** under the same container and a **second
resident weight source**, both explicitly registered. It does not add discovery, plugin loading,
string-driven execution, or runtime allocation.

Changes required in `AGENTS.md` when the work lands:

- "Current product contract" gains: the 27B target additionally accepts a directory of LoRA
  adapter artifacts, enumerated at startup and selected per request by name, of which a
  startup-fixed number are device-resident at a time.
- "Product and ownership boundaries" gains: `tools/convert/qwen3_8_27b` owns adapter conversion;
  `src/ops/lora` owns the low-rank correction Op; the adapter bank is package-owned persistent
  state; serving owns the model-name route table.

Adapter registration is **the directory**: `--lora-dir PATH` enumerates every `*.ninfer` in it,
sorted by filename, and the adapter's name is its filename stem with a trailing `.lora` removed, so
`math7.lora.ninfer` serves as `math7`. There is no per-adapter flag and no name-pattern matching.

This is a discovery mechanism, which the "no plugin discovery" rule in `AGENTS.md` would otherwise
exclude, so the distinction matters. The rule bars discovering *code paths* — execution is still
fully determined by the compiled Variant and the registered base identity. What the directory
enumerates is *weights in a registered format*: every entry is validated at load against the same
inventory, shape and identity contract, and a file that fails it aborts the load. The directory
changes how the set is named, not what may enter it.

## 2. PEFT handoff findings

Adapter training, the Qwen3.8-27B target profile and the pinned training environment are outside
this repository. NInfer's conversion and runtime paths consume the resulting standard PEFT adapter
directory without importing or invoking that training stack.

### 2.1 HF module names and their NInfer destinations

From `transformers/models/qwen3_5/modeling_qwen3_5.py`:

| HF module | Line | Shape (27B) | NInfer object |
|---|---|---|---|
| `self_attn.q_proj` | `:632` | `[12288,5120]` — head-interleaved 256 query + 256 gate per head | `attention/query_key` rows + `attention/gate_value` rows |
| `self_attn.k_proj` | `:635` | `[1024,5120]` | `attention/query_key` rows |
| `self_attn.v_proj` | `:638` | `[1024,5120]` | `attention/gate_value` rows |
| `self_attn.o_proj` | `:641` | `[5120,6144]` | `attention/output` |
| `linear_attn.in_proj_qkv` | `:417` | `[10240,5120]`, rows query 2048, key 2048, value 6144 | `gdn/query_key` + `gdn/value_z` value rows |
| `linear_attn.in_proj_z` | `:418` | `[6144,5120]` | `gdn/value_z` z rows |
| `linear_attn.in_proj_b` / `in_proj_a` | `:419-420` | `[48,5120]` | `gdn/b_projection` / `gdn/a_projection` |
| `linear_attn.out_proj` | `:403` | `[5120,6144]` | `gdn/output` |
| `mlp.gate_proj` / `up_proj` | `:701-702` | `[17408,5120]` each | `mlp/gate_up` gate rows `[0,17408)` / up rows `[17408,34816)` |
| `mlp.down_proj` | `:703` | `[5120,17408]` | `mlp/down` |

## 3. Scope decision — supported LoRA target modules

A LoRA delta is an additive correction to a projection's output, so a site is servable wherever
the engine materializes that output before anything nonlinear reads it, or where the Op that fuses
the projection with its nonlinearity takes the correction itself. Every linear of the text decoder
layers meets one of the two on the groupwise-int artifact. The two vocabulary endpoints at the
foot of the table meet it on every artifact whose endpoints are W8.

| HF module | NInfer call site | Served | Reason |
|---|---|:--:|---|
| `q_proj` (→ query + gate) | `ops::attn_input_proj` outputs `q_flat`, `gate_flat` | yes | plain BF16 destinations, read-modify-write |
| `k_proj`, `v_proj` | `k_flat`, `v_flat` | yes | same |
| `o_proj` | `ops::linear_add` into `x` | yes | already accumulates into the residual |
| `down_proj` | `ops::linear_add` into `x` | yes | same |
| `linear_attn.out_proj` | `ops::linear_add` into `x` | yes | same |
| `in_proj_qkv`, `in_proj_z` | LoRA forms of `ops::gdn_input_proj_conv_snapshot` / `_record` (verify, decode) and `ops::gdn_input_proj` (prefill) | yes, groupwise-int only | the leaf writes the projection as BF16 before the causal conv and its SiLU read it, so the delta lands there (§3.1). The NVFP4 single-parent projection has no LoRA form, so that profile refuses these two sites at discovery |
| `gate_proj`, `up_proj` | LoRA form of `ops::linear_swiglu` | yes, groupwise-int only | the delta must land before `silu(g) * u`, and `silu(g+dg)*(u+du)` does not decompose into `silu(g)*u + f(dg,du)`. The fused routes never materialize `g` or `u`, so the Q4 Op adds both deltas to its FP32 gate and up itself (§3.1). NVFP4 `linear_swiglu` has no LoRA form, so that profile refuses these two sites at discovery |
| `in_proj_a`, `in_proj_b` | LoRA form of `ops::gdn_norm_gating_proj` | yes, groupwise-int only | `[48,5120]` each. The control projection feeds `-exp(A_log) * softplus(a + dt_bias)` and `sigmoid(b)` without storing `a` or `b`, so the Op adds both deltas to its FP32 projection before the activations (§3.1, §5.1). The NVFP4 profile refuses these two sites at discovery with the other four |
| `lm_head` | LoRA form of `ops::linear` into `logits`, and of the MTP draft head | yes, W8 endpoints | the W8 routes add `B (A h)` to their FP32 logits before the one BF16 rounding. `text/draft_head` is a row gather of `lm_head`, so the draft head takes the same correction through its row map and MTP proposals stay in step with the target (§3.4) |
| `embed_tokens` | LoRA form of `ops::embedding` | yes, W8 endpoints | a gather, so the correction is a gather too: `B A[:, id]` joins the decoded FP32 row before its one rounding (§3.4) |

The vocabulary endpoints are model-level sites, one instance each rather than one per layer. Both
registered artifacts bind them as W8 (`groupwise-int` with `GroupwiseIntW8Endpoints`, and
`nvfp4`), so both profiles serve them. A Q6-endpoint groupwise-int artifact has no LoRA form for
either and refuses them at discovery. Training-side module roles and experimental modules are owned
by the training pipeline's Qwen3.8-27B target profile, outside this repository; `convert_lora.py`
remains authoritative at the handoff and rejects every unsupported module by name.

**Served target-module set:**

```
["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "out_proj",
 "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "lm_head", "embed_tokens"]
```

`out_proj` is `linear_attn.out_proj`; PEFT matches on the leaf name and it does not collide with
`self_attn.o_proj`. Together these cover the complete attention block in all 16 full-attention
layers, the whole MLP in all 64 layers, and every projection of all 48 GDN layers. The first twelve
leaf names are what a PEFT all-linear adapter for this model records as its `target_modules`, so
such an adapter converts as published. `all-linear` never includes the last two. PEFT drops the
output embedding from it, and `embed_tokens` is an `nn.Embedding`, not a `Linear`. An adapter trains
them only when its `target_modules` names them, and the converter refuses an `all-linear` config
whose weights file holds vocabulary factors.

`convert_lora.py` **hard-rejects** an adapter that trained any excluded module rather than
silently dropping it, and derives the site set from the factor pairs actually present. Supported
adapters with different site sets or ranks can share a pool because the runtime normalizes them
into its union profile at the pool's maximum rank (§6.8).

### 3.1 Registered sites

| Site id | Layers | `A` shape | `B` shape | Destination |
|---|---:|---|---|---|
| `attention/query` | 16 | `[r,5120]` | `[6144,r]` | `q_flat[6144,T]` |
| `attention/gate` | 16 | `[r,5120]` (shared with query) | `[6144,r]` | `gate_flat[6144,T]` |
| `attention/key` | 16 | `[r,5120]` | `[1024,r]` | `k_flat[1024,T]` |
| `attention/value` | 16 | `[r,5120]` | `[1024,r]` | `v_flat[1024,T]` |
| `attention/output` | 16 | `[r,6144]` | `[5120,r]` | `x[5120,T]` |
| `gdn/query_key_value` | 48 | `[r,5120]` | `[10240,r]` | projected conv input `[10240,T]`, rows query 2048 \| key 2048 \| value 6144 |
| `gdn/z` | 48 | `[r,5120]` | `[6144,r]` | output gate `z[6144,T]` |
| `gdn/output` | 48 | `[r,6144]` | `[5120,r]` | `x[5120,T]` |
| `mlp/down` | 64 | `[r,17408]` | `[5120,r]` | `x[5120,T]` |
| `mlp/gate` | 64 | `[r,5120]` | `[17408,r]` | FP32 gate inside `ops::linear_swiglu`, before SiLU |
| `mlp/up` | 64 | `[r,5120]` | `[17408,r]` | FP32 up inside `ops::linear_swiglu`, before the product |
| `gdn/a` | 48 | `[r,5120]` | `[48,r]` | FP32 `a` inside `ops::gdn_norm_gating_proj`, before `softplus(a + dt_bias)` |
| `gdn/b` | 48 | `[r,5120]` | `[48,r]` | FP32 `b` inside `ops::gdn_norm_gating_proj`, before `sigmoid(b)` |
| `output_head` | model | `[r,5120]` | `[248320,r]` | FP32 logits inside `ops::linear`, and the draft head's FP32 logits through its row map |
| `token_embedding` | model | `[r,248320]` | `[5120,r]` | FP32 decoded row inside `ops::embedding` |

At `r=16` with every site: **116,727,808 parameters**, **233.5 MB** BF16, **1,008 tensor objects**
per adapter. The eleven sites without the GDN control projections are 108,789,760 parameters,
217.6 MB and 816 objects, so `gdn/a` and `gdn/b` add 7,938,048 parameters (7.3 %). The nine sites
without gate/up or the control projections are 62,652,416 parameters, 125.3 MB and 560 objects.
The seven sites without the GDN inputs or gate/up are 42,205,184 parameters, 84.4 MB and 368
objects. The two vocabulary sites add 4,055,040 parameters each, 8,110,080 (16.2 MB) and four
objects together, so all fifteen are 124,837,888 parameters, 249.7 MB and 1,012 objects.

`lora_pool_spec(WeightsProfile)` in `src/targets/qwen3_8_27b/impl/load/lora_bindings.cpp`
chooses the site table per weights profile. The groupwise-int W8-endpoint profile registers all
fifteen. The NVFP4 profile registers nine, the seven original sites and the two vocabulary sites,
and lists the GDN input, MLP gate/up and GDN control objects as unserved. Discovery rejects an
adapter that carries one with an error that names the object and tells the user to convert without
those modules or to serve on the groupwise-int artifact. A Q6-endpoint groupwise-int profile
registers the thirteen layer sites and lists the vocabulary objects as unserved, with the remedy to
convert without `lm_head` and `embed_tokens`. The table appends each addition after the sites it
already held: the GDN input sites follow the original sites, gate/up follow them, the GDN control
sites follow those, and the vocabulary sites come last. Adding a site never moves the slab offsets
of the sites before it, and a 7-site adapter's offsets are the same in every profile.

The two GDN input sites read the layer's normed hidden state `h` and correct the BF16 projection
before the causal conv reads it. `delta = B @ A` row-slices exactly like the base projection, so
`gdn/query_key_value` keeps HF `in_proj_qkv` row order, which is also the conv channel order. Both
sites form one correction group, which the LoRA forms of the GDN input Ops add in the projection
epilogue (§5.1). Prefill calls the `gdn_input_projection_lora` leaf (`ops::gdn_input_proj`).
Verify and decode call the snapshot and record LoRA leaves (`ops::gdn_input_proj_conv_snapshot`
and `ops::gdn_input_proj_conv_record`). In every form the correction joins the FP32 accumulators
before the projected plane is rounded and stored, so the conv reads the corrected projection. The
conv history, the speculative snapshots and the replay records therefore hold corrected values and
are adapter-scoped like every other piece of lane state (§6.6).

The two MLP input sites also read the post-attention normed `h`. They correct the halves of the
fused Q4 `mlp/gate_up` parent, and no route materializes either half, so they form one
`ops::LoraGroup` that the LoRA form of `ops::linear_swiglu` applies inside the Op. Each keeps its
own `lora_a` and its own inventory group, so an adapter may train either alone:

```
g = gate_up[0:17408] + B_gate (A_gate h),  u = gate_up[17408:34816] + B_up (A_up h)
activation = silu(g) * u
```

The Op launches the shrink `A h` for both sites into an FP32 `[T][2][r]` workspace plane, then each
of the four Q4 routes (GEMV, small-T MMA, split-half MMA, INT8 row-split) adds `B` times it to its
FP32 gate and up before the product. The routes differ in where and how:

| Route | Expansion | Where it enters |
|---|---|---|
| GEMV (`A16Only`, T=1) | FP32 dot of the stored BF16 `B` row with the FP32 shrink | added to the reduced gate and up |
| small-T MMA (`A16Only`, 2 ≤ T ≤ 4096) | BF16 MMA, the FP32 shrink split into a BF16 high and low pair | added after the split-K fold |
| split-half MMA (`A16Only`, T > 4096) | the same BF16 high/low MMA | seeds the accumulators before the K loop |
| INT8 row-split (`AllowA8`, every T) | the same BF16 high/low MMA | seeds the accumulators before the K loop |

The high/low pair keeps about 16 significand bits of each shrink value, so the routes round the
addend differently and add it at different points of the base reduction. This is accepted
reassociation, as for the base Op. Each route is held to the FP64 oracle under its own criterion,
and no route has to reproduce another bit for bit. The difference shows when the trained factors
cancel. The GEMV keeps a correction below 2^-16 of the shrink magnitude that the MMA routes round
to zero (`tests/ops/linear_swiglu/test_q4_lora.cpp`, the cancellation case).

The correction always reads the BF16 `h`. Under `AllowA8` only the base projection sees the
group-64 quantized activation. A column whose selector is negative, and every column of a call with
neither site active, is bit-identical to the uncorrected Op. So is an element whose computed
correction is exactly zero, as zero factors give. A correction that only cancels mathematically
may round to a small nonzero value and is held to the criterion instead. A tensor-core warp whose
columns route to different adapters evaluates each adapter's `B` over all of its columns and zeros
the other columns' shrink operands. That keeps base-only columns exact only while every factor is
finite, since 0 × Inf is NaN. The converter and bank staging therefore reject an adapter holding a
non-finite factor or head value (§4.5, §6.8).

The down site then corrects the residual from the corrected activation, as before.
`Variant::post_mixer_lora` receives the gate/up group and the down group separately, so an eager
call whose adapter trained only one of them runs only that one.

The two GDN control sites read the same normed `h` as the GDN input sites. The 27B control
projection is BF16 `[48,5120]` for each of `a` and `b`, and its routes feed the FP32 projection
straight into the gate activations without storing it:

```
a' = a_projection h + B_a (A_a h),  b' = b_projection h + B_b (A_b h)
g = -exp(A_log) * softplus(a' + dt_bias),  beta = sigmoid(b')
```

So `a` and `b` form one `ops::LoraGroup` that the LoRA form of `ops::gdn_norm_gating_proj` applies
inside the Op, before the activations (§5.1). Each keeps its own `lora_a`, so an adapter may train
either alone. `g` and `beta` are the GDN decay and write strength, so the correction reaches the
recurrent state, which is already adapter-scoped lane state (§6.6).
`Variant::gdn_norm_control_projection_lora` is the leaf; `TextContext::gdn_mix` calls it whenever
the lane has a bank and the group has an active site, in every phase.

### 3.2 Why the table includes `gdn/output`

Only 16 of the 64 layers are full attention. Without `gdn/output` the adapted token-mixing path
reaches those 16 and the remaining 48 carry `mlp/down` alone, so three quarters of the model gets a
single adapted projection. The site was registered from the start but the trainer did not target it
until it was measured, which left trained adapters unable to share a bank with the project's own
7-site fixtures.

Adding it costs **+25.8 %** parameters (33,554,432 → 42,205,184), **+50 %** correction calls per
step (96 → 144, because each GDN layer gains a second call), and the prefill throughput in §8.1.

Two paired A/B runs measured what it buys. Each holds rank, alpha, steps, seed, schedule and data
fixed so the site set is the only variable, both at `r=16` over a 120-step schedule:

| Probe | n | 6-site | 7-site | Paired result |
|---|---:|---|---|---|
| Register transfer | 185 | 0.9321 mean | 0.9236 | diff **−0.0085**, 95 % CI [−0.027, +0.009], sign test p = 0.26 |
| Held-out math accuracy | 100 | 32 % | **37 %** | 7 discordant wins vs 2, McNemar p = 0.18 |

Neither result is significant and they point in opposite directions. Register transfer is a null
with a tight interval, which is unsurprising: register is largely lexical and `mlp/down` already
covers all 64 layers, so the GDN correction has little to add there. Capability transfer leans
positive, as one would expect if the GDN output projection matters to sequence mixing rather than
to vocabulary, but nine discordant pairs cannot carry a claim.

So the table is complete because the registered contract says it is, and because the token-mixing
path should not be economized on in three quarters of the layers - not because a quality gain was
demonstrated. Do not cite these runs as evidence that a 7-site adapter is better; cite them as the
reason not to expect a large difference at `r=16` on a short schedule.

The register arm reused the `caveman_pirate` corpus and scorer from the training pipeline as a
convenient paired probe. It is **not** the persona measurement: it omits the two
baselines, the per-stratum headline, the competence and JSON gates, and the strength sweep, and it
runs at a rank and schedule that experiment specifies against. Nothing here should be read as a
result for it.

### 3.3 REVISIT: decision adapters use only these six modules

> Deliberate limitation, chosen 2026-09-29. Re-evaluate once served decision metrics exist.

The current System One decision adapters (§4.6) use the six modules `q_proj`, `k_proj`, `v_proj`,
`o_proj`, `down_proj` and `out_proj` plus the pointer head. The reference decision model, Kev-27B on
the same `Qwen/Qwen3.8-27B` base, adapts every linear layer: attention q/k/v/o, the GDN input
projections and `out_proj`, and MLP gate/up/down. The engine serves every one of those linears,
including the GDN control projections `in_proj_a` and `in_proj_b`, so a decision adapter may train
the full all-linear set (§3).

**Risk.** Decision accuracy and calibration may fall below the all-linear recipe. Part of any gap
also comes from NF4 QLoRA training and quantized serving, so the two causes have to be separated
before blaming the site set.

**Evidence, 2026-09-29.** `qwen3.8-27b-decision-1` was trained at rank 16 on the six modules plus the
head, for one epoch on the decision-v7 train split, with `T = 1.414`. It was served from the
groupwise-int artifact with BF16 KV on an RTX 4090, and an engine-agnostic System One probe scored the
clean knowable questions. The locked test partition was scored once, on the final build:

| | Questions | Accuracy | Brier | NLL | ECE |
|---|---:|---:|---:|---:|---:|
| served, development | 1,264 | 0.871 | 0.184 | 0.356 | 0.024 |
| served, locked test | 1,200 | 0.856 | 0.190 | 0.355 | 0.020 |
| trainer, NF4 base, development at `T` | 1,264 | 0.876 | 0.181 | 0.345 | 0.027 |
| Kev-27B, published, development / locked test | | 0.866 / 0.870 | | | |

Kev publishes no decision-v7 Brier. The accuracy standard error is about 0.01 on each split.
Development is 0.005 above Kev-27B and the locked test 0.014 below it, 1.4 standard errors. Neither
split shows a significant gap to the all-linear recipe, though the test point estimate is lower.
Kev-27B also trained on `round6/b1v2` (decision-v7 plus date, unknowable, long-state and soft-target
records), a superset of the data here. On the test, `score` questions are the weakest type (0.596,
against 0.913 for `choice` and 0.929 for `noul`), as they are on development.

The served-to-trainer difference comes from the training base, not from the engine or the site set.
Over the 280 gate questions, the PyTorch row-form reference on the `.ninfer` base differs from the
trainer's NF4 rows by max |Δp| 0.166 (mean 0.020, 5 argmax flips). The served engine differs from
that reference by 0.029 (mean 0.0025, no flips). The KV codec does not move these metrics
measurably ([serving fidelity](../serving.md#system-one-fidelity)).

The current adapter, [qwen3.8-27b-decision-2](../../model-cards/qwen3.8-27b-decision-2/README.md),
continued training the same LoRA sites and pointer head for one epoch on 26,539 records. On
2026-11-23, hard-v1 and devtools-v1 development accuracy rose by 11.4 percentage points over
decision-1 on an RTX 4090 with BF16 KV. Decision-v7 locked-test accuracy reached 0.870. The
short-state Brier increase had an upper bound of 0.024 against a limit of 0.020. Both adapters
answered 25.5% of unknowable records at 0.9 confidence or higher, above the 5% limit.

**Evidence still to collect.** Optionally, a PyTorch-only control trained with all-linear targets on
the same data and recipe and evaluated in the trainer. It would isolate the site effect. Kev-27B's
better-known 0.896 / 0.160 figures are the out-of-domain transfer-v4 locked test, not decision-v7.

**What revisiting would take.** Training the remaining six modules needs only a training-side
target-profile change. At rank 16 per slot, the GDN inputs cost about 41 MB more, gate/up about
92 MB (369 MB at rank 64) and the GDN control projections about 16 MB, plus the adapted
`linear_swiglu` and `gdn_norm_gating_proj` time in §8.

### 3.4 The vocabulary sites

`output_head` corrects the logits of the output projection:

```
logits[n, t] = bf16(fp32(lm_head h)[n, t] + B_head[n, :] (A_head h[:, t]))
```

`token_embedding` corrects every gathered row:

```
x[:, t] = bf16(decode(embed_tokens)[ids[t], :] + B_embed A_embed[:, ids[t]])
```

That is PEFT's embedding LoRA: `lora_embedding_A [r, vocab]` is the `A [r, K]` of the linear form
applied to a one-hot input, and `lora_embedding_B [hidden, r]` its `B`. The converter stores both in
PEFT orientation with no transpose.

The 27B checkpoint does not tie its embeddings (`tie_word_embeddings = false`), and the artifact
binds `text/token_embedding` and `text/output_head` as separate W8 tables. So the two sites are
independent, and an adapter may train either alone.

Every head call takes the correction: the prefill's last token, `schedule::sample_from_hidden`
after a zero-suffix reuse, ordinary decode, target verify, and the MTP proposals. Every embedding
call takes it too: prefill chunks, decision and embedding state and branch passes, decode, verify,
the MTP stem and the pre-embedded MTP prompt of a multimodal prefill. Decision and embedding
requests never run the head, but their states read the corrected embedding.

The MTP draft reuses the target's embedding and output head. With `--lm-head-draft` its proposal
head is `text/draft_head`, the Q4 rows of `lm_head` listed by `text/draft_head_token_ids`. Its LoRA
form reads B row `draft_head_token_ids[n]` for output row n, so the draft scores each shortlisted
token with the same adapted head the target uses. The MTP decoder layer itself carries no adapter
(§6.7). The single-sequence MTP bridge binds the request's adapter the way a prefill chunk does, and
the batched MTP round binds one per-lane selector for its verify and draft calls. The DFlash
drafter reads the base embedding and output head and has no LoRA form, so the Engine refuses
`--spec dflash` with a LoRA directory at startup, and the CLI and the server report its error.

A Vision placeholder column first gathers its placeholder token's corrected row and then
`ops::scatter` overwrites the whole column with the Vision embedding. HF computes
`inputs_embeds = embed_tokens(ids)`, with PEFT adding its delta inside that call, and then
`masked_scatter`, so the placeholder columns end as exactly the Vision embedding in both.

## 4. Adapter artifact contract

### 4.1 Container

Reuse the `.ninfer` v2 container **unchanged**. No new `NumericFormat`, no new `StorageLayout`, no
new `ResourceEncoding`: every object is `BF16` / `contiguous-le-v1`, rank 2, 256-byte aligned. The
existing reader, binder, materializer, and `typed_binding.cpp:65-81` handle it as-is.

```json
{"identity": {"model_id": "qwen3.8-27b", "weights_id": "lora-bf16"}, "objects": [...]}
```

The adapter carries **no frontend resources** — the tokenizer, chat template, and preprocessor
configs belong to the base artifact. This is why the SHA-256 pin table
(`tools/convert/qwen3_8_27b/convert.py:34-53`, enforced at `:107-116`) is irrelevant here: an
adapter never carries those six files, so a trainer's re-serialization of `tokenizer.json` cannot
break adapter conversion.

`model_id` is the **base** model id, not the served name. It is the load-time compatibility check.
The served name comes from the artifact's **filename** within `--lora-dir` — its stem with a
trailing `.lora` removed, so `math7.lora.ninfer` serves as `math7`. Naming is deployment
configuration, not artifact identity: renaming the file renames the served model and changes
nothing else, because everything that must survive a rename — continuation scoping and snapshot
identity — keys on the artifact's SHA-256 instead (§6.6).

### 4.2 Object names

```
text/layers/{l}/attention/query_gate/lora_a     [r,5120]     l in full-attention layers
text/layers/{l}/attention/query/lora_b          [6144,r]
text/layers/{l}/attention/gate/lora_b           [6144,r]
text/layers/{l}/attention/key/lora_a            [r,5120]
text/layers/{l}/attention/key/lora_b            [1024,r]
text/layers/{l}/attention/value/lora_a          [r,5120]
text/layers/{l}/attention/value/lora_b          [1024,r]
text/layers/{l}/attention/output/lora_a         [r,6144]
text/layers/{l}/attention/output/lora_b         [5120,r]
text/layers/{l}/gdn/output/lora_a               [r,6144]     l in GDN layers
text/layers/{l}/gdn/output/lora_b               [5120,r]
text/layers/{l}/mlp/down/lora_a                 [r,17408]    all 64 layers
text/layers/{l}/mlp/down/lora_b                 [5120,r]
text/layers/{l}/gdn/query_key_value/lora_a      [r,5120]     l in GDN layers
text/layers/{l}/gdn/query_key_value/lora_b      [10240,r]
text/layers/{l}/gdn/z/lora_a                    [r,5120]
text/layers/{l}/gdn/z/lora_b                    [6144,r]
text/layers/{l}/mlp/gate/lora_a                 [r,5120]     all 64 layers
text/layers/{l}/mlp/gate/lora_b                 [17408,r]
text/layers/{l}/mlp/up/lora_a                   [r,5120]
text/layers/{l}/mlp/up/lora_b                   [17408,r]
text/layers/{l}/gdn/a/lora_a                    [r,5120]     l in GDN layers
text/layers/{l}/gdn/a/lora_b                    [48,r]
text/layers/{l}/gdn/b/lora_a                    [r,5120]
text/layers/{l}/gdn/b/lora_b                    [48,r]
text/output_head/lora_a                         [r,5120]     model level, once
text/output_head/lora_b                         [248320,r]
text/token_embedding/lora_a                     [r,248320]   model level, once
text/token_embedding/lora_b                     [5120,r]
```

A site absent from the adapter is absent from the artifact; the binder plans a null site and the Op
skips it. A partially-targeted adapter is valid.

### 4.3 Scale folding

`scale = lora_alpha / r`, or `lora_alpha / sqrt(r)` when `use_rslora` is true, with `r` the
trained rank. It is folded into `B` at conversion time. There is **no runtime scale parameter**:
the engine never sees `alpha` or `r` semantics, only bank geometry.

A trained rank from 1 to 64 is stored at the next registered rank (8, 16, 32 or 64): `A` gains
zero rows and `B` zero columns, which leaves `B @ A` exactly unchanged. The scale still uses the
trained rank.

### 4.4 `q_proj` de-interleave

HF `q_proj.weight` is `[12288,5120]` viewed as `[24 heads, 512, 5120]`, rows `0:256` query and
`256:512` gate per head (`tools/convert/qwen_vl/attention.py:8-25`). PEFT's `lora_B` for
`q_proj` is `[12288,r]`. Because `delta = B @ A`, row-slicing `B` row-slices `delta`, so the split
is exact:

```
B_hf.reshape(24, 512, r)
  [:, 0:256, :].reshape(6144, r)   -> attention/query/lora_b
  [:, 256:512, :].reshape(6144, r) -> attention/gate/lora_b
```

`lora_A` is emitted once as `attention/query_gate/lora_a` and bound by both sites.

### 4.5 Converter — `tools/convert/qwen3_8_27b/convert_lora.py`

```
python3 -m tools.convert.qwen3_8_27b.convert_lora --adapter <peft_dir> --out <x.lora.ninfer>
```

Requires no base checkpoint. Validates `peft_type == "LORA"` and, when the config names one, that
`base_model_name_or_path` names Qwen3.8-27B. Rejects, each with its reason: DoRA (`use_dora` or
stored magnitude vectors), QALoRA, LoRA bias terms, `bias != "none"`, `modules_to_save`, trainable
token indices, per-module `rank_pattern`/`alpha_pattern`, layer subsets, a rank above 64, any
vision-tower or MTP tensor, a module outside the text decoder layers other than `lm_head` and
`embed_tokens`, every module §3 does not serve, and a factor holding an Inf or NaN after the scale
fold and BF16 cast. A site must cover every layer of its group. The `modules_to_save` and
`trainable_token_indices` refusals name the remedy: list `lm_head` or `embed_tokens` in
`target_modules` so the module trains as LoRA.

The site set comes from the `lora_A`/`lora_B` pairs stored in the weights file, matched by dotted
module path against the pinned text-layer inventory. `target_modules` may be a list of leaf or
dotted names, a regex string or `"all-linear"`. The converter cross-checks a list against the
stored pairs and records the other forms without checking them. No form decides the site set.
Keys may carry the VLM wrapper prefix or the shorter one `text_only=True` produces:

```
base_model.model.model.language_model.layers.{l}.self_attn.q_proj.lora_A.weight
base_model.model.model.layers.{l}.self_attn.q_proj.lora_A.weight
```

PEFT convention: `lora_A.weight` is `[r, in_features]`, `lora_B.weight` is `[out_features, r]`.
The vocabulary modules sit outside the layer stack. `lm_head` stores
`base_model.model.lm_head.lora_{A,B}.weight`; `embed_tokens` stores
`...embed_tokens.lora_embedding_A` `[r, 248320]` and `lora_embedding_B` `[5120, r]`, with no
`.weight` suffix. When either module is targeted, PEFT's `save_embedding_layers="auto"` also saves
the frozen `<module>.base_layer.weight`. The converter checks that its shape is `[248320, 5120]`,
which refuses a resized vocabulary, and skips it.
Writes a `<out>.conversion.json` report mirroring `tools/convert/common/conversion.py:201-257`.

### 4.6 Decision adapters

An adapter has one of three kinds under the same `qwen3.8-27b/lora-bf16` identity; §4.7 covers
the third, embedding adapters. A **generative**
adapter carries only the factors above and serves chat. A **decision** adapter additionally carries
the System One pointer head and serves OpenAI Decisions at `/v1/decisions` and TypeSafe
decisions under `/typesafe`; each kind is rejected on the other's route. The kind is the presence
of the head: all five objects below are present together or
not at all, and the binder rejects a partial set.

OpenAI decisions accept image-bearing states when Vision is enabled at startup, using the existing
Vision tower, decoder LoRA sites and pointer head. TypeSafe remains text-rendered. No extra adapter
tensors or sites are implied by image execution, and the existing text-trained adapters' image-task
accuracy and confidence calibration require separate evaluation. The image-detail and capacity
contract is owned by [serving](../serving.md#decisions-image-input).

```
decision/head/query/weight    BF16 [256,5120]
decision/head/query/bias      BF16 [256]
decision/head/key/weight      BF16 [256,5120]
decision/head/key/bias        BF16 [256]
decision/metadata             raw-bytes-v1 UTF-8 JSON
```

The head is kev's `PointerHead`, read from the final-RMSNorm hidden state `h` at each option's
closing `<|box_end|>` and at the question's decide `<|fim_suffix|>`:

```
q = Wq h_decide + bq,   k_i = Wk h_option_i + bk,   p = softmax_i((k_i . q) / (16 T))
```

`decision/metadata` holds exactly these keys, each validated at conversion and again at discovery:

| Key | Value |
|---|---|
| `format`, `format_version` | `ninfer-decision-head`, `1` |
| `pointer_dim`, `hidden_size` | `256`, `5120` |
| `logit_scale` | `0.0625` (the `1/16` above) |
| `temperature` | calibrated `T > 0`, exactly representable in FP32 |
| `readout` | `final_norm` |
| `escape` | `kev-v1`: `<\|name\|>` in rendered text becomes `<¦name¦>` before tokenization |
| `delimiters` | role → token: `state` `<\|fim_prefix\|>`, `question` `<\|fim_middle\|>`, `option_open` `<\|box_start\|>`, `option_close` `<\|box_end\|>`, `decide` `<\|fim_suffix\|>` |
| `description`, `release_date` | served on `GET /typesafe/v1/models`; `release_date` is `YYYY-MM-DD` |
| `base_model` | the trainer's base checkpoint, recorded for provenance |

The engine resolves the delimiter names through the base tokenizer at load and rejects an adapter
whose recorded delimiters differ from the registered set. Temperature, description, and release date
are host-side pool metadata; the head Op receives `1/(16 T)` as a scalar.

Conversion takes the trainer's hand-off file by its canonical name, never by glob:

```
python3 -m tools.convert.qwen3_8_27b.convert_lora --adapter <peft_dir> \
  --decision-head <peft_dir>/decision_head.safetensors \
  --description "..." --release-date YYYY-MM-DD --out <name>.lora.ninfer
```

`decision_head.safetensors` holds FP32 `query.weight` `[256,5120]`, `query.bias`, `key.weight`, and
`key.bias`, with safetensors metadata `format=systemone-pointer-head`, `format_version=1`,
`pointer_dim`, `hidden_size`, `logit_scale`, `temperature`, `readout`, `escape`, `delimiters`
(JSON), and `base_model`. The converter rounds the head to BF16, validates shapes, the delimiter set,
and the scale, and records `kind` and the decision metadata in the conversion report.

**Slab.** When the pool holds any decision adapter, every slot gains a head region after its sites:
2 × (256 × 5120 + 256) × 2 B = 5.0 MiB per slot. A generative occupant stages zeros there, and no
decision reads a generative slot because decisions select only decision adapters. A pool without a
decision adapter has no head region, so chat-only deployments pay nothing.

**Identity.** The adapter's content fingerprint is the complete-artifact SHA-256, so it covers the
head and its metadata: a head-only retrain or a recalibrated temperature is a different adapter scope
and never reuses the previous adapter's cached states.

### 4.7 Embedding adapters

An **embedding** adapter is the third kind under the same identity. It carries the factors plus a
linear embedding head and serves only `/v1/embeddings`; generation and decisions reject it, and
embeddings reject every other kind. The kind is the presence of all three objects below. Discovery
rejects an artifact that carries both a decision head and an embedding head.

```
embedding/head/weight         BF16 [D,5120]
embedding/head/bias           BF16 [D]
embedding/metadata            raw-bytes-v1 UTF-8 JSON
```

The head reads the final-RMSNorm hidden state `h` at the item's pooling token `<|endoftext|>`:
`v = W h + b` in FP32, truncated to the requested width `d` and L2-normalized. `D` lies in
`[1, 5120]`.

`embedding/metadata` holds exactly these keys. The converter validates them and discovery
validates them again:

| Key | Value |
|---|---|
| `format`, `format_version` | `ninfer-embedding-head`, `1` |
| `embedding_dim`, `hidden_size` | `D`, `5120` |
| `matryoshka_dims` | 1 to 16 strictly ascending widths ending at `D`; a request's `dimensions` lies in [first, `D`] |
| `readout`, `pooling_token`, `escape` | `final_norm`, `<\|endoftext\|>`, `kev-v1` |
| `default_instruction` | the instruction an embedding request that names none is laid out under |
| `max_item_tokens` | the longest item branch, in tokens, the adapter accepts (at least 2) |
| `description`, `release_date`, `base_model` | as for decision adapters |

```
python3 -m tools.convert.qwen3_8_27b.convert_lora --adapter <peft_dir> \
  --embedding-head <peft_dir>/embedding_head.safetensors --out <name>.lora.ninfer
```

`embedding_head.safetensors` holds FP32 or BF16 `weight` `[D,5120]` and `bias` `[D]` with
safetensors metadata `format=embedding-head`, `format_version=1` and the members above as strings
(`matryoshka_dims` as JSON). `tools/convert/common/embedding_head.py` validates the file for both
packages and rounds the head to BF16.

**Slab.** When the pool holds any embedding adapter, every slot gains an embedding-head region of
the pool's largest `D`: (D × 5120 + D) × 2 B, 40 MiB at D = 4096. An adapter of smaller `D` fills
the leading rows and stages zeros in the rest; any other occupant stages zeros. A pool without an
embedding adapter has no region.

**Request layout.** An embedding is a prefill-only request on the decision route. Its state is the
chat template's system turn holding the escaped instruction,
`<|im_start|>system\n` … `<|im_end|>\n`, which an empty instruction omits, then the user-turn opener `<|im_start|>user\n`. Each item is a
branch that continues the state alone: its escaped text and image placeholders in input order, then
`<|im_end|>` and the pooling token `<|endoftext|>`. Text and image items pack together into
segmented branch passes (`src/runtime/branch_pack`) of at most 512 readouts each, and Vision
encodes each distinct image once per request. An item longer than a pass runs alone in chunks, as
a long decision branch does. Every unit runs in `TextPhase::Embedding`, which admits the INT8
activation routes of prefill (the A8 profile); decision question passes stay A16.
`ops::pointer_head_project` applies the head to the gathered pooling columns into FP32 `[D, n]`,
and the host truncates and normalizes each vector in FP64. Embeddings use no prefix reuse or
continuation cache, and the lane retains nothing after the request.
`src/runtime/embedding` owns the limits: 8,192 state tokens, 32,768 tokens per item (lowered by
`max_item_tokens`), and 262,144 tokens for the state plus every item.
[Serving](../serving.md#openai-embeddings) owns the wire contract.

**Qualification.** `tools/reference/qwen3_8_27b/embedding.py` prefills each item from a snapshot
of the state and evaluates the head in FP64 from the same BF16 tensors the engine holds. On a
synthetic adapter the engine's vectors sit at cosine 0.994 to 0.998 from it, and
`tests/targets/qwen3_8_27b/test_engine_embedding_real.cpp` holds packed, alone, long-item and
merged executions of one item to cosine 0.99 of each other.

## 5. Op contract — `ops::lora_delta_add`

The [Op contract](../../include/ninfer/ops/lora.h) defines both overloads. A call updates one
BF16 destination `[N_s,T]` per site, in place. A group has one to six sites, one stored bank rank
(8, 16, 32 or 64) and one evaluated leading rank, a registered rank no larger than the stored one.
Each site reads either the shared BF16 input or its own `[K_s,T]` input.
Sites may share an input or an A plane. The Op computes each site's projection separately.

On the groupwise-int profile no Qwen3.8-27B projection calls this Op. Each projection Op has a LoRA
form that adds the correction inside its own epilogue and reuses this Op's shrink (§5.1). The NVFP4
profile still corrects its attention, attention-output, GDN-output and down sites with
`lora_delta_add` after the projection, because its projections have no LoRA form, and Inkling 2
Mini uses it for its attention sites.

For token `t`, the slot is `adapter_index[t / (T / selector_count)]`. The I32 selector count
must divide `T`. One selector covers a prefill, `T` selectors route individual columns, and
one selector per sequence covers consecutive columns in a verify tile. A negative selector
leaves the destination unchanged. For all other selectors the Op computes:

```
destination_s[:, t] += B_s[slot][:, :r] @ (A_s[slot][:r, :] @ input_s[:, t])
```

A and B are row-major BF16 planes with separate byte strides between slots, holding the stored
rank. A missing plane makes the site inactive. Lower-rank adapters have zero trailing rows in A
and zero trailing columns in B, so evaluating the bank rank and evaluating an adapter's own rank
give the same delta. The family evaluates an eager call routed to one slot (prefill chunks,
decision and embedding passes) at its occupant's rank and skips the sites it did not train; a
captured decode or verify graph evaluates the bank profile at the bank rank, because its selectors
are device-resident and it replays across occupants. The shrink kernel writes FP32 products to
caller-owned workspace. The expand kernel adds each correction to its destination and rounds to
BF16. An element whose correction is exactly zero keeps its bits, negative zero included, so for
finite activations evaluating a site against zero factors is bit-identical to skipping it. An
infinite or NaN activation turns the zero product into NaN on the union path. The test checks the
full expression against an independent FP64 oracle on the represented inputs.

A column's shrink values do not depend on the call width, because prefix reuse and continuation
restore evaluate a token at a different column of a different call. Both shrink kernels
(`src/ops/kernel/lora_delta.cuh`) therefore evaluate one reduction tree. Each dot product is split
across 256 K lanes. Lane `L` accumulates columns `8L + 2048i + j` with `fmaf` from +0, `j` ascending
within ascending `i`. The lanes of each group of 32 are added pairwise at lane offsets 16, 8, 4, 2
and 1, and the eight group sums at offsets 4, 2 and 1. Floating-point addition is commutative, so
any kernel that adds the same pairs at the same levels gives the same bits.

- `lora_shrink` gives each column and rank row its own CTA of 256 threads. The launcher picks it
  when `T * r * sum(K)` is at most `1024 * 5120`, which includes single-sequence decode and verify,
  and for planes that are not 16-byte aligned.
- `lora_shrink_block` gives each warp a tile of 4 columns by 8 rank rows. A lane holds the tile's 32
  accumulators for one K lane, so each A slice it loads serves four columns and each activation
  slice serves eight rank rows. A transposed shuffle fold adds the 32 lanes in the tree's order with
  31 shuffles per tile. Columns of one tile that select different adapters take one pass per
  adapter. Up to 8,192 outputs (`T * r * active sites`) each warp takes one of the eight K-lane
  groups. Up to 16,384 and 32,768 outputs each warp takes two and four groups, and above that all
  eight in a CTA of 16 warps, so the CTA's warps share more A and activation rows through L1. Every
  configuration fits in at most 128 registers per thread with no spill.

`tests/ops/test_lora_delta_add.cpp` replays grouped calls that select every blocked configuration,
with selectors that mix adapters and skips inside a tile, as singleton calls through `lora_shrink`,
and compares every output bit. It also calls `lora_shrink_launch`, the FP32 shrink
`ops::linear_swiglu` uses, at each blocked configuration with partial four-column tiles and a
leading rank below the stored rank. It compares every FP32 word with one-column calls and checks
that skipped columns and inactive sites keep a sentinel.

### 5.1 LoRA forms of the projection Ops

Five projection Ops have an overload that takes `{group, adapter_index}` and adds the correction to
their own FP32 sums. `linear` and `embedding` have one for the two vocabulary sites, described after
them. Four of them have the form only for the groupwise-int Q4/Q5 weights. The fifth,
`gdn_norm_gating_proj`, is BF16 in both profiles and has the form only at the 27B geometry; only
the groupwise-int site table registers its sites. The group carries the Op's registered sites in a
fixed order, and any of them may be inactive:

| Op | Sites, in group order | Rows | Shrink slots |
|---|---|---|---|
| `ops::linear_swiglu` (Q4) | gate, up | 17408 each | gate 0, up 1 |
| `ops::linear_add` (Q5) | the one residual site | 5120, over K = 6144 or 17408 | 0 |
| `ops::attn_input_proj` (Q4 query/key, Q5 gate/value) | query, gate, key, value | 6144, 6144, 1024, 1024 | query and gate share slot 0, key 1, value 2 |
| `ops::gdn_input_proj` (Q4 query/key, Q5 value/z) | qkv, z | 10240, 6144 | qkv 0, z 1 |
| `ops::gdn_norm_gating_proj` (BF16, 27B) | a, b | 48 each | a 0, b 1 |

Query and gate are two row selections of one `q_proj` factor pair, so they read one A plane and
share one shrink. The qkv site spans both parents. Its query and key rows come from the Q4
parent, and its value rows, from site row 4096 on, come from the Q5 parent.

Each corrected call first runs the shrink of §5 into an FP32 `[T][slots][r]` workspace plane, one
row per active slot, with the same reduction tree, so a column's shrink does not depend on the
call width. The route's epilogue then evaluates `B[slot][rows, :r] @ shrink` for its output tile
and adds it to the FP32 projection before any BF16 rounding. In `linear_swiglu` the correction
lands before `silu(g) * u`, and in `linear_add` before the residual add, which then rounds once.
For the four Q4/Q5 Ops, the GEMV routes use FP32 dot products. Their tensor-core routes split each
FP32 shrink value into a BF16 high and low part and run two BF16 MMAs. The MMA GEMM and INT8
routes seed their accumulators with the correction before the K loop, and the small-T routes add
it after the phase fold. The control (a/b) routes of `gdn_norm_gating_proj` do neither. They
normalize first. Then every route, the MMA routes included, adds one scalar FP32 dot of the stored
BF16 `B` row with the shrink after the full base accumulation and after the split-K fold where
there is one. Every route of each Op has the epilogue. A route that slices a long call into token
blocks passes the block's token offset, so a slice reads its own selectors and shrink rows. The
correction always reads the BF16 `x`. Under `AllowA8`, only the base projection sees the
quantized activation. The shared device code is `src/ops/common/lora_expand.{h,cuh,cpp}`. Each
Op's `<op>_lora_workspace_capacity_bytes` adds the shrink plane to the route's own capacity.

The uncorrected `linear_add` R64C128 route (A16, T above 256 or 320) transposes its tile through
shared memory as BF16 to read and write the residual in 16-byte column runs. Its residual add
therefore rounds twice, once for the projection and once for the sum. That is the base route's
existing profile, but a correction would make it worse. When the residual cancels most of the
corrected projection, the first rounding erases the low bits the correction contributed. The
LoRA instantiation stages FP32 instead. Its 32 KiB tile fits in the existing two-stage
activation buffer, so shared memory, registers (158 and 150) and occupancy are unchanged and
nothing spills. A corrected token keeps its projection in FP32 through the residual add, which
rounds once. An uncorrected token's projection is rounded to BF16 first, which reproduces the
base route bit for bit. Measured on RTX 4090 at rank 16 (minimum of 300 interleaved runs, cold
L2), the LoRA call went from 576.5 to 577.5 µs at K = 6144 and stayed at 1573.9 µs at K = 17408
for T = 1024. At T = 384 it went from 227.3 to 227.6 µs and from 605.2 to 606.2 µs. Every change
is below 0.2%. `test_q5_lora.cpp` sets the residual to minus the BF16-rounded corrected output, so
the exact result is the rounding residue. The double-rounding epilogue fails the A16 criterion
there and returns 0 where the residue is nonzero. The FP32 epilogue passes it at relative L2
0.0017, 0.46 of the limit. The GEMV, small-T and INT8 routes already add the residual in FP32
and round once.

A negative selector, an inactive site and an exactly zero correction leave the uncorrected sum's
bits unchanged. The seeding routes map a zero correction to +0, the adding routes skip it, and a
call whose group has no active site runs the uncorrected kernel. The one exception is a corrected
token on the `linear_add` R64C128 route. Its single rounding can differ from the uncorrected
route's double rounding by one BF16 ulp even when the correction is zero. The contract requires
finite factors (§3.1).

Each Op is checked against an FP64 oracle that exact-decodes the packed parents and the BF16
factors and evaluates the corrected projection from the represented BF16 `x`, under the
uncorrected Op's A16 or A8 criterion. `tests/ops/linear_swiglu/test_q4_lora.cpp` covers
`silu(g + dg) * (u + du)` over a rank-64 bank at T = 1, 2, 7, 33, 64, 65, 129 and 4100 under A16
and T = 1, 2, 33, 129, 300, 513 and 4100 under A8, with mixed per-column selectors at call ranks
64 and 32, ranks below the stored rank, gate-only and up-only groups, all-negative selectors, and
the exact workspace peak. It also runs the controlled cancellation of §3.1 on each route against
that route's own error model. `tests/ops/linear_add/test_q5_lora.cpp`,
`tests/ops/test_attn_input_proj_lora.cpp` and `tests/ops/test_gdn_input_proj_lora.cpp` share one
harness (`tests/ops/lora/projection_lora_test_common.{h,cpp}`) over a rank-64 bank. At the real
27B shapes each test reaches every route of its Op, up to T = 4100 under A8 and, for the two input
projections, T = 4300 under A16. The wide A16 routes run in both their full-tile and tail-tile
forms: `linear_add` R64C128 at T = 384 and at T = 300 or 1100, and the grouped input-projection
GEMMs at T = 4224 and 4300. At each T the harness runs:

- mixed selectors with negative columns at call rank 64, and at rank 32 below the stored 64;
- runs of one adapter at rank 16, and each site alone at rank 8;
- all-negative selectors and a call with no LoRA group, both bitwise equal to the uncorrected Op;
- the exact workspace peak against the capacity query.

`linear_add` also runs the cancellation case described above on its GEMV, small-T and R64C128
routes. T = 4100 crosses the 4096-token INT8 activation staging tile. The grouped input-projection
GEMMs own T above 4096 because the small-T route owns everything up to it. T = 4300 is still one
launch, since `for_each_token_slice` splits a call only past 65,535 column blocks. Every test also
checks that the uncorrected formula fails the criterion, so a dropped correction cannot pass.
Disabling the epilogue's delta add and MMAs in `lora_expand.cuh` fails all four tests at every T.

The snapshot and record LoRA forms of `gdn_input_proj` are held to the uncorrected A16 snapshot
criterion (`tests/ops/test_gdn_input_proj_conv_snapshot.cpp`,
`test_gdn_input_proj_conv_record.cpp`). The correction joins the FP32 accumulators before the one
rounding of the projected plane, so no wider LoRA allowance is needed. The worst LoRA case reaches
0.90 of the relative-L2 limit and 0.88 of the gross limit. The uncorrected A16 cases reach 0.99.
With the delta disabled, every LoRA case of both tests fails.

**`gdn_norm_gating_proj`.** The Op RMS-normalizes the residual into the stored BF16 `h` and runs
the `[48,5120]` `a` and `b` projections into `g` and `beta` without storing `a` or `b`. Its LoRA
form (`include/ninfer/ops/gdn_gating_proj.h`) runs the norm, then the shrink of §5 on the stored
`h` into an FP32 `[T][2][r]` plane, then the uncorrected control route with a correction functor.
Each route adds `B[slot][head, :r] @ shrink` as an FP32 dot of the stored BF16 `B` row to its FP32
`a` and `b`, after the split-K fold where there is one, before `softplus` and `sigmoid`. With 48
rows per site and 96 output values per column, the expansion is a few hundred FP32 FMAs per column
and needs no tensor-core path. The 27B route catalog is:

| T | Route | Where the correction enters |
|---|---|---|
| 1 | paired-row GEMV | after the warp reduction |
| 2 to 8 | small-T split-10 partial and reduce | in the reduce kernel, after the fold |
| 9 to 1280 | cooperative MMA split-8 | after the cooperative fold |
| 1281 to 2688 | cooperative MMA split-2 | after the cooperative fold |
| 2689 and up | unsplit MMA | at the store, after the K loop |

The 27B norm route is the composed one at every T. Only the 35B fuses the norm into its control
projection, at T ≤ 16. The LoRA dispatch therefore resolves the control route directly and never
meets the fused norm route. The split-4 schedule has no correction, and no 27B column count
resolves it. A `static_assert` in `bf16_gdn_gating_proj_plan.cpp` requires every route of the 27B
catalog to carry the correction, so a retuned catalog cannot reach a route without one. At run
time, a correction that reaches a split-4 or 35B launcher throws `std::logic_error` instead of being
dropped. The 35B geometry has no LoRA form and its capacity query rejects one, because the 35B
package serves no adapters. Prefill, decision and embedding passes, decode, verify and captured
graphs all call the same Op, so every phase and T reaches one of these five routes.

The control group keeps its own shrink instead of sharing the qkv/z plane. Both read the same `h`,
but `gdn_mix` runs `gdn_norm_control_projection` before `gdn_input_projection`, and the control
Op is the one that produces `h`. Sharing would mean either computing the qkv/z shrink inside the
control Op and keeping it live across a second Op through the workspace, or running the control
correction after the input projection as a separate pass. The first couples two Ops' workspaces and
contracts for a `2 × r × T` FP32 saving. The second needs `a` and `b` stored before their
activations, which the routes avoid. The separate shrink reads `h` once more, `2 × r × 5120`
multiply-adds per column, which the costs below include.

A column whose selector is negative, an inactive site, a call with no active site and an element
whose computed correction is exactly zero keep the uncorrected bits. Every route uses the shared
`lora_expand_add`, which returns before the dot for the first two and adds nothing for the last,
and a group with no active site never reaches the LoRA dispatch. `h` is the uncorrected form's `h`
bit for bit. Every uncorrected instantiation keeps the register count it had without the LoRA form
and spills nothing (33 kernels). The LoRA instantiations use 42 to 92 registers with no spill or
stack frame.

`tests/ops/test_gdn_gating_proj_lora.cpp` evaluates `g` and `beta` from the represented BF16
residual, norm weight, projection weights and factors in FP64, at T = 1, 2, 5, 8, 9, 64, 128, 1280,
1281, 2688, 2689, 2816 and 3000. That reaches every route and both edges of each band, and each MMA
route in both its full 128-token tile (128, 1280, 2688, 2816) and its predicated last tile (9, 64,
1281, 2689, 3000). At each T it runs mixed selectors with negative columns at call rank 64 and at
rank 32 below the stored 64, runs of one adapter at rank 16, `a` alone and `b` alone at rank 8,
all-negative selectors and a call with no group. It checks `h` against the uncorrected Op bit for
bit, every uncorrected column bit for bit, the exact workspace peak against the capacity query, and
the interval capacity. At T = 1, 4 and 64 it also captures the corrected Op in a CUDA Graph once,
rewrites the device selectors between replays (the capture-time adapter, mixed adapters with -1
columns, the other adapter, all -1), and checks each replay the same way. There are two criteria.
Against the ideal normalization (relative L2 1.0e-3), the BF16 rounding of `h` that the
contract reads sets the error, 4.4e-4 to 7.6e-4 measured, as it does for the uncorrected Op.
Against the same formula read from the stored `h` (relative L2 5.0e-6), only the FP32 projection,
shrink and expansion remain. The unsplit route's sequential accumulation is the widest at about
2.2e-6. Every corrected output must also fail the ideal criterion against the uncorrected formula.
With the correction functor's two `lora_expand_add` calls replaced by no-ops, every corrected case
at every T fails.

Measured on RTX 4090 at rank 16 with both sites active and every column selecting one adapter,
each figure the minimum of 300 interleaved single launches with a 128 MiB L2 flush before each:

| T | Uncorrected | LoRA form | Added |
|---|---:|---:|---:|
| 1 | 10.2 µs | 14.3 µs | 4.1 µs |
| 64 | 16.4 µs | 24.6 µs | 8.2 µs |
| 1024 | 44.0 µs | 64.5 µs | 20.5 µs |
| 2688 | 100.4 µs | 159.7 µs | 59.4 µs |

The added time includes the separate shrink launch and its second read of `h`. Across 48 layers it
is about 0.20 ms per decode step and 1.0 ms per 1024-token prefill chunk.

**`linear` on the two heads.** `ops::linear` has a LoRA form
(`include/ninfer/ops/linear.h`, `ops::LinearLora`) registered for two problems. The output head is
W8 `[248320,5120]` at every T. The MTP draft head is Q4 `[131072,5120]` at T = 1 to 8, with a
required I32 row map: output row n reads B row `b_rows[n]` of the vocabulary-wide `output_head`
site, and the runtime passes `draft_head_token_ids`. Each call runs the shrink of §5 into an FP32
`[T][1][r]` plane, then the base route Linear selects at the same T with a correction:

| Weight | T | Route | Where the correction enters |
|---|---|---|---|
| W8 head | 1 to 33 | small-T MMA | after the split-K fold, before the BF16 store, as a BF16 high/low MMA |
| W8 head | 34 to 48 | MMA r64×16 c48 | at the store, after the K loop, as a BF16 high/low MMA |
| W8 head | 49 to 64 | MMA r32 c64 | the same |
| W8 head | 65 and up | MMA r64 c128, sliced into token blocks | the same, each slice reading its own selectors and shrink rows |
| Q4 draft head | 1 | GEMV | one FP32 dot of the B row with the shrink, after the reduction |
| Q4 draft head | 2 to 8 | small-T MMA | one FP32 dot per element, after the fold |

The correction joins the FP32 logit before its one BF16 rounding, so the head keeps one rounding.
The routes are the base routes, so a token's logits depend on T exactly as the uncorrected head's
do. The logits are not state, and only the shrink has to be width invariant, which it is. A
column whose selector is -1 keeps the uncorrected value. On the MMA routes (T >= 34) a mixed warp
tile adds exact zero products to such a column, which can turn a negative zero into a positive zero
and changes no other bit.
`linear_lora_workspace_capacity_bytes` reports the shrink plane, and the family reserves it at every
head call in the workspace plan.

**`embedding`.** `ops::embedding` has a LoRA form (`include/ninfer/ops/embedding.h`,
`ops::EmbeddingLora`) for the W8 table at D = 5120 and any vocabulary. A CTA of 128 threads owns
1,024 rows of one token, 8 per thread, and stages the token's A column (at most 64 values) in
shared memory. Each thread adds the FP32 dot of its BF16 B row with that column to the decoded FP32
value and rounds once. There is no workspace and no shrink launch, and a token's bits depend only on
its id and its selector, never on the call width or its column. A negative selector, an inactive
site and an exactly zero correction keep the uncorrected bits. The W8 gathers load codes 8 bytes
at a time and this form stores 16 bytes of output per thread, so `ops::embedding` requires a
16-byte aligned code plane and output for a W8 table and refuses others before launch.

`tests/ops/linear/test_head_lora.cpp` runs the W8 head at T = 1, 2, 8, 33, 34, 48, 49, 64, 65 and
130, which reaches both edges of every route and a sliced tail, and the Q4 draft head at T = 1, 2,
3, 5 and 8 with the row map `(7n + 3) mod 248320`. It uses the harness of the other projection
tests: mixed selectors at rank 64, rank 32 below the stored 64, runs of one adapter at rank 16, rank
8, all-negative selectors and a call with no group, the exact workspace peak, and CUDA Graph replay
with rewritten selectors (the capture-time adapter, mixed adapters with -1 columns, all -1). The
corrected outputs meet the A16 criterion against the FP64 oracle, and the uncorrected formula fails
it. `tests/ops/test_embedding_lora.cpp` runs T = 1, 5, 48 and 300 at ranks 64, 32, 16 and 8,
all-negative selectors and no bank. It checks every token bit for bit against a one-token call with
the same id and selector, and replays a captured graph at T = 8 and 48 with rewritten selectors.
Its criterion is `1e-4` of the row RMS in absolute terms plus one BF16 ulp in relative terms
against the FP64 oracle. With the correction removed from `w8_lora.cuh`, `q4_draft_head_lora.cu`
and `embed_gather.cuh`, both tests fail at every T, and the all -1 replay still passes.

Measured on RTX 4090 while a training job held the GPU at full utilization, so the figures are
indicative. Each is the minimum of 300 interleaved single launches, every column selecting one
adapter:

| Call | T | Uncorrected | r=16 | r=64 | All selectors -1, r=64 |
|---|---:|---:|---:|---:|---:|
| W8 output head | 1 | 1421 µs | +13 µs (+0.9 %) | +40 µs (+2.8 %) | +3 µs |
| | 8 | 1446 µs | +12 µs (+0.8 %) | +39 µs (+2.7 %) | +3 µs |
| | 33 | 1700 µs | +88 µs (+5.2 %) | +190 µs (+11.1 %) | -18 µs |
| | 48 | 1731 µs | +19 µs (+1.1 %) | +88 µs (+5.1 %) | 0 µs |
| | 64 | 3150 µs | +12 µs (+0.4 %) | +54 µs (+1.7 %) | +6 µs |
| Q4 draft head | 1 | 381 µs | +9 µs (+2.4 %) | +29 µs (+7.5 %) | +3 µs |
| | 8 | 399 µs | +13 µs (+3.3 %) | +33 µs (+8.2 %) | +5 µs |
| `embedding` | 1 | 3.1 µs | +3.0 µs | +5.1 µs | 0 µs |
| | 48 | 4.1 µs | +3.1 µs | +13.3 µs | -1.0 µs |
| | 512 | 12.5 µs | +26.4 µs | +99.1 µs | -7.3 µs |

The head reads 1.3 GB of W8 weights per call, and the correction adds 0.4 to 1.1 % at rank 16 and
1.7 to 5.1 % at rank 64. The widest small-T tile, T = 33, pays the most, 5.2 % and 11.1 %. The
embedding gathers 5 KiB of W8 codes per token, while its correction reads the whole B plane per
token from L2, 160 KiB at rank 16 and 640 KiB at rank 64. That multiplies the time of a call that
takes a few microseconds, still under 0.1 % of a decode step or a prefill chunk (§8).

### 5.2 Precedent

`sparse_moe` is the closest existing analogue: "expert `e` directly selects its stored row spans;
no selected-weight gather or repack occurs" (`include/ninfer/ops/sparse_moe.h:53-54`). Adapter
banking is the same pattern with `adapter_index` in place of the router.

## 6. Engine integration

### 6.1 Why this is CUDA-Graph safe

Three existing mechanisms carry the whole design:

1. **Per-column routing already exists.** `lanes[B]` in `OrdinaryDecodeIngress`
   (`src/targets/qwen3_8/export/ninfer/targets/qwen3_8/round_state.h:31-38`) is a device-resident
   per-batch-row selector for GDN state. `adapters[B]` is byte-for-byte the same pattern.
2. **The H2D upload is inside the captured graph.** `decode_impl.h:20-22` copies the whole
   `OrdinaryDecodeIngress` from a fixed pinned host address every replay. Adding a field changes
   the struct, not the topology.
3. **Slot count is startup-fixed**, so bank base pointers and strides are kernel constants and the
   bank lives in the persistent arena, which is one `cudaMalloc` with deterministic offsets
   (`src/core/arena.cu:189-214`).

Capture fixes the bank address, slab stride, site geometry and rank. Staging an adapter between
rounds changes the weights at that address. Replay reads those weights and the slot selectors
uploaded for that round. Neither the graph nor the device slabs grow with the pool on disk.

**Maximal batched decode is preserved.** Mixed-adapter batches execute in one round; there is no
cohorting by adapter, so the §2.1 invariant in `concurrent-inference-architecture.md:60-63` is not
weakened.

Without `--lora-dir`, the graph contains no LoRA kernels. Otherwise, discovery sets the slot
count to the smaller of `--lora-slots` and the pool size. The sequence planner uses the pool's
highest rank for scratch and reserves decision keys and workspace only if it found a pointer head.

### 6.2 Family runtime — `src/targets/qwen3_8/`

| File:line | Change |
|---|---|
| `export/ninfer/targets/qwen3_8/round_state.h:31-38` | `+ std::array<std::int32_t, kMaximumConcurrency> adapters{};` in `OrdinaryDecodeIngress`; same in `MtpDecodeIngress` (`:46`); `DFlashDecodeIngress` has none, since DFlash refuses LoRA |
| `impl/state/round_state.cpp:81-110` | `+ adapters = ingress_tensor(offsetof(OrdinaryDecodeIngress, adapters), DType::I32);` |
| `impl/runtime/text_context.h:75-97` | `+ LoraSiteViews` on `FullLayerW`, `GdnLayerW`, `MlpW`; bind at `text_context_impl.h:262-318` |
| `impl/runtime/text_context_impl.h` | Applies the selected adapter at the group's projection sites. `embed_tokens` and `project_vocabulary` take the `token_embedding` and `output_head` corrections at every embedding and head call, the draft head through `draft_head_token_ids` (§3.4) |
| `impl/runtime/text_prefill_impl.h`, `mtp_impl.h` | `sample_from_hidden` and the single-sequence MTP bridge bind the request's adapter through `TextContext::bind_uniform_adapter`; the batched MTP round binds its per-lane selectors once, for the verify and every draft call |
| `impl/runtime/layouts_impl.h` | Sizes scratch for attention, GDN and post-mixer groups. The loaded model owns the bank in a separate device arena. KV capacity uses free memory after bank allocation. |
| `impl/runtime/layouts_impl.h` heads | With a bank resident, every head call reserves the shrink plane of Linear's LoRA form at its column count: the prefill's last token, ordinary decode, verify, and each proposal of the output or draft head. The MTP bridge reserves its uniform selector |
| `impl/runtime/layouts_impl.h` stages | Each projection scratch in `attention_stage`, `gdn_stage` (the control projection and the input projection) and `post_mixer_stage` reserves the larger of the plain leaf's capacity and its LoRA leaf's capacity at the sizing rank (`Variant::*_lora_workspace_capacity_bytes`), because a corrected call takes the LoRA leaf in place of the plain one. `WorkspaceLayoutBuilder` sizes them for every phase, so prefill, decision, embedding, decode, verify and captured graphs share one plan |
| `impl/runtime/program_impl.h:2640-2667` | fill `ordinary_host_ingress->adapters[row]` beside `lanes[row]`, translating the lane's pool index through `SlotResidency::slot_of`; the same translation at the MTP ingress, and `adapter_selection` (the slot with its pool entry) for `PrefillContext::adapter` |
| `impl/runtime/program_impl.h` residency policy | `ensure_adapter_resident` and `adapter_scope` over the shared `runtime::lora::SlotResidency` slot table (§6.8) |

No new graph profiles. `ordinary_graph_profiles` (`variant.cpp:108-146`) and `topology_class` are
untouched.

### 6.3 Package — `src/targets/qwen3_8_27b/`

Every corrected projection is a package leaf. The family builds the projection's group with
`TextContext::lora_group`, which applies the eager narrowing (§5), and calls the leaf's LoRA form
when the group has an active site. Otherwise it calls the plain leaf:

| Correction | Sites | Plain leaf | LoRA leaf |
|---|---|---|---|
| attention projection | query, gate, key, value | `attention_projection` | `attention_projection_lora` |
| attention output | output | `attention_output_projection` | `attention_output_projection_lora` |
| GDN control, every phase | a, b | `gdn_norm_control_projection` | `gdn_norm_control_projection_lora` |
| GDN input, prefill | qkv, z | `gdn_input_projection` | `gdn_input_projection_lora` |
| GDN input, verify and decode | qkv, z | `gdn_input_projection_snapshot` / `_record` | `gdn_input_projection_snapshot_lora` / `_record_lora` |
| GDN output | output | `gdn_output_projection` | `gdn_output_projection_lora` |
| MLP | gate, up; down | `post_mixer` | `post_mixer_lora` |

The two vocabulary sites are not leaves. The family already calls `ops::embedding` and
`ops::linear` on the endpoints directly, and it calls their LoRA forms the same way (§3.4).

On the groupwise-int profile each LoRA leaf calls the LoRA form of its Op (§5.1). The NVFP4
profile has no LoRA form, so its attention projection, attention output, GDN output and down leaves
run the plain projection and then `ops::lora_delta_add` over the active sites. That profile
registers no GDN input, gate/up or GDN control site, so it never reaches those LoRA leaves. Its
control-projection LoRA capacity query returns the plain leaf's capacity for the same reason. The
GDN control leaf runs before the GDN input leaf in `gdn_mix`, because it produces the normed `h`
that both read. In verify and decode the GDN input projection, its conv and the conv-state update
are one leaf call, and its LoRA form reaches the LoRA overloads of the snapshot and record Ops.

The MLP group must live inside the package leaf. The gate/up deltas act inside `ops::linear_swiglu`,
and the down projection reads the SwiGLU activation, which `Variant::post_mixer_lora` allocates
from its own workspace scope and never exposes. It runs the LoRA form of `linear_swiglu` when the
gate/up group is non-empty and the LoRA form of `linear_add` when the down group is. Each leaf has
a `_lora_workspace_capacity_bytes` query at the sizing rank.

LoRA support is a compile-time Variant trait, `static constexpr bool supports_lora`, in the same
shape as the existing `supports_dflash`. The 27B package sets it true; Qwen3.6-35B-A3B sets it
false, because its post-mixer is a sparse MoE whose down projection is per-expert and is not
covered by the registered additive site contract. That package needs no LoRA leaf, no stub, and no
runtime branch. Because `Variant` is a concrete typedef inside each instantiation rather than a
template parameter, the family calls every LoRA leaf through `lora_leaf<V>`, and the layout queries
their capacities through `lora_leaf_capacity<V>`. Both pass the package to a generic lambda as a
type tag, so the discarded branch is dependent and never name-looked-up.

Pool discovery, the bank and slot residency are target-independent and live in `src/runtime/lora`
(`bank.{h,cpp}`, `slot_residency.{h,cpp}`, `bank_view.h`). The package's `impl/load/lora_bindings.{h,cpp}`
contributes only data and binding. `lora_pool_spec(WeightsProfile)` describes, as a
`runtime::lora::PoolSpec`, the profile's site table, the objects that profile refuses with a reason
(§3.1), and the decision and embedding head geometry. `bind_lora_view` maps the bank's sites onto
the per-layer model view. `runtime::lora::discover_pool` enumerates the directory, opens each artifact once, validates its identity and
records its inventory, rank, and SHA-256 content fingerprint. Discovery also rejects every object
outside the registered site table rather than accepting a partially understood adapter.

`runtime::lora::Bank` then derives one **union profile** over the pool — the union of every adapter's sites at
the maximum of every adapter's rank — and allocates `slots` identical slabs of it in a single
`DeviceArena`. Every site's slot stride is the same constant, and every plane address is
deterministic and fixed for the process. `Bank::stage(slot, index)` assembles one slab in pinned
host memory and uploads it in one contiguous transfer. It reopens the artifact and verifies its
fingerprint before every stage: a long-lived read-only mmap is not an immutable snapshot because a
same-inode write can change the pages underneath it. The reader uses the configured fingerprint
sidecar cache, so unchanged files avoid rehashing when that cache is enabled.

Normalizing to the union is what lets a heterogeneous directory share one captured graph. The
union tax falls only on captured decode and verify graphs: there an adapter that omits a site
still executes it against zeros at the bank rank, the price of not having a graph topology per
adapter. Eager calls routed to one slot are prefill chunks, decision passes and embedding passes.
They receive the slot and its occupant from the Program's slot residency (§6.8) and evaluate only
the sites the occupant trained, at its own rank (§5). Padding is exact: a missing site and a
rank tail are memset to zero, so a narrow adapter computes the same delta it would in a bank of
its own, which `ninfer_qwen3_8_27b_lora_pool_test` checks by reading the staged slab back and
comparing it against the artifact's bytes.

`Package::attach_lora` moves the bank into `LoadedModelData` and publishes the pool's names,
fingerprints, and the real slot count.

### 6.4 Multi-artifact load — `src/targets/registry.cpp:82-134`

`construct_registered` calls `Target::attach_lora` between `construct_loaded_model` and the
authoritative `resolve_kv_capacity`. Because that resolution reads `current_free_device_bytes()`,
the committed bank is accounted for without a separate preflight term; the earlier preflight call
is a discarded sanity check on the base weights only. A missing or empty directory, a foreign
identity, a malformed inventory, and a duplicate name all throw at load with the offending path or
name in the message.

Two former load errors are gone. Pool size is unbounded, so there is no count to exceed; and a rank
disagreement is now absorbed by the union profile rather than rejected. A slot count above the pool
size is clamped rather than refused, because the excess would be an allocation no request could ever
use.

### 6.5 Public API — `include/ninfer/types.h`

```cpp
struct LoraOptions {                            // new
    std::filesystem::path directory;            // empty => LoRA disabled entirely
    std::uint32_t slots       = 2;              // device-resident adapters
    std::int32_t rank_ceiling = 0;              // 0 => the pool's maximum rank
};

// EngineOptions
LoraOptions lora;

// ExecutionOptions
std::optional<std::string> adapter;             // nullopt => base weights only

// LoadSummary
std::vector<LoraAdapterInfo> lora_adapters;     // pool order; unbounded; name, kind, rank
std::uint32_t lora_slots;                       // resident slots the bank committed
```

`kMaximumLoraAdapters` and `LoraAdapterSpec` are gone. Nothing in the public surface bounds the pool
any more; `slots` bounds the only thing that is actually scarce.

The default of two slots is deliberate. One slot is correct but serializes any request whose adapter
differs from the running one, which for a mixed workload is worse than the swap it avoids. Setting
`--lora-slots` equal to `--max-concurrency` removes admission stalls entirely at the cost of one
slab per lane.

`resolve_request_options` (`src/runtime/engine/engine.cpp:24-35`) resolves the name to an index;
an unregistered name raises `RequestError`. The index is carried on
`ResolvedExecutionOptions` (`src/runtime/contract/types.h:24-28`) and reaches
`Request` (`src/runtime/engine/concurrent_executor.h:863`).

### 6.6 Prefix reuse and KV correctness

KV and GDN recurrent state produced under adapter A are **invalid** for adapter B. This is a
correctness requirement, not an optimization. Three mechanisms enforce it:

- `SequenceState::adapter` records which **pool index** produced a lane's continuation. Pool index
  and slot index are distinct and must not be confused: the pool index is the adapter's semantic
  identity and is what appears in sequence state, snapshots and cache keys, while the slot index is
  pure device residency and appears only in the three `adapters[row]` ingress writes and
  `PrefillContext::adapter`. `SlotResidency::slot_of` is the only translation between them.
  `plan_request_for_lane` refuses resident-prefix reuse unless it matches the request, so a lane
  holding another adapter's state simply reports zero reusable tokens and is treated as a full
  reset. `find_admission_lane` needs no adapter-specific rule because it already ranks lanes by
  planned reusable tokens.
- Every continuation-cache alias is namespaced by adapter through `adapter_scoped_alias`, applied
  to both the session `routing_hint` and the stable-prefix alias. The scope string comes from
  `Program::adapter_scope`, which returns the adapter's fingerprint rather than its pool index, for
  the same reason the snapshot does. Scoping is unconditional, including the base weights, so no
  unscoped key exists and two adapters cannot collide. `import_continuation_lane` takes the
  requesting adapter and stamps it onto the restored sequence.
- The snapshot (version 4 onward) carries `SnapshotSession::adapter` as a **32-byte SHA-256 content
  fingerprint** of the adapter's artifact, all-zero meaning base weights. It is written from the
  pool entry that produced the lane and resolved back to a pool index on restore, which then calls
  `ensure_adapter_resident` before the image is accepted.

  Versions 2 and 3 stored the bank index, which was sufficient identity only because
  `slot_model_binding` folded the whole registered name list and its order into the slot digest.
  A directory-discovered pool destroys that premise: adding one file renames every index after it,
  and the binding cannot pin a set that is no longer declared. A fingerprint is positional-order
  independent and survives the pool being reordered, extended, or pruned; an adapter that is no
  longer in the directory now fails to resolve and the image is refused, where an index would have
  silently restored the wrong adapter's state.

  The surrounding model binding independently carries the complete base artifact's SHA-256. It no
  longer carries the adapter name list: the base fingerprint pins the exact base weights, the
  session fingerprint pins the exact adapter, and adding an unrelated pool entry changes neither.

  Getting this wrong is not a cache miss. Before `SnapshotSession::adapter` existed at all, a
  restored lane kept whatever adapter its previous occupant had left behind — a slot saved under an
  adapter restored as base, and the next base request with a matching prefix reused adapter-encoded
  KV and GDN state.

### 6.7 Speculative decoding

MTP weights are separate (`mtp/*`) and carry no adapter. Target verify runs the adapted layers;
the MTP decoder layer does not. Acceptance rate therefore degrades on an adapted model by an amount
proportional to the adapter's effect. `MtpDecodeIngress` still needs `adapters[B]` because the
**target** pass is adapted. This is accepted and documented, not fixed, in v1.

The draft shares the target's two vocabulary endpoints, and those carry the adapter. An adapter
that trained `embed_tokens` or `lm_head` corrects the MTP stem's embedding of the shifted ids and
every proposal head, the full output head or the `--lm-head-draft` shortlist through its row map
(§3.4). The draft never scores tokens with a head the target does not use. The measurement below
predates the vocabulary sites and used an adapter without them.

Measured, with `--spec mtp --draft-tokens 3` on the 120-step math adapter over 8 held-out prompts
at a 96-token budget:

| Model | Rounds | Drafted | Accepted | Tokens/round | Accept rate |
|---|---:|---:|---:|---:|---:|
| base | 209 | 623 | 548 | 3.62 | **88.0%** |
| + adapter | 53 | 159 | 105 | 2.98 | **66.0%** |

Acceptance falls by about a fifth and the draft window yields 2.98 tokens per round instead of
3.62. This adapter is close to a worst case - its salient behaviour is a first-token flip on
essentially every prompt, which is exactly the argmax disagreement an unadapted draft cannot
predict - but the direction is structural, not specific to it.

Read the round counts as scale, not as a speed comparison: the arms do not generate the same text.
The adapted model answers in terse JSON and stops early, while the base model writes prose to the
96-token budget, so the base arm simply produces far more tokens. An adapter changes what the model
says, so no acceptance comparison between an adapted and an unadapted model can hold the output
distribution fixed. The operational claim - enabling an adapter costs acceptance - is unaffected.

Published MTP figures in `performance.md` are base-model figures and do not describe adapted
serving.

### 6.8 Slot residency

The pool lives on disk and in host mappings; the bank holds `slots` device slabs. The policy that
connects them is `runtime::lora::SlotResidency` (`src/runtime/lora/slot_residency.h`), driven by
`ProgramImplCore`, which supplies the lane facts through two callbacks, and is deliberately small.
It is the only record of which pool adapter each slot holds. The bank only moves bytes, and an
eager single-sequence call gets its slot and that slot's pool entry together from
`ProgramImplCore::adapter_selection`.

`ensure_adapter_resident(adapter, release_retained)` returns true if the adapter is already in a
slot, refreshing its use clock. Otherwise it takes an empty slot, or failing that the least recently
used slot that is not pinned, evicts it, stages the adapter, and returns true. It returns **false**
only when every slot is pinned.

A slot is pinned while any lane whose lifecycle is `Prefilling`, `Active` or `Pending` names its
occupant. Those lanes hold KV and GDN state produced by that adapter's weights; changing the bytes
underneath them would not fail, it would silently continue their generation against a different
model. A merely `retained` lane is a *soft* hold: its request is finished, and its L1 state is a
reuse optimization. Evicting its adapter hands it to the caller through `release_retained`, which
lets the executor publish the session to L2/L3 and keep its own retention accounting straight —
dropping the lane here would destroy the state instead of demoting it. Any remaining lane that still
names the evicted adapter has its `adapter` reset to `-1`, so no idle lane can later be reused
against weights that are no longer there.

Staging is two-phase. Prepare reopens, fingerprints and assembles the artifact before any retained
lane is displaced; ordinary file failures therefore leave residency untouched. Assembly scans every
factor and head payload just before copying it and refuses an adapter holding an Inf or NaN, since
a mixed-adapter tensor-core tile would carry it into base-only columns (§3.1). Discovery does not
scan, because with a fingerprint sidecar it never reads the payloads. Commit clears the
slot identity, performs the one upload, and records the new occupant only on success.

**Where it runs.** `try_admit_one` first proves the request fits and has a usable lane, then settles
residency, then calls `try_restore_continuation`. That ordering prevents a rejected candidate from
evicting unrelated retained state, while still ensuring restore never imports state for an adapter
that cannot run. A false return is adapter-only contention: the scheduler drains rather than feeding
it to the KV/lane protection policy, whose precondition is a request actually blocked by those
resources. The request stays queued subject to its deadline. It cannot deadlock because an idle
engine pins nothing, and it cannot starve because every admission pass evaluates the head before
any backfill.

**Cost.** One swap is a verified artifact reopen, bounded host assembly of one slab, and one
contiguous upload: **46.8 ms** for an 80 MiB union slab without a fingerprint sidecar cache on this
target, measured by `ninfer_qwen3_8_27b_lora_pool_test`. It runs on the worker thread between rounds,
with no replay in flight, and is amortized against the prefill of the request that caused it.
`lora_stage_count` counts swaps and `lora_stage_seconds` their execution-thread time; serving
publishes both, the per-slot occupant and pin, and the count of admissions that waited for a slot as
`/telemetry` `adapters.resident`/`stages`/`stage_seconds`/`slot_waits` and per interval on the
throughput record, so thrashing is visible without instrumentation.

### 6.9 Shared-weight stack

Generation, decisions and embeddings run on one set of resident base weights in one process. A
request names its adapter, and the adapter adds only its low-rank factors and, for decisions and
embeddings, a head stored in the same slot. In the diagram:

- `███` marks frozen base weights, resident once and shared by every request;
- `░L░` marks the LoRA delta from the request's slot, which a request without an adapter skips;
- `[H]` marks a per-adapter head stored in the same slot.

```text
                 GENERATION (chat)       DECISION                 EMBEDDING
                 base, or a              decision adapter         embedding adapter
                 generative adapter
                 ──────────────────      ──────────────────────   ──────────────────────────────
 input layout    chat template           state ++ question        state = system turn holding
                                         branches (packed)        the instruction + user opener;
                                                                  items = branches (packed),
                                                                  each ending <|im_end|>
                                                                  <|endoftext|> (pooling token)
                         │                      │                          │
                         └──────────────────────┼──────────────────────────┘
                                                ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────────────┐
 │ ███ Vision tower: 27 blocks + 2×2 merger → 5120     frozen, no LoRA                          │
 │     modes off / on / dynamic lease; reads chat media, decision state and                     │
 │     question images, and embedding image items                                               │
 ├──────────────────────────────────────────────────────────────────────────────────────────────┤
 │ ███ embed_tokens [248320,5120] ░L░                  token_embedding site, used by all three  │
 ├──────────────────────────────────────────────────────────────────────────────────────────────┤
 │ 64 decoder layers, pattern (GDN, GDN, GDN, FullAttn) × 16                                    │
 │                                                                                              │
 │  GDN layer ×48                           FullAttn layer ×16                                  │
 │  ┌───────────────────────────────────┐     ┌──────────────────────────────────────┐          │
 │  │ ███ RMSNorm                       │     │ ███ RMSNorm                          │          │
 │  │ ███ in_proj_qkv ░L░ → conv, SiLU  │     │ ███ q_proj ──░L░ attention/query     │          │
 │  │ ███ in_proj_z ░L░, in_proj_a/b ░L░│     │            ──░L░ attention/gate      │          │
 │  │ ███ Gated DeltaNet recurrence     │     │ ███ k_proj ──░L░ attention/key       │          │
 │  │ ███ gated RMSNorm                 │     │ ███ v_proj ──░L░ attention/value     │          │
 │  │ ███ out_proj ──░L░ gdn/output     │     │ ███ GQA attention (paged KV codec)   │          │
 │  ├───────────────────────────────────┤     │ ███ o_proj ──░L░ attention/output    │          │
 │  │ ███ RMSNorm                       │     ├──────────────────────────────────────┤          │
 │  │ ███ gate/up ░L░ SwiGLU            │     │ ███ RMSNorm, gate/up ░L░ SwiGLU      │          │
 │  │ ███ down ──░L░ mlp/down           │     │ ███ down ──░L░ mlp/down              │          │
 │  └───────────────────────────────────┘     └──────────────────────────────────────┘          │
 │                                                                                              │
 │  All three request types run these weights and Ops. An adapter adds only its own             │
 │  low-rank delta B·(A·x) at up to 15 sites, inside each projection Op's epilogue (after       │
 │  it, through ops::lora_delta_add, on NVFP4). Chat prefill, decision state chunks             │
 │  and embedding passes may take the INT8 routes; decision question passes run BF16            │
 │  activations only (TextPhase::Decision).                                                     │
 ├──────────────────────────────────────────────────────────────────────────────────────────────┤
 │ ███ final RMSNorm → h [5120, T]                     shared readout point                     │
 └─────────────┬────────────────────────────────┬─────────────────────────────────┬─────────────┘
               │                                │                                 │
               ▼                                ▼                                 ▼
 ┌───────────────────────────┐   ┌─────────────────────────────┐   ┌─────────────────────────────┐
 │ ███ lm_head ░L░ [248320]  │   │ [H] pointer head, 256×5120  │   │ [H] embedding head, D×5120  │
 │ ███ MTP layer or DFlash   │   │ q = Wq·h[decide] + bq       │   │ v = W·h[pooling] + b        │
 │     drafter (decode only) │   │ k = Wk·h[option_close] + bk │   │ (40 MiB per slot, D = 4096) │
 │ sample → decode loop      │   │ softmax(q·k / 16T) → probs  │   │ truncate to d (Matryoshka)  │
 └───────────────────────────┘   │ prefill only, no lm_head    │   │ → L2-normalize → vector     │
                                 └─────────────────────────────┘   │ prefill only, no lm_head    │
                                                                   └─────────────────────────────┘
   ops::linear                     ops::pointer_head_project         ops::pointer_head_project
                                   + ops::pointer_head_score         (same Op, other weights)
```

What each request type reuses:

| Component | Generation | Decision | Embedding |
|---|:-:|:-:|:-:|
| Vision tower, `embed_tokens`, 64 decoder layers, final norm | ✔ | ✔ | ✔ |
| LoRA sites (up to 15, from a slot) | optional | ✔ | ✔ |
| Activation profile | INT8 routes allowed in prefill, BF16 in decode | INT8 routes in state chunks (`TextPhase::DecisionState`), BF16 in question passes (`TextPhase::Decision`) | INT8 routes allowed (`TextPhase::Embedding`) |
| Chunked state prefill | ✔ | ✔ | ✔ |
| Packed segmented branch passes (`src/runtime/branch_pack`) | – | ✔ | ✔ |
| Readout from the final-RMSNorm hidden state | last column → `lm_head` | `decide` and `option_close` columns | pooling-token column |
| Head | `lm_head`, adapted when the adapter trains it (`output_head`) | pointer head (in slot) | embedding head (in slot) |
| Decode, MTP or DFlash, sampling | ✔ | – | – |
| State after the request | retained lane, continuation cache | state retained, continuation cache under decision aliases | none; the lane retains nothing |
| Admission merging | – | queued decisions on the same state | queued text embeddings with the same adapter and instruction |

Memory: the embedding-head region in each slot (§4.7) is the only resident tensor that embeddings
add, and it exists only when the pool holds an embedding adapter. Such a pool also sizes the
Program workspace for decision-route passes, as a decision adapter does, plus an FP32 head scratch
of `D` rows by min(prefill chunk, 512) columns. The workspace holds the largest of its phases, so
this grows it only when a decision-route phase is the largest. The base weights stay resident once,
and all three request types share them.
[Inkling 2 Mini](inkling-2-mini-lora-adapters.md#shared-weight-stack) has the matching stack.

## 7. Serving and model routing

Adapter names are registered as bare names; the served model id for each is
`<public model id>-<name>`.

| File | Change |
|---|---|
| `src/serve/http_server.h` | `+ adapter_model_ids_` and `+ adapter_names_` beside `public_model_id_`; `+ resolve_model()` returning `std::optional<std::string>` (nullopt = 404, empty = base) |
| `src/serve/http_server.cpp` `attach` | build `adapter_model_ids_` from the generative entries of `load_summary().lora_adapters` |
| `src/serve/http_server.cpp` chat completions | exact-match 404 → `resolve_model`, writing `request.adapter` |
| `src/serve/http_server.cpp` `handle_model`/`handle_models` | `resolve_model` gate; `/v1/models` lists base + every adapter |
| `src/serve/openai_schema.{h,cpp}` | `make_models_list` takes the adapter model ids |
| `src/serve/request.h` | `GenerationRequest::adapter` |
| `src/serve/translate.cpp` | `options.execution.adapter = request.adapter` when non-empty |
| `src/serve/serve_options.{h,cpp}` | `--lora-dir PATH`, `--lora-slots N`, `--lora-rank R`, plus usage text |
| `src/serve/generation_service.cpp` | `engine_options.lora = options_.lora` |
| `apps/cli/options.{h,cpp}`, `apps/cli/main.cpp` | the same three flags and `--adapter NAME` |
| `include/ninfer/types.h` | `RequestErrorKind::UnknownAdapter`, mapped to 404 `model_not_found` on `param: "model"` |

The Responses surface validates model names through the same route table. The Anthropic surface
keeps its documented "accept any Claude model name and echo it" contract while resolving a
registered adapter model id when one matches.

```
ninfer-serve models/qwen3_8_27b.ninfer --lora-dir adapters --lora-slots 4
```

With `adapters/` holding `qlora-math.lora.ninfer` and `qlora-python.lora.ninfer`:
`model: "qwen3.8-27b"` → base, `model: "qwen3.8-27b-qlora-math"` → the `qlora-math` adapter.
Anything else → 404 on the OpenAI surface. `/v1/models` lists the base plus every pool entry,
however large the pool is; `slots` bounds only how many are resident at once.

## 8. Cost model

At `r=16`, per adapter, for the seven original sites, the nine with the GDN inputs, the eleven
with gate/up, and all thirteen with the GDN control projections. Site counts are registered site
kinds: `q_proj` feeds two (`attention/query` and `attention/gate`), so thirteen sites cover the
twelve HF decoder linears:

| Quantity | Seven sites | Nine sites | Eleven sites | Thirteen sites |
|---|---|---|---|---|
| Parameters | 42,205,184 | 62,652,416 | 108,789,760 | 116,727,808 |
| VRAM **per slot** | 84.4 MB (169 MB at the default two slots) | 125.3 MB (251 MB at two slots) | 217.6 MB (435 MB at two slots) | 233.5 MB (467 MB at two slots) |
| Tensor objects | 368 | 560 | 816 | 1,008 |
| Correction calls per decode step | 144 (16 full-attention layers × 3, 48 GDN layers × 2) | 192 (16 full-attention layers × 3, 48 GDN layers × 3) | 256 (each of 64 layers adds the gate/up group) | 304 (each of 48 GDN layers adds the control group) |
| Kernel launches per decode step | 144 (one shrink per call; the projection GEMM expands, §5.1) | 192 | 256 | 304 |
| Extra bandwidth per decode step, against an 18.2 GB base weight read | 84.4 MB, **0.46 %** | 125.3 MB, **0.69 %** | 217.6 MB, **1.20 %** | 233.5 MB, **1.28 %** |

`ninfer_qwen3_8_27b_lora_pool_test` stages a thirteen-site zero adapter at rank 16 into one slot of
222 MiB (512 per-layer sites).

The two vocabulary sites add 8,110,080 parameters, 16.2 MB per slot at rank 16 (64.9 MB at rank
64), and two correction calls per decode step: one shrink ahead of the head and one embedding
gather that carries its own correction. A rank-16 adapter on the vocabulary sites alone stages into
a 15 MiB slot, and beside the thirteen-site adapter the union slot is 238 MiB. From the Op timings
in §5.1, at rank 16 they add about 16 µs to a decode step (13 µs on the head, 3 µs on the
embedding), under 0.1 % of a 19 ms step, and about 40 µs at rank 64. An MTP3 round adds about
12 µs on the verify head and 9 to 13 µs per draft-head proposal. A 1024-token prefill chunk adds
about 50 µs on the embedding at rank 16 and the head's 13 µs for its last token, under 0.03 % of the
284 ms chunk. These are projections from the Op measurements, not end-to-end measurements.

Every correction's expansion runs inside its projection GEMM (§5.1), so its cost is measured at
the Op. The first table compares the LoRA form of `ops::linear_swiglu`, shrink included, with the
uncorrected Op on the real `[34816,5120]` Q4 shape.
Every column selects one adapter at the evaluated rank. Each figure is the minimum of interleaved
single-launch CUDA-event timings on a shared RTX 4090 `sm_89`, built with nvcc 13.4.92.

| T | Profile | Base | r=16 | r=32 | All selectors negative, r=32 |
|---:|---|---:|---:|---:|---:|
| 1 | A16 | 104.4 µs | 110.6 µs (+5.9 %) | 112.6 µs (+7.9 %) | 107.5 µs |
| 64 | A16 | 213.0 µs | 232.4 µs (+9.1 %) | 236.5 µs (+11.0 %) | 219.1 µs |
| 1024 | A16 | 2613 µs | 2777 µs (+6.3 %) | 2859 µs (+9.4 %) | 2685 µs |
| 1024 | A8 | 843.8 µs | 991.2 µs (+17.5 %) | 1048 µs (+24.2 %) | 924.7 µs |

The r=32 shrink alone, both sites together (64 FP32 values per token), takes 5.0, 8.4, 33.8 and
34.8 µs in those rows. Before the blocked shrink it took 5.1, 28.7, 103 and 107 µs, and the r=16
correction cost +12.3 % at T=64, +7.9 % at T=1024 under A16 and +21.9 % under A8. At T=1024 the
r=32 correction now costs about 212 µs beyond the shrink under A16 and about 170 µs under A8, so
its larger relative cost under A8 comes from the faster base GEMM.

The shrink is the same kernel at every `lora_delta_add` site. The next table times
`lora_shrink_launch` alone, before and after the blocked kernel, on the same GPU and toolchain.
These are shrink-only times, not the cost of a corrected Op or of inference end to end. The
GPU was shared with a training job at full utilization, so event timings run up to about twice
their uncontended value. Each figure is the minimum of 300 interleaved single launches and
includes about 3 µs of launch and event overhead. Sites in one call share one BF16 input.

| K | r | Sites | T=1 | T=64 | T=1024 | T=4096 |
|---:|---:|---:|---:|---:|---:|---:|
| 5120 | 16 | 1 | 4.1 → 4.1 µs | 10.2 → 7.2 µs | 26.6 → 13.3 µs | 93.2 → 32.8 µs |
| 5120 | 16 | 2 | 5.1 → 4.1 µs | 12.3 → 7.2 µs | 49.2 → 22.5 µs | 180 → 60.4 µs |
| 5120 | 32 | 1 | 4.1 → 4.1 µs | 17.4 → 8.2 µs | 48.1 → 22.5 µs | 176 → 60.4 µs |
| 5120 | 32 | 2 | 4.1 → 4.1 µs | 17.4 → 8.2 µs | 90.1 → 32.8 µs | 348 → 116 µs |
| 17408 | 16 | 1 | 5.1 → 5.1 µs | 22.5 → 11.3 µs | 67.6 → 33.8 µs | 266 → 132 µs |

Reading the activation alone, with the same overhead, takes 5.1 µs at T=1024 and K=5120, 11.3 µs at
K=17408, and 126 µs at T=4096 and K=17408, where the 143 MB activation no longer fits in L2. Only
that last shrink reaches the floor. At T=1024 the single-site rank-16 shrinks take 2.6 to 3 times
the activation read and the two-site rank-32 shrink 6.4 times, for a reason the reduction tree
sets. Every output keeps 32 K-lane partial sums live until the lane fold, so one SM holds at most
about 1,024 outputs at a time. With 65,536 outputs at T=1024 spread over 128 SMs, each CTA tile of
512 outputs reads its A rows and its activation columns from L2, about 60 MB in all, and the FP32
FMAs alone take about 8 µs. Reaching
the activation floor would need a tensor-core shrink, whose different reduction order would still
have to be fixed per column, or a K split across CTAs with an eightfold FP32 workspace.

The INT8 route's LoRA instantiation uses 254 registers and 32 bytes of stack per thread, where the
uncorrected kernel uses none. Several schedules failed to remove the spill, and so did adding the
correction after the K loop instead of seeding. Expanding per 16-token slice into a separate
fragment left 40 bytes of stack in the partial-tile and 16 in the full-tile instantiation, and
expanding straight into the accumulators left 168. Removing the spill needs a restructured INT8
SwiGLU kernel.

The other three Ops were measured on 2026-12-01 on the same card and toolchain in three forms:
the uncorrected Op, the uncorrected Op followed by `lora_delta_add` (how those sites were
corrected before their LoRA forms existed), and the LoRA form. The adapter is rank 16 and
every column selects it. Each figure is the minimum of 300 interleaved single launches with a
128 MiB L2 flush before each, so it includes about 3 µs of launch and event overhead. The SwiGLU
row repeats the gate/up measurement under the same protocol. The GPU was idle at the start of the
run, and a repeat under a concurrent training job reproduced the base and `lora_delta_add` columns
within 1 %.

| Op, shape | T | Profile | Base | + `lora_delta_add` | LoRA form |
|---|---:|---|---:|---:|---:|
| `linear_add` 5120×6144 (attention and GDN output) | 1 | A16 | 36.9 µs | +6.0 µs | +6.1 µs |
| | 64 | A16 | 67.6 µs | +15.2 µs | +14.2 µs |
| | 1024 | A16 | 546.8 µs | +91.1 µs (+16.7 %) | +27.6 µs (+5.0 %) |
| | 1024 | A8 | 249.9 µs | +93.2 µs (+37.3 %) | +22.5 µs (+9.0 %) |
| `linear_add` 5120×17408 (down) | 1 | A16 | 92.2 µs | +7.2 µs | +1.0 µs |
| | 64 | A16 | 155.6 µs | +19.4 µs | +22.5 µs |
| | 1024 | A16 | 1504 µs | +118.9 µs (+7.9 %) | +58.4 µs (+3.9 %) |
| | 1024 | A8 | 593.9 µs | +129.9 µs (+21.9 %) | +52.2 µs (+8.8 %) |
| `attn_input_proj` 2×7168×5120 | 1 | A16 | 67.7 µs | +7.9 µs | +7.0 µs |
| | 64 | A16 | 110.6 µs | +33.6 µs | +28.7 µs |
| | 1024 | A16 | 1132 µs | +397.3 µs (+35.1 %) | +264.2 µs (+23.3 %) |
| | 1024 | A8 | 438.3 µs | +403.5 µs (+92.1 %) | +61.4 µs (+14.0 %) |
| `gdn_input_proj` 4096 + 12288 rows × 5120 | 1 | A16 | 80.9 µs | +6.1 µs | +4.1 µs |
| | 64 | A16 | 121.9 µs | +28.7 µs | +26.5 µs |
| | 1024 | A16 | 1327 µs | +324.7 µs (+24.5 %) | +286.8 µs (+21.6 %) |
| | 1024 | A8 | 466.9 µs | +330.8 µs (+70.9 %) | +47.1 µs (+10.1 %) |
| `linear_swiglu` 34816×5120 | 1 | A16 | 137.2 µs | | +7.2 µs |
| | 64 | A16 | 240.6 µs | | +15.4 µs |
| | 1024 | A16 | 2654 µs | | +149.3 µs (+5.6 %) |
| | 1024 | A8 | 877.6 µs | | +150.5 µs (+17.1 %) |

Prefill takes the A8 routes. Summed over 64 layers, the A8 rows project the following cost per
1024-token prefill chunk, against the 284 ms such a chunk takes at the 3,600 tok/s of §8.1:

| Sites | `lora_delta_add` (gate/up already fused) | LoRA forms |
|---|---:|---:|
| Seven | 20.7 ms (7.3 %) | 5.8 ms (2.0 %) |
| Nine | 36.6 ms (12.9 %) | 8.0 ms (2.8 %) |
| Eleven | 46.1 ms (16.2 %) | 17.7 ms (6.2 %) |
| Thirteen | n/a: the a/b deltas must land before the activations | 18.7 ms (6.6 %) |

The seven-site projection of the old path, 7.3 %, agrees with the 7.1 to 8.2 % measured end to
end in §8.1. Of the eleven-site 17.7 ms, the gate/up group's INT8 SwiGLU expansion is 9.6 ms
(3.4 %). The thirteen-site row adds the GDN control group's correction from §5.1, 20.5 µs per
layer at T=1024 or about 0.98 ms over the 48 GDN layers. That Op is BF16 in every phase and has no
A8 route. The same sums at T=1 give 0.57 ms per decode step for seven sites, 1.22 ms for eleven
and 1.42 ms for thirteen, against 0.97 and 1.65 ms with `lora_delta_add`; single-launch timings
overstate what a captured graph pays for its launches. These are projections from the Op
measurements; §8.2 measures about twice the projected prefill cost end to end.

The A16 rows at T=1024 are a full 1,024-column decision question pass, which takes the small-T
route up to T=4096. There the attention and GDN input projections keep most of their old cost. The
LoRA instantiation of their 64-column small-T tile spills (below), so its accumulation loop
reloads 13 values from local memory per stage.

The table below lists the register use of the LoRA instantiations, from
`cuobjdump --dump-resource-usage` on the `sm_89` build. Every uncorrected instantiation keeps its
register count and stack except the grouped GDN input kernel, whose two codecs dropped from 98
and 99 to 87 and 89 registers. None gained stack.

| Kernel | Uncorrected | LoRA form |
|---|---|---|
| small-T MMA, attention and GDN input, 8 to 48 columns | 90 to 116 registers | 92 to 115 registers, no stack |
| small-T MMA, attention and GDN input, 56 and 64 columns | 119 and 126 registers | 118 and 128 registers; 64 columns spill 56 bytes |
| small-T MMA, `linear_add`, 8 to 56 columns | 90 to 119 registers | 90 to 128 registers, no stack |
| small-T MMA, `linear_add`, 64 columns | 126 registers | 128 registers, 16 bytes of stack |
| grouped MMA, attention input | 50 to 52 registers | 50 to 59 registers |
| grouped MMA, GDN input | 87 and 89 registers | 100 and 102 registers |
| MMA GEMM, `linear_add` | 151 and 152 registers | 158 and 150 registers |
| GEMV, `linear_add` | 38 registers | 40 registers |
| INT8, attention and GDN input, `linear_add` T≤4096 tile | 255 registers, no stack | 255 registers, 24 bytes of stack |
| INT8, `linear_add` large tile | 255 registers, 0 and 88 bytes of stack (unchanged) | 255 registers, 80 and 96 bytes of stack |

Moving the SwiGLU expansion into the shared code raised its small-T LoRA instantiations at 32, 40
and 64 columns from 103, 120 and 126 registers to 106, 126 and 127, with no stack.

Three experiments did not remove the small-T spill. Halving the expansion chunk to two column tiles
moved it to the 56-column tile as well. Handing the expansion to the second-phase warps, which are
idle after the phase fold, left the spill unchanged. One CTA per SM instead of two gave the
64-column kernel 182 registers and no spill, but at T=1024 the attention projection's correction
grew from +264 µs to +376 µs, while T=64 improved from +28.7 µs to +23.6 µs.

A pool entry costs host memory only: its name, path, fingerprint, rank and site inventory. A swap
of the seven-site slab without a fingerprint cache costs 46.8 ms. It verifies the artifact,
assembles one slab and uploads it once.

Launch overhead is the term to watch in decode, not bandwidth. Each correction is now one shrink
kernel ahead of its projection, so the seven-site step adds 144 graph nodes, the nine-site step 192,
the eleven-site step 256 and the thirteen-site step 304. At roughly 0.3 to 0.5 µs per node, that is
about 43 to 72 µs for seven sites, 77 to 128 µs for eleven and 91 to 152 µs for thirteen, against a
decode step of roughly 19 ms. §8.2 measures `B=1` decode end to end: a resident pool with no
adapter selected costs 1 to 2 %, a selected seven-site adapter 4 % and a thirteen-site adapter 6 to
12 %. `B=8` has not been measured.

Base requests served by a LoRA-enabled process pay the launch cost with `adapter_index = -1`,
because graph topology is fixed at capture. A process started without `--lora-dir` pays nothing.

Device cost is now set by `--lora-slots`, not by how many adapters are servable: the pool itself
costs no VRAM. What the pool does cost is the union tax in captured decode and verify graphs:
every adapter executes the widest site set in the directory at its highest rank. Eager prefill,
decision and embedding calls do not pay it, because they evaluate only the occupant's sites at its
own rank (§5, §6.3). Splitting different site sets across separate directories and processes
avoids the decode tax; it is not worth a second graph topology.

### 8.1 Prefill, measured

Prefill was outside the model above, and it is the larger term. These measurements predate the
GDN input sites, the eager union-tax skip and the LoRA forms of §5.1. Every site then ran as a
separate `lora_delta_add` after its projection. They used seven-site adapters. §8.2 measures the
LoRA forms. RTX 4090 `sm_89`, one
lane, KV `rk4v4-e8`, `prefill_chunk` 1024, continuation cache off and prefix reuse disabled, one
warm-up request discarded, three repeats, `prefill_tok_s` from the structured request log.
SM clock held 2715–2730 MHz at 465–475 W throughout, so no arm was throttled.

| Prompt tokens | No `--lora-dir` | Bank resident, base request | Adapter selected |
|---:|---:|---:|---:|
| 9,411 | 3600 tok/s | 3601 tok/s | 3307 tok/s (**−8.2 %**) |
| 37,798 | 3250 tok/s | 3247 tok/s | 3017 tok/s (**−7.1 %**) |

Within-arm spread was ≤1 %, so both effects are outside the noise. These are the complete 7-site
table. The same protocol against a 6-site adapter, which omits `gdn/output` and so issues 96
calls of the former `lora_apply` per step instead of 144, gives 3360 and 3054 tok/s, so the GDN
correction across 48 layers accounts for a further **1.2–1.6 %**. A 50 % increase in correction
calls costing under 2 % is consistent with launch overhead being amortized across a 1024-token
chunk.

Two results. A resident but unselected bank costs nothing measurable in prefill: the 144 extra
correction calls per chunk amortize over 1024 tokens instead of a single decode step. And
selecting an adapter costs about **6 %** of prefill throughput, roughly an order of magnitude
more than the decode projection above.

That 6 % is not explained by arithmetic. At `r=16` the added work is `2·T·r·(in+out)` against a
base `2·T·in·out`, which for these shapes is under 1 % of the adapted GEMMs' FLOPs. The cost is
shape: a rank-16 GEMM is extremely skinny, so both halves are dominated by streaming the `[T, in]`
activation in and the `[T, out]` result out rather than by the multiply, and the prefill base GEMMs
they are compared against are the fast A8 route. Anyone trying to close this gap should attack
activation traffic — fusing the correction into the base epilogue — not the FLOPs.

### 8.2 LoRA forms, measured

The LoRA forms of §5.1 were measured end to end at `cdce082e` with zero-valued adapters, which
take every correction path. RTX 4090 `sm_89`, `ninfer-serve`, one lane, KV `rk4v4`,
`prefill_chunk` 1024, continuation cache off, prefix reuse disabled, Vision off, two seeds,
`prefill_tok_s` and decode tok/s from the structured request log. Decode is 384 greedy tokens at
`B=1` without speculative decoding. Each pool held only the adapter of its row. SM clock held about
2730 MHz at about 370 W, so no arm was throttled.

| Arm | Prefill, ~4k tokens | Decode, `B=1` |
|---|---:|---:|
| No `--lora-dir` | 6237 / 6260 tok/s | 51.18 / 51.15 tok/s |
| Seven-site pool, base request | 6236 / 6272 tok/s | 50.47 / 50.65 tok/s |
| Seven sites selected | 5843 / 5902 tok/s (**−6 %**) | 49.12 / 49.14 tok/s (**−4 %**) |
| Thirteen-site pool, base request | 6229 / 6261 tok/s | 50.10 / 49.69 tok/s |
| Thirteen sites selected | 5505 / 5525 tok/s (**−12 %**) | 45.13 / 48.13 tok/s (**−6 to −12 %**) |

A selected adapter costs about twice what the Op sums of §8 project: 6 % against 2.0 % for seven
sites and 12 % against 6.6 % for thirteen. A resident pool with no adapter selected still costs
nothing measurable in prefill and 1 to 2 % in decode, the launch cost of the captured graph's
correction nodes. The thirteen-site decode figure is noisy between seeds.

## 9. Synthetic adapter ladder

A LoRA `A`/`B` pair is **independent of base weights** — only shapes matter, and those are fixed
constants for this target. A synthetic adapter therefore needs no source checkpoint or training
stack. Together with `models/qwen3_8_27b.ninfer` and `build-sm89/`, this validates the complete
NInfer conversion/runtime path without depending on an external producer.

```mermaid
flowchart LR
  G["make_synthetic_lora.py<br/>kind = zero | canary | random | distinct"] --> PEFT["PEFT-format dir<br/>adapter_config.json<br/>adapter_model.safetensors"]
  EXT["external PEFT producer"] --> PEFT
  PEFT --> CV["convert_lora.py"]
  CV --> NA["x.lora.ninfer"]
  NA --> ENG["Engine + Op + serving"]
  NA --> REF["PyTorch reference oracle"]
  ENG <--> REF
```

The generator emits **PEFT-format** directories rather than `.ninfer` directly, so the fixtures
exercise `convert_lora.py` as well. Converter bugs are caught, not baked in.

### 9.1 Generator — `tools/convert/qwen3_8_27b/make_synthetic_lora.py`

```
python3 -m tools.convert.qwen3_8_27b.make_synthetic_lora \
    --kind zero|canary|random|distinct --variant a|b \
    --rank 16 --alpha 32 --seed 3407 --out out/synthetic/<name>
```

Without `--sites` the generator trains the thirteen decoder-layer sites, the set PEFT's
`all-linear` wraps. It writes `lm_head` and `embed_tokens` factors only when `--sites` lists
`output_head` or `token_embedding`.

`alpha != r` is deliberate: `scale = alpha / r = 2.0` exercises the fold of §4.3. A canary carrying
`c = 1.0` must produce a delta of exactly `2.0` — never `1.0` (fold omitted) and never `4.0` (fold
applied twice).

Fixtures are generated at test time and are not committed. At `r=16` a seven-site adapter is 84 MB
and one with every decoder site is 218 MB; the two vocabulary sites add 16 MB. The Op unit tests
build their banks in memory and need no artifact at all.

### 9.2 Tier 0 — `zero` (no-op)

Exactly what `get_peft_model()` produces before any optimizer step:

```
lora_A = Kaiming-uniform    (nonzero, so the A-projection is genuinely exercised)
lora_B = 0                  (exactly zero)
delta  = B @ A = 0
```

`B = 0` rather than `A = 0` because it is the standard PEFT initialization, so an external
zero-step adapter can be compared with this synthetic tier.

| Check | Criterion |
|---|---|
| Greedy generation, ≥ 256 tokens, against base | **exactly identical token sequence** |
| Logits against base | identical, treating `+0.0` and `-0.0` as equal |
| Captured decode graph | LoRA nodes **present and launched** |

The `±0` allowance is precise, not a hedge. `dest += 0` is exact for every finite value, but an
FP32 accumulator that ends at `+0.0` turns a `-0.0` destination into `+0.0`. Nothing downstream
distinguishes them: `rmsnorm` and `gated_rmsnorm` divide by `sqrt(mean + eps)` with `eps = 1e-6`,
and the schedule contains no `copysign`, `atan2`, or reciprocal of an activation.

The third row is what keeps the test from being vacuous. A zero adapter that silently skips the
kernel proves nothing; assert a nonzero LoRA node count in the captured graph
(`tests/test_decode_graph.cpp` has the machinery).

### 9.3 Tier 1 — `canary` (analytically known delta)

Rank-1 one-hot per site:

```
A[0, k0] = 1,  all else 0          # select input channel k0
B[n0, 0] = c,  all else 0          # write to output channel n0
=> delta[n0, k0] = c * scale, every other entry exactly 0
=> destination[n0, t] += c * scale * x[k0, t]
```

with `(n0, k0)` derived from `(layer, site_id)` so that every site in the model has a distinct
signature — for example `k0 = (layer * 7 + site_id) % K`, `n0 = (layer * 13 + site_id * 101) % N`.

This is the highest-value tier. A single scalar comparison localizes every orientation bug that a
random adapter reports only as "the numbers differ":

- `A` and `B` transposed;
- `N` and `K` swapped in the bank stride;
- delta routed to the wrong destination among query / gate / key / value;
- wrong layer offset within the bank;
- missing or doubled scale fold;
- `q_proj` de-interleave errors.

**The `q_proj` de-interleave canary is the single most valuable test in the plan.** A canary placed
at HF `lora_B` row `p` must land at:

```
head = p // 512;  within = p % 512
within <  256  ->  attention/query/lora_b  row  head * 256 + within
within >= 256  ->  attention/gate/lora_b   row  head * 256 + (within - 256)
```

Sweep `p ∈ {0, 255, 256, 511, 512, 767, 6143, 6144, 12287}` — both halves, both sides of a head
boundary, and both ends of the matrix. A naive `[:6144] / [6144:]` split fails on `p = 256`.

### 9.4 Tier 2 — `random`

`A, B ~ N(0, σ)` with `σ` chosen so the delta is roughly 1–5 % of base activation magnitude: large
enough to be unambiguous, small enough that the model still emits coherent text. Purpose is
dense-path agreement against the independent naive FP32 oracle at the real shapes
`[r,5120]×[6144,r]`, `[r,5120]×[1024,r]`, `[r,5120]×[10240,r]`, `[r,5120]×[17408,r]`,
`[r,6144]×[5120,r]`, `[r,17408]×[5120,r]`, over
`T ∈ {1..8, 1024}`.

### 9.5 Tier 3 — `distinct` pair (routing)

Two canaries with different constants and different `(n0, k0)`. This is the most important tier for
the feature as a whole, because per-column adapter routing is the one genuinely novel mechanism.

| Test | Setup | Criterion |
|---|---|---|
| Op-level routing | `adapter_index = [-1, 0, 1, 0]` | column 0 unchanged; columns 1 and 3 carry canary A; column 2 carries canary B — all exact |
| Mixed decode batch | 4 concurrent requests: base, math, python, math | each lane identical to the same batch with its adapter on every lane. Sequential runs are not the reference: decode takes GEMV routes at T = 1 and the small-T route from T = 2, so a token's bits depend on the round's width |
| Prefix-reuse isolation | identical prompt to adapter A, then to adapter B | the second request must not reuse KV; `reused_prompt_tokens == 0` |
| Bank indexing | 8 adapters registered, request only index 7 | delta matches adapter 7, not adapter 0 |
| Uniform vs per-column | prefill (`ne[0] == 1`) and decode (`ne[0] == T`) | same delta for the same adapter |

## 10. Verification

| # | Layer | Requires | Location |
|---|---|---|---|
| 1 | Op unit test: tiers 1/2/3 against the FP32 oracle, bank built in memory, including `adapter_index < 0` and a leading rank below the stored rank | GPU only | `tests/ops/test_lora_delta_add.cpp` and `tests/ops/lora/`, following `tests/ops/op_check.h` and `op_tester.h` |
| 1b | GDN input LoRA forms. The snapshot form is checked against an FP64 oracle of projection, delta, conv and SiLU at the real 27B GDN shapes, with mixed and negative selectors, multi-column verify tiles and a leading rank, and the record form bitwise against the snapshot form | GPU only | `tests/ops/test_gdn_input_proj_conv_snapshot.cpp`, `test_gdn_input_proj_conv_record.cpp` |
| 1c | LoRA forms of the projection Ops (§5.1). Every route of `linear_swiglu`, `linear_add`, `attn_input_proj` and `gdn_input_proj` against an FP64 oracle of the corrected projection under its A16 or A8 criterion, with mixed and negative selectors, a leading rank, single-site groups and the exact workspace peak; uncorrected columns and calls are bitwise equal to the uncorrected Op, and the uncorrected formula must fail the criterion | GPU only | `tests/ops/linear_swiglu/test_q4_lora.cpp`, `tests/ops/linear_add/test_q5_lora.cpp`, `tests/ops/test_attn_input_proj_lora.cpp`, `tests/ops/test_gdn_input_proj_lora.cpp` |
| 1d | LoRA form of `gdn_norm_gating_proj` (§5.1). Every 27B route and both edges of each band against an FP64 oracle of `g` and `beta`, from the ideal normalization and from the stored BF16 `h`, with mixed and negative selectors, a leading rank, `a`-only and `b`-only groups, the exact workspace peak, the interval capacity and CUDA Graph replay with rewritten selectors; `h`, uncorrected columns and calls are bitwise equal to the uncorrected Op, and the output must fail the criterion against the uncorrected formula | GPU only | `tests/ops/test_gdn_gating_proj_lora.cpp` |
| 1e | LoRA forms of `linear` on the W8 output head and the Q4 draft head with its row map, and of `embedding` (§5.1). Every route edge against an FP64 oracle, mixed and negative selectors, leading ranks, the exact workspace peak and CUDA Graph replay with rewritten selectors; each embedding token bitwise equal to its one-token call | GPU only | `tests/ops/linear/test_head_lora.cpp`, `tests/ops/test_embedding_lora.cpp` |
| 2 | Converter: synthetic PEFT → `.ninfer`, object inventory, decoded values, rejection of excluded modules, and a published all-linear config converting every decoder linear; `lm_head` and `embed_tokens` factors convert in PEFT orientation, their `base_layer.weight` copies are skipped, and an `all-linear` config holding vocabulary factors is refused; a decision head round-trips exactly and every head/metadata contract violation is rejected | nothing | `tests/targets/qwen3_8_27b/test_lora_convert.py` |
| 2b | Pool and slab — union profile, rank padding, restaging without residue; with a decision adapter, the head region is planned, holds the artifact's head bytes for a decision occupant and zeros for a generative one | two adapters, one of them a decision adapter for the head arm | `tests/targets/qwen3_8_27b/test_lora_pool.cpp` |
| 3 | Reference vs engine — a trained adapter, applied at the same sites, read from the PEFT directory so a converter fault cannot be inherited | BF16 checkpoint, a PEFT adapter | `tools/reference/qwen3_8_27b/lora.py`, `--lora` on `cli.py` |
| 4 | Engine — a trained adapter moves the **first** greedy token; a zero adapter does not, and does not leak; each lane of a mixed-adapter decode batch matches the same batch run with that lane's adapter on every lane; prefix reuse is isolated in both directions; multimodal prefill applies the adapter; a saved slot keeps its adapter identity; an adapted long prefill fits the workspace; a `gdn/output`-only adapter moves the output, isolating the correction on the 48 GDN layers | `models/qwen3_8_27b.ninfer`, two co-registerable adapters, and a one-site GDN fixture | `tests/targets/qwen3_8_27b/test_engine_lora_real.cpp` |
| 5 | Serving — `/v1/models`, 404 on unknown, routing, mixed batch, prefix isolation | `models/qwen3_8_27b.ninfer` | `tests/test_serve_options.cpp`, `test_openai_schema.cpp`, live server |
| 6 | Performance | GPU, quiet box | `bench/targets/qwen3_8_27b` at `B ∈ {1,8}` with 0/1/8 adapters |

Register new C++ tests through `ninfer_add_test(...)` in `tests/CMakeLists.txt:9-32`. The
real-artifact tests in `tests/targets/qwen3_8_27b/` read `NINFER_QWEN3_8_27B_WEIGHTS` and skip with
exit 77 without it; layer 4 additionally needs `NINFER_QWEN3_8_27B_LORA_ZERO`,
`NINFER_QWEN3_8_27B_LORA_TRAINED` and `NINFER_QWEN3_8_27B_LORA_GDN_ONLY`. The first two use the same
inventory so the test isolates adapter application from union-profile normalization; the third is a
one-site fixture built with `make_synthetic_lora.py --kind random --sigma 0.2 --sites gdn/output`
and gets its own Engine. Layer 2b reads `NINFER_QWEN3_8_27B_LORA_ZERO` with
`NINFER_QWEN3_8_27B_LORA_GDN_ONLY` for the union arm and with `NINFER_QWEN3_8_27B_LORA_DECISION` for
the head arm; the decision fixture is any adapter converted with `--decision-head`, for example a
synthetic one from `make_synthetic_lora.py --decision-head`. `NINFER_QWEN3_8_27B_LORA_ALL_LINEAR`
names an adapter that trains all thirteen decoder-layer sites, for example `make_synthetic_lora.py
--kind zero` (the default site set) converted as usual. With it, layer 2b checks that the
groupwise-int profile stages the GDN input, MLP gate/up and GDN control sites exactly and that the
NVFP4 profile refuses them with the reason. `NINFER_QWEN3_8_27B_LORA_GATE_UP` names an adapter that
trains only `mlp/gate` and `mlp/up`, for example `make_synthetic_lora.py --kind random --sites
mlp/gate mlp/up`. With it, layer 2b checks that NVFP4 refuses those two sites on their own, and that
staging refuses a copy holding one Inf in a B factor and leaves the slot zero.
`NINFER_QWEN3_8_27B_LORA_GDN_CONTROL` names an adapter that trains only `gdn/a` and `gdn/b`, for
example `make_synthetic_lora.py --kind random --sites gdn/a gdn/b`. With it, layer 2b checks that
the NVFP4 refusal names a control object and the groupwise-int remedy and no older site, and that
the groupwise-int profile stages its 96 sites exactly. `NINFER_QWEN3_8_27B_LORA_VOCABULARY` names an
adapter that trains only `lm_head` and `embed_tokens`, for example `make_synthetic_lora.py --kind
random --rank 12 --sites output_head token_embedding`, which the converter pads to rank 16. With it,
layer 2b checks that the Q6-endpoint profile refuses a vocabulary object with the remedy, that both
W8-endpoint profiles stage exactly the two sites, padding included, and, beside the all-linear
adapter, that the union profile holds every served site and restaging leaves no residue. Layer 3
applies both vocabulary deltas in `tools/reference/qwen3_8_27b`
(`tests/targets/qwen3_8_27b/test_lora_reference.py`).

Layer 4 exists because the coverage claim that used to stand here was false. It read: a zero adapter
reproduces the base byte-identically while a dense adapter diverges, therefore "the correction is
applied where it should be." It does not follow. A correction that is *suppressed* is
indistinguishable from one that is *zero*, so the zero arm can never detect a missing application;
and the dense arm only requires the delta to land somewhere, which the decode path satisfied on its
own. A defect that suppressed the adapter through all of prefill passed every LoRA test in the tree.

Two properties of layer 4 matter, and both were established by disabling the fix and re-running:

- **One greedy token, not a completion.** The first token is the argmax of the logits the prefill
  chunk produced, so it moves only if prefill itself ran adapted. Comparing a long completion does
  not work: the decode steps diverge on their own and mask the defect.
- **A trained adapter, not a synthetic one.** The `random` tier is unstructured noise; measured on
  the real artifact it does not move a confident argmax at all, so it cannot serve as a behavioural
  probe. Its numerics are already covered by layer 1. Only an adapter with a learned behaviour
  gives the first token a direction to move in.

The zero arm uses the same rank and site inventory as the trained arm so this test does not conflate
adapter application with union-profile normalization. A zero-step external PEFT adapter converted
through the normal path satisfies this, and `make_synthetic_lora.py --sites` generates a matching
synthetic when needed.

Every check in layer 4 was confirmed by reverting the code it guards and observing the failure;
each is written so the arm that fires is the arm that matters. Three properties turned out to be
load-bearing, and each is a way an earlier version of this test would have passed while broken:

- **Retire lanes at different rounds.** The ingress is filled over a compact `row` index into the
  active lane list. While that list is `{0,1,2,3}` the row equals the lane id, so indexing by the
  wrong one is invisible; four equal-length requests prove nothing. Staggered output lengths make
  the sets diverge.
- **Give each reuse direction its own prompt.** `allow_prefix_reuse` gates only whether a request
  *consumes* reuse, not whether it leaves a prefix behind, so an arm that shares a prompt with an
  earlier same-adapter request will reuse legitimately and look like a leak.
- **Restore into a lane that did not produce the image.** The producing lane already carries the
  right adapter, so restoring into it passes whether or not the identity was persisted.

What that coverage found, beyond the prefill defect it was written for:

| Defect | Symptom | Cause |
|---|---|---|
| Vision × LoRA use-after-reset | `cudaErrorIllegalAddress` in the GDN recurrent kernel on any adapted multimodal request | `bind_uniform_adapter` allocated the selector from the shared arena, then the Vision encode reset that arena when it finished an item, leaving the bank indexed by whatever later allocation reused those bytes |
| Slot restore loses adapter identity | a base request reusing adapter-encoded KV after a restore | `SnapshotSession` had no adapter field; the restored lane kept its previous occupant's value |
| Unreserved selector in the workspace plan | `std::bad_alloc` on every adapted request at long context and one lane, while base succeeded | the plan reserved LoRA *scratch* but not the per-chunk selector; 256 bytes after alignment, against a capacity fitted exactly to the plan |

The last one is the reason layer 4 builds a second, deliberately minimal Engine. With several lanes
or Vision enabled the decode stages dominate the workspace peak and leave prefill enough slack to
absorb an unreserved allocation; only at one lane with no Vision is text prefill itself the peak.
That configuration is also the product default, so the defect affected the most ordinary way to run
an adapter at long context.

The reference-binding defect that once blocked layer 3 is fixed:
`tools/reference/qwen3_8_27b/bindings.py:276` and `:314` now read `W8`, matching
`WeightsProfile::GroupwiseIntW8Endpoints`.

## 11. External training handoff

NInfer contains no adapter-training driver, dataset mixer, reward probe, or corpus, and its
conversion/runtime paths have no training dependency. The optional parity evaluator can load an
external producer's NF4 model to compare behavior, but does not train it. LoRA and GRPO training,
data mixing, the Qwen3.8-27B target profile, dataset provenance, and `training_report.json` are
outside this repository.

The handoff consumed here is a standard PEFT adapter directory containing `adapter_config.json` and
`adapter_model.safetensors`. `tools/convert/qwen3_8_27b/convert_lora.py` owns compatibility
validation, rejection of unsupported modules, query/gate de-interleave, scale folding, and BF16
`.lora.ninfer` materialization. NInfer neither trains nor merges the adapter.

An adapter trained against the BF16 checkpoint or another quantization of it corrects weights
the engine does not serve. `tools/convert/qwen3_8_27b/export_training_base.py` therefore writes
the artifact's text model (token embedding, 64 decoder layers, final norm and `lm_head`) as a
quantized checkpoint under Hugging Face names, so an adapter that trains `embed_tokens` or `lm_head`
corrects the tables the engine serves. It holds the integer codes and FP16 group scales of every
linear, the directly stored tensors in their stored dtype, the checkpoint's `config.json`, the
artifact's frontend resources, and a `groupwise_int.json` manifest that records the source
artifact's SHA-256. The module docstring specifies the code planes and the decode
`bf16(fp32(code) * fp32(scale))`. A trainer that follows it computes on the weights
`tools/reference/qwen3_8_27b` decodes, bit for bit
(`tests/targets/qwen3_8_27b/test_export_training_base.py`).

## 12. Delivery evidence

| Layer | Gate | Status |
|---|---|---|
| Converter | `make_synthetic_lora.py` and `convert_lora.py`; inventory/value/rejection tests | **done** |
| Op | `ops::lora_delta_add` against the independent oracle, tiers 1/2/3 | **done** |
| Engine | ingress, resident bank, correction points, prefix/lane/slot isolation | **done** |
| Product | CLI and serving routes, `/v1/models`, per-request model selection | **done** |
| PEFT seam | external zero-step and trained PEFT directories convert and execute | **done** |
| Reference | direct-PEFT reference path agrees with the engine and exposed the prefill defect | **done** |

Synthetic/runtime evidence, on the real 18.2 GB `groupwise-int` artifact with three adapters
resident:

- a converted `.lora.ninfer` whose `B` is exactly zero is loaded, banked and executed, and its
  greedy output is **byte-identical** to the base — the zero-cost and correctness floor;
- the same run with a dense random adapter **diverges**, so the correction reaches execution —
  note that this does *not* establish it reaches every phase, which is the inference that
  concealed the prefill defect for two phases; see §10;
- with three adapters registered, a request naming no adapter and a request naming the zero
  adapter both reproduce the base output exactly, while bank index 2 diverges — the banked stride
  addressing is correct;
- unregistered name, foreign artifact identity, duplicate name and malformed adapter artifact each
  fail with a specific message;
- `ctest`: 92/92, including `ninfer_qwen3_8_27b_prefix_real_test` against the real artifact.

The external PEFT seam was checked with both zero-step and trained adapters. PEFT emits
`base_model.model.model.layers.N.<module>.lora_{A,B}.weight`, which the converter accepts. A
zero-step adapter converted to 272 objects / 33,554,432 parameters and reproduced the base output
**byte-identically** through the engine. A trained adapter converted to the same inventory and
**changed greedy output** where the base and zero adapter agreed exactly.

Serving evidence, one process, three model ids, no reload between requests:

- `/v1/models` lists `qwen3.8-27b`, `qwen3.8-27b-math`, `qwen3.8-27b-zero`;
- `/v1/chat/completions` with `qwen3.8-27b-zero` is byte-identical to the base, `qwen3.8-27b-math`
  diverges, and the two interleave in one process — hot swap with no reload;
- `/v1/responses` routes identically, and `/v1/models/{id}` answers 200 for an adapter;
- an unknown `model` returns 404 `model_not_found` with `param: "model"` on chat, responses and
  `/v1/models/{id}`;
- `/v1/messages` still accepts an arbitrary Claude model name and echoes it — the Anthropic
  contract is unchanged — while an adapter id routes to that adapter.

Adapters with different supported site sets and ranks are normalized into the pool's union profile
at its maximum rank. `--lora-rank` caps that ceiling when admitting a wider adapter would be too
expensive (§6.8).

### Base-quantization mismatch — measured, then refuted

The behavioural non-transfer recorded below was real, reproducible, and **not** caused by the
base-quantization mismatch. It was an engine defect: prefill never bound the selected adapter. The
measurement and its refutation are both kept here, because the mismatch is still a genuine property
of the external-producer/runtime handoff and the false attribution is the reason the defect survived
a green test suite. **Skip to "What it actually was" for the conclusion.**

An adapter is fitted with the frozen base held at bitsandbytes NF4 but served on top of the
`groupwise-int` artifact. The external producer's `training_report.json` records an `nf4` frozen
base at blocksize 64 with **double-quantized scales** (nested blocksize 256) and BF16 compute. The
served base uses symmetric uniform codes against exactly-stored FP16 scales at the same group size,
and is **Q5 at four of the six sites** — finer than NF4 — and Q4 at query and key. `q_proj`
straddles both, its query half served from a Q4 matrix and its output-gate half from a Q5 one. Neither
the PEFT config nor the model config carries the producer's frozen-base quantization.

`tools/parity/qwen3_8_27b/lora_transfer.py` measured the 120-step math adapter over 60 held-out
prompts at a 48-token greedy budget, with the prompt surface verified identical on both runners
(75 prompt tokens each, matching `enable_thinking=False`):

| Arm | Opens a reasoning block | Replies identical to its own base |
|---|---:|---:|
| `groupwise-int`, no adapter | 0% | — |
| `groupwise-int` + adapter | **0%** | 40.0% |
| NF4, no adapter | 0% | — |
| NF4 + adapter | **100%** | 0.0% |

The adapter was trained on chain-of-thought solutions, so emitting `<think>` is its single most
salient learned behaviour. On the base it was fitted against it did so on every prompt. On the base
it is served on it never did, and left 40% of replies byte-identical to no adapter at all. The
effect did not transfer.

That 40% figure is the tell, and it was misread at the time. A perturbation large enough to suppress
the adapter's most salient behaviour on every prompt should not leave two replies in five *exactly*
unchanged. Partial application explains both numbers at once; a base difference explains neither
cleanly.

Three confounds were eliminated before accepting this. The prompt is identical on both paths. The
adapter is verifiably attached on both, with 128 `lora_A` modules and a maximum next-token logit
change of 8.34 on the NF4 path. And NInfer neither hides reasoning in a separate response field —
the message carries only `content` and `role` — nor suppresses the token, as no logit banning
exists anywhere in `src/ops` or `src/targets`; thinking affects prompt construction only.

Measured relative Frobenius error against the true BF16 weight, at four sites:

| site | `e_g` served | `e_n` trained-on | `E = Q_g - Q_n` | `BA` |
|---|---:|---:|---:|---:|
| layer 3 attention/output | 0.0525 | 0.0937 | 0.1073 | 0.0079 |
| layer 3 mlp/down | 0.0508 | 0.0923 | 0.1055 | 0.0069 |
| layer 63 attention/output | 0.0573 | 0.0965 | 0.1119 | 0.0089 |
| layer 63 mlp/down | 0.0546 | 0.0946 | 0.1091 | 0.0101 |

The served base is about 1.8x **more** accurate than the base the adapter was fitted against —
these are Q5 sites, and 5-bit uniform with exact FP16 scales beats 4-bit NF4 with double-quantized
scales. The two errors are orthogonal: sqrt(0.0525^2 + 0.0937^2) = 0.1074 against a measured
0.1073. The unmodeled perturbation is roughly 13x the adapter's own norm.

A mechanism consistent with the norm table is that the adapter partly learned to compensate the
specific quantization error of its own frozen base, and that emitting a reasoning block is a
near-threshold first-token decision a base difference can flip. That was the working hypothesis, and
it was wrong.

#### What settled it

Three confounds had been eliminated — prompt equality, adapter attachment on the NF4 path, and the
absence of any reasoning-token suppression in `src/ops` or `src/targets`. A fourth had not: an error
anywhere between the PEFT checkpoint and the applied delta produces the same observation. Two
independent checks closed it, in the order that isolates the most code:

1. **Converter** (`scale·B@A` from the PEFT directory against the artifact's `lora_a`/`lora_b`
   product, every site of an attention layer and a GDN layer): all sites match at a relative error
   of 0.0016–0.0022, which is BF16 rounding. The scale fold, the `B` orientation and the `q_proj`
   de-interleave are all correct.
2. **Layer 3 of §10** — a reference LoRA path (`tools/reference/qwen3_8_27b/lora.py`) that reads
   the **PEFT directory directly**, so a converter fault cannot be inherited, applied at the same four
   correction points on the same `groupwise-int` base. Result: `ref_base` opens 0/3 reasoning
   blocks, matching NInfer's base, and `ref_adapter` opens **3/3**, matching the NF4 path
   character-for-character.

The adapter therefore transfers across the base-quantization difference perfectly well. The
`groupwise-int` base reproduces the trained behaviour when the delta is actually applied. NInfer was
not applying it.

#### What it actually was

`TextContext::set_adapter` — the setter for the scalar bank selector that prefill reads through
`bind_uniform_adapter` — **had no caller anywhere in the tree**. `uniform_adapter_` therefore kept
its initializer of `-1`, `bind_uniform_adapter` returned early leaving `active_adapters_` null, and
every call of the former `lora_apply` on the prefill path was suppressed. The batched decode paths
were unaffected because they bind a per-row adapter vector through `set_active_adapters`, which was
wired correctly.

Every prompt was thus encoded entirely on base weights, and only the committed decode steps carried
the delta. That accounts for the whole observation: the first token — the argmax of logits the
prefill chunk produced — was always the base's token, so `<think>` was never emitted; and on
prompts where the base's own continuation was stable the adapted decode steps changed nothing
either, leaving 40% of replies byte-identical.

The fix routes the sequence's adapter through `PrefillContext` into `configure_text_card`, the
single configuration point shared by text prefill, multimodal prefill and the MTP bridge, alongside
sampling and the linear-state slots. After it, the engine matches the reference exactly: base 0/3,
adapter 3/3, with an opening character-identical to both the reference and the NF4 path, and 0%
rather than 40% of replies byte-identical to base.

#### Consequences

- **The mismatch remedies were dropped for generative adapters.** Two routes were costed here:
  retraining on a `groupwise-int`-derived checkpoint (measured at a 12% residual reduction,
  already rejected) and holding the artifact's codes and FP16 scales in the training loop. Both
  existed only to remedy a non-transfer that does not exist for generation. Embedding adapters are
  different: their head reads one raw hidden state. Over 16 texts of 25–775 tokens, the NF4
  base's final-norm state at the pooling token reached a minimum cosine of 0.57–0.71 (mean
  0.74–0.83) to the reference evaluator's on the artifact. A PCA head fitted on NF4 states
  produced vectors with a cosine near 0 to the engine's. The training-base export (§11) is the
  second route, taken for that case: on it the same states reach a minimum of 0.9965, the
  trainer's own packing-noise floor.
- **The norm table stands.** The served base really is about 1.8x more accurate than the base the
  adapter was fitted against, and the two errors really are orthogonal. That difference is simply
  not large enough to matter behaviourally, which is now a measured result rather than an estimate.
- **The verification gap was the real defect.** §10's claim that a zero adapter reproducing the
  base byte-identically "proves the correction is applied where it should be" was false: a suppressed
  correction and a zero correction are indistinguishable by that test. Every LoRA test in the tree
  passed throughout. See §10 for the gate that now covers it.

One caveat on scope: this was one adapter, one task and one 48-token budget. It establishes that the
behaviour transfers, not that downstream task quality is unaffected by the base difference.

## 13. Open decisions

1. **NVFP4-only exclusions (§3).** The groupwise-int profiles serve every text decoder linear, and
   the W8-endpoint profiles (groupwise-int and NVFP4) serve both vocabulary endpoints. The NVFP4
   profile refuses `in_proj_qkv`, `in_proj_z`, `gate_proj`, `up_proj`, `in_proj_a` and `in_proj_b`
   at discovery. The INT8 route of the LoRA `linear_swiglu` spills 32 bytes of stack per thread, and
   the 64-column small-T LoRA instantiations of the attention and GDN input projections spill 56
   bytes (§8). The second keeps a full 1,024-column A16 decision question pass at about +22 % on
   those two projections.
2. **Unbounded pool, bounded slots.** Resolved 2026-08-30. `kMaximumLoraAdapters` is gone. The pool
   is whatever `--lora-dir` contains; `--lora-slots` (default 2) bounds device residency and LRU
   swapping fills it. See §6.8.
3. **One union profile per bank.** Resolved 2026-08-30, reversing the original decision. Adapters
   with differing site sets and ranks are normalized into the union of the pool's sites at the
   pool's maximum rank, zero-padded, rather than rejected — the rank and every slot stride stay
   kernel constants either way, and rejection would have made a directory of independently trained
   adapters unusable. Both the slabs and the workspace use the widest rank in the pool (§8).
   `--lora-rank` caps the ceiling for anyone who would rather reject an outlier than pay for it.
4. **MTP acceptance-rate degradation (§6.7)** is accepted and documented rather than fixed. The
   draft does read the adapted embedding and output head when an adapter trains them.
5. **Anthropic endpoint (§7)** resolves registered adapter names and otherwise falls through to
   base, preserving its documented permissive contract.
6. **Synthetic fixture rank**: `r=16, alpha=32` for realism and scale-fold coverage, with a fast
   `r=8` variant for the Op tests.

## 14. Risks

| Risk | Mitigation |
|---|---|
| Prefix-reuse leakage across adapters produces silently wrong output | §6.6 is a correctness requirement, covered in both directions by layer 4 with a live positive control, not an optimization |
| 144 correction calls per decode step (192 with the GDN input sites, 256 with gate/up, 304 with the GDN control sites), each a shrink launch ahead of its projection, erode decode throughput more than projected | measured before accepting the runtime path; the attention projection's four sites share one shrink launch to bound this |
| Adapter trained on excluded modules is silently ignored | `convert_lora.py` hard-rejects rather than dropping |
| Base-model performance regresses for users who do not use adapters | topology is unchanged when `lora_slots == 0`; asserted by the base-route tests |
| A slot swap corrupts a generating lane's state | a slot is pinned while any lane in `Prefilling`/`Active`/`Pending` names it, and admission refuses rather than displacing (§6.8) |
| A restored continuation is replayed against the wrong adapter after the directory changes | identity is the artifact's SHA-256, not a pool position; an adapter that has left the directory fails to resolve and the image is refused (§6.6) |
| A large pool thrashes its slots | `/telemetry` and the throughput record expose swaps, their time, and slot waits; `--lora-slots` up to `--max-concurrency` removes admission stalls |
