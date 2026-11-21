# Inkling2 family runtime: design (2026-11-21, temporary)

Delete this plan when the Inkling2 Program has landed and its stable parts are in the maintainer
docs (`concurrent-inference-architecture.md`, `paged-kv-cache.md`, `inkling-2-mini-model.md`).

## Ownership

| Layer | Path | Owns |
|---|---|---|
| Family (identity-free) | `src/targets/inkling2` | tokenizer, template and output semantics (`impl/frontend`, ink/frontend); the visit schedule as data; `SequencePlanner/SequencePlan/RequestPlan/Program<Variant>`; Text, Vision and DSpark schedules; lane state transactions; continuation-image codec; workspace composition; CUDA Graph capture and replay; startup features |
| Package | `src/targets/inkling2_mini` | identity `inkling-2-mini/native`, `WeightsProfile`, constexpr config, binder, `LoadedModel`, the populated model view, and three leaf families: **attention projection** (grouped q/k/v/r/gate/sink and k/v tap projections, o_proj), **loop controller** (message blend for core passes 2 and 3), **post-mixer** (router plus block-scaled experts, NVFP4 for layers 0–19 and MXFP8 for 20–23) |
| Ops | `src/ops` | every kernel; the family calls the Op contracts through the package leaves |
| Executor | `src/runtime/engine` | unchanged scheduling; family types come from `Package` aliases, and Qwen-only paths are compiled only for packages that declare them |

The Qwen3.8 family shares no type or state with Inkling2. Code both families need lives in
`src/core` or `src/runtime`. `RetainedSessionSnapshot` moved to the runtime contract in this round.
`src/core` already owns the physical containers the Program composes directly: `PagedKVPool` and
`PagedKVAllocation` (codec pages, logical export and import) for the 8 global visits, and
`CyclicKVCache` (lane export and import) for the 40 sliding rings. Qwen's multi-layer
`PagedKVCache` wrapper stays Qwen's.

## Visit schedule as data

The schedule is `constexpr std::array<Visit, 48>`: prelude layers 0–5 (pass 0), core layers 6–17
three times (passes 0, 1 and 2), then coda layers 18–23. Each `Visit` records `layer`, `pass`,
`global` (layers 5, 11, 17 and 23), `sliding_slot` (0–39) or `global_slot` (0–7), `conv_slot` (0–47),
`starts_block` (`layer % 6 == 0`), `restarts_pass` (core start, passes 1 and 2) and `controlled`
(core, pass > 0). The counts are static-asserted: 40 sliding, 8 global, 4 attention-residual blocks
at most, and a 7-slab stack (5 stack slabs plus 2 bank slabs). DSpark taps the running partial at the
start of visits 5, 23 and 41 (the outputs of visits 4, 22 and 40) and the final normed hidden,
which is not a visit output. These are vLLM's `aux_hidden_state_layers` `[5, 23, 41, 48]`.

`docs/maintainer/inkling-2-mini-model.md` (sections 3, 4 and 7) is the math authority. The
schedule facts the Program relies on:

- the short convolutions act on the attention output and the MoE output, not on the sublayer
  inputs;
- at visits 18 and 30, `(B, P)` resets to the prelude state saved at visit 6. Layer 6's
  attention input is the FP32 prelude mix, computed once and reused by both passes. The message
  bank becomes `[c^(p-1), P^(p-1)]`, and blocks from passes 0 and 1 never reach the coda;
- every visit of passes 1 and 2 does one AttnRes message read over that two-source bank with four
  FP32 queries `(q, k, v, mlp) = (cross_pass[2j], kv[2j], kv[2j+1], cross_pass[2j+1])`,
  `j = layer - 6`. Values are normalized and no norm weight is applied;
- in those passes the attention-input read stays FP32 and unnormed. A sliding layer's one mix is
  the destination of all three q/k/v controllers, so its k and v inputs differ and it projects
  them as a global layer does. The controller applies the sublayer's own norm weight (`attn_norm`,
  `q/k/v_input_norm` or `mlp_norm`) after the unfused FP32 blend.

## Per-lane state

| State | Shape | Bytes per lane |
|---|---|---:|
| Sliding rings, one per sliding visit | `CyclicKVCache`: 40 layers, capacity 1032 (a query reads the last 1023 positions plus itself, + 8 verify columns), padded 1152, 8 heads × 128, BF16 K and V | 188,743,680 (180 MiB) |
| Conv states, 48 visits × {K 1024, V 1024, attention output 2304, MoE output 2304} | BF16 `[C,3]` inputs (1.83 MiB) × 9 slots per lane (1 committed + 8 verify snapshots). Global K/V streams hold the dynamic conv's inputs; its per-token taps carry no state | 17,252,352 |
| Global KV, 8 global visits | shared paged pool, 64-token pages, startup codec (BF16, INT8 or rk*) | per token: 32 KiB BF16, 8.5 KiB rk4v4 |
| DSpark context (when enabled) | 2 local drafter layers (ring 1024 + 8) + 1 global drafter layer (paged backend pool) + 4 tapped features of the newest committed token | 9.0 MiB + 4 KiB/token (BF16) |

A committed conv state is a slot index per lane. A verify round writes the state after each
column into the lane's slots `[base, base+W)`, and commit makes slot `base+accepted-1` the
committed slot with no copy. The rings need no rollback: position `p` lives at `p % 1032`, a
round writes at most 8 columns, and the 1024 rows that any later query reads are never
overwritten (see the `relative_attention.h` contract). Global KV rolls back by frontier, as in
Qwen. The attention-residual stack, the messages and the block bank are per-token workspace, not
lane state: each core pass reads the previous pass's blocks of the same token.

## Prefill, decode, verify

- **Chunked prefill**: one lane per call (`B=1`), chunks of 2048 tokens aligned to the 64-token
  page. Each chunk runs the 48 visits in order. A sliding visit wider than 8 columns also gets
  the transient displaced-row pair `[1024,W]` that the attention Op requires. One pair is reused
  by every visit. The chunk splits at prompt boundaries so that boundary captures fall on chunk
  ends. The final column reads the FP32 unembed, the softcap at 30 and the sampler over the 200058
  real tokens.
- **Decode round**: one compact batch of `B ≤ 8` lanes, `W=1`, with selectors `[B]` into rings,
  conv slots and page tables.
- **DSpark verify**: `W=8` (the root token plus 7 drafts). The drafter proposes from the tapped
  features and its context KV, and the target verifies all 8 columns in one round. Commit advances
  the global-KV frontier and the ring frontier, remaps the conv slot, and appends the accepted
  columns' features to the drafter's context. Probabilistic acceptance uses the shared
  speculative Ops, as in Qwen.
- **CUDA Graphs**: one family of graphs per mode (ordinary and verify), one per batch size `B`,
  and one per global-attention envelope class, like Qwen's `GraphExecutionProfile`. The ring
  envelope is fixed. Only the 8 global visits grow with the frontier. Positions, selectors and
  slot indices are device tensors that are rewritten before each replay. Prefill is not captured.
- **Weight prefetch**: decode and verify spans stage each attention projection's BF16 weights
  into L2 during the latency-bound kernels before it, which leave DRAM idle. The input projection
  (39.6 MB) overlaps the visit's residual reads and blends. The output projection (14.2 MB)
  overlaps the convs and attention. The primitive is `core/l2_prefetch`: `prefetch.global.L2` per
  128-byte line from 3 CTAs. The package leaf names the bytes
  (`Variant::prefetch_attention_input/output`), and the Program forks each kind onto its own
  highest-priority side stream, which joins once per span. On an RTX 4090 (rk4v4, 4k prompt, 256
  tokens, SM clock about 2640 MHz) B=1 went from 8.18 to 7.66 ms per token and B=3 from 11.77 to
  11.32 ms per round. The concurrent DRAM traffic slows the blend, AttnRes and attention kernels,
  and that offsets part of the gain. The experts and the unembed get no prefetch: the experts are
  known only after routing, and the unembed (926 MB) does not fit in L2.

## Prefix checkpoints and continuation images

Implemented in `impl/runtime/continuation_image.h` (codec, format version 1) and the retention
section of `impl/runtime/program.h`. An image at frontier `F` holds three segments:

- `main.lane`: per sliding visit, the K then V BF16 rows of absolute positions `[F-n,F)` with
  `n = min(F, sliding_window)`, independent of the physical ring slot; then the committed conv
  slot of each visit's 4 streams (`lane_state_bytes(F)`);
- `main.global_kv.kv` (descriptor) and one `main.global_kv.pNNN` segment per PageMajor plane, so
  content-addressed chunking shares the page prefix across images;
- an optional `checkpoint.lane`. A DSpark segment arrives with the drafter.

The compatibility key is the model and weights identity, the artifact fingerprint, the KV codec,
page tokens, the sliding window, ring rows, sliding/global visit counts, KV heads, head dim, conv
bytes, the token domain and the DSpark flag.

The rings cannot rewind, so a resident lane has exactly two reusable depths. `AppendAtFrontier`
applies when the prompt continues the ledger at `execution_frontier`. `RestoreTurnCheckpoint`
applies at the turn checkpoint. Anything else is a `FullReset`. The turn checkpoint is taken at
the prompt end of a reusable request: the last prefill chunk ends with an asynchronous copy of the
lane state on `checkpoint_stream` into a per-lane pinned buffer, conv slots first, then the ring
rows. Decode waits on the conv event before its first step, and on the ring event only once
`execution_frontier >= checkpoint.frontier + (ring_rows - sliding_window)`, the first step that
overwrites a checkpointed ring row. The KV pages below the frontier stay resident. This is Qwen's
`HostTurnCheckpoint` with ring images in place of GDN state. There is no per-lane device
checkpoint slot: 180 MiB per lane would cost about 20k tokens of rk4v4 KV per lane. A restore
trims the pages to the checkpoint, copies the ring rows and conv slots back, and installs the conv
state into the committed slot. On the decode bench (RTX 4090, rk4v4, 4k prompt, 256 tokens) the
checkpoint costs nothing measurable: B=1 8.63 ms/token without and 8.60 with prefix reuse, B=3
12.28 and 12.29 ms/round.

Boundary aliases are `@stable/inkling2/v1/<sha256>` over the compatibility key and the prompt
prefix. The publish boundary is the end of the reasoning-effort block (`PromptBoundary::publish`),
the prompt end publishes and rewrites the frontier, and the last 8 message boundaries are
lookup-only. Prefill chunks end at capture frontiers, where `build_image` exports a prefix-only
image. A finished reusable request leaves its lane retained, pages trimmed to
`execution_frontier`; the ledger also holds the sampled but unexecuted last token. A slot snapshot
is the `ninfer/inkling2/session-snapshot` header, the binding and the encoded continuation image.

## Executor, registry and build composition

- **Package traits**: `supports_decisions` and `supports_lora` are `static constexpr` on every
  Package. The executor gates every decision and LoRA call and type with `if constexpr`. A
  non-supporting package gets a `std::monostate` decision prompt type and the base adapter scope.
  It needs no stub methods, so the 35B package's `attach_lora` rejecter is gone.
- **Types**: the executor reads `PreparedPrompt`, `OutputSession`, `PublishedOutput`,
  `DecodedContinuation`, `CapturedContinuation` and `PromptBoundaryAlias` from `Package`, plus
  `DecisionPrompt` and `DecisionOutcome` when decisions are supported. Engine keeps one
  `std::variant` over the compiled families' prepared prompts (a family tag, not a target tag).
- **Registry**: `Inkling2MiniInstance` holds `LoadedInkling2Mini` (loaded model and frontend), the
  KV capacity resolution, request memory, capacity and the Program, like the Qwen instances, and
  `construct_registered` builds it. Every registered instance is executable.
- **Build**: `NINFER_BUILD_INKLING2_MINI` defaults to OFF. Any non-empty package subset is valid.
  The Qwen3.8 family sources compile only when a Qwen package is on, and the Inkling2 family only
  with Inkling.

## Capacity and memory on 24 GB

- **Weights**: text 18.89 GB, DSpark 0.64 GB, Vision 0.64 GB, 20.16 GB (18.78 GiB) in total.
  Frontend resources stay on the host.
- **Budget**: the card has 25.76 GB. After a CUDA context of about 0.45 GB, about 5.1 GB remains.
- **Budget at B=1**: rings and conv 0.21 GB, workspace about 0.8 GB (the measured number comes
  from the Op workspace queries once they exist), global KV for 262,144 tokens at rk4v4 2.28 GB.
  About 1.8 GB is left over. Each further lane costs 0.21 GB of fixed state.
- **Embedding residency: device.** The native 262k context fits with every region resident.
  Moving the table to pinned host memory buys about 0.93 GB, roughly 110k more rk4v4 tokens. It
  needs mapped-host placement in the materializer and is worth it only for contexts beyond 262k.
  `embedding_rmsnorm` already accepts a mapped table, so this stays a pure residency change.
- **Capacity curve**: the minimum reservation is the fixed per-lane state for
  `max_concurrency` lanes, the workspace and the graph allowance. Each additional page group adds
  8 global visits of codec pages, plus the drafter's global layer when DSpark is on. Request
  memory holds Vision and the prefill displaced rows. The KV page entitlement counts global
  visits only.

## Qualification

Chunked prefill changes BF16 roundings, router choices and NVFP4 scales, and the 48 visits
amplify them. Under A4, FP32 chunked-vs-one-call KL on prompt positions is as large as A4 vs A16.
Program-vs-oracle criteria are therefore distributional and measured on teacher-forced
continuation positions, not prompt positions. Per-Op checks stay against the independent oracle
at real shapes.

## Op interfaces the runtime needs (against the merged headers, 525eae7c)

Bound views already match these Ops: `short_conv` `weight` ne `[4,C]` (`c*4+j`, oldest tap
first), `dynamic_short_conv` `static_taps` ne `[C,4]` (`l*C+c`, lag 0 current),
`relative_attention` scales ne `[128,24]`/`[16,24]` and `proj` ne `[1024,16]`,
`sigmoid_top8_router` BF16 `[128,2304]` plus FP32 bias, `ExpertBank` NVFP4 and MXFP8 planes,
`attn_input_proj` (with taps), `linear` o_proj `[2304,3072]`, `linear_fp32` unembed,
`embedding_rmsnorm`, `tanh_softcap` and the FP32-logit sampler.

The artifact keeps one tensor per checkpoint name, and the mixer Ops take them as stored
(3d667678):

- **`loop_message_blend`** takes a span of up to four `LoopMessageBlendStream`s, each with its
  own `down`, `gain`, `forget` and `norm_weight`; `dest` and `norm_weight` may be shared. The
  attention streams (S=3) and the mlp stream (S=1) remain separate calls, because the MLP input
  exists only after attention.
- **`block_attention_residual`** takes `norm_weights` as Q separate tensors (empty for an FP32
  output), so the global attention-input read passes `q/k/v_input_norm` directly.
- **Message queries**: a visit's four queries are rows `cross_pass[2j], kv[2j], kv[2j+1],
  cross_pass[2j+1]` of two tensors, so no single `[D,4]` view exists. Two Q=2 reads (the `kv` row
  pair, then the `cross_pass` pair) write adjacent slabs of one `[D,T,4]` message buffer (out slabs
  may be spaced wider than T), giving stream order `(k, v, q, mlp)`. The attention blend consumes
  slabs 0–2 and the mlp blend slab 3.
- **eps**: every read passes source `eps = 1e-6`, including the message and prelude-destination
  reads, as vLLM does (`nvidia/loop.py:228-236,362-370`, `ops/attn_res.py:244-253`).

Missing:

- DSpark drafter Ops: RoPE attention over block plus context K/V, sliding context for drafter
  layers 0 and 2, the 9216 SiLU MLP, the Markov head GRU and folded bias, and the `fuse_weight`
  softmax tap mix.
- Vision tower Ops: interleaved 2D-RoPE bidirectional attention, `ln_pre`/LayerNorm with bias,
  exact GELU MLP, bilinear position-embedding resize, 2×2 merge and projector.
- A frontier-trimmed ring export. Core `export_cyclic_kv_lane` exports the whole padded lane
  (180 MiB), which is canonical only because the ring capacity is part of the compatibility key.
