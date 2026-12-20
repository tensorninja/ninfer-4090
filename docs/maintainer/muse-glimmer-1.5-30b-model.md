# Muse Glimmer 1.5 30B model reference

This reference covers the mathematics of Meta's Muse Glimmer 1.5 30B INT4 QAT checkpoint and its
INT4 DFlash-2 assistant: dimensions, state, the trained quantization recipe, DFlash-2 and Vision
semantics, how the family runtime realizes them, and how the Program was qualified. The storage
contract (object inventory, conversion, binding) is in
[`muse-glimmer-1.5-30b-artifact.md`](muse-glimmer-1.5-30b-artifact.md). Measured speed is in
[`performance.md`](../performance.md#muse_glimmer_1_5_30b).

## 1. Identity

| Field | Value |
|---|---|
| Registered identity | `muse-glimmer-1.5-30b/int4` |
| Target checkpoint | `meta-models/Muse-Glimmer-1.5-30B-INT4` at `a40eef96` |
| Assistant checkpoint | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` at `1966a87a` |
| Semantics source | Transformers `muse_glimmer` and `muse_glimmer_assistant` at `be298fb8`, Meta's `qat_quantization_spec.json` and `packed_quant_config.json`, and Meta's ExecuTorch runtime model (`examples/models/muse-glimmer` at `3c0b0e2a`) |
| FP32 oracle | `tools/reference/muse_glimmer_1_5_30b` |
| Family / package | `src/targets/muse_glimmer` / `src/targets/muse_glimmer_1_5_30b` |

The model is a dense decoder trained with quantization in the loop. The INT4 weights, the per-token
INT8 activations and the 4-bit global KV are the trained model, not a compression of a BF16 model.
The public BF16 release is a different training outcome and is not a reference for this artifact.
Unsloth's GGUF is an approximate conversion of the same QAT weights and serves only as a
throughput comparison.

## 2. Dimensions

### 2.1 Text decoder

| Quantity | Value |
|---|---|
| Layers | 52 |
| Hidden `H` | 6,656 |
| SwiGLU intermediate `F` | 19,968 |
| Query heads / KV heads / head dimension | 32 / 2 / 128 (group 16) |
| Gate projection | `[4096, H]`, one sigmoid gate per query element |
| Layer types | `i % 4 == 3` global, NoPE (13 layers: 3, 7, ..., 51); otherwise sliding window, RoPE (39 layers) |
| Sliding window | a query at `q` reads keys `k` with `q - k < 2048` (2,047 past keys and itself) |
| RoPE | θ = 500,000, half-split (`rotate_half`) rows |
| Vocabulary | 202,048, untied embedding and output head |
| Special tokens | BOS 200000; EOS 200001 `<|end_of_text|>` and 200008 `<|eot|>`; `<|eom|>` 200007; pad 200018; image 200092; video 200091 |
| Context | 262,144 by default, `--max-context` up to 1,048,576 |

### 2.2 DFlash-2 assistant

Five layers with hidden 6,656 and FFN 19,968, 32 query heads, **8** KV heads, head dimension 128,
all sliding with a 2,048-position window, non-causal within the block, RoPE θ = 500,000. Block 16
(one anchor and 15 masks), mask token 201818, target taps after layers `[1, 13, 25, 37, 49]`,
two-tap dynamic convolution with group 16, candidate selector of rank 256 over the top 16 logits.

### 2.3 Vision

| Quantity | Value |
|---|---|
| Tower | 50 layers, width 1,536, 16 heads, MLP 8,960 with exact GELU, LayerNorm ε 1e-5 |
| Patch | 14 pixels, temporal pairs (`3·2·14·14 = 1176` inputs per patch), 2×2 merge |
| Attention | full over one temporal group at layers 3, 7, ..., 47 and 49; 32×32-patch windows elsewhere |
| Positions | learned 32×32 table sampled bilinearly at each patch center; 2D RoPE θ = 10,000 on (x, y) |
| Adapter | `fc1 [4096, 6144]`, GELU, `fc2 [4096, 4096]`, GELU, projection `[H, 4096]`, weightless RMSNorm ε 1e-5 |
| Limits | 4,096 merged tokens per image; video at 2 fps, at most 600 frames, at most 256 merged tokens per temporal pair |

### 2.4 Memory

| Item | Bytes |
|---|---:|
| Text on the device (projections, norms, head) | 13,671,257,600 (12.73 GiB) |
| Token table, mapped host | 693,428,736 (0.65 GiB) |
| Assistant | 1,750,399,488 (1.63 GiB) |
| Vision weights | 1,655,198,720 (1.54 GiB) |
| Global KV, `fq4g32` | 4,160 per position (13 layers × K,V × 2 heads × 4 groups × 20 bytes); 1.016 GiB at 262,144, 4.063 GiB at 1,048,576 |
| Global KV, BF16 | 13,312 per position |
| Target sliding rings per lane | 78 MiB (39 layers × K,V × 2 heads × 2,048 × 128 × BF16) |
| Assistant context rings per lane | 40 MiB |

## 3. Decoder

Write `C(x, w, ε) = x · rsqrt(mean(x²) + ε) · s` with `s = BF16(1 + w)`: the centered RMSNorm.
The artifact stores the raw centered `w`, and every consumer rounds `1 + w` to BF16 itself. Meta's
ExecuTorch converter adds the center in BF16, and Meta's own GGUF stores `bf16(1 + w)` in all
6,656 elements; only Transformers keeps FP32 `1 + w`. The difference measured a16 KL 7.7e-4,
top-1 99.7%. The product is FP32 and the output is cast to BF16.

```text
x0  = RMSNorm(BF16(decode(embed[t])), ε 1e-5)          # weightless; the drafter uses the raw row
for each layer:
  h = C(x, w_in, 1e-5)
  a = Attention(h)
  x = x + C(a, w_post_attn, 1e-8)
  h = C(x, w_pre_ffn, 1e-5)
  x = x + C(down(silu(gate(h)) · up(h)), w_post_ffn, 1e-8)
z   = RMSNorm(x, ε 1e-5) · w_final                      # plain gain, not centered
logits = 20 · tanh(lm_head(z) · 0.19611613513818404 / 20)
```

Attention:

```text
q, k, v, g = q_proj(h), k_proj(h), v_proj(h), gate_proj(h)
q, k = per-head weightless RMSNorm (ε 1e-5)
q = BF16(q · 3.87)
sliding layers: RoPE(q, k, position)         global layers: no rotation
o = softmax(q·kᵀ / sqrt(128) + causal or window mask) · v      # GQA 32:2
a = o_proj(o · sigmoid(g))
```

Meta's runtime model states that the model was trained with an FP32 residual stream and runs with
a BF16 residual stream, FP32 norm gains and a single-rounding FP32 SwiGLU (`silu(g)·u` rounded
once). NInfer follows the BF16 residual stream and the single SwiGLU rounding.

## 4. Quantization semantics

### 4.1 Weights: `fractional_q4`, group 256

Every text and assistant matrix (418 target and 36 assistant matrices, embedding and head
included) stores 4-bit codes `q ∈ [0, 15]` (low nibble = even column) with an FP16 scale `s` and
an FP16 **fractional** offset `o` per row and 256 columns of K. The trained weight is
`BF16((q + o) · s)`, evaluated in FP32 and cast once. The artifact keeps every source nibble and
FP16 word, so the oracle decodes exactly what the trainer saw.

A projection evaluates the decomposition per group in FP32:
`Σ_g s_g · a_scale · (Σ_k q_k · a_k + o_g · Σ_k a_k)`. The integer dot and the activation-code sum
are exact; the float combination differs from the BF16-decoded matmul by reduction order, so the
route is qualified against the BF16-decoded oracle.

### 4.2 Target activations: per-token symmetric INT8

Every target projection input is quantized dynamically per token over its whole K:

| Site | Input |
|---|---|
| `q`, `k`, `v`, `gate` | after the input norm (one packing shared by the four) |
| `o_proj` | after `o · sigmoid(g)` |
| `gate`, `up` | after the pre-FFN norm (shared) |
| `down` | after SwiGLU |
| `lm_head` | after the final norm, before the output multiplier |

```text
scale = FP16(max(amax · FP32(1/127), 2^-24))
q     = clamp(rtne(x / scale), -127, 127)
```

The spec writes `amax/127`. PyTorch CUDA evaluates the scalar division as a multiply by the FP32
reciprocal, and Meta's ExecuTorch reference writes `* (1/127)`; a true division moves the last bit
for about 4% of inputs and can change the FP16 scale. The division `x / scale` is a true division
by the FP16 tensor scale. This profile holds in every phase (prefill, decode, verify, the head) at
every width. It is the model's semantics, not the repository's group-64 `AllowA8` prefill profile,
and it is not admitted through `LinearPolicy`.

The activation codec is coarse: amax/rms is 12 to 35 and the round trip errs 3 to 8% per site, so
a 0.4% perturbation upstream flips codes. Trained-profile BF16 against the same profile in FP32 is
mean KL 0.071, top-1 90%. Any route comparison must therefore use statistical criteria over a
corpus (Section 9), not per-logit tolerances.

### 4.3 Global KV: `fq4g32`

The 13 global layers store K after the Q/K norm and V after `v_proj` in Meta's trained codec, per
token, per KV head and per 32 elements of the head dimension:

```text
span   = hi - lo > 0 ? hi - lo : |hi|
scale  = FP16(max(span · FP32(1/15), 2^-24))
offset = FP16(lo / scale)
code   = clamp(rtne(x / scale - offset), 0, 15)
decode = (code + offset) · scale                     # FP32
```

It is the default KV storage (`--kv-dtype fq4g32`). BF16 global KV is the qualified alternative;
every other KV mode is rejected at startup. The 39 sliding layers always keep BF16 rings. The
current chunk's own keys and values are read back through the codec, as the trained model saw them.
The `fq4g32` attention route decodes into FP16 tiles, so it requires `|V|` below about 1,000;
`|K|` is RMS-normalized.

### 4.4 Assistant and Vision

The assistant is W4A16: the same `fractional_q4` weights, BF16 activations, BF16 context K/V, no
output multiplier and no softcap. Vision uses `int4_affine` group 32 (`q · s + min`, FP16 scale and
minimum) for `q`, `k`, `proj` and `fc1`, `int8_symmetric` group 32 (`q · s`) for `v` and `fc2`,
BF16 activations, and BF16 adapter and projection.

## 5. Frontend

Muse uses the shared byte-level BPE with its own split pattern and no normalizer. The native
encoder reproduces the 1.5 chat template byte for byte: roles, system instructions, tool schemas
and history, media and the reasoning-strength line. Thinking cannot be disabled. Efforts
`low`, `medium`, `high` and `xhigh` map to strengths 8, 32, 256 and 512; the default is `xhigh`,
and other efforts are rejected. Assistant output is framed by recipient: `self` is reasoning,
`commentary`, `user` or an empty recipient is content, and any other recipient is a tool call.
`<|eom|>` ends a message that the turn continues after; `<|eot|>` ends the turn. Sampling defaults
are temperature 1, top-k 64, top-p 0.95, with both stop ids. The sampler and token scoring use a
64-candidate domain.

## 6. DFlash-2

```text
feat_p = concat(target residual after layers 1, 13, 25, 37, 49 at p)        # 5H
ctx_p  = RMSNorm(fc(feat_p)) · w_hidden_norm
per layer: K_p = RoPE(RMSNorm_head(ctx_p W_k) · w_k_norm, p), V_p = ctx_p W_v
block  = raw (un-normed) target embedding rows of [anchor, MASK × 15] at positions L .. L+15
layer:
  n = RMSNorm(x) · w_in
  c = n W_conv -> [2 sites, 2 taps, 416 groups]          # dynamic kernel coefficients
  a = conv(n, c[0], base[0])                              # block-local, two taps
  attention over context K/V and the block's own k/v, non-causal, |p_q - p_k| < 2048, GQA 32:8
  x = x + conv(o W_o, c[1], base[1])
  the same convolution pair around silu(n W_g) · (n W_u) W_d
h      = RMSNorm(x) · w_norm, rows 1..15
logits = h · lm_headᵀ                                     # the target head, raw
select = greedy walk over each row's top 16:
         score_j(c) = logit_j(c) + S[c] · (P[prev_j] ⊙ (W_h h_j)), prev_1 = anchor
```

The assistant's norms are plain multiplicative RMSNorm (ε 1e-5), not the centered form. The tap
indices name layer **outputs**; llama.cpp's converter adds one to name the next layer's input, so
the index must not be shifted twice.

Verification runs one compact target block per lane and round: the anchor and the K drafts. Each
target column is drawn exactly as plain Top64 decode draws it, with the RNG keyed by absolute
position, and the drafts that equal the draws are accepted (matched speculative sampling). The
committed tokens therefore have the distribution of token-by-token decode, and for a fixed seed
they equal plain decode on equal logits. The proposal never contributes a score: every committed
token, accepted, corrected or bonus, is scored from the target's verify logits.

## 7. Vision

Preprocessing (`src/media/muse_glimmer`) matches the pinned 1.5 processor on CPU: Pillow RGB
Lanczos-3 with antialiasing (two Q22 passes), mean and std 0.5. The grid is the processor's
`smart_resize` over 28-pixel cells with its candidate-slot tie order, capped at 4,096 cells for
an image and 256 per temporal pair for video. An image fills both frames of one pair. Video
samples `min(600, 2·frames/fps)` frames rounded down to an even count, with `torch.linspace`'s
FP32 index rule, and pairs them. Each pair has a SHA-256 identity over the processor domain,
modality, grid, source frame indices, fps and packed RGB.

Placeholders: an image is `200080`, `rows × 200092`, `200081` with `rows = h·w/4`; video emits
timestamped groups of `200091` per the processor. The tower runs patch embedding, the bilinear
learned positions, a pre-norm, 50 pre-norm layers with 2D RoPE, a post-norm, the 2×2 window
shuffle into `[6144, rows]`, the adapter, the projection and the weightless perception RMSNorm.
Projected rows replace the placeholder columns after the target's normalized token embedding, so
they also reach the five DFlash-2 taps.

## 8. State

| State | Per lane | Shared |
|---|---|---|
| Global KV | block table over the paged pool | 13-layer `fq4g32` or BF16 pool |
| Sliding KV | 39 BF16 rings of 2,048 positions | |
| Turn checkpoint | ring rows at the checkpoint frontier | |
| Assistant context | five BF16 rings of 2,048 positions (8 KV heads) | |
| DFlash-2 pending | the last round's accepted target sliding K/V and taps, by verify row | |
| Sampling | seed, token counts for penalties | |

A sliding ring cannot be rewound by moving a counter: rows below the frontier are overwritten as
the frontier advances. Rewinds restore from the turn checkpoint or a continuation image.

## 9. Runtime realization

### 9.1 Family and package

The identity-free family `src/targets/muse_glimmer` owns the frontend, `SequencePlan`,
`RequestPlan`, `Program<Variant>`, the Text, DFlash-2 and Vision schedules, lane transactions,
workspace composition, CUDA Graph capture and the continuation image. The package
`src/targets/muse_glimmer_1_5_30b` owns the identity, binder, dimensions, model view and three
leaf families: attention projections, the dense FFN, and the assistant projections. Every leaf
calls Ops in `src/ops` (`affine_linear`, `gqa_attention_d128`, `qk_rmsnorm_rope`,
`speculative_matched_top64`, the Vision window and affine Ops). The family does not depend on any
Qwen or Inkling type.

### 9.2 Layer schedule

Per span: gather the mapped-host Q4 embedding rows and normalize them, replace visual columns,
then for each layer: `rmsnorm_token_int8` (centered), one `fractional_linear` call for
`q, k, v, gate`, `qk_rmsnorm_rope` (θ 0 on global layers), global `gqa_attention` over the pages
(appending the span's K/V through the codec first) or `causal_swa` over the ring plus the span's
own K/V followed by the ring commit, `sigmoid_gate_token_int8`, `o_proj`, `centered_rmsnorm_add`
(ε 1e-8), `rmsnorm_token_int8`, `fractional_linear_swiglu`, `quantize_token_int8`, `down`,
`centered_rmsnorm_add`. The head runs only on the rows that sample or score, then
`scaled_tanh_softcap` and the Top64 sampler and scorer.

### 9.3 KV, capacity and graphs

Global layers use the shared paged pool; `--kv-capacity auto` sizes it from free memory. The
physical page ceiling is independent of each lane's logical block table, so 1,048,576 positions
are addressable for one session while eight lanes share a pool sized for their actual load.
Decode forms one compact batch of 1 to 8 lanes per round. A CUDA Graph is captured per
(batch, frontier profile), with frontiers `{127, 255, ..., 16383, capacity - 1}`, because the
envelope sizes the attention's split-KV grid and workspace. A row's split partition comes from its
own visible keys and the call width alone, so the profile never changes a row's arithmetic
(section 10.2). The plan reserves 8 MiB per executable and
6.3 MiB is observed. Prefill workspace covers every width in `[1, chunk]`.

### 9.4 DFlash-2 round

`commit_pending` appends the previous round's accepted target sliding K/V into the 39 rings and
`append_pending_context` feeds its accepted taps into the five assistant rings. The assistant then
drafts. Verify writes global K/V into the pages directly and keeps sliding K/V and taps in
row-indexed pending storage, so rejected drafts never enter a ring; their global entries lie past
the frontier and are overwritten later. The head, softcap, `speculative_accept_matched_drafts` and
token scoring follow. Prefill keeps only the trailing 2,048 positions of taps needed for the
assistant context, never a context-length copy.

### 9.5 Vision seam

`--vision on` keeps the encoder resident. `--vision dynamic` pins the encoder weights in host RAM
and, while an uncached item is encoded, leases the KV pool's tail pages through a second fixed VMM
mapping. Auto picks dynamic when the lease and one complete logical context fit, resident
otherwise, and off without Vision weights. The fit includes the DFlash-2 rings and pending rows.
Only a lane plan with media left after prefix reuse charges a lease. The lease is acquired before
the prompt reservation, uploaded once KV has invalidated the pages, and released at cancellation
or after the last visual column is consumed. No decode graph captures an encoder address.

`impl/vision/session.h` batches adjacent complete groups of one item up to 4,096 rows. A batch
first runs in the Text chunk that consumes it, and its features survive chunk boundaries.

### 9.6 Continuation

Continuation image version 3 holds the global KV `[0, F)` in logical page order, the sliding ring
rows `[F - min(F, 2047), F)` by absolute position, the optional turn checkpoint's rows, and, on a
DFlash-2 Program, the assistant rings at both frontiers (`assistant.lane`,
`assistant.checkpoint`). A DFlash-2 Program requires the assistant segments; a plain Program
accepts images with or without them. Images store token ids and the identities of the visual runs
they cover, never pixels, so L1, L2/L3, session and stable aliases bind to the same grid, sample,
RGB and placement facts. Each image also records the content fingerprint of the LoRA adapter that
produced it, all zero for the base weights. Decision-state images (`muse-glimmer-decision-state`)
carry the same fingerprint and are described in the
[adapter reference](muse-glimmer-1.5-30b-lora-adapters.md).

## 10. Program qualification

### 10.1 Text

The oracle is `trained-fp32`: the trained activation and KV codecs with FP32 arithmetic on the
exactly decoded weights. A native-precision arm (BF16 activations around the same codecs) sets the
envelope. The frozen corpus has 35,480 scored positions over prose, code, reasoning, multilingual
and tool-history cases. The runner `ninfer_muse_glimmer_1_5_30b_program_runner` produces
teacher-forced Program logits (chunked cold prefill, the last 64 positions of each case by
single-token decode), and `tools/parity/muse_glimmer_1_5_30b/score.py` scores them. Gate: mean KL
≤ 0.080, KL p99 ≤ 0.95, top-1 ≥ 0.897, |ΔNLL| ≤ 0.008.

| Arm | Rows | Mean KL | KL p99 | Top-1 | ΔNLL |
|---|---|---:|---:|---:|---:|
| `fq4g32` | all | 0.0733 | 0.915 | 0.8999 | +0.0012 |
| `fq4g32` | prefill (33,880) | 0.0736 | 0.920 | 0.9001 | +0.0016 |
| `fq4g32` | decode (1,600) | 0.0669 | 0.670 | 0.8956 | −0.0080 |
| BF16 KV | all | 0.0677 | 0.832 | 0.9041 | +0.0061 |
| native envelope | all | 0.0712 | 0.827 | 0.9023 | −0.0012 |

Both KV storages pass. Per-layer residual relL2 tracks the native arm (layer 0 0.020 against
0.020, layer 51 0.220 against 0.231).

Op oracles: the A8 projections (relL2 ≤ 0.0026), fused SwiGLU (0.0046) and A16 (0.0018) against
FP64; every attention route against an FP64 oracle at relL2 ≤ 2.3e-3 including `fq4g32` at 1M
visible keys; the `fq4g32` encode, cache writes and ring commits exactly.

### 10.2 DFlash-2

The FP32 drafter oracle `tools/reference/muse_glimmer_1_5_30b/dflash2.py` simulates greedy
acceptance on the oracle's own target tokens. On its code prompt NInfer commits 2.93, 3.98 and 4.42
tokens per round at K = 3, 7 and 15 against the simulation's 2.84, 3.79 and 4.08; per-position
acceptance at K = 3 is 0.81/0.61/0.50 against 0.84/0.61/0.43. The targets differ (W4A8 against
FP32), so this is behavioral agreement. The matched accept Op is checked against `sample()` over
Top64. In an eager one-lane DFlash-2 Engine every committed token and score equals a one-token cold
prefill at that index, bit for bit.

Every head-128 attention route is batch invariant. Each group of query columns derives its 64-key
tile partition from its own visible keys and the call width, and merges its partials in split
order. The batch size, the other lanes and the envelope only size the grid. A row's bits therefore
do not depend on the requests it shares a round with, on submission order, or on whether the
round is a CUDA Graph or eager. A seeded request's tokens and scores depend only on its own
prompt, sampling settings and seed, and on the Engine's startup configuration: KV storage, prefill
chunk, speculative mode and draft-token count. Plain decode (width 1) and prefill partition keys
differently, so plain decode can differ from a cold prefill of the same tokens. Against the FP32
oracle, plain decode, prefill and DFlash-2 lie within the same W4A8 noise. Token equality between
DFlash-2 and plain decode is not a claim. Prefix reuse and continuation restore split the prompt
into different prefill calls, so they reproduce the input semantics of a cold prefill, not its
arithmetic.

### 10.3 Vision

Fixtures under the frozen Vision suite pair lossless PNG and FFV1 sources with their patch arrays
and FP32 perception rows. All eight patch arrays match the processor byte for byte. Per fixture,
the gate is relL2 against FP32 ≤ 1.15 × the native arm's relL2 + 0.0005; NInfer measures 0.035 to
0.117 against native 0.051 to 0.211. The tower keeps an FP32 residual: an all-BF16 residual missed
the video gate. The `fc1` epilogue applies exact-erf GELU before its BF16 store; its Op oracle at
8,960 × 1,536 passes at relL2 0.0017.

Post-media text is scored teacher-forced against the FP32 Text oracle with the injected perception
rows (5,904 next-token terms over images, videos and pairs followed by 512-token excerpts). Gate:
mean KL ≤ 1.25 × native + 0.001, top-1 ≥ native − 0.03, and the upper end of the whole-case 95%
bootstrap interval of ΔNLL against FP32 not above the native interval's outer bound (+0.066).

| KV / chunk | Mean KL | Top-1 | ΔNLL | 95% interval |
|---|---:|---:|---:|---:|
| native | 0.1111 | 0.8636 | −0.0331 | [−0.066, −0.004] |
| `fq4g32` / 8192 | 0.1090 | 0.8631 | +0.0032 | [−0.022, +0.023] |
| BF16 / 128 | 0.1046 | 0.8626 | −0.0413 | [−0.079, −0.006] |

These measure teacher-forced numerics, not visual task accuracy.

### 10.4 Engine

`ninfer_muse_glimmer_1_5_30b_engine_real_test` (`NINFER_MUSE_GLIMMER_WEIGHTS`, plus
`NINFER_MUSE_GLIMMER_VISION_FIXTURES` for media) runs plain, DFlash-2 graph and DFlash-2 eager
Engines. It covers chat stops, batch invariance of tokens and scores at 2 and 4 lanes, seeded
reproducibility, append, echo and rewind prefix reuse, slot and L2 restore, L3 restart into
resident Vision, Auto dynamic and resident fallback, changed images with identical placeholder ids,
cancellation mid-image, and eight overlapping image requests with draft rejection. Four seeded
rollouts of 0.3K to 5K-token prompts commit the same tokens and scores, bit for bit, whether each
runs alone, all four run in either submission order, or they run in pairs. This holds for plain
decode and DFlash-2, with CUDA Graphs and on an eager Engine. A real
1,038,436-token prompt was prefilled and decoded with `fq4g32`
([performance](../performance.md#1048576-positions)).

## 11. Implementation map

| Concern | Location |
|---|---|
| Frontend, encoder, output session | `src/targets/muse_glimmer/impl/frontend/` |
| Plans, Program, graphs, lanes, DFlash-2 round | `src/targets/muse_glimmer/impl/runtime/{layout,program,api_impl}.h` |
| Continuation image | `src/targets/muse_glimmer/impl/runtime/continuation_image.h` |
| Vision encoder, controls, session | `src/targets/muse_glimmer/impl/vision/` |
| Media preprocessing | `src/media/muse_glimmer/` |
| Dimensions, leaves, binding | `src/targets/muse_glimmer_1_5_30b/impl/` |
| Affine weight and per-token INT8 Ops | `include/ninfer/ops/affine_linear.h`, `src/ops/affine_linear/` |
| Head-128 GQA, sliding attention, `fq4g32` | `include/ninfer/ops/{gqa_attention,causal_swa,qk_rmsnorm_rope}.h`, `src/ops/gqa_attention_d128/` |
| Matched Top64 accept | `include/ninfer/ops/speculative_round.h` |
| Conversion and verification | `tools/convert/muse_glimmer_1_5_30b` |
| FP32 Text, DFlash-2 and Vision oracles | `tools/reference/muse_glimmer_1_5_30b` |
| Scoring and fixtures | `tools/parity/muse_glimmer_1_5_30b` |
