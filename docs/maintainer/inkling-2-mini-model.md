# Inkling 2 Mini Model Reference

This reference records the exact Text, expert-quantization, DSpark, Vision, numeric, and
persistent-state semantics of the Inkling 2 Mini checkpoint. The independent FP32 oracle in
`tools/reference/inkling2_mini/` implements this document directly.

Citations use these sources:

| Tag | Source |
|---|---|
| `V:` | vLLM PR #69028 at `fc1443152c0eb655f5c2762f56b540bebe93b196`, paths under `vllm/models/inkling2/` |
| `T:` | transformers Inkling PR at `6173a2f679`, `src/transformers/models/inkling2_loop/modeling_inkling2_loop.py` |
| `C:` | checkpoint directory `Inkling-2-Mini/` (`config.json`, `hf_quant_config.json`, `processor_config.json`, safetensors headers) |
| `TE:` | TransformerEngine `quantize_4over6_nvfp4.cuh` (`compute_scale_pair`), as examined for this port |

Where the two implementations disagree, section 14 says which one reproduces the trained
quantized forward and why.

## 1. Model identity

The checkpoint's architecture is `Inkling2LoopForConditionalGeneration` (`inkling2_loop`), stored
as a single main shard plus a separate drafter file (`C:config.json`):

- a 24-layer looped Text decoder. Its 12 core layers run three times, so each token makes 48 layer
  visits;
- a sparse MoE in every layer, with NVFP4 experts in layers 0-19 and MXFP8 experts in layers 20-23;
- a 3-layer DSpark block drafter in `mtp.safetensors`;
- a 23-layer ViT, a 2x2 merger and a two-layer projector.

The main shard `model-00001-of-00001.safetensors` is 19,526,019,168 bytes. The decoder uses no
RoPE. Positions enter only through a relative-distance bias, a sliding-window mask and the
global-layer log scale `tau` (section 5).

## 2. Global dimensions

### 2.1 Text decoder

| Field | Value | Source |
|---|---:|---|
| hidden size `D` | 2304 | `C:config.json` `text_config.hidden_size` |
| stored decoder layers | 24 | `num_hidden_layers` |
| layers per AttnRes block | 6 | `n_layers_per_attn_res_block` |
| loop core | layers 6-17, 3 passes, gate rank 64, not varloop | `loop_config` |
| layer visits per token | 48 | section 3 |
| global (full) attention layers | 5, 11, 17, 23 | `local_layer_ids` is the complement |
| sliding-window layers | the other 20 | |
| query heads / KV heads / head dim | 24 / 8 / 128 | both layer kinds |
| relative-bias rank `d_rel` / extent | 16 / 1024 | `d_rel`, `rel_extent` |
| sliding window | 1024 | `sliding_window_size` |
| short-conv kernel `W` | 4 | `sconv_kernel_size` |
| embedding / unembedding rows | 201024 (padded) | `vocab_size` |
| real vocabulary | 200058 | `unpadded_vocab_size` |
| EOS | 200006 `<|content_model_end_sampling|>` | `C:config.json` `eos_token_id` |
| RMSNorm epsilon | `1e-6` | `rms_norm_eps` |
| Q/K L2 clip | `22.627416997969522` (`16*sqrt(2)`) | `qk_l2_clip_threshold` |
| R L2 clip | 8 | `rel_l2_clip_threshold` |
| log scaling | floor 8192, alpha 0.1 | `log_scaling_n_floor`, `log_scaling_alpha` |
| final logit softcap | 30 | `final_logit_softcapping` |

`tools/reference/inkling2_mini/config.py` checks each of these against `config.json` at load time.

### 2.2 MoE

| Field | Value |
|---|---:|
| routed experts / active per token / shared | 128 / 8 / 0 |
| expert intermediate size `N` | 1152 |
| `w13` rows | 2304, gate and up interleaved (row `2j` gate `j`, row `2j+1` up `j`) |
| route scale | 8 |
| gate / up softcap | 4 / 25 |
| expert storage, layers 0-19 | NVFP4: packed E2M1 `U8 [128, R, K/2]`, E4M3 scales `[128, R, K/16]`, FP32 `amax [128]`, FP32 `outer_scale_denominator [1]` |
| expert storage, layers 20-23 | MXFP8: E4M3 `[128, R, K]`, UE8M0 `U8 [128, R, K/32]` |
| router | BF16 `gate.weight [128, 2304]`, FP32 `gate.bias [128]` |

The NVFP4/MXFP8 split comes from `C:hf_quant_config.json`: 40 tensors in the `nvfp4` group and 8
in the `mxfp8` group. vLLM selects the format per layer from that file
(`V:quant_config.py:22-34,76-78`, `V:nvidia/model.py:208-213`). The interleaved `w13` layout is
the layout the vLLM SiTU kernel reads (`V:nvidia/ops/activation.py:219-223`).

### 2.3 DSpark drafter

`C:config.json` `mtp_config`: hidden 2304, 3 layers (layers 0 and 2 sliding with window 1024,
layer 1 global), 24/8 heads of dim 128, dense SwiGLU 9216, RoPE theta `1e6`, block size 8,
`rnn_hidden` Markov head of rank 256, target taps `(5, 23, 41, 48)`. All of its tensors are BF16.

### 2.4 Vision

`C:config.json` `vision_config`: width 1024, 23 layers, 16 heads (head dim 64), MLP ratio 4,
native patch 20, merge 2, position-embedding grid 32x32, LayerNorm eps `1e-5`, projector hidden
4096 into 2304 without bias, temporal patch 2.

## 3. Visit schedule and block attention residuals

### 3.1 Visits

The 48 visits `(layer, pass)` are, in order (`V:nvidia/loop.py:339-342`):

| Visits | Layers | Pass | Name |
|---|---|---|---|
| 0-5 | 0-5 | 0 | prelude |
| 6-17 | 6-17 | 0 | core pass 0 |
| 18-29 | 6-17 | 1 | core pass 1 |
| 30-41 | 6-17 | 2 | core pass 2 |
| 42-47 | 18-23 | 0 | coda |

Every core pass uses the same weights. Each visit owns its own KV and conv state
(`V:nvidia/model.py:173-192`, `V:nvidia/attention.py:175-179,266-277`). `loop_share_cache`
defaults to false and is accepted only for varloop checkpoints (`V:configs.py:60,132,147-149`).

### 3.2 Block states

The residual stream is a list of completed BF16 blocks `B` plus one running BF16 partial block `P`
(`V:nvidia/model.py:5-8,341-352`). Initially `B = []` and `P = x0`, the normed embedding. A visit
to layer `i` with `i % 6 == 0` is a block boundary.

The AttnRes read with pseudo-query `q` over the sources `x_1..x_n` is evaluated per token
(`V:nvidia/ops/attn_res.py:3-11,85-167`, `T:828-853`):

```text
rho_k   = rsqrt(mean(x_k^2) + 1e-6)              # FP32
l_k     = (q . x_k) * rho_k / sqrt(D)
p       = softmax(l)
mix     = sum_k p_k * (x_k * rho_k)              # normalize_values = true
```

The sources are taken in FP32. The queries are FP32 checkpoint tensors; vLLM pre-scales them by
`D^-1/2` at load (`V:nvidia/model.py:131-161`). With a norm weight `w`, the read returns
`bf16(rms(mix) * w)`. Without one, it returns the FP32 `mix`.

Pseudo-queries (`V:nvidia/model.py:139-155`, `C:` header):

- `attn_res.attn_queries.{i-1}` for the attention input of layer `i >= 1`. It is `[2304]` for
  sliding layers and `[3, 2304]` for global layers (one query each for q, k and v);
- `attn_res.mlp_queries.{i}` for the MLP input of layer `i`;
- `attn_res.output_query` for the final read.

### 3.3 Reads per visit

For a visit to layer `i` (`V:nvidia/model.py:356-433`, `V:nvidia/loop.py:199-316`):

1. **Attention input.** Layer 0 has no read: its q/k/v input is `bf16(rms(x0) * attn_norm)`
   (`V:nvidia/model.py:367-372`). Otherwise the read is over `B + [P]` with the layer's attention
   queries. Without messages, the layer's attention norm is applied in the read: `attn_norm` for
   sliding layers, `q/k/v_input_norm` for global layers, one per query. With messages, the read
   stays FP32 and the controllers apply the norm (section 7).
2. **MLP input.** At a block boundary the read is over `B + [P, attn_out]`. Otherwise it is over
   `B + [P + attn_out]`, and the addition is in FP32 without rounding (`V:nvidia/ops/attn_res.py:20-31`).
   `mlp_norm` is applied in the read unless messages are present.
3. **Update.** At a block boundary, `B <- B + [P]` and `P <- bf16(attn_out + y)`. Otherwise
   `P <- bf16((P + attn_out) + y)`. Both sums are FP32 in that order
   (`V:nvidia/ops/sconv.py:378-386`, `T:977-998`). Here `attn_out` and `y` are the BF16 outputs of
   the attention and MLP short convolutions.

The visit's output is the new `P`.

### 3.4 Pass restarts and what each read sees

Write `E` for the embedding block, `b0` for the block of layers 0-5, `c^p` for core pass `p`'s
block of layers 6-11, `P^p` for core pass `p`'s final partial (layers 12-17), and `d` for the
partial of layers 18-23.

At visit 6 the prelude state `(B, P) = ([E], P_prelude)` is saved. At the start of passes 1 and 2
(visits 18 and 30) (`V:nvidia/loop.py:349-371`, `T:1397-1424`):

- the message bank becomes `[c^(p-1), P^(p-1)]`, the previous pass's blocks after the prelude's
  plus its partial (`stack[prelude_blocks + 1 : num_blocks + 1]`);
- `(B, P)` resets to the saved prelude state;
- layer 6's attention input becomes the FP32 prelude mix: the read over `[E, P_prelude]` with
  `attn_queries.5` and no norm. It is computed once and reused for both passes.

The reads therefore see these sources:

| Visits | Attention-input sources | Block appended by the visit |
|---|---|---|
| 0 | none (`rms(x0)`) | `E` |
| 1-5 | `E, P` | |
| 6 / 18 / 30 | `E, P_prelude` | `b0` |
| 7-11, 19-23, 31-35 | `E, b0, P` | |
| 12 / 24 / 36 | `E, b0, P` | `c^p` |
| 13-17, 25-29, 37-41 | `E, b0, c^p, P` | |
| 42 | `E, b0, c^2, P^2` | `P^2` |
| 43-47 | `E, b0, c^2, P^2, P` | |
| final read | `E, b0, c^2, P^2, d` | |

Blocks from passes 0 and 1 never reach the coda. At most 4 blocks are complete at once
(`V:nvidia/loop.py:189-197`).

## 4. Layer visit skeleton

```text
xq, xk, xv = attention inputs (section 3.3, blended in passes 1-2: section 7)
a          = attention(xq, xk, xv)                       # BF16 [T, 2304], section 5
attn_out   = bf16(static_conv_attn(a))                   # section 6
m          = MLP-input read (blended in passes 1-2)      # BF16
y          = bf16(static_conv_mlp(moe(m)))               # section 8
P          = bf16((P + attn_out) + y)  or  bf16(attn_out + y) at a block boundary
```

The short convolutions act on the attention output and the MoE output, not on the sublayer
inputs (`V:nvidia/model.py:214-219,410-433`, `T:968-998`). A sliding layer outside a loop pass
projects q, k and v from one input. In passes 1-2 its k and v inputs differ, and it projects them
as a global layer does (`V:nvidia/attention.py:169-173,330-348`).

## 5. Attention

Projections take BF16 inputs and produce BF16 outputs (`V:nvidia/attention.py:215-239,330-348`):

| Output | Weight | Input | Shape |
|---|---|---|---|
| q | `wq_du` | `xq` | `[T, 24, 128]` |
| r | `wr_du` | `xq` | `[T, 24, 16]` |
| gate | `gate_attn` | `xq` | `[T, 24, 128]` |
| sink | `attn_sink_proj` | `xq` | `[T, 24]` |
| k_lin | `wk_dv` | `xk` | `[T, 1024]` |
| v_lin | `wv_dv` | `xv` | `[T, 1024]` |
| k_taps, v_taps (global only) | `k/v_sconv.weight_proj` | `xk` / `xv` | `[T, 8 * 4]` |

With `clip_c(z) = z * min(c / (||z||_2 + 1e-6), 1)` per head (`V:nvidia/ops/norm.py:74-84`):

```text
q_hat = bf16(clip_22.63(q * q_l2_clip.scale))
r_hat = bf16(clip_8(r * rel_l2_clip.scale))
global layers: q_hat = bf16(q_hat * tau), r_hat = bf16(r_hat * tau)
tau(pos) = 1 + 0.1 * log(max((pos + 1) / 8192, 1))        # FP32 per token
```

`tau` multiplies the already-rounded clipped value and is rounded again
(`V:nvidia/ops/norm.py:81-83`, `V:nvidia/ops/attention.py:341-363`). Sliding layers have no `tau`.

K and V come from the short convolutions in section 6 and are rounded to BF16. Then K is clipped
per KV head as `bf16(clip_22.63(k))`, without a learned scale, and V is RMS-normalized per head
as `bf16(v * rsqrt(mean(v^2) + 1e-6))`, without a weight (`V:nvidia/ops/sconv.py:795-803`;
`use_value_norm_no_gamma`). These are the cached K/V values.

For query token `t` at position `pt`, head `h`, KV head `h // 3`, and key `j` at position `pj`
with `d = pt - pj` (`V:nvidia/attention.py:206-209`, `V:nvidia/ops/sconv.py:470-491`,
`T:111-140,239-277`):

```text
bias(t, h, j) = r_hat[t, h] . rel_logits_proj[:, d]   if 0 <= d < 1024, else 0
score         = q_hat[t, h] . k[j] / sqrt(128) + bias
visible       = d >= 0, and d < 1024 on sliding layers
p             = exp(score) / (sum_visible exp(score) + exp(sink[t, h]))
out[t, h]     = (sum_j p * v[j]) * sigmoid(gate[t, h])
attention     = bf16(wo_ud @ bf16(out))
```

The sink is one extra logit with a zero value. vLLM applies it as `sigmoid(lse - sink)` on the
normalized output (`V:nvidia/ops/attention.py:302-314`), which is the same quantity. On sliding
layers the relative extent equals the window, and vLLM pads distances past it with `-inf`
(`V:nvidia/ops/sconv.py:480-487`). That is the window mask, so the two layer kinds share one
bias formula.

## 6. Short convolutions

All short convolutions accumulate in FP32 and round the output to BF16. Their history is the last
`W - 1 = 3` BF16 inputs of the stream, with zeros before position 0
(`V:nvidia/ops/sconv.py:3-22`).

Static (sliding K/V `k/v_sconv.weight [1024,1,4]`, and every layer's `attn_sconv`/`mlp_sconv
[2304,1,4]`), oldest tap first:

```text
y[t, c] = (sum_{k=0..3} w[c, k] * x[t - 3 + k] + x[t, c]) / sqrt(5)
```

Dynamic (global K/V: `static_w [4, 1024]`, newest tap first, per-token per-head deltas):

```text
y[t, c] = (sum_{l=0..3} (static_w[l, c] + taps[t, 4 * head(c) + l]) * x[t - l, c] + x[t, c]) / 3
```

with `head(c) = c // 128` and `3 = sqrt(2W + 1)`. The taps are a BF16 projection of the current
token's input (`V:nvidia/sconv.py:96-107`), so they carry no state.

Each visit owns four conv streams: K (1024), V (1024), attention output (2304) and MoE output
(2304) (`V:nvidia/sconv.py:3-8,30`). A global visit's K/V streams hold the inputs of the dynamic
convolution.

## 7. Loop messages and controllers

### 7.1 Message read

At every visit of passes 1 and 2, the four messages of core layer `i` are one AttnRes read over
the two-source bank `[c^(p-1), P^(p-1)]`. It uses four FP32 queries, normalized values and no norm
weight, and returns FP32 `[4, T, D]` (`V:nvidia/loop.py:225-236`, `T:145-173,1407`). Each visit
recomputes it with its own queries. The query rows are, for core index `j = i - 6`
(`V:nvidia/loop.py:147-176`, `T:155`):

| Stream | Query |
|---|---|
| q (`attn`) | `middle_cycle_cross_pass_queries[2j]` |
| k | `middle_cycle_cross_pass_kv_queries[2j]` |
| v | `middle_cycle_cross_pass_kv_queries[2j + 1]` |
| mlp | `middle_cycle_cross_pass_queries[2j + 1]` |

### 7.2 Controllers

Each core layer has four rank-64 controllers, `controllers.{attn,k,v,mlp}` with BF16
`down_weight [64, 4608]`, `gain_weight [2304, 64]` and `forget_weight [2304, 64]`. For a stream
with FP32 destination `d` and FP32 message `m` (`V:nvidia/loop.py:37-63,112-130`,
`V:nvidia/ops/loop.py:3-9,18-131`, `T:79-96`):

```text
u   = bf16([d * rsqrt(mean(d^2) + 1e-6), m * rsqrt(mean(m^2) + 1e-6)])   # [T, 4608], weightless
h   = bf16(down_weight @ u)                                              # [T, 64]
g   = gain_weight @ h                                                    # FP32 output
f   = forget_weight @ h                                                  # FP32 output
z   = (1 - tanh(f)) * d + tanh(g) * m                                    # FP32, no contraction
out = bf16(z * rsqrt(mean(z^2) + 1e-6) * norm_weight)
```

The `z` line is evaluated as separate FP32 roundings, with no FMA. vLLM compiles that kernel with
`enable_fp_fusion=False` (`V:nvidia/ops/loop.py:129-130`). The destinations are:

- q/k/v: the FP32 attention-input mix. A sliding layer's single mix serves all three streams, with
  `attn_norm` as `norm_weight` (`V:nvidia/loop.py:239-244`). A global layer's three mixes pair
  with `q/k/v_input_norm` (`T:1113-1124`);
- mlp: the FP32 MLP-input mix, with `mlp_norm` (`V:nvidia/loop.py:277-282`).

In the concatenation the destination comes first and the message second. vLLM and transformers
agree on the merge order, the rounding of `u` and `h`, and the placement of the norm (section 14).

## 8. MoE and expert quantization

### 8.1 Router

```text
logits = gate.weight @ x                     # FP32 from BF16 x and weight
s      = sigmoid(logits)
top-8 by s + gate.bias, ties to the lower expert id
gamma  = 8 * s_k / sum_{selected} s          # bias does not enter the weights
```

Sources: `V:nvidia/ops/moe.py:32-64`, `T:1152-1173`. transformers adds `1e-20` to the denominator,
and the oracle routes in FP64.

### 8.2 Expert computation

For token `x` and selected expert `e` with weight `gamma`:

```text
x~   = Q(x)                                   # represented activation, section 8.3/8.4
gu   = bf16(W13_e x~);  g = gu[0::2], u = gu[1::2]
a    = bf16(((softcap_4(g) * sigmoid(g)) * softcap_25(u)) * gamma)      # vLLM
y_e  = bf16(W2_e Q(a))
moe  = bf16(sum_e y_e)                        # FP32 sum
```

`softcap_c(z) = c * tanh(z / c)`, and the sigmoid sees the raw gate (`V:nvidia/ops/activation.py:62-78`,
`T:760-771`). `Q` is NVFP4 in layers 0-19 and MXFP8 in layers 20-23 under the quantized (A4/A8)
profile. Under the A16 profile it is the identity on BF16.

For a routed expert adapter, the expert Op adds `B13_e (A13_e x)` to `W13_e x~`
and `B2_e (A2_e a)` to `W2_e Q(a)`, each before the projection's BF16 rounding.
Neither adapter reads quantized activations. The factors are BF16 with `alpha/r`
folded into B; the Op accumulates both adapter products in FP32. The device slot
is selected per token, not per expert group. Slot -1 uses the base formula.
This is NInfer’s definition for block-scaled experts; vLLM defines expert LoRA
only for BF16 experts.

**gamma placement.** vLLM multiplies `gamma` inside the SiTU before the BF16 rounding and before
the down-projection input is quantized. That is the case on both Blackwell and Hopper routes
(`V:nvidia/ops/activation.py:62-78,209-223`, `V:nvidia/ops/moe_sm90.py:121-128`). transformers
multiplies the down-projection output by `gamma` in FP32 (`T:787-807`). Section 14 gives the
consequence.

### 8.3 NVFP4 activations (the `fouroversix_mae` rule)

`C:hf_quant_config.json` declares per-token amax, block 16, E2M1 codes, E4M3 scales, nearest
rounding and `scale_selection_rule: fouroversix_mae`. Below, `⊗ ⊘ ⊕` are individually rounded
FP32 operations with no contraction, `fp32(c)` is a constant rounded once to FP32, and `x` is a
BF16 row widened to FP32 (`V:nvidia/ops/nvfp4.py:1-8,86-133,226-246`):

```text
amax  = max |x|
enc   = min(1536 ⊘ amax, FLT_MAX)            # 1536 = 6 * 256, the 256-headroom E4M3 variant
dec   = 1 ⊘ enc
outer = amax ⊗ fp32(1/1536)
per 16-element block b, bmax = max |x_b|:
  s6  = E4M3(min(bmax ⊗ (enc ⊗ fp32(1/6)), 448))
  s4  = E4M3(min(bmax ⊗ (enc ⊗ 0.25), 448))
  inv = min(1 ⊘ (s ⊗ dec), FLT_MAX)
  c   = E2M1(x_b ⊗ inv)                       # RNE, satfinite, ties to the even code
  err = pairwise-tree sum of |(v(c) ⊗ s) ⊗ outer - x_b|     # 16 -> 8 -> 4 -> 2 -> 1, adjacent pairs
  keep s4 iff err4 < err6 (strictly)
```

The E2M1 decision points are 0.25, 0.75, 1.25, 1.75, 2.5, 3.5 and 5. A tie goes to the even code,
so 0.25 rounds to 0, 0.75 to 1, 1.25 to 1, 1.75 to 2, 2.5 to 2, 3.5 to 4 and 5 to 4. The sign comes
from the sign bit, so `-0.1` becomes code 8 (`-0`).

The represented value is `x~ = v(c) * s * amax / 1536`. The GEMM applies the combined row scale
`(x_amax * w_amax) / (1536 * w_denominator)` (`V:nvidia/ops/moe.py:347-353`). The oracle forms
`v * s` exactly and multiplies by `amax/1536` in FP64. `outer` appears only inside the selection
error.

**E4M3 block-scale cast.** The semantic cast is direct FP32 to E4M3, round to nearest even,
saturating at 448:

- TransformerEngine's 4-over-6 quantizer, which implements this rule for training, casts with
  `static_cast<fp8e4m3>(fminf(..., 448))`, a direct RN satfinite conversion (`TE:125-147`);
- vLLM's Triton `.to(tl.float8e4nv)` lowers to native `cvt.rn.satfinite.e4m3x2.f32` on Blackwell.
  Triton 3.8 ships both that and an `f16x2` lowering;
- on sm_89, the same Triton cast measured as FP32 to FP16 round-toward-zero followed by FP16 to
  E4M3 RNE. That matched a 200k-value sweep exactly; FP16 round-to-nearest did not, with 744
  mismatches;
- on real activations, the sm_89 path changes 1,337 of 331,776 block scales (0.40%) relative to
  direct RN.

NInfer and the oracle use direct RN. The sm_89 vLLM path is not the reference.

TE evaluates `base = bmax / 6 * S_enc` with `map4 = base * 1.5`, and its own error expression
(`TE:125-147`). That association can differ from vLLM's `bmax * (enc * (1/6))` in the last FP32
bit. The pinned recipe is vLLM's association above with the direct-RN cast.

Weights (`C:` tensors `*_weight`, `*_weight_scale`, `*_weight_amax`,
`*_weight_outer_scale_denominator`): `W = v(c) * e4m3(s) * (amax_e / denominator)`. Codes are
packed two per byte, element `2j` in the low nibble. Scales are row-major `[R, K/16]`.

### 8.4 MXFP8 activations and weights (layers 20-23)

Per 32-element block of a BF16 row (`V:nvidia/ops/mxfp8.py:14-31`):

```text
raw = amax ⊗ fp32(1/448)
e   = biased exponent of the smallest power of two >= raw
      (0 if raw <= 2^-127; at most 254, also for +inf; 255 for NaN)
inv = 2^(127 - e)                             # 2^127 when e = 0
v   = E4M3_RNE(clamp(x ⊗ inv, -448, 448))
x~  = v * 2^(e - 127)
```

`x ⊗ inv` is a BF16 value times a power of two and is exactly representable in FP16. The sm_89
FP16 cast path is therefore exact here, and the oracle matches vLLM's kernel bit for bit.

Weights are E4M3 codes `[E, R, K]` with UE8M0 scales `[E, R, K/32]`. Each row has its own 1x32
scale for every 32 consecutive K elements, so `W[r, k] = v[r, k] * 2^(scale[r, k // 32] - 127)`.
`C:hf_quant_config.json` declares `weight_block_shape: [32, 32]` for this group. That is
misleading: the stored scale planes are not replicated within 32-row groups, and they differ
between neighbouring rows.

## 9. Output

```text
final  = AttnRes read over B + [P] with output_query        (B = [E, b0, c^2, P^2], P = d)
hidden = bf16(rms(final) * norm.weight)
logits = 30 * tanh((unembed.weight @ hidden) / 30)          # FP32, rows 0..200057
```

Sources: `V:nvidia/loop.py:374-375,394-398`, `V:nvidia/model.py:575-587`, `T:1442-1443,1535`.
The unembedding is untied BF16 `[201024, 2304]`. `C:hf_quant_config.json` gives it FP32 forward
output. Padded rows 200058..201023 are never candidates.

The embedding is `x0 = bf16(rms(embed.weight[id]) * embed_norm.weight)`
(`V:nvidia/model.py:262-264,303-304`, `T:1240-1246`). Vision embeddings replace the
placeholder rows after this norm and are not normalized again (`V:nvidia/model.py:723-735`).

### 9.1 LoRA and decision readout

For a targeted site `s`, write `Δ_s(v) = B_s @ (A_s @ v)` with `α/r` already in `B_s`.
An absent site contributes zero. Factors belong to a stored layer, so core layers 6 through 17
use the same factors on each of their three visits. In section 5, add the following deltas to
the input projection outputs before short convolution, clipping or cache writes:

```text
(q, r, gate, sink) += (Δ_wq_du(xq), Δ_wr_du(xq), Δ_gate_attn(xq), Δ_attn_sink_proj(xq))
k_lin += Δ_wk_dv(xk)
v_lin += Δ_wv_dv(xv)
```

For `wo_ud`, add `Δ_wo_ud(bf16(out))` to the output projection before `static_conv_attn`.
For each selected expert `e`, index both factors by `e` and use section 8.2 with these updates:

```text
gu  = bf16((W13_e @ Q(x)) + Δ_w13,e(x))     # FP32 sum, even rows gate, odd rows up
a   = bf16(SiTU(gu[0::2], gu[1::2]) * gamma)
y_e = bf16((W2_e @ Q(a)) + Δ_w2,e(a))       # FP32 sum before expert reduction
```

`SiTU(g,u) = softcap_4(g) * sigmoid(g) * softcap_25(u)`. Only the base products read
quantized activations. Both deltas read the BF16 rows before quantization.

A decision prefills the state once. For a state of `F` tokens, branch token `j` has position
`F+j` starting at `j=0`; it sees the state and its own causal prefix, never another question.
A question image's marker and image tokens are branch tokens at their own positions. Its Vision
embeddings, computed once per distinct image, replace the image-token rows of that branch only.
The head reads section 9's BF16 `hidden` at `decide` and each `option_close`, before unembedding:

```text
q   = Wq @ hidden[decide] + bq                # Wq, Wk: [256,2304]
k_i = Wk @ hidden[option_close_i] + bk
z_i = dot(k_i, q) / (sqrt(256) * T)          # calibrated temperature T
p_i = softmax(z)[i]                           # options of this question only
```

Decisions use native A4/A8 expert activations, with no A16 path, unembed, sampling or DSpark.
The [adapter contract](inkling-2-mini-lora-adapters.md) specifies the files, token layout and
decision qualification criterion.

## 10. Prefill and decode

Prefill and decode run the same visit loop over a span of `T` new tokens. Position `pos` is the
absolute index in the sequence, and image placeholders take ordinary consecutive positions. The
only per-sequence state carried between calls is the per-visit state in section 16. Block states,
messages and the prelude snapshot are recomputed for every span. A chunked prefill over any chunk
boundaries computes the same function as one call. Equality is exact in real arithmetic; in
floating point, only the attention and conv reductions change shape.

The oracle confirms this. On the 20-token fixture prompt in FP64, one call and a 12 + 8 split
give identical visit outputs and logits. In FP32 the split moves BF16 roundings, a router choice
or an NVFP4 scale, and the 48 visits amplify the change. Under A4, per-position KL reaches
0.16 mean and 1.47 max on prompt positions. That is the same size as A4 against A16 at the same
positions, which is 0.12 mean and 1.03 max. Comparisons against the oracle therefore need
distributional criteria, preferably on teacher-forced continuation positions.

The chat template has no generation prompt: the model emits `<|message_model|>` itself after the
rendered turn. `reasoning_effort` is rendered as a system message, for example
`Thinking effort level: 0` for `none`.

## 11. DSpark drafter

### 11.1 Target features

The drafter reads four BF16 target rows per committed token (`V:nvidia/loop.py:372-373,394-397`,
`V:nvidia/model.py:290-292`):

- tap 5, the running partial `P` at the start of visit 5, which is the output of visit 4 (layer 4);
- tap 23, the partial at the start of visit 23 (layer 11, pass 1), which is the output of visit
  22 (layer 10, pass 1);
- tap 41, the partial at the start of visit 41 (layer 17, pass 2), which is the output of visit
  40 (layer 16, pass 2);
- tap 48, the final normed hidden of section 9. It is not a visit output.

vLLM concatenates the four rows into `[T, 4 * 2304]` (`V:speculator.py:22-27`).

### 11.2 Context K/V

`alpha = softmax(fuse_weight)` per row, `fuse_weight [4, 4]` (`V:nvidia/dspark.py:403-408,497-508`).
For draft layer `l`, every committed token gets
(`V:nvidia/dspark.py:249-265,420-422,517-530`, `V:nvidia/ops/dspark.py:40-46`):

```text
ctx_l = bf16(rms(sum_i alpha[l, i] * tap_i) * layers.l.dflare_norm)     # FP32 math
k     = rope(bf16(rms_head(k_proj_ctx @ ctx_l) * k_norm_ctx))
v     = v_proj_ctx @ ctx_l                                              # no norm
```

The result is stored in that layer's draft KV cache at the token's position.

### 11.3 Draft block

The block is `1 + 7` positions, because the checkpoint asserts `sample_from_anchor = false`
(`V:speculator.py:20`):

- position `p0` holds the anchor, the last committed token, as `x0(anchor)` (the target's normed
  embedding);
- positions `p0+1..p0+7` hold `mask_embed` (`V:nvidia/dspark.py:424-431`).

vLLM requires `num_speculative_tokens = 7` (`V:nvidia/dspark.py:467-472`). Each layer is a pre-norm
block (`V:nvidia/dspark.py:289-318,433-439`):

```text
attention: per-head bf16 RMSNorm of q and k (q_norm, k_norm), NeoX RoPE theta 1e6,
           bidirectional over the block plus context K/V
           (sliding layers: the 1024 positions before the block start)
MLP:       silu(gate) * up, rounded once
residual:  FP32 add, then the next norm reads the BF16 residual
out:       bf16(rms(residual) * norm.weight)
```

Sources for the attention terms: `V:nvidia/dspark.py:118-247`, `V:nvidia/ops/dspark.py:126-185`.
The 7 mask positions are the draft predictions.

### 11.4 Markov head

Write `r = 256`. Per request (`V:nvidia/dspark.py:321-385`, `V:speculator.py:49-77`,
`V:nvidia/ops/dspark.py:202-254`):

```text
f_rnn   = bf16(rms(sum_i alpha[3, i] * tap_i(last committed token)) * markov_head.dflare_norm)
ctx_k   = rnn_proj.bias + rnn_proj.weight[:, 2r:] @ [hidden_k, f_rnn]   # FP32, k = 1..7
base_k  = bf16(unembed.weight @ hidden_k)                               # BF16 GEMM
state_0 = 0;  prev_0 = anchor
raw     = ctx_k + rnn_proj.weight[:, :2r] @ [state, markov_w1[prev]]    # FP32
gate, cand, out = bf16 thirds of raw
gate    = bf16(sigmoid(gate)); cand = bf16(tanh(cand))
state   = bf16(bf16(gate * state) + bf16(bf16(1 - gate) * cand))
latent  = bf16(tanh(out))
bias_k  = fold_bias + latent @ fold_weight^T                            # fold = unembed @ hidden_out (FP64)
logits  = bf16(30 * tanh(bf16(base_k + bias_k) / 30))[:200058]
prev    = argmax(logits) (greedy) or a sample
```

`hidden_k` is the draft output at mask position `k`. The drafter shares the target's embedding,
`embed_norm` and unembedding (`V:nvidia/dspark.py:485-508`). Its draft vocabulary is the full
vocabulary (`V:nvidia/dspark.py:569-570`).

## 12. Speculative round semantics

Each round drafts `K` tokens after the anchor, and the target verifies the anchor and the `K`
proposals in one forward of `K+1` positions. vLLM fixes `K = 7`. NInfer takes `K` in `1..7` at
startup. The draft block is always the anchor plus seven `mask_embed` columns, and proposal `i`
depends only on proposals `< i`. A smaller `K` therefore verifies a prefix of the same proposals.

Acceptance follows the standard speculative rule:

- **Greedy.** The round keeps the longest prefix of proposals that equal the target's argmax. It
  then appends the target's token at the first mismatch, or its bonus token after the last
  position.
- **Sampled.** Proposal `i` survives with probability `min(1, p/q)`, where `q` is its draft
  distribution and `p` the target's, both under the request's sampling parameters. The first
  rejection resamples from the normalized `max(p - q, 0)`, and full acceptance samples the bonus
  from `p`.

Either way the target's own distribution decides every committed token, so greedy output with
DSpark equals greedy output without it.

After acceptance, every visit's state must equal the state after exactly the accepted tokens:

- each of the 48 KV histories (sliding rings keep the last 1023 positions);
- each visit's four conv histories (the last 3 accepted inputs).

The draft KV must cover exactly the committed tokens, and `f_rnn` comes from the last committed
token's taps (`V:speculator.py:49-58`). The oracle provides snapshot/restore of the whole
per-visit state for this (`state.py`).

### 12.1 Program realization

The family Program (`src/targets/inkling2/impl/runtime/program.h`, drafter schedule in `dspark.h`)
realizes these rules with no recomputation after a rejection:

- **Draft context.** Draft layers 0 and 2 are two extra layers of the target's sliding-ring
  cache, so they share its capacity, rollback slack and lane-state transfer. Draft layer 1 keeps
  its context in two BF16 planes of the paged global pool, so its pages follow the lane's target
  pages. Every span (prefill, ordinary decode, verify) captures the four taps of each column. It
  appends draft K/V only for committed columns, and keeps the lane's `f_rnn` from the last
  committed column.
- **Conv commit.** The verify span writes each column's conv history into its own snapshot slot.
  Commit selects the slot after the last licensed column. Target KV written for rejected columns
  lies past the committed frontier and is never read before the next round overwrites it.
- **Readout fold.** `unembed @ hidden_out` and `unembed @ hidden_out.bias` are folded once at
  startup, in FP64 and rounded to BF16, as in the oracle.
- **Capacity.** A round runs only when `K+1` positions fit in the lane's capacity, and a lane's
  page entitlement includes the `K` extra positions. A row that cannot fit takes an ordinary W=1
  round, which counts as a `fallback_steps` entry in the speculative statistics.
- **Graphs.** The whole round is captured per batch size `1..max_concurrency` and per frontier
  profile, next to the decode graphs. This covers draft, verify, acceptance and the draft-context
  commit.
- **Continuation.** Image version 3 adds the draft rings to the lane state. The global draft planes
  travel with the paged KV, and the compatibility key's DSpark flag separates the two layouts.
  The image does not store `f_rnn`, because every restore prefills at least the last prompt token,
  which recomputes it.
- **Call invariance.** Every verify column's logits equal, bitwise, a W=1 decode step's logits at
  that position. Expert projection uses the per-slot route through 24 tokens per call and the
  grouped route above that. Both routes accumulate in the same order.

DSpark is an Engine-level mode. Every generation request speculates with the startup `K`, at every batch
size.

## 13. Vision

### 13.1 Preprocessing and placeholders

Images are decoded to RGB, with alpha composited on an 8-pixel checkerboard of 204/153
(`V:processing.py:55-90`). They are not resized: each image is padded right and bottom to a
multiple of 40 pixels, with pad pixels set to the raw value `-1`, and cut into `rows x cols`
40x40 cells, `rows = ceil(H/40)` and `cols = ceil(W/40)` (`V:processing.py:92-133`).

The prompt carries one `<|content_image|>` (200005) per image. The processor follows it with
`rows * cols` copies of `<|unused_200054|>` (200054), and only those positions receive vision
embeddings (`V:processing.py:5-7,42-46,235-251`, `C:processor_config.json`).

### 13.2 Tower

Each 40x40 cell is four 20x20 native patches in a 2x2 arrangement. Per image, the token rows are a
CLS row followed by the native patches in row-major order over the `2*rows x 2*cols` grid
(`V:nvidia/vision.py:171-240`, `V:nvidia/ops/vision.py:3-9`). The pieces are:

- **Pixel normalization.** `2 * (bf16((v/255 - mean) / clip_std) * std + mean) - 1`, each FP32
  operation without FMA, rounded to BF16. Features are ordered `(py, px, c)`
  (`V:nvidia/ops/vision.py:52-113`, `V:nvidia/vision.py:30-34`).
- **Embedding.** `patch_embedding` (1200 to 1024, no bias), plus
  `bf16(bilinear(position_embedding 32x32))` resized to the native grid with
  `align_corners=False`. CLS rows use `class_embedding + cls_position_embedding`. Then
  `bf16(ln_pre(.))` (`V:nvidia/ops/vision.py:125-200`).
- **Layers** (23). Each layer runs
  `h += ls_1 * attn(ln_1(h)); h += ls_2 * c_proj(gelu(c_fc(ln_2(h))))` with exact GELU.
  Attention is bidirectional within each image, scaled `64^-1/2`, with interleaved 2D RoPE on q
  and k: the first half of the pairs uses `x + 1`, the second half `y + 1`, CLS uses 0, and
  `inv_freq = 10000^(-4i/64)` (`V:nvidia/vision.py:66-140`, `V:nvidia/ops/vision.py:18-22,229-291,324-340`).
- **Merger and projector.** The CLS row is dropped, and each 2x2 group of native rows is
  concatenated (4096) in `(dy, dx)` order. Then `proj_out(gelu(proj_in(.)))`, 4096 to 4096 to
  2304, no bias (`V:nvidia/vision.py:186-195,213-219,279-281`).

The output is one decoder embedding per 40x40 cell, in row-major cell order.

## 14. transformers and vLLM discrepancies

| Point | vLLM | transformers PR | Reference |
|---|---|---|---|
| expert activation quantization | NVFP4 4-over-6 / MXFP8 per the checkpoint's declared recipe | none (BF16 `F.linear`) | vLLM |
| `gamma` placement | inside the SiTU, before BF16 rounding and down-input quantization (`V:nvidia/ops/activation.py:78`) | on the FP32 down output (`T:804`) | vLLM |
| `w13` layout | interleaved gate/up rows, as stored | contiguous halves via `chunk(2)` (`T:809-810`); needs a de-interleaving conversion the PR does not contain | checkpoint (interleaved) |
| controller merge | `(1 - tanh f) d + tanh g m`, FP32 unfused, `u` and `h` rounded to BF16 | same formula, order and roundings (`T:89-96`) | agree |
| message bank | `[c^(p-1), P^(p-1)]` | same (`T:1400-1407`) | agree |
| router normalization | `8 s / sum s` | `8 s / (sum s + 1e-20)` | equivalent |
| E4M3 block-scale cast | Triton: direct RN on Blackwell, FP16-RZ path on sm_89 | n/a | direct RN (TE) |

The transformers PR has no expert activation quantization and no NVFP4/MXFP8 expert loader, so it
cannot reproduce the trained quantized forward. vLLM is the only source that implements the
recipe declared in `hf_quant_config.json`.

`gamma` placement matters numerically only under quantization: it changes the down-projection
input's amax and block scales. Under A16 it moves one BF16 rounding. The oracle exposes both
placements (`gamma="situ"`, the default, and `gamma="output"`).

The transformers PR does not import under transformers 5.17. It needs
`masking_utils.find_first_full_attention_index`, which 5.17 does not have, so it was not executed
against this checkpoint.

## 15. Precision and oracle boundaries

Semantic BF16 materializations, which the oracle rounds and which a production route must
reproduce as values:

- `x0`, the block list `B`, the partial `P`, and every visit output;
- normed sublayer inputs (or controller outputs);
- q/r/gate/sink/k_lin/v_lin/taps projections, clipped q/r (and again after `tau`), cached K/V,
  the attention output before `wo_ud`, and `wo_ud` output;
- short-conv outputs `attn_out` and `y`, and the SiTU `a`;
- the expert `gate_up` and down outputs, and the MoE sum;
- the controller `u` and `h`;
- the final hidden.

FP32 boundaries:

- AttnRes logits, softmax and mixes (FP32 when they feed controllers);
- the message reads;
- the controller gain/forget outputs and the unfused blend;
- `tau`;
- router scores (FP64 in the oracle);
- the residual sums `(P + attn_out) + y`;
- logits.

Exact boundaries:

- NVFP4 and MXFP8 activation codes, block scales and amax (bitwise);
- decoded weights `v * s * amax / denominator` and `v * 2^(e-127)`.

The oracle evaluates everything else in FP32 with TF32 disabled, or in FP64. It uses exact
transcendentals where vLLM uses `ex2.approx`/`rcp.approx` (the SiTU sigmoid,
`V:nvidia/ops/activation.py:20-30`), and plain reductions where vLLM uses K-grouped FP32 partials.
Those are vLLM implementation profiles, not semantics.

Activation quantization of the experts is part of the trained forward (A4/A8). The A16 profile
(BF16 expert inputs) is a diagnostic comparison, not the reference forward.

## 16. State inventory

Per sequence. The per-visit state is the only state carried between forward calls:

| State | Shape | Visits |
|---|---|---|
| sliding K and V | last 1023 positions x 8 x 128 BF16 each | 40 (10 prelude and coda visits, plus 10 core sliding layers x 3 passes) |
| global K and V | all positions x 8 x 128 BF16 each | 8 (layers 5, 23, and 11, 17 x 3 passes) |
| conv K, conv V | 3 x 1024 BF16 each | 48 |
| conv attention-output, conv MoE-output | 3 x 2304 BF16 each | 48 |
| DSpark draft KV (when drafting) | 3 layers x positions x 8 x 128 BF16 (layers 0 and 2 need the last 1024) | |
| DSpark `f_rnn` | 2304 BF16 | per round |

A sliding visit's attention at position `t` reads keys `t-1023..t`, so the ring needs the last
1023 positions plus the current token. Conv state is `48 x 3 x 6656 x 2` bytes, which is 1.83 MiB
per sequence. Global KV is `8 x 2 x 8 x 128 x 2` bytes, which is 32 KiB per token in BF16.
Sliding KV is at most `40 x 1023 x 4` KiB, about 160 MiB.

## 17. Runtime realization

The identity-free family runtime in `src/targets/inkling2` realizes sections 3 to 16. The
`inkling2_mini` package supplies the dimensions (`impl/config.h`), the bound model view and three
leaf families: attention projection, loop controller (the section 7 blend) and post-mixer (router
plus block-scaled experts). Source paths below are under `src/targets/inkling2/`.

### 17.1 Visit schedule

`export/.../schedule.h` derives the 48 visits of section 3.1 at compile time from the package's
topology. Each `Visit` records its layer and pass, whether it is global, its dense sliding slot
(0-39) or global slot (0-7), its conv slot (the visit index), whether it starts an AttnRes block,
whether it restarts a core pass (the first core visit of passes 1 and 2), and whether its inputs
are controlled (passes 1 and 2). The package static-asserts 48 visits, 8 global, 40 sliding and at
most 4 completed blocks.

A span runs the 48 visits in order over one activation stack of 8 BF16 slabs per column: `E`,
the prelude partial `b0`, `c`, a core pass's last partial, the coda partial, a scratch partial, and
the two-slab message bank `[c^(p-1), P^(p-1)]`. At a pass restart the bank takes the previous
pass's block and partial, and the stack restarts from `[E, b0]`. Layer 6's FP32 input over
`[E, b0]` is computed in pass 1 and reused in pass 2. The stack, messages and bank are per-span
workspace, not lane state. The final read over `[E, b0, c^2, P^2, d]` produces the final hidden,
then the FP32 unembedding, the softcap and the sampler over the 200,058 real tokens.

### 17.2 Lane state

A lane is one of `1..8` startup-fixed request slots. Its fixed state lives in the Program's
persistent region at the lane index (`export/.../lane_state.h`, `impl/runtime/layout.h`):

| State | Layout | Bytes per lane |
|---|---|---:|
| sliding rings | `core` cyclic KV cache, one layer per sliding visit; position `p` at row `p % 1032` (window 1024 plus 8 verify columns), padded to 1152 rows; BF16 K and V, 8 heads x 128 | 188,743,680 (180 MiB) |
| conv state | per visit, 4 BF16 `[C, 3]` streams (K 1024, V 1024, attention output 2304, MoE output 2304); 9 slots (1 committed + 8 verify snapshots) | 17,252,352 |
| global KV | shared paged pool, 64-token pages, `PageMajor` planes, 8 global visits, startup codec | 32 KiB/token BF16, 8.5 KiB/token `rk4v4` |
| Dynamic Vision | weights in pinned host memory; device weights, encoder scratch and one output slab in the KV tail | shared by image prefills, not per lane |
| DSpark context | draft layers 0 and 2 as two extra ring layers; draft layer 1 as two BF16 planes in the paged pool | 9.0 MiB + 4 KiB/token |

The rings are always BF16; only the global visits use the KV codec. A round writes at most 8
columns, so the 1024 rows a later query reads are never overwritten and the rings need no
rollback. The committed conv state is a slot index: a verify span writes each column's conv
history into its own slot, and commit selects a slot without copying. Global KV rolls back by
frontier. A lane's KV page entitlement covers the prompt, up to 4,096 output tokens and the `K`
positions a DSpark round writes past the frontier, and grows on demand up to its ceiling.

The embedding table stays resident on the device. The planner's capacity curve starts from the
fixed state of `max_concurrency` lanes, the workspace and a 192 MiB graph allowance, and each
further page group adds the codec pages of the 8 global visits plus the draft planes with DSpark.
An adapter pool adds its slots and doubles the graph allowance to 384 MiB, because base and
adapted rows capture separate graph families. A pool with a decision or embedding adapter adds a
161.8 MiB long-branch save region per lane
([adapter costs](inkling-2-mini-lora-adapters.md#pool-residency-and-reuse)).
The context limit is 262,144 positions, the relative-attention Op's largest visible-key envelope
(`kRelativeAttentionMaxContext`). The planner rejects a larger `--max-context` at startup.

### 17.3 Spans and CUDA Graphs

Prefill runs one lane per call in chunks of the startup `--prefill-chunk`. A chunk also ends at
every capture frontier and at the turn checkpoint, so the state there can be exported. A sliding
visit wider than 8 columns gets the transient `[1024, W]` displaced-row pair that the attention Op
requires. Decode is one compact batch of `B <= 8` rows at `W = 1`, with per-row selectors into the
rings, conv slots and page tables.

Decode and DSpark rounds replay CUDA Graphs; prefill is not captured. Each kind has one executable
per batch size `1..max_concurrency`. Its profiles differ only in the attention envelope, the
largest execution frontier they serve: 127, 511, 1087, 2047, 4095, and then doubling up to
`capacity - 1`, which follows the relative-attention split policy. Switching profiles is an
executable update. Tokens, positions, selectors and slot indices live in a fixed-address ingress
that the host rewrites before each replay, and the workspace is empty at capture and at every
round, so the captured scratch addresses are the replayed ones.

### 17.4 L2 weight prefetch

Decode is bandwidth-bound in the attention projections and latency-bound in the residual reads,
blends, convolutions and attention, which leave DRAM idle. Decode and verify spans stage each
attention projection's BF16 weights into L2 during the kernels before it: the input projection
(about 40 MB) during the visit's AttnRes reads and controller blends, and the output
projection (about 14 MB) during the convolutions and attention. The package names the byte
ranges (`Variant::prefetch_attention_input/output`); `src/core/l2_prefetch` issues
`prefetch.global.L2` for every 128-byte line. Prefill spans are compute-bound and skip it.

Measured on an RTX 4090 at `rk4v4`, 4k-token prompts:

- the prefetch took B=1 decode from 8.18 to 7.66 ms per token, and B=3 from 11.77 to 11.32 ms per
  round. The concurrent DRAM traffic slows the blend, AttnRes and attention kernels, which offsets
  part of the gain;
- the launch uses 3 CTAs. More issuers make the memory system drop prefetches: a 40 MiB range
  with a 20 us head start lost about 70% of its benefit at 32 CTAs, and 3 was fastest of 3-6;
- each prefetch kind has its own side stream at the highest priority, which joins the main
  stream once per span. With one shared stream or default priority, a prefetch could start late
  and the next ones queued behind it and ran during the wrong visit. Timing became bimodal, and
  decode was up to 0.8 ms per token slower than with no prefetch;
- the experts and the unembedding get no prefetch. The experts are known only after routing, and
  the 926 MB unembedding does not fit in L2.

### 17.5 Prefix reuse and continuation images

The rings cannot rewind, so a retained lane has two reusable depths.
`AppendAtFrontier` applies when the prompt repeats the whole ledger up to the execution frontier,
and `RestoreTurnCheckpoint` when it continues the previous prompt's end. Anything else is a
`FullReset`. The turn checkpoint is the lane state at the prompt end of a reusable request, one
token earlier for an image prompt so that an exact repeat still prefills its closing token. The
last prefill chunk copies it asynchronously on a checkpoint stream into a per-lane pinned buffer,
conv slots first, then ring rows. Decode waits on the conv copy before its first round and on the
ring copy only once a round would overwrite a checkpointed row. There is no device checkpoint
slot, because 180 MiB per lane would cost about 20k tokens of `rk4v4` KV per lane. A restore trims
the pages to the checkpoint and copies the ring rows and conv state back.

A continuation image (`impl/runtime/continuation_image.h`, format version 3) at frontier `F`
holds:

- `main.lane`: for every sliding visit, then with DSpark for draft layers 0 and 2, K then V as
  BF16 `[128, n, 8]` for absolute positions `[F - n, F)`, `n = min(F, 1024)`, followed by every
  visit's four committed conv streams. Rows are stored by absolute position, so an image restores
  into any lane;
- `main.global_kv.kv` (the descriptor) and one `main.global_kv.pNNN` segment per paged plane, in
  logical page order, so content-addressed chunking shares the unchanged page prefix with the
  previous turn's image. With DSpark the draft layer's two BF16 planes travel here;
- `checkpoint.lane`, the lane state at the turn checkpoint, when the lane holds one.

The prefix identity is the token ledger plus, for each image, its first placeholder position and
the SHA-256 of its decoded width, height and RGB bytes. An image changes the identity of every
deeper prefix. Restoring an image prompt requires Vision. The compatibility key covers the model
and weights identity, the artifact fingerprint, the KV codec, page tokens, the sliding window,
ring rows, the sliding and global visit counts, KV heads, head dimension, conv bytes, the token
domain and the DSpark flag. The DSpark flag separates the two lane-state layouts. The image does
not store `f_rnn` (section 12.1).

Stable-prefix aliases are `@stable/inkling2/v2/<sha256>` over the key, the image version and the
exact prefix. The end of the reasoning-effort block is the publish boundary. The prompt end
publishes and rewrites the frontier, and only the last 8 message boundaries are looked up. A slot
snapshot is a `ninfer/inkling2/session-snapshot` header, the binding and the encoded image.

### 17.6 Vision seam

The frontend decodes each image to RGB (alpha over the section 13.1 checkerboard), rejects a
request whose images exceed the `--vision-max-tokens` cell budget (default 8,192), records the
image identity and normalizes the pixels on the host into BF16 `[1200, patches]`. At admission,
before the first prefill chunk, the Program encodes only the images with a cell at or past the
reuse depth, writing their projected rows into the lane's image-row slab of
`min(capacity, vision_max_tokens)` cells.
In resident mode the tower and text use the same workspace at different times. Dynamic mode instead borrows scratch and one image-row slab from free KV pages until the image prefill consumes it. Each prefill chunk's embedding
step then copies the slab rows over the placeholder columns it covers, after `embedding_rmsnorm`.
The slab persists across prefill chunks of other lanes, and the host pixels are released once
encoded.

### 17.7 DSpark round

`impl/runtime/dspark.h` holds the drafter schedule; section 12.1 lists the rules it realizes. One
round for `B` rows is one captured graph:

1. propose `K` tokens per row from the anchor block and the row's committed draft context;
2. build the verify ids (anchor plus proposals) and run the target over `K + 1` columns per row,
   writing each column's conv state into its snapshot slot and capturing its four taps;
3. accept with the shared speculative Op under each row's sampling parameters;
4. append draft K/V for the licensed columns and keep the last licensed column's feature.

The executor then commits a prefix of the licensed tokens. The Program advances the execution
frontier by that count, trims the lane's KV pages to it, and selects the conv slot of the last
committed column. The rings need no commit.

## 18. Program qualification

The Program is checked against the independent FP32 oracle (`tools/reference/inkling2_mini`) on
teacher-forced continuation positions rather than prompt positions. Under A4, FP32 chunking moves
BF16 roundings, router choices and NVFP4 scales enough that prompt-position comparisons measure
chunking, not the Program (section 10). Per-visit relative errors localize a regression but do not
define correctness.

**Short fixture.** `ninfer_inkling2_mini_program_parity_test` runs the oracle's fixture as 12-token
prefill chunks followed by teacher-forced decode steps, as the oracle ran it, and reads 5
positions. Profile `a4`: top-1 5/5 for both codecs. KL mean / max is 6.1e-5 / 2.7e-4 for BF16 KV
and 7.8e-4 / 3.8e-3 for `rk4v4`.

**Corpus.** `tools/parity/inkling2_mini/corpus.py` builds five prompts of 233 tokens each: prose,
Python, a mathematical specification, JSON and a Jinja template. Each contributes its final prompt
token plus 8 forced steps, 45 readouts in all. KL is in nats against the one-call A4 oracle, with
`rk4v4` KV:

| Comparison | Top-1 | Mean KL | Max KL |
|---|---|---:|---:|
| Program | 43/45 | 0.01313 | 0.13847 |
| Oracle A16 | 45/45 | 0.00936 | 0.13295 |
| Oracle A4, split 116 + 117 | 41/45 | 0.01324 | 0.16894 |

The criterion is that the Program against one-call A4 is no worse than the oracle's own chunking
variation in top-1 and in mean and max KL. The Program meets it. At both Program disagreements, the
split-prefill oracle chose the same runner-up, including one with a 51-point margin. Per-visit
relative L2 grows from about 0.03 at visit 0 to about 0.2 at the late visits. It first exceeds
both controls, marginally, at visit 2: 0.0448 against 0.0445 for A16.

**Determinism and drafting.** A cold prefill is byte-identical across processes in all logits and
all 48 visit outputs. Greedy output is token-identical with and without DSpark, including with
Vision.

**Vision.** `tools/parity/inkling2_mini/vision.py` compares graph-replayed embeddings with the FP32
oracle. Relative L2 is 2.17% at 640x480 and 2.50% at 1280x960, inside the BF16 envelope: the
oracle's own BF16-against-FP32 difference is 2.21% and 2.47%.

**Tasks.** Greedy, `rk4v4`: GSM8K, first 50 test problems with medium reasoning, 48/50. Needle
retrieval at 10%, 50% and 90% depth in 32k and 128k contexts, 6/6.

## 19. Implementation map

| Concern | Source |
|---|---|
| dimensions, visit schedule, `config.json` check | `tools/reference/inkling2_mini/config.py` |
| resident checkpoint tensors, per-expert exact decode | `tools/reference/inkling2_mini/weights.py` |
| exact NVFP4/MXFP8/E4M3/E2M1/UE8M0 codecs | `tools/reference/inkling2_mini/quant.py` |
| per-visit state, snapshot/restore | `tools/reference/inkling2_mini/state.py` |
| FP32 forward: AttnRes, controllers, attention, convs, MoE, output | `tools/reference/inkling2_mini/model.py` |
| greedy/compare CLI and profiles (`a4`, `a16`, `a4-gamma-output`) | `tools/reference/inkling2_mini/cli.py` |
| fixtures (48 visit outputs, final hidden, FP32 logits) | `tools/reference/inkling2_mini/fixtures.py` |
| codec tests | `tests/targets/inkling2_mini/test_quant.py` |
| DSpark drafter oracle and its fixture (taps, anchor, 7 draft logits) | `tools/reference/inkling2_mini/dspark.py` |
| Program DSpark round against that fixture; verify-span call invariance | `tests/targets/inkling2_mini/test_dspark.cpp` |
| Vision tower oracle | `tools/reference/inkling2_mini/vision.py` |
| visit schedule, lane-state geometry | `src/targets/inkling2/export/ninfer/targets/inkling2/schedule.h`, `lane_state.h` |
| persistent and span layouts | `src/targets/inkling2/impl/runtime/layout.h` |
| Program: spans, graphs, prefetch, reuse, Vision | `src/targets/inkling2/impl/runtime/program.h` |
| DSpark schedule | `src/targets/inkling2/impl/runtime/dspark.h` |
| continuation image codec | `src/targets/inkling2/impl/runtime/continuation_image.h` |
| dimensions and leaf families | `src/targets/inkling2_mini/impl/config.h`, `variant.h`, `leaves.cpp` |
| L2 prefetch hint | `src/core/l2_prefetch.h` |
| Program parity on the oracle fixture | `tests/targets/inkling2_mini/test_program_parity.cpp` |
| corpus and Vision comparisons | `tools/parity/inkling2_mini/corpus.py`, `vision.py` |

The oracle keeps packed experts resident on the GPU and decodes only selected experts at the
point of use. The whole checkpoint occupies 17.6 GiB, and no FP32 copy of the expert tables
exists. The DSpark and Vision oracles (`dspark.py`, `vision.py`) are separate modules beside the
Text forward.
