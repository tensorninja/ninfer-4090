# Qwen3.8-27B Model Reference

This reference records the exact Text, MTP, DFlash 2, Vision, multimodal-position, numeric, and
persistent-state semantics used by the registered target. Fixed dimensions are encoded in the target's
`impl/config.h`; artifact assignment and binding are defined in
[`qwen3.8-27b-artifact.md`](qwen3.8-27b-artifact.md).

## 1. Model identity

The target checkpoint is called Qwen3.8-27B in this project and uses the `qwen3_5` /
`qwen3_5_text` architecture names in Hugging Face implementations. It is a dense multimodal model
with three runtime components:

- a 64-layer hybrid Text decoder;
- a one-layer MTP draft model;
- a 27-layer Vision transformer and patch merger.

An artifact may also carry the optional DFlash 2 drafter (Section 8), a separately trained
five-layer block drafter. It is an opt-in alternative to MTP, not part of the checkpoint.

The implementation is fixed to this checkpoint shape. A different layer count, hidden size, head
layout, or Vision tower is a different model implementation rather than a runtime configuration.

## 2. Global dimensions

### 2.1 Text decoder

| Field | Value |
|---|---:|
| hidden size | 5120 |
| decoder layers | 64 |
| intermediate size | 17408 |
| output/embedding matrix rows | 248320 |
| tokenizer-addressable token IDs | 248077 (`0..248076`) |
| full-attention interval | 4 |
| full-attention layers | 16 |
| Gated DeltaNet layers | 48 |
| RMSNorm epsilon | `1e-6` |
| RoPE theta | `1e7` |
| checkpoint position capacity | 262144 |
| MTP layers | 1 |

Layer `i` is full attention exactly when `(i + 1) % 4 == 0`; all other layers are GDN. The model
has a dense SwiGLU MLP in every layer and does not contain MoE experts.

### 2.2 Full attention

| Field | Value |
|---|---:|
| query heads | 24 |
| KV heads | 4 |
| head dimension | 256 |
| Q width | 6144 |
| K/V width | 1024 each |
| rotated dimensions per head | 64 |
| Q heads per KV head | 6 |
| attention scale | `1/sqrt(256) = 0.0625` |

Each query projection also produces a 256-dimensional per-head output gate. Q and K use
zero-centered `(1+w)` RMSNorm before partial NeoX RoPE. The attention result is multiplied by
`sigmoid(gate)` before the output projection.

### 2.3 Gated DeltaNet

| Field | Value |
|---|---:|
| Q/K heads | 16 |
| Q/K head dimension | 128 |
| V heads | 48 |
| V head dimension | 128 |
| Q width | 2048 |
| K width | 2048 |
| V width | 6144 |
| Z output-gate width | 6144 |
| A/B gate width | 48 each |
| causal convolution width | 4 |
| recurrent state dtype | FP32 |
| delta-rule scale | `1/sqrt(128)` |

Every group of three V heads shares one Q/K head. GDN state size is fixed per layer and does not grow
with context length.

### 2.4 Vision

| Field | Value |
|---|---:|
| transformer depth | 27 |
| hidden size | 1152 |
| intermediate size | 4304 |
| attention heads | 16 |
| head dimension | 72 |
| spatial patch | 16 × 16 |
| temporal patch | 2 frames |
| flattened patch width | `3 × 2 × 16 × 16 = 1536` |
| spatial merge | 2 × 2 patches |
| merger input width | 4608 |
| merger output width | 5120 |
| position table | 48 × 48 |
| Vision RoPE theta | 10000 |

### 2.5 Runtime extents

`T` denotes the Text/MTP token extent supplied to an Op. It is any positive tensor extent that
fits the applicable storage or explicit state capacity. Decode (`T=1`), verification-sized calls,
and prefill chunks are workload points and private implementation routes, not different Op domains.
The configured prefill chunk controls target workspace and request decomposition; its default 1024
does not cap an Op's `T`.

Vision uses different axes. `P` is the aggregate raw-patch count and must be a positive multiple of
4 because of the 2x2 spatial merge; `V=P/4` is the aggregate merged-token count. The registered 27B
processor/implementation envelope is `4<=P<=131072` and `1<=V<=32768`, with the frontend's media,
attention-pair, and prompt budgets imposing any additional request-specific restriction. These
Vision columns are not Text token `T` and are not expanded beyond that envelope.

## 3. Shared decoder layer skeleton

Both Text layer types use a pre-norm residual structure:

```text
h = RMSNorm(x, input_norm, unit_offset=true)
x = x + mixer(h)
h = RMSNorm(x, post_attention_norm, unit_offset=true)
x = x + down_proj(SiLU(gate_proj(h)) * up_proj(h))
```

The registered `.ninfer` target stores some projection groups as fused logical views, and its
private kernels may fuse projection, activation, or residual work. Those are storage/execution
choices; the mathematical result remains the schedule above.

All ordinary layer norms and Q/K norms use zero-centered weights: the effective scale is `(1+w)`.
The GDN internal gated norm is a plain ones-initialized RMSNorm and does not use the unit offset.

## 4. Full-attention layer

For normalized input `h[5120,T]`:

```text
q, gate = q_gate_projection(h)        # [24,256,T] each
k       = k_projection(h)             # [4,256,T]
v       = v_projection(h)             # [4,256,T]

q = RMSNorm(q, q_norm, unit_offset=true)
k = RMSNorm(k, k_norm, unit_offset=true)
q, k = partial_mrope(q, k, rotary_dims=64)

a = causal_gqa(q, k, v, scale=1/sqrt(256), kv_cache)
a = a * sigmoid(gate)
x = x + o_projection(a)
```

Prefill appends all K/V columns and evaluates causal attention for the chunk. Decode appends one
column and attends over the resident prefix. KV storage may be BF16 or INT8-G64. The exact runtime
cache codec and the common ideal attention oracle are defined by the repository-internal
[`gqa_attention.h`](../../include/ninfer/ops/gqa_attention.h) contract. Both cache formats and their
optimized compute profiles are judged by that one oracle construction rather than by
implementation-mirroring references.

Text-only positions use the same scalar position for temporal, height, and width MRoPE sections.
Multimodal prefill supplies distinct three-axis positions. Only 64 of each 256-dimensional head are
rotated, divided across the model's interleaved MRoPE sections `[11,11,10]`.

For the registered RTX 5090 implementation, `attn_input_proj` consumes the physical
`query_key [7168,5120]` Q4 parent and `gate_value [7168,5120]` Q5 parent directly. At
`T=1..16`, one Q4 projection writes Q/K through a split epilogue and one Q5 projection writes
Gate/V through a split epilogue, so a full-attention layer issues exactly two input-projection
kernels. The `T>=17` route likewise evaluates the two homogeneous parents with grouped MMA
launches. This is an implementation profile; Q, Gate, K, and V remain the four logical Op outputs.

## 5. Gated DeltaNet layer

The normalized input produces Q, K, V, Z, and per-V-head A/B controls:

```text
q = in_q(h)       # [16,128,T]
k = in_k(h)       # [16,128,T]
v = in_v(h)       # [48,128,T]
z = in_z(h)       # [48,128,T]
a = in_a(h)       # [48,T]
b = in_b(h)       # [48,T]
```

Q/K/V are concatenated into `[10240,T]` and passed through the depthwise causal width-4 convolution
and SiLU. Q and K are then L2-normalized per head with epsilon `1e-6`. The production GDN Op always
receives raw BF16 convolution outputs. Its recurrent implementation keeps normalized values in FP32
registers; when it selects the chunked implementation, it privately materializes normalized BF16
q/k for the chunked body and recurrent tail. The decay and update controls `g` and `beta` are
observable FP32 values with the logical formula:

```text
g    = -exp(A_log) * softplus(a + dt_bias)
beta = sigmoid(b)
```

For `T=1..16`, the registered `gdn_input_proj` implementation keeps QK and V as two independent
projections but gives each launcher a row slice of the final `[10240,T]` tensor with leading
dimension 10240. It therefore allocates no concat workspace and performs no input-projection D2D
copy. The grouped `T>=17` route is unchanged. Public `linear` output remains contiguous-only; the
pitched row slices are private to this Op implementation.

Ordinary width-one decode invokes the shared `gdn_input_proj_conv_snapshot` contract with the
initial and destination selectors both set to the lane's current slot. This is an in-place state
update and does not retain a speculative trajectory. MTP target verification instead invokes
`gdn_input_proj_conv_record`: the Q4/Q5 leaf combines projection, causal convolution, SiLU, direct
q/k/v placement, and publication of the represented convolution column to the Program-owned
ReplaySSM record row while leaving persistent state unchanged. The recurrent stage likewise emits
raw key/value/gate records; after output resolution, one all-layer Fold applies only the committed
record prefix to the lane's current state.

The eliminated qkv intermediate is not a semantic cast boundary; each exact route uses its
directly oracle-qualified private precision and staging. The separate Z projection remains in the
target output-gate leaf.

For V head `j`, let `q` and `k` come from Q/K head `j // 3`. With recurrent state
`S[128,128]`, one token performs:

```text
k  = k / ||k||
q  = q / ||q||
S  = exp(g) * S
Sk = S @ k
u  = beta * (v - Sk)
S  = S + u outer k
o  = (S @ q) * (1/sqrt(128))
```

The CUDA recurrence uses an algebraically equivalent ordering appropriate to the kernel. Prefill
uses chunked parallel state passing for large T and recurrent/small-T paths where appropriate;
ordinary decode uses the width-one in-place path, while MTP verification and Fold share the same
finite-precision recurrent transition through their Record and Fold modes.

The per-head output is normalized and gated before projection:

```text
on = gated_rmsnorm(o, gdn_norm, z)    # RMSNorm(o) * SiLU(z)
x  = x + out_projection(on)
```

For `C=max_concurrency`, the Program reserves exactly `2C` complete all-layer GDN state slots:

- `[0,C)` is the current committed convolution history and FP32 recurrent state for each lane;
- `[C,2C)` is the corresponding turn checkpoint used by thinking-aware prefix reuse.

When MTP is enabled, a separate Program-owned ReplaySSM arena holds `C` physical record rows of
width `draft_window+1` for every GDN layer. Records are pending-round scratch, not sequence state or
additional checkpoint slots.

## 6. Text prefill and decode

### Prefill

1. gather quantized token embeddings into `[5120,T]`;
2. replace placeholder columns with Vision merger output when input is multimodal;
3. run the 64 decoder layers in aligned chunks while carrying KV/GDN state;
4. retain the hidden columns required by MTP preparation;
5. apply final `(1+w)` RMSNorm to the last required column;
6. evaluate the full `lm_head[248320,5120]`;
7. select the first generated token with greedy or configured sampling.

Chunking limits workspace. It does not reset positions or state between chunks.

### Ordinary decode

1. embed the current token;
2. run all 64 layers for one position;
3. apply final norm and full `lm_head`;
4. sample the next token;
5. commit updated KV/GDN state and position.

The eager and CUDA Graph record/replay paths execute the same model schedule.

### System One decisions

A decision is a prefill-only request for a decision adapter: the adapter's LoRA sites plus a
pointer head. Its layout is kev's row form. The state row is `[<|fim_prefix|>, state...]`, with
`Ls` tokens including the delimiter. Each question `q` adds one branch,
`[<|fim_middle|>, instructions..., (<|box_start|>, option_k..., <|box_end|>) for k = 1..K,
<|fim_suffix|>]`, with delimiter ids 248060, 248061, 248049, 248050 and 248062.

Every branch continues the state alone:

- branch token `j` has logical KV position `Ls + j` and RoPE position `Ls + delta + j`, where
  `delta` is the state's MRoPE continuation offset (zero for text-only states); every branch
  restarts from that same state frontier;
- attention sees the state `[0, Ls)` and the branch's own tokens `[0, j]`, never another branch;
- the GDN causal convolution and recurrence start from the state's final window and state, and no
  branch's final state is kept.

After the final `(1+w)` RMSNorm, the readouts are the hidden columns of the branch's last token
(`h_d`) and of each option's `<|box_end|>` (`h_k`). The pointer head is BF16 `W_q, W_k [256,5120]`
and `b_q, b_k [256]`, with the adapter's calibrated temperature `T`:

```text
q   = W_q h_d + b_q
k_k = W_k h_k + b_k
z_k = (k_k · q) / sqrt(256) / T
p   = softmax_k(z)            over the question's K options
```

No `lm_head` runs, nothing is sampled, and no MTP state exists for a decision lane.

With startup Vision enabled, OpenAI decision states can interleave text and images. Preparation
uses the same image decoder, normalization, patch packing, Vision encoder and MRoPE geometry as
generation, but no chat-template wrappers. User text is escaped before trusted image delimiters are
inserted. Image-detail transforms are specified in [serving](../serving.md#decisions-image-input):
`low`/`high`/`auto` resize, while `original` preserves decoded pixels and pads trailing edges by
replication. The state owns its prepared tokens, positions and image items; branch tokens occupy
a separate tape with branch-relative origins. Each uncached image is encoded once during state
prefill, not per question. Reusing the exact state needs no Vision encode. A reused image prefix
followed by new text retains its MRoPE geometry even when no new image needs encoding.

All decoder state chunks run in `TextPhase::DecisionState`, including chunks containing visual
embeddings. Image boundaries can shorten a nominal prefill chunk. Questions use the existing
segmented attention/GDN branches and unchanged pointer-head mathematics. This execution contract
does not establish image-task accuracy or calibration for text-trained adapters.

Execution follows these semantics without materializing a row per question. The state is prefilled
like a prompt, continued from a retained decision state of the same adapter, or imported from that
adapter's L2/L3 image of exactly this state
([decision states](../continuation-cache.md#system-one-decision-states)). Branches that fit a
pass are packed first-fit, in request order, into passes of at most `prefill_chunk` columns. A pass
streams the weights once over all its columns, with a host-built RoPE position vector. Only the
sequence mixers are segment-aware: attention streams the state's cached keys once per tile of
branch columns, whichever segments the tile spans, before each column attends to its own segment's
earlier keys from the pass's BF16 K/V, which are never written to KV pages, and the GDN
convolution and recurrence run each segment from the resident read-only state. A branch longer
than a pass runs chunk by chunk from a copy of the state's GDN slot, with its K/V stored through
the lane's KV codec at `[Ls, Ls + T_b)`. Completion drops every position above `Ls`, which is a
host page-map update, and the lane keeps `[0, Ls)` as a retained decision state.

A decision's state chunks run in `TextPhase::DecisionState`, which admits the group-64 INT8
activation profile of chat prefill; that profile was qualified on the state against kev's serving
tolerance ([serving fidelity](../serving.md#system-one-fidelity)). Its branch passes and
long-branch chunks run in `TextPhase::Decision`, whose GEMMs take BF16 activations only. A
published decision-state image or alias is keyed by the state's activation profile, so an image
computed under another profile is never restored; a retained L1 lane holds only states its own
Program computed. A pass still selects its A16 routes by width, so a question's
probabilities vary, at BF16 accumulation scale, with the other questions that share its request.
State K/V and long-branch K/V pass through the server's KV codec like chat K/V, so the codec is
part of a decision's numerics ([serving fidelity](../serving.md#system-one-fidelity)). A repeated
cold request is bit-identical, and a restored state is behaviorally equivalent to a cold one. An
imported image is a byte copy of the state that published it, so a decision on it is bit-identical
to one continuing that state.

## 7. MTP draft model

The checkpoint contains one MTP decoder layer. It is a small draft model conditioned on both the
target hidden state and the token that follows it; it is not another `lm_head` attached directly to
the main decoder.

The MTP stem is:

```text
e = RMSNorm(embed(token), pre_fc_norm_embedding, unit_offset=true)
h = RMSNorm(target_hidden, pre_fc_norm_hidden, unit_offset=true)
x = fc(concat(e, h))
attention_residual = RMSNorm(x, input_norm, unit_offset=true)
```

The single MTP layer is a full-attention layer with the same 24 Q heads, 4 KV heads, 256 head
dimension, Q/K norm, partial MRoPE, gated output, and 17408-wide SwiGLU MLP as a Text full-attention
layer. It has its own one-layer KV cache. A final MTP norm produces the draft hidden state.

MTP reuses the Text embedding and full `lm_head` semantics; the checkpoint does not contain a tied
MTP embedding/head pair. At proposal sites the runtime may instead use the optional
`[131072,5120]` Q4 shortlisted head and remap its row index to a real vocabulary id. Target
verification always uses the full `lm_head`.

## 8. DFlash 2 draft model

`z-lab/Qwen3.8-27B-DFlash2` is an optional, separately trained drafter for this target. It
proposes a whole block in one forward from target residual features, like the
[Qwen3.6-35B-A3B companion](qwen3.6-35b-a3b-model.md) Section 9, but its architecture differs.
It has five sliding-window layers and no full-context layer. Block-local dynamic convolutions
wrap each attention and MLP sublayer, and a candidate-path selector chooses the drafts. It is
text-only, and `--spec dflash` cannot be combined with Vision, LoRA adapters, or slot session
persistence. The exact source revision and stored formats are in
[`qwen3.8-27b-artifact.md`](qwen3.8-27b-artifact.md) Section 2.1. The independent FP32 oracle is
`tools/reference/qwen3_8_27b/dflash2.py`.

| Field | Value |
|---|---:|
| layers | 5, all sliding-window |
| hidden size / intermediate size | 5120 / 17408 |
| Q heads / KV heads / head dimension | 32 / 8 / 128 |
| sliding window | 2048 |
| block length | 8 (anchor plus 7 masks) |
| mask token | 248070 |
| convolution taps / channel group | 2 / 16 (320 groups) |
| selector top-k / rank | 16 / 256 |
| target taps (zero-based Text blocks) | 5, 19, 33, 47, 61 |

All drafter norms are multiplicative `plain_rmsnorm` with `eps=1e-6`, not the target's unit-offset
norm. Q and K head norms apply per 128-wide head. RoPE is one-dimensional split-half over all 128
dimensions with `theta=1e7`, not the target's partial MRoPE.

### Target conditioning

Let `r_t^l` be the residual-stream output of zero-based target Text block `l` at position `t`. An
API that counts the embedding as hidden state 0 exposes these at indices 6, 20, 34, 48, and 62.

```text
s_t = concat(r_t^5, r_t^19, r_t^33, r_t^47, r_t^61)     # [25600]
c_t = plain_rmsnorm(W_fc s_t, context_norm)             # [5120]
K_ctx^l(t) = rope_1d(plain_head_rmsnorm(W_k^l c_t, k_norm^l), position=t)
V_ctx^l(t) = W_v^l c_t
```

`c_t` is not added to the drafter residual stream; each layer projects it into its own K/V. Every
layer reads at most the 2047 context positions behind the block, so the runtime keeps one
2048-position cyclic K/V ring per layer and lane. A prefill call wider than the window projects
only its last 2048 positions, and decode appends the features of newly committed target tokens.

### Block and layer

For `K` draft tokens, the block has `B=K+1` rows. Row 0 is the anchor, the next token the target
will process, and the other `K` rows are masks. They sit at positions `L..L+B-1` after a committed
context of length `L`. `K` is 1 to 7. The initial residual rows are the target embeddings of the anchor and
mask tokens. A mask row predicts the token at its own position, and changing `B` changes every
proposal because attention inside the block is non-causal.

A two-tap block convolution with grouped dynamic coefficients is defined over the block rows only.
Row 0 has no predecessor, and context rows never enter it:

```text
conv(h, d, b)[i, c] = sum_(o=0..1) (b[o, c] + d[i, o, c / 16]) * h[i-o, c],   h[-1, c] = 0
```

For layer input `u`:

```text
n      = plain_rmsnorm(u, input_norm)
d_a    = W_attention_convolution n             # [B, 2, 2, 320]: input and output coefficients
x      = conv(n, d_a[:, 0], attention_base[0])
Q      = rope_1d(plain_head_rmsnorm(W_q x, q_norm), block positions)
K_blk  = rope_1d(plain_head_rmsnorm(W_k x, k_norm), block positions)
V_blk  = W_v x
A      = attention(Q, [K_ctx; K_blk], [V_ctx; V_blk], scale=1/sqrt(128), allowed)
v      = u + conv(W_o A, d_a[:, 1], attention_base[1])

m      = plain_rmsnorm(v, post_attention_norm)
d_m    = W_mlp_convolution m
y      = conv(m, d_m[:, 0], mlp_base[0])
u_next = v + conv(W_down(SiLU(W_gate y) * W_up y), d_m[:, 1], mlp_base[1])

allowed(p_i, p_j) = abs(p_j - p_i) < 2048
```

Four Q heads share each K/V head. The window is symmetric, so block rows attend one another in
both directions and row `i` sees context positions `L+i-2047..L-1`. No layer attends the full
context. After the fifth layer, `h = plain_rmsnorm(u, final_norm)` on the `K` mask rows, and the
target head produces their logits. That head is the full `lm_head`, or the shortlisted
`text/draft_head` with `--lm-head-draft`.

### Candidate selector

The selector walks one greedy path through each row's top-16 head candidates. A bilinear
predecessor/successor term rescores each candidate:

```text
(u_j, c_j) = top16(logits_j over token ids 0..248076)
g_j        = W_selector h_j                                   # [256]
score_j(k) = u_j[k] + sum_r P[prev_j, r] * g_j[r] * S[c_j[k], r]
draft_j    = c_j[argmax_k score_j(k)],   prev_0 = anchor,   prev_(j+1) = draft_j
```

`P` and `S` are the `[248320,256]` predecessor and successor codebooks. Candidates are restricted
to the 248,077 real token ids, so a padded head row can never become a draft. With the shortlisted
head, the top-16 is taken over its 131,072 rows and remapped to token ids before scoring. The
result is one deterministic path per round, not a tree. The speculative round (Section 9) verifies
it like any other proposal, so the selector changes acceptance, not output.

### Drafter state

The drafter state is the five per-layer rings, for the current lane and its turn checkpoint. After
verification, the features of newly committed target tokens extend the ring and rejected rows are
discarded. The family's paged drafter KV exists only for a drafter with a full-context layer, so
this target allocates none. The continuation image carries both rings and omits `dflash.full_kv`;
its `backend_kv_valid` field records the drafter's context frontier.

## 9. Speculative round semantics

For `k` configured draft tokens, the runtime prepares a candidate window, runs target verification,
and accepts only the prefix licensed by the target distribution.

In greedy mode, each draft token is accepted while it equals the target argmax at that position. In
sampling mode, proposal and target probabilities use the same processed distributions and the
accept/reject correction preserves the target distribution. A bad draft therefore reduces
acceptance and throughput; it must not change the distribution of emitted target tokens.

Target verification writes candidate KV into provisioned but unpublished extents, reads each
lane's current GDN checkpoint, and produces Program-owned ReplaySSM records without modifying any
persistent GDN state. After the final per-row output prefix is known, one all-layer Fold replays
exactly that prefix into the lane's current state. The same transaction trims rejected KV,
commits continuation hidden/MTP state, and only then advances the authoritative frontier and
publishes output. Near context capacity, the Engine falls back to the one-token target path when a
complete safe round does not fit.

## 10. Vision preprocessing

The native processor accepts structured text/image/video message parts. For each media item it:

1. consumes media bytes already acquired by the CLI or serving layer;
2. decodes the image or samples video frames;
3. chooses dimensions aligned to the 32-pixel merge factor;
4. bicubic-resizes and normalizes RGB values;
5. packs channel-major `2 × 16 × 16` temporal-spatial patches into FP32 rows of width 1536;
6. expands the chat-template placeholders and records the token spans;
7. constructs Vision grids, timestamps, token types, and three-axis text positions;
8. computes `rope_delta` for subsequent Text decode positions.

Images repeat a frame to form the temporal pair. Videos are sampled at the configured rate and
packed in temporal pairs. Media and compute budgets reject oversized work before Vision execution.

## 11. Vision tower

Patch rows are converted to BF16 and projected into `[1152,P]`. The runtime adds a bilinearly
interpolated learned 48×48 position table.

Each of the 27 transformer blocks performs:

```text
h = LayerNorm(x)
q, k, v = qkv_projection(h) + bias
q, k = vision_rope(q, k, 2D patch positions)
a = segmented_flash_attention(q, k, v, cu_seqlens)
x = x + projection(a) + bias

h = LayerNorm(x)
h = GELU_tanh(fc1(h) + bias)
x = x + fc2(h) + bias
```

Attention is segmented by image or video frame grid using cumulative sequence lengths; unrelated
media/frame segments do not attend to each other.

The merger applies LayerNorm, groups each spatial 2×2 patch block into width 4608, then computes:

```text
visual = fc2(GELU_exact(fc1(merged) + bias)) + bias    # [5120,V]
```

The result replaces the matching placeholder embedding columns before Text prefill. Vision state is
not retained for autoregressive decode.

## 12. Multimodal positions

The family prepared prompt's `positions` value is axis-major `[3,T]` in temporal, height, width
order.

- ordinary text tokens advance all three axes together;
- image/video placeholder tokens receive positions derived from the merged Vision grid;
- following text resumes after the maximum multimodal position;
- `rope_delta = next_multimodal_position - token_count` converts later scalar decode indices into
  the correct MRoPE position.

The Text RoPE kernel consumes these positions during multimodal prefill and uses the saved
`rope_delta` during decode. This is why Vision can disappear after prefill while Text positions
remain consistent.

## 13. Precision and oracle boundaries

- activations are BF16 at public model/operator boundaries;
- ordinary and Q/K norm oracles evaluate their reductions in FP32/FP64 and compare the declared
  BF16 outputs; production reduction and staging are route-private choices;
- GDN `g`, `beta`, and recurrent state are FP32;
- the ideal GQA oracle evaluates dot products, stable softmax, and value reduction in FP64 from
  BF16 Q and logical cache values; the BF16 Op output is promoted to FP64 for comparison;
- low-bit weight storage changes representation, not the intended dequantized matrix;
- INT8-G64 KV stores FP16 scales and signed codes, and its ideal logical K/V values are their FP32
  decode;
- the target's INT8 attention path intentionally quantizes Q to Q8-G64 for production computation;
  this native compute profile does not replace BF16 Q in the common ideal oracle, and its delta is
  accepted through the separate named INT8-cache compute-profile criterion;
- the full target `lm_head` is used for prefill, verification, and ordinary decode regardless of
  draft-head mode;
- DFlash 2 drafter projections are Q4G64 and its norms, convolution base kernels, selector
  projection and codebooks are BF16. Activations are BF16 at Op boundaries, and the oracle evaluates
  the drafter in FP32 from the source BF16 tensors. Drafts are proposals, so their numerics are
  qualified by Op oracles and greedy target-output equality, not by draft-token parity.

These points define public representations and mathematical oracles, not a mandatory kernel
operation order. Private accumulator precision, Tensor Core operand staging, intermediate
materialization, workspace dtype, and reduction association are selected by each implementation
route and accepted against the Op's criterion for that implementation profile.

GQA numerical qualification covers both registered geometries, supported prompt and small-T
regimes, the maintained conformance matrix, and target-representative activation ranges. Its
BF16-cache and INT8-cache compute-profile criteria are explicitly named in the GQA conformance
suite; they are not claimed as pointwise bounds for every arbitrary or adversarial BF16 tensor. A1
append-and-attend and A3 cached-only attention are each checked directly against the common ideal
oracle. Equality between those different numerical paths is not a contract or acceptance test.

## 14. State inventory

Let `C=max_concurrency`.

| State | Shape basis | Lifetime |
|---|---|---|
| Text GQA KV | 16 layers × context × 4 heads × 256 | active sequence |
| MTP KV | 1 layer × context × 4 heads × 256 | active sequence when MTP enabled |
| GDN convolution history | 48 layers × 10240 × 3 × `2C` BF16 | Program lifetime; current and turn-checkpoint slots |
| GDN recurrent matrices | 48 layers × 48 heads × 128 × 128 × `2C` FP32 | Program lifetime; current and turn-checkpoint slots |
| DFlash 2 local K/V rings | 2 copies × 5 layers × 2048 positions × 8 heads × 128 × 2 planes BF16 × `C`, 80 MiB per lane | Program lifetime when DFlash enabled |
| ReplaySSM records | 48 layers × `C` rows × `draft_window+1` convolution/key/value/gate columns | Program lifetime when MTP or DFlash enabled; one pending round |
| Continuation hidden | current and turn-checkpoint `[5120,C]` BF16 stores | Program lifetime |
| Text step buffers | token, positions, logits, verify/draft/sampling tensors | Program lifetime |
| Program scratch | Text/MTP phase temporaries; Vision in resident mode only | shared workspace arena |
| Vision output | BF16 `[5120,V]` | resident-mode transient or dynamic KV lease, through the consuming prefill chunks |
| Dynamic Vision | pinned encoder weights; weights + tower scratch + output on device | borrowed main KV tail; no additional resident device storage |

KV memory grows with configured context. The fixed GDN state pool depends only on `C` and always has
the two current/turn-checkpoint planes; it is independent of the speculative window. Enabling MTP
adds the separate ReplaySSM arena, whose capacity is `C*(draft_window+1)` record columns per layer.

The Program freezes its feature set and memory plan at startup. The Qwen3.8 family builds named
Text-prefill, ordinary-round, MTP-prefill, MTP-round, and Vision phase capacities from the
configured execution domains and reserves the maximum as one pure scratch arena. Sequential
phases and scoped child Ops reuse it. Prefill allocations use
`min(prefill_chunk,max_context)`; Vision is bounded by both the registered frontend geometry and
`max_context`.

Vision encoded output is not part of that arena: its separate request-transient allocation is
reserved at startup and only an active prefix is exposed to a request. A zero MTP draft window has
no MTP weight view, MTP KV cache, or optimized proposal head. With Vision disabled, it has no
Vision weight view, Vision scratch phase, or request-transient allocation; media is rejected by the
matching Frontend. CUDA Graph driver allowance is budgeted separately from both arenas. The
complete artifact inventory is still validated before these resident views are published.

## 15. Implementation map

| Model concern | Source |
|---|---|
| exact dimensions/layer counts and family hybrid-layer mapping | `src/targets/qwen3_8_27b/impl/config.h`, `src/targets/qwen3_8/export/ninfer/targets/qwen3_8/hybrid_topology.h` |
| immutable Text/MTP/DFlash/Vision bindings | `src/targets/qwen3_8_27b/impl/load/` |
| DFlash 2 drafter constants (`DFlashConfig`) | `src/targets/qwen3_8_27b/impl/config.h` |
| DFlash schedule, context rings, and candidate selection | `src/targets/qwen3_8/impl/runtime/dflash_impl.h`, `dflash_context_impl.h` |
| block convolution, top-k and candidate-path Ops | `include/ninfer/ops/block_dynamic_conv.h`, `include/ninfer/ops/candidate_path.h` |
| split attention projection, staged GDN projection/control, dense post-mixer leaves, leaf workspace, and graph frontier ranges | `src/targets/qwen3_8_27b/impl/variant.h`, `impl/variant.cpp` |
| Text/MTP/Vision execution, planning, Program lifecycle, workspace composition, prefix/state transactions, and graph mechanics | `src/targets/qwen3_8/impl/runtime/` |
| tokenizer, template, multimodal processing, output decoder | `src/targets/qwen3_8/impl/frontend/` (byte-level BPE engine: `src/text/byte_level_bpe.*`; image/video preprocessing: `src/media/qwen_vl/preprocess.*`) |
| prompt structure, Vision placeholders and MRoPE positions | `src/targets/qwen_vl/prompt.*` |
| mathematical and explicit local-state Op contracts/implementations | `include/ninfer/ops/`, `src/ops/` |
| growing GQA paged cache pools, allocations, and per-layer views | `src/core/paged_kv_cache.*`, `src/core/paged_kv_layers.*` |
| Text/MTP/GDN state composition | `src/targets/qwen3_8/export/ninfer/targets/qwen3_8/decoder_state.h`, `src/targets/qwen3_8/impl/state/decoder_state.cpp` |
| continuation image segment codecs; resident prefix identity, prefix segment and stable-prefix aliases; family image kinds and version | `src/core/state_image_codec.*`; `src/targets/qwen_vl/prefix_identity.*`; `src/targets/qwen3_8/impl/runtime/continuation_image.h` |
| fixed all-layer GDN state pool and lane slot mapping, ReplaySSM record arena, and Fold contract | `src/core/linear_attention_state.*`, `src/core/gdn_replay_records.*`, `include/ninfer/ops/gdn_replay.h`, `src/ops/linear_attention/gated_delta_net/replay.cpp` |
| generated-round buffer schema and MTP alignment | `src/targets/qwen3_8/export/ninfer/targets/qwen3_8/`, `src/targets/qwen3_8/impl/state/round_state.cpp` |
| Vision tower geometry and binding, per-item Vision control, and the `VisionEncoder<OutHidden>` with its prefill session | `src/targets/qwen_vl/vision_weights.*`, `vision_control.*`, `vision_encoder.*` |
| `.ninfer` tensor assignment and binding | [`qwen3.8-27b-artifact.md`](qwen3.8-27b-artifact.md), `tools/reference/qwen3_8_27b/bindings.py` |
| native `.ninfer` converter and verifier | `tools/convert/qwen3_8_27b` |
| artifact-native Python Text/Vision/MTP reference and FP32 DFlash 2 oracle | `tools/reference/qwen3_8_27b` |

The Python reference is an independent executable implementation for model/artifact inspection and
diagnosis; it is not the per-Op mathematical oracle, does not prescribe private C++ kernel
precision, and does not define cross-runtime generated-token equality. Each Op is checked against
its own naive FP32/FP64 or exact oracle. The C++ target
implements the complete Text/Vision/MTP product over `.ninfer` through the closed Engine
architecture.
