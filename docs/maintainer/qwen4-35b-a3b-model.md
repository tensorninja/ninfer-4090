# Qwen4-35B-A3B model reference

## 1. Identity

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) is a multimodal autoregressive MoE checkpoint: a hybrid text decoder, a vision tower and merger, and one next-token draft layer (MTP). Architecture `Qwen4MoeForConditionalGeneration`, model types `qwen4_moe`, `qwen4_moe_text`, `qwen4_moe_vision`. “35B-A3B” describes the target, not the size of the safetensors payload. The n-gram table alone has 20.48B parameters. This document describes the source model, not an artifact quantization or a serving implementation. LoRA sites, the decision row layout and the pointer-head readout point are in the [adapter reference](qwen4-35b-a3b-lora-adapters.md).

## 2. Global dimensions

`H=2048`; four residual streams (`4H=8192`); HC low rank 256. All 40 blocks have MoE. Zero-based `i=3,7,...,39` use Qwen sparse attention (QSA); the other 30 use Gated DeltaNet (GDN). The checkpoint spells QSA `full_attention`; Transformers maps it to `indexed_attention`. PLE runs once, at the input of `i=1` (`ple_layer_ids=[2]` is one-based). Vocab 248320; untied head; norm epsilon `1e-6`; no text linear biases. Native capacity 1,048,576 positions, no scaling extension needed. NInfer's planned qualification limit is 262,144.

**Difference from [Qwen3.6-35B-A3B](qwen3.6-35b-a3b-model.md)**

| Component | Qwen3.6 | Qwen4 |
|---|---|---|
| Residual / output | one stream, pre-norm, final RMSNorm | four streams, gated HC read/injection, final HC read |
| Every fourth mixer | full causal GQA | same main heads and gate, indexed subset of full KV |
| GDN | SiLU output gate | sigmoid output gate; same head/conv sizes |
| Lexical features | token embedding | token embedding plus hashed PLE |
| MTP | fused concat projection on mixed hidden | two projections on embedding and pre-mixer HC |
| Positions / frontend | 262144 native; chat template | 1048576 native; segmented Python chat encoder |
| MoE / vision | 256 experts, top 8; 27-block ViT | same expert geometry and numeric vision config |

### Checkpoint accounting

Counts from the **33 safetensors headers**, not a parameter estimate. Physical tensors split along the PLE row axis count separately. Shapes below are on-disk order (`[out,in]` for linear weights).

| Disjoint payload | Tensors | Elements |
|---|---:|---:|
| Target text incl. embedding, head and PLE projections, excluding table/buffers | 971 | 35,037,607,040 |
| Target PLE table | 128 | 20,480,458,752 |
| MTP (no additional embedding or head) | 31 | 858,624,768 |
| Vision | 333 | 446,571,248 |
| **Learned, all BF16** | **1463** | **56,823,261,808** |
| PLE hash buffers, I64 (not learned) | 3 | 35 |

Total tensor bytes **113,646,523,896**, excluding headers. In particular the card's rounded “2B MTP” is not 2 billion *additional* weights in `mtp.*`.

## 3. Decoder and hyper-connections

Start with four identical copies of the input embedding (after media replacement). Write `N(x,w)=x/sqrt(mean(x²)+eps)*(1+w)`; the reduction axis is specified per use. For flattened stream residual `r`, `n=N(r,w)` normalizes each contiguous H-vector separately, with independent learned weights. Every attention/GDN and every MoE has its **own** HC:

```text
m = sigmoid(up(SiLU(down(n)/4))).view(4,H)
x = mean_over_streams(m * n.view(4,H))             # H, not a sum
a = 2 * sigmoid(inject(n)/4)                       # 4 scalars per token
r_s <- r_s + a_s * sublayer(x)                     # update unnormalized r
```

In order: optional `r += PLE(r,raw_ids)`; attention HC read → GDN or QSA → combine; MLP HC read → MoE → combine. The final `hyper_connection_mixer` does the same grouped norm, mix and mean **without injection**; apply `lm_head` directly. MTP conditions on `r` *before* this read.

## 4. QSA and index selection

Main projections: view Q output as `[16,512]`, split each head into Q and gate `[256]` (not two contiguous 4096-row banks). Project K,V to `[2,256]`. Offset-normalize Q,K over each head and rotate their first 64 dimensions (§9). Store the full rotated K and unrotated V; the index keys are separate. Each KV head serves eight consecutive Q heads. For each query compute `softmax((Q·K)/16)` only over selected positions, sum their V, multiply elementwise by `sigmoid(gate)`, flatten, apply `o_proj`.

1. Split a separate `index_qk_proj(x)` into four 128-d Q and one raw 128-d K. Offset-normalize Q and rotate the first **64** dims with the same cos/sin as main attention (not 25% of 128).
2. Group valid raw K in fours **before** normalization or rotation. Prepend the previous raw tail, omit pads, form `k_g=RoPE(group_start, N(mean(K[4g:4g+4])))`. Keep completed keys and carry the 0–3 raw keys plus group-start rotary information. Padding for uniform candidate storage does not make an incomplete group visible.
3. Score group `g` for query `t` by `sum_h max(0, q[t,h]·k_g) / sqrt(128)` in FP32. Visibility uses the valid-token count **through** the query. In one unpadded sequence `n=t+1`, candidates are exactly `0..floor(n/4)-1`; select at most `2048/4=512`. Mask ineligible candidates to `-inf`, replace returned `-inf` selections with `-1`.
4. **Ties:** at the pinned commit `select_compression_indices` calls `select_topk_indices(scores, group_budget)` with default `deterministic=False`: it uses `torch.topk`, which specifies **no stable equal-score index order**. Only the unused `deterministic=True` branch does a stable descending sort (lower group index first). A port may define that tie-break for reproducibility, but equal scores straddling rank 512 can select a different set from HF; an exact oracle must distinguish that case from a wrong score or mask.
5. Expand winning group `g` to valid ranks `4g+[0,1,2,3]`. Append ranks `[4*floor(n/4),n)` **outside** the budget: at most 2051 visible positions in total. The current token is in the tail unless it completes a group: that completed group competes and can lose. No always-attended window or diagonal override. Up to 512 complete groups, this is ordinary causal attention.

[`masking_utils.py:1643–1697`](https://github.com/huggingface/transformers/blob/e814abe910680a233bdf6be4892c45b4a2015185/src/transformers/masking_utils.py#L1643-L1697) builds right-aligned cumulative valid counts (zero increment = padding; negative prefix = static slack). Packed counts align new sequences and jump to a new group; exclude groups before the query's sequence. Convert selected ranks to physical KV slots via `searchsorted(counts,rank,right=True)-1+counts[0,0]`. [`:1554–1605`](https://github.com/huggingface/transformers/blob/e814abe910680a233bdf6be4892c45b4a2015185/src/transformers/masking_utils.py#L1554-L1605) scatters in-range indices to a set, ignores invalids and broadcasts over heads: eager uses additive zero / dtype minimum, SDPA uses bool. There is no second causal pass. Packed segments are not inferred from EOS by QSA.

## 5. Gated DeltaNet

Project `x` separately to QKV, z, b, a. Only QKV receives bias-free depthwise causal convolution (width 4) and SiLU. Split into `[16,128]` Q, `[16,128]` K, `[32,128]` V. Q/K head `j//2` serves V head `j`. With `u(x)=x*rsqrt(sum(x²)+eps)`, per head and in time order:

```text
q = u(q_raw)/sqrt(128); k = u(k_raw); beta = sigmoid(b)
g = -exp(A_log) * softplus(a + dt_bias)
D = exp(g) * S_prev
S = D + outer(k, beta * (v - kᵀ D))                # 128 × 128, zero initial state
o = qᵀ S
y = out_proj(flatten(plain_RMSNorm(o,weight) * sigmoid(z)))
```

`plain_RMSNorm` multiplies by `weight`, **not** `1+weight`. No rotary positions. The eager prefill evaluates the equivalent block recurrence in chunks of 64; single-token cached decode advances the state directly.

## 6. Sparse MoE

`router=softmax(gate(x))` over 256 experts. Take the eight largest probabilities, divide by their sum. Each selected expert splits `gate_up_proj[e]` into 512 gate rows then 512 up rows; `f_e=down_e(SiLU(gate_e(x))*up_e(x))`. Return `sum_e p_e*f_e + sigmoid(shared_expert_gate(x))*f_shared(x)`. The shared expert has separate gate/up projections, width 512, and runs on every token. No load-balancing loss in inference.

## 7. PLE: lookup and injection

Raw vocabulary ids, **including** media placeholders, feed bigram and trigram lookups. For lag `j=0,1,2` let `u_j` be the id `j` tokens back, or **248044** if outside the current segment. A segment begins *after* EOS 248044 (not 248046); EOS itself can use the preceding ids. A packed-sequence boundary also starts a segment. Cache the previous two ids, initially both EOS. This segmentation is for hashing, not a reset of every recurrent state.

For n-gram length `n`, `mix = XOR_{j<n}(u_j*M_j)`. `M = [23703573157769,20109073645365,8052911324071]` (checkpoint I64). Construction: `G=0x9E3779B97F4A7C15`, `bound=((2^63-1)//248320)//2`, `M_j=2*(splitmix64(1234+10007*ple_ordinal+G*(j+1)) % bound)+1`; `ple_ordinal=0`, SplitMix64 includes its initial `+G`, unsigned wrap at 64 bits. Both lengths reuse the same lag multipliers. For each of eight heads per length, `row=offset_h + mix % prime_h`. These are the first 16 primes ≥10,000,000:

```text
h        prime       offset         h        prime       offset
0     10000019            0         8     10000223     80000960
1     10000079     10000019         9     10000229     90001183
2     10000103     20000098        10     10000247    100001412
3     10000121     30000201        11     10000253    110001659
4     10000139     40000322        12     10000261    120001912
5     10000141     50000461        13     10000271    130002173
6     10000169     60000602        14     10000303    140002444
7     10000189     70000771        15     10000339    150002747
```

Concatenate 16 rows of 128 BF16 elements in head order. The **whole** table has 160,003,086 addressable rows, padded to a multiple of 512: 160,003,584 stored. The 128 `shard_N` tensors are contiguous row ranges in **numeric** N order, not one tensor per hash head.

```text
k_s = N((key_proj(e))_s); q_s = N(r_s); v = value_proj(e)    # norms per stream
d_s = sum(k_s*q_s)/sqrt(2048)
b_s = sigmoid(sign(d_s)*sqrt(max(abs(d_s),1e-6))) * v
c_s = N(b_s); r += flatten(b) + SiLU(depthwise_conv(c))
```

`norm_key`, `norm_query`, `norm_conv` are distinct. Share `v` over streams; gate is one scalar per stream. Conv weights in stored order multiply `c[t-9],c[t-6],c[t-3],c[t]`, zero before start. Retain the last nine **normalized gated-value** columns, not conv outputs. Mask padding in both value paths when applicable.

## 8. MTP: conditioning, alignment and reuse

Transformers ignores `mtp.*`. [SGLang's Qwen4 MTP](https://github.com/sgl-project/sglang/blob/bdb329b616c55f12c455258b1f37ec7363e6c1dc/python/sglang/srt/models/qwen4_exp_mtp.py#L78-L120) defines the stem; **both matrices are `[2048,2048]`**. For target pre-mixer `r_t` and the following token:

```text
e = fc_embedding(N_2048(embed(x[t+1]), pre_fc_norm_embedding))
u = N_8192(r_t, pre_fc_norm_hidden).view(4,2048)             # one global RMS, not grouped
draft_r_s = fc_hidden(u_s) + e                               # shared matrix per stream, broadcast e
draft_r = MTP_decoder_layer(draft_r, position=p[t])
draft_logits = target_lm_head(MTP_hyper_connection_mixer(draft_r))  # predicts x[t+2]
```

One dedicated QSA+MoE decoder, with its own indexer, two HCs, read-only final mixer and independent KV/index state. No GDN, PLE, dedicated embedding, dedicated head or final text RMSNorm. For prompt `x[0:n+1]` and target-selected `x[n+1]`, use token inputs `x[1:n+2]` but hidden inputs `r[0:n+1]` and **unshifted** positions `p[0:n+1]`. Prefill all aligned pairs causally; don't start with an empty draft cache at `p[n]`. If the shifted token is media, shift its composed embedding too. A subsequent draft step can pair the previous **draft pre-mixer** residual with the proposed token at the next position. Verify proposals against the target; never publish provisional state past the accepted frontier.

Source cross-check: at the same pin [`qwen4_exp.py:2436–2452`](https://github.com/sgl-project/sglang/blob/bdb329b616c55f12c455258b1f37ec7363e6c1dc/python/sglang/srt/models/qwen4_exp.py#L2436-L2452) preserves the raw HC for the next step; [`eagle_worker_v2.py:1152–1185`](https://github.com/sgl-project/sglang/blob/bdb329b616c55f12c455258b1f37ec7363e6c1dc/python/sglang/srt/speculative/eagle_worker_v2.py#L1152-L1185) rotates token inputs per request, not hidden states/positions (`:448` shares embedding/head). Neroued/ninfer `218171ca`, `src/models/qwen4/execution/mtp.cpp:12–38,51–87`, and basalt `952b95a3`, `src/models/qwen4exp/decode/mtp/forward.cpp:37–46,90ff`, independently agree on global norm → per-stream projection, broadcast embedding and HC readout. Their quantized kernels are not BF16 oracles.

## 9. Vision and text positions

Against §11–13 of the 3.6 reference: `vision_config` differs only in `model_type`. Both processor JSONs change `processor_class` to `Qwen4VLProcessor` and add a custom `AutoProcessor` mapping, **not** new numeric bounds. RGB mean/std 0.5; image area 65,536..16,777,216; video pixel-frame budget 4,096..25,165,824. Pack two frames × 16×16, spatial merge 2×2. Learned 48×48 positions are bilinearly interpolated with aligned corners, shared across temporal slices. Each of 27 pre-LayerNorm blocks uses full axial 2D vision RoPE (theta 10000, 16 heads × 72), bidirectional attention within each temporal slice and GELU-tanh MLP. No deep-stack. Final per-patch LayerNorm **before** shuffle to width 4608, biased FC → exact GELU → FC to 2048. Scatter merged features over placeholders before broadcasting text embeddings. No learned tower/module geometry change.

For pure text all three rotary axes equal the logical position. In media spans assign `(t,h,w)` on the merged grid plus the span start; video timestamp-separated frames are separate `t=1` grids. Following text advances from the span start plus `max(grid_h,grid_w)//2`. Carry `rope_delta=max(valid_axis_positions)+1-valid_token_count` into continuation. An optional leading text position plane in `[4,B,T]` is dropped before RoPE. For QSA, `freq[j]=(1e7)**(-2*j/64)`, `j=0..31`; use H for `j=1,4,...,31`, W for `j=2,5,...,29`, T otherwise. Duplicate the 32 angles to length 64; rotate by half-split `[-x[32:64],x[:32]]`, pass the remainder unchanged. Index K uses the group-start axes, not a scalar compressed-key index.

## 10. Vocabulary and generation boundaries

248044 BPE ranks and 276 special/reserved slots; the Python tokenizer gives unnamed slots `<|reserved_token_ID|>` spellings through 248319. Token ids: endoftext 248044, im_start/end 248045/248046, vision_start/end 248053/248054, image/video_pad 248056/248057, think/end-think 248068/248069. Segment-wise chat encoding keeps control words in content ordinary; the system instruction includes `Reasoning effort is set to {level}.` (`xhigh`, `high`, `low`, `off`). The tokenizer declares EOS 248046, pad 248044, no automatic BOS. The text config's BOS/EOS are both 248044. **Generation stops on either 248046 or 248044**, BOS/pad 248044, sampling enabled, T=1.0, top-p=.95, top-k=20. Do not truncate the head for scoring.

The checkpoint also ships `tokenizer-compat/{tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,chat_template.jinja}` for other frontends. For oracle inputs use the root Python encoder, which distinguishes literal content from special-token segments before tokenization.

## 11. Precision boundaries (eager reference)

* BF16 parameters/activations; I64 PLE buffers stay integer. Offset RMSNorm uses FP32 variance and `1+w` multiply, then casts once to input dtype. HC projections, down/4, nonlinearities, elementwise product, stream mean, injection and residual additions yield BF16 tensors. PLE key/query product, sum, signed-root gate and gated value are activation-dtype operations.
* Text cos/sin evaluated in FP32 then **cast to BF16 before rotation**, including those retained for index group starts. Compressed K **mean in FP32 → BF16 → per-head offset norm → BF16 → rotate**. Do not score raw means. Index Q/K promote to FP32 for dot, ReLU, head sum and scaling; selection is integer. Main eager QK scores are activation dtype; softmax in FP32 then back to BF16 before multiplying V.
* GDN `a`, `A_log` promote to FP32 for log-decay; `sigmoid(b)` is BF16 first. Q/K L2 norm, state and delta updates are FP32, core output cast back. Output norm computes variance in FP32, casts the normalized vector before multiplying plain BF16 weight, multiplies by FP32 `sigmoid(z)` and casts back.
* Router logits BF16, softmax/top-8 renormalization FP32, selected weights cast back before expert accumulation. Head logits in model dtype; oracle computes logsumexp/logprobs across the complete vocab in FP32. `--fp32` promotes represented BF16 weights, not a different trained checkpoint. These are reference materializations, not a requirement for a fused kernel to duplicate every eager rounding.

## 12. Per-lane state and memory at 262,144 tokens

One committed prefix, payload only (exclude page tables, alignment, allocator overhead, scratch and transaction copies). Bytes assume BF16 activations and FP32 recurrent state:

| State | Geometry | Payload per lane |
|---|---|---:|
| Target full K,V | 10 × T × 2 heads × 256 × 2 planes | 5 GiB BF16 |
| Target compressed index K | 10 × floor(T/4) × 128 | 160 MiB BF16 |
| MTP KV + index K, if used | one additional QSA layer | 512 + 16 MiB |
| QSA raw tails, each QSA layer | 0–3 raw 128-wide keys + valid count and group-start position/rotary | ≤768 B keys/layer; HF pads to `4 × (128+64+64)` BF16 incl. cos/sin = 2 KiB/layer |
| GDN recurrent S | 30 × 32 × 128 × 128 | 60 MiB FP32 |
| GDN conv | 30 × 8192 × last 3 raw QKV columns | 1.40625 MiB (HF 4-slot update buffers: 1.875 MiB) |
| PLE conv | last 9 × 8192 normalized values | 144 KiB |
| N-gram history | 2 raw ids, EOS/segment boundary or equivalent EOS padding | 16 B as I64 plus bookkeeping |
| Target conditioning (and draft feedback during rounds) | last pre-mixer 4 × 2048 | 16 KiB per residual |

KV/index grow with context, not with the top-k budget. Four-bit codes alone lower target KV to 1.25 GiB (plus codec scales/metadata and **uncompressed** 160 MiB index keys). Save valid KV/index frontiers, tail and group-start axes together; save logical positions, token count, media delta, prefix/model/codec identity and next-token readout or sufficient hidden to reproduce it. Restore GDN, PLE, history and HC at the **same** accepted prefix, plus aligned MTP state if continuing proposals. Checkpoints for rollback are extra; rejected tokens may not survive in any published frontier. No vision activations needed after scatter and prefill.

Weights are shared among lanes: 105.84 GiB source payload including 38.15 GiB PLE table; a 68 B/row or 130 B/row host representation would use 10.13 or 19.37 GiB respectively. Runtime scratch scales with active chunk/lane count (HC 16 KiB/token, router ids/weights ×8, local QSA scores and selected indices); the eager Python reference uses dense attention masks and is not a 262k execution plan.

## 13. Exact tensor layout

Unless explicitly named, entries below have `.weight`. Braces denote alternatives, not extra axes. Target roots `model.language_model.embed_tokens` and `lm_head`: `[248320,2048]` each. Target/MTP `hyper_connection_mixer`: the HC below without `block_inject_weight`.

| Suffix relative to `model.language_model.layers.i` (also `mtp.layers.0` where applicable) | Shape(s) |
|---|---|
| `{attn,mlp}_hyper_connection.hc_norm`, `.input_mix_weight_down`, `.input_mix_weight_up`, `.block_inject_weight` | `[8192]`, `[256,8192]`, `[8192,256]`, `[4,8192]` |
| `linear_attn.in_proj_qkv`, `.in_proj_z`, `.{in_proj_a,in_proj_b}`, `.out_proj` (GDN only) | `[8192,2048]`, `[4096,2048]`, `[32,2048]`, `[2048,4096]` |
| `linear_attn.conv1d`, `.norm`; exact parameters `linear_attn.A_log`, `linear_attn.dt_bias` | `[8192,1,4]`, `[128]`; `[32]` each |
| `self_attn.q_proj`, `.{k_proj,v_proj}`, `.o_proj`, `.{q_norm,k_norm}` (QSA only) | `[8192,2048]`, `[512,2048]`, `[2048,4096]`, `[256]` |
| `self_attn.indexer.index_qk_proj`, `.{q_layernorm,k_layernorm}` | `[640,2048]`, `[128]` |
| `mlp.gate`; exact parameters `mlp.experts.gate_up_proj`, `mlp.experts.down_proj` | `[256,2048]`; `[256,1024,2048]`, `[256,2048,512]` |
| `mlp.shared_expert.{gate_proj,up_proj}`, `.down_proj`; `mlp.shared_expert_gate` | `[512,2048]`, `[2048,512]`; `[1,2048]` |
| `ple.key_proj`, `.value_proj`, `.{norm_key,norm_query,norm_conv}`, `.conv1d` (only target i=1) | `[8192,2048]`, `[2048,2048]`, `[8192]`, `[8192,1,4]` |
| `ple.ple_embedding.ngram_embedding.shard_{0..127}` | `[1250028,128]` each |
| I64 buffers `ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes}` (no `.weight`) | `[3]`, `[16]`, `[16]` |

MTP-only `mtp.pre_fc_norm_{embedding,hidden}`: `[2048]`,`[8192]`; `mtp.fc_{embedding,hidden}`: both `[2048,2048]`. All `model.visual` tensors below except `pos_embed` have a bias as well (shape = output width, same vector size as the weight for LayerNorm):

| Vision suffix | Weight shape |
|---|---|
| `patch_embed.proj`, `pos_embed` | `[1152,3,2,16,16]`, `[2304,1152]` |
| `blocks.{0..26}.{norm1,norm2}`, `.attn.qkv`, `.attn.proj` | `[1152]`, `[3456,1152]`, `[1152,1152]` |
| `blocks.{0..26}.mlp.{linear_fc1,linear_fc2}` | `[4304,1152]`, `[1152,4304]` |
| `merger.norm`, `.linear_fc1`, `.linear_fc2` | `[1152]`, `[4608,4608]`, `[2048,4608]` |

## 14. Running the text oracle

From the repository root, with the complete local checkpoint, CUDA PyTorch, pinned Transformers, NumPy, safetensors and tiktoken:

```sh
PY=/volume/venvs/qwen4-ref/bin/python
M=/volume/models/Qwen4-35B-A3B
R=tools/reference/qwen4_35b_a3b
D=/volume/work/qwen4/ref
echo '[{"role":"user","content":"What is the capital of France?"}]' | \
  "$PY" "$R/render_chat.py" --model "$M" --effort off > "$D/ids.jsonl"
"$PY" "$R/score.py" --model "$M" --ids "$D/ids.jsonl" --out "$D/scores.npz" --mtp \
  --taps "$D/taps" --positions 0 -1
"$PY" "$R/score.py" --model "$M" --ids "$D/ids.jsonl" --out "$D/two.npz" --layers 2 --check-two
```

Input: one nonempty integer array per line, one sequence per lane, **no padding or packing**. The scorer does no tokenization. `render_chat.py` runs the trusted local `encoding_qwen4.py` with the segment-level tiktoken rules of `tokenization_qwen4.py`, not a Jinja text round-trip. Use `--encoder-dir /volume/work/qwen4/ref-src` to select that source copy. The scorer instantiates actual HF modules on meta, assigns one block's checkpoint weights to CUDA, processes all sequences, and releases the block. Only PLE table lookup is replaced: read header offsets, mmap BF16 shards and gather the referenced rows. BF16 default; `--fp32` requires roughly twice the weight memory. Keep the corpus small enough for its activations and the longest sequence's eager QSA/GDN workspace.

NPZ uses flat position rows and `offsets` (`nseq+1`); `input_ids` has matching layout. `top_ids` (I32) and `top_logprobs` (FP32) are `[sum(lengths),K]` (`--top-k`, default 20). `logsumexp`, `argmax`, `next_logprob` are one value per position; last `next_logprob` is NaN (no teacher label). `mtp_*` has separate offsets: length `L-1` for `L` input ids, row `t` predicting `x[t+2]`. Optional taps are post-block, pre-mixer HC `[requested_positions,8192]` in FP32 files. To check greedy continuation, append `argmax[offsets[j+1]-1]` to sequence `j` and rescore; stop on either EOS. `--check-two` uses ordinary HF `Qwen4MoeForCausalLM.forward` truncated to the first two real GDN layers (including PLE), real final mixer/head, same row reader, and tests **every** logit, not just top-1. It is a streaming check, not a sparse-selection or MTP parity test.

**Real-weight check (RTX 4090, BF16, pinned eager Transformers):** At 59 positions across two chats, every one of the 248320 logits per position matched the plain two-layer model with zero tolerance. The full model wrote 59 target rows and 57 aligned MTP rows, with finite logsumexp throughout. Five greedy steps produced “The capital of France is” and “Two plus two equals four” for the capital and addition questions. Peak allocated CUDA memory was 1.65–1.66 GiB. This checks MTP execution and row alignment, not parity with SGLang kernels.

## 15. Evidence map

* Checkpoint revision in §1: `config.json`, processor JSONs, `generation_config.json`, `tokenization_qwen4.py:23–83,302–350`, `encoding_qwen4.py`, `model.safetensors.index.json` and all `model-*-of-00033.safetensors` headers. Hash constants and head offsets in §7 were also read from shard 33's three I64 tensors.
* [Transformers `e814abe910680a233bdf6be4892c45b4a2015185`, `modeling_qwen4_moe.py`](https://github.com/huggingface/transformers/blob/e814abe910680a233bdf6be4892c45b4a2015185/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py): norms/GDN `:76–120,136–648`; MoE `:651–747`; n-grams/PLE `:750–991`; rotary and indexer `:1041–1360`; main attention/HC/text schedule `:1375–1678`; vision/positions `:1705–2022,2055–2198`. `configuration_qwen4_moe.py:147–203` defines defaults and maps checkpoint layer types. See the mask implementation links in §4.
* MTP semantics, sharing, rotation and independent cross-checks: §8. The Python oracle adapts the official stem with pinned HF decoder numerics; it does not depend on SGLang serving kernels or NInfer output.

## 16. Chat frontend

* Use `encoding_qwen4.py`, not compat Jinja. Tokenize each segment independently, with **no NFC**. Only scaffolding recognizes added tokens: even `<think>` in a schema or argument is data. Adjacent text parts need not encode like their concatenation. Conversely, everything between the tool-call delimiters, including the dynamic function name, is **one** ordinary segment.
* Every mode adds a **separate first system message**, “Reasoning effort is set to ….” Tools go there, not in the caller's system message. `developer` becomes `system`. The reference defaults to high; the generation suffix ends in `<think>` or, for off, `<think></think>`, with no padding newline.
* History always has both think tags, even in off mode. `reasoning_content` takes precedence over `reasoning`; parts are joined before Python whitespace stripping. Assistant content is trimmed only at the two outer text edges, never through media. Disabling preservation clears reasoning **before the last user**, not before the last assistant or tool; without a user it clears nothing. Assistant text, calls and `im_end` carry labels, but not the following newline, media or think opener. The think closer is masked only for an empty off-mode thought.
* Tool-result runs sort stably only when **every** result matches the last assistant's call IDs (stringified; first duplicate wins). A missing `tool_call_id` falls back to `id`, an explicit null does not. This applies to media too, unlike compat Jinja. The ID and function name aren't rendered; tool content gets an extra newline before `im_end`. Replace only the single image/video **pad ID** with the corresponding Qwen-VL run, in rendered order; the outer vision delimiters remain even for timestamped video.
* Argument objects keep insertion order; a list of objects can repeat parameter names. String values are raw (not quoted or XML-escaped); other values and tool schemas use `json.dumps(ensure_ascii=False)` with default spaces. A JSON-encoded argument string must decode to an object or list of objects; a blank string means no arguments.
* The shipped parsers answer different questions. `encoding_qwen4.parse_assistant_response_ids` takes a **body including the prefilled think tags**, requires closed blocks, recognizes control IDs and has no schema. `qwen4_detector.Qwen4Detector` receives **decoded content**: it cannot identify reasoning/stop IDs or distinguish a literal tag spelling from a control token. NInfer consumes only newly generated IDs, keeps literal spellings as data, and uses the detector's call/argument semantics: normal content ends at the first call opener, later non-call text is suppressed, and an unfinished call emits nothing. Calls publish whole at close. Names are stripped, body CRLF becomes LF, duplicate parameters overwrite in place; schema `string` preserves `75001`, an untyped parameter goes through `json.loads`, and a failed type conversion keeps the raw text. Neither reasoning nor answer deltas are trimmed.
