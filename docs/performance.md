# Single-GPU serving performance

Tested Git revisions:

- Concurrent MTP3 decode saturation for the three measured artifact profiles:
  `26da9df7c1b3d3c04ea7bbd730271aa01d00742a`;
- Refreshed Qwen3.6-35B-A3B and Qwen3.8-27B NVFP4 MTP3:
  `f4f21cc36bd1a83cbc046f668719d591dc9c1e2e`;
- Qwen3.6-35B-A3B stored MTP3 response audit:
  `b1a220f028aa750f75bceb3522ac00bbaab7e42d`;
- Qwen3.6-35B-A3B DFlash block=8 (`k=7`):
  `0dc94097e8ec5c5bcf59b9e13e9d1852f504eb61`;
- Qwen3.8-27B NVFP4 accuracy and MTP0:
  `b3d4d0f50b868711c62432bbd68e746217a2f49a`;
- Qwen3.8-27B groupwise-int MTP3: `5ea3242a206cdb0c4c1beaeb9d8a3048e6248423`;
- Qwen3.6-35B-A3B MTP0 and Qwen3.8-27B groupwise-int MTP0:
  `0795169393cab0f2c16246d4bac20dee735dc2a4`.

The serving measurements characterize the two measured model IDs independently on one
NVIDIA GeForce RTX 5090. They cover long-context prefill and baseline decode with speculative
decoding disabled, plus long-reasoning and cross-scenario decode with MTP and DFlash. The 27B
results report its `groupwise-int` and `nvfp4` weight profiles separately. The concurrent
decode-saturation campaign measures the same three artifact profiles at C=1, 2, 4, and 8. The
[`inkling2_mini`](#inkling2_mini), [`qwen4_35b_a3b`](#qwen4_35b_a3b) and
[`muse_glimmer_1_5_30b`](#muse_glimmer_1_5_30b) sections, the 27B
[DFlash 2 comparison](#dflash-2-vs-mtp3), and the `sm_89` long-context prefill section at the end
of this file were measured on an RTX 4090 and are not comparable to the RTX 5090 tables.

The single-request corpus requests were submitted serially to a persistent `ninfer-serve` process
over the loopback OpenAI-compatible HTTP endpoint. Each reported corpus fixture used five fixed
seeds. Values are arithmetic mean ± sample standard deviation, and server warm-up completes before
the measured requests. The concurrent campaign has its own sustained-wave method below.

## Single-request serving performance method

| Setting | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32 GiB |
| CUDA compile/runtime | 13.1 / 13.1 |
| CUDA driver API | 13.3 for NVFP4 and refreshed 35B MTP3; 13.1 for the remaining single-request campaigns |
| Request mode | One active request, `stream=false` |
| Maximum context | 262,144 tokens; 131,072 for refreshed NVFP4 MTP3 |
| Prefill chunk | 1,024 tokens |
| KV cache | INT8 group-64 |
| CUDA Graph | Enabled |
| Prefix reuse | Disabled |
| Sampling | Temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.0 |
| Greedy profile | Exact argmax (`--sampling greedy` in the corpus runner) |
| MTP0 | no `--spec` |
| MTP3 | `--spec mtp --draft-tokens 3 --lm-head-draft` |
| DFlash block=8 | `--spec dflash --draft-tokens 7 --lm-head-draft` |

The MTP0 profile uses four Long NIAH prompts with approximately 8K, 64K, 128K, and 256K tokens.
Thinking is disabled and the output budget is 128 tokens. These runs measure prefill throughput,
server-internal time to first token, and baseline decode throughput at each context length. Content
scenarios are not repeated with MTP disabled because they do not change the baseline decode path.

The speculative-decode corpus contains three long-reasoning fixtures with thinking enabled and a
65,536-token output limit, followed by twelve fixtures covering code, story, translation, and
structured output. The cross-scenario fixtures disable thinking and use a 4,096-token output limit.
The tables report actual completion lengths rather than assuming that every request reaches its
limit.

Metrics are computed from the server's unrounded phase timings and speculative-decode counters:

```text
prefill_tok_s = prompt_tokens / prefill_seconds
server_ttft_ms = 1000 * (prepare_seconds + vision_seconds + prefill_seconds)
decode_tok_s = (completion_tokens - 1) / decode_seconds
spec_acceptance = accepted_tokens / drafted_tokens
spec_tokens_per_round = 1 + accepted_tokens / speculative_rounds
```

Decode throughput is a transport/execution measurement, not a correctness score. The response text,
finish reason, and fixture-level structural requirements are audited separately below. A request
that exhausts its output budget or enters a repetition loop remains useful as a sustained-decode
stress sample, but is not presented as a successfully completed task.

## Concurrent MTP3 decode saturation

The concurrent campaign uses the `long_decode_aime26_15` fixture with thinking enabled. The
rendered prompt is 293 tokens, and every request has an 8,192-token output budget. For each
concurrency C, the runner starts a fresh `ninfer-serve` process with `max_concurrency=C`, releases
C non-stream requests together using distinct fixed seeds, and waits for every HTTP response.
Startup and server warmup occur before the measured wave.

All points use an RTX 5090, CUDA 13.1 compile/runtime, CUDA driver API 13.3, stochastic sampling
(temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.0), INT8 group-64 KV, a 1,024-token
prefill chunk, CUDA Graphs, prefix reuse disabled, and
`--spec mtp --draft-tokens 3 --lm-head-draft`. Each request has a 16,384-token context ceiling.
`--kv-capacity auto` resolved to exactly `C * 16,384` tokens at every point.

Saturated throughput uses only complete one-second server intervals satisfying all of the following:

- computed prefill tokens are zero;
- `running=C`, `prefilling=0`, and `decode_ready=C`;
- at least one decode round completed;
- every decode round had exactly C rows.

Ramp-up, prefill, and drain intervals are excluded. The reported aggregate rate is:

```text
steady_decode_tok_s = sum(committed_decode_tokens) / sum(interval_seconds)
```

Wave makespan starts when the client threads are released and ends after the last complete HTTP
response. MTP acceptance is aggregated over the complete wave. Each row below is one sustained
wave rather than a repeated-sample mean.

| Model profile | C | Steady (s) | Avg batch | Aggregate decode tok/s | MTP acceptance | Speedup vs. C1 | Wave makespan (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B `groupwise-int` | 1 | 43.01 | 1.00 | 185.8 | 68.2% | 1.00× | 44.23 |
| Qwen3.8-27B `groupwise-int` | 2 | 65.01 | 2.00 | 247.0 | 69.0% | 1.33× | 66.67 |
| Qwen3.8-27B `groupwise-int` | 4 | 102.02 | 4.00 | 309.5 | 68.4% | 1.67× | 107.49 |
| Qwen3.8-27B `groupwise-int` | 8 | 118.02 | 8.00 | 535.0 | 68.3% | 2.88× | 125.20 |
| Qwen3.8-27B `nvfp4` | 1 | 39.01 | 1.00 | 202.4 | 69.3% | 1.00× | 40.46 |
| Qwen3.8-27B `nvfp4` | 2 | 39.01 | 2.00 | 399.7 | 71.4% | 1.97× | 41.82 |
| Qwen3.8-27B `nvfp4` | 4 | 44.01 | 4.00 | 699.7 | 69.3% | 3.46× | 47.92 |
| Qwen3.8-27B `nvfp4` | 8 | 55.01 | 8.00 | 1,146.9 | 68.6% | 5.67× | 58.57 |
| Qwen3.6-35B-A3B `groupwise-int` | 1 | 12.00 | 1.00 | 593.0 | 67.2% | 1.00× | 13.75 |
| Qwen3.6-35B-A3B `groupwise-int` | 2 | 17.00 | 2.00 | 877.7 | 68.2% | 1.48× | 18.87 |
| Qwen3.6-35B-A3B `groupwise-int` | 4 | 26.01 | 4.00 | 1,166.0 | 69.8% | 1.97× | 28.43 |
| Qwen3.6-35B-A3B `groupwise-int` | 8 | 48.01 | 8.00 | 1,313.8 | 67.3% | 2.22× | 50.20 |

All 45 requests reached their output limit, producing 368,640 completion tokens. The campaign
contained 608 complete full-batch steady intervals and had no request, CUDA, or out-of-memory
failure. At C=8, available device memory after startup was 2.66 GiB for 27B groupwise-int,
2.18 GiB for 27B NVFP4, and 4.38 GiB for 35B-A3B.

## Reproduction

Build `ninfer-serve` and prepare the registered `.ninfer` artifacts. The refreshed per-target
serving tables use:

```bash
python3 tools/bench/run_serve_concurrency.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_6_35b_a3b=out/qwen3_6_35b_a3b.ninfer \
  --mode mtp3 --suite corpus-makespan --concurrency 1 \
  --max-context 262144 --kv-capacity auto \
  --output profiles/bench/concurrent_corpus_35b_mtp3_20260811

python3 tools/bench/run_serve_corpus.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_8_27b=out/qwen3_8_27b.ninfer \
  --mode mtp3 \
  --output profiles/bench/serve_corpus_27b_mtp3_20260724

python3 tools/bench/run_serve_corpus.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_8_27b=out/qwen3_8_27b_nvfp4.ninfer \
  --mode mtp0 --sampling stochastic \
  --output profiles/bench/serve_corpus_27b_nvfp4_w8_20260731

python3 tools/bench/run_serve_concurrency.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_8_27b=out/qwen3_8_27b_nvfp4.ninfer \
  --mode mtp3 --suite corpus-makespan --concurrency 1 \
  --max-context 131072 --kv-capacity auto \
  --output profiles/bench/concurrent_corpus_27b_nvfp4_mtp3_20260811
```

The concurrent decode-saturation campaigns use:

```bash
python3 tools/bench/run_serve_concurrency.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_8_27b=out/qwen3_8_27b.ninfer \
  --mode mtp3 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 \
  --decode-tokens 8192 --max-context 16384 --kv-capacity auto \
  --output profiles/bench/concurrent_decode_27b_mtp3_20260811

python3 tools/bench/run_serve_concurrency.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_8_27b=out/qwen3_8_27b_nvfp4.ninfer \
  --mode mtp3 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 \
  --decode-tokens 8192 --max-context 16384 --kv-capacity auto \
  --output profiles/bench/concurrent_decode_27b_nvfp4_mtp3_20260811

python3 tools/bench/run_serve_concurrency.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_6_35b_a3b=out/qwen3_6_35b_a3b.ninfer \
  --mode mtp3 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 \
  --decode-tokens 8192 --max-context 16384 --kv-capacity auto \
  --output profiles/bench/concurrent_decode_35b_mtp3_20260811
```

Use `--mode dflash7` for the corresponding DFlash block=8 campaign; add `--sampling greedy` for
the exact-argmax profile.

Omit `--mode` and supply the two measured groupwise-int artifacts to run the complete published
MTP0/MTP3 campaign:

```bash
python3 tools/bench/run_serve_corpus.py \
  --serve build/apps/ninfer-serve \
  --artifact qwen3_6_35b_a3b=out/qwen3_6_35b_a3b.ninfer \
  --artifact qwen3_8_27b=out/qwen3_8_27b.ninfer \
  --output profiles/bench/serve_corpus_20260720
```

For the 27B NVFP4 accuracy run, start the model service with:

```bash
build/apps/ninfer-serve out/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 --port 18080 \
  --max-context 262144 --prefill-chunk 1024 --kv-dtype int8 \
  --spec mtp --draft-tokens 3 --lm-head-draft --vision off
```

Then run the repository's full 27B reasoning suite in a separate shell:

```bash
PYTHONPATH=eval eval/.venv/bin/python -m ninfer_eval run \
  --config eval/configs/qwen3_8_27b_reasoning.yaml \
  --suite reasoning_full
```

## `qwen3_6_35b_a3b`

### MTP0 context-length profile

| Prompt tokens | Samples | Prefill tok/s | Server TTFT (ms) | Decode tok/s |
|---:|---:|---:|---:|---:|
| 7,680 | 5 | 15,544.3 ± 242.4 | 500.2 ± 7.8 | 271.1 ± 3.6 |
| 64,512 | 5 | 10,809.0 ± 95.3 | 6,009.9 ± 52.6 | 242.9 ± 1.3 |
| 130,048 | 5 | 7,828.4 ± 34.1 | 16,693.3 ± 71.2 | 219.4 ± 1.6 |
| 260,096 | 5 | 5,157.1 ± 52.4 | 50,598.8 ± 519.7 | 188.2 ± 2.1 |

### MTP3 long-reasoning decode

| Fixture | Samples | Completion tokens | Decode tok/s | MTP acceptance | MTP tokens/round |
|---|---:|---:|---:|---:|---:|
| `long_decode_aime26_01` | 5 | 8,223.0 ± 2,224.1 | 726.2 ± 22.9 | 82.8% ± 3.4% | 3.48 ± 0.10 |
| `long_decode_aime26_15` | 5 | 65,536.0 ± 0.0 | 620.3 ± 8.1 | 72.7% ± 1.4% | 3.18 ± 0.04 |
| `long_decode_aime26_30` | 5 | 52,977.8 ± 11,849.6 | 671.9 ± 8.8 | 80.1% ± 2.7% | 3.40 ± 0.08 |

### MTP3 cross-scenario decode

Each category contains three fixtures and five seeds per fixture, for 15 samples.

| Category | Samples | Decode tok/s | MTP acceptance | MTP tokens/round |
|---|---:|---:|---:|---:|
| Code | 15 | 657.6 ± 34.3 | 70.3% ± 5.5% | 3.11 ± 0.16 |
| Story | 15 | 456.2 ± 36.6 | 38.0% ± 6.0% | 2.14 ± 0.18 |
| Translation | 15 | 649.7 ± 33.0 | 67.6% ± 5.1% | 3.03 ± 0.15 |
| Structured | 15 | 770.9 ± 29.3 | 89.1% ± 4.9% | 3.67 ± 0.15 |

### DFlash block=8 (`k=7`), stochastic sampling

The fixtures, five seeds, sampling parameters, and output limits are identical to MTP3. Different
speculative backends consume random values differently, so this is a fixed-workload comparison
rather than a token-identical paired-output comparison.

#### Long-reasoning decode

| Fixture | Samples | Completion tokens | Decode tok/s | DFlash acceptance | DFlash tokens/round |
|---|---:|---:|---:|---:|---:|
| `long_decode_aime26_01` | 5 | 8,495.4 ± 2,221.2 | 764.1 ± 55.6 | 65.2% ± 5.4% | 5.56 ± 0.38 |
| `long_decode_aime26_15` | 5 | 65,536.0 ± 0.0 | 584.0 ± 33.3 | 51.1% ± 3.7% | 4.58 ± 0.26 |
| `long_decode_aime26_30` | 5 | 53,330.4 ± 11,198.5 | 638.3 ± 15.8 | 56.4% ± 2.5% | 4.95 ± 0.17 |

#### Cross-scenario decode

| Category | Samples | Decode tok/s | DFlash acceptance | DFlash tokens/round |
|---|---:|---:|---:|---:|
| Code | 15 | 562.3 ± 36.2 | 43.0% ± 3.7% | 4.01 ± 0.26 |
| Story | 15 | 261.7 ± 51.1 | 12.1% ± 5.3% | 1.85 ± 0.37 |
| Translation | 15 | 490.8 ± 62.6 | 34.8% ± 6.3% | 3.44 ± 0.44 |
| Structured | 15 | 786.4 ± 124.7 | 66.5% ± 13.5% | 5.66 ± 0.94 |

#### Decode throughput versus MTP3

| Workload | MTP3 tok/s | DFlash tok/s | DFlash change |
|---|---:|---:|---:|
| `long_decode_aime26_01` | 726.2 | 764.1 | +5.2% |
| `long_decode_aime26_15` | 620.3 | 584.0 | -5.9% |
| `long_decode_aime26_30` | 671.9 | 638.3 | -5.0% |
| Code | 657.6 | 562.3 | -14.5% |
| Story | 456.2 | 261.7 | -42.6% |
| Translation | 649.7 | 490.8 | -24.5% |
| Structured | 770.9 | 786.4 | +2.0% |

### DFlash block=8 (`k=7`), greedy sampling

Greedy uses exact argmax; all other corpus and server settings remain unchanged. The five seeds
repeat the same deterministic generation path, so within-fixture standard deviation measures
runtime variation rather than output variation.

#### Long-reasoning decode

| Fixture | Samples | Completion tokens | Decode tok/s | DFlash acceptance | DFlash tokens/round |
|---|---:|---:|---:|---:|---:|
| `long_decode_aime26_01` | 5 | 6,692.0 ± 0.0 | 872.4 ± 3.3 | 74.4% ± 0.0% | 6.21 ± 0.00 |
| `long_decode_aime26_15` | 5 | 65,536.0 ± 0.0 | 651.6 ± 0.6 | 58.6% ± 0.0% | 5.10 ± 0.00 |
| `long_decode_aime26_30` | 5 | 65,536.0 ± 0.0 | 994.9 ± 3.4 † | 98.0% ± 0.0% | 7.86 ± 0.00 |

† The generation is a deterministic repetition loop, not a valid AIME response. The raw rate is
retained to describe what was measured, but is excluded from performance comparisons.

#### Cross-scenario decode

| Category | Samples | Decode tok/s | DFlash acceptance | DFlash tokens/round |
|---|---:|---:|---:|---:|
| Code | 15 | 599.8 ± 12.3 | 46.4% ± 1.4% | 4.25 ± 0.10 |
| Story | 15 | 291.5 ± 55.6 | 14.9% ± 5.7% | 2.04 ± 0.40 |
| Translation | 15 | 475.5 ± 50.6 | 33.0% ± 5.1% | 3.31 ± 0.36 |
| Structured | 15 | 869.0 ± 120.2 | 74.5% ± 13.1% | 6.21 ± 0.92 |

#### Decode throughput versus stochastic DFlash

| Workload | Stochastic tok/s | Greedy tok/s | Greedy change |
|---|---:|---:|---:|
| `long_decode_aime26_01` | 764.1 | 872.4 | +14.2% |
| `long_decode_aime26_15` | 584.0 | 651.6 | +11.6% |
| `long_decode_aime26_30` | 638.3 | 994.9 † | not comparable † |
| Code | 562.3 | 599.8 | +6.7% |
| Story | 261.7 | 291.5 | +11.4% |
| Translation | 490.8 | 475.5 | -3.1% |
| Structured | 786.4 | 869.0 | +10.5% |

### Speculative-decode output audit

The audit covers all 225 stored July responses from the 35B-A3B MTP3 stochastic-sampler, DFlash
stochastic-sampler, and DFlash greedy campaigns. It checks termination, exact repetition, and
fixture-specific mechanical constraints. AIME 1 was checked algebraically; the AIME 30 answer
(`393`) was checked by independent enumeration. This audit does not attempt to assign a subjective
quality score to prose or translations.

#### Long-reasoning answers

| Fixture | MTP3 stochastic sampler | DFlash stochastic sampler | DFlash greedy |
|---|---|---|---|
| `long_decode_aime26_01` | 5/5 correct, natural stop | 5/5 correct, natural stop | 5/5 correct, natural stop |
| `long_decode_aime26_15` | 0/5 answers; all reach 65,536-token limit | 0/5 answers; all reach 65,536-token limit | 0/5 answers; all reach 65,536-token limit |
| `long_decode_aime26_30` | 3/5 correct, 1 wrong, 1 no answer | 2/5 correct, 1 wrong, 2 no answer | 0/5 answers; all enter the same repetition loop |

The greedy AIME 30 response has an empty final-content field and fills its 65,536-token reasoning
budget. The exact line `Wait, $x_7 x_1 x_3$ is $x_7 x_1 x_3$.` occurs 2,406 times among 2,538
non-empty reasoning lines. Its 98.0% acceptance and 994.9 tok/s therefore characterize a highly
predictable pathological loop, not normal reasoning performance.

AIME 15 is also not a valid completion in any of the three campaigns: every sample exhausts the
budget without a boxed answer. Its output is long, non-convergent reasoning rather than the short
exact cycle seen in greedy AIME 30. The AIME 15 rates may be read only as sustained long-decode
throughput.

#### Cross-scenario outputs

| Category | MTP3 stochastic sampler | DFlash stochastic sampler | DFlash greedy |
|---|---|---|---|
| Code | 1/15 natural stops; 0/15 prompt-complete | 2/15 natural stops; 0/15 prompt-complete | 0/15 natural stops |
| Story | 9/15 natural stops; the nine Chinese outputs pass requested division and minimum length | 8/15 natural stops; the eight Chinese outputs pass requested division and minimum length | 10/15 natural stops; five Chinese dialogue outputs are under length |
| Translation | 15/15 natural stops; 15/15 pass structural checks | 15/15 natural stops; 15/15 pass structural checks | 15/15 natural stops; 15/15 pass structural checks |
| Structured | 0/15 satisfy the requested complete record/script contract | 0/15 satisfy the requested complete record/script contract | 0/15 satisfy the requested complete record/script contract |

The code prompts require complete runnable multi-file deliverables, but almost all outputs end at the
4,096-token limit. The three natural-stop exceptions also contain decisive contract failures: the
MTP3 CUDA response substitutes CUDA 12.8 and an older architecture list; the DFlash CUDA response
copies FP32 input into a half-sized 16-bit allocation and passes raw `unsigned short` values to BF16
intrinsics; and the DFlash Python response never writes its advertised JSONL event stream to the
configured log file. Code throughput is therefore a truncated-generation stress result, not
successful code-generation throughput.

All English mystery samples reach the output limit with an unfinished ending. The naturally stopped
Chinese stories have the requested chapter/act counts; the MTP3 and stochastic-DFlash samples also
meet their requested Chinese-character minima. Greedy's five dialogue stories contain 3,239 Chinese
characters each, below the requested 3,500. Story results are consequently a mixed normal/truncated
workload.

All translation outputs stop naturally. Each plain-document result preserves six sections and
provides at least twenty glossary entries; each Markdown result preserves heading levels, the
six-line table, all required inline identifiers, and the exact fenced JSON object. Translation is
the cleanest cross-scenario normal-completion comparison in this corpus.

The structured prompts intentionally exceed what these generations fit into 4,096 tokens. MTP3,
stochastic DFlash, and greedy DFlash produce only 49–60, 49–58, and 57 valid JSONL records,
respectively, versus the requested 160. Their complete-width CSV ranges are 122–139, 121–143, and
133 rows versus the requested 220. No SQL output satisfies all four tables, two views, at least 80
rows, and six final analytical queries. These high-acceptance results describe predictable partial
record generation only.

The exact-line and repeated-token scan found no other response with a short-cycle collapse comparable
to greedy AIME 30. Output-limit and prompt-compliance failures above remain material even when no
repetition loop is present.

## `qwen3_8_27b`

### EvalScope reasoning accuracy

Both weight profiles were evaluated through NInfer's OpenAI-compatible serving route with thinking
enabled, MTP=3, and a 262,144-token context limit. EvalScope 1.9.0 used 0-shot prompts, rule-based
scoring, and one sample per problem with temperature 0.6, top-p 0.95, top-k 20, presence penalty
1.0, and seed 42. All 258 samples completed and were scored for each profile.

| Weights ID | AIME 2025 | AIME 2026 | GPQA-Diamond |
|---|---:|---:|---:|
| `groupwise-int` | 86.67% (26 / 30) | 93.33% (28 / 30) | 86.87% (172 / 198) |
| `nvfp4` | 93.33% (28 / 30) | 93.33% (28 / 30) | 84.34% (167 / 198) |

These are single-sample results under the stated evaluation profile, not pass@k scores. Each
benchmark remains independently reportable; no combined score is computed. The `groupwise-int`
row predates the importance-weighted encoder below.

### Importance-weighted quantization

Recipe `qwen3_8_27b-v2` replaces the maximum-absolute-value group scale of `qwen3_8_27b-v1` with
the importance-weighted scale search of
[`tensor-formats.md`](maintainer/tensor-formats.md) Section 7. Both artifacts have the same formats,
the same 18,210,531,328 bytes and the same kernels, so throughput does not change. Measured on
2026-11-12 on the RTX 4090.

Next-token KL divergence and top-1 agreement against the BF16 checkpoint, from the 2026-11-12
`tools.parity.qwen3_8_27b.weight_kld` (BF16 arithmetic on both sides, every position) on the 48
held-out 2,048-token windows that calibration never reads (12 per domain, 98,304 tokens). The tool
now scores FP32 arithmetic on decoded weights against the checkpoint's FP32 forward; the v2 result
under that rule is in [`qwen4-35b-a3b-artifact.md`](maintainer/qwen4-35b-a3b-artifact.md)
Section 14.

| Domain | v1 mean KLD | v2 mean KLD | v1 top-1 | v2 top-1 |
|---|---:|---:|---:|---:|
| Agentic tool use | 0.7104 | 0.5306 | 87.87% | 90.05% |
| Chat | 0.0709 | 0.0463 | 93.97% | 95.24% |
| Code | 0.0324 | 0.0224 | 94.51% | 95.63% |
| Reasoning | 0.0332 | 0.0215 | 95.82% | 96.62% |
| All | 0.2117 | 0.1552 | 93.04% | 94.38% |

Mean KLD falls by 26.7%, and p99 KLD over all tokens falls from 6.27 to 3.77. The agentic windows
come from one held-out trajectory, so that row has the widest uncertainty. The comparison runs a
reference forward pass in PyTorch with each artifact's decoded weights. It does not include the KV
codec or activation quantization.

Served behavior, v1 and v2 on the same build:

| Check | v1 | v2 |
|---|---:|---:|
| MTP3 acceptance, 30 requests | 56.2% | 57.6% |
| MTP3 tokens per round | 2.68 | 2.73 |
| Decode tok/s per request at concurrency 3 | 96.5 | 99.5 |
| `qwen3.8-27b-decision-1` development accuracy, 1,264 questions | 87.10% | 87.18% |
| `qwen3.8-27b-decision-1` development Brier score | 0.1841 | 0.1825 |

The MTP workload is the three `long_decode_aime26` fixtures and the twelve cross-scenario fixtures,
seeds 42 and 43, `rk4v4` KV, thinking replies capped at 16,384 tokens and other replies at 4,096.
The decision check serves `qwen3.8-27b-decision-1` with BF16 KV. Its v1 accuracy matches the development row
in [`qwen3.8-27b-lora-adapters.md`](maintainer/qwen3.8-27b-lora-adapters.md). The
`qwen3.8-27b-decision-1` and `caveman-1` adapters predate v2 and were not retrained for it. `caveman-1` passes
the real-artifact LoRA test on v2.

### `groupwise-int`

#### MTP0 context-length profile

| Prompt tokens | Samples | Prefill tok/s | Server TTFT (ms) | Decode tok/s |
|---:|---:|---:|---:|---:|
| 7,680 | 5 | 3,218.1 ± 4.3 | 2,392.4 ± 3.0 | 77.6 ± 0.1 |
| 64,512 | 5 | 2,655.9 ± 2.9 | 24,335.7 ± 25.2 | 70.7 ± 0.1 |
| 130,048 | 5 | 2,185.3 ± 0.3 | 59,590.3 ± 8.9 | 64.5 ± 0.1 |
| 260,096 | 5 | 1,614.8 ± 0.6 | 161,221.8 ± 62.5 | 54.8 ± 0.1 |

#### MTP3 long-reasoning decode

| Fixture | Samples | Completion tokens | Decode tok/s | MTP acceptance | MTP tokens/round |
|---|---:|---:|---:|---:|---:|
| `long_decode_aime26_01` | 5 | 10,686.2 ± 553.8 | 175.4 ± 1.0 | 77.9% ± 0.9% | 3.34 ± 0.03 |
| `long_decode_aime26_15` | 5 | 61,604.2 ± 5,677.9 | 161.9 ± 2.8 | 73.4% ± 1.7% | 3.20 ± 0.05 |
| `long_decode_aime26_30` | 5 | 47,339.8 ± 9,162.2 | 172.2 ± 0.9 | 78.8% ± 0.8% | 3.36 ± 0.02 |

#### MTP3 cross-scenario decode

Each category contains three fixtures and five seeds per fixture, for 15 samples.

| Category | Samples | Decode tok/s | MTP acceptance | MTP tokens/round |
|---|---:|---:|---:|---:|
| Code | 15 | 167.0 ± 5.4 | 72.3% ± 3.5% | 3.17 ± 0.11 |
| Story | 15 | 112.6 ± 9.4 | 37.8% ± 5.9% | 2.13 ± 0.18 |
| Translation | 15 | 161.5 ± 11.3 | 68.3% ± 7.2% | 3.05 ± 0.22 |
| Structured | 15 | 193.0 ± 18.8 | 88.7% ± 11.7% | 3.66 ± 0.35 |

### `nvfp4`

The fixtures, seeds, sampling parameters, output limits, and runtime options are identical to the
groupwise-int serving campaign. Quantization can change sampled tokens, so the MTP3 results are a
fixed-workload comparison rather than a token-identical output comparison.

#### MTP0 context-length profile

| Prompt tokens | Samples | Prefill tok/s | Server TTFT (ms) | Decode tok/s |
|---:|---:|---:|---:|---:|
| 7,680 | 5 | 11,191.5 ± 70.2 | 692.5 ± 4.3 | 86.4 ± 0.5 |
| 64,512 | 5 | 6,298.5 ± 97.6 | 10,288.6 ± 159.3 | 78.0 ± 1.2 |
| 130,048 | 5 | 4,204.7 ± 14.1 | 31,012.5 ± 104.6 | 71.2 ± 0.2 |
| 260,096 | 5 | 2,510.6 ± 16.8 | 103,761.1 ± 698.8 | 59.9 ± 0.3 |

#### MTP3 long-reasoning decode

| Fixture | Samples | Completion tokens | Decode tok/s | MTP acceptance | MTP tokens/round |
|---|---:|---:|---:|---:|---:|
| `long_decode_aime26_01` | 5 | 12,053.4 ± 820.9 | 231.0 ± 3.0 | 80.2% ± 1.2% | 3.41 ± 0.04 |
| `long_decode_aime26_15` | 5 | 63,109.0 ± 5,426.9 | 213.1 ± 4.2 | 76.3% ± 2.0% | 3.29 ± 0.06 |
| `long_decode_aime26_30` | 5 | 57,166.4 ± 9,204.9 | 223.3 ± 1.8 | 81.1% ± 1.5% | 3.43 ± 0.04 |

#### MTP3 cross-scenario decode

Each category contains three fixtures and five seeds per fixture, for 15 samples.

| Category | Samples | Decode tok/s | MTP acceptance | MTP tokens/round |
|---|---:|---:|---:|---:|
| Code | 15 | 220.3 ± 8.2 | 74.2% ± 4.0% | 3.23 ± 0.12 |
| Story | 15 | 148.8 ± 11.6 | 39.2% ± 5.7% | 2.18 ± 0.17 |
| Translation | 15 | 213.6 ± 12.2 | 70.5% ± 6.0% | 3.12 ± 0.18 |
| Structured | 15 | 252.2 ± 16.3 | 89.8% ± 8.0% | 3.69 ± 0.24 |

The baseline and speculative-decode suites intentionally measure different supported workloads.
No per-scenario baseline/speculative speedup is reported.

### DFlash 2 vs MTP3

Measured on 2026-11-24 on one RTX 4090 (24 GB, `sm_89`, 480 W power limit, driver 615.71.09,
CUDA 13.4.92, Release), so these figures are not comparable to the RTX 5090 tables above. The
artifact is the v2 `groupwise-int` conversion with the DFlash 2 drafter appended
(`qwen3_8_27b.dflash2.ninfer`); MTP3 ran on the same file. Every run used `ninfer-serve` with
`rk4v4` KV, `--lm-head-draft`, `--max-context 16384`, prefix reuse and the continuation cache off,
and stochastic sampling (temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.0).

The workload is the three `long_decode_aime26` fixtures, capped at 8,192 completion tokens, and the
twelve cross-scenario fixtures at their 4,096-token limit. At B=1 each fixture runs once with the
first seed. At B=3 a wave submits three requests together. A long wave runs one fixture with three
seeds, and a scenario wave runs the three fixtures of one category with the first seed. Throughput is total completion
tokens divided by total wave wall time, so it includes the short prefills. Tokens per round
counts accepted drafts plus the target token. The clock column is the mean SM clock and board power
over the run; no run throttled, and the hottest reading was 57 °C.

B=1:

| Mode | All tok/s (tokens/round) | Long | Scenarios | vs MTP3 | Clock |
|---|---:|---:|---:|---:|---|
| MTP3 | 114.1 (2.92) | 102.9 | 120.3 | | not logged |
| DFlash K=5 | 133.6 (3.73) | 125.5 | 138.6 | +17.1% | 2716 MHz, 389 W |
| DFlash K=7 | 137.2 (4.36) | 123.7 | 145.4 | +20.2% | 2716 MHz, 387 W |

B=3, aggregate over the wave:

| Mode | All tok/s (tokens/round) | Long | Scenarios | vs MTP3 | Clock |
|---|---:|---:|---:|---:|---|
| MTP3 | 276.5 (2.92) | 270.6 | 286.3 | | 2715 MHz, 396 W |
| DFlash K=3 | 262.6 (2.92) | 265.3 | 258.2 | -5.0% | 2715 MHz, 403 W |
| DFlash K=4 | 282.9 (3.30) | 282.8 | 283.1 | +2.3% | 2715 MHz, 411 W |
| DFlash K=5 | 246.9 (3.67) | 246.0 | 248.3 | -10.7% | 2716 MHz, 373 W |
| DFlash K=7 | 251.5 (4.17) | 244.8 | 262.8 | -9.0% | not logged |

With one request, DFlash K=7 decodes about 20% faster than MTP3. It is faster on every fixture
except the two Chinese stories, where it is 12% and 19% slower. With three requests, the target
verifies `K+1` positions per request in every round, and longer drafts cost more than they gain.
Only K=4 matches MTP3. Its +2.3% is within noise, since an earlier MTP3 run of the same workload
measured 279.9 tok/s, 1.2% above the run in the table. K=4 leads on code, structured output and
long reasoning, and trails on stories and translation. Each cell is a single run, so
per-category differences carry sampling noise.

At B=1 with `rk4v4`, both modes fit the native 262,144-token context. DFlash plans 22.46 GiB and
leaves 960 MiB free after startup, against 1.53 GiB for MTP3. The resident weights are 17.38 GiB
with the drafter and 16.67 GiB with MTP; the drafter's sliding-window KV adds 80 MiB per request.
MTP3 stays the recommended mode. DFlash is an opt-in for single-stream decode, with K=7 for one
request and K=4 for several.

## `inkling2_mini`

Unless a section says otherwise, the Inkling 2 Mini results were measured on 2026-11-21 on one
RTX 4090 (24 GB, `sm_89`, 480 W power limit, driver 615.71.09, CUDA 13.4.92, Release) with the
`inkling2_mini.ninfer` artifact, CUDA Graphs on, 2,048-token prefill chunks and no drafter. Each
point is one run.

### Decode throughput

Greedy decode of 256 tokens after a code prompt, in tok/s. Batched cells are aggregate /
per-request and cover only the window in which every request was decoding.

```bash
build/bench/ninfer_inkling2_decode_bench --weights inkling2_mini.ninfer \
  -b B -p CONTEXT -n 256 --prompt code --greedy --kv-dtype rk4v4|bf16
```

| Context | KV | B=1 | B=2 | B=3 |
|---|---|---:|---:|---:|
| 4,096 | `rk4v4` | 130.70 | 204.62 / 102.31 | 257.22 / 85.74 |
| 32,768 | `rk4v4` | 124.92 | 190.39 / 95.20 | 238.67 / 79.56 |
| 131,072 | `rk4v4` | 108.15 | 155.87 / 77.94 | 184.43 / 61.48 |
| 4,096 | BF16 | 129.13 | | |

Only the 8 global visits read the full context; the 40 sliding visits read at most 1,024 keys. At
B=1, going from 4k to 128k costs 17% of the decode rate.

### Cold prefill

B=1, `rk4v4`, one fresh server per prompt length N. Every request log showed a full reset and
computed prefill tokens equal to the prompt length. `prefill_tok_s` comes from the structured
request log, as in the [RTX 4090 prefill section](#rtx-4090-sm_89-long-context-prefill). The
prompts are random dictionary words with seed 0: 2,565, 20,723 and 82,966 words (W below).

```bash
build/apps/ninfer-serve inkling2_mini.ninfer --kv-dtype rk4v4 --max-concurrency 1 \
  --max-context $((N + 512)) --prefill-chunk 2048 \
  --continuation-cache off --no-prefix-reuse --vision off --request-log-jsonl FILE
python3 scripts/prefill_probe.py --model inkling-2-mini --url URL --log FILE --max-tokens 1 \
  --targets N --words-per-token "$(python3 -c "print((W + 0.1) / N)")"
```

| Tokens | Prefill (s) | tok/s | Median SM MHz | Median board W |
|---:|---:|---:|---:|---:|
| 4,096 | 0.911 | 4,495.8 | 2,678 | 96 (2 samples) |
| 32,768 | 9.024 | 3,631.0 | 2,730 | 400 |
| 131,072 | 62.195 | 2,107.4 | 2,730 | 360 |

The 4,096-token prefill ends within one second, so the power sampler caught only two samples and
its board power does not represent the run. The SM clock held at 2,730 MHz on the longer runs, so
the lower rate at length is not throttling.

With the larger NVFP4 expert tiles and precomputed relative-attention bias, cold prefill improved
28–31% in a separate before/after run. Both builds served the same three prompts in order on one
server per build: `--max-context 140000 --kv-capacity 140000`, `rk4v4`, chunk 2048, continuation
cache off and no prefix reuse. The probe used `--targets 4096,16384,32768` and its default word
count; the table shows actual computed tokens. Median SM clocks for samples above 200 W were
2,715 MHz before and 2,730 MHz after (median board power 389 and 410 W).

| Computed prompt tokens | Before (tok/s) | After (tok/s) | Gain |
|---:|---:|---:|---:|
| 4,901 | 4,349 | 5,582 | 28.3% |
| 19,365 | 3,938 | 5,085 | 29.1% |
| 38,839 | 3,452 | 4,520 | 30.9% |

The same build on the method of the first table (one server, `--max-context 262144 --kv-capacity
262144`, 2,718 MHz mean SM clock, 399 W, 2026-11-24) prefills 4,096 / 32,768 / 131,072 tokens at
5,699.3 / 4,630.8 / 2,797.1 tok/s, 27 to 33% above the first table.

### Context capacity

The largest `--max-context`, in tokens, for which `--kv-capacity auto` sizes the shared KV pool
(64-token pages, default 1 GiB headroom) to hold that context for each of B lanes at once. These
are planner results after loading the weights, not served requests. "All" is Text, Vision and
DSpark K=7 together.

| Features | BF16, B=1 | BF16, B=3 | `rk4v4`, B=1 | `rk4v4`, B=3 |
|---|---:|---:|---:|---:|
| Text (`--vision off`) | 124,800 | 37,376 | 262,144 | 140,736 |
| Text + resident Vision (`--vision on`) | 97,088 | 27,392 | 262,144 | 103,168 |
| Text + DSpark K=7 | 89,024 | 25,728 | 256,384 | 74,176 |
| All | 66,048 | 17,408 | 190,208 | 50,176 |

At `rk4v4` and B=1, Text and Text + Vision stop at 262,144 tokens, the relative-attention Op's
visible-key limit, before device memory runs out.

With `--vision dynamic`, this is **text capacity**: an image needs room for its prompt and the
encoder lease together. `ninfer_vision_capacity ARTIFACT off|on|dynamic` measures the maximum
per-lane context using the production planner after loading the weights. The placement comparison
below reports **per-lane context / total auto KV tokens** from the same benchmark, rather than
reusing the earlier Inkling feature measurements above.

| Model and KV configuration | Off | On (resident) | Dynamic |
|---|---:|---:|---:|
| Inkling 2 Mini, BF16, B=1 | 130,624 / 130,624 | 97,088 / 97,088 | 130,560 / 130,560 |
| Inkling 2 Mini, `rk4v4`, B=3 | 148,032 / 444,096 | 103,168 / 309,504 | 147,968 / 443,904 |
| Qwen3.8-27B, `rk4v4`, B=1 | 262,144 / 262,144 | 262,144 / 262,144 | 262,144 / 262,144 |
| Qwen3.8-27B, `rk4v4`, B=3 | 106,944 / 320,832 | 94,464 / 283,392 | 106,880 / 320,640 |

Dynamic rounds the persistent allocation to a whole CUDA VMM granule. Here it finished at the
same per-lane context as off for Qwen B=1 and one 64-token page per lane below off otherwise.

The benchmark's `ttft` mode compares the first image, a repeat with prefix reuse disabled, and a
repeat immediately after a text prefill that occupied the entire pool.

Dynamic Vision TTFT on one RTX 4090, in milliseconds (one observation per condition, 80×80
image, BF16 KV, CUDA Graphs, no continuation cache):

| Model | First image after startup | Repeat, weights cached | After full-pool text prefill |
|---|---:|---:|---:|
| Qwen3.8-27B | 346 | 131 | 153 |
| Inkling 2 Mini | 107 | 39 | 87 |

### Decode time budget

An `nsys` profile of B=1 decode at a 4k context, taken after optimization, attributes about 5.4 GB
of DRAM traffic to each token: 2.59 GB of dense weights, 0.93 GB of unembedding and 1.84 GB of
experts. At the card's bandwidth that puts the floor near 6 ms per token, against 7.66 ms
measured. Prefetching the next attention projection's weights into L2 during the
latency-bound kernels before it took decode from 8.18 to 7.66 ms per token. The prefetch design is
in [the model reference](maintainer/inkling-2-mini-model.md#174-l2-weight-prefetch).

### DSpark decode

Measured on one RTX 4090 (`sm_89`, CUDA 13.4) on 2026-11-21. Setup: the Inkling 2 Mini `.ninfer`
artifact, `rk4v4` KV, CUDA Graphs, the continuation cache off, and 4,096-token prompts. Each
request generates 256 tokens. One B=3 batch submits three prompts taken from different offsets of
the same corpus. The prompt kinds are:

- **docs**: the repository's Markdown, asked to continue;
- **code**: its C++ sources, asked to continue;
- **chat**: the docs, with a step-by-step reasoning question appended.

```bash
build/bench/ninfer_inkling2_decode_bench --weights inkling2_mini.ninfer --kv-dtype rk4v4 \
  -b 1 -n 256 --prompt code [--greedy] [--dspark 3]
```

Decode tok/s, aggregate over the batch. "Sampled" uses the model's default sampling parameters.

| Prompt | Sampling | B=1, no drafter | B=1, K=3 | B=3, no drafter | B=3, K=3 |
|---|---|---:|---:|---:|---:|
| docs | greedy | 130.8 | 170.5 (+30%) | 266.2 | 278.3 (+5%) |
| code | greedy | 130.6 | 190.9 (+46%) | 258.4 | 335.9 (+30%) |
| chat | greedy | 131.0 | 209.6 (+60%) | 266.3 | 333.8 (+25%) |
| docs | sampled | 130.7 | 174.4 (+33%) | 264.4 | 318.1 (+20%) |
| code | sampled | 130.7 | 145.9 (+12%) | 261.1 | 308.8 (+18%) |
| chat | sampled | 130.8 | 179.5 (+37%) | 265.4 | 294.7 (+11%) |

Without a drafter, a decode round costs 7.66 ms at B=1 and 11.3 ms at B=3. With K=3, a round of
one draft and one four-position verify costs 14.5 ms at B=1 and 24 to 26 ms at B=3. Each round
yields 2.1 to 3.1 tokens per request. Each cell is one 256-token generation per request, so the
sampled cells carry sampling noise. For example, code at B=1 measured 2.13 tokens per round with
K=3 and 2.54 with K=2. In every greedy cell, the tokens with DSpark were identical to the tokens
without it.

The verify width sets the cost. A round's verify of `K+1` positions routes each position to its
own eight experts, so it reads the union of their weights. At B=1, the expert projection of a K=7
round takes 8.4 ms, against 1.9 ms for one decode token. The draft itself takes about 2.6 ms.
Draft-length sweep, greedy, on docs unless the row says code:

| B | No drafter | K=1 | K=2 | K=3 | K=4 | K=5 | K=7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 130.8 | 150.2 | 168.3 | 170.5 | 170.0 | 164.0 | 150.6 |
| 3 | 266.2 | 280.0 | 288.6 | 278.3 | | | 212.1 |
| 3, code | 258.4 | | 322.8 | 335.9 | | | |

K=3 is the recommended setting at both batch sizes. K=2 leads by 4% on docs at B=3 and trails
elsewhere. K=7 loses to plain decoding at B=3. The expert route that makes small verifies cheap is
the per-slot projection, which the Op uses through 24 tokens per call. The grouped route,
previously used above 8 tokens, cost 28.4 ms per B=3, K=2 round against 22.3 ms.

### LoRA adapters

Measured on 2026-11-22 on the same card (driver 615.71.09, CUDA 13.4, SM clock 2,615-2,730 MHz)
with `rk4v4` KV and greedy decoding after a 4,096-token prompt. Each adapter is rank 16 on all
24 layers, alone in a one-slot pool. Decode generates 256 tokens. Prefill is a 4,096-token
prompt in 2,048-token chunks, three runs each, with the decision adapter's trained factors
converted as a generative adapter.

```bash
build/bench/ninfer_inkling2_decode_bench --weights inkling2_mini.ninfer --kv-dtype rk4v4 \
  --greedy -p 4096 -n 256 -b B [--lora-dir DIR --lora-slots 1 --adapter NAME]
```

| Adapter | B=1 decode | B=3 decode, aggregate | Prefill | Slot |
|---|---:|---:|---:|---:|
| none | 131.0 tok/s | 263.3 tok/s | 4,258 tok/s | |
| attention sites | 121.6 (−7.2%) | 246.5 (−6.4%) | 3,920 (−7.9%) | 20.4 MiB |
| attention and expert sites | 118.5 (−9.5%) | 244.7 (−7.1%) | | 776.4 MiB |

Decode misses the 5% cost target. Rows without an adapter skip the LoRA kernels. The six
pre-attention sites share one grouped shrink and expand call, and most of the remaining cost is
graph serialization, not kernel time. The adapted decode graph adds about 240 nodes that run in
series, and `sm_89` has no programmatic dependent launch to overlap them.

An adapter pool also costs KV capacity. `--kv-capacity auto` with `rk4v4`, four lanes and
`--max-context 262144` resolves the shared pool to:

| Pool | KV capacity | Change |
|---|---:|---:|
| none | 420,480 tokens | |
| one attention chat adapter | 390,336 | −30,144 |
| one attention and expert chat adapter | 299,200 | −121,280 |
| `inkling-2-mini-decision-1` | 291,136 | −129,344 |
| `inkling-2-mini-decision-1` and an attention chat adapter, two slots | 288,512 | −131,968 |

Any pool doubles the CUDA Graph allowance from 192 to 384 MiB, because base and adapted rows
capture separate graph families. A pool with a decision adapter also reserves a 161.8 MiB
long-branch save region per lane, 0.63 GiB across four lanes, and 209 MiB more workspace. These
costs, not the 23 MiB slot, account for most of the decision adapter's loss.

### System One decisions

Measured with the same card and toolchain on 2026-11-22. One lane, a 73,728-token context and
KV capacity, `inkling-2-mini-decision-1`, and the probe of the
[Qwen decision measurement](#system-one-decision-latency). Its 8,205- and 65,000-token targets
prepare 8,219 and 62,611 Inkling tokens. Q = 1, 6 and 16 give 2, 18 and 47 options over 17, 124
and 327 branch tokens, each in one pass. The probe measures points at 301 and 8,219 tokens five
times, and points at 62,611 tokens three times. The table gives medians in ms, BF16 / `rk4v4`.
Cached states stay in L1 with `--continuation-cache-l1-mib 4096`. Cold states use
`--continuation-cache off --no-prefix-reuse`.

```bash
build/apps/ninfer-serve inkling2_mini.ninfer --lora-dir lora/inkling-2-mini --kv-dtype bf16 \
  --max-context 73728 --kv-capacity 73728 --max-concurrency 1 \
  --continuation-cache-l1-mib 4096 --vision off --request-log-jsonl decisions.jsonl
python3 scripts/decision_probe.py --url http://127.0.0.1:8080 --model inkling-2-mini-decision-1 \
  --log decisions.jsonl --mode cached --states 301,8205 --questions 1,6,16 --repeats 5
```

| State tokens | Cached, Q = 1 | Q = 6 | Q = 16 | Cold, Q = 1 | Q = 6 | Q = 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 301 | 27.1 / 27.1 | 60.1 / 60.1 | 82.1 / 82.4 | 105.3 / 105.3 | 138.7 / 138.6 | 160.7 / 160.7 |
| 8,219 | 28.5 / 28.6 | 70.0 / 70.3 | 107.6 / 109.0 | 2,086 / 2,090 | 2,128 / 2,132 | 2,166 / 2,173 |
| 62,611 | 31.3 / 31.1 | 90.8 / 89.0 | 160.5 / 156.5 | 21,926 / 21,179 | 21,986 / 21,252 | 22,061 / 21,311 |

Cold state prefill runs at 3,870 tok/s for 301 tokens, 4,000 / 3,990 for 8,219, and
2,860 / 2,960 for 62,611. Inkling decisions run the same native A4/A8 expert routes as chat
prefill, so they keep chat's prefill rate. The KV codec moves cached
latency by at most 3%.

## `qwen4_35b_a3b`

The Qwen4-35B-A3B results were measured on 2026-12-09 on one RTX 4090 (24 GB, `sm_89`, 480 W power
limit, driver 620.70.10) with a CUDA 13.5 Release build and the `qwen4_35b_a3b.v4.ninfer` artifact.
Every run used `rk4v4` KV, CUDA Graphs, 1,024-token prefill chunks, `--vision off`, prefix reuse
disabled and the continuation cache off. `nvidia-smi` logged the SM clock and board power every
200 ms. Each point is one run.

### Decode saturation

The method is that of [Concurrent MTP3 decode saturation](#concurrent-mtp3-decode-saturation): the
`long_decode_aime26_15` fixture with thinking enabled (305 prompt tokens with Qwen4's encoder), an
8,192-token output budget, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.0, distinct
seeds per request, and one fresh server per point. Rates count only full-batch steady intervals.
Qwen4 MTP drafts with the full output head, so the runner passes no `--lm-head-draft`.

```bash
python3 tools/bench/run_serve_concurrency.py --serve build/apps/ninfer-serve \
  --artifact qwen4_35b_a3b=qwen4_35b_a3b.ninfer --mode mtp0 --mode mtp2 --mode mtp3 \
  --suite decode-saturation --concurrency 1 --concurrency 4 --concurrency 8 \
  --decode-tokens 8192 --max-context 16384 --kv-capacity auto --kv-dtype rk4v4 --output DIR
```

| MTP draft tokens | C | Steady tok/s | Acceptance | Tokens per round | Mean SM MHz | Mean board W |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 193.6 | | 1.00 | 2,715 | 277 |
| 0 | 4 | 532.9 | | 1.00 | 2,730 | 336 |
| 0 | 8 | 814.4 | | 1.00 | 2,724 | 381 |
| 2 | 1 | 303.8 | 70.2% | 2.40 | 2,729 | 323 |
| 2 | 4 | 673.6 | 64.2% | 2.28 | 2,730 | 405 |
| 2 | 8 | 905.6 | 65.9% | 2.32 | 2,724 | 441 |
| 3 | 1 | 305.8 | 59.1% | 2.77 | 2,730 | 345 |
| 3 | 4 | 661.3 | 54.8% | 2.64 | 2,730 | 427 |
| 3 | 8 | 832.8 | 57.0% | 2.71 | 2,716 | 437 |

All 39 requests reached their output limit. Two draft tokens match three at one lane and beat it at
four and eight lanes, where the third draft's lower acceptance no longer pays for its wider verify.
Two is the recommended setting. The mean SM clock stayed between 2,715 and 2,730 MHz and mean
board power below 441 W, under the 480 W limit. At C=8, free device memory after startup was
1.79 GiB without MTP and 1.20 GiB with it.

### Cold prefill

One server held one lane at the full context. A 4,096-token warmup request preceded the measured
prompts, which are random dictionary words from `scripts/prefill_probe.py`. Every request log showed
computed prefill tokens equal to the prompt tokens.

```bash
build/apps/ninfer-serve qwen4_35b_a3b.ninfer --max-context 262144 --kv-capacity 262144 \
  --max-concurrency 1 --kv-dtype rk4v4 --continuation-cache off --no-prefix-reuse --vision off \
  --request-log-jsonl FILE
python3 scripts/prefill_probe.py --model qwen4-35b-a3b --url URL --log FILE \
  --targets N --words-per-token W
```

`W` was 0.6436, 0.6500 and 0.6493 for the 4,096, 32,768 and 131,072 targets.

| Tokens | Prefill (s) | tok/s | Mean SM MHz | Mean board W |
|---:|---:|---:|---:|---:|
| 4,094 | 0.335 | 12,214 | one sample | one sample |
| 32,767 | 3.004 | 10,908 | 2,703 | 324 |
| 131,070 | 13.040 | 10,051 | 2,714 | 397 |

The 4,094-token prefill is shorter than two sampler periods, so its clock and power are not
representative. On the longer prompts the clock held near 2,715 MHz.

The rate depends on the prompt's content. Repository source text of the same lengths, used for the
long-context decode below, prefilled at 10,240 tok/s at 4,095 tokens, 8,878 at 131,059 and 8,492 at
258,026, 12 to 16% below dictionary words. Mean clock and power were the same (2,714 MHz and 384 to
389 W on the long prompts), so the gap is not throttling. This run does not attribute it.

### Long-context decode

The same server then decoded 512 tokens greedily, thinking off, after a prompt of repository source
text, one request per depth. The MTP column comes from a second server with
`--spec mtp --draft-tokens 2`.

| Prompt tokens | No MTP, tok/s | MTP K=2, tok/s | K=2 acceptance |
|---:|---:|---:|---:|
| 4,095 | 193.9 | 329.8 | 78.4% |
| 131,059 | 180.8 | 299.5 | 74.4% |
| 258,026 | 169.7 | 301.4 | 81.7% |

Without MTP, decode at 258,026 tokens runs 12.5% slower than at 4,095. Only the 10 sparse-attention
layers read the context, and they attend only to the keys their indexer selects. The MTP rates
follow acceptance more than depth. Decode ran at 2,715 to 2,730 MHz and 261 to 351 W.

### Prefill kernel time

An `nsys` profile of the same server (`nsys profile -t cuda --cuda-graph-trace=node`) covered the
4,094- and 32,767-token prompts of the cold-prefill method. Their prefill times were within 2% of
the unprofiled runs. The split sums GPU kernel time per prompt:

| Category | Kernels | 4,094 tokens | 32,767 tokens |
|---|---|---:|---:|
| Routed MoE | router, expert selection, gather, NL4 gate/up and Q5 down grouped GEMMs, reduce | 42.5% | 38.0% |
| Dense GEMMs | W8 sparse-attention and GDN projections, shared expert, GDN gating, output head | 30.4% | 26.5% |
| Hyper-connections | fused HC down and up maps | 10.9% | 9.7% |
| Sparse attention | indexer scoring and selection, attention | 8.9% | 19.5% |
| GDN | chunked recurrence, convolution | 5.8% | 5.0% |
| Other | norms, PLE, RoPE, embedding, sampling | 1.5% | 1.3% |
| Kernel time | | 333.8 ms | 2,964.6 ms |

Routed experts take the largest share at both lengths. Dense GEMMs take 30.4% at 4K and 26.5% at
32K, and 41.3% and 36.2% with the hyper-connection maps counted as dense. Sparse attention's
share grows with length. At 32K its attention kernel takes 541.7 ms and the indexer's scoring and
selection take 30.6 ms.

Prefill keeps BF16 activations for every projection. Emulated group-64 INT8 activations on the dense
projections add 0.01216 KLD, 7.3 times the `rk4v4` runtime margin of 0.00166
([artifact doc §14.3](maintainer/qwen4-35b-a3b-artifact.md)), so the dense share above does not
change that decision.

### Qwen4 LoRA adapters

Measured on 2026-12-09 with the same card, driver and toolchain. An Engine-level greedy decode
benchmark ran 1 or 8 lanes of 256 tokens each, with `--max-context 4096`, a 4,096-token KV pool per
lane, `rk4v4` KV, 1,024-token prefill chunks and `--vision off`. The pool held synthetic rank-16
adapters on all 13 sites in two slots. The table gives milliseconds per decode round, one run per
cell. "Previous build" is the commit before adapter support:

| Lanes | MTP K | Previous build | No pool | Pool, base requests | Zero adapter | Random adapter |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 5.04 | 5.69 | 5.29 | 6.08 | 6.48 |
| 1 | 2 | 7.64 | 7.64 | 7.87 | 8.89 | 9.61 |
| 8 | 0 | 9.77 | 9.76 | 9.69 | 11.74 | 11.20 |
| 8 | 2 | 20.45 | 18.89 | 19.75 | 22.94 | 23.90 |

An applied adapter adds about 1 to 2 ms per round at one lane and at eight lanes without MTP,
and 3 to 4 ms per K = 2 round at eight lanes. The zero adapter costs the same as a random one: the
cost is the extra low-rank kernels, not the values. Without a pool, or with a pool and only base
requests, rounds match the previous build within run-to-run noise, which reached 0.6 ms at one
lane. The SM clock stayed between 2,625 and 2,730 MHz.

With a pool, every corrected decode step is captured with a base side and a LoRA side behind a
graph node switch, so the CUDA Graph allowance grows by 9 MiB per batch size. Startup with
`--max-context 262144 --max-concurrency 8 --kv-dtype rk4v4 --spec mtp --draft-tokens 2`, the
default 262,144-token KV pool and Auto Vision (which resolves to `dynamic`):

| Pool | Bank | Graphs, used / allowance | Free after startup |
|---|---:|---:|---:|
| none | | 138 / 152 MiB | 390.75 MiB |
| generative adapters, `--lora-slots 2` | 80.74 MiB | 172 / 224 MiB | 274.75 MiB |
| generative and decision adapters, `--lora-slots 2` | 84.74 MiB | 172 / 224 MiB | 238.75 MiB |

A rank-16 slot on all 13 sites is 40.37 MiB, and a pointer head adds 2.0 MiB to every slot. The
decision row also reserves decision workspace. Long branches take no device memory: a long branch
saves the lane state to the lane's pinned host buffer.

A cold OpenAI decision with a 7,180-token state and 20 questions (60 options, 370 branch tokens in
one packed pass) took 0.84 s on a synthetic decision adapter. The state prefilled at about 9,600
tok/s and the branches at 5,300 to 5,800 tok/s.

## `muse_glimmer_1_5_30b`

The Muse Glimmer 1.5 30B results were measured from 2026-12-17 to 2026-12-19 on one RTX 4090
(24 GB, `sm_89`, 480 W power limit, driver 620.70.10) with CUDA 13.5 Release builds of the
`muse-glimmer` branch and the 16.58 GiB `muse_glimmer_1_5_30b.ninfer` artifact (Text, the DFlash-2
assistant and Vision). Unless a table says otherwise, runs used `fq4g32` global KV, CUDA Graphs,
prefix reuse disabled and the continuation cache off. `nvidia-smi` logged the SM clock and board
power every 200 or 500 ms, and every table states the busy clock and power. Each point is one
run. Prefill rates come from Engine timings or the `request_done` records, never from HTTP round
trips.

### Cold prefill

| Prompt | Setting | Prefill | tok/s |
|---:|---|---:|---:|
| 4,096 tokens of code | Engine bench, B=1 | 0.520 s | 7,880 |
| 32,768 tokens of code | Engine bench, B=1 | 4.877 s | 6,720 |
| 16,559 to 24,750 tokens of source | 8-lane rollout batch below, chunk 8,192 | | 6,790 to 6,530 |
| 262,129 tokens with one image | dynamic Vision, DFlash-2 K=11, chunk 8,192 | 81.0 s | 3,236 |
| 1,038,436 tokens of source and docs | one session, chunk 8,192 | 865.7 s | 1,199 |

The rate falls with depth because the 13 global layers attend over the whole history. At 8,192-token
chunks, global attention is FLOP-bound at about 159 TFLOP/s and accounts for 735 of the 746 s that
attention takes over a 1M prefill. The projections add about 116 s (17.4 ms per layer per chunk).

### Plain decode

Greedy decode of 256 tokens after a code prompt, measured after the batch-invariant attention
split (commit `2b6f7cbd`). Batched cells are aggregate / per request over the window in which
every request was decoding. Busy SM clock median 2,730 MHz (minimum 2,535), power median 297 W.

```bash
build/bench/ninfer_inkling2_decode_bench --weights muse_glimmer_1_5_30b.ninfer \
  -b B -p CONTEXT -n 256 --prompt code --greedy [--kv-dtype bf16]
```

| Context | KV | B=1 | B=4 | B=8 |
|---:|---|---:|---:|---:|
| 4,096 | `fq4g32` | 60.31 | 235.2 / 58.8 | 451.8 / 56.5 |
| 32,768 | `fq4g32` | 59.85 | | |
| 4,096 | BF16 | 60.37 | | |

The previous split rule gave 60.17, 234.8 / 58.7, 452.7 / 56.6, 59.20 and 60.07 tok/s in the same
cells, so the new rule moves decode by less than 1.1%. One-lane decode reaches about 76% of the
weight-bandwidth roofline. `fq4g32` and BF16 KV decode at the same rate at 4K, and one lane loses
0.8% from 4K to 32K, so attention is not what separates decode from the roofline. That gap has not
been attributed.

### DFlash-2

One fresh `ninfer-serve` per mode with `--max-context 16384 --kv-capacity auto
--max-concurrency 8 --prefill-chunk 1024 --vision off --no-prefix-reuse --continuation-cache off`,
driven by `tools/bench/run_decode_scaling.py`'s method with thinking on at the product sampling
defaults (temperature 1, top-k 64, top-p 0.95). Each request sent a 988-token chat prompt at one
lane, 703 to 1,008 tokens at four and 691 to 947 at eight, the same prompt text llama.cpp received
in [its comparison](llamacpp-comparison.md#2026-12-19-muse-glimmer-15-30b), and sampled 2,048
output tokens. Every request ran to its limit. Each cell is the mean of two runs with different
seeds, after the batch-invariant attention split (commit `2b6f7cbd`). Committed tok/s is the sum
of the requests' `decode_tok_s`. Tokens per round is the per-request mean and round time the median
round. SM clock median 2,715 to 2,730 MHz (minimum 2,580), power median 282 to 449 W.

| K | 1 lane tok/s | tok/round | round ms | 4 lanes | tok/round | round ms | 8 lanes | tok/round | round ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 60.1 | 1 | 16.8 | 236.5 | 1 | 17.1 | 457.7 | 1 | 17.6 |
| 7 | 166.4 | 3.47 | 21.0 | 647.2 | 3.85 | 24.0 | **1,085.6** | 4.06 | 30.5 |
| 11 | 168.6 | 3.54 | 21.0 | 669.3 | 4.35 | 26.4 | 995.7 | 4.56 | 37.2 |
| 15 | **175.6** | 3.73 | 21.4 | **684.9** | 4.58 | 27.2 | 1,007.6 | 4.76 | 38.6 |

Use K=15 at one to four lanes and K=7 at eight. They commit 2.9, 2.9 and 2.4 times as many tokens
per second as plain decode, and the margins between depths are small. K=15 leads K=11 by 4% at one
lane and 2% at four, and led in both runs at both widths. K=7 leads K=15 at eight lanes by 8%, and
led in both runs. The two runs of one cell differ by up to 14% (K=11 at four lanes, 713.5 and
625.0), because tokens per round follow the sampled trajectory. A one-lane round costs 21.0 to 21.4
ms at every K against 16.8 ms for plain decode, so long blocks cost little at one lane. At eight
lanes K=15 verifies 128 columns, and the round grows to 38.6 ms. Committed tok/s overstates
concurrent throughput once requests finish at different times. Counting all generated tokens over
the wall time of the point, prefill included, K=15 gives 173 and 501 tok/s at one and four lanes and
K=7 902 at eight, against 59.6, 232 and 444 for plain decode. The drafter's context is fixed at
2,048 positions, so its cost does not grow with depth. Before the split change, which left round
times unchanged, greedy CLI decode of a code prompt at one lane gave 194.8 tok/s at K=7 and 213.6 at
K=15.

### Vision

Encoder-only time, `ninfer_muse_glimmer_1_5_30b_vision_test --staged --bench`, median of five
CUDA-event measurements after warmup. It includes patch and control upload and excludes source
decode, Text and the one-time weight upload. Host preparation is one wall-time observation. Busy SM
clock median 2,715 MHz, power median 402 W.

| Input | Raw patch grid | Host prep ms | Encode ms |
|---|---|---:|---:|
| 448×448 image | 32×32 | 5.9 | 43.0 |
| 473×753 image | 34×54 | 19.3 | 71.3 |
| 1017×1519 image | 72×108 | 82.0 | 320.1 |
| 896×896 image | 64×64 | 22.2 | 150.8 |
| 1792×1792 image | 128×128 | 92.5 | 727.6 |
| 33 FFV1 frames at 2 fps | 16 groups of 32×32 | 760.7 | 591.5 |

Batched 448×448 video encodes 26.3 temporal groups (52.5 frames) per second.

Through the public Engine (`Engine::prepare` and `generate`), one lane, dynamic Vision, DFlash-2
K=11, max context 262,144, chunk 8,192, greedy, 16 output tokens. Milliseconds: the first lease,
then medians of three prefills that reused the leased weights but no cached features. Busy SM clock
median 2,715 MHz, 401 W.

| Media | Prompt tokens | Prepare | Weight upload | Encode | Text prefill | TTFT |
|---|---:|---:|---:|---:|---:|---:|
| 448×448, first lease | 417 | 5.1 | 125.5 | 45.7 | 72.1 | 248.6 |
| 448×448 | 417 | 7.8 | 0 | 43.1 | 71.4 | 122.3 |
| 896×896 | 1,185 | 29.3 | 0 | 151.0 | 158.1 | 339.6 |
| 1792×1792 | 4,257 | 95.7 | 0 | 725.9 | 566.2 | 1,387.4 |
| 473×753 | 620 | 33.1 | 0 | 71.5 | 94.4 | 199.0 |
| 16 FFV1 frame pairs | 4,384 | 746.3 | 0 | 590.2 | 582.9 | 1,919.4 |

Only the first image after startup or after text reclaimed the pool pays the 1.54 GiB upload.

### 262,144 positions with an image

The same Engine took a repeated-text prefix followed by a 448×448 image, whose 256 visual rows fell
inside DFlash-2's final 2,048 positions, and a question about its color: 262,129 prompt tokens and
16 generated, with the last token sampled at frontier 262,144. Preparation 0.227 s, encode 0.044 s,
Text prefill 81.0 s, TTFT 81.3 s. Eight speculative rounds accepted 6 of 61 drafts. Busy SM clock
median 2,700 MHz (2,565 to 2,715), median power 438 W, peak 489 W. Startup with dynamic Vision and
the assistant: 15.42 GB device weights, 0.69 GB mapped host and 1.66 GB pinned Vision weights,
a 786,688-position automatic KV pool (3.40 GB payload) and 4.83 GB free after startup. This checks
capacity and execution, not visual reasoning.

### 1,048,576 positions

```bash
build/apps/ninfer muse_glimmer_1_5_30b.ninfer --messages msgs-1m.json --max-context 1048576 \
  --kv-capacity 1048576 --prefill-chunk 8192 --max-new 512 --greedy --reasoning-effort low \
  --continuation-cache off
```

A 1,038,436-token prompt of repository source and documentation hid a passphrase at 5% depth. The
model answered it correctly and stopped after 51 tokens. Prefill took 865.7 s (1,199 tok/s), and
decode ran at 46.7 tok/s at about 1.04M positions. KV was 4.14 GiB, the workspace peak 880 MiB,
the planned device total 17.83 GiB, and 5.35 GiB stayed free after startup. That is enough for the
1.63 GiB assistant, but this run used the text runtime without DFlash-2 or Vision. A run with
either at 1M has not been measured, and the session stopped at its answer rather than at the
context boundary.

### RL rollouts: 8 × 32,768

Eight chat prompts of 16,559 to 24,750 tokens (165,234 in total), cut from disjoint slices of the
repository's source and documentation at commit `9ed51bcf`, each with its own seed (1000 to 1007),
temperature 1, top-k 64, top-p 0.95, the default `xhigh` effort and 3,072 output tokens. Every
request carried token ids and logprobs. Both routes used `--max-context 32768 --kv-capacity auto
--max-concurrency 8 --spec dflash --draft-tokens 7 --prefill-chunk 8192`, prefix reuse disabled,
the continuation cache off and Vision on Auto. The module route ran `ninfer.Engine` in Python 3.11.
The OpenAI route sent concurrent `/v1/chat/completions` requests with `seed`, `logprobs` and
`return_token_ids` to `ninfer-serve`, 50 ms apart so that they reach the queue in submission order.
Each route ran the batch twice, the second time in reverse submission order. The rows below were
measured after the batch-invariant attention split (commit `2b6f7cbd`):

```bash
python3 scripts/rollout_probe.py module --artifact muse_glimmer_1_5_30b.ninfer \
  --tokenizer tokenizer.json --corpus-rev 9ed51bcf --out module-k7.json
python3 scripts/rollout_probe.py openai --url http://127.0.0.1:8097 --tokenizer tokenizer.json \
  --corpus-rev 9ed51bcf --request-log requests.jsonl --compare module-k7.json --out openai-k7.json
```

Vision resolved to `dynamic` because the lease fits the KV pool. The automatic pool holds 557,312
`fq4g32` positions in 8,708 page groups with a 3.31 GB payload, of which the assistant's context
rings take 0.34 GB. The device plan is 15.42 GB of weights, 3.32 GB of sequence state, a 1.16 GB
workspace and a 5.69 GB runtime reservation, of which 0.48 GB of the 1.21 GB CUDA Graph allowance
was used. 9.45 GB was free after the weights and 4.49 GB after startup, and 0.69 GB of the token
table is mapped host memory.

| Route | Draft | Wall s | Committed tok/s | Sum of per-request decode | Per-request decode | Prefill tok/s | tok/round |
|---|---|---:|---:|---:|---:|---:|---:|
| module | K=7 | 65.6 | 374.8 | 633.4 | 76.4 to 84.0 | 6,525 to 6,766 | |
| module | plain | 82.9 | 296.4 | 425.3 | 53.2 | 6,535 to 6,790 | 1 |
| OpenAI | K=7 | 65.5 | 375.0 | 633.4 | 76.5 to 84.0 | 6,542 to 6,795 | 2.52 to 2.81 |
| module, 1 request | K=7 | 9.9 | 103.0 | 137.6 | 137.6 | 6,761 | |
| OpenAI, 1 request | K=7 | 10.0 | 102.6 | 137.3 | 137.3 | 6,750 | 2.90 |

Committed tok/s is all 24,576 generated tokens over the wall time from the first submission to the
last result, prefill included. Prefills run one chunk at a time, so the last request waited up to
7.8 s before its prefill started. Prefill slows from about 6,790 tok/s on the shortest prompts to
6,530 on the longest. Every request ran to its 3,072-token limit. DFlash-2 K=7 raises
committed throughput by 26% over plain decode. The reverse-order batches took the same wall time
within 0.1 s. Busy SM clock median 2,715 MHz (minimum 2,520), power median 438 W, peak 494 W.

All 149,504 tokens traced across the five runs and their repeats passed the checks. Each token id
has one logprob, each logprob is finite and at most 0 (minimum -5.88), and the token ids decode to
text that contains the published reasoning. At `xhigh` effort every rollout spent all 3,072 tokens
on reasoning and published no content. Both routes tokenized every prompt to the same ids.

A seeded request's tokens and logprobs depend only on its own inputs. On each route, the
reverse-order batch reproduced every token id and logprob of the first batch, with DFlash-2 K=7
and with plain decode. All eight OpenAI rollouts equal their module peers in every token id and
logprob, and so does the single request. An in-process probe (`ninfer.Engine`, eight prompts of
2,048 to 4,096 tokens, 256 sampled tokens) submitted the batch in order, in reverse and in order
again. All three agreed bit for bit, with DFlash-2 K=7 and with plain decode. Under the previous
split rule, a second OpenAI batch first differed from the first at token 1 to 18, because the
attention kernel chose a lane's split-KV partition from the round's batch size and longest key
count.

The contract has limits. The result also depends on the Engine's startup configuration: the KV
storage, the prefill chunk, the speculative mode and its draft-token count. Plain decode and
DFlash-2 can commit different tokens for the same seed, because a verify block partitions attention
differently from a one-token decode step. Prefix reuse and continuation restore split a
prompt into different prefill calls, so they reproduce the input semantics of a cold prefill, not
its arithmetic. Run rollouts that must reproduce with prefix reuse and the continuation cache off,
as these runs did.

### Muse LoRA adapters

Measured on 2026-12-20 with the same card, driver and toolchain on the `muse-embeddings` branch,
after the LoRA corrections moved into the INT8 projection epilogue. The Engine-level decode
benchmark ran 1, 4 or 8 lanes after a 4,096-token code prompt, greedy, with CUDA Graphs and
`fq4g32` KV. "No pool" starts without `--lora-dir`. "Pool with base requests" loads a pool and
sends only base requests. "Caveman" sends every request to `caveman-1`, a rank-16 adapter on all
eight sites. Plain columns give milliseconds per token, which is one decode round. DFlash-2 columns
give milliseconds per round. Each cell lists 1, 4 and 8 lanes from one run each. The SM clock
stayed between 2,535 and 2,730 MHz.

```bash
build/bench/ninfer_inkling2_decode_bench --weights muse_glimmer_1_5_30b.ninfer \
  -b B -p 4096 -n 256 --prompt code --greedy [--dflash 7] \
  [--lora-dir pool [--adapter caveman-1]]
```

| Arm | Plain, 1 / 4 / 8 lanes | DFlash-2 K=7, 1 / 4 / 8 lanes |
|---|---|---|
| no pool | 16.63 / 17.03 / 17.83 | 20.81 / 24.15 / 29.61 |
| pool with base requests | 17.03 / 17.47 / 18.20 | 21.26 / 24.58 / 30.03 |
| caveman | 18.13 / 18.61 / 19.58 | 22.45 / 26.39 / 33.36 |

A pool costs base requests about 0.4 ms per round, about 2%, in every cell. That cost has not been
attributed. An applied adapter adds 1.10, 1.13 and 1.38 ms per plain round over the pool without
adapter traffic, about 7%, down from 1.8 to 2.0 ms before the epilogue fusion. Per K = 7 round it
adds 1.19, 1.80 and 3.33 ms at one, four and eight lanes, down from 1.9, 3.4 and 4.7 ms, where the
verify block carries 8 to 64 columns through all eight sites.

The assistant drafts on base weights, so an adapter that moves the output distribution lowers
acceptance. In a `ninfer-serve` smoke with five greedy chats at effort `low` and K = 7, `caveman-1`
accepted 11.3% of drafts (162 of 1,435) against 27.0% (778 of 2,882) for the base weights, and
committed 1.81 tokens per round against 2.89. Accepts per draft position were 94, 42, 17, 7, 1, 1
and 0 for the adapter and 290, 177, 113, 78, 58, 34 and 28 for the base weights. DFlash-2 decoded
the adapter at 80.9 tok/s against 55.5 for plain decode, 1.46 times, against 2.3 times for the
base weights.

Decisions and embeddings run prefill-only and eagerly, on `fq4g32` KV, with prefix reuse off:

| Workload | Lanes | Result |
|---|---:|---|
| cold decisions, about 970-token state, 8 questions, synthetic decision adapter | 4 | 39 to 40 questions/s; median state prefill 6,251 tok/s, branch passes 3,161 tok/s |
| embeddings, 3,072 train-68k-v2 development texts averaging 99 tokens, chunk 1,024, Vision off, synthetic D = 4,096 adapter | 3 to 4 | 62 items/s, 6,183 tok/s |
| embeddings, all 17,369 train-68k-v2 development texts, 64 per request, Vision off, `muse-glimmer-1.5-30b-embedding-1`, 2026-12-25 | 3 | 72.0 items/s, 6,990 tok/s |

The synthetic-adapter embedding run held the SM clock at 2,700 to 2,745 MHz. The trained-adapter
run stayed between 2,505 and 2,730 MHz near the 480 W power limit. Qwen4-35B-A3B embeds
95.5 items/s and Qwen3.8-27B 52.6 items/s on the same development items.

## RTX 4090 (`sm_89`) long-context prefill

The Qwen sections above characterize one RTX 5090. This section is a separate hardware target: the
`sm_89` build of `qwen3.8-27b/groupwise-int` on one NVIDIA GeForce RTX 4090, and it reports prefill
throughput only.

| Setting | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24 GiB, 480 W power limit (~2,715 MHz sustained) |
| Toolchain | CUDA 13.2, `CMAKE_CUDA_ARCHITECTURES=89`, Release |
| Artifact | `qwen3.8-27b/groupwise-int` |
| KV dtype | `rk4v4` (the INT8-route ladder below: its predecessor `rk4v4-e8`) |
| Prompt | `scripts/prefill_probe.py --targets 102400`: 118,242 tokens (the ladder: 115,125) |

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --max-context 262144 --kv-capacity 262144 --prefill-chunk 1024 \
  --kv-dtype rk4v4 --continuation-cache off --no-prefix-reuse --vision off
```

Prefill rate is read from the structured request log, as `request_done.result.computed_prefill_tokens`
over `request_done.timings_seconds.prefill`, not from HTTP round-trip timing, so prepare and vision
time are excluded. Three hazards invalidate a measurement on this card if ignored: the continuation
cache must be off, because a repeated prompt otherwise restores state instead of prefilling; SM clock
and power should be logged, because sustained prefill on this card can throttle and be misread as a
kernel regression; and for any energy claim the board's thermal state must be controlled, because
efficiency drifts as the card heats and will otherwise alias onto whichever axis is being swept.
Repeat measurements of one configuration reproduce to within 0.12%.

### Result

INT8 tensor-core prefill routes (`mma.m16n8k32.s32.s8.s8.s32`) replaced BF16 routes on all six
dense body GEMM Ops, in three stages:

| Configuration | Prefill | Cumulative |
|---|---:|---:|
| BF16 routes | 1,739.0 tok/s | 1.000× |
| INT8 `linear_swiglu` (Q4) | 2,035.9 tok/s | 1.171× |
| INT8 `linear_add` (Q5) | 2,214.9 tok/s | 1.274× |
| INT8 `attn_input_proj` + `gdn_input_proj` | **2,496.1 tok/s** | **1.435×** |

All four rows are measured on the current build. An earlier ladder taken before the causal-boundary
split in the attention prefill kernel read 1,701.4 / 1,976.4 / 2,147.3 / 2,409.2 tok/s (1.415×
cumulative); that split lifted both arms, the BF16 baseline by 2.2% and the INT8 build by 3.6%.

`--prefill-chunk 2048` adds a further 0.6%; 4096 does not improve on it.

The ladder used the E8-lattice `rk4v4-e8` KV mode, which the midrise `rk4v4` codec has replaced
([docs/cli.md](cli.md)). On the probe's current 118,242-token prompt, measured back to back
(2,714-2,715 MHz mean SM clock, 461-465 W), the last `rk4v4-e8` build prefills at 2,520.6 tok/s and
the `rk4v4` build at **2,577.9 tok/s** (+2.3%).

#### Packed `rk4v4` attention

The prompt attention Op's cost grows with cached context while the projections' cost does not, so
it takes a growing share of long prompts. Its `rk4v4` route used to
unpack both 4-bit planes into staged INT8 and FP16 tiles in shared memory before the Tensor Cores
ran. The dedicated kernel `gqa_attention_prefill_mr4.cuh` now copies the packed planes with a
three-stage `cp.async` pipeline and decodes them in registers: QK runs on
`mma.m16n8k32.s8.u8` straight from the masked even and odd nibbles, and PV decodes `LDSM.trans`
words to the FP16 operand. Eight score warps compute block *i* + 1 while eight value warps
accumulate block *i*, with one CTA barrier per key block. Its output is bitwise identical to the
staging route's on every tested shape, including both Qwen head geometries, fragmented block
tables and ragged tiles.

The attention kernel alone, at `W=1024` (24 query heads, `d=256`), 2,730 MHz:

| Cached context | Staging route | Packed kernel | Speedup |
|---:|---:|---:|---:|
| 16,384 | 2.55 ms (167 TFLOP/s) | 1.64 ms (260 TFLOP/s) | 1.56× |
| 65,536 | 9.87 ms (169 TFLOP/s) | 6.16 ms (270 TFLOP/s) | 1.60× |
| 117,248 | 17.40 ms (170 TFLOP/s) | 11.14 ms (266 TFLOP/s) | 1.56× |

At 65,536, 270 TFLOP/s is 79% of the card's 342.9 TFLOP/s FP16-accumulate HMMA peak, though half
of those FLOPs run on the 686.1 TFLOP/s IMMA pipe. Removing either phase from the kernel leaves
about 62% (QK only) or 69% (PV only) of its time, so neither phase dominates. Each is bound by
instruction issue and latency, not by the Tensor Cores.

End to end, with the server command above and `--targets 16384,65536,102400`:

| Prompt tokens | Staging route | Packed kernel | Change |
|---:|---:|---:|---:|
| 18,969 | 3,615.6 tok/s | 3,737.1 tok/s | +3.4% |
| 75,621 | 2,956.5 tok/s | 3,252.6 tok/s | +10.0% |
| 118,242 | 2,578.8 tok/s | **2,931.9 tok/s** | +13.7% |

The staging run held a 2,715 MHz mean SM clock at 467 W. The packed run averaged 2,662 MHz at 474 W,
throttled against the power limit, so its gain is if anything understated.

#### Current prefill

Two GEMM changes and the packed attention kernel, measured in the order they landed with the server
command above and `--targets 4096,16384,65536,102400` (v2 artifact, 2026-11-24). The GEMM changes
are described in [linear-benchmark.md section 10](maintainer/linear-benchmark.md); every row is
bitwise identical to the one before it.

| Build | 4,795 | 18,969 | 75,621 | 118,242 | Mean SM clock, board power |
|---|---:|---:|---:|---:|---|
| Previous A8 GEMMs, staging attention | 3,695.8 | 3,631.9 | 2,960.6 | 2,580.3 | 2,716 MHz, 466 W |
| A8 GEMMs without `I2FP`, 2 CTAs/SM | 5,484.7 | 5,264.2 | 3,975.7 | 3,316.1 | 2,620 MHz, 474 W |
| Packed `rk4v4` attention | 5,551.8 | 5,456.9 | 4,452.5 | 3,874.9 | 2,522 MHz, 475 W |
| Retuned GEMM schedules and quantizer | **5,989** | **5,884** | **4,723** | **4,080** | about 2,520 MHz |
| Cumulative | 1.62× | 1.62× | 1.60× | 1.58× | |

Figures are prefill tok/s. The last three builds ran against the 480 W limit and lost 100 to 200 MHz
of SM clock, so their gains are if anything understated. In the first row, prefill time is linear in
prompt length between 4,795 and 18,969 tokens with an intercept within 30 ms of zero, so prefill has
no fixed per-request cost at these lengths.

This card has no FP4 tensor-core MMA. The `nvfp4` route's 11,191 tok/s on an RTX 5090
([`nvfp4`](#nvfp4)) is therefore out of reach here, and the remaining GEMM limiter is the cp.async
global-to-shared load path, not the Tensor Cores.

### Activation-compute profile

The INT8 routes quantize the activation to group-64 symmetric INT8, which is a declared semantic
boundary rather than a bit-exact transform of the BF16 route. It is admitted in chat prefill,
decision state chunks and embedding passes. Decode, speculative verify, decision question passes
and long-branch chunks keep the BF16 catalog, and decode and verify are bit-identical to the
previous build.

Because the projections feed the attention scores and the FP32 GDN recurrence, the profile does
move greedy output. Screening against a BF16-projection build on the same configuration: 7 of 12
short prompts produced byte-identical output, and all five divergences were paraphrases with no
factual or arithmetic error. A retrieval probe at a 139,910-token prompt placed a distinct code at
five depths and both builds retrieved 5/5 with byte-identical answers. AIME/GPQA were not re-run
for this profile, so task-level reasoning accuracy under it is unverified.

Prefix reuse reproduces the input semantics of full prefill, not its arithmetic. The two paths
decompose a prompt into different prefill calls, so the FP32 GDN recurrence accumulates over
different chunk boundaries; they were never bitwise identical, and this profile made the difference
observable in generated tokens.

### Prompt-length characteristics

The INT8 routes are registered over every prefill token count, including `T=1`. When the
projections first moved to INT8, short prompts took them where the tuned small-`T` BF16 routes were
faster. This end-to-end table is from that build, with 128-token INT8 tiles only:

| Prompt tokens | BF16 projections | INT8 projections |
|---:|---:|---:|
| 99 | 185.5 tok/s | 177.3 tok/s |
| 229 | 447.2 tok/s | 434.1 tok/s |
| 770 | 1,311.4 tok/s | 1,334.5 tok/s |
| 2,827 | 2,316.0 tok/s | 2,535.7 tok/s |
| 8,105 | 2,760.0 tok/s | 3,186.5 tok/s |

Break-even is near 770 tokens and the worst case is about 15 ms on a 229-token prompt. A token-count
threshold would recover it, but it would also make a token's projection output depend on the width
of the call that produced it, which widens rather than narrows how far prefix reuse can drift.

The INT8 kernel now picks narrower tiles for narrow token slices and prefetches weight rows into
L2. Every tile computes the same value bit for bit. The `linear_add` and SwiGLU A8 catalogs, which
had kept their BF16 routes up to 128 and 256 tokens respectively, are now one INT8 route over
every width as well. Per Op, INT8 costs up to 11% at `T ≤ 8`, breaks even near `T=16`, and wins
from `T=32` ([per-Op table](maintainer/linear-benchmark.md)). Each layer runs four of these Ops:
its input projection pair, its K=6144 output projection, the gate/up SwiGLU and the K=17408 down
projection. Summed over the 64 layers, they take:

| Prefill call width | Old A8 catalogs | One INT8 route |
|---:|---:|---:|
| 1 token | 30.5 ms | 23.4 ms |
| 128 tokens | 60.7 ms | 32.9 ms |
| 1,024 tokens | 139.9 ms | 138.3 ms |

These are sums of isolated cold-L2 Op timings on an RTX 4090 shared with another workload, not an
end-to-end measurement. The `T=1` gain comes from the input projections. The three other Ops are
together 8% slower there than the BF16 routes they replaced. Decode and speculative verify are
unchanged.

### Concurrent agent serving: closed-loop clients bound TTFT

The swarm workload for this target is a closed loop: a fixed number of agents each wait for their
response before sending the next request. Queue depth is therefore not a free variable. By Little's
Law the steady state satisfies `N_agents ≈ throughput × response_time`, so response time is pinned
to `N_agents / throughput` and any capacity that is freed is immediately consumed by the same
agents. Measured with ten agents against four lanes:

| Change | Execution-thread effect | Throughput | TTFT p50 |
|---|---|---|---|
| baseline | admission 23.5% of thread | 12.3 req/min | ~24.8 s |
| restore decode moved off the execution thread | admission 9.9% of thread | 13.4 req/min | ~25.3 s |

Restore cost per request fell from 0.31 s to 0.11 s and the execution thread went from roughly 77%
to 90% GPU-bound, yet TTFT did not move: 84–88% of it is queueing, and the queue refilled. Two
consequences for measurement. A serving change must be reported at the level it actually acts on —
execution-thread share and throughput here, not TTFT — because a closed-loop client will absorb a
throughput gain and report an unchanged latency. And a TTFT target under this workload can only be
met by raising throughput or lane count; removing CPU work from the execution thread stops paying
once the thread is GPU-bound, which on this target it now is.

Attribution must also be taken at the level being claimed. `restore_microseconds` covers the whole
import call, and `preflight_microseconds` is logged separately; comparing the two is what localizes
a restore regression. A cost model for the transfer alone is not a substitute: on this card
37 KB pinned copies already reach 8.87 GB/s against 13.16 GB/s for 8 MB copies, so device transfer
was never the dominant term in a restore, and host-side decoding was.

### Admission during prefill

Before the prefilling set, the executor admitted a pending request only at the prefill-unit
boundaries of the single lane it was prefilling and never started a second prefill while one was
in flight. On the live log of 1,713 requests (prompt p50 44k / p90 131k tokens, three lanes), 76%
of all request queue time passed while a lane was free, and a 131k-token prompt arriving behind
another waited 44–89 s before its own prefill began. The executor now keeps a set of prefilling
lanes, issues each chunk to the lane with the fewest remaining prompt tokens, and admits one
pending request per prefill unit whenever a lane is free
(`docs/maintainer/concurrent-inference-architecture.md` §7.3). Two drivers under `tools/bench/`
measure it from the request log:

| Driver | Workload | Result |
|---|---|---|
| `run_admission_latency.py` | 131k-token prompt, then an 8k-token prompt 5 s later | short: queue 0.07 s, TTFT 2.4 s (2.3 s own prefill); long: 159k prompt tokens prefilled in 69.5 s with the short request's prefill and 256-token decode interleaved |
| `run_session_swarm.py` | 8 `prompt_cache_key` sessions over 3 lanes, 6 turns, 24k-token opening turn, `--continuation-cache l1-l2` | queue time with a free lane 2.6% (none during a prefill); 13.8 req/min; L2-hit turns TTFT mean 23.6 s = queue 22.0 + prepare 0.40 + restore 0.15 + prefill 0.97 |

The swarm is the closed loop described above, so its TTFT is still queueing; what the change
removes is the head-of-line wait behind a long prefill. At this point the 1.39 s mean publish of
each turn's checkpoint still ran synchronously on the execution thread after the last token; the
next section moves it off.

### Prompt preparation

`timings_seconds.prepare` on the live log was 1.07 s p50 and 4.2 s p90, about 20 µs per prompt
token, while the tokenizer alone encodes 750k tok/s. The cost was boundary resolution: every
template boundary (one assistant opener per turn, the client breakpoints, and the turn-rewrite and
user-turn frontiers) was validated by re-tokenizing the rendered prefix up to its byte cut and
comparing it with the complete encoding, so a chat with `M` assistant turns tokenized its prompt
about `M/2` times over. `Tokenizer::encode_segmented` now keeps the added-token segmentation of
the one complete encoding: added tokens split the text into independently encoded segments, so
the encoding of any byte prefix shares every segment before the cut and only the partial segment
holding the cut is re-encoded. The boundary contract is unchanged and
`ninfer_qwen3_8_tokenizer_real_test` checks the result against the re-tokenizing reference on a
222k-token, 26-boundary chat (4.6 s reference, 0.30 s now, 0.29 s for the plain encode).

Measured on the live server with `max_tokens=1` requests:

| Messages | Prompt tokens | `prepare` before | `prepare` after |
|---:|---:|---:|---:|
| 20 | 40,171 | 0.55 s | 0.09 s |
| 20 | 131,872 | 1.69 s | 0.22 s |
| 60 | 42,108 | 1.32 s | 0.09 s |
| 60 | 136,790 | 3.96 s | 0.20 s |

### Continuation export off the execution thread

A completed `prompt_cache_key` turn publishes the lane's continuation image, and the export that
produces it - about 700 MB of KV pages, GDN state and hidden vectors for a 40k-token session -
ran on the execution thread between GPU units: `publish` was 0.95 s p50 / 2 s p90 on the live
log and 1.39 s mean in the swarm, and every other lane made no progress for its duration. The
completion path now only records a fence event on the engine stream and hands the lane to the
publication worker, which exports it over the Program's own stream and pinned ring while the
engine stream keeps decoding, then publishes the image as before. The lane stays retained and is
not rewritten until the export returns; lane choice ranks such a lane behind every settled lane
so only the same session's next turn ever waits on it
(`docs/maintainer/concurrent-inference-architecture.md` §2.6).

`run_session_swarm.py`, same configuration as the row above (8 sessions, 3 lanes, 6 turns,
24k-token opening turn, `--continuation-cache l1-l2`), before and after; the after run also
carries the prompt-preparation change:

| | before | after |
|---|---:|---:|
| throughput | 13.8 req/min | 17.3 req/min |
| wall time, 48 requests | 238.6 s | 192.5 s |
| `publish` mean on the request | 1.39 s | 11 µs |
| export on the worker, 50 exports | - | 0.37 s mean (18.5 s total) |
| L2-hit turn TTFT mean | 23.6 s = queue 22.0 + prepare 0.40 + restore 0.15 + prefill 0.97 | 18.2 s = queue 17.0 + prepare 0.08 + restore 0.11 + prefill 0.98 |
| per-request decode rate p50 | 51.7 tok/s | 51.1 tok/s |

The 48 synchronous exports had held the execution thread for about 65 s of the 239 s run; the
queue absorbed most of that, as the closed-loop model predicts, and TTFT fell with throughput.
The per-request decode rate did not move because it is set by the three-lane batch, not by the
stalls, which landed between requests. Export cost is now visible as
`continuation_export_microseconds`/`operations` rather than as a phase of the request.

### Batched decode: the small-T linear routes

With MTP K=3 every decode round verifies four positions per lane, so the projections run at
T = 4·B: 4, 8 and 12 for one to three lanes. Before this work, aggregate decode measured through
the request log (`tools/bench/run_decode_scaling.py`, 8k-token prompts, `--continuation-cache
off --no-prefix-reuse`) was 98 → 151 → 172 tok/s for B = 1, 2, 3, with the round growing from
24.0 ms to 31.5 ms to 43.9 ms against a weight-streaming floor near 24 ms. The Op benchmarks
(`bench/ops`, warm L2, medians) located the growth in the T=2..16 SIMT routes, which above T=8
were bound by SIMT instruction issue (activation loads and dequantization per FMA, 11–14
TFLOP/s), not by DRAM: summed over 48 GDN and 16 attention layers the four decoder projections
took 21.7 ms of the B=1 round and 38.9 ms of the B=3 round.

The four projections now share one tensor-core small-T mechanism
(`src/ops/common/small_t_rowsplit_mma.cuh`): a CTA owns 64 weight rows and streams them in
two-group stages with the `cp.async ... .L2::256B` prefetch hint (without it the 64-byte row
runs of the RowSplit layout are DRAM activate-rate bound at about 250 GB/s), decodes the Q4/Q5
codes to exact BF16 integers for the `mma.sync` fragments, accumulates each group in FP32 and
applies the FP16 scale in FP32, and stages the activation tile once per CTA. Split-K over
`gridDim.y` with FP32 partials and a fixed-order last-arriver fold keeps the 5120-row weights
(K = 17408 and 6144) on a full wave; the K = 5120 projections need no split. Each Op keeps its
own epilogue (residual add, fused SiLU·up, or the two-output store of the split parents) and the
route is registered over the whole T ≤ 32 interval under `A16Only`, so a token's result does not
depend on the width of the call (the route has since been widened to short prefill passes; see
below). The same shapes now measure:

| Op (route at T≤32) | T=1 | T=4 | T=8 | T=12 | T=16 |
|---|---:|---:|---:|---:|---:|
| Q4 gate/up + SwiGLU 34816×5120 (`small_t.mma.r32x2.swiglu`) | 144 µs | 151 (1.05×) | 155 (1.07×) | 158 (1.10×) | 159 (1.10×) |
| Q5 down + residual 5120×17408 (`small_t.mma.r64.splitk.residual`) | 94 | 98 (1.04×) | 98 (1.04×) | 99 (1.05×) | 100 (1.06×) |
| Q5 out + residual 5120×6144 (`small_t.mma.r64.splitk.residual`) | 40 | 39 (0.98×) | 39 (0.98×) | 40 (1.00×) | 41 (1.03×) |
| attention input projection Q4/Q5 (`small_t.mma.r64.store`) | 29 | 28 (0.97×) | 28 (0.97×) | 35 (1.21×) | 35 (1.21×) |
| GDN input projection Q4/Q5 (`small_t.mma.r64.store`) | 33 | 33 (1.00×) | 33 (1.00×) | 39 (1.18×) | 39 (1.18×) |

(Ratios are against the previous T=1 route; the two input projections now beat their old T=1
gemv pairs, so T=1 was moved onto the new route as well. The Q4/Q5 GDN conv snapshot at B=1
likewise composes the projection with the shared conv kernel at every width, 36 µs against
42–80 µs for the fused projection-epilogue schedule it replaces.) On the same request-log
protocol aggregate decode is now 94 → 200 → 299 tok/s for B = 1, 2, 3 with rounds of 24.6, 26.5
and 28.8 ms: the B=3 round is 1.17× the B=1 round instead of 1.83×, and the three-lane aggregate
is 1.74× what it was.

Two variants were measured and rejected on the way. A stream-K persistent grid (256 resident
CTAs walking tile-major stage ranges with a deferred fold) was 5–12% slower than split-K at
every configuration tried, and two-way split-K on the K = 5120 projections was slower than a
single full wave (39 vs 33 µs at T=2). The remaining growth from T=8 to T=16 is tensor-pipe
overlap, not bandwidth.

On the same protocol, MTP K=4 loses to
K=3 at every batch (B=1/2/3: 88/130/163 tok/s against 98/151/172): the extra verify position adds
more to the round (26.5 vs 24.0 ms at B=1) than its acceptance gain returns (2.43 vs 2.36 tokens
per round).

The grouped LoRA Op launches one shrink and one expand kernel for up to six sites. The sites
share adapter selectors but can read different BF16 inputs. A negative selector skips both
projections for that token. See the [grouped Op contract](../include/ninfer/ops/lora.h).

### Short prefill passes: wide small-T tiles

Decision branches are single A16 prefill passes of 33 to a few hundred columns, and embedding
items were too until they moved to the A8 route ([below](#embedding-passes-on-the-a8-route)).
Above T = 32 they used to fall onto GEMM routes that ran at 120–220 GB/s, so a 36-token branch cost
2.5× a 32-token one. The small-T mechanism now registers tile widths up to 64 columns
(two stages at two CTAs per SM, still inside 48 KiB of static shared memory; the Q4 SwiGLU tile
of 40 columns keeps three). A call wider than 64 columns is cut into even column slices, each a
multiple of 8. The slices of one row tile are adjacent in `blockIdx.x`, so the second weight read
hits L2. Every column is contracted on its own in the same order, so a token's result still does
not depend on the width of the call. Tiles of at most 32 columns never slice and compile to the
decode kernels unchanged.

The A16 catalogs now give the route these intervals: Q4 gate/up + SwiGLU T = 2..4096, Q5
residual projections T = 2..256 (K = 6144) and T = 2..320 (K = 17408), and both input
projections T = 1..4096. The Q4 C40/C48 and materialized SwiGLU routes and the Q5 C24/C64
residual routes are gone. The A8 catalogs do not use this route: each is one INT8 route over
every width ([Prompt-length characteristics](#prompt-length-characteristics)). Past T = 4096 the
activations outgrow L2 and the route collapses, because every 64-row tile re-reads the whole
activation matrix. At T = 8192 the Q4 SwiGLU took 30.7 ms against 21.6 ms for the C128 GEMM. Op
benchmarks (`bench/ops`, cold L2, RTX 4090 at 2730 MHz, medians in µs, previous route → small-T):

| T | Q4 gate/up + SwiGLU | Q5 + residual K=6144 | Q5 + residual K=17408 | attention input Q4/Q5 | GDN input Q4/Q5 |
|---:|---:|---:|---:|---:|---:|
| 32 | 177 → 177 | 54 → 54 | 121 → 121 | 83 → 83 | 100 → 101 |
| 33 | 516 → 184 | 124 → 51 | 340 → 117 | 205 → 85 | 248 → 96 |
| 48 | 454 → 207 | 122 → 64 | 336 → 141 | 206 → 95 | 249 → 111 |
| 64 | 531 → 241 | 166 → 71 | 455 → 157 | 200 → 112 | 249 → 123 |
| 96 | 534 → 311 | 173 → 92 | 473 → 208 | 315 → 163 | 251 → 171 |
| 128 | 532 → 370 | 168 → 108 | 457 → 240 | 302 → 185 | 250 → 199 |
| 256 | 828 → 669 | 210 → 186 | 567 → 426 | 535 → 305 | 426 → 354 |
| 1024 | 2844 → 2592 | C128 | C128 | 1796 → 1127 | 1503 → 1319 |

End to end on Qwen3.8-27B (one request at a time, `rk4v4`, a 601-token cached decision state),
the median branch pass went from 75.7 to 29.9 ms at 36 tokens, from 90.2 to 38.7 ms at 56, from
96.3 to 61.1 ms at 104, from 136.0 to 76.0 ms at 136 and from 262.1 to 216.3 ms at 392.
Embedding items moved the same way: 75.5 → 29.6 ms at 34 tokens and 134.6 → 75.2 ms at 130.

### System One decision latency

Decisions on a cached state were measured on the same card and toolchain with the decision adapter
`qwen3.8-27b-decision-1` (rank 16 on the six registered modules, plus its pointer head). The KV
cache was BF16, the configuration decisions are qualified on
([System One fidelity](serving.md#system-one-fidelity)), with one lane and a 73,728-token context.
`scripts/decision_probe.py` drives `/typesafe/v1/systemone` and reads every decision's
`decision_done` record. Latency is the response's `latency_ms`: the restore of a cached state, if
any, plus execution, which splits into state and branch time. A point is a state of pseudo-text
calibrated to a token count, and Q questions that cycle `noul`, a four-option `choice`, and a
three-option `score`. Q = 1, 6 and 16 give 2, 18 and 47 options over 17, 126 and 334 branch tokens,
each in one pass. Each point is warmed once and measured five times. The tables give medians; p90
is within 1% of the median except where noted. The SM clock held 2,625-2,715 MHz.

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --lora-dir lora --kv-dtype bf16 \
  --max-context 73728 --kv-capacity 73728 --max-concurrency 1 \
  --continuation-cache-l1-mib 8192 --vision off --request-log-jsonl decisions.jsonl
python3 scripts/decision_probe.py --url http://127.0.0.1:8080 --model <decision adapter> \
  --log decisions.jsonl --mode cached
```

With a cached state, the state is computed once and every repeat continues it, so only the branches
run:

| State tokens | Q = 1 | Q = 6 | Q = 16 |
|---:|---:|---:|---:|
| 301 | 24.8 ms | 97.4 ms | 191.3 ms |
| 8,205 | 25.7 ms | 101.0 ms | 199.6 ms |
| 64,991 | 29.9 ms | 123.9 ms | 260.3 ms |

Branch time follows the branch tokens, not the state. A pass streams the weights once over all of
its columns, so one question's 17 tokens sit at the weight-streaming floor of about 25 ms, and more
questions add BF16 compute. A 65k-token state adds only 5-69 ms over a 301-token one.

Before the segmented mixer Ops, a pass ran attention, the convolution and the GDN recurrence once
per question. The 64,991-token row then measured 95.5, 519.9 and 1,319.3 ms, so the segmented Ops
make it 3.2x, 4.2x and 5.1x faster. In isolation, one layer's segmented attention over a
65,535-token BF16 state with six 40-token questions takes 3.31 ms, against 26.6 ms for the
per-question loop.

The 64,991-token row keeps its state in L1 only because of `--continuation-cache-l1-mib 8192`. At the
default 768 MiB, the state's 4.1 GiB of BF16 KV and GDN state exceeds the L1 budget as soon as its
lane goes idle. Every repeat then restores the published image from L2 in 2.85-2.96 s, including
the verification every import performs, and adds the same branch time. That gives 2.88, 3.08 and
3.20 s for Q = 1, 6 and 16, with a p90 of 3.35 s at Q = 1. Size the L1 budget to the decision
states that should stay resident.

A cold state (`--continuation-cache off --no-prefix-reuse`) runs its state chunks on the INT8
activation routes of chat prefill (`TextPhase::DecisionState`); the question passes stay on BF16
activations. Measured on 2026-12-06 with `qwen3.8-27b-decision-2`, BF16 KV, one lane and a
98,304-token context, Q = 1, three repeats per point. The BF16 columns are the previous build,
whose state chunks ran BF16 activations:

| State tokens | Latency, INT8 state | State rate | Latency, BF16 state | State rate |
|---:|---:|---:|---:|---:|
| 301 | 92.3 ms | 4,393 tok/s | 166.0 ms | 2,123 tok/s |
| 4,106 | 0.70 s | 6,051 tok/s | 1.83 s | 2,272 tok/s |
| 8,221 | 1.41 s | 5,921 tok/s | 3.68 s | 2,249 tok/s |
| 16,363 | 2.95 s | 5,587 tok/s | 7.49 s | 2,193 tok/s |
| 61,969 | 14.93 s | 4,159 tok/s | 32.23 s | 1,925 tok/s |

In the same run, six questions instead of one added 39-51 ms up to 16,363 tokens and 71 ms at
61,969. On `rk4v4` KV the 61,969-token state took 12.82 s against 30.00 s. Both
builds reached the 480 W board limit from 4K tokens up. With INT8 state activations the SM clock
fell to 2,535-2,565 MHz, against 2,655-2,715 MHz with BF16. The INT8 state's probabilities are
qualified to kev's tolerance in [System One fidelity](serving.md#system-one-fidelity).

### Chat and System One together

One `ninfer-serve` process served chat and decisions at once on the same card and toolchain,
2026-09-30: BF16 KV, MTP with three draft tokens, four lanes, a 32,768-token context, prefix reuse
and the continuation cache at their defaults, and a two-slot adapter bank. The pool held
`qwen3.8-27b-decision-1` and one generative adapter, a rank-16 style adapter on the same seven sites,
so both stayed resident and no measured phase swapped. `scripts/dual_load_probe.py` ran three 90 s
phases. Decisions alone is a closed loop: each decision is submitted as soon as the previous one
returns, with six questions over one 8,162-token state that stays retained. Chat alone is two greedy
streams with thinking off, the base weights writing 1,024 tokens per request and the adapter 519.
Together runs both; its chat streams stop first and finish their requests beside the decisions, so
every measured chat request ran beside decisions from start to end. Every figure comes from the
request log. The SM clock held 2,715 MHz throughout, and board power peaked at 383 W.

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --kv-dtype bf16 --spec mtp \
  --draft-tokens 3 --lm-head-draft --max-concurrency 4 --max-context 32768 \
  --lora-dir <chat and decision adapters> --lora-slots 2 --vision off --request-log-jsonl dual.jsonl
python3 scripts/dual_load_probe.py --url http://127.0.0.1:8080 --log dual.jsonl \
  --chat-adapter <chat adapter>
```

| Phase | Decisions | Latency p50 | End-to-end p50 | Decisions/s | Swaps | Slot waits |
|---|---:|---:|---:|---:|---:|---:|
| Decisions alone | 765 | 100.9 ms | 116.3 ms | 8.50 | 0 | 0 |
| Together | 757 | 100.9 ms | 125.8 ms | 7.55 | 0 | 0 |

| Chat stream | Output rate alone | Output rate together | Decode-round rate alone / together | MTP acceptance |
|---|---:|---:|---:|---:|
| Base weights | 104.1 tok/s | 21.6 tok/s | 105.1 / 105.2 tok/s | 60.3% |
| Chat adapter | 127.6 tok/s | 26.5 tok/s | 127.9 / 128.0 tok/s | 80.3% |

Latency is the response's `latency_ms` and end-to-end adds the queue wait; p90 is within 1% of the
median. The output rate is completion tokens over the wall time after the first token, what a
streaming client sees. The decode-round rate divides the same tokens by the seconds of the decode
rounds the request joined, the dashboard's decode rate.

A decision never joins a decode batch, and the decode rounds show it: each stream's round rate and
MTP acceptance are the same with and without decisions. Every chat response, 13 on the base weights
and 29 on the adapter across the chat-alone, together and cold phases, is byte-identical to its
stream's first measured response. Midway through the combined phase `/telemetry` showed three lanes
busy at once: a decision on the decision adapter, the base stream, and the adapter stream, with both
adapters in the bank.

What decisions take from chat is time on the one execution thread. The scheduler alternates units:
after each decode round, a waiting request is admitted and runs its first unit, and a decision on a
retained state is a single 101 ms unit with all six branches in one pass. Back to back, the
decisions held the thread for 7.55 × 100.9 ms, about 76% of every second, and each chat stream got
one decode round per decision. Its output rate fell to 21% of its rate alone: a 1,024-token answer
took 48 s instead of 9.9 s. The decisions lost less. Their latency is unchanged; waiting for the
decode round between them added 9.5 ms end to end and cost 11% of their rate. A lighter decision
load takes proportionally less, because chat gets whatever time the decisions leave.
This is the default balance of 0. `--prefill-decode-balance` also gates admission units, so a
balance above 0 gives the chat rows decode time in proportion to the decision units even though a
decision on a retained state completes within the unit that admits it.

A cold decision prefills its state first (3 per condition, six questions). These were measured
with BF16 state activations, before 2026-12-06:

| Cold 8K decision | Latency | State prefill | State rate | Branches |
|---|---:|---:|---:|---:|
| Idle | 3.98 s | 3.88 s | 2,159 tok/s | 101.1 ms |
| Beside the two chat streams | 4.15 s | 3.80 s | 2,165 tok/s | 100.9 ms |

The state spans several prefill units and a decode round runs between them, so beside chat a cold
decision takes 4% longer while its state rate is unchanged.

### Admission merging

Admission merging packs queued embeddings with the same adapter and instruction, and decisions on
the same state, into one lane. It was measured on 2026-11-28 on the same card with CUDA 13.4. The
setup was Qwen3.8-27B v2, `rk4v4` KV, MTP with three draft tokens and three lanes. The bank held two
slots: a synthetic rank-16 embedding adapter on seven sites with a 1,024-wide head, and
`qwen3.8-27b-decision-2`. The SM clock held 2,625 to 2,730 MHz in every run. The numbers include the wide small-T tiles
described in [Short prefill passes](#short-prefill-passes-wide-small-t-tiles).

`scripts/merge_probe.py` sends 512 single-item requests from 32 clients, one route at a time. An
embedding item is a distinct 40-word text: a 14-token state plus a 43-token item. A decision asks one
distinct predicate over a shared 600-word state, which stays retained in L1. A greedy chat stream
runs throughout. Latency is the HTTP round trip.

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --max-context 32768 --kv-capacity 98304 \
  --max-concurrency 3 --max-pending-requests 64 --spec mtp --draft-tokens 3 --lm-head-draft \
  --lora-dir <embedding and decision adapters> --lora-slots 2 --vision off \
  [--merge-max-tokens 0 | --merge-window-us N] [--prefill-decode-balance 1]
python3 scripts/merge_probe.py --label on --embedding-model <embedding adapter> \
  --decision-model qwen3.8-27b-decision-2 --chat-model qwen3.8-27b
```

| Server | Embeddings/s | p50 / p99 | Chat beside | Decisions/s | p50 / p99 | Chat beside |
|---|---:|---:|---:|---:|---:|---:|
| Merging off | 10.1 | 3.33 / 3.36 s | 41.0 tok/s | 20.1 | 1.63 / 1.64 s | 43.5 tok/s |
| Merging on, window 0 | 34.0 | 1.25 / 1.57 s | 19.5 tok/s | 89.7 | 0.34 / 0.64 s | 7.2 tok/s |
| Merging on, window 2 ms | 38.7 | 0.83 / 0.85 s | 11.1 tok/s | 90.6 | 0.34 / 0.44 s | 6.9 tok/s |
| Window 2 ms, 2,048-token cap | 36.7 | 1.25 / 1.28 s | 16.6 tok/s | 90.1 | 0.34 / 0.66 s | 6.9 tok/s |
| Window 2 ms, balance 1 | 21.4 | 1.78 / 1.99 s | 49.3 tok/s | 51.8 | 0.63 / 0.67 s | 45.8 tok/s |

Chat alone streamed 97 tok/s. Without merging, each request is one small unit. With the default
balance of 0, one decode round runs between units, so most of a request's time is spent waiting in
the queue. Merging turns the queued requests into one lane, which raises throughput 3.8× for
embeddings and 4.5× for decisions. With balance 0, the chat stream gets one decode round per merged
pass and slows to 7 to 11 tok/s. Beside decisions its chunk gap p50 equals the pass time, 0.34 s.
With `--prefill-decode-balance 1` the chat stream gets decode time equal to the prefill time.
Merged embeddings then run 2.1× faster and merged decisions 2.6× faster than without merging, and
the chat stream is faster too. A pass is at most `--prefill-chunk` columns, so the gap p99 stays at
about one pass. The cap only splits the queue into smaller lanes, and at 2,048 tokens it costs 5%
of embedding throughput.

The window matters only when a lane is free. On an otherwise idle server (`--no-chat`):

| Load | Server | Embeddings/s | p50 / p99 | Decisions/s | p50 / p99 |
|---|---|---:|---:|---:|---:|
| 16 clients | merging off | 17.3 | 911 / 1,085 ms | 36.2 | 435 / 483 ms |
| 16 clients | window 0 | 40.0 | 400 / 403 ms | 89.8 | 178 / 184 ms |
| 16 clients | window 2 ms | 38.6 | 414 / 418 ms | 88.1 | 181 / 188 ms |
| 1 client | merging off | 17.0 | 59 / 59 ms | 32.4 | 31 / 32 ms |
| 1 client | window 2 ms | 16.4 | 61 / 71 ms | 30.5 | 33 / 35 ms |

With window 0, a burst admits its first request alone and the rest merge behind it. On the idle
server that lone request is short enough that the window gains nothing. Beside a chat stream, the
lane frees while requests are still arriving, and window 0 admits several small lanes. There the
2 ms window raises embedding throughput from 34.0 to 38.7 per second and cuts the p99 from 1.57 s
to 0.85 s. A lone request pays the 2 ms. The defaults are therefore a 2 ms window and a 16,384-token
cap.

A single short embedding takes 59 ms. The 14-token state pass takes 22 ms and the 43-token item pass 35 ms.
Before the wide small-T tiles, the item pass took 73 ms and the request 97 ms, because every pass
wider than 32 columns fell onto slower GEMM routes. A decision branch of 21 tokens takes 27 ms.

The merging runs and the single-request timings above predate the A8 embedding route below and
used the A16 route.

Before the merged runs above, shortest-remaining-first ordering starved a merged lane. In a run
with window 0, it was admitted with 18 items and waited 14.6 s while slightly smaller lanes were
admitted beside it and served first. The chunk order now subtracts the tokens other lanes computed
while a lane waited ([architecture](maintainer/concurrent-inference-architecture.md) §7.3).

### Embedding passes on the A8 route

Qwen embedding state chunks and item passes run in `TextPhase::Embedding`, which admits the INT8
activation routes of chat prefill. Decision question passes stay on the A16 route. Measured on an
RTX 4090, 2026-12-05, with `qwen3.8-27b-embedding-2`, `rk4v4` KV, `--max-concurrency 3`,
`--prefill-chunk 1024` and the default merging window and cap. The SM clock median was 2,655 MHz on
both routes. The load was the 17,369 development items, three clients sending 64 items per request:

| Route | Items/s | Tokens/s | Item pass (846 tokens on average) | State pass |
|---|---:|---:|---:|---:|
| A16 | 22.0 | 2,215 | 386 ms | 23.3 ms |
| A8 | 52.6 | 5,300 | 160 ms | 22.9 ms |

An nsys trace of 40 such requests, with the continuation cache off and no prefix reuse, shows why.
On A16, the small-T and Q5 row-split BF16 routes take 88 % of the GPU kernel time. On A8, the INT8
row-split GEMM takes 74 %. The state pass is too short for the route to matter. A cold chat
prefill of about 10,000 tokens runs at about 5,900 tok/s on both builds. An 846-token item pass in
160 ms is about 5,300 tok/s, 90 % of that rate.

On the same served development set, A8 changes MRR@10 by between −0.0015 and +0.0006 at each
Matryoshka width from 64 to 4,096. The release panel scores nDCG@10 for four query styles at widths
64, 256, 1,024 and 4,096. There, 15 of 16 cells move by at most 0.002, and task-style queries at
width 64 drop from 0.986 to 0.982.

### Energy measurement

Energy per token is reported alongside throughput. A watt-second is a joule, so tokens per
watt-second and tokens per joule are the same quantity; the engine reports joules per token, because
energy composes additively across phases and a rate does not.

Two NVML readings back it, and they have very different costs and resolutions. Measured on this
board under driver 610.57.04:

| Reading | Cost per call | Resolution | Role |
|---|---:|---|---|
| `nvmlDeviceGetTotalEnergyConsumption` | 2.4 ms (p50), 6.6 ms (max) | ~100 ms steps | exact interval total |
| `NVML_FI_DEV_POWER_INSTANT` | 0.51 µs (mean), 0.79 µs (p99) | ~50 Hz board refresh | per-unit phase attribution |
| `nvmlDeviceGetPowerUsage` | 1.6 µs | trailing 1 s average | not used |

The cumulative counter is exact but cannot resolve a phase: a decode round is shorter than the
counter's own step, and reading it costs more than a tenth of a round. It is therefore sampled only
by the serving reporter thread, once per `--log-stats-interval-ms`. Differenced against integrated
power it is accurate to −26.2% over a 0.5 s window, −12.3% over 1 s, −3.7% over 2 s, and −0.0% over
5 s, which is why the default 5 s interval is the shortest sound window for an energy figure.

Phase attribution instead brackets every execution unit with two instantaneous power reads and
integrates trapezoidally, which is affordable on the execution thread at 0.5 µs against units costing
tens of milliseconds. `nvmlDeviceGetPowerUsage` is not used at all: on Ampere and newer it returns a
trailing 1 s average, which lags a prefill/decode transition by far more than the phase it would be
attributing.

That estimator is checked directly against the counter as its oracle. Replaying the executor's exact
arithmetic over a sustained cuBLAS load, at controlled unit sizes matching both phases:

| Unit size | Window | Exact counter | Estimator | Residual |
|---|---:|---:|---:|---:|
| 25 ms (decode round) | 5.8 s | 1,722.5 J | 1,641.6 J | +4.70% |
| 25 ms | 5.8 s | — | — | +1.76% … +3.49% |
| 150 ms (prefill chunk) | 5.9 s | 1,821.4 J | 1,760.3 J | +3.36% |
| 25 ms | 30.8 s | 9,185.5 J | 9,132.7 J | **+0.57%** |

The residual shrinks with window length, from 2–5% over six seconds to 0.6% over thirty. This is the
expected behavior of a ~50 Hz sample against sub-refresh units and is why only the aggregate is
claimed, never a single unit. The server publishes the residual per interval as
`energy.residual_fraction` rather than folding it into a phase.

### Measured energy

From a live `ninfer-serve` under agent traffic: `qwen3.8-27b/groupwise-int`, `rk4v4-e8` KV,
262,144-token context, `--max-concurrency 3`, `--prefill-chunk 1024`, `--spec mtp --draft-tokens 3
--lm-head-draft`, continuation cache `l1-l2`. 97 reporting intervals covering 207.7 kJ, 374,807
computed prefill tokens and 37,206 committed decode tokens. The board ran at ~436 W of its 480 W
ceiling, 2,700 MHz, 60 °C.

| Reading | J/token | Per 1M tokens |
|---|---:|---:|
| Prefill | 0.176 | 49 Wh |
| Decode | 3.799 | 1.06 kWh |
| Served (all board energy) | 0.504 | 140 Wh |
| Active (idle baseline removed) | 0.493 | 137 Wh |

**Decode costs 22× more energy per token than prefill.** That ratio is the practical argument
against attributing energy in proportion to time: prefill is compute-bound and runs the board near
its ceiling while producing tokens in bulk, and memory-bound decode produces one token per lane per
round at a similar draw. A time-proportional split would have understated prefill efficiency by
more than an order of magnitude.

The engine measured its own idle baseline at **60.3 W** with the model resident, from intervals that
ran no execution unit and had nothing queued. Idle was only 4.8 kJ of the 207.7 kJ in this window
because the server was busy throughout; served and active differ by 2% here and would diverge
sharply on a mostly idle server.

Reconciliation against the board counter over the same window: **−2.16% aggregate**, with per-interval
residuals at p50 −1.41% and p10/p90 of −11.9%/+7.1%. The aggregate is what the dashboard reports and
what any claim should rest on; single intervals are noisier than the counter's own resolution
supports. Note that prefill energy divides by `computed_prefill_tokens`, so a continuation cache
being enabled does not flatter the figure — cache-served tokens are excluded from the denominator as
well as from the work.

### Reading energy figures

Two denominators are published because they answer different questions. Joules per token is the
engineering unit: it composes additively across phases, so prefill and decode figures can be combined
against their own token counts. Energy per million tokens is the same measurement rescaled by
`1e6/3600`, in the denominator inference is priced in; multiplying it by a local electricity rate
gives a figure directly comparable to a published $/1M-token price. It carries no information the
per-token figure does not, and it is not used as the primary unit because a rescaled rate does not
compose across phases the way energy does.

Three caveats bound any figure above. Board energy excludes the CPU, the rest of the platform, and
power-supply losses, so it is not comparable to a wall-socket measurement. Energy per token is a
function of the board's power ceiling rather than a fixed property of the engine, so a single number
is not a result on its own: `scripts/prefill_probe.py --power-limit-sweep` produces the
throughput/energy curve across ceilings. It randomizes point order across repeats and cools the board
to a fixed temperature before each point, because a monotonic sweep lets rising temperature correlate
with the power axis and be read as an efficiency trend that is really a thermal one. Setting the
ceiling requires `nvidia-smi -pl` privileges; the sweep aborts rather than silently reporting every
point at the same limit. This board accepts 150–530 W against a 480 W default.

Per-request energy is well defined only at concurrency one, which is why the CLI reports it and the
server does not: board energy is a property of the device, and with lanes sharing every decode round
it cannot be attributed to a single request. The server reports energy per interval instead.
