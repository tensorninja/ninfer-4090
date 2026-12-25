# NInfer-4090

GPU memory is expensive, and a 24 GB card fills up fast. NInfer-4090 gets as much speed as it can
out of one RTX 4090 and keeps one resident copy of the model weights. Chat, decisions, and
embeddings all run on that copy. Each task adds a small LoRA adapter instead of a second model, so
the memory a separate model would take goes to KV cache and context. It is for people who run their
own models on a single 24 GB card and want one server for chat, decisions, embeddings, or any mix
of them.

<table>
<tr><td>
<p><b>A local model fixes the bug</b><br>
Qwen3.8-27B on <a href="https://github.com/tensorninja/ninfer-4090">ninfer-4090</a> uses the same tools and permission rules as a hosted model.<br>
<sub>Model: <code>ninfer-4090/qwen3.8-27b</code> · <a href="https://caudra.ai/docs/providers/#providers-toml">Custom providers</a> · <a href="https://caudra.ai/gallery/#local">Full session</a></sub></p>
<a href="https://caudra.ai/gallery/#local"><picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://caudra.ai/readme/local-still.webp?v=3">
  <img src="https://caudra.ai/readme/local.webp?v=3" alt="Excerpt of A local model fixes the bug. The prompt goes to Qwen3.8-27B on ninfer-4090, and a bar above the input shows the prefill rate, between 3.5k and 3.7k tok/s. Then the model reads src/pagination.ts and src/pagination.test.ts and edits src/pagination.ts." width="100%">
</picture></a>
</td></tr>
</table>

NInfer-4090 runs four models on one 24 GB NVIDIA GeForce RTX 4090. Prefill is one prompt of 4K to
5K tokens from an empty cache. Decode is one stream with the model's own drafter:

| Model | Prefill | Speculative decode |
|---|---:|---:|
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) | 7,880 tok/s | 175.6 tok/s, DFlash-2 K=15 |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | 12,214 tok/s on a word list, 10,240 on code | 303.8 tok/s, MTP 2 |
| [Inkling 2 Mini](#inkling-2-mini) | 5,699 tok/s | 190.9 tok/s, DSpark |
| [Qwen3.8-27B](#qwen38-27b-speed) | 5,989 tok/s | 148.6 tok/s, MTP 3 |

- **Faster than llama.cpp where we measured it.** On the same card, Muse Glimmer prefills about twice
  as fast as llama.cpp on the `UD-Q4_K_XL` GGUF. At 4K tokens NInfer prefills 7,880 tok/s and
  llama.cpp 3,880, and at 32K tokens 6,720 and 3,613. With DFlash-2, Muse Glimmer decodes one
  stream at 175.6 tok/s against llama.cpp's best 153.0, and eight streams at 1,086 against 341
  tok/s. Qwen3.8-27B decodes shallow code with MTP at 142.9 tok/s against llama.cpp's 118.8.
  llama.cpp is the only other engine we have measured. We have no comparison with vLLM, SGLang or
  ExLlama, and none yet for Qwen4-35B-A3B or Inkling 2 Mini.
  [NInfer against llama.cpp](docs/llamacpp-comparison.md)
- **262K context on every model, 1M on Muse Glimmer.** All four hold 262,144 tokens per request
  on the card. Muse Glimmer also runs one session of 1,048,576 tokens with
  `--max-context 1048576`, and prefills it at 1,199 tok/s. [Speed](#speed-on-one-rtx-4090)
- **Serve and train on one copy of the weights.** On Qwen4-35B-A3B and Muse Glimmer 1.5 30B, the
  `ninfer` Python module runs the HTTP server and a PyTorch GRPO or SFT trainer in one process over
  the same weights. They take turns on the GPU. On Muse, with DFlash-2 and eight lanes, suspend
  took 0.13 s and resume 0.018 s. During live SFT, a request waited a median 1.8 to 2.1 s, nearly
  all of it for the training pass to end, and a training step took 4.5 s against 4.4 s for a
  trainer with its own copy. [Python module](docs/python.md)

Each model's artifact is on Hugging Face:

- **Muse Glimmer 1.5 30B**, Meta's dense 30B model trained in 4-bit, with image and video input and
  DFlash-2 drafting, run on its trained INT4 weights, INT8 activations and 4-bit KV.
  [Hugging Face](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer)
- **Qwen4-35B-A3B**, a hybrid mixture-of-experts model with about 3B active parameters, image and
  video input and MTP drafting. [Hugging Face](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer)
- **Inkling 2 Mini**, a looped mixture-of-experts model that runs its checkpoint's native 4-bit and
  8-bit experts, with image input and DSpark drafting.
  [Hugging Face](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer)
- **Qwen3.8-27B**, a dense 27B hybrid model with image and video input and MTP drafting.
  [Hugging Face](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer)

The Docker image downloads Qwen3.8-27B and serves it with one command, and runs the other three
from a file you mount.

NInfer is a C++20/CUDA inference engine written from scratch, with no PyTorch, TensorRT, or
llama.cpp underneath, and every kernel is tuned for these models on this one card. The default
build and the Docker image contain all four. All four share the same server, generation APIs,
prefix cache, LoRA adapter serving, decision APIs and embeddings API.
[Which model?](#which-model) compares Qwen3.8-27B and Inkling 2 Mini.

The clip above is [Caudra](https://caudra.ai) running Qwen3.8-27B on it. The bar above the input is
the live prefill rate that NInfer streams while it reads the prompt.

- **Works with any coding agent.** NInfer serves OpenAI Chat Completions, OpenAI Responses, and
  Anthropic Messages with streamed tool calls and reasoning control. Agents that resend a long,
  growing prompt every turn get it back from a tiered prefix cache instead of a fresh prefill.
  [Any coding agent](#use-it-from-any-coding-agent)
- **Works best with Caudra.** Caudra shows the live prefill rate, marks cache breakpoints that
  NInfer honors, and uses the same server as its decision engine.
  [Caudra](#use-it-from-caudra)
- **LoRA adapters per request.** Put adapter files in a directory and every one of them becomes a
  model name. Requests pick an adapter by name, adapters swap into a small set of GPU slots on
  demand, and requests for different adapters decode in one batch.
  [LoRA adapters](#load-lora-adapters-per-request)
- **Two decision APIs on the same weights.** The same process answers OpenAI's `POST /v1/decisions`
  and TypeSafe's System One API (the JEV protocol). A decision adapter returns calibrated
  probabilities by prefill alone, in 101 ms for six questions on a cached 8K-token state on
  Qwen3.8-27B and 70 ms on Inkling 2 Mini. [Decisions](#decisions-openai-and-typesafe-system-one)
- **Embeddings on the same weights.** `POST /v1/embeddings` turns text and image items into
  Matryoshka vectors through an embedding adapter, in the same process that serves chat.
  [Three request types](#one-resident-model-three-request-types)
- **Decision adapters for all four models.** `qwen3.8-27b-decision-2`, `inkling-2-mini-decision-2`,
  `qwen4-35b-a3b-decision-1` and `muse-glimmer-1.5-30b-decision-1` are the current decision
  adapters. On the hard and devtools panels the decision-2 adapters are 11.4 and 14.1 points more
  accurate than their decision-1 predecessors. On the same panels `qwen4-35b-a3b-decision-1`
  differs from `qwen3.8-27b-decision-2` by +0.4 points [−1.1, +1.9].
  `muse-glimmer-1.5-30b-decision-1` leads both on hard, by 3.3 points over Qwen4 and 6.0 over
  Qwen3.8. On devtools it is 0.3 points ahead of Qwen4, a tie, and 2.5 points behind Qwen3.8.
  [Decision-2 adapters](#decision-2-adapters),
  [Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions) and
  [Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions)
- **Fourteen adapters on Hugging Face.** Qwen3.8-27B and Inkling 2 Mini each have a caveman test
  adapter, decision-1 and decision-2 adapters, and an embedding adapter. Qwen4-35B-A3B has a
  caveman test adapter, its decision-1 adapter, and an embedding adapter, and so does Muse Glimmer
  1.5 30B. The Docker image serves the four Qwen3.8-27B adapters.
  [Qwen3.8-27B adapters](#get-the-qwen38-27b-adapters),
  [Inkling 2 Mini adapters](#inkling-2-mini-adapters-and-decisions),
  [Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions) and
  [Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions)

## Changelog

Highlights of this fork, newest first. History before 2026-08-15 belongs to the upstream engine.

- 2026-12-25: `muse-glimmer-1.5-30b-embedding-1` is on Hugging Face. Its seven-task
  MTEB average is 0.668, below 0.678 for `qwen3.8-27b-embedding-2` and 0.676 for
  `qwen4-35b-a3b-embedding-1`. On development retrieval, whose queries come from the training
  sources, it scores 0.950 MRR@10, against their 0.941 and 0.939.
  [Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions)
- 2026-12-20: The Muse Glimmer 1.5 30B artifact is on Hugging Face as
  [tensorninja2/Muse-Glimmer-1.5-30B-NInfer](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer),
  with the DFlash-2 assistant and Vision, and the adapters `muse-glimmer-1.5-30b-caveman-1` and
  `muse-glimmer-1.5-30b-decision-1`. On the hard panel the decision adapter is 3.3 points
  [+1.5, +5.2] more accurate than `qwen4-35b-a3b-decision-1` and 6.0 points [+4.0, +7.9] more
  accurate than `qwen3.8-27b-decision-2`. On devtools it ties Qwen4 (+0.3 [−1.8, +2.2]) and trails
  Qwen3.8 by 2.5 points [−4.9, −0.1], and it trails both on short states.
  [Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions)
- 2026-12-20: Muse Glimmer 1.5 30B serves LoRA, decision and embedding adapters on its eight
  attention and MLP projections, from one pool with the same slots, routes and cache scoping as
  the other models. DFlash-2 runs with adapters; the assistant drafts on base weights. No trained
  adapter is published yet.
  [Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions)
- 2026-12-19: Muse Glimmer 1.5 30B is a fourth registered model, in the default build. It runs
  Meta's 4-bit QAT checkpoint as trained, with its INT4 weights, per-token INT8 activations and
  4-bit global KV, plus images, video, DFlash-2 with up to 15 draft tokens, and one session of up to
  1,048,576 tokens. One stream decodes at 60.3 tok/s and at 175.6 with DFlash-2. Eight streams
  together decode at 1,086. You convert its artifact yourself.
  [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)
- 2026-12-15: Chat Completions returns a token trace for training on rollouts. With
  `return_token_ids: true`, a response carries the prompt's token ids and every committed token id,
  stop and tool-call tokens included, plus one score per token when logprobs are on.
  `logprobs_mode: "sampler"` makes each score the probability the sampler drew the token with,
  after temperature and the top-k, top-p and min-p cuts.
  [Token trace](docs/serving.md#token-trace)
- 2026-12-13: `qwen4-35b-a3b-embedding-1` is on Hugging Face. Its seven-task MTEB average is 0.676
  at full width, against 0.678 for `qwen3.8-27b-embedding-2`, and it embeds 95.5 items/s, 1.8 times
  as many. [Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions)
- 2026-12-11: Qwen4-35B-A3B answers `POST /v1/embeddings` through an embedding adapter, converted
  with `--embedding-head`, on the same weights as its chat and decisions. No trained Qwen4
  embedding adapter is published yet.
  [Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions)
- 2026-12-11: The dashboard has a chat playground at `/playground/chat`. It runs one conversation
  through up to four columns side by side, each with its own model or adapter, protocol (Chat
  Completions or Responses), reasoning effort, sampling, seed and system prompt. Replies stream as
  Markdown with math, as raw text, or as a token heatmap with each token's probability and its top
  alternatives. Seventeen templates load a ready conversation, and share links keep the workspace.
  [Chat playground](docs/dashboard.md#chat-playground)
- 2026-12-11: Chat Completions and Responses return token logprobs on Qwen3.8-27B, Qwen4-35B-A3B
  and Inkling 2 Mini, with up to 20 alternatives per token. Reasoning tokens get scores too, in an
  NInfer extension field. A score is the model's own probability, before temperature, penalties
  and top-k/top-p, and the main model scores drafted tokens. Requests without logprobs do the same
  GPU work as before. `GET /v1/models` now lists each model's reasoning effort levels and the
  logprobs limit.
  [Token logprobs](docs/serving.md#token-logprobs)
- 2026-12-11: The Qwen4-35B-A3B artifact is on Hugging Face as
  [tensorninja2/Qwen4-35B-A3B-NInfer](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer),
  with the adapters `qwen4-35b-a3b-caveman-1` and `qwen4-35b-a3b-decision-1`.
  [Qwen4-35B-A3B](#qwen4-35b-a3b)
- 2026-12-11: `qwen4-35b-a3b-decision-1` is the first trained Qwen4 decision adapter, on the
  decision-2 mix. On the hard and devtools panels its accuracy differs from
  `qwen3.8-27b-decision-2`'s by +0.4 points [−1.1, +1.9], and it answers none of 110 unknowable
  questions at 0.9 confidence.
  [Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions)
- 2026-12-10: Qwen4-35B-A3B serves LoRA adapters and both decision APIs from `--lora-dir`, on
  13 attention, Gated DeltaNet and shared-expert sites. A rank-16 slot is 40.37 MiB, and eight
  262,144-token lanes with MTP and two slots still start. No trained Qwen4 adapter is published
  yet. [Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions)
- 2026-12-09: Qwen4-35B-A3B is a third registered model, in the default build: text, images, video,
  MTP and the full 262,144-token context, on chat and agent APIs. One stream decodes at 193.6 tok/s,
  303.8 with two MTP draft tokens, and eight streams at 905.6. It prefills 10,051 tok/s at 131K
  tokens. You convert its artifact yourself. [Qwen4-35B-A3B](#qwen4-35b-a3b)
- 2026-12-07: The dashboard has an Expert routing heat map for Inkling 2 Mini and Qwen3.6-35B-A3B.
  It shows how often each layer sends tokens to each expert, live or since startup, for prefill and
  decode separately, read from the new `GET /experts` endpoint
  ([Expert routing](docs/serving.md#expert-routing)). The dashboard also has a light theme and
  follows the system theme by default.

- 2026-12-07: Fixed a scheduler bug that failed every in-flight request with "protected head is not
  blocked by frozen incumbents" and left the server answering 503 until a restart
  ([#3](https://github.com/tensorninja/ninfer-4090/issues/3)). It hit concurrent requests once one
  had generated more than 4,096 tokens and the KV pool was nearly full. Such a request now waits
  for pages.
- 2026-12-06: `qwen3.8-27b-embedding-2` and `inkling-2-mini-embedding-1` are on Hugging Face.
  Embedding-2 adds 0.016 to 0.024 to embedding-1's MTEB average at widths 256 to 4096. The Docker
  image downloads it and runs three lanes instead of four to make room for its head.
- 2026-12-06: Qwen3.8-27B decision states and embedding passes run on INT8 activations. A cold
  8,221-token decision state takes 1.41 s instead of 3.68 s, and embeddings run at 52.6 items/s
  instead of 22.0. Decision probabilities and retrieval scores stay within their tolerances.
- 2026-12-01: Qwen3.8-27B LoRA adds GDN input, MLP gate/up, `lm_head` and `embed_tokens` sites and
  converts third-party adapters. A selected seven-site adapter costs 6% of prefill, 4% of decode.
- 2026-11-28: OpenAI `POST /v1/embeddings` on both models, through an embedding adapter: a LoRA
  plus a linear head with Matryoshka widths. Admission merging packs queued embeddings and
  same-state decisions into one lane, for 3.8x the embedding and 4.5x the decision throughput.
- 2026-11-28: OpenAI Decisions accept the GA schema: conversation and tool states, `input_json`,
  question images and prompt-cache breakpoints. A 36-token branch takes 29.9 ms instead of 75.7.
- 2026-11-24: Qwen3.8-27B prefill from 3,696 to 5,989 tok/s at 4,795 tokens and from 2,580 to
  4,080 at 118,242, with identical output. Inkling 2 Mini prefill from 4,349 to 5,582 at 4.9K.
- 2026-11-24: `--vision dynamic` keeps the Vision encoder in host RAM and borrows KV pages only
  while it encodes. Opt-in DFlash 2 decodes sampled text at 137.2 tok/s against 114.1 for MTP3.
- 2026-11-23: `qwen3.8-27b-decision-2` and `inkling-2-mini-decision-2` are 11.4 and 14.1 points
  more accurate than decision-1 on the hard and devtools panels. Both models build by default.
- 2026-11-21: Inkling 2 Mini runs its native NVFP4 and MXFP8 experts on INT8 and FP16 tensor
  cores, with images, 262,144 tokens and DSpark: 190.9 tok/s on code against 130.7 without it.
  LoRA adapters and both decision APIs followed on 2026-11-22.
- 2026-11-17: The L2 continuation cache now expires idle images and frees their host memory.
- 2026-11-13: The Docker image is on GHCR and downloads the pinned model into a volume. Recipe v2
  quantizes with importance weights: mean KLD from 0.2117 to 0.1552, top-1 from 93.04% to 94.38%.
- 2026-10-07: OpenAI `POST /v1/decisions` beside TypeSafe System One, with image inputs.
- 2026-09-30: TypeSafe System One decisions on Qwen3.8-27B through a decision adapter, a LoRA plus
  a pointer head. Six questions on a 65K-token state take 124 ms instead of 520 ms.
- 2026-09-17: Tensor-core small-batch routes take three-stream MTP3 decode from 172 to 299 tok/s.
  An 8K prompt queued behind a 131K one now prefills beside it and starts in 2.4 s.
- 2026-09-10: A faulted round no longer retires the engine, and output stuck in a cycle now ends.
- 2026-08-30: LoRA adapters per request load from a directory into a fixed set of GPU slots.
- 2026-08-23: Built-in web dashboard over new telemetry and event endpoints.
- 2026-08-19: INT8 tensor-core prefill routes: 2,409 instead of 1,701 tok/s at 115,125 tokens.
- 2026-08-18: Tiered continuation cache moves model state between GPU, host RAM and disk.
- 2026-08-17: `sm_89` port with a 262,144-token default on rotated 4-bit KV, and a Docker image.

## Which model?

Every speed and latency figure is the model's own published measurement on one RTX 4090 at its
480 W limit. Prompt lengths, KV modes, and corpora differ between the two columns, so compare the
size of a gap, not exact ratios. [Speed](#speed-on-one-rtx-4090) and
[Decision-2 adapters](#decision-2-adapters) give the conditions.

| | Qwen3.8-27B | Inkling 2 Mini |
|---|---|---|
| Architecture | dense hybrid, 64 layers: 48 Gated DeltaNet and 16 full attention | looped mixture of experts: 24 stored layers visited 48 times per token, 8 of 128 experts per layer |
| Weights on the card | groupwise 4- to 6-bit, 8-bit embedding and output head | the checkpoint's own NVFP4 experts in layers 0 to 19 and MXFP8 in layers 20 to 23 |
| Artifact | 16.96 GiB, [on Hugging Face](#download-the-base-model) | 18.80 GiB, [on Hugging Face](#inkling-2-mini) |
| Build and Docker | default build; the Docker image downloads the artifact | default build; the Docker image runs it from an artifact you mount |
| Prefill | 5,989 tok/s at 4,795 tokens, 5,884 at 18,969, 4,080 at 118,242 | 5,699 tok/s at 4,096 tokens, 4,631 at 32,768, 2,797 at 131,072 |
| Decode, one stream, no drafter | 50.5 tok/s shallow, 39.6 at 128K | 130.7 tok/s at 4K, 108.2 at 128K |
| Decode, one stream, drafter, code | 148.6 tok/s, MTP with 3 draft tokens | 190.9 tok/s, DSpark with 3 draft tokens |
| Decode, three streams together | 299 tok/s with MTP3 | 257 tok/s without a drafter, 336 with DSpark on code |
| Speculative decoding | MTP head in the artifact, `--spec mtp`; opt-in DFlash 2 drafter, `--spec dflash` | DSpark block drafter from the checkpoint, `--spec dspark`, 1 to 7 draft tokens, 3 recommended |
| Longest context | 262,144 tokens | 262,144 tokens (the checkpoint advertises 1,048,576) |
| Media, unless `--vision off` | images and video | images only |
| KV modes | `bf16`, `int8`, `rk8v4`, `rk4v4`, `rk2v4-e8` | qualified on `bf16` and `rk4v4` |
| LoRA adapters | yes, 80.5 MiB per rank-16 slot | yes, 20.4 MiB per rank-16 attention slot, 776 MiB with expert sites |
| Decision adapter | `qwen3.8-27b-decision-2`, 0.881 accuracy on decision-v7 dev | `inkling-2-mini-decision-2`, 0.854 accuracy on decision-v7 dev |
| Decision latency, six questions, cached 8K state | 101 ms | 70 ms |
| Decision fidelity | meets kev's per-question tolerance on `bf16` KV | looser: one question's probability can move by up to about 0.5 |
| Embeddings | `/v1/embeddings` with an embedding adapter, INT8 activations | `/v1/embeddings` with an embedding adapter, native 4-bit and 8-bit experts |

NInfer has not run a chat-quality benchmark that compares the two models. The decision panels in
[Decision-2 adapters](#decision-2-adapters) are the only measured quality comparison.

Choose Qwen3.8-27B for:

- **Decision accuracy.** `qwen3.8-27b-decision-2` is ahead on all seven panels, by 2.0 to 8.2
  points, and the gap is significant on six of them.
- **Video.** Both models take images, but Inkling 2 Mini takes no video.
- **The quickest setup.** The Docker image downloads the model and adapters and starts the server.
  For Inkling 2 Mini you download the 18.80 GiB artifact yourself and mount it.
- **Prefill speed.** Qwen3.8-27B prefills 4,795 tokens at 5,989 tok/s and 118,242 at 4,080.
  Inkling 2 Mini prefills 4,096 tokens at 5,699 tok/s and 131,072 at 2,797.
- **Cold decisions.** One question on a cold 8K-token state takes 1.41 s against 2.09 s.
- **KV mode choice.** Decisions meet kev's tolerance on `bf16` KV, and four more codecs trade
  precision for context.

Choose Inkling 2 Mini for:

- **Decode speed without a drafter.** 130.7 tok/s against 50.5. At 128K depth it decodes at 108.2
  tok/s without a drafter, faster than Qwen3.8-27B's 77.5 with MTP on prose.
- **Cached decision latency.** 70 ms against 101 ms for six questions on a cached 8K state.
- **Abstention.** `inkling-2-mini-decision-2` answered none of 110 unknowable questions at 0.9
  confidence or more. `qwen3.8-27b-decision-2` answered 25.5% of them that way.

## Quick start

These steps run Qwen3.8-27B in Docker with the full 262,144-token context and connect an agent to
it. The image also runs Inkling 2 Mini, but it downloads only the Qwen3.8-27B files, so Inkling
needs an artifact you download and mount, as [Inkling 2 Mini](#inkling-2-mini) describes. You need an
RTX 4090, NVIDIA driver 580 or newer, and Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

1. Start the server:

   ```bash
   docker run --detach --name ninfer --gpus all --publish 8080:8080 \
     --volume ninfer-assets:/var/lib/ninfer \
     --volume ninfer-cache:/var/cache/ninfer \
     ghcr.io/tensorninja/ninfer-4090:latest
   ```

   On first start the container downloads the 17 GB
   [model](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer) and the
   [`qwen3.8-27b-caveman-1`](https://huggingface.co/tensorninja2/qwen3.8-27b-caveman-1),
   [`qwen3.8-27b-decision-2`](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2),
   [`qwen3.8-27b-decision-1`](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-1), and
   [`qwen3.8-27b-embedding-2`](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2)
   adapters into the `ninfer-assets` volume and checks their SHA-256. Later starts reuse them. The
   server checks GPU memory before it listens on port 8080. `docker logs --follow ninfer` shows the
   download and startup.

2. Send a request:

   ```bash
   curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
     "model": "qwen3.8-27b", "enable_thinking": false,
     "messages": [{"role": "user", "content": "Say hello in five words."}]}'
   ```

   The dashboard is at `http://127.0.0.1:8080/`.

3. Connect your agent. OpenAI clients use the base URL `http://127.0.0.1:8080/v1` and Anthropic
   clients use `http://127.0.0.1:8080`, both with the model `qwen3.8-27b`. For Caudra, follow
   [Use it from Caudra](#use-it-from-caudra).

To change the server flags, use Docker Compose, or build the image yourself, see [Docker](#docker).
To build without Docker, see [Native build](#native-build).

## Speed on one RTX 4090

### Qwen3.8-27B speed

Measured on an RTX 4090 at its 480 W limit, CUDA 13.2, one request at a time unless the row says
otherwise, greedy decoding, CUDA Graphs on, `--prefill-chunk 1024`, and the official 16.96 GiB
Qwen3.8-27B artifact. Prefill rates come from the server's structured request log with prefix
reuse and the continuation cache off, so they count only tokens the GPU actually computed.

| Workload | Result | KV mode |
|---|---:|---|
| Prefill, 4,795-token prompt | **5,989 tok/s** | `rk4v4` |
| Prefill, 18,969-token prompt | **5,884 tok/s** | `rk4v4` |
| Prefill, 75,621-token prompt | **4,723 tok/s** | `rk4v4` |
| Prefill, 118,242-token prompt | **4,080 tok/s** | `rk4v4` |
| Decode, code generation, MTP with 3 draft tokens | **148.6 tok/s** at 81.0% draft acceptance | `int8` |
| Decode, mixed prose corpus, MTP3 | 106.5 tok/s at 48.7% acceptance | `int8` |
| Decode, 3 concurrent streams, MTP3, 8K-token prompts | **299 tok/s** together (94 for one, 200 for two) | not recorded |
| Decode at 128K depth, prose, MTP3 | 77.5 tok/s at 41.6% acceptance | `rk4v4-e8` |
| Decode, mixed corpus, stochastic sampling, opt-in DFlash 2 with 7 draft tokens | 137.2 tok/s against 114.1 for MTP3 ([details](docs/performance.md#dflash-2-vs-mtp3)) | `rk4v4` |
| Decode, no speculation | 50.5 tok/s shallow, 39.6 tok/s at 128K depth | `int8` |

`rk4v4-e8` is the earlier 4-bit KV codec. The current `rk4v4` decodes at the same rate. MTP acceptance, and with it the decode rate, depends on how predictable the output
is: structured code accepts about 81% of draft tokens and mixed prose about 49%.

Three pieces of work carry these numbers:

- **INT8 tensor-core prefill.** All six dense GEMMs in the model body run on
  `mma.m16n8k32.s32.s8.s8.s32` during prefill, with group-64 INT8 activations. The kernel seeds
  each accumulator so the int32 result converts to float without the quarter-rate `I2FP`
  instruction, and runs two CTAs per SM. Decode keeps the BF16 routes, so its output is unchanged.
- **Tensor-core batched decode.** With MTP every round verifies four positions per stream, so
  three streams run the projections at 12 tokens. A shared small-batch MMA route keeps that round
  at 1.17x the single-stream round instead of 1.83x, which took three-stream decode from 172 to
  299 tok/s.
- **Packed `rk4v4` attention prefill.** The prompt attention kernel decodes the packed 4-bit K/V
  planes in registers instead of staging them in shared memory, and runs QK and PV in separate
  warps. It is 1.56 to 1.60x faster on its own.

Together the INT8 GEMMs and the packed attention kernel took prefill from 3,696 to 5,989 tok/s at
4,795 tokens and from 2,580 to 4,080 at 118,242, with identical output.

For scale, llama.cpp on the same card decodes the `UD-Q4_K_XL` GGUF of the same model at 118.8 tok/s
on shallow code with its own MTP drafting, against 142.9 tok/s here, and 42.3 against 77.5 tok/s
on prose at 128K depth. Its MTP buffers do not fit beyond a 131,584-token context. The prefill
comparison against llama.cpp predates the INT8 prefill routes and has not been re-measured, so this
README claims no prefill lead. The upstream engine on an RTX 5090 decodes the same code prompts at
172 tok/s at 400 W, and this card lands within 14% of it.

Method and raw numbers: [Performance](docs/performance.md#rtx-4090-sm_89-long-context-prefill) and
[NInfer against llama.cpp](docs/llamacpp-comparison.md).

### Inkling 2 Mini speed

Measured on an RTX 4090 at its 480 W limit, CUDA 13.4, with `rk4v4` KV, CUDA Graphs on, and
2,048-token prefill chunks. Prefill rates come from the structured request log with prefix reuse
and the continuation cache off. Decode generates 256 tokens after a code prompt.

| Workload | Result |
|---|---:|
| Prefill, 4,096 / 32,768 / 131,072 tokens | 5,699 / 4,631 / 2,797 tok/s |
| Decode, 4K context, no drafter | **130.7 tok/s** (257 tok/s for 3 streams together) |
| Decode, 128K context, no drafter | 108.2 tok/s |
| Decode, code, greedy, DSpark with 3 draft tokens | **190.9 tok/s** (336 tok/s for 3 streams) |
| Longest context, one request | 262,144 tokens with Vision, 190,208 with Vision and DSpark at 7 draft tokens |

Decode stays fast at depth because only 8 of the 48 layer visits read the full context. The other
40 are sliding-window visits that read at most 1,024 keys, so going from 4K to 128K costs 17% of
the decode rate. DSpark gains the most on predictable output: greedy code and chat gain 46% and
60% at one stream, and sampled code gains 12%. Prefetching the next attention projection's weights
into L2 during latency-bound kernels took decode from 8.18 to 7.66 ms per token.
[Inkling 2 Mini performance](docs/performance.md#inkling2_mini)

### Qwen4-35B-A3B speed

Measured on an RTX 4090 at its 480 W limit, CUDA 13.5, with `rk4v4` KV, CUDA Graphs on, 1,024-token
prefill chunks, and Vision off. Prefill rates come from the structured request log with prefix
reuse and the continuation cache off. Concurrent decode samples a long math-reasoning answer of
8,192 tokens per request.

| Workload | Result |
|---|---:|
| Prefill, 4,094 / 32,767 / 131,070 tokens of dictionary words | 12,214 / 10,908 / 10,051 tok/s |
| Prefill, 131,059 / 258,026 tokens of source code | 8,878 / 8,492 tok/s |
| Decode, one stream, no drafter | **193.6 tok/s** |
| Decode, one stream, MTP with 2 draft tokens | **303.8 tok/s** at 70.2% acceptance |
| Decode, 8 streams together, no drafter / MTP2 | 814.4 / **905.6 tok/s** |
| Decode at 258K depth, greedy, no drafter / MTP2 | 169.7 / 301.4 tok/s |
| Longest context | 262,144 tokens per request; 8 lanes with dynamic Vision share a 401,408-token KV pool, 293,696 with MTP2 |

Only its 10 sparse-attention layers read the context, and only at the keys their indexer selects,
so decode at 258K depth keeps 88% of the shallow rate. Three draft tokens decode no faster than
two at one stream and slower at four and eight. [Qwen4-35B-A3B performance](docs/performance.md#qwen4_35b_a3b)

### Muse Glimmer 1.5 30B speed

Measured on an RTX 4090 at its 480 W limit, CUDA 13.5, with `fq4g32` KV, CUDA Graphs on, and
prefix reuse and the continuation cache off. Prefill rates come from Engine timings or the
structured request log. Plain decode generates 256 greedy tokens after a code prompt. DFlash-2
decode samples 2,048 tokens per request after a chat prompt.

| Workload | Result |
|---|---:|
| Prefill, 4,096 / 32,768 tokens of code | 7,880 / 6,720 tok/s |
| Prefill, 262,129 tokens with an image / 1,038,436 tokens of text | 3,236 / 1,199 tok/s |
| Decode, one stream, no drafter | **60.3 tok/s** |
| Decode, one stream, DFlash-2 with 15 draft tokens | **175.6 tok/s** |
| Decode, 4 streams together, DFlash-2 K=15 | 684.9 tok/s |
| Decode, 8 streams together, no drafter / DFlash-2 K=7 | 457.7 / **1,085.6 tok/s** |
| RL rollouts, 8 × 32,768-token lanes, 16K to 25K-token prompts, DFlash-2 K=7 | 375 tok/s including prefill |
| Longest context | 262,144 tokens per request by default; one 1,048,576-token session |

Decode is bound by weight reads. The 13 global layers read 4-bit KV, so one stream at 32K decodes
at 59.9 tok/s against 60.3 at 4K. DFlash-2 drafts a 16-position block with a five-layer assistant.
A one-stream round costs about 21 ms whatever the block length, so long blocks win at one to four
streams. At eight streams the verify width grows enough that K=7 beats K=15. DFlash-2 figures are
sampled at the model defaults (temperature 1, top-p 0.95) and are means of two runs. With prefix
reuse and the continuation cache off, a seeded request commits the same tokens and logprobs
whichever requests share its decode rounds and in whatever order they were submitted.
[Muse Glimmer performance](docs/performance.md#muse_glimmer_1_5_30b)

## Use it from any coding agent

NInfer listens on one port, `http://127.0.0.1:8080` by default, and speaks three generation APIs:

| API | Endpoint | Use it with |
|---|---|---|
| OpenAI Responses | `POST /v1/responses` | agents and SDKs built on the Responses API, including streaming and stored `previous_response_id` continuations |
| OpenAI Chat Completions | `POST /v1/chat/completions` | most agents, editors, and proxies |
| Anthropic Messages | `POST /v1/messages` | agents built on the Anthropic API |

Point the agent's OpenAI or Anthropic base URL at the server, and use `qwen3.8-27b` or
`inkling-2-mini` as the model name, whichever model the server loaded. A LoRA adapter adds its own
model name, as described in [Load LoRA adapters per request](#load-lora-adapters-per-request). The
server needs no API key unless you start it with `--api-key`.

The serving layer is built for agent traffic:

- **Long prompts come back from cache.** An agent resends its whole conversation every turn.
  NInfer resumes from the deepest compatible point it still holds, either in a GPU lane, in host
  RAM, or on disk, and prefills only the new tail. In one recorded agent session, 44 restores
  returned 2.76 million cached tokens. Recomputing them would have taken an estimated 22 to 42
  minutes.
- **History rewrites keep their cache.** Some clients rewrite the newest user message every turn,
  for example to append a reminder block. A second anchor upstream of that message keeps the
  earlier conversation reusable. On a 46.7K-token session with such a client, reuse went from 0 to
  46,552 tokens and time to first token from 16.7 s to 0.59 s.
- **Session routing.** `prompt_cache_key` routes a session to its own cached state, and explicit
  `prompt_cache_breakpoint` marks on Responses input publish content-addressed prefixes that other
  sessions can share.
- **Tool calls stream as they are generated.** NInfer parses each model's own tool-call markup into
  OpenAI and Anthropic tool calls, with string arguments streamed incrementally.
- **Reasoning control.** Chat Completions takes `reasoning_effort` and `enable_thinking`, Responses
  takes `reasoning.effort`, and Anthropic Messages takes `output_config.effort` and `thinking`.
  Qwen3.8-27B has three trained reasoning depths (`low`, `medium`, and `xhigh`) and an off switch.
  Inkling 2 Mini accepts all seven OpenAI effort names, and Chat Completions and Responses also
  take a number from 0 to 0.99. Reasoning returns separately from the answer, as
  `message.reasoning_content` on Chat Completions and as native reasoning summaries on Responses.
  Sampling defaults follow the model card and change with the thinking mode.
- **Token logprobs.** Chat Completions (`logprobs`, `top_logprobs`) and Responses
  (`include: ["message.output_text.logprobs"]`) return the log-probability of each content and
  reasoning token, with up to 20 alternatives, on every model. Chat Completions can also return
  every prompt and output token id with a score each, as the model's confidence or as the
  sampler's draw probability.
- **Clients see the real limits.** `/v1/models` reports `context_window`, the accepted reasoning
  efforts, and the top-logprobs limit, and Chat Completions responses carry a llama.cpp-compatible
  `timings` block with prefill and decode rates and draft acceptance. `GET /metrics` uses
  llama.cpp's Prometheus names, so existing scrapers and proxies such as llama-swap read it without
  changes.

Request and streaming contracts for every endpoint are in [HTTP serving](docs/serving.md).

## Use it from Caudra

[Caudra](https://caudra.ai) is a coding agent by the author of this fork. It works with NInfer as
it does with any other provider, and it uses three NInfer features that most clients ignore:

- **Live prefill progress.** While NInfer prefills a Responses request, it repeats
  `response.in_progress` with a `prompt_progress` object (`processed`, `total`, and `cache` tokens).
  Caudra turns it into the prefill-rate bar in the clip. Other clients ignore the extra field.
- **Cache breakpoints and session keys.** Caudra sends a `prompt_cache_key` per session and closes
  its system prompt with an explicit `prompt_cache_breakpoint`. NInfer routes the session to its
  cached state and publishes the system prompt and tools as a prefix that every new session reuses.
- **A local decision engine.** Caudra's decision engine sends typed questions to a decisions
  endpoint. Pointed at NInfer, it runs on the server's decision adapter in the same process and
  weights as the chat model. Caudra uses it for permission advice, Auto mode screening, shell effect
  predictions, content screening of tool results, subagent routing, and reranking of memory notes,
  code context, and history matches. Its `decisions.decide()` and `decisions.rerank()` calls work
  inside `code` snippets too.

Install Caudra with `curl -fsSL https://caudra.ai/install.sh | sh`, or see its
[quick start](https://caudra.ai/docs/quick-start/). Then add the server to
`~/.config/caudra/providers.toml`. The context window and output limit below add up to the
model's 262,144 tokens, so the largest prompt and output Caudra asks for always fit. They assume
the server runs with `--max-context 262144`, as the Docker image does.

```toml
[ninfer-4090]
display_name = "ninfer-4090"
protocol = "openai-responses"
base_url = "http://127.0.0.1:8080/v1"
api_key_env = "NINFER_4090_API_KEY"
discover_models = true

[ninfer-4090.model_defaults]
supports_thinking = true
supports_cache_breakpoints = true
context_window = 229376
max_output_tokens = 32768

[[ninfer-4090.model_defaults.reasoning_options]]
type = "effort"
values = ["none", "low", "medium", "xhigh"]

[decisions.ninfer]
protocol = "openai"
base_url = "http://127.0.0.1:8080/v1"
model = "qwen3.8-27b-decision-1"
```

Set `NINFER_4090_API_KEY` to any value, or to the key you passed to `--api-key`. Select
`ninfer-4090/qwen3.8-27b` (or an adapter such as `ninfer-4090/qwen3.8-27b-caveman-1`) in `/model`,
and switch decisions to `ninfer` with `/decision-model` or `caudra decisions use ninfer`. The
decisions `model` is `qwen3.8-27b-decision-1` because the Docker image serves that adapter. If your
adapter directory holds a [decision-2 adapter](#decision-2-adapters), use its name instead. For a
server on another host, add `allow_http = true` to the decisions table and use a transport you
trust, such as an encrypted tunnel.

For an Inkling 2 Mini server, select `ninfer-4090/inkling-2-mini` and set the decisions `model` to
its decision adapter, such as `inkling-2-mini-decision-2`. Inkling accepts every OpenAI effort
name, so its effort list can be
`values = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]`.

Caudra's documentation covers [custom providers](https://caudra.ai/docs/providers/#providers-toml),
[decision endpoints](https://caudra.ai/docs/providers/#decision-endpoints), and
[decisions in code snippets](https://caudra.ai/docs/code/#decisions-and-reranking).

## Load LoRA adapters per request

Start the server with `--lora-dir` and every `*.ninfer` adapter in that directory becomes a model.
There is no weight merging and no reload. The base weights stay resident, and each request names
the adapter it wants. An adapter is converted for one model, and a pool rejects adapters converted
for another, so each model needs its own directory. This section uses Qwen3.8-27B.
[Inkling 2 Mini adapters](#inkling-2-mini-adapters-and-decisions),
[Qwen4-35B-A3B adapters](#qwen4-35b-a3b-adapters-and-decisions) and
[Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions) give those models'
converters and costs.

```bash
ninfer-serve models/qwen3_8_27b.ninfer --lora-dir lora --lora-slots 2
```

With `caveman-1.lora.ninfer` and `qwen3.8-27b-decision-1.lora.ninfer` in `lora/`, `/v1/models` lists:

| Model name | Kind | Served on |
|---|---|---|
| `qwen3.8-27b` | base weights | generation APIs |
| `qwen3.8-27b-caveman-1` | generative adapter, `<model>-<name>` | generation APIs |
| `qwen3.8-27b-decision-1` | decision adapter, bare name | `/v1/decisions` and `/typesafe/v1/systemone` |

An embedding adapter in the directory is listed by its bare name and served on `/v1/embeddings`.

How the pool behaves:

- **The pool costs no VRAM.** Any number of adapters can sit in the directory. `--lora-slots`
  (default 2) sets how many are on the GPU. A request for an adapter that is not resident swaps
  it in at admission, least recently used first, in about 47 ms. A slot is never taken from a
  request that is still running on it.
- **Mixed batches.** Base requests and requests for any resident adapters decode together in one
  batch. Set `--lora-slots` to `--max-concurrency` to remove slot waits entirely.
- **Mixed ranks and sites.** Adapters with different ranks and target modules share one bank,
  which stores the union of their sites at the highest rank with exact zero padding. Decode and
  speculative verify graphs evaluate that whole union for every adapter. Prefill, decision and
  embedding calls run for one adapter at a time, so they evaluate only the sites it trained, at its
  own rank.
- **Small cost.** A rank-16 slot is 80.5 MiB on the GPU for the seven attention, GDN-output and
  down-projection sites, 119.5 MiB when the pool also trains the GDN input projections, 207.5 MiB
  when it also trains the MLP gate and up projections, and 222.6 MiB with the GDN `in_proj_a` and
  `in_proj_b` as well. `lm_head` and `embed_tokens` add 15.5 MiB, and kernel timings put them under
  0.1% of a decode step. A pointer head adds 5 MiB when the pool holds a decision adapter, and a
  4,096-wide embedding head adds 40 MiB when it holds an embedding adapter. Each correction runs
  inside its projection kernel. Kernel timings project a selected seven-site adapter at about 2% of
  prefill and an adapter on all thirteen sites (every decoder linear) at about 7%. The last
  end-to-end measurement predates that change. In it, a seven-site adapter cost 7 to 8% of prefill
  and 4 to 7.5% of decode. A resident adapter cost base requests nothing measurable.
- **Cached state stays per adapter.** KV and recurrent state computed under one adapter is never
  reused under another. Lanes, cache aliases, and saved slot images all record the adapter's
  identity.
- **The MTP draft layer is not adapted.** The draft reads the adapted embedding and output head
  when an adapter trains `embed_tokens` or `lm_head`, including the `--lm-head-draft` shortlist.
  Its own decoder layer runs on base weights, so tokens where the adapter changes the model's
  choice are often drafted wrong and rejected, and MTP acceptance drops (from 88.0% to 66.0% in one
  measurement, with an adapter that did not train the vocabulary modules). On Qwen3.8-27B, DFlash
  and LoRA cannot be combined, and the Engine refuses `--spec dflash` with `--lora-dir` at startup.
  Muse Glimmer 1.5 30B runs DFlash-2 with adapters.

Adapters come from any standard PEFT LoRA directory, trained with SFT or reinforcement learning. A
rank-16 GRPO adapter that moved held-out puzzle reward from 0.6029 to 0.8624 served through the same
path as an SFT adapter. `tools/convert/qwen3_8_27b/convert_lora.py` converts a PEFT directory to
`.ninfer`. It accepts every linear module of the text decoder layers, so a PEFT all-linear adapter
converts as published, and `lm_head` and `embed_tokens` when `target_modules` names them. The GDN
input and control projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) and the MLP
`gate_proj` and `up_proj` need the groupwise-int artifact; the NVFP4 artifact refuses an adapter
that trained them. `--decision-head` adds the pointer head of a decision adapter, and
`--embedding-head` adds the embedding head of an embedding adapter. Supported modules, conversion,
and the runtime design are in
[Qwen3.8-27B LoRA adapters](docs/maintainer/qwen3.8-27b-lora-adapters.md).

## Get the Qwen3.8-27B adapters

These four Qwen3.8-27B adapters are on Hugging Face, and the Docker image serves all four.
`qwen3.8-27b-decision-2` is the current decision adapter, and `qwen3.8-27b-decision-1` is its
predecessor. `qwen3.8-27b-embedding-2` answers `/v1/embeddings`. The Inkling 2 Mini adapters are
under [Inkling 2 Mini adapters and decisions](#inkling-2-mini-adapters-and-decisions).

| Adapter | What it does | File |
|---|---|---|
| [`qwen3.8-27b-caveman-1`](https://huggingface.co/tensorninja2/qwen3.8-27b-caveman-1) | Test adapter with no real-world use. The model answers in terse caveman speech with a pirate accent. Rank 16 on seven sites. | `caveman-1.lora.ninfer`, 84 MB |
| [`qwen3.8-27b-decision-2`](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2) | Current decision adapter for both decision APIs. Rank-16 LoRA on six modules plus a pointer head, temperature 1.866. | `qwen3.8-27b-decision-2.lora.ninfer`, 90 MB |
| [`qwen3.8-27b-decision-1`](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-1) | Previous decision adapter. Same sites and head, temperature 1.414. | `qwen3.8-27b-decision-1.lora.ninfer`, 90 MB |
| [`qwen3.8-27b-embedding-2`](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2) | Embedding adapter. Rank-16 LoRA on the same sites plus a 4,096-wide head with Matryoshka widths down to 64. | `qwen3.8-27b-embedding-2.lora.ninfer`, 126 MB |

All four run on top of the base model, so first follow
[Download the base model](#download-the-base-model). An adapter's name is its file name without
`.lora.ninfer`. NInfer serves a generative adapter as `qwen3.8-27b-<name>` and a decision or
embedding adapter as `<name>`:

```bash
hf download tensorninja2/qwen3.8-27b-caveman-1 caveman-1.lora.ninfer --local-dir lora
hf download tensorninja2/qwen3.8-27b-decision-2 qwen3.8-27b-decision-2.lora.ninfer --local-dir lora
hf download tensorninja2/qwen3.8-27b-decision-1 qwen3.8-27b-decision-1.lora.ninfer --local-dir lora
hf download tensorninja2/qwen3.8-27b-embedding-2 qwen3.8-27b-embedding-2.lora.ninfer \
  --local-dir lora
```

Start the server with that directory. This profile uses BF16 KV, the configuration decisions are
qualified on, so it trades context for decision fidelity:

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --kv-dtype bf16 \
  --max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3 --lm-head-draft \
  --lora-dir lora --lora-slots 2
```

The Docker image downloads the four adapters and serves them without extra flags. Its System One
default, `jev-latest`, answers with `qwen3.8-27b-decision-2`. For this BF16
profile, append `--kv-dtype bf16 --max-context 32768 --kv-capacity 32768` to the `docker run`
command, as [Docker](#docker) shows.

For chat at the full 262K context, use `--kv-dtype rk4v4 --max-context 262144` instead. Decisions
still work there, with the small measured deviation described under
[Decision fidelity depends on the KV mode](#decision-fidelity-depends-on-the-kv-mode).

Ask `caveman-1` something:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen3.8-27b-caveman-1", "enable_thinking": false, "temperature": 0,
  "messages": [{"role": "user", "content": "Explain register renaming in two sentences."}]}'
```

```text
Hrrm. Register renaming give each write its own private register, so later read grab right value
and no stall wait on old one. It clear most false hazards, matey, and let out-of-order engine run
ahead of program order.
```

Ask `qwen3.8-27b-decision-1` a question with the OpenAI Python SDK (version 3.26.0 or newer). Pass
`qwen3.8-27b-decision-2` as `model` for the current adapter:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.decisions.create(
    model="qwen3.8-27b-decision-1",
    input="I was charged twice this month. Please refund one charge before Friday.",
    questions=[{
        "type": "predicate", "name": "billing",
        "instructions": "Is this message about billing?",
    }],
)
print(result.answers[0].probability)  # 0.939
```

On the decision-v7 locked test, 1,200 knowable questions scored once, `qwen3.8-27b-decision-1`
reaches 0.856 accuracy with Brier 0.190 and ECE 0.020. `qwen3.8-27b-decision-2` reaches 0.870 on
the same split. Adapter training is outside this repository.

## One resident model, three request types

One server loads the base weights once and answers three request types on them: generation,
decisions and embeddings. Each request names the adapter it runs. A generative adapter adds only
LoRA factors. A decision adapter adds a pointer head and an embedding adapter adds a linear
embedding head, each stored in the adapter's GPU slot. Decisions and embeddings run prefill only
and never decode. An embedding request takes text and image items and returns one L2-normalized
vector per item, at any Matryoshka width the adapter was trained for. Embedding adapters are
trained outside this repository and converted with `--embedding-head`. Queued embeddings for the
same adapter and instruction, and queued decisions on the same state, merge into one lane at
admission ([measurements](docs/performance.md#admission-merging)).
[OpenAI Embeddings](docs/serving.md#openai-embeddings) has the wire contract. The
[Qwen3.8-27B](docs/maintainer/qwen3.8-27b-lora-adapters.md#69-shared-weight-stack) and
[Inkling 2 Mini](docs/maintainer/inkling-2-mini-lora-adapters.md#shared-weight-stack) adapter
references show which weights each request type shares. Qwen4-35B-A3B serves all three request
types too.

## Decisions: OpenAI and TypeSafe System One

A decision reads a state and a list of typed questions and returns a probability for every
option. It never samples or decodes. NInfer computes the state once, then runs one short branch per
question that continues it, and a pointer head turns each branch into probabilities. A repeated
cold decision returns bit-identical probabilities.

TypeSafe names its decision API after System One, the fast mode of dual-process psychology. Chat
is the slow System Two. In NInfer both are ordinary requests to one engine:

```mermaid
flowchart LR
    chat["System Two: chat<br/>/v1/chat/completions, /v1/responses, /v1/messages"] --> fifo
    decide["System One: decisions<br/>/v1/decisions, /typesafe/v1/systemone"] --> fifo
    embed["embeddings<br/>/v1/embeddings"] --> fifo
    fifo["one bounded FIFO<br/>one scheduler"] --> lanes["1-8 lanes<br/>one paged KV pool"]
    weights["model weights<br/>resident once"] --- lanes
    bank["LoRA bank<br/>--lora-slots device slabs"] --- lanes
    pool["adapter pool in --lora-dir<br/>chat, decision and embedding adapters"] -.->|"staged at admission"| bank
    lanes -->|"prefill, then decode rounds with MTP or DSpark"| text["streamed text"]
    lanes -->|"prefill only: the state, then one branch per question"| head["pointer head<br/>calibrated probabilities"]
    lanes -->|"prefill only: the instruction, then one branch per item"| ehead["embedding head<br/>normalized vectors"]
```

Two wire protocols reach the same decision adapter:

| | OpenAI Decisions | TypeSafe System One (JEV) |
|---|---|---|
| Endpoint | `POST /v1/decisions` | `POST /typesafe/v1/systemone` |
| Client | OpenAI Python SDK 3.26.0 or newer | TypeSafe SDK 0.6 and 0.7, unchanged, with `base_url="http://127.0.0.1:8080/typesafe"` |
| Question types | `predicate`, `choice`, `score` | `noul`, `choice`, `score` |
| `model` | the adapter's pool name, such as `qwen3.8-27b-decision-1` | the pool name, or `jev-latest`, which resolves to `--systemone-default` or the only decision adapter |
| Images | inline base64 images in the state, unless Vision is off | text only |
| State over 65,536 tokens | rejected | HTTP 422 unless the server enables `--systemone-truncate-states` |

The TypeSafe surface reproduces the request rendering, token layout, and answer arithmetic of kev,
the System One reference implementation, exactly. TypeSafe SDK code runs against it unchanged.
The OpenAI surface follows the OpenAI Decisions wire contract. It does not promise the outputs,
image preprocessing, calibration, or refusal policy of OpenAI's own decision model, and there is
no `gpt-6-luna` alias.

TypeSafe request and response, measured on an RTX 4090:

```bash
curl -s http://127.0.0.1:8080/typesafe/v1/systemone -H 'content-type: application/json' -d '{
  "state": "I was charged twice this month. Please refund one charge before Friday.",
  "questions": {
    "billing": {"type": "noul", "instructions": "Is this message about billing?"},
    "tone": {"type": "choice", "instructions": "What is the tone?",
             "criteria": {"calm": null, "angry": null}},
    "urgency": {"type": "score", "instructions": "How urgent is it?",
                "criteria": ["Can wait", "Today"]}}}'
```

```json
{"model": "qwen3.8-27b-decision-1",
 "answers": {"billing": {"type": "noul", "noul": 0.9394},
             "tone": {"type": "choice", "choice": "calm", "confidence": 0.4337,
                      "probabilities": {"calm": 0.7169, "angry": 0.2831}},
             "urgency": {"type": "score", "score": 0.7381, "legend": {"0": "Can wait", "1": "Today"},
                         "probabilities": {"0": 0.2619, "1": 0.7381}, "confidence": 0.4762}},
 "usage": {"input_tokens": 58, "output_tokens": 151}, "latency_ms": 118.9}
```

### Decision latency

Latency on a cached state depends on the question tokens, not on the state length. Measured with
BF16 KV, the state kept on the GPU, and the decision-1 adapters. The decision-2 adapters have the
same rank, sites, and pointer head, so they cost the same.

| Model | State tokens | 1 question | 6 questions | 16 questions |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 301 | 24.8 ms | 97.4 ms | 191.3 ms |
| Qwen3.8-27B | 8,205 | 25.7 ms | 101.0 ms | 199.6 ms |
| Qwen3.8-27B | 64,991 | 29.9 ms | 123.9 ms | 260.3 ms |
| Inkling 2 Mini | 301 | 27.1 ms | 60.1 ms | 82.1 ms |
| Inkling 2 Mini | 8,219 | 28.5 ms | 70.0 ms | 107.6 ms |
| Inkling 2 Mini | 62,611 | 31.3 ms | 90.8 ms | 160.5 ms |

A cold state adds its prefill: 1.41 s for 8,221 tokens on Qwen3.8-27B and 2.09 s for 8,219 on
Inkling 2 Mini. Qwen3.8-27B prefills a decision state on the INT8 activation routes of chat
prefill, about 2.5 times faster than BF16 activations from 4K to 16K tokens, and its probabilities
still meet kev's per-question tolerance on BF16 KV. The question passes stay on BF16 activations.
Inkling 2 Mini decisions run the same native 4-bit and 8-bit expert routes as its chat prefill.
On Qwen3.8-27B, a 65K-token BF16 state stays on the GPU between decisions only with
`--continuation-cache-l1-mib 8192`. At the default budget each repeat restores it from
host memory in about 3 s.

### Decisions and chat share the card

One execution thread runs one unit of work at a time, and a decision on a cached state is one
unit of about 100 ms on Qwen3.8-27B. Measured on that model with decisions submitted back to
back, six questions on an 8,162-token state, beside two greedy chat streams, one on the base weights
and one on a chat adapter:

| | Alone | Together |
|---|---:|---:|
| Decision latency, p50 | 100.9 ms | 100.9 ms |
| Decisions per second | 8.50 | 7.55 |
| Chat output rate, base weights | 104.1 tok/s | 21.6 tok/s |
| Chat output rate, chat adapter | 127.6 tok/s | 26.5 tok/s |

Back to back, decisions held about 76% of the thread, so each chat stream got one decode round per
decision. Every one of the 42 chat responses matched the same stream served alone byte for byte. A
lighter decision load takes proportionally less from chat.
[Method and cold states](docs/performance.md#chat-and-system-one-together)

### Decision fidelity depends on the KV mode

Qwen3.8-27B decisions are qualified on BF16 KV, where they meet kev's per-question tolerance against
a PyTorch reference (max |Δp| 0.020 on kev's 280 questions and 0.024 on 307 questions over 4K- to
16K-token documents, no changed answers). With BF16 state activations, `int8` met it too. The
rotated 4-bit and 8-bit modes miss it: `rk4v4` exceeds 0.03 on a few questions (max |Δp| 0.060 on
the long documents) and changes three answers in 280. On 1,264 development questions,
`rk8v4` and the earlier 4-bit codec made no measurable difference to accuracy, Brier score, or
calibration. Nothing enforces a KV mode, so choose it per server: BF16 for decision-grade
probabilities, `rk4v4` for the full chat context.
[System One fidelity](docs/serving.md#system-one-fidelity)

Inkling 2 Mini's per-question probabilities are looser. The experts of 20 layers run 4-bit
activations, and the error compounds over 48 layer visits, so one question's probability can move
by up to about 0.5 between two equivalent evaluations, the trainer's own included. NInfer holds
Inkling to an independent FP32 reference's own variation instead of kev's tolerance. BF16 KV stays
within it on the text and image sets, and `rk4v4` misses it slightly on images. With
`inkling-2-mini-decision-1`, task accuracy was the same on BF16 and `rk4v4` KV.
[Inkling 2 Mini fidelity](docs/serving.md#inkling-2-mini-fidelity)

Other limits:

- Image decisions use text-trained adapters. Image execution works, but no image-task accuracy or
  calibration has been measured for any decision adapter.
- Decisions run on Qwen3.8-27B, [Inkling 2 Mini](#inkling-2-mini-adapters-and-decisions) and
  [Qwen4-35B-A3B](#qwen4-35b-a3b-adapters-and-decisions). The Qwen3.6-35B-A3B target serves no
  adapters.
- Two decisions on the same new state submitted together each compute it. Only a later decision
  reuses it.

Full schemas, SDK examples, image detail profiles, and errors:
[OpenAI Decisions](docs/serving.md#openai-decisions) and
[System One decisions](docs/serving.md#system-one-decisions).

## Decision-2 adapters

`qwen3.8-27b-decision-2` and `inkling-2-mini-decision-2` are the current decision adapters. Each
continues its model's decision-1 adapter for one epoch on the decision-2 mix: the documents-v1,
hard-v1, and devtools-v1 training sets from kev round 18, plus 10,000 replayed decision-v7 records,
at learning rate 2e-5. Adapter training is outside this repository.

| Adapter | Model | File | Size | Temperature | Model card |
|---|---|---|---:|---:|---|
| [`qwen3.8-27b-decision-2`](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2) | Qwen3.8-27B | `lora/qwen3.8-27b-decision-2.lora.ninfer` | 89.7 MB | 1.866 | [card](model-cards/qwen3.8-27b-decision-2/README.md) |
| [`inkling-2-mini-decision-2`](https://huggingface.co/tensorninja2/inkling-2-mini-decision-2) | Inkling 2 Mini | `lora/inkling-2-mini/inkling-2-mini-decision-2.lora.ninfer` | 23.8 MB | 1.701 | [card](model-cards/inkling-2-mini-decision-2/README.md) |

Both adapters are on Hugging Face, and the Docker image serves `qwen3.8-27b-decision-2`. Put a
decision-2 file in its model's `--lora-dir`, and both decision APIs serve it under its name.

### Qwen3.8-27B against Inkling 2 Mini

Measured on 2026-11-23 on one RTX 4090 with BF16 KV and kev's decision-2 read-out. Each adapter runs at its own temperature, fitted on
kev's 648-question held-out pool. The last column pairs the two adapters on the same questions and
gives a 95% bootstrap interval over 2,000 resamples.

| Development panel (questions) | `qwen3.8-27b-decision-2` accuracy / ECE | `inkling-2-mini-decision-2` accuracy / ECE | Inkling minus Qwen, accuracy [95%] |
|---|---:|---:|---:|
| decision-v7 (1,264) | 0.881 / 0.026 | 0.854 / 0.019 | −2.6 points [−4.0, −1.3] |
| kev panel (3,351) | 0.877 / 0.016 | 0.830 / 0.020 | −4.7 [−5.9, −3.5] |
| hard-v1 (1,083) | 0.862 / 0.027 | 0.803 / 0.052 | −5.9 [−8.3, −3.7] |
| devtools-v1 (772) | 0.850 / 0.046 | 0.768 / 0.036 | −8.2 [−11.1, −5.5] |
| documents-v1 (920) | 0.911 / 0.010 | 0.891 / 0.020 | −2.0 [−3.9, −0.1] |
| short states, transfer-v4 (576) | 0.885 / 0.031 | 0.865 / 0.029 | −2.1 [−4.0, 0.0] |
| breadth-v1 (2,475) | 0.820 / 0.019 | 0.779 / 0.019 | −4.2 [−5.5, −2.8] |

On decision-v7, the Brier score is 0.181 for Qwen and 0.208 for Inkling. Kev limits answers to
unknowable questions at 0.9 confidence or more to 5%. On the 110 unknowable records of
transfer-v9, `qwen3.8-27b-decision-2` answers 25.5% that confidently, unchanged from
`qwen3.8-27b-decision-1`, and `inkling-2-mini-decision-2` answers none.

The locked test splits are scored once per released adapter:

| Locked test split (questions) | `qwen3.8-27b-decision-2` accuracy / ECE | `inkling-2-mini-decision-2` accuracy / ECE |
|---|---:|---:|
| decision-v7 test (1,200) | 0.870 / 0.030 | 0.843 / 0.021 |
| breadth-v1 test (2,489) | 0.815 / 0.028 | 0.763 / 0.025 |

Kev-27B, the reference model trained on a superset of the decision-v7 data with every linear layer
adapted, publishes 0.870 on the same decision-v7 test split. The decision-1 adapters scored 0.856
(Qwen, ECE 0.020) and 0.837 (Inkling, ECE 0.013) on it.

Which one to use:

- **Use `qwen3.8-27b-decision-2` when accuracy matters.** It is more accurate on every panel. The
  gap is significant everywhere except short states, where the interval reaches 0. Its
  probabilities also meet kev's per-question tolerance on BF16 KV, and one question on a cold
  8K-token state takes 1.41 s against 2.09 s.
- **Use `inkling-2-mini-decision-2` when cached-state latency or abstention matters.** Six
  questions on a cached 8K-token state take 70 ms against 101 ms. It is better calibrated on
  decision-v7 and devtools-v1 and gives no unknowable question a confident answer. Its
  probabilities are looser, as
  [Decision fidelity](#decision-fidelity-depends-on-the-kv-mode) describes.

### Against decision-1

Each decision-2 adapter against its own decision-1 predecessor, on the development panels, in
accuracy points. The primary panel combines hard-v1 and devtools-v1. "n.s." marks a difference
whose 95% interval includes zero.

| Development panel | `qwen3.8-27b-decision-2` | `inkling-2-mini-decision-2` |
|---|---:|---:|
| Primary, hard-v1 and devtools-v1 | +11.4 [+9.6, +13.3] | +14.1 [+12.1, +16.3] |
| hard-v1 | +12.5 | +15.3 |
| devtools-v1 | +10.0 | +12.4 |
| documents-v1 | +5.3 | +6.4 |
| breadth-v1 | +0.9 [0.0, +1.9] (n.s.) | +0.4 (n.s.) |
| decision-v7 | +0.8 (n.s.) | +0.3 (n.s.) |

`inkling-2-mini-decision-2` also lowers hard-v1 ECE from 0.063 to 0.052. Both adapters ship with
release-guard misses. On short states, `qwen3.8-27b-decision-2` raises the Brier score by 0.008,
and the upper bound of its interval, 0.024, exceeds kev's limit of 0.02. It also still answers
25.5% of unknowable questions at 0.9 confidence or more, as `qwen3.8-27b-decision-1` did, against
kev's limit of 5%. `inkling-2-mini-decision-2` raises confident errors on short states by 1.2
points [−0.7, +3.0], against kev's limit of 1 point. On the breadth-v1 test split, scored once
after selection, `inkling-2-mini-decision-2` fell 1.3 points [−2.5, −0.3] below
`inkling-2-mini-decision-1`, while `qwen3.8-27b-decision-2` stayed level at +0.4 [−0.6, +1.3].
The model cards give the full evaluation.

## Embedding-2 adapters

`qwen3.8-27b-embedding-2` replaces `qwen3.8-27b-embedding-1` as the Qwen3.8-27B embedding adapter.
It has the same shape: a rank-16 LoRA on the attention projections, the GDN output projection, and
the MLP down projection, plus a 4,096-wide linear head with Matryoshka widths 64, 128, 256, 512,
1024, 2048, and 4096. The converted file is 126.4 MB.
[`qwen3.8-27b-embedding-2`](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2) is on
Hugging Face with its [model card](model-cards/qwen3.8-27b-embedding-2/README.md); embedding-1 is
not published. Inkling 2 Mini has its own adapter,
[`inkling-2-mini-embedding-1`](#inkling-2-mini-embedding-1). Adapter training is outside this
repository.

Embedding-1 trained on retrieval data only. Embedding-2 trained for one epoch on 68,000 records:
64.5% retrieval (50.9% general retrieval, NLI and QA, 13.6% technical retrieval over code,
technical Q&A, and documentation), 13% classification, 9% clustering, 9% NLI with contradictions
as hard negatives, and 4.5% graded sentence similarity. The classification, clustering, NLI and
similarity records each carry an instruction that names their task.
The loss is the same as embedding-1's: contrastive training against mined hard negatives plus
distillation from Qwen3-Embedding-8B, on the served groupwise-int weights.

Embedding-2 was measured on 2026-12-04 and 2026-12-05 on one RTX 4090, and embedding-1's development
retrieval was rerun with it. The other embedding-1 and teacher scores are from 2026-11-30, on the
same hardware and setup. Both adapters ran through `/v1/embeddings` on the production server
configuration, with `rk4v4` KV and MTP. The teacher ran locally in BF16 through the same scoring
code. One full vector is requested per item, then truncated and normalized for each width.

### Development retrieval

The development split is embedding-1's: 2,808 queries, each ranked against the split's whole pool
of 14,561 documents, which holds every positive and every mined hard negative. The queries come
from the same sources as the retrieval training data, so this split tracks training progress and
is not a benchmark.

| Width | MRR@10 emb-2 | MRR@10 emb-1 | Recall@1 emb-2 | Recall@10 emb-2 |
|---:|---:|---:|---:|---:|
| 64 | 0.900 | 0.902 | 0.863 | 0.964 |
| 256 | 0.935 | 0.929 | 0.910 | 0.977 |
| 1024 | 0.942 | 0.930 | 0.916 | 0.983 |
| 4096 | 0.941 | 0.930 | 0.915 | 0.983 |

Embedding-2 leads from width 128 up and trails by 0.002 at width 64. The gain comes from the
synthetic technical queries, where MRR@10 at width 4096 rises from 0.944 to 0.999. On general
queries the two adapters are level (0.921 and 0.922), and on the public technical queries
embedding-2 is 0.004 lower (0.967 against 0.972). The served adapter matches the trainer's own
evaluation within 0.001.

### MTEB tasks against embedding-1 and the teacher

Seven MTEB tasks, as embedding-2 / embedding-1 / Qwen3-Embedding-8B. Retrieval reports nDCG@10, STS
reports Spearman correlation, classification reports 8-shot accuracy, and clustering reports
V-measure.

| Task | Width 256 | Width 1024 | Width 4096 |
|---|---:|---:|---:|
| SciFact | 0.738 / 0.741 / 0.753 | 0.768 / 0.759 / 0.781 | 0.784 / 0.771 / 0.785 |
| NFCorpus | 0.350 / 0.348 / 0.369 | 0.387 / 0.390 / 0.415 | 0.395 / 0.398 / 0.414 |
| STSBenchmark | 0.864 / 0.851 / 0.935 | 0.870 / 0.860 / 0.936 | 0.867 / 0.859 / 0.935 |
| STS12 | 0.758 / 0.764 / 0.860 | 0.762 / 0.765 / 0.863 | 0.772 / 0.772 / 0.862 |
| Banking77 | 0.816 / 0.832 / 0.872 | 0.819 / 0.851 / 0.875 | 0.812 / 0.844 / 0.878 |
| Emotion | 0.597 / 0.403 / 0.654 | 0.599 / 0.432 / 0.660 | 0.598 / 0.431 / 0.664 |
| TwentyNewsgroups | 0.511 / 0.523 / 0.631 | 0.517 / 0.552 / 0.637 | 0.517 / 0.555 / 0.630 |
| Average | 0.662 / 0.637 / 0.725 | 0.674 / 0.658 / 0.738 | 0.678 / 0.661 / 0.738 |

At the widths shown, the average rises by 0.016 to 0.024 over embedding-1; at width 64 it rises by
0.041 (0.626 against 0.585). Emotion classification gains 0.17 to 0.19, and the gap to the teacher
there shrinks from 0.23 to 0.25 down to about 0.06. SciFact at width 4096 is within 0.001 of the
teacher, and STSBenchmark gains about 0.01. Two tasks drop at the widths shown: Banking77
drops 0.017 to 0.032 and TwentyNewsgroups clustering drops 0.012 to 0.038. STS12 and NFCorpus stay
within 0.007.

### Held-out technical queries

The release panel has 1,000 synthetic technical queries, 250 each in keyword, question,
paraphrase, and task style, over passages held out from training. It is scored once per release.

| Width | 64 | 128 | 256 | 1024 | 4096 |
|---|---:|---:|---:|---:|---:|
| `qwen3.8-27b-embedding-2` nDCG@10 | 0.991 | 0.995 | 0.995 | 0.998 | 0.997 |
| `qwen3.8-27b-embedding-1` nDCG@10 | 0.995 | 0.998 | 0.997 | 0.998 | 0.998 |
| Qwen3-Embedding-8B nDCG@10 | 0.972 | 0.981 | 0.992 | 0.997 | 0.997 |

All three models are close to the ceiling, because each query searches only about 316 passages.
Embedding-2 scores up to 0.004 below embedding-1 and is level at width 1024. The loss is mostly on
paraphrase- and task-style queries. Embedding-2 stays ahead of the teacher at widths 64 to 256.

### Inkling 2 Mini embedding-1

`inkling-2-mini-embedding-1` is a rank-16 LoRA on Inkling 2 Mini's seven attention sites, plus a
2,304-wide linear head with Matryoshka widths 64, 128, 256, 512, 1024, 2048, and 2304. The experts
carry no LoRA. The converted 32.0 MB file is on
[Hugging Face](https://huggingface.co/tensorninja2/inkling-2-mini-embedding-1) with its
[model card](model-cards/inkling-2-mini-embedding-1/README.md). It trained on the same
50,000 records as `qwen3.8-27b-embedding-1`, with the same loss and teacher, on the served NVFP4
and MXFP8 experts. Serve it from an Inkling 2 Mini server's `--lora-dir`; a Qwen3.8-27B server
cannot load it.

It was measured on 2026-12-06 on one RTX 4090 through `/v1/embeddings`, with `rk4v4` KV and the
same scoring code, development split, MTEB tasks, and release panel as the Qwen adapters. Each cell
is Inkling embedding-1 / Qwen embedding-1 / Qwen embedding-2. The full width is 2,304 for Inkling
and 4,096 for Qwen.

| Width | Development MRR@10 | MTEB average | Release panel nDCG@10 |
|---:|---:|---:|---:|
| 64 | 0.865 / 0.903 / 0.900 | 0.577 / 0.585 / 0.626 | 0.987 / 0.995 / 0.991 |
| 256 | 0.916 / 0.929 / 0.935 | 0.630 / 0.637 / 0.662 | 0.995 / 0.997 / 0.995 |
| 1024 | 0.924 / 0.930 / 0.942 | 0.649 / 0.658 / 0.674 | 0.996 / 0.998 / 0.998 |
| Full | 0.924 / 0.930 / 0.941 | 0.654 / 0.661 / 0.678 | 0.996 / 0.998 / 0.997 |

From width 256 up, Inkling trails Qwen embedding-1 by 0.006 to 0.013 in development MRR@10 and by
0.007 to 0.009 in the MTEB average. At width 64 the development gap grows to 0.038. On the
synthetic technical development queries Inkling scores higher, 0.960 against 0.944 at full width.
Of the MTEB tasks, Inkling leads Qwen embedding-1 on Emotion classification (0.464 against 0.431)
and matches it on STSBenchmark; SciFact is 0.025 lower and STS12 0.028 lower. On the release
panel it stays ahead of the teacher at widths 64 to 256. Use the adapter of the model the server
already runs. When both are possible, prefer `qwen3.8-27b-embedding-2`: its development MRR@10 and
MTEB average are higher at every width shown.

### Embedding throughput

With three clients each sending 64 items per request, the server embedded 52.6 items/s, about
5,300 tokens/s, on 17,369 development items averaging 101 tokens. Embedding passes use INT8
activations. Against BF16 activations, which ran at 22.0 items/s, development MRR@10 moved by at
most 0.002 at every width. The Qwen retrieval scores above were measured with BF16 activations.
Inkling 2 Mini, which keeps its native 4-bit and 8-bit expert activations, embedded the same items
at 52.0 items/s, about 5,500 tokens/s; its tokenizer gives 106 tokens per item.

## Run it

You need an RTX 4090, a recent NVIDIA driver, and Docker with the NVIDIA Container Toolkit for
the image, or CUDA 12.8 or newer for a native build. The image and the native build both contain
all four models. This section runs Qwen3.8-27B. [Inkling 2 Mini](#inkling-2-mini),
[Qwen4-35B-A3B](#qwen4-35b-a3b) and [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) cover those
models' downloads and how to run them.

### Download the base model

NInfer loads the whole model from one file, `qwen3_8_27b.ninfer`. It holds Qwen3.8-27B in
NInfer's groupwise 4- to 6-bit format, with an 8-bit embedding and output head, plus the Vision
encoder, the MTP head, the tokenizer, and the chat template.

| Model | Repository | File | Size |
|---|---|---|---:|
| Qwen3.8-27B | [tensorninja2/Qwen3.8-27B-NInfer](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer) | `qwen3_8_27b.ninfer` | 16.96 GiB |
| Qwen3.8-27B with the DFlash 2 drafter | [tensorninja2/Qwen3.8-27B-NInfer](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer) | `qwen3_8_27b.dflash2.ninfer` | 18.09 GiB |
| Inkling 2 Mini | [tensorninja2/Inkling-2-Mini-NInfer](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer) | `inkling2_mini.ninfer` | 18.80 GiB |
| Qwen4-35B-A3B | [tensorninja2/Qwen4-35B-A3B-NInfer](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer) | `qwen4_35b_a3b.ninfer` | 31.34 GiB |
| Muse Glimmer 1.5 30B | [tensorninja2/Muse-Glimmer-1.5-30B-NInfer](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer) | `muse_glimmer_1_5_30b.ninfer` | 16.58 GiB |

Download it into `models/`, where every command in this README expects it, and check its SHA-256:

```bash
hf download tensorninja2/Qwen3.8-27B-NInfer qwen3_8_27b.ninfer --local-dir models
printf '%s  %s\n' \
  b450e1bdea29f8ce5f82fd9995e716d0cbb620dc9ba31ed9fcabca4b7999a75d \
  models/qwen3_8_27b.ninfer | sha256sum --check
```

`pip install -U huggingface_hub` installs the `hf` CLI. Without it, `scripts/download-qwen38.sh`
downloads the same file with `curl` and resumes an interrupted download when you run it again. You
do not need this step for Docker, because the container downloads the file on first start.

NInfer-4090 converted the file from the BF16 checkpoint with importance-weighted quantization
(recipe `qwen3_8_27b-v2`). Cached continuation state records the SHA-256 of the complete file, so
state computed with one artifact is never restored into another. The
[model card](model-cards/Qwen3.8-27B-NInfer/README.md) lists the file's contents and conversion
provenance.

`qwen3_8_27b.dflash2.ninfer` is the same model with the z-lab DFlash 2 drafter appended. It runs
everything the first file runs, and also the opt-in `--spec dflash`. MTP3 stays the recommended
mode. DFlash 2 with 7 draft tokens decodes about 20% faster for one request, and with 4 draft
tokens it matches MTP3 for several. It is text only:

```bash
hf download tensorninja2/Qwen3.8-27B-NInfer qwen3_8_27b.dflash2.ninfer --local-dir models
printf '%s  %s\n' \
  9566df55efa072e1087fff1776fd1763eca2dd21fe62d5f08d39f57ea84df759 \
  models/qwen3_8_27b.dflash2.ninfer | sha256sum --check
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.dflash2.ninfer \
  --max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4 \
  --spec dflash --draft-tokens 7 --lm-head-draft
```

[DFlash 2 vs MTP3](docs/performance.md#dflash-2-vs-mtp3) has the measurements.

### Docker

GitHub Actions builds `ghcr.io/tensorninja/ninfer-4090` from every engine change on the default
branch. `latest` follows that branch, `sha-<commit>` names one build, and a `v*` tag publishes
the matching version tags. The image holds the engine and the dashboard. It does not hold the model
or the adapters.

The image uses two volumes:

| Path | Contents |
|---|---|
| `/var/lib/ninfer` | `models/qwen3_8_27b.ninfer` and the adapters in `lora/` |
| `/var/cache/ninfer` | The L3 continuation cache and artifact fingerprints |

On start, the entrypoint downloads each file in [`docker/assets.txt`](docker/assets.txt) that is
missing from `/var/lib/ninfer`, then checks its size and SHA-256. Each URL pins a Hugging Face
commit. A file that passed the check once is not hashed again until its size or mtime changes. An
interrupted download resumes on the next start. When a newer image pins a different file, the
entrypoint replaces the old one. Set `HF_TOKEN` to download with a Hugging Face token, or
`NINFER_FETCH=0` to skip the download and check entirely.

Name both volumes. Docker creates a named volume on first use and keeps it across containers. An
unnamed volume is deleted with `docker run --rm`, so every start would download the model again.

```bash
docker run --detach --name ninfer --gpus all --publish 8080:8080 \
  --volume ninfer-assets:/var/lib/ninfer \
  --volume ninfer-cache:/var/cache/ninfer \
  ghcr.io/tensorninja/ninfer-4090:latest
```

To download the files before the first start, on a machine without a GPU too, run
`ninfer-fetch` alone:

```bash
docker run --rm --volume ninfer-assets:/var/lib/ninfer \
  ghcr.io/tensorninja/ninfer-4090:latest ninfer-fetch
```

The default profile is the full 262,144-token context on 4-bit KV, MTP with three draft tokens,
three lanes, a three-tier continuation cache, and the four adapters with two device slots, with
`qwen3.8-27b-decision-2` as the System One default. The profile runs three lanes because each
device slot also holds the embedding adapter's 4,096 × 5,120 head; with four lanes, startup is
13.5 MB short of GPU memory on a 24 GB RTX 4090. The API is at `http://127.0.0.1:8080/v1` and
the [dashboard](docs/dashboard.md) at `http://127.0.0.1:8080/`.
[`docker/entrypoint.sh`](docker/entrypoint.sh) holds the default command:

```bash
ninfer-serve /var/lib/ninfer/models/qwen3_8_27b.ninfer \
  --model-id qwen3.8-27b --host 0.0.0.0 --port 8080 \
  --max-context 262144 --kv-capacity 262144 \
  --max-concurrency 3 --max-pending-requests 16 \
  --prefill-chunk 1024 --kv-dtype rk4v4 \
  --spec mtp --draft-tokens 3 --lm-head-draft \
  --prefix-checkpoint-policy rolling-tool \
  --continuation-cache l1-l2-l3 \
  --continuation-cache-dir /var/cache/ninfer \
  --continuation-cache-namespace local \
  --continuation-cache-l1-mib 768 \
  --continuation-cache-l2-mib 16384 \
  --continuation-cache-l3-mib 49152 \
  --continuation-cache-filesystem-reserve-mib 4096 \
  --lora-dir /var/lib/ninfer/lora --lora-slots 2 \
  --systemone-default qwen3.8-27b-decision-2 \
  --web-dir /opt/ninfer/web
```

Flags after the image name are appended to this command. When a flag repeats, `ninfer-serve` uses
the last value, so an appended flag overrides the default. This starts the BF16 decision profile:

```bash
docker run --detach --name ninfer --gpus all --publish 8080:8080 \
  --volume ninfer-assets:/var/lib/ninfer \
  --volume ninfer-cache:/var/cache/ninfer \
  ghcr.io/tensorninja/ninfer-4090:latest \
  --kv-dtype bf16 --max-context 32768 --kv-capacity 32768
```

A command that does not start with `-` replaces the default command. `ninfer-serve ...` or
`ninfer ...` runs after the download. Any other command, such as `bash`, runs at once. The
health check polls port 8080, so a server on another port reports as unhealthy.

To serve more adapters, copy their `.lora.ninfer` files into the volume's `lora/` directory and
restart the container:

```bash
docker cp my-adapter.lora.ninfer ninfer:/var/lib/ninfer/lora/
docker restart ninfer
```

[`compose.yaml`](compose.yaml) starts the same container with the GPU, both volumes, and
`restart: unless-stopped`. Add flags under `command:`.

```bash
docker compose up --detach
```

To build the image from source, run this from the repository root. `BUILD_JOBS` limits the
parallel `nvcc` jobs, which each take several GiB of memory:

```bash
docker build --build-arg BUILD_JOBS=8 --tag ghcr.io/tensorninja/ninfer-4090:latest .
```

To pin a newer model or adapter, upload it to Hugging Face, then change its line in
`docker/assets.txt` to the new commit URL, SHA-256, and size.

Two flags are worth knowing for agent work:

- `--pending-timeout-ms 600000` raises the admission queue deadline from 30 s to 10 minutes. A deep
  prefill can hold every lane longer than 30 s, and queued agent requests then fail with
  `request_queue_timeout`. On a streaming request that error arrives as an SSE error event after
  HTTP 200, so a client that ignores error events sees a stream end without a `finish_reason`.
- `--turn-checkpoints 32` keeps 32 past turn checkpoints per lane in host memory, about 4.6 GiB per
  lane. A client that edits an earlier message then re-prefills from the nearest checkpoint
  instead of from zero. See [Turn checkpoint ring](docs/turn-checkpoint-ring.md).

### Choose the KV mode

KV precision, Vision, and context trade against each other on 24 GB. The server checks memory
before it listens, so a profile that does not fit fails at startup.

| Profile | KV mode | Context | KV memory | Startup slack |
|---|---|---:|---:|---:|
| Text, MTP3 (Docker default) | `rk4v4` | 262,144 | 5.08 GiB | 1.37 GiB |
| Text, MTP3 | `rk2v4-e8` | 262,144 | 4.01 GiB | 2.43 GiB |
| Text, MTP3 | `int8` | 172,032 | 6.31 GiB | 136 MiB |
| With `--vision on`, MTP3 | `rk4v4` | 262,144 | 5.41 GiB | 780 MiB |

`rk4v4` stores Hadamard-rotated keys and values in one midrise 4-bit codec. It returns all five
codes of a 5-needle retrieval probe at 248K tokens. `int8` is the most precise mode that still
holds a long context, and `bf16` is the qualified mode for decisions at shorter context.
`--vision on` adds image and video input and fits beside the full context on `rk4v4`. Its
8,192-token scratchpad (`--vision-max-tokens`) bounds the image tokens per request, about seven
1024x1024 images, and each further 1,024 tokens costs about 62 MiB. A request over the limit fails
with `media_budget_exceeded` before it reaches the encoder.

A native `ninfer-serve` without these flags starts with `bf16` KV, an 8,192-token context, one
lane, no speculation, and dynamic Vision. Dynamic Vision keeps the encoder weights in host RAM
(about 282 MiB) and borrows KV pages only while it encodes an image. `--vision off` drops it.
The Docker image sets the profile above.

These profiles are for Qwen3.8-27B. Inkling 2 Mini is qualified on `bf16` and `rk4v4`. With
`rk4v4` and one lane it fits the full 262,144-token context with Vision, or 190,208 tokens with
Vision and DSpark at 7 draft tokens. [Context capacity](docs/performance.md#context-capacity)
lists its other profiles.

### Native build

The build needs CUDA 12.8 or newer, GCC 13, and CMake 3.28 or newer. On Ubuntu 24.04, install
the CUDA Toolkit from NVIDIA, then the compiler and media dependencies:

```bash
sudo apt-get update
sudo apt-get install --yes \
  build-essential gcc-13 g++-13 cmake ninja-build pkg-config \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
```

Select GCC 13 for host and CUDA compilation, then build the CLI and server into `build-sm89`:

```bash
export CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
export CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-13
make build BUILD_TESTING=OFF
```

The server is `build-sm89/apps/ninfer-serve` and the CLI is `build-sm89/apps/ninfer`. With the
model in `models/` (see [Download the base model](#download-the-base-model)), this starts the
same profile as the Docker image:

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --max-context 262144 --kv-capacity 262144 --max-concurrency 3 \
  --kv-dtype rk4v4 --spec mtp --draft-tokens 3 --lm-head-draft \
  --prefix-checkpoint-policy rolling-tool
```

`make test` builds and runs the test suite. Override `BUILD_DIR`, `JOBS`, `BUILD_TESTING`,
`BUILD_BENCHMARKS`, or the target-package switches on the command line or in an untracked
`Makefile.local`. `CMAKE_CUDA_ARCHITECTURES` must be 89, which the `Makefile` sets. The default
build registers Qwen3.8-27B, Inkling 2 Mini and Qwen4-35B-A3B. `BUILD_INKLING2_MINI=OFF make
configure` (CMake `-DNINFER_BUILD_INKLING2_MINI=OFF`) leaves Inkling 2 Mini out,
`BUILD_QWEN4_35B_A3B=OFF` leaves Qwen4-35B-A3B out, and `BUILD_QWEN3_6_35B_A3B=ON make configure`
adds the optional Qwen3.6-35B-A3B package.

The dashboard is a separate web build. Run `bun install` and `bun run build` in `apps/web`, then
add `--web-dir apps/web/dist` to the server command.

`-DNINFER_BUILD_PYTHON=ON` adds the `ninfer` Python module, which runs the Engine inside a
Python process such as a LoRA trainer. It returns rollouts with token ids and scores, reloads
adapters, and lends the frozen weights to PyTorch without a copy. See
[Python module](docs/python.md).

## Inkling 2 Mini

Inkling 2 Mini is a looped mixture-of-experts model. Its 24 stored layers make 48 layer visits per
token, and every layer routes to 8 of 128 experts. NInfer runs the checkpoint's own expert
formats: 4-bit NVFP4 weights and activations in layers 0 to 19 and 8-bit MXFP8 in layers 20 to 23,
on the 4090's INT8 and FP16 tensor cores. It supports text, images (no video),
DSpark speculative decoding, prefix reuse, the tiered continuation cache, OpenAI and Anthropic
serving with its own tool-call and reasoning formats, LoRA adapters, and both decision APIs. It
has no MTP, and its KV is qualified on `bf16` and `rk4v4`. Its numbers are under
[Inkling 2 Mini speed](#inkling-2-mini-speed), and [Which model?](#which-model) compares it with
Qwen3.8-27B.

The default build and the Docker image include it. Download the 18.80 GiB artifact from
[tensorninja2/Inkling-2-Mini-NInfer](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer) and check its SHA-256:

```bash
hf download tensorninja2/Inkling-2-Mini-NInfer inkling2_mini.ninfer --local-dir models
printf '%s  %s\n' \
  32c785c7d7f91a4445103d8ca5612ca124b859df9378c20494e9c1696ed3c92a \
  models/inkling2_mini.ninfer | sha256sum --check
```

To build the same file yourself, convert the checkpoint. The converter copies the native weights
unchanged and needs Python with `torch` and `safetensors`:

```bash
hf download thinkingmachines/Inkling-2-Mini \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --local-dir models/Inkling-2-Mini
python3 -m tools.convert.inkling2_mini.convert --model models/Inkling-2-Mini \
  --out models/inkling2_mini.ninfer
```

With the [native build](#native-build), run the CLI or the server. The server advertises the model as `inkling-2-mini`:

```bash
./build-sm89/apps/ninfer models/inkling2_mini.ninfer --vision on \
  --messages examples/cli/messages/image_chart.json \
  --max-context 16384 --max-new 512 --spec dspark --draft-tokens 3

./build-sm89/apps/ninfer-serve models/inkling2_mini.ninfer \
  --max-context 131072 --kv-dtype rk4v4 --vision on --spec dspark --draft-tokens 3
```

The Docker image downloads only the Qwen3.8-27B files. To serve Inkling 2 Mini from it, mount the
downloaded artifact and give `ninfer-serve` as the command, which replaces the Qwen3.8-27B default.
`NINFER_FETCH=0` skips the Qwen3.8-27B download:

```bash
docker run --detach --name ninfer-inkling --gpus all --publish 8080:8080 \
  --env NINFER_FETCH=0 \
  --volume "$PWD/models/inkling2_mini.ninfer:/models/inkling2_mini.ninfer:ro" \
  ghcr.io/tensorninja/ninfer-4090:latest \
  ninfer-serve /models/inkling2_mini.ninfer --host 0.0.0.0 --port 8080 \
  --max-context 131072 --kv-dtype rk4v4 --vision on --spec dspark --draft-tokens 3 \
  --web-dir /opt/ninfer/web
```

`--draft-tokens` takes 1 to 7. Three is fastest at one and three concurrent requests, because a
wider verify reads more experts. Greedy output is the same with and without DSpark. The context
limit is 262,144 tokens even though the checkpoint advertises 1,048,576, because the attention
kernel stops there. The [model reference](docs/maintainer/inkling-2-mini-model.md) describes the
mathematics, the runtime, and how the port was checked against an FP32 reference.

### Inkling 2 Mini adapters and decisions

Inkling 2 Mini serves LoRA adapters and System One decisions the way Qwen3.8-27B does, from its
own adapter directory. A pool rejects adapters converted for another model, so keep the two apart:

| Adapter | What it does | File |
|---|---|---|
| [`inkling-2-mini-caveman-1`](https://huggingface.co/tensorninja2/inkling-2-mini-caveman-1) | Test adapter with no real-world use. The model answers in terse caveman speech with a pirate accent. Rank 16 on the seven attention projections. | `caveman-1.lora.ninfer`, 21 MB |
| [`inkling-2-mini-decision-2`](https://huggingface.co/tensorninja2/inkling-2-mini-decision-2) | Current decision adapter. Rank-16 LoRA on the seven attention projections plus a pointer head, temperature 1.701. | `inkling-2-mini-decision-2.lora.ninfer`, 24 MB |
| [`inkling-2-mini-decision-1`](https://huggingface.co/tensorninja2/inkling-2-mini-decision-1) | Previous decision adapter. Same sites and head, temperature 1.289. | `inkling-2-mini-decision-1.lora.ninfer`, 24 MB |
| [`inkling-2-mini-embedding-1`](https://huggingface.co/tensorninja2/inkling-2-mini-embedding-1) | Embedding adapter. Rank-16 LoRA on the seven attention projections plus a 2,304-wide head with Matryoshka widths down to 64. | `inkling-2-mini-embedding-1.lora.ninfer`, 32 MB |

```bash
hf download tensorninja2/inkling-2-mini-caveman-1 caveman-1.lora.ninfer \
  --local-dir lora/inkling-2-mini
hf download tensorninja2/inkling-2-mini-decision-2 inkling-2-mini-decision-2.lora.ninfer \
  --local-dir lora/inkling-2-mini
hf download tensorninja2/inkling-2-mini-embedding-1 inkling-2-mini-embedding-1.lora.ninfer \
  --local-dir lora/inkling-2-mini
./build-sm89/apps/ninfer-serve models/inkling2_mini.ninfer --kv-dtype bf16 \
  --max-context 32768 --lora-dir lora/inkling-2-mini --lora-slots 2
```

`tools/convert/inkling2_mini/convert_lora.py` converts your own PEFT adapter:

```bash
python3 -m tools.convert.inkling2_mini.convert_lora --adapter "$peft" \
  --out lora/inkling-2-mini/my-adapter.lora.ninfer
```

A generative adapter becomes the chat model `inkling-2-mini-<name>`. A decision adapter keeps its
bare name on `/v1/decisions` and `/typesafe/v1/systemone`, and an embedding adapter keeps its
bare name on `/v1/embeddings`. With DSpark, the drafter proposes from
the base weights and the target verifies with the adapter.

`inkling-2-mini-decision-2` is the current Inkling decision adapter. Its accuracy against
`qwen3.8-27b-decision-2` is under [Decision-2 adapters](#decision-2-adapters), and its looser
per-question probabilities under [Decision fidelity](#decision-fidelity-depends-on-the-kv-mode).

A rank-16 attention adapter costs 7% of decode and 8% of prefill. Expert sites raise the decode
cost to 9.5% and make every slot 776 MiB instead of 20 MiB. A pool holding the decision adapter
lowers automatic KV capacity by 31%, from 420K to 291K tokens with `rk4v4` and four lanes.
[LoRA cost](docs/performance.md#lora-adapters)

## Qwen4-35B-A3B

Qwen4-35B-A3B is a hybrid mixture-of-experts model with about 3B active parameters per token. Of
its 40 layers, 10 use sparse attention that reads only the keys an indexer selects and 30 use Gated
DeltaNet. Every layer routes to 8 of 256 experts beside a shared expert, the residual stream runs as
four hyper-connection streams, and an n-gram embedding table adds a per-token input. NInfer supports
text, images and video, MTP speculative decoding with one to three draft tokens, prefix reuse, the
tiered continuation cache, OpenAI and Anthropic serving with the model's own reasoning-effort
levels and tool-call tokens, LoRA adapters, both decision APIs and embeddings. It has no DFlash.
Its KV passes the quality gate on `bf16`, `int8`, `rk8v4` and `rk4v4`, and it refuses `rk2v4-e8`
at startup. Its numbers are under [Qwen4-35B-A3B speed](#qwen4-35b-a3b-speed).

The default build includes it. Download the 31.34 GiB artifact from
[tensorninja2/Qwen4-35B-A3B-NInfer](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer) and
check its SHA-256:

```bash
hf download tensorninja2/Qwen4-35B-A3B-NInfer qwen4_35b_a3b.ninfer --local-dir models
printf '%s  %s\n' \
  59994802452fc867cce4a16d17f1c350609e6c744a1eee953f69fa100765cc01 \
  models/qwen4_35b_a3b.ninfer | sha256sum --check
```

To build a file yourself, convert the checkpoint (`Qwen/Qwen4-35B-A3B`). Calibration measures
per-column importance on a JSONL conversation corpus in the format
`tools/convert/qwen3_8_27b/calibrate.py` describes. Conversion then quantizes the routed experts to
4-bit gate/up and 5-bit down and the dense projections to 8 bits, and keeps Vision in BF16. The
converter needs a GPU with more than 10 GiB free, and both steps need Python with `torch`,
`safetensors` and a `transformers` that has the `qwen4_moe` model. The published file used a
524,288-token corpus of agentic, chat, code and reasoning conversations, so a file built from
another corpus has a different SHA-256:

```bash
python3 -m tools.convert.qwen4_35b_a3b.calibrate --model models/Qwen4-35B-A3B \
  --corpus CORPUS.jsonl --out models/qwen4_35b_a3b.importance.safetensors
python3 -m tools.convert.qwen4_35b_a3b.convert --model models/Qwen4-35B-A3B \
  --importance models/qwen4_35b_a3b.importance.safetensors --out models/qwen4_35b_a3b.ninfer
```

The artifact is 31.34 GiB. The weights take 19.88 GiB of the card with dynamic Vision and no MTP,
20.36 GiB with MTP, and 21.19 GiB with Vision resident too. The 10.13 GiB n-gram table stays in
pinned host RAM, so the host needs that much free memory beside the page cache. With the
[native build](#native-build), run the CLI or the server. The server advertises the model as
`qwen4-35b-a3b`:

```bash
./build-sm89/apps/ninfer models/qwen4_35b_a3b.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 16384 --max-new 512 --spec mtp --draft-tokens 2

./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer \
  --max-context 262144 --max-concurrency 8 --kv-capacity auto --kv-dtype rk4v4 \
  --spec mtp --draft-tokens 2
```

The server command takes requests of up to 262,144 tokens on eight lanes that share one KV pool,
with dynamic Vision.
`--vision on` at that context starts only with one lane and no MTP. MTP drafts with the full output
head, so the server rejects `--lm-head-draft`. Two draft tokens is the recommended setting. The
[model reference](docs/maintainer/qwen4-35b-a3b-model.md) describes the mathematics and the
[artifact reference](docs/maintainer/qwen4-35b-a3b-artifact.md) the storage and its quality
qualification.

### Qwen4-35B-A3B adapters and decisions

Qwen4-35B-A3B serves generative, decision and embedding adapters the way Qwen3.8-27B does, from
its own adapter directory:

| Adapter | What it does | File |
|---|---|---|
| [`qwen4-35b-a3b-caveman-1`](https://huggingface.co/tensorninja2/qwen4-35b-a3b-caveman-1) | Test adapter with no real-world use. The model answers in terse caveman speech with a pirate accent. Rank 16 on all 13 sites. | `caveman-1.lora.ninfer`, 42 MB |
| [`qwen4-35b-a3b-decision-1`](https://huggingface.co/tensorninja2/qwen4-35b-a3b-decision-1) | Current decision adapter. Rank-16 LoRA on all 13 sites plus a pointer head, temperature 1.823. | `qwen4-35b-a3b-decision-1.lora.ninfer`, 45 MB |
| [`qwen4-35b-a3b-embedding-1`](https://huggingface.co/tensorninja2/qwen4-35b-a3b-embedding-1) | Embedding adapter. Rank-16 LoRA on six sites plus a 2,048-wide head with Matryoshka widths down to 64. | `qwen4-35b-a3b-embedding-1.lora.ninfer`, 24 MB |

```bash
hf download tensorninja2/qwen4-35b-a3b-caveman-1 caveman-1.lora.ninfer \
  --local-dir lora/qwen4-35b-a3b
hf download tensorninja2/qwen4-35b-a3b-decision-1 qwen4-35b-a3b-decision-1.lora.ninfer \
  --local-dir lora/qwen4-35b-a3b
hf download tensorninja2/qwen4-35b-a3b-embedding-1 qwen4-35b-a3b-embedding-1.lora.ninfer \
  --local-dir lora/qwen4-35b-a3b
./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer --max-context 262144 \
  --max-concurrency 8 --kv-capacity auto --kv-dtype rk4v4 --spec mtp --draft-tokens 2 \
  --lora-dir lora/qwen4-35b-a3b --lora-slots 2
```

To serve your own adapter, convert its PEFT directory into the same directory:

```bash
python3 -m tools.convert.qwen4_35b_a3b.convert_lora --adapter "$peft" \
  --out lora/qwen4-35b-a3b/my-adapter.lora.ninfer
./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer --max-context 262144 \
  --max-concurrency 8 --kv-capacity auto --kv-dtype rk4v4 --spec mtp --draft-tokens 2 \
  --lora-dir lora/qwen4-35b-a3b --lora-slots 2
```

Adapters can train the sparse-attention query, gate, key, value and output projections, the
Gated DeltaNet input, control and output projections, and the shared expert. Routed experts, the
router, the n-gram and indexer projections, the hyper-connections, the embedding, the output
head, MTP and Vision stay frozen. The converter rejects an adapter that trains any of them and
names the module. A rank-16 slot with every site is 40.37 MiB, and a decision adapter adds a
2 MiB pointer head. The MTP layer drafts from the base weights and the target verifies with the
adapter.

A generative adapter becomes the chat model `qwen4-35b-a3b-<name>`. A decision adapter, converted
with `--decision-head`, keeps its bare name on `/v1/decisions` and `/typesafe/v1/systemone`. Its
state opens with the model's own effort-`off` system turn, and its pointer head reads the final
hyper-connection mixer's output, because Qwen4 has no final norm. Decisions run on BF16
activations. BF16 rounding already moves this model's expert routing, so NInfer holds the served
readout to the error of a plain BF16 prefill rather than to kev's per-question tolerance
([Qwen4-35B-A3B fidelity](docs/serving.md#qwen4-35b-a3b-fidelity)).

An embedding adapter, converted with `--embedding-head`, keeps its bare name on `/v1/embeddings`.
Its head is `[D, 2048]` with Matryoshka widths and reads the same final mixer output at each
item's `<|endoftext|>`. Embeddings also run on BF16 activations, and NInfer holds them to the same
plain BF16 prefill floor.

`qwen4-35b-a3b-embedding-1` trained one epoch on embedding-2's 68,000 records, with a rank-16 LoRA
on the sparse-attention query with its gate, key, value and output, the Gated DeltaNet output, and
the shared expert's down projection. Scored through the server with `rk4v4` KV:

| Width | Development MRR@10 | MTEB average | Release panel nDCG@10 |
|---:|---:|---:|---:|
| 64 | 0.888 | 0.625 | 0.990 |
| 256 | 0.932 | 0.664 | 0.997 |
| 1024 | 0.938 | 0.676 | 0.998 |
| 2048 | 0.939 | 0.676 | 0.998 |

At full width `qwen3.8-27b-embedding-2` scores 0.941 on development retrieval and 0.678 on MTEB.
The Qwen4 adapter embeds 95.5 items/s on the development items, against 52.6 items/s for
`qwen3.8-27b-embedding-2`. Its [card](model-cards/qwen4-35b-a3b-embedding-1/README.md) has the
per-task scores and the comparison with the Qwen3.8-27B and Inkling 2 Mini embedding adapters.

`qwen4-35b-a3b-decision-1` trained one epoch on the decision-2 mix from a cold start and serves at
temperature 1.823. Scored through the server with BF16 KV beside `qwen3.8-27b-decision-2`, its
accuracy differed by +2.7 points on hard-v1, −2.7 on devtools-v1, −0.9 on decision-v7 and −1.4
on breadth-v1. On the locked tests it reached 0.851 on decision-v7 and 0.804 on breadth-v1,
against 0.870 and 0.815. It answered none of transfer-v9's 110 unknowable questions at 0.9
confidence or more; `qwen3.8-27b-decision-2` answered 25.5% of them that way. Its
[card](model-cards/qwen4-35b-a3b-decision-1/README.md) has every panel and the locked tests.

An applied adapter adds about 1 to 2 ms to a decode round, and 3 to 4 ms to an eight-lane round
with two MTP draft tokens. A pool costs base requests nothing measurable. A cold decision on a
7,180-token state with 20 questions takes about 0.84 s.
[LoRA cost](docs/performance.md#qwen4-lora-adapters) and the
[adapter reference](docs/maintainer/qwen4-35b-a3b-lora-adapters.md) have the details.

## Muse Glimmer 1.5 30B

Muse Glimmer 1.5 30B is Meta's dense 52-layer model, trained with 4-bit weights, 8-bit activations
and a 4-bit global KV cache in the loop. Three of every four layers use 2,048-token sliding-window
attention and every fourth layer attends globally. NInfer runs the checkpoint as trained: the INT4
weights with their fractional offsets, per-token INT8 activations at every projection, and the
trained `fq4g32` KV codec. It supports text, images and video, DFlash-2 speculative decoding with
Meta's INT4 assistant and one to fifteen draft tokens, prefix reuse, the tiered continuation
cache, the CLI, OpenAI and Anthropic serving with the model's tool-call framing and reasoning
efforts `low` to `xhigh`, and the [Python module](docs/python.md). Thinking cannot be turned off.
KV runs on `fq4g32` (the default) or `bf16`. The context is 262,144 tokens by default, and
`--max-context` takes one session up to 1,048,576. It serves LoRA, decision and embedding adapters
([Muse Glimmer 1.5 30B adapters](#muse-glimmer-15-30b-adapters-and-decisions)). Its numbers are
under [Muse Glimmer 1.5 30B speed](#muse-glimmer-15-30b-speed).

The default build includes it. Download the 16.58 GiB artifact, with the DFlash-2 assistant and
Vision, from
[tensorninja2/Muse-Glimmer-1.5-30B-NInfer](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer)
and check its SHA-256:

```bash
hf download tensorninja2/Muse-Glimmer-1.5-30B-NInfer muse_glimmer_1_5_30b.ninfer --local-dir models
printf '%s  %s\n' \
  ec89e9e5122a0e83946686c9636e545edba7719af679fbe414053abde5af7563 \
  models/muse_glimmer_1_5_30b.ninfer | sha256sum --check
```

To build the file yourself, convert Meta's checkpoint and assistant
(`meta-models/Muse-Glimmer-1.5-30B-INT4` and `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`).
Conversion keeps every stored bit and runs in about six minutes on the 4090 host. The converter
checks the checkpoints' pinned revisions:

```bash
python3 -m tools.convert.muse_glimmer_1_5_30b.convert \
  --model models/Muse-Glimmer-1.5-30B-INT4 \
  --assistant models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --out models/muse_glimmer_1_5_30b.ninfer
```

The artifact is 16.58 GiB. Text takes 12.73 GiB of the card, the assistant 1.63 GiB, and Vision
1.54 GiB when resident; the 0.65 GiB token table stays in pinned host RAM. With the
[native build](#native-build), run the CLI or the server. The server advertises the model as
`muse-glimmer-1.5-30b`:

```bash
./build-sm89/apps/ninfer models/muse_glimmer_1_5_30b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 --reasoning-effort low --spec dflash --draft-tokens 15

./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer \
  --max-context 262144 --max-concurrency 8 --kv-capacity auto --spec dflash --draft-tokens 7
```

The server command takes requests of up to 262,144 tokens on eight lanes that share one KV pool,
with dynamic Vision and the assistant together. Use fifteen draft tokens for one to four lanes and
seven for eight. A single 1M-token session needs `--max-context 1048576 --kv-capacity 1048576
--max-concurrency 1`. The [model reference](docs/maintainer/muse-glimmer-1.5-30b-model.md)
describes the mathematics, quantization and qualification, and the
[artifact reference](docs/maintainer/muse-glimmer-1.5-30b-artifact.md) the storage.

### Muse Glimmer 1.5 30B adapters and decisions

Muse Glimmer 1.5 30B serves generative, decision and embedding adapters from its own adapter
directory:

| Adapter | What it does | File |
|---|---|---|
| [`muse-glimmer-1.5-30b-caveman-1`](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-caveman-1) | Test adapter with no real-world use. The model answers in terse caveman speech with a pirate accent. Rank 16 on all eight sites. | `caveman-1.lora.ninfer`, 210 MB |
| [`muse-glimmer-1.5-30b-decision-1`](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-decision-1) | Current decision adapter. Rank-16 LoRA on all eight sites plus a pointer head, temperature 1.866. | `muse-glimmer-1.5-30b-decision-1.lora.ninfer`, 217 MB |
| [`muse-glimmer-1.5-30b-embedding-1`](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-embedding-1) | Embedding adapter. Rank-16 LoRA on all eight sites plus a 4,096-wide head with Matryoshka widths down to 64. | `muse-glimmer-1.5-30b-embedding-1.lora.ninfer`, 264 MB |

```bash
hf download tensorninja2/muse-glimmer-1.5-30b-caveman-1 caveman-1.lora.ninfer \
  --local-dir lora/muse-glimmer-1.5-30b
hf download tensorninja2/muse-glimmer-1.5-30b-decision-1 \
  muse-glimmer-1.5-30b-decision-1.lora.ninfer --local-dir lora/muse-glimmer-1.5-30b
hf download tensorninja2/muse-glimmer-1.5-30b-embedding-1 \
  muse-glimmer-1.5-30b-embedding-1.lora.ninfer --local-dir lora/muse-glimmer-1.5-30b
./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer --max-context 262144 \
  --max-concurrency 8 --kv-capacity auto --spec dflash --draft-tokens 7 \
  --lora-dir lora/muse-glimmer-1.5-30b --lora-slots 2
```

To serve your own adapter, convert its PEFT directory into the same directory:

```bash
python3 -m tools.convert.muse_glimmer_1_5_30b.convert_lora --adapter "$peft" \
  --out lora/muse-glimmer-1.5-30b/my-adapter.lora.ninfer
./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer --max-context 262144 \
  --max-concurrency 8 --kv-capacity auto --spec dflash --draft-tokens 7 \
  --lora-dir lora/muse-glimmer-1.5-30b --lora-slots 2
```

Adapters can train eight sites in every one of the 52 layers: the attention query, key, value, gate
and output projections and the MLP gate, up and down projections. The embedding, the output head,
the assistant and Vision stay frozen. Ranks 8, 16, 32 and 64 are accepted. A rank-16 slot with
every site is 199.88 MiB. An embedding adapter with a 4,096-wide head in the pool adds 52 MiB to
every slot, and a decision adapter adds 6.5 MiB. Each correction reads the projection's BF16 input,
before its INT8 codec, and the base projections keep their trained INT4 weights and INT8
activations in every phase. Add `--decision-head` or `--embedding-head` to convert a decision or
embedding adapter.

A generative adapter becomes the chat model `muse-glimmer-1.5-30b-<name>`. DFlash-2 works with
adapters, but the assistant drafts from the base weights. An adapter that changes the model's
answers lowers acceptance: with the rank-16 `caveman-1` test adapter, 11.3% of drafts were
accepted at seven draft tokens, against 27.0% for the base weights. DFlash-2 still decoded that
adapter 1.46 times faster than plain decode.

A decision adapter keeps its bare name on `/v1/decisions` and `/typesafe/v1/systemone`, and an
embedding adapter keeps its bare name on `/v1/embeddings`. Both run as prefill alone, without
CUDA Graphs or DFlash. The images of one request's questions or embedding items share 4,096
Vision rows, and a request that needs more is rejected.

`muse-glimmer-1.5-30b-embedding-1` trained one epoch on the 68,000 records of
`qwen3.8-27b-embedding-2`, with a rank-16 LoRA on all eight sites. Scored through the server with
`fq4g32` KV:

| Width | Development MRR@10 | MTEB average | Release panel nDCG@10 |
|---:|---:|---:|---:|
| 64 | 0.909 | 0.611 | 0.993 |
| 256 | 0.939 | 0.654 | 0.997 |
| 1024 | 0.947 | 0.668 | 0.998 |
| 4096 | 0.950 | 0.668 | 0.998 |

Its development retrieval is the highest of the four embedding adapters at every width shown, but
those queries come from the training sources, so that split is not a benchmark. Its MTEB average at
full width is below `qwen3.8-27b-embedding-2` (0.678) and `qwen4-35b-a3b-embedding-1` (0.676). It
beats both on the two MTEB retrieval tasks and trails both on clustering, sentence similarity and
emotion classification. It embeds 72.0 items/s on the development items, against 95.5 for the
Qwen4 adapter. Its [card](model-cards/muse-glimmer-1.5-30b-embedding-1/README.md) has the per-task scores.

`muse-glimmer-1.5-30b-decision-1` trained one epoch on the decision-2 mix from a cold start and
serves at temperature 1.866. Scored through the server with `fq4g32` KV, on the hard panel it is
3.3 points [+1.5, +5.2] more accurate than `qwen4-35b-a3b-decision-1` and 6.0 points [+4.0, +7.9]
more accurate than `qwen3.8-27b-decision-2`. On devtools it ties Qwen4 (+0.3 [−1.8, +2.2]) and
trails Qwen3.8 by 2.5 points [−4.9, −0.1]. Over the two panels together it leads by 2.0 and 2.5
points. On transfer-v4's short states it is 2.1
and 3.0 points less accurate than those two, and it fails kev's short-state guards against both.
It answered 2 of transfer-v9's 110 unknowable questions at 0.9 confidence or more. Its
[card](model-cards/muse-glimmer-1.5-30b-decision-1/README.md) has every panel and the training
recipe. The [adapter reference](docs/maintainer/muse-glimmer-1.5-30b-lora-adapters.md) has the
formats, sites and qualification, and [LoRA cost](docs/performance.md#muse-lora-adapters) has
the measurements.

## Dashboard and playgrounds

With `--web-dir`, the server serves its own dashboard on the API port. It needs no second process,
exporter, or time-series database. It shows throughput, the decode batch, lane occupancy, queue
depth, where time to first token goes, cache fill and churn across the three tiers, per-adapter
usage and slot residency, decisions with their latency split, board telemetry from NVML, and the
VRAM budget. It can also replay a `--request-log-jsonl` file offline.
[`/playground/chat`](docs/dashboard.md#chat-playground) runs one conversation through up to four
columns, each with its own model or adapter, protocol, effort, and sampling, and shows replies as
Markdown, raw text, or tokens colored by probability.
[`/playground`](docs/dashboard.md#playground) builds and runs OpenAI and TypeSafe decision
requests, with image inputs on the OpenAI side, and shows each answer's distribution.
`/playground/embeddings` embeds text and image items with an embedding adapter and shows their
similarity matrix and a retrieval ranking. The
screenshots below predate the decision views.

![NInfer dashboard under a light agent workload: three lanes with one running, reuse served from
resident VRAM, and an empty disk cache tier.](media/dashboard-steady.png)

**Steady state.** Three lanes and three queued requests. 60% of prompt tokens never reach prefill,
and 96% of that reuse is found already resident in VRAM.

![The same dashboard oversubscribed: eight requests queued, the board pinned at its software power
cap, and both the host and disk cache tiers flagged at capacity.](media/dashboard-saturated.png)

**Saturated.** Four lanes, eight queued requests, and the board at `SW_POWER_CAP`. 71% of prompt
tokens still avoid prefill, but every restore now comes from host RAM or disk, and every evicted
session moved down a tier instead of being dropped.

The [dashboard guide](docs/dashboard.md) explains every panel and the `/telemetry` and `/events`
endpoints behind it.

## What this fork changes

This fork is an `sm_89` port of [NInfer-3090](https://github.com/Don-Chad/ninfer-3090), which
derives from [Neroued/ninfer](https://github.com/Neroued/ninfer). Beyond the speed work above:

- **Inkling 2 Mini.** A second model family runs the checkpoint's native NVFP4 and MXFP8 experts
  on the 4090's INT8 and FP16 tensor cores, with DSpark drafting, image input, LoRA adapters,
  decisions, and embeddings, behind the same Engine and server. [Inkling 2 Mini](#inkling-2-mini)
- **Tiered continuation cache.** Complete model state moves between GPU lanes (L1), host RAM (L2),
  and a restart-persistent content-addressed disk store (L3). For Qwen3.8-27B that is paged KV,
  Gated DeltaNet recurrent state, hidden state, turn checkpoints, and MTP state. For Inkling 2 Mini
  it includes the sliding-window rings and convolution state. Every restore is checked against the
  artifact's SHA-256, the runtime layout, and the exact token, position, and media identity.
  Exports run off the execution thread. [Tiered continuation cache](docs/continuation-cache.md)
- **Prefix anchors.** A lane resumes from the deepest of its execution frontier, a rolling
  checkpoint after the latest tool results (`--prefix-checkpoint-policy rolling-tool`), and an
  anchor before the last user message. The request log reports the path it took as
  `prefix_reuse_path`.
- **Concurrent lanes.** One to eight lanes share one KV page pool. New requests start their
  prefill while another lane is still prefilling, so an 8K-token prompt behind a 131K-token one
  gets its first token in 2.4 s.
- **Slots.** `GET /slots` shows each lane's real state, and with `--slot-save-path`,
  `POST /slots/{id}?action=save|restore|erase` moves a lane's session to and from disk.
  `--auto-save-evicted` saves a session before an eviction destroys it.
- **Rotated KV modes.** `rk8v4`, `rk4v4`, and `rk2v4-e8` come from the
  [UDPSendToFailed sibling fork](https://github.com/UDPSendToFailed/ninfer-4090). This fork moved
  every packed 4-bit plane to one midrise codec. [Fork comparison](docs/udp-fork-comparison.md)
- **Agent-ready OpenAI surfaces.** Responses has native reasoning summaries, stored
  `item_reference` inputs, and explicit errors for unsupported fields instead of silent acceptance.
- **Published Docker image.** GitHub Actions publishes the engine and dashboard image to GHCR. On
  first start the container downloads the pinned model and adapters into a volume and checks their
  SHA-256.

## Known limits

- **Qwen3.8-27B prefill quantizes activations.** The INT8 prefill routes are a declared precision
  boundary, so greedy output can differ from a BF16-prefill build. In screening, 7 of 12 short
  prompts were byte-identical and the other 5 were paraphrases with no factual or arithmetic error.
  Long-context retrieval stayed exact. AIME and GPQA were not re-run under this profile.
- **Qwen3.8-27B short prompts are about 3 to 4% slower** below 250 tokens, about 15 ms at 229
  tokens, because the INT8 routes cover every prompt length. That keeps a token's result
  independent of the call that computed it, which prefix reuse depends on.
- **A restored prefix is not bit-identical to a cold prefill.** Both compute the same inputs, but
  the arithmetic follows different chunk boundaries. On Qwen3.8-27B the FP32 recurrent state
  accumulates differently. On Inkling 2 Mini the boundaries move BF16 roundings, router choices, and
  NVFP4 scales, and its 48 layer visits amplify them. A cold prefill is bit-reproducible across
  runs.
- **Inkling 2 Mini has no video and no MTP.** It drafts with DSpark and takes images only. The
  Docker image does not download its artifact, so you download it and mount it. Its context stops at 262,144 tokens although the checkpoint advertises 1,048,576.
- **Qwen4-35B-A3B has no DFlash.** It refuses `rk2v4-e8`, and the Docker image does not download
  its artifact, so you download it and mount it. It needs 10.13 GiB of free host RAM for its
  n-gram table. Against the FP32 checkpoint its stored weights score a mean KLD of 0.01999,
  against 0.01279 for the BF16 checkpoint. That misses the project's relative storage rule, as
  every 4-bit file measured does, Unsloth's UD-IQ4_NL included.
- **Muse Glimmer 1.5 30B always thinks.** `muse-glimmer-1.5-30b-decision-1` trails the Qwen
  decision adapters on short states, and `muse-glimmer-1.5-30b-embedding-1` trails the Qwen
  embedding adapters on the MTEB average. The Docker image does not download its artifact, so you
  download it and mount it. KV runs on `fq4g32` or `bf16` only. The 1,048,576-token run
  used text alone, without the assistant or Vision, and the model stopped at its answer before the
  context filled. At the default `xhigh` effort a 3,072-token rollout spends every token on
  reasoning.
- **Inkling 2 Mini decision probabilities are looser.** Its 4-bit expert activations compound over
  48 layer visits, so one question's probability can move by up to about 0.5 between equivalent
  evaluations. [Decision fidelity](#decision-fidelity-depends-on-the-kv-mode)
- **One unit of GPU work at a time.** Prefill chunks of different lanes interleave and decode
  rounds alternate with prefill, but prefill never runs beside decode. Decisions and embeddings are
  prefill units too.
- **Measured at one to four lanes.** Higher lane counts are untested on the 4090, except
  Qwen4-35B-A3B and Muse Glimmer 1.5 30B decode, which were measured at eight.
- **Keep Qwen3.8-27B's `--prefill-chunk` at 2,688 or below.** Larger chunks leave the split-K
  schedule.
- **The adapter pool is fixed at startup, and each model needs its own.** Adding or removing an
  adapter takes a restart, and a pool rejects adapters converted for another model.
- **One GPU, one model per server.** A build can contain every model, but a server loads one
  artifact. There is no multi-GPU execution and no weight offload. The Qwen3.8-27B `nvfp4`
  artifact needs Blackwell FP4 tensor cores and does not run on this card. Inkling 2 Mini's NVFP4
  experts run on the INT8 and FP16 tensor cores instead. The Windows path and the Qwen3.6-35B-A3B
  target come from the 3090 base and are untested on the 4090.

## Documentation

- [HTTP serving](docs/serving.md): every endpoint, streaming, prefix reuse, decisions, embeddings,
  and errors.
- [CLI](docs/cli.md): the `ninfer` command-line runner.
- [Python module](docs/python.md): the Engine inside a Python process, with zero-copy weight views.
- [Tiered continuation cache](docs/continuation-cache.md): tiers, session routing, and persistence.
- [Performance](docs/performance.md): methods and results.
- [Dashboard](docs/dashboard.md): panels, telemetry, and the playgrounds.
- [Inkling 2 Mini model reference](docs/maintainer/inkling-2-mini-model.md): the model's
  mathematics, the runtime, and how the port was checked against an FP32 reference.
- [Qwen4-35B-A3B model reference](docs/maintainer/qwen4-35b-a3b-model.md),
  [artifact reference](docs/maintainer/qwen4-35b-a3b-artifact.md) and
  [adapter reference](docs/maintainer/qwen4-35b-a3b-lora-adapters.md): the mathematics, the
  storage and its quality qualification, and the adapter sites and decision layout.
- [Muse Glimmer 1.5 30B model reference](docs/maintainer/muse-glimmer-1.5-30b-model.md),
  [artifact reference](docs/maintainer/muse-glimmer-1.5-30b-artifact.md) and
  [adapter reference](docs/maintainer/muse-glimmer-1.5-30b-lora-adapters.md): the mathematics,
  quantization, qualification, storage, and the adapter sites, decisions and embeddings.
- [Documentation map](docs/README.md): everything else, including maintainer references.

## Upstream and credits

- [Neroued/ninfer](https://github.com/Neroued/ninfer): the engine, developed for the RTX 5090
  (`sm_120a`).
- [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090): the SM86 compatibility layer,
  ReplaySSM integration, and Qwen3.8 runtime support this fork builds on. Its
  [v0.6.1 release notes](RELEASE_NOTES_0.6.1.md) describe the inherited state.
- [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090): a sibling RTX 4090
  port. The rotated KV modes, the E8 root codec, the configurable Vision scratchpad, and the 1M
  visible-keys envelope are their work, cherry-picked with authorship preserved.
- [shantanusingh16/ninfer-4090](https://github.com/shantanusingh16/ninfer-4090): the
  llama.cpp-compatible `timings` block.
- [jram4/ninfer-4090](https://github.com/jram4/ninfer-4090): an earlier RTX 4090 port of a July 2026
  snapshot.

## License

Apache License 2.0. See [LICENSE](LICENSE).
