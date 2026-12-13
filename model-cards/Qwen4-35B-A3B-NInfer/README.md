---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
tags:
  - ninfer
  - qwen4
  - mixture-of-experts
  - multimodal
  - conversational
  - cuda
  - rtx-4090
---

# Qwen4-35B-A3B for NInfer-4090

This model card is the version-controlled source for
[tensorninja2/Qwen4-35B-A3B-NInfer](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer).

The repository contains [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) converted to
the native `.ninfer` artifact format of [NInfer-4090](https://github.com/tensorninja/ninfer-4090),
a C++/CUDA inference engine for this model on one RTX 4090. The file works only with NInfer. It is
not a Transformers checkpoint, Safetensors distribution, or GGUF file.

Qwen4-35B-A3B is a hybrid mixture-of-experts model with about 3B active parameters per token. Of
its 40 layers, 10 use sparse attention over the keys an indexer selects and 30 use Gated DeltaNet.
Every layer routes to 8 of 256 experts beside a shared expert. The residual stream runs as four
hyper-connection streams, and an n-gram embedding table adds a per-token input.

## Artifact

| Field | Value |
|---|---|
| Filename | `qwen4_35b_a3b.ninfer` |
| Size | 33,646,850,304 bytes (31.34 GiB) |
| SHA-256 | `59994802452fc867cce4a16d17f1c350609e6c744a1eee953f69fa100765cc01` |
| Container version | 2 |
| NInfer model ID | `qwen4-35b-a3b` |
| NInfer weights ID | `groupwise-int` |
| NInfer target key | `qwen4_35b_a3b` |
| Conversion recipe | `qwen4_35b_a3b-v4` |
| Stored objects | 1,166 (1,161 tensors and 5 resources) |

NInfer-4090 converted this file from the BF16 checkpoint with importance-weighted quantization.
The routed experts store gate/up in a 4-bit format with 256-element superblocks and a nonlinear
codebook (`NL4B256_F16S`) and down in 5 bits (`Q5G64_F16S`). The dense projections use 8 bits
(`W8G32_F16S`), and Vision stays in BF16. The n-gram table stores 4-bit rows (`Q4G64_F16S`). The
file also holds the MTP layer and the tokenizer, chat encoder and media-processor files that NInfer
needs.

To check a downloaded file, download `SHA256SUMS` beside it:

```bash
hf download tensorninja2/Qwen4-35B-A3B-NInfer SHA256SUMS --local-dir models
(cd models && sha256sum --check SHA256SUMS)
```

## Requirements

- [NInfer-4090](https://github.com/tensorninja/ninfer-4090), built from source. The default build
  includes Qwen4-35B-A3B;
- 64-bit Linux;
- NVIDIA GeForce RTX 4090 (`sm_89`);
- CUDA Toolkit 12.8 or newer;
- about 11 GiB of free host RAM, because the 10.13 GiB n-gram table stays in pinned host memory
  that the GPU reads directly.

## Download and run

```bash
hf download tensorninja2/Qwen4-35B-A3B-NInfer qwen4_35b_a3b.ninfer --local-dir models

./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer \
  --max-context 262144 --max-concurrency 8 --kv-capacity auto --kv-dtype rk4v4 \
  --spec mtp --draft-tokens 2
```

The server advertises the model as `qwen4-35b-a3b`. That command takes requests of up to 262,144
tokens on eight lanes that share one KV pool. `--draft-tokens` takes 1 to 3, and two is the
fastest. Without `--vision`, the server selects dynamic Vision when the encoder's KV lease fits the
pool. Dynamic Vision keeps the encoder weights in host RAM and borrows KV pages only while it
encodes an image or video. `--vision on` keeps the encoder on the GPU; at 262,144 tokens it starts
only with one lane and no MTP.

The Docker image of NInfer-4090 downloads only the Qwen3.8-27B files. To serve this artifact from
it, mount the file and give `ninfer-serve` as the command:

```bash
docker run --detach --name ninfer-qwen4 --gpus all --publish 8080:8080 \
  --env NINFER_FETCH=0 \
  --volume "$PWD/models/qwen4_35b_a3b.ninfer:/models/qwen4_35b_a3b.ninfer:ro" \
  ghcr.io/tensorninja/ninfer-4090:latest \
  ninfer-serve /models/qwen4_35b_a3b.ninfer --host 0.0.0.0 --port 8080 \
  --max-context 262144 --max-concurrency 8 --kv-dtype rk4v4 --spec mtp --draft-tokens 2 \
  --web-dir /opt/ninfer/web
```

See the [NInfer-4090 README](https://github.com/tensorninja/ninfer-4090#qwen4-35b-a3b) for more.

## Speed on one RTX 4090

Measured on an RTX 4090 at its 480 W limit with `rk4v4` KV, CUDA Graphs on, 1,024-token prefill
chunks and Vision off. Prefill rates come from the server's request log with prefix reuse and the
continuation cache off.

| Workload | Result |
|---|---:|
| Prefill, 4,094 / 32,767 / 131,070 tokens of dictionary words | 12,214 / 10,908 / 10,051 tok/s |
| Prefill, 131,059 / 258,026 tokens of source code | 8,878 / 8,492 tok/s |
| Decode, one stream, no drafter | 193.6 tok/s |
| Decode, one stream, MTP with 2 draft tokens | 303.8 tok/s at 70.2% acceptance |
| Decode, 8 streams together, no drafter / MTP2 | 814.4 / 905.6 tok/s |
| Decode at 258K depth, greedy, no drafter / MTP2 | 169.7 / 301.4 tok/s |

Only the 10 sparse-attention layers read the context, and only at the keys their indexer selects,
so decode at 258K depth keeps 88% of the shallow rate. Method and raw numbers are in
[Performance](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/performance.md#qwen4_35b_a3b).

## Quality

The reference is the FP32 forward of the BF16 checkpoint on 48 held-out windows, scored on the
70,641 positions of assistant turns. Each row gives KL(FP32 ‖ candidate) and top-1 agreement.

| Row | KLD | Top-1 |
|---|---:|---:|
| BF16 checkpoint in BF16 arithmetic | 0.01279 | 96.39% |
| This artifact's weights in FP32 arithmetic | 0.01999 | 95.55% |
| Unsloth UD-IQ4_NL, for comparison | 0.02008 | 95.53% |
| Unsloth UD-Q4_K_M, for comparison | 0.01651 | 95.90% |
| NInfer against this artifact's weights in FP32, BF16 KV | 0.00781 | 97.16% |
| NInfer against this artifact's weights in FP32, `rk4v4` KV | 0.01441 | 96.14% |
| NInfer end to end against the checkpoint, BF16 KV | 0.02050 | 95.56% |
| NInfer end to end against the checkpoint, `rk4v4` KV | 0.02420 | 94.98% |

NInfer's execution stays within 1.10 times the checkpoint's own BF16 error plus 0.002 on BF16,
INT8, `rk8v4` and `rk4v4` KV. `rk2v4-e8` fails that gate, so the server refuses it at startup. The
[artifact reference](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/maintainer/qwen4-35b-a3b-artifact.md#14-quality-qualification)
has every row.

## Supported use

The artifact supports:

- text generation with the model's reasoning-effort levels and tool-call tokens;
- image, multi-image and video messages;
- MTP speculative decoding with one to three draft tokens;
- BF16, INT8, `rk8v4` and `rk4v4` KV cache;
- LoRA adapters selected per request, such as the decision adapter
  [qwen4-35b-a3b-decision-1](https://huggingface.co/tensorninja2/qwen4-35b-a3b-decision-1), the
  embedding adapter
  [qwen4-35b-a3b-embedding-1](https://huggingface.co/tensorninja2/qwen4-35b-a3b-embedding-1), and
  the test adapter [qwen4-35b-a3b-caveman-1](https://huggingface.co/tensorninja2/qwen4-35b-a3b-caveman-1);
- OpenAI- and Anthropic-compatible serving, OpenAI Decisions and Embeddings, and TypeSafe System
  One.

## Limits

- NInfer-4090 runs on one RTX 4090 and one CUDA device, with a startup-fixed capacity of one to
  eight active requests.
- It does not provide large-scale or preemptive continuous batching, priority scheduling,
  multi-GPU execution, CPU or GPU offload, or distributed serving.
- The context limit is 262,144 tokens.
- There is no DFlash for this model, and `rk2v4-e8` KV is refused.
- The quantized experts and dense projections add error over the BF16 checkpoint, as the quality
  table shows.
- NInfer does not execute generated tool calls.

## Provenance

| Field | Value |
|---|---|
| Source repository | `Qwen/Qwen4-35B-A3B` |
| Source revision | `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` |
| Conversion recipe | `qwen4_35b_a3b-v4` |
| Calibration | 524,288 tokens of agentic, chat, code and reasoning conversations |
| Converter repository | `https://github.com/tensorninja/ninfer-4090` |
| Converter revision | `681eb1fb` |

The artifact identity, object inventory, and conversion provenance are in
[`artifact-manifest.json`](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer/blob/main/artifact-manifest.json).
The storage contract is in the
[Qwen4-35B-A3B artifact reference](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/maintainer/qwen4-35b-a3b-artifact.md).

## License

This artifact is distributed under the Apache License 2.0. The source
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) repository is also Apache-2.0.
