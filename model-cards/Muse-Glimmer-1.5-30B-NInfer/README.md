---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
tags:
  - ninfer
  - muse-glimmer
  - int4
  - quantization-aware-training
  - speculative-decoding
  - dflash
  - multimodal
  - conversational
  - cuda
  - rtx-4090
---

# Muse Glimmer 1.5 30B for NInfer-4090

This model card is the version-controlled source for
[tensorninja2/Muse-Glimmer-1.5-30B-NInfer](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer).

The repository contains Meta's
[Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) checkpoint
and its [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant),
converted to the native `.ninfer` artifact format of
[NInfer-4090](https://github.com/tensorninja/ninfer-4090), a C++/CUDA inference engine for this
model on one RTX 4090. The file works only with NInfer. It is not a Transformers checkpoint,
Safetensors distribution, or GGUF file.

Muse Glimmer 1.5 30B is a dense 52-layer model that Meta trained with 4-bit weights, per-token 8-bit
activations and a 4-bit global KV cache in the loop. Three of every four layers use 2,048-token
sliding-window attention with RoPE, and every fourth layer attends over the whole context without
position encoding. A 50-layer perception encoder reads images and video.

## Artifact

| Field | Value |
|---|---|
| Filename | `muse_glimmer_1_5_30b.ninfer` |
| Size | 17,798,758,656 bytes (16.58 GiB) |
| SHA-256 | `ec89e9e5122a0e83946686c9636e545edba7719af679fbe414053abde5af7563` |
| Container version | 2 |
| NInfer model ID | `muse-glimmer-1.5-30b` |
| NInfer weights ID | `int4` |
| NInfer target key | `muse_glimmer_1_5_30b` |
| Conversion recipe | `muse_glimmer_1_5_30b-exact-v1` |
| Stored objects | 1,522 (1,517 tensors and 5 resources) |

The conversion keeps every stored bit of the two checkpoints. It does not dequantize, requantize,
fuse or round anything. It only repacks the quantized matrices into the tile layouts NInfer's
kernels read. The verifier decodes every object back to its source tensor and compares it
bitwise. The file holds three regions:

| Region | Objects | Tensor bytes | Formats |
|---|---:|---:|---|
| Text, with the token table | 627 | 14,364,686,336 (13.38 GiB) | 4-bit group-256 weights with FP16 scale and fractional offset (`Q4G256_F16SO`), BF16 norms |
| DFlash-2 assistant | 81 | 1,750,399,488 (1.63 GiB) | `Q4G256_F16SO` projections, BF16 convolutions and candidate selector |
| Vision | 809 | 1,655,198,720 (1.54 GiB) | 4-bit group-32 (`Q4G32_F16SM`) and 8-bit group-32 (`W8G32_F16S`) projections, BF16 adapter |

It also holds the tokenizer, chat template, generation and processor files that NInfer needs.

To check a downloaded file, download `SHA256SUMS` beside it:

```bash
hf download tensorninja2/Muse-Glimmer-1.5-30B-NInfer SHA256SUMS --local-dir models
(cd models && sha256sum --check SHA256SUMS)
```

## Requirements

- [NInfer-4090](https://github.com/tensorninja/ninfer-4090), built from source. The default build
  includes Muse Glimmer 1.5 30B;
- 64-bit Linux;
- NVIDIA GeForce RTX 4090 (`sm_89`);
- CUDA Toolkit 12.8 or newer;
- about 2.2 GiB of free host RAM, because the 0.65 GiB token table stays in mapped host memory and
  dynamic Vision pins the 1.54 GiB encoder there.

## Download and run

```bash
hf download tensorninja2/Muse-Glimmer-1.5-30B-NInfer muse_glimmer_1_5_30b.ninfer --local-dir models

./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer \
  --max-context 262144 --max-concurrency 8 --kv-capacity auto --spec dflash --draft-tokens 7
```

The server advertises the model as `muse-glimmer-1.5-30b`. That command takes requests of up to
262,144 tokens on eight lanes that share one KV pool, with the default `fq4g32` KV cache, the
checkpoint's own 4-bit codec. `--draft-tokens` takes 1 to 15. Use 15 at one to four lanes and 7 at
eight. Without `--vision`, the server selects dynamic Vision when the encoder's KV lease fits the
pool. Dynamic Vision keeps the encoder weights in host RAM and borrows KV pages only while it
encodes an image or video. One session of up to 1,048,576 tokens needs
`--max-context 1048576 --kv-capacity 1048576 --max-concurrency 1`.

The Docker image of NInfer-4090 downloads only the Qwen3.8-27B files. To serve this artifact from
it, mount the file and give `ninfer-serve` as the command:

```bash
docker run --detach --name ninfer-muse --gpus all --publish 8080:8080 \
  --env NINFER_FETCH=0 \
  --volume "$PWD/models/muse_glimmer_1_5_30b.ninfer:/models/muse_glimmer_1_5_30b.ninfer:ro" \
  ghcr.io/tensorninja/ninfer-4090:latest \
  ninfer-serve /models/muse_glimmer_1_5_30b.ninfer --host 0.0.0.0 --port 8080 \
  --max-context 262144 --max-concurrency 8 --kv-capacity auto --spec dflash --draft-tokens 7 \
  --web-dir /opt/ninfer/web
```

See the [NInfer-4090 README](https://github.com/tensorninja/ninfer-4090#muse-glimmer-15-30b) for
more.

## Speed on one RTX 4090

Measured on an RTX 4090 at its 480 W limit with `fq4g32` KV and CUDA Graphs on. Prefill rates come
from Engine timings with prefix reuse and the continuation cache off. The DFlash-2 rows sampled
2,048 tokens per request with thinking on at the default sampling settings.

| Workload | Result |
|---|---:|
| Prefill, 4,096 / 32,768 tokens of code | 7,880 / 6,720 tok/s |
| Prefill, 1,038,436 tokens of source and documentation | 1,199 tok/s |
| Decode, one stream, greedy, no drafter | 60.3 tok/s |
| Decode, one stream, DFlash-2 with 15 draft tokens | 175.6 tok/s |
| Decode, 4 streams together, DFlash-2 with 15 draft tokens | 684.9 tok/s |
| Decode, 8 streams together, no drafter / DFlash-2 with 7 draft tokens | 457.7 / 1,085.6 tok/s |
| Decode at about 1.04M positions, no drafter | 46.7 tok/s |

The DFlash-2 assistant's context is fixed at 2,048 positions, so its cost does not grow with depth.
Method and raw numbers are in
[Performance](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/performance.md#muse_glimmer_1_5_30b).

## Quality

Meta trained this model with its quantization in the loop, so the INT4 weights, the per-token INT8
activations and the 4-bit global KV are the model. The reference is therefore the same quantization
recipe in FP32 arithmetic on the exactly decoded weights. A native arm, BF16 activations around the
same codecs, sets the envelope. The corpus has 35,480 scored positions over prose, code, reasoning,
multilingual and tool-history cases. Each row gives KL(FP32 ‖ candidate), top-1 agreement and the
change in negative log-likelihood of the reference text.

| Row | KLD | Top-1 | ΔNLL |
|---|---:|---:|---:|
| Native envelope | 0.0712 | 90.23% | −0.0012 |
| NInfer, `fq4g32` KV | 0.0733 | 89.99% | +0.0012 |
| NInfer, BF16 KV | 0.0677 | 90.41% | +0.0061 |

The gate is a mean KL of at most 0.080, a p99 KL of at most 0.95, top-1 of at least 89.7% and
|ΔNLL| of at most 0.008. Both KV storages pass. Vision features and text after images and video
pass their own gates against the FP32 reference. The
[model reference](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/maintainer/muse-glimmer-1.5-30b-model.md#10-program-qualification)
has every row.

## Supported use

The artifact supports:

- text generation with the model's reasoning efforts `low` to `xhigh` and its tool-call format;
- image, multi-image and video messages;
- DFlash-2 speculative decoding with one to fifteen draft tokens;
- `fq4g32` and BF16 KV cache;
- LoRA adapters selected per request, such as the decision adapter
  [muse-glimmer-1.5-30b-decision-1](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-decision-1),
  the embedding adapter
  [muse-glimmer-1.5-30b-embedding-1](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-embedding-1)
  and the test adapter
  [muse-glimmer-1.5-30b-caveman-1](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-caveman-1);
- OpenAI- and Anthropic-compatible serving, OpenAI Decisions and Embeddings, and TypeSafe System
  One.

## Limits

- NInfer-4090 runs on one RTX 4090 and one CUDA device, with a startup-fixed capacity of one to
  eight active requests.
- It does not provide large-scale or preemptive continuous batching, priority scheduling,
  multi-GPU execution, CPU or GPU offload, or distributed serving.
- The context is 262,144 tokens by default. One session can reach 1,048,576. The 1M-token
  measurement ran text alone, without the assistant or Vision.
- Thinking cannot be turned off. At the default `xhigh` effort, long answers can spend their whole
  token budget on reasoning.
- KV runs on `fq4g32` or BF16 only. There is no MTP or DSpark for this model.
- NInfer does not execute generated tool calls.

## Provenance

| Field | Value |
|---|---|
| Source repository | `meta-models/Muse-Glimmer-1.5-30B-INT4` |
| Source revision | `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` |
| Assistant repository | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` |
| Assistant revision | `1966a87abdb368b106ae19d1382667ecf6d0b928` |
| Conversion recipe | `muse_glimmer_1_5_30b-exact-v1` |
| Converter repository | `https://github.com/tensorninja/ninfer-4090` |
| Converter revision | `77fdee70` |

The artifact identity, object inventory, and conversion provenance are in
[`artifact-manifest.json`](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer/blob/main/artifact-manifest.json).
The storage contract is in the
[Muse Glimmer 1.5 30B artifact reference](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/maintainer/muse-glimmer-1.5-30b-artifact.md).

## License

This artifact is distributed under the Apache License 2.0, as are Meta's source checkpoint and
assistant. Use of Muse Glimmer is also subject to Meta's
[Muse Glimmer Usage Policy](USAGE_POLICY.md), which this repository carries unchanged from the
source repository.
