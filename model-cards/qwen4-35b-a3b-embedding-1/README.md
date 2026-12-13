---
library_name: ninfer
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
pipeline_tag: feature-extraction
inference: false
tags:
  - ninfer
  - lora
  - qwen4
  - embeddings
  - matryoshka
  - rtx-4090
---

# qwen4-35b-a3b-embedding-1

This adapter turns Qwen4-35B-A3B into a text embedder. A LoRA and a linear head read the output of
the model's final layer and return one vector per item, truncatable to any of six Matryoshka widths
from 64 to 2,048. It runs on the same resident weights as chat and decisions. Across seven MTEB
tasks it averages 0.676 at full width. Qwen3-Embedding-8B, the distillation teacher, scores 0.738,
and [qwen3.8-27b-embedding-2](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2) scores
0.678. It embeds 95.5 items/s on one RTX 4090, 1.8 times as many as qwen3.8-27b-embedding-2.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, Sentence Transformers, and GGUF
loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `qwen4-35b-a3b-embedding-1.lora.ninfer` |
| Size | 24,486,387 bytes |
| SHA-256 | `5977c0f3e00cca65f1b50af94066d687d867a27a7302357280ea806bca399bac` |
| LoRA | Rank 16, alpha 32 on the sparse-attention query with its output gate, key, value, and output, the Gated DeltaNet output, and the shared expert's down projection. The routed experts carry no LoRA. |
| Head | Linear, 2,048 × 2,048 with bias, over the final hyper-connection mixer's output at the `<\|endoftext\|>` token |
| Trained widths | 64, 128, 256, 512, 1,024, and 2,048; `dimensions` accepts any width from 64 to 2,048 |
| Default instruction | `Represent this document for retrieval.` |
| Item limit | 8,192 tokens; longer items are rejected, not truncated |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Qwen4-35B-A3B NInfer artifact](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer). Keep
only Qwen4 adapters in `lora/qwen4-35b-a3b/`. The server rejects adapters for another base model.

```bash
hf download tensorninja2/qwen4-35b-a3b-embedding-1 qwen4-35b-a3b-embedding-1.lora.ninfer \
  --local-dir lora/qwen4-35b-a3b
./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer --kv-dtype rk4v4 \
  --max-context 32768 --max-concurrency 3 --lora-dir lora/qwen4-35b-a3b --lora-slots 2
```

The state plus the longest item must fit `--max-context`.

Pass the pool name to `/v1/embeddings` with the OpenAI Python SDK. `dimensions` picks the width,
and `instruction`, a NInfer extension, replaces the default instruction:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.embeddings.create(
    model="qwen4-35b-a3b-embedding-1",
    input=["A refund request for a duplicate charge.", "Photosynthesis in plants."],
    dimensions=256,
)
print(len(result.data[0].embedding))
```

The server returns unit vectors, so a dot product is the cosine similarity. Embed queries and
documents with the same adapter and width; vectors from different adapters are not comparable. The
[embeddings contract](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#openai-embeddings)
covers input shapes, limits, and errors.

## Evaluation

This adapter was measured on 2026-12-13 on one RTX 4090 through `/v1/embeddings` with `rk4v4` KV.
The other two adapters ran the same way with the same scoring code: qwen3.8-27b-embedding-2 on
2026-12-04 and 2026-12-05, and inkling-2-mini-embedding-1 on 2026-12-06. Each item was embedded
once at full width, then truncated and normalized for each width.

Each cell is Qwen4 embedding-1 / Qwen3.8 embedding-2 / Inkling embedding-1. The full width is
2,048 for Qwen4, 4,096 for Qwen3.8, and 2,304 for Inkling.

| Width | Development MRR@10 | MTEB average | Release panel nDCG@10 |
|---:|---:|---:|---:|
| 64 | 0.888 / 0.900 / 0.865 | 0.625 / 0.626 / 0.577 | 0.990 / 0.991 / 0.987 |
| 256 | 0.932 / 0.935 / 0.916 | 0.664 / 0.662 / 0.630 | 0.997 / 0.995 / 0.995 |
| 1024 | 0.938 / 0.942 / 0.924 | 0.676 / 0.674 / 0.649 | 0.998 / 0.998 / 0.996 |
| Full | 0.939 / 0.941 / 0.924 | 0.676 / 0.678 / 0.654 | 0.998 / 0.997 / 0.996 |

- The development split has 2,808 queries, each ranked against a pool of 14,561 documents. Its
  queries come from the training sources, so it tracks training and is not a benchmark. The
  trainer's own score at the last step was within 0.002 of the served score at every width.
- The MTEB average covers SciFact, NFCorpus, STSBenchmark, STS12, Banking77, Emotion, and
  TwentyNewsgroups. Against qwen3.8-27b-embedding-2 at full width, this adapter is higher on
  NFCorpus (0.409 against 0.395), TwentyNewsgroups (0.536 against 0.517), and SciFact (0.791
  against 0.784). It is lower on Banking77 (0.772 against 0.812) and Emotion (0.584 against
  0.598).
- The release panel has 1,000 synthetic technical queries over passages held out from training,
  scored once. Each query searches about 316 passages, so all models score near the ceiling.

With three clients each sending 64 items per request, the server embedded 95.5 items/s, about
9,600 tokens/s, on the 17,369 development items. qwen3.8-27b-embedding-2 embeds 52.6 items/s on the
same workload.

## Training

Training started from a fresh LoRA and a head initialized from the principal components of pooled
outputs over 4,096 rows. It ran for one epoch over 68,000 records (43,860 retrieval, 8,840
classification, 6,120 clustering, 6,120 NLI, and 3,060 STS): 532 steps of 128 records at a
learning rate of 1e-4, seed 0. The run took 26 hours and peaked at 21.2 GiB on a 24 GB RTX 4090.
The frozen routed experts ran in their served 4-bit and 5-bit formats, and the dense weights were
decoded from the served 8-bit format.

The records mix general retrieval, NLI, QA, STS, classification, and clustering from public sets
with synthetic technical queries over code, technical Q&A, and documentation. The loss is
Qwen3-Embedding's InfoNCE with hard, in-batch, query-query, and document-document negatives, summed
over the six widths, plus KL distillation toward Qwen3-Embedding-8B scores.

## Limits

- Similarity scores rank candidates but are not calibrated confidences. Do not apply a fixed cutoff
  to decide whether a top result answers a query.
- Training and evaluation used text only. `/v1/embeddings` accepts images when Vision is enabled,
  but no evaluation here establishes image retrieval quality.
- The adapter trails its teacher by 0.062 on the MTEB average at full width.
- On Banking77 intent classification it scores 0.040 below qwen3.8-27b-embedding-2. If intent
  classification matters most, measure both adapters on your own labels.
- The evaluation is English only.

## License

The adapter, head and Qwen4-35B-A3B base use Apache-2.0. The training datasets keep their own
licenses; some, such as MS MARCO, permit only non-commercial research use. Check whether these
terms affect your use.
