---
library_name: ninfer
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: adapter
pipeline_tag: feature-extraction
inference: false
tags:
  - ninfer
  - lora
  - muse-glimmer
  - embeddings
  - matryoshka
  - rtx-4090
---

# muse-glimmer-1.5-30b-embedding-1

This adapter turns Muse Glimmer 1.5 30B into a text embedder. A LoRA and a linear head read the
final norm's output and return one vector per item, truncatable to any of seven Matryoshka widths
from 64 to 4,096. It runs on the same resident weights as chat and decisions. Its average over
seven MTEB tasks is 0.668.
[qwen3.8-27b-embedding-2](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2) averages
0.678 on the same tasks, and Qwen3-Embedding-8B, the distillation teacher, averages 0.738. On the
development retrieval split, whose queries come from the training sources, it scores 0.950 MRR@10
at full width, the highest of the four NInfer embedding adapters compared below.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, Sentence Transformers, and GGUF
loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `muse-glimmer-1.5-30b-embedding-1.lora.ninfer` |
| Size | 264,253,976 bytes |
| SHA-256 | `610c3a42d7dcfcb780b679b7087b28fff1f4cbef9b3d951fdc73b0882dd67338` |
| LoRA | Rank 16, alpha 32 on all eight Muse sites in each of the 52 layers: attention query, key, value, output gate and output; MLP gate, up and down |
| Head | Linear, 4,096 × 6,656 with bias, over the final norm's output at the `<\|end_of_text\|>` token |
| Trained widths | 64, 128, 256, 512, 1,024, 2,048, and 4,096; `dimensions` accepts any width from 64 to 4,096 |
| Default instruction | `Represent this document for retrieval.` |
| Item limit | 8,192 tokens; longer items are rejected, not truncated |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Muse Glimmer 1.5 30B NInfer artifact](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer).
Keep only Muse Glimmer 1.5 30B adapters in `lora/muse-glimmer-1.5-30b/`. The server rejects
adapters for another base model.

```bash
hf download tensorninja2/muse-glimmer-1.5-30b-embedding-1 \
  muse-glimmer-1.5-30b-embedding-1.lora.ninfer --local-dir lora/muse-glimmer-1.5-30b
./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer \
  --max-context 32768 --max-concurrency 4 --lora-dir lora/muse-glimmer-1.5-30b --lora-slots 2
```

The state plus the longest item must fit `--max-context`.

Pass the pool name to `/v1/embeddings` with the OpenAI Python SDK. `dimensions` picks the width,
and `instruction`, a NInfer extension, replaces the default instruction:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.embeddings.create(
    model="muse-glimmer-1.5-30b-embedding-1",
    input=["A refund request for a duplicate charge.", "Photosynthesis in plants."],
    dimensions=256,
)
print(len(result.data[0].embedding))
```

The SDK has no `instruction` argument, so pass it through `extra_body`. For search, embed documents
with the default instruction and queries with one that names the task, as the SciFact and NFCorpus
runs below did. For sentence similarity, classification and clustering, give every item the same
task instruction, as those runs did. This embeds a search query:

```python
query = client.embeddings.create(
    model="muse-glimmer-1.5-30b-embedding-1",
    input="Why was my card charged twice?",
    dimensions=256,
    extra_body={
        "instruction": "Given a question, retrieve relevant documents that best answer the question"
    },
)
```

The server returns unit vectors, so a dot product is the cosine similarity. Embed queries and
documents with the same adapter and width; vectors from different adapters are not comparable. The
[embeddings contract](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#openai-embeddings)
covers input shapes, limits, and errors.

## Evaluation

This adapter was measured on 2026-12-25 on one RTX 4090 through `/v1/embeddings` with `fq4g32` KV.
The other three were measured between 2026-12-04 and 2026-12-13 with `rk4v4` KV and the same
scoring code. The scores of qwen3.8-27b-embedding-2 predate its INT8 activation route, which moved
its development MRR@10 by at most 0.002. Its throughput below uses that route. Each item was
embedded once at full width, then truncated and normalized for each width.

Each cell is Muse embedding-1 / Qwen4 embedding-1 / Qwen3.8 embedding-2 / Inkling embedding-1. The
full width is 4,096 for Muse and Qwen3.8, 2,048 for Qwen4, and 2,304 for Inkling.

| Width | Development MRR@10 | MTEB average | Release panel nDCG@10 |
|---:|---:|---:|---:|
| 64 | 0.909 / 0.888 / 0.900 / 0.865 | 0.611 / 0.625 / 0.626 / 0.577 | 0.993 / 0.990 / 0.991 / 0.987 |
| 256 | 0.939 / 0.932 / 0.935 / 0.916 | 0.654 / 0.664 / 0.662 / 0.630 | 0.997 / 0.997 / 0.995 / 0.995 |
| 1024 | 0.947 / 0.938 / 0.942 / 0.924 | 0.668 / 0.676 / 0.674 / 0.649 | 0.998 / 0.998 / 0.998 / 0.996 |
| Full | 0.950 / 0.939 / 0.941 / 0.924 | 0.668 / 0.676 / 0.678 / 0.654 | 0.998 / 0.998 / 0.997 / 0.996 |

| MTEB task, full width | Muse | Qwen4 | Qwen3.8 | Inkling |
|---|---:|---:|---:|---:|
| SciFact | 0.800 | 0.791 | 0.784 | 0.746 |
| NFCorpus | 0.416 | 0.409 | 0.395 | 0.387 |
| STSBenchmark | 0.847 | 0.870 | 0.867 | 0.860 |
| STS12 | 0.767 | 0.769 | 0.772 | 0.744 |
| Banking77 | 0.795 | 0.772 | 0.812 | 0.828 |
| Emotion | 0.569 | 0.584 | 0.598 | 0.464 |
| TwentyNewsgroups | 0.486 | 0.536 | 0.517 | 0.548 |

- The development split has 2,808 queries, each ranked against a pool of 14,561 documents. Its
  queries come from the training sources, so it tracks training and is not a benchmark. The
  trainer's own score at the last step was 0.9495 at full width, against 0.9499 served.
- This adapter has the highest score on the two MTEB retrieval tasks, SciFact and NFCorpus. It has
  the lowest on STSBenchmark and TwentyNewsgroups.
- The release panel has 1,000 synthetic technical queries over passages held out from training. This
  adapter was scored on it once. Each query searches about 316 passages, so all models score near
  the ceiling.

With three clients each sending 64 items per request, the server embedded 72.0 items/s, about
7,000 tokens/s, on the 17,369 development items. qwen4-35b-a3b-embedding-1 embeds 95.5 items/s and
qwen3.8-27b-embedding-2 embeds 52.6 items/s on the same workload.

## Training

Training started from a fresh LoRA and a head initialized from the principal components of pooled
outputs over 4,096 rows. It ran for one epoch over 68,000 records (43,860 retrieval, 8,840
classification, 6,120 clustering, 6,120 NLI, and 3,060 STS): 532 steps of 128 records at a learning
rate of 1e-4, seed 0. The optimizer steps took 50.7 hours on a 24 GB RTX 4090 and peaked at 20.7
GiB. From step 9 on, the same process also served chat, and training paused for its requests. The
frozen weights ran in their served 4-bit format with the per-token 8-bit activations.

The records mix general retrieval, NLI, QA, STS, classification, and clustering from public sets
with synthetic technical queries over code, technical Q&A, and documentation. The loss is
Qwen3-Embedding's InfoNCE with hard, in-batch, query-query, and document-document negatives, summed
over the seven widths, plus KL distillation toward Qwen3-Embedding-8B scores.

## Limits

- Similarity scores rank candidates but are not calibrated confidences. Do not apply a fixed cutoff
  to decide whether a top result answers a query.
- Training and evaluation used text only. `/v1/embeddings` accepts images when Vision is enabled,
  but no evaluation here establishes image retrieval quality.
- The adapter trails its teacher by 0.070 on the MTEB average at full width.
- For clustering, sentence similarity or emotion classification, measure one of the Qwen adapters
  on your own data first. Both score higher on TwentyNewsgroups, STSBenchmark, STS12 and Emotion.
- The evaluation is English only.

## License

The adapter, head and Muse Glimmer 1.5 30B base use Apache-2.0. Use of Muse Glimmer is also subject
to Meta's
[Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
The training datasets keep their own licenses; some, such as MS MARCO, permit only non-commercial
research use. Check whether these terms affect your use.
