---
library_name: ninfer
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
pipeline_tag: feature-extraction
inference: false
tags:
  - ninfer
  - lora
  - inkling2
  - embeddings
  - matryoshka
  - rtx-4090
---

# inkling-2-mini-embedding-1

This adapter turns Inkling 2 Mini into a text embedder. A LoRA and a linear head read the model's
final hidden state and return one vector per item, truncatable to any of seven Matryoshka widths
from 64 to 2,304. It runs on the same resident weights as chat and decisions. Across seven MTEB
tasks it averages 0.654 at full width. Qwen3-Embedding-8B, the distillation teacher, scores 0.738,
and [qwen3.8-27b-embedding-2](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2) scores
0.678.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, Sentence Transformers, and GGUF
loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `inkling-2-mini-embedding-1.lora.ninfer` |
| Size | 32,025,570 bytes |
| SHA-256 | `cac2f101900b3a5b4f47ea939a5c485c440c6997cc14e6dc724683ae42e9ccc1` |
| LoRA | Rank 16, alpha 32 on query, relative-position query, output gate, attention sink, key, value, and attention output. The experts carry no LoRA. |
| Head | Linear, 2,304 × 2,304 with bias, over the final-norm hidden state at the end-of-sequence token |
| Trained widths | 64, 128, 256, 512, 1,024, 2,048, and 2,304; `dimensions` accepts any width from 64 to 2,304 |
| Default instruction | `Represent this document for retrieval.` |
| Item limit | 8,192 tokens; longer items are rejected, not truncated |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Inkling 2 Mini NInfer artifact](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer). Keep
only Inkling adapters in `lora/inkling-2-mini/`. The server rejects adapters for another base
model.

```bash
hf download tensorninja2/inkling-2-mini-embedding-1 inkling-2-mini-embedding-1.lora.ninfer \
  --local-dir lora/inkling-2-mini
./build-sm89/apps/ninfer-serve models/inkling2_mini.ninfer --kv-dtype rk4v4 \
  --max-context 32768 --max-concurrency 3 --lora-dir lora/inkling-2-mini --lora-slots 2
```

The state plus the longest item must fit `--max-context`, which defaults to 8,192 tokens.

Pass the pool name to `/v1/embeddings` with the OpenAI Python SDK. `dimensions` picks the width,
and `instruction`, a NInfer extension, replaces the default instruction:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.embeddings.create(
    model="inkling-2-mini-embedding-1",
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

This adapter was measured on 2026-12-06 on one RTX 4090 through `/v1/embeddings` with `rk4v4` KV.
The Qwen adapters ran the same way with the same scoring code: Qwen embedding-1 on 2026-11-30 and
Qwen embedding-2 on 2026-12-04 and 2026-12-05. Each item was embedded once at full width, then
truncated and normalized for each width.

Each cell is Inkling embedding-1 / Qwen embedding-1 / Qwen embedding-2. Qwen embedding-1 is an
unpublished retrieval-only adapter trained on the same records as this one. The full width is
2,304 for Inkling and 4,096 for Qwen.

| Width | Development MRR@10 | MTEB average | Release panel nDCG@10 |
|---:|---:|---:|---:|
| 64 | 0.865 / 0.903 / 0.900 | 0.577 / 0.585 / 0.626 | 0.987 / 0.995 / 0.991 |
| 256 | 0.916 / 0.929 / 0.935 | 0.630 / 0.637 / 0.662 | 0.995 / 0.997 / 0.995 |
| 1024 | 0.924 / 0.930 / 0.942 | 0.649 / 0.658 / 0.674 | 0.996 / 0.998 / 0.998 |
| Full | 0.924 / 0.930 / 0.941 | 0.654 / 0.661 / 0.678 | 0.996 / 0.998 / 0.997 |

- The development split has 2,808 queries, each ranked against a pool of 14,561 documents. Its
  queries come from the training sources, so it tracks training and is not a benchmark. On its
  synthetic technical queries Inkling scores 0.960 at full width, against 0.944 for Qwen
  embedding-1 and 0.999 for Qwen embedding-2.
- The MTEB average covers SciFact, NFCorpus, STSBenchmark, STS12, Banking77, Emotion, and
  TwentyNewsgroups. Inkling leads Qwen embedding-1 on Emotion (0.464 against 0.431) and matches it
  on STSBenchmark. SciFact is 0.025 lower and STS12 0.028 lower.
- The release panel has 1,000 synthetic technical queries over passages held out from training,
  scored once. Each query searches about 316 passages, so all models score near the ceiling.

With three clients each sending 64 items per request, the server embedded 52.0 items/s, about
5,500 tokens/s, on the 17,369 development items.

## Training

Training started from a fresh LoRA and a head initialized from the principal components of pooled
hidden states. It ran for one epoch over 50,000 retrieval records: 391 steps of 128 records at a
learning rate of 1e-4, seed 0. The run took 17.2 hours and peaked at 17.5 GiB on a 24 GB RTX 4090.
The frozen experts ran in their served NVFP4 and MXFP8 formats, with straight-through activation
gradients.

The records mix general retrieval, NLI, and QA from public sets with synthetic technical queries
over code, technical Q&A, and documentation. The loss is Qwen3-Embedding's InfoNCE with hard,
in-batch, query-query, and document-document negatives, summed over the seven widths, plus KL
distillation toward Qwen3-Embedding-8B scores.

## Limits

- Similarity scores rank candidates but are not calibrated confidences. On a search workload over
  code, API documentation, issues, and Q&A, the top result answered 34% to 39% of queries.
  Top-score and top-gap cutoffs fitted for 90% precision trusted at most 1.4% of queries and fell
  below 90% on new queries. Do not apply a fixed cutoff to decide whether a top result answers a
  query.
- Training and evaluation used text only. `/v1/embeddings` accepts images when Vision is enabled,
  but no evaluation here establishes image retrieval quality.
- The adapter trails its teacher by 0.084 on the MTEB average at full width.
- At width 64, development MRR@10 is 0.035 below qwen3.8-27b-embedding-2. If you can choose the
  base model, prefer qwen3.8-27b-embedding-2: its development MRR@10 and MTEB average are higher
  at every width shown.
- The evaluation is English only.

## License

The adapter, head and Inkling 2 Mini base use Apache-2.0. The training datasets keep their own
licenses; some, such as MS MARCO, permit only non-commercial research use. Check whether these
terms affect your use.
