---
library_name: ninfer
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: adapter
pipeline_tag: feature-extraction
inference: false
tags:
  - ninfer
  - lora
  - qwen3.8
  - embeddings
  - matryoshka
  - rtx-4090
---

# qwen3.8-27b-embedding-2

This adapter turns Qwen3.8-27B into a text embedder. A LoRA and a linear head read the model's
final hidden state and return one vector per item, truncatable to any of seven Matryoshka widths
from 64 to 4,096. It runs on the same resident weights as chat and decisions. Against
qwen3.8-27b-embedding-1, the unpublished retrieval-only predecessor, the average over seven MTEB
tasks rose from 0.661 to 0.678 at full width. Qwen3-Embedding-8B, the distillation teacher, scores
0.738.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, Sentence Transformers, and GGUF
loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `qwen3.8-27b-embedding-2.lora.ninfer` |
| Size | 126,423,551 bytes |
| SHA-256 | `d13f5d88323add4ac0691779106b443b503579051303f270dc55ec7f7787bcfd` |
| LoRA | Rank 16, alpha 32 on query, output gate, key, value, attention output, Gated DeltaNet output, and MLP down projection |
| Head | Linear, 4,096 × 5,120 with bias, over the final-norm hidden state at `<\|endoftext\|>` |
| Trained widths | 64, 128, 256, 512, 1,024, 2,048, and 4,096; `dimensions` accepts any width from 64 to 4,096 |
| Default instruction | `Represent this document for retrieval.` |
| Item limit | 8,192 tokens; longer items are rejected, not truncated |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Qwen3.8-27B NInfer artifact](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer). Download it
into the directory that the server reads with `--lora-dir`, beside any other Qwen3.8-27B adapters:

```bash
hf download tensorninja2/qwen3.8-27b-embedding-2 qwen3.8-27b-embedding-2.lora.ninfer \
  --local-dir lora
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --kv-dtype rk4v4 \
  --max-context 32768 --max-concurrency 3 --lora-dir lora --lora-slots 2
```

The state plus the longest item must fit `--max-context`, which defaults to 8,192 tokens.

Pass the pool name to `/v1/embeddings` with the OpenAI Python SDK. `dimensions` picks the width,
and `instruction`, a NInfer extension, replaces the default instruction:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.embeddings.create(
    model="qwen3.8-27b-embedding-2",
    input=["A refund request for a duplicate charge.", "Photosynthesis in plants."],
    dimensions=256,
    extra_body={"instruction": "Represent the customer message for retrieval."},
)
print(len(result.data[0].embedding))
```

The server returns unit vectors, so a dot product is the cosine similarity. Embed queries and
documents with the same adapter and width; vectors from different adapters are not comparable. The
[embeddings contract](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#openai-embeddings)
covers input shapes, limits, and errors.

## Evaluation

Both adapters ran on one RTX 4090 through `/v1/embeddings` with `rk4v4` KV. Embedding-2 was
measured on 2026-12-04 and 2026-12-05, together with a rerun of embedding-1's development retrieval.
The other embedding-1 scores and the teacher's are from 2026-11-30; the teacher ran locally in BF16
through the same scoring code. Each item was embedded once at full width, then truncated and
normalized for each width. The development, MTEB, and release-panel scores used BF16 activations;
served embedding passes now use INT8 activations, which moved development MRR@10 by at most 0.002.

### Seven MTEB tasks

Each cell is embedding-2 / embedding-1 / Qwen3-Embedding-8B. Retrieval reports nDCG@10, STS reports
Spearman correlation, classification reports 8-shot accuracy, and clustering reports V-measure.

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

Emotion gains 0.17 to 0.19 over embedding-1. Banking77 drops by up to 0.032 and
TwentyNewsgroups by up to 0.038. At width 64 the average is 0.626, against 0.585 for embedding-1.

### Development retrieval

The development split has 2,808 queries, each ranked against a pool of 14,561 documents that holds
every positive and every mined hard negative. Its queries come from the training sources, so it
tracks training and is not a benchmark.

| Width | MRR@10 | Recall@1 | Recall@10 | embedding-1 MRR@10 |
|---:|---:|---:|---:|---:|
| 64 | 0.900 | 0.863 | 0.964 | 0.902 |
| 256 | 0.935 | 0.910 | 0.977 | 0.929 |
| 1024 | 0.942 | 0.916 | 0.983 | 0.930 |
| 4096 | 0.941 | 0.915 | 0.983 | 0.930 |

### Held-out technical queries

The release panel has 1,000 synthetic technical queries over passages held out from training,
scored once. Each query searches about 316 passages, so all models score near the ceiling.

| Width | 64 | 128 | 256 | 1024 | 4096 |
|---|---:|---:|---:|---:|---:|
| embedding-2 nDCG@10 | 0.991 | 0.995 | 0.995 | 0.998 | 0.997 |
| embedding-1 nDCG@10 | 0.995 | 0.998 | 0.997 | 0.998 | 0.998 |
| Qwen3-Embedding-8B nDCG@10 | 0.972 | 0.981 | 0.992 | 0.997 | 0.997 |

### Throughput

With three clients each sending 64 items per request, the server embedded 52.6 items/s, about
5,300 tokens/s, on the 17,369 development items, with INT8 activations. BF16 activations ran at
22.0 items/s.

## Training

Training started from a fresh LoRA and a head initialized from the principal components of pooled
hidden states. It ran for one epoch over 68,000 records: 532 steps of 128 records at a learning rate
of 1e-4, seed 0. The run took 30 hours and peaked at 19.4 GiB on a 24 GB RTX 4090. The frozen base
was the groupwise-int weights that NInfer serves.

The mix was:

- 50.9% general retrieval, NLI, and QA;
- 13.6% technical retrieval over code, technical Q&A, and documentation;
- 13% classification;
- 9% clustering;
- 9% NLI with contradictions as hard negatives;
- 4.5% graded sentence similarity.

Classification, clustering, NLI, and similarity records each carry an instruction that names their
task. The loss is Qwen3-Embedding's InfoNCE with hard, in-batch, query-query, and
document-document negatives, summed over the seven widths, plus KL distillation toward
Qwen3-Embedding-8B scores.

## Limits

- Similarity scores rank candidates but are not calibrated confidences. On a search workload over
  code, API documentation, issues, and Q&A, the top result answered 36% to 41% of queries.
  Top-score and top-gap cutoffs fitted for 90% precision trusted at most 3.1% of queries, almost
  all of them Q&A, and fell below 90% on new queries. Do not apply a fixed cutoff to decide whether
  a top result answers a query.
- Training and evaluation used text only. `/v1/embeddings` accepts images when Vision is enabled,
  but no evaluation here establishes image retrieval quality.
- The adapter trails its teacher on every MTEB task above, by about 0.06 on average at full width.
- The evaluation is English only.
- The scores apply to the groupwise-int Qwen3.8-27B NInfer artifact. Another quantization of the
  base changes the hidden states the head reads.

## License

The adapter, head and Qwen3.8-27B base use Apache-2.0. The training datasets keep their own
licenses; some, such as MS MARCO, permit only non-commercial research use. Check whether these
terms affect your use.
