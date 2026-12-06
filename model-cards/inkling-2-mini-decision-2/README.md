---
library_name: ninfer
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
pipeline_tag: text-classification
inference: false
tags:
  - ninfer
  - lora
  - inkling2
  - decision-model
  - calibration
  - typesafe
  - rtx-4090
---

# inkling-2-mini-decision-2

This adapter uses Inkling 2 Mini to answer typed questions about a state. Its pointer head
returns a probability for each option without generating text. On the 1,855 hard and devtools
development questions, accuracy rose by 14.1 percentage points over
[inkling-2-mini-decision-1](https://huggingface.co/tensorninja2/inkling-2-mini-decision-1). On short states, the adapter made more
high-confidence errors than its parent.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, and GGUF loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `inkling-2-mini-decision-2.lora.ninfer` |
| Size | 23,764,668 bytes |
| SHA-256 | `4c76b6b1d14d2c830e277f7bd438484ad1eb0555a91797cadf648c1d65aaf1a5` |
| LoRA | Rank 16, alpha 32 on query, relative-position query, output gate, attention sink, key, value, and attention output |
| Pointer head | 256-dimensional query and key projections over the final-norm hidden state of width 2,304 |
| Temperature | 1.701, with a 90% confidence interval of 1.55 to 1.87 |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Inkling 2 Mini NInfer artifact](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer). Keep only Inkling adapters in
`lora/inkling-2-mini/`. The server rejects adapters for another base model.

```bash
hf download tensorninja2/inkling-2-mini-decision-2 inkling-2-mini-decision-2.lora.ninfer \
  --local-dir lora/inkling-2-mini
./build-sm89/apps/ninfer-serve models/inkling2_mini.ninfer --kv-dtype bf16 \
  --max-context 32768 --lora-dir lora/inkling-2-mini --lora-slots 2
```

Pass the pool name to OpenAI Decisions with the OpenAI Python SDK 3.26.0 or newer:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.decisions.create(
    model="inkling-2-mini-decision-2",
    input="I was charged twice this month. Please refund one charge before Friday.",
    questions=[{"type": "predicate", "name": "billing", "instructions": "Is this about billing?"}],
)
print(result.answers[0].probability)
```

[TypeSafe System One](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#system-one-decisions) accepts the same pool name
at `POST /typesafe/v1/systemone` with TypeSafe SDK 0.6 or 0.7.

## Evaluation

On 2026-11-23, kev's decision-2 readout scored
both adapters on an RTX 4090 with BF16 KV. Each adapter used its own temperature, 1.701 for
decision-2 and 1.481 for decision-1. The fit used 648 held-out questions from eight public sources
in the transfer-r3 calibration split and the MMLU-Pro rows in transfer-v9 development.

The last two columns compare accuracy on the same questions, in percentage points. Brackets
show 95% paired bootstrap intervals across 2,000 resamples. The Qwen comparison uses
[qwen3.8-27b-decision-2](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2) at its fitted temperature of 1.866.

| Development panel | Questions | Accuracy | Brier | NLL | ECE | Inkling gain over parent, pp | Inkling minus Qwen, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| decision-v7 | 1,264 | 0.854 | 0.208 | 0.388 | 0.019 | +0.3 [−1.0, +1.6] | −2.6 [−4.0, −1.3] |
| hard-v1 | 1,083 | 0.803 | 0.273 | 0.495 | 0.052 | +15.3 [+12.4, +18.3] | −5.9 |
| devtools-v1 | 772 | 0.768 | 0.307 | 0.511 | 0.036 | +12.4 [+9.6, +15.2] | −8.2 |
| documents-v1 | 920 | 0.891 | 0.145 | 0.266 | 0.020 | +6.4 [+4.1, +8.7] | −2.0 [−3.9, −0.1] |
| transfer-v4 short states | 576 | 0.865 | 0.203 | 0.338 | 0.029 | +1.7 [−0.5, +4.2] | −2.1 [−4.0, 0.0] |
| breadth-v1 | 2,475 | 0.779 | 0.306 | 0.553 | 0.019 | +0.4 [−0.8, +1.7] | −4.2 [−5.5, −2.8] |

The gain over the parent on the primary panel, hard-v1 and devtools-v1 combined, was +14.1 pp
[+12.1, +16.3]. Hard-v1 ECE fell from 0.063 to 0.052. On transfer-v9's 110 unknowable records,
the share of answers with confidence of at least 0.9 fell from 7.3% to zero, below the 5% limit.

The adapter ships despite one miss under kev's round-27 rules and the breadth guard. On short
states, 3.1% of answers were wrong with confidence of at least 0.9, up from 1.9% for decision-1.
The change was +1.2 pp [−0.7, +3.0]. Its upper bound exceeded the allowed increase of +1 pp.

Decision-2 has the same inference cost as decision-1 on each base. With the decision-1 adapters,
six questions on a cached 8K-token state took 70 ms on Inkling and 101 ms on Qwen. One question
on a cold 8K-token state took 2.09 s on Inkling and 3.78 s on Qwen. Since Qwen state chunks moved
to INT8 activations (2026-12-06), the cold Qwen figure is 1.41 s.

### Locked tests

Each decision-2 test split had one read, on 2026-11-23, after the adapter was frozen. The
decision-1 decision-v7 row comes from its single test read on 2026-11-22.

| Locked split | Adapter | Questions | Accuracy | Brier | NLL | ECE |
|---|---|---:|---:|---:|---:|---:|
| decision-v7 | decision-2 | 1,200 | 0.843 | 0.211 | 0.387 | 0.021 |
| decision-v7 | decision-1 | 1,200 | 0.837 | | | 0.013 |
| breadth-v1 | decision-2 | 2,489 | 0.763 | 0.316 | 0.556 | 0.025 |

On the same breadth-v1 test questions, accuracy fell by 1.3 pp [−2.5, −0.3] from decision-1.
The development panel had shown +0.4 pp [−0.8, +1.7]. The test drop exceeds the breadth guard's
1-point limit, so treat decision-2 as no better than decision-1 on general-knowledge breadth.

## Training

Training continued from the decision-1 attention LoRA weights and pointer head. The 26,539
training records combined [kev](https://github.com/jaredpalmer/kev)'s round-18 documents-v1,
hard-v1 and devtools-v1 training splits with 10,000 decision-v7 replay records. kev also
supplied the round-27 rules.

Training kept the base experts frozen and used native A4/A8
fake quantization. It used the long-pass memory route above 1,024 tokens. One epoch took 3,318
steps at a learning rate of 2e-5 with seed 1. The run took about 8.5 hours and peaked at
20.64 GiB on a 24 GB RTX 4090.

## Limits

- Use the panel scores to judge calibration. In the [decision-1 fidelity check](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#inkling-2-mini-fidelity),
  equivalent evaluations of one question could differ by up to 0.5 in probability. Inkling uses
  4-bit expert activations in 20 layers across 48 layer visits. Do not assume per-question
  agreement with the trainer within kev's 0.03 tolerance.
- Short-state high-confidence errors exceeded the allowed increase over decision-1.
- Breadth-v1 test accuracy fell by 1.3 pp from decision-1.
- Training used text. OpenAI Decisions accepts images when Vision is enabled, but no evaluation here
  establishes image accuracy or calibration.
- A state holds at most 65,536 tokens. The state and one question together must fit in 73,728.
- The adapter has no refusal detector. Its outputs and calibration do not reproduce OpenAI's or
  TypeSafe's hosted models.

## License

The adapter, pointer head and Inkling 2 Mini base use Apache-2.0. The training datasets retain
their own licenses. See kev's model cards for the dataset terms.
