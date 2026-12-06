---
library_name: ninfer
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: adapter
pipeline_tag: text-classification
inference: false
tags:
  - ninfer
  - lora
  - qwen3.8
  - decision-model
  - calibration
  - typesafe
  - rtx-4090
---

# qwen3.8-27b-decision-2

This adapter reads a state and typed questions on Qwen3.8-27B. Its pointer head returns a
probability for each option without generating text. On the 1,855 hard and devtools development
questions, it answered 11.4 percentage points more accurately than
[qwen3.8-27b-decision-1](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-1). It still gave high-confidence answers on
25.5% of the unknowable records.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, and GGUF loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `qwen3.8-27b-decision-2.lora.ninfer` |
| Size | 89,716,397 bytes |
| SHA-256 | `d4b22d529e5dc6bd0787d21bcb21764a4289049253d897ea676c0feedf575d29` |
| LoRA | Rank 16, alpha 32 on query, output gate, key, value, attention output, Gated DeltaNet output, and MLP down projection |
| Pointer head | 256-dimensional query and key projections over the final-norm hidden state of width 5,120 |
| Temperature | 1.866, with a 90% confidence interval of 1.66 to 2.00 |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Qwen3.8-27B NInfer artifact](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer). Download it into the directory that the
server reads with `--lora-dir`, beside any other Qwen3.8-27B adapters, and start NInfer with BF16 KV:

```bash
hf download tensorninja2/qwen3.8-27b-decision-2 qwen3.8-27b-decision-2.lora.ninfer --local-dir lora
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --kv-dtype bf16 \
  --max-context 32768 --lora-dir lora --lora-slots 2
```

Pass the pool name to OpenAI Decisions with the OpenAI Python SDK 3.26.0 or newer:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.decisions.create(
    model="qwen3.8-27b-decision-2",
    input="I was charged twice this month. Please refund one charge before Friday.",
    questions=[{"type": "predicate", "name": "billing", "instructions": "Is this about billing?"}],
)
print(result.answers[0].probability)
```

[TypeSafe System One](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#system-one-decisions) accepts the same pool name
at `POST /typesafe/v1/systemone` with TypeSafe SDK 0.6 or 0.7.

## Evaluation

On 2026-11-23, kev's decision-2 readout scored
both adapters on an RTX 4090 with BF16 KV. Each adapter used its own temperature, 1.866 for
decision-2 and 1.481 for decision-1. The fit used 648 held-out questions from eight public sources
in the transfer-r3 calibration split and the MMLU-Pro rows in transfer-v9 development.

The last column gives decision-2 minus decision-1 accuracy in percentage points. Brackets show
95% paired bootstrap intervals across 2,000 resamples.

| Development panel | Questions | Accuracy | Brier | NLL | ECE | Accuracy change, pp |
|---|---:|---:|---:|---:|---:|---:|
| decision-v7 | 1,264 | 0.881 | 0.181 | 0.343 | 0.026 | +0.8 [−0.2, +1.9] |
| hard-v1 | 1,083 | 0.862 | 0.184 | 0.342 | 0.027 | +12.5 [+9.7, +15.2] |
| devtools-v1 | 772 | 0.850 | 0.233 | 0.416 | 0.046 | +10.0 [+7.8, +12.3] |
| documents-v1 | 920 | 0.911 | 0.128 | 0.241 | 0.010 | +5.3 [+3.2, +7.4] |
| transfer-v4 short states | 576 | 0.885 | 0.173 | 0.296 | 0.031 | +0.2 [−1.4, +1.7] |
| breadth-v1 | 2,475 | 0.820 | 0.255 | 0.460 | 0.019 | +0.9 [0.0, +1.9] |

The gain on the primary panel, hard-v1 and devtools-v1 combined, was +11.4 pp [+9.6, +13.3].
The adapter ships despite two misses under kev's round-27 rules and the breadth guard:

- Short-state Brier rose by 0.008. The change was not statistically significant, but the upper
  confidence bound of 0.024 exceeded the allowed increase of 0.020.
- On transfer-v9's 110 unknowable records, 25.5% of answers had confidence of at least 0.9.
  The limit was 5%. Decision-1 had the same rate.

### Locked tests

Each decision-2 test split had one read. The decision-1 row comes from its single decision-v7
test read on 2026-09-30.

| Locked split | Adapter | Questions | Accuracy | Brier | NLL | ECE |
|---|---|---:|---:|---:|---:|---:|
| decision-v7 | decision-2 | 1,200 | 0.870 | 0.187 | 0.352 | 0.030 |
| decision-v7 | decision-1 | 1,200 | 0.856 | 0.190 | 0.355 | 0.020 |
| breadth-v1 | decision-2 | 2,489 | 0.815 | 0.265 | 0.474 | 0.028 |

On the same breadth-v1 test questions, accuracy differed from decision-1 by +0.4 pp [−0.6, +1.3].

## Training

Training continued from the decision-1 LoRA weights and pointer head on the NF4 Qwen3.8-27B base.
It trained 42,205,184 parameters for one epoch, 3,318 steps
at a learning rate of 2e-5 with seed 1. The 26,539 training records combined
[kev](https://github.com/jaredpalmer/kev)'s round-18 documents-v1, hard-v1 and devtools-v1
training splits with 10,000 decision-v7 replay records. kev also supplied the round-27 rules.

## Limits

- Use BF16 KV for the reported scores. In the [decision-1 fidelity check](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#system-one-fidelity),
  run with BF16 state activations, BF16 and INT8 KV met kev's per-question tolerance. Rotated
  modes, including `rk4v4`, missed it. With today's INT8 state activations, only BF16 KV is
  qualified.
- High confidence does not establish that the state contains an answer. The adapter missed the
  unknowable-record limit and the short-state Brier limit described above.
- Training used text. OpenAI Decisions accepts images when Vision is enabled, but no evaluation here
  establishes image accuracy or calibration.
- The adapter has no refusal detector. Its outputs and calibration do not reproduce OpenAI's or
  TypeSafe's hosted models.

## License

The adapter, pointer head and Qwen3.8-27B base use Apache-2.0. The training datasets retain
their own licenses. See kev's model cards for the dataset terms.
