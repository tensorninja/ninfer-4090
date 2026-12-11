---
library_name: ninfer
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
pipeline_tag: text-classification
inference: false
tags:
  - ninfer
  - lora
  - qwen4
  - decision-model
  - calibration
  - typesafe
  - rtx-4090
---

# qwen4-35b-a3b-decision-1

This adapter reads a state and typed questions on Qwen4-35B-A3B. Its pointer head returns a
probability for each option without generating text. It is the Qwen4-35B-A3B counterpart of
[qwen3.8-27b-decision-2](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2). It trained
on the same decision-2 mix, but from a cold start rather than from a decision-1 adapter. On the
1,855 hard and devtools development questions, its accuracy differed from qwen3.8-27b-decision-2's
by +0.4 percentage points, with a 95% interval of −1.1 to +1.9. On the 110 unknowable records,
this adapter gave no answer with confidence of 0.9 or more; qwen3.8-27b-decision-2 did on 25.5%
of them.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, and GGUF loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `qwen4-35b-a3b-decision-1.lora.ninfer` |
| Size | 44,533,399 bytes |
| SHA-256 | `1c6062ada499c5dbc62903d3cbee43f19283b5d17733b51f49ffeb191c763084` |
| LoRA | Rank 16, alpha 32 on all 13 Qwen4 sites: attention query, output gate, key, value and output; Gated DeltaNet `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`; shared-expert gate, up and down |
| Pointer head | 256-dimensional query and key projections over the final mixer's output, width 2,048 |
| Temperature | 1.823, with a 90% confidence interval of 1.66 to 2.00 |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Qwen4-35B-A3B NInfer artifact](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer). Keep only
Qwen4-35B-A3B adapters in `lora/qwen4-35b-a3b/`. The server rejects adapters for another base
model.

```bash
hf download tensorninja2/qwen4-35b-a3b-decision-1 qwen4-35b-a3b-decision-1.lora.ninfer \
  --local-dir lora/qwen4-35b-a3b
./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer --kv-dtype bf16 \
  --max-context 32768 --max-concurrency 4 --lora-dir lora/qwen4-35b-a3b --lora-slots 2
```

Pass the pool name to OpenAI Decisions with the OpenAI Python SDK 3.26.0 or newer:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.decisions.create(
    model="qwen4-35b-a3b-decision-1",
    input="I was charged twice this month. Please refund one charge before Friday.",
    questions=[{"type": "predicate", "name": "billing", "instructions": "Is this about billing?"}],
)
print(result.answers[0].probability)
```

[TypeSafe System One](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#system-one-decisions)
accepts the same pool name at `POST /typesafe/v1/systemone` with TypeSafe SDK 0.6 or 0.7.

## Evaluation

On 2026-12-11, kev's decision-2 readout scored this adapter and qwen3.8-27b-decision-2 through the
NInfer server on an RTX 4090 with BF16 KV. Both adapters were scored at the temperature fitted on
the same 648 held-out questions. Those come from eight public sources in the transfer-r3
calibration split and the MMLU-Pro rows in transfer-v9 development, and none of them is in the
training data. On these reads the fit gave 1.823 for both adapters; qwen3.8-27b-decision-2 ships
1.866 from its November reads.

The last column gives this adapter's accuracy minus qwen3.8-27b-decision-2's, in percentage points.
Brackets show 95% paired bootstrap intervals across 2,000 resamples.

| Development panel | Questions | Accuracy | Brier | NLL | ECE | Accuracy change, pp |
|---|---:|---:|---:|---:|---:|---:|
| decision-v7 | 1,264 | 0.872 | 0.199 | 0.380 | 0.041 | −0.9 [−2.1, +0.4] |
| hard-v1 | 1,083 | 0.890 | 0.157 | 0.286 | 0.030 | +2.7 [+0.6, +4.8] |
| devtools-v1 | 772 | 0.823 | 0.263 | 0.443 | 0.027 | −2.7 [−4.9, −0.5] |
| documents-v1 | 920 | 0.913 | 0.131 | 0.249 | 0.021 | 0.0 [−1.6, +1.6] |
| transfer-v4 short states | 576 | 0.879 | 0.169 | 0.291 | 0.033 | −0.9 [−3.3, +1.4] |
| breadth-v1 | 2,475 | 0.806 | 0.268 | 0.476 | 0.018 | −1.4 [−2.6, −0.1] |

On hard-v1 and devtools-v1 combined, the difference was +0.4 pp [−1.1, +1.9]. On kev's
Decision-Index-style breadth index, this adapter scored 48.1 and qwen3.8-27b-decision-2 49.4, a
difference of −1.3 [−4.5, +1.9].

On transfer-v9's 110 unknowable records, the mean top probability was 0.52, against 0.96 on the
answerable controls. No answer reached 0.9.

### Locked tests

Each test split had one read, on 2026-12-11. The qwen3.8-27b-decision-2 rows come from its own
reads on 2026-11-23.

| Locked split | Adapter | Questions | Accuracy | Brier | NLL | ECE |
|---|---|---:|---:|---:|---:|---:|
| decision-v7 | qwen4-35b-a3b-decision-1 | 1,200 | 0.851 | 0.203 | 0.384 | 0.036 |
| decision-v7 | qwen3.8-27b-decision-2 | 1,200 | 0.870 | 0.187 | 0.352 | 0.030 |
| breadth-v1 | qwen4-35b-a3b-decision-1 | 2,489 | 0.804 | 0.278 | 0.487 | 0.018 |
| breadth-v1 | qwen3.8-27b-decision-2 | 2,489 | 0.815 | 0.265 | 0.474 | 0.028 |

## Training

Training started from a zero adapter and a fresh pointer head. The frozen base was the served
artifact's weights, so training saw the routed experts in their stored 4-bit gate/up and 5-bit
down formats. It trained 21,166,080 LoRA and 1,049,088 head parameters for one epoch, 3,318 steps
at a learning rate of 5e-5 with seed 1, in 12.9 hours on one RTX 4090. The 26,539 training records
combined [kev](https://github.com/jaredpalmer/kev)'s round-18 documents-v1, hard-v1 and
devtools-v1 training splits with 10,000 decision-v7 replay records, the mix of
qwen3.8-27b-decision-2. Each state opens with `<|fim_prefix|>` and Qwen4's effort-off system
preamble, as NInfer serves it.

## Limits

- The reported scores use BF16 KV. Rounding the residual stream to BF16 already moves Qwen4's
  expert routing, so served probabilities do not meet kev's per-question tolerance against the
  trainer or an FP32 reference on any KV codec. The NInfer serving documentation, section
  "Qwen4-35B-A3B fidelity", has the measurements.
- High confidence does not establish that the state contains an answer.
- Training used text. OpenAI Decisions accepts images when Vision is enabled, but no evaluation here
  establishes image accuracy or calibration.
- The adapter has no refusal detector. Its outputs and calibration do not reproduce OpenAI's or
  TypeSafe's hosted models.

## License

The adapter, pointer head and Qwen4-35B-A3B base use Apache-2.0. The training datasets retain
their own licenses. See kev's model cards for the dataset terms.
