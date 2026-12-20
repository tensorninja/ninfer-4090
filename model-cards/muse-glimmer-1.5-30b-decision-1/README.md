---
library_name: ninfer
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: adapter
pipeline_tag: text-classification
inference: false
tags:
  - ninfer
  - lora
  - muse-glimmer
  - decision-model
  - calibration
  - typesafe
  - rtx-4090
---

# muse-glimmer-1.5-30b-decision-1

This adapter reads a state and typed questions on Muse Glimmer 1.5 30B. Its pointer head returns a
probability for each option without generating text. It is the Muse Glimmer 1.5 30B counterpart of
[qwen4-35b-a3b-decision-1](https://huggingface.co/tensorninja2/qwen4-35b-a3b-decision-1) and
[qwen3.8-27b-decision-2](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2), and it trained
on the same decision-2 mix from a cold start. On the 1,083 hard development questions, its accuracy
was 3.3 percentage points above qwen4-35b-a3b-decision-1's, with a 95% interval of +1.5 to +5.2,
and 6.0 points above qwen3.8-27b-decision-2's, with an interval of +4.0 to +7.9. On the 772
devtools questions it ties qwen4-35b-a3b-decision-1 (+0.3, interval −1.8 to +2.2) and trails
qwen3.8-27b-decision-2 by 2.5 points (interval −4.9 to −0.1). It also trails both on the
short-state panel. On the 110 unknowable records, it gave 2 answers with confidence of 0.9 or
more.

## File

NInfer reads the `.ninfer` file directly. PEFT, Transformers, and GGUF loaders cannot use it.

| Field | Value |
|---|---|
| Filename | `muse-glimmer-1.5-30b-decision-1.lora.ninfer` |
| Size | 216,536,823 bytes |
| SHA-256 | `e0365e6939f95d86baacca2e049cee0e961afa9da3abf01c9308d44eecb14d6e` |
| LoRA | Rank 16, alpha 32 on all eight Muse sites in each of the 52 layers: attention query, key, value, output gate and output; MLP gate, up and down |
| Pointer head | 256-dimensional query and key projections over the final norm's output, width 6,656 |
| Temperature | 1.866, with a 90% confidence interval of 1.70 to 2.05 |

## Use it

The adapter needs [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and the
[Muse Glimmer 1.5 30B NInfer artifact](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer).
Keep only Muse Glimmer 1.5 30B adapters in `lora/muse-glimmer-1.5-30b/`. The server rejects
adapters for another base model.

```bash
hf download tensorninja2/muse-glimmer-1.5-30b-decision-1 \
  muse-glimmer-1.5-30b-decision-1.lora.ninfer --local-dir lora/muse-glimmer-1.5-30b
./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer \
  --max-context 32768 --max-concurrency 4 --lora-dir lora/muse-glimmer-1.5-30b --lora-slots 2
```

Pass the pool name to OpenAI Decisions with the OpenAI Python SDK 3.26.0 or newer:

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.decisions.create(
    model="muse-glimmer-1.5-30b-decision-1",
    input="I was charged twice this month. Please refund one charge before Friday.",
    questions=[{"type": "predicate", "name": "billing", "instructions": "Is this about billing?"}],
)
print(result.answers[0].probability)
```

[TypeSafe System One](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/serving.md#system-one-decisions)
accepts the same pool name at `POST /typesafe/v1/systemone` with TypeSafe SDK 0.6 or 0.7.

Decisions run as prefill alone, without CUDA Graphs or DFlash-2, so a server started with
`--spec dflash` serves them beside chat.

## Evaluation

On 2026-12-20, kev's decision-2 readout scored this adapter through the NInfer server on an RTX 4090
with the default `fq4g32` KV. The temperature was fitted on 648 held-out questions. Those come from
eight public sources in the transfer-r3 calibration split and the MMLU-Pro rows in transfer-v9
development, and none of them is in the training data. The comparison uses the reads of
qwen4-35b-a3b-decision-1 and qwen3.8-27b-decision-2, both served with BF16 KV, each at its own
fitted temperature.

The last two columns give this adapter's accuracy minus the other adapter's, in percentage points.
Brackets show 95% paired bootstrap intervals over 2,000 source-stratified resamples.

| Development panel | Questions | Accuracy | Brier | NLL | ECE | Change against Qwen4, pp | Change against Qwen3.8-27B, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| hard-v1 and devtools-v1 | 1,855 | 0.883 | 0.166 | 0.296 | 0.024 | +2.0 [+0.6, +3.5] | +2.5 [+0.9, +4.0] |
| hard-v1 | 1,083 | 0.923 | 0.114 | 0.212 | 0.017 | +3.3 [+1.5, +5.2] | +6.0 [+4.0, +7.9] |
| devtools-v1 | 772 | 0.825 | 0.241 | 0.413 | 0.037 | +0.3 [−1.8, +2.2] | −2.5 [−4.9, −0.1] |
| documents-v1 | 920 | 0.930 | 0.112 | 0.231 | 0.024 | +1.7 [+0.2, +3.3] | +1.7 [+0.0, +3.5] |
| decision-v7 | 1,264 | 0.879 | 0.187 | 0.359 | 0.033 | +0.7 [−0.6, +2.1] | −0.2 [−1.4, +1.1] |
| transfer-v4 short states | 576 | 0.858 | 0.205 | 0.348 | 0.038 | −2.1 [−5.0, +0.7] | −3.0 [−5.4, −0.5] |
| breadth-v1 | 2,475 | 0.815 | 0.255 | 0.460 | 0.016 | +0.9 [−0.4, +2.3] | −0.4 [−1.5, +0.7] |

On the short-state panel this adapter fails all three of kev's guards against either Qwen adapter:
accuracy, Brier score and confident errors. On kev's Decision-Index-style breadth index, it scored
49.6, against 48.1 for qwen4-35b-a3b-decision-1 and 49.4 for qwen3.8-27b-decision-2.

On transfer-v9's 110 unknowable records, 2 answers reached a confidence of 0.9.
qwen4-35b-a3b-decision-1 gave none and qwen3.8-27b-decision-2 gave 25.5% of them.

The locked test splits were not read for this adapter.

### Served against the trainer

On decision-v7's 1,468 development questions, served with `fq4g32` KV at the trainer's own
temperature of 1.447, the median change per option probability against the trainer's rows is
0.0001, the 95th percentile 0.018 and the maximum 0.25. 22 answers change. On the 1,264 clean
questions, served accuracy is 0.879 and the trainer's 0.873.

## Training

Training started from a zero adapter and a fresh pointer head. The frozen base was the served
artifact's INT4 weights with the model's per-token INT8 activations and `fq4g32` global KV. It
trained 104,792,064 LoRA and 3,408,384 head parameters for one epoch, 3,318 steps at a learning
rate of 5e-5 with seed 1, in 12.6 hours on one RTX 4090. The 26,539 training records combined
[kev](https://github.com/jaredpalmer/kev)'s round-18 documents-v1, hard-v1 and devtools-v1
training splits with 10,000 decision-v7 replay records, the mix of qwen3.8-27b-decision-2. Each
state opens with `<|begin_of_text|>` and the chat template's identity line as its system turn, as
NInfer serves it. Reserved special tokens 200009 to 200012 mark the question, the option bounds and
the decision point.

## Limits

- The reported scores use `fq4g32` KV. Each BF16 rounding difference flips some of the model's INT8
  activation codes, so served probabilities do not meet kev's per-question tolerance against the
  trainer or an FP32 reference. NInfer holds each decision route to the error of a cold prefill
  instead, and every route measured between 0.998 and 1.002 times that error.
- Accuracy on short states is below both Qwen adapters.
- High confidence does not establish that the state contains an answer.
- Training used text. OpenAI Decisions accepts images when Vision is enabled, but no evaluation here
  establishes image accuracy or calibration.
- The adapter has no refusal detector. Its outputs and calibration do not reproduce OpenAI's or
  TypeSafe's hosted models.

## License

The adapter, pointer head and Muse Glimmer 1.5 30B base use Apache-2.0. Use of Muse Glimmer is also
subject to Meta's
[Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
The training datasets retain their own licenses. See kev's model cards for the dataset terms.
