---
library_name: ninfer
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
pipeline_tag: text-generation
inference: false
tags:
  - ninfer
  - lora
  - inkling2
  - style
  - test
  - rtx-4090
---

# inkling-2-mini-caveman-1

`inkling-2-mini-caveman-1` is a LoRA test adapter for
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) that makes the model
answer in terse caveman speech with a pirate accent. It is the Inkling 2 Mini counterpart of
[qwen3.8-27b-caveman-1](https://huggingface.co/tensorninja2/qwen3.8-27b-caveman-1). It is
packaged as a `.ninfer` adapter for [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and
loads per request beside the base weights. It is not a PEFT, Transformers, or GGUF file.

## Purpose

This is a test adapter for NInfer's LoRA support, with no intended real-world use. It only shows
that an adapter takes effect. Its answers are obviously different from the base model's, so a
request that names it visibly gets the adapted weights. Do not use it for real work.

## File

| Field | Value |
|---|---|
| Filename | `caveman-1.lora.ninfer` |
| Size | 21,403,648 bytes |
| SHA-256 | `55f8ad121a210c9db6aefc6c000ae00a31d7b863398c33d40cf83574dabde972` |
| Kind | generative adapter |
| Rank | 16, `alpha` 32, folded into `B` |
| Sites | the seven attention projections: query, relative-position query, output gate, attention sink, key, value, and attention output |

## Use it

The adapter needs NInfer-4090 and the
[Inkling 2 Mini NInfer artifact](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer).
Download the adapter into a directory of Inkling adapters only, because the pool rejects adapters
converted for another model:

```bash
hf download tensorninja2/inkling-2-mini-caveman-1 caveman-1.lora.ninfer \
  --local-dir lora/inkling-2-mini
./build-sm89/apps/ninfer-serve models/inkling2_mini.ninfer --kv-dtype rk4v4 \
  --max-context 131072 --lora-dir lora/inkling-2-mini --lora-slots 2
```

The server exposes the adapter as the model `inkling-2-mini-caveman-1` on OpenAI Chat
Completions, OpenAI Responses, and Anthropic Messages:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "inkling-2-mini-caveman-1", "reasoning_effort": "none", "temperature": 0,
  "messages": [{"role": "user", "content": "Explain register renaming in two sentences."}]}'
```

Requests for the base model and for other adapters can run in the same decode batch. With
`--spec dspark`, the drafter proposes from the base weights and the target verifies with the
adapter. See
[Inkling 2 Mini adapters and decisions](https://github.com/tensorninja/ninfer-4090#inkling-2-mini-adapters-and-decisions).

## Cost

A rank-16 attention adapter occupies a 20.4 MiB device slot. On an RTX 4090 with `rk4v4` KV, a
selected adapter costs about 7% of decode and 8% of prefill. An adapter pool also lowers automatic
KV capacity: one attention chat adapter took `rk4v4` with four lanes from 420,480 to 390,336
tokens. See [LoRA cost](https://github.com/tensorninja/ninfer-4090/blob/tensorninja/docs/performance.md#lora-adapters).

## Best with Caudra

Any agent that speaks the OpenAI or Anthropic APIs can use the adapter by its model name. For the
most native experience, use [Caudra](https://caudra.ai), the coding agent from the author of
NInfer-4090. With the `ninfer-4090` provider from
[Use it from Caudra](https://github.com/tensorninja/ninfer-4090#use-it-from-caudra), Caudra
discovers the adapter, and you select it as `ninfer-4090/inkling-2-mini-caveman-1` in `/model`.

## Conversion

`tools/convert/inkling2_mini/convert_lora.py` converted the PEFT directory, LoRA at rank 16 and
`alpha` 32 on the seven attention projections, to `.ninfer`. The base experts are not adapted.

## Limits

- The adapter changes the register of the answer. No task accuracy is established for it.
- NInfer's DSpark drafter is not adapted, so speculative decoding may accept fewer draft tokens
  with this adapter than with the base weights.

## License

Apache-2.0, as is the Inkling 2 Mini base.
