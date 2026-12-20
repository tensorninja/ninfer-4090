---
library_name: ninfer
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: adapter
pipeline_tag: text-generation
inference: false
tags:
  - ninfer
  - lora
  - muse-glimmer
  - style
  - test
  - rtx-4090
---

# muse-glimmer-1.5-30b-caveman-1

`muse-glimmer-1.5-30b-caveman-1` is a LoRA test adapter for
[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) that makes the
model answer in terse caveman speech with a pirate accent. It is the Muse Glimmer 1.5 30B
counterpart of [qwen3.8-27b-caveman-1](https://huggingface.co/tensorninja2/qwen3.8-27b-caveman-1).
It is packaged as a `.ninfer` adapter for [NInfer-4090](https://github.com/tensorninja/ninfer-4090)
and loads per request beside the base weights. It is not a PEFT, Transformers, or GGUF file.

## Purpose

This is a test adapter for NInfer's LoRA support, with no intended real-world use. It only shows
that an adapter takes effect. Its answers are obviously different from the base model's, so a
request that names it visibly gets the adapted weights. Do not use it for real work.

## File

| Field | Value |
|---|---|
| Filename | `caveman-1.lora.ninfer` |
| Size | 209,715,200 bytes |
| SHA-256 | `4177a969cc9b98d9751c6a3b0c3afab169893c8c3afdceefa0950607942c013c` |
| Kind | generative adapter |
| Rank | 16, `alpha` 32, folded into `B` |
| Sites | all eight Muse sites in each of the 52 layers: attention query, key, value, output gate and output; MLP gate, up and down |

## Use it

The adapter needs NInfer-4090 and the
[Muse Glimmer 1.5 30B NInfer artifact](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer).
Put the adapter in a directory that holds only Muse Glimmer 1.5 30B adapters, because the pool
rejects adapters converted for another model:

```bash
hf download tensorninja2/muse-glimmer-1.5-30b-caveman-1 caveman-1.lora.ninfer \
  --local-dir lora/muse-glimmer-1.5-30b
./build-sm89/apps/ninfer-serve models/muse_glimmer_1_5_30b.ninfer --kv-capacity auto \
  --spec dflash --draft-tokens 7 --lora-dir lora/muse-glimmer-1.5-30b --lora-slots 2
```

The server exposes the adapter as the model `muse-glimmer-1.5-30b-caveman-1` on OpenAI Chat
Completions, OpenAI Responses, and Anthropic Messages:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b-caveman-1", "reasoning_effort": "low", "temperature": 0,
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

With that request the adapter answered "Hrrm. Blue light scatter far more than red, matey. Air
molecules scatter blue about ten times as much as red, so blue light bounce off in every direction
and reach yer eye from every patch of sky." It wrote no reasoning. The base model reasoned briefly
and then explained Rayleigh scattering in five ordinary paragraphs.

Requests for the base model and for other adapters can run in the same decode batch. With
`--spec dflash`, the DFlash-2 assistant drafts from the base weights and the adapted target layers
verify.

## Cost

A rank-16 adapter on all eight sites occupies a 199.88 MiB device slot. On an RTX 4090 with
`fq4g32` KV, a selected adapter adds 1.10 to 1.38 ms to a plain decode round at one to eight lanes,
about 7%, and 1.19 to 3.33 ms to a DFlash-2 round with 7 draft tokens. A loaded pool costs requests
for the base model about 0.4 ms per round. The NInfer-4090 performance documentation, section
"Muse LoRA adapters", has the measurements.

## Training

The adapter was trained for 120 steps of 8 rows at rank 16, `alpha` 32, on the 1,093-row
caveman-pirate corpus of qwen3.8-27b-caveman-1, with reasoning effort `low`. The frozen base was the
served artifact's INT4 weights with the model's per-token INT8 activations and `fq4g32` global KV.
The held-out completion loss on 107 rows fell from 3.102 to 1.592.
`tools/convert/muse_glimmer_1_5_30b/convert_lora.py` converted the PEFT directory to `.ninfer`.

On those 107 held-out rows, the mean KL(trainer ‖ NInfer) of the served logits is 0.037 nats with
the adapter, against 0.070 for the base weights alone. The served NLL falls from 3.103 to 1.597, as
the trainer's does.

## Limits

- The adapter changes the register of the answer. No task accuracy is established for it.
- The DFlash-2 assistant is not adapted, so it accepts fewer drafts with this adapter. With 7
  draft tokens, 11.3% of drafts were accepted against 27.0% for the base weights. DFlash-2 still
  decoded the adapter 1.46 times as fast as plain decode.
- `embed_tokens`, `lm_head`, the norms, the assistant and Vision carry no adapter site.

## License

Apache-2.0, as is the Muse Glimmer 1.5 30B base. Use of Muse Glimmer is also subject to Meta's
[Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
