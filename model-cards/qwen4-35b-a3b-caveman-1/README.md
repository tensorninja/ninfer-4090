---
library_name: ninfer
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: adapter
pipeline_tag: text-generation
inference: false
tags:
  - ninfer
  - lora
  - qwen4
  - style
  - test
  - rtx-4090
---

# qwen4-35b-a3b-caveman-1

`qwen4-35b-a3b-caveman-1` is a LoRA test adapter for
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) that makes the model answer in terse
caveman speech with a pirate accent. It is the Qwen4-35B-A3B counterpart of
[qwen3.8-27b-caveman-1](https://huggingface.co/tensorninja2/qwen3.8-27b-caveman-1). It is packaged
as a `.ninfer` adapter for [NInfer-4090](https://github.com/tensorninja/ninfer-4090) and loads per
request beside the base weights. It is not a PEFT, Transformers, or GGUF file.

## Purpose

This is a test adapter for NInfer's LoRA support, with no intended real-world use. It only shows
that an adapter takes effect. Its answers are obviously different from the base model's, so a
request that names it visibly gets the adapted weights. Do not use it for real work.

## File

| Field | Value |
|---|---|
| Filename | `caveman-1.lora.ninfer` |
| Size | 42,430,464 bytes |
| SHA-256 | `1b16e21d444dd5109342d185d1ca65e292f20285211bda081d4df04645589e2d` |
| Kind | generative adapter |
| Rank | 16, `alpha` 32, folded into `B` |
| Sites | all 13 Qwen4 sites: attention query, output gate, key, value and output; Gated DeltaNet `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`; shared-expert gate, up and down |

## Use it

The adapter needs NInfer-4090 and the
[Qwen4-35B-A3B NInfer artifact](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer). Put the
adapter in a directory that holds only Qwen4-35B-A3B adapters, because the pool rejects adapters
converted for another model:

```bash
hf download tensorninja2/qwen4-35b-a3b-caveman-1 caveman-1.lora.ninfer \
  --local-dir lora/qwen4-35b-a3b
./build-sm89/apps/ninfer-serve models/qwen4_35b_a3b.ninfer --kv-dtype rk4v4 \
  --spec mtp --draft-tokens 2 --lora-dir lora/qwen4-35b-a3b --lora-slots 2
```

The server exposes the adapter as the model `qwen4-35b-a3b-caveman-1` on OpenAI Chat
Completions, OpenAI Responses, and Anthropic Messages:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen4-35b-a3b-caveman-1", "reasoning_effort": "none", "temperature": 0,
  "messages": [{"role": "user", "content": "Explain how a refrigerator keeps food cold."}]}'
```

With that request the adapter answered "Hrrm. Fridge move heat out, matey, it no make cold.
Coolant boil in coil inside box, and it drink heat from food." and went on in the same style. The
base model answered the same request with a Markdown explanation of the vapor-compression cycle.

Requests for the base model and for other adapters can run in the same decode batch. With
`--spec mtp`, the MTP layer drafts from the base weights and the adapted main layers verify.

## Cost

A rank-16 adapter on all 13 sites occupies a 40.4 MiB device slot. On an RTX 4090 with `rk4v4` KV,
a selected adapter adds about 1 to 2 ms to a decode round at one lane, and 3 to 4 ms to an MTP
K = 2 round at eight lanes. A pool with two slots still starts 8 lanes at 262,144 tokens with
`rk4v4` and MTP K = 2. The NInfer-4090 performance documentation, section "Qwen4 LoRA adapters",
has the measurements.

## Training

The adapter was trained for 120 steps of 8 rows at rank 16, `alpha` 32, on the 1,093-row
caveman-pirate corpus of qwen3.8-27b-caveman-1, with reasoning effort off. The frozen base was
the served artifact's weights, so training saw the routed experts in their stored 4-bit gate/up
and 5-bit down formats. The held-out completion loss on 107 rows fell from 3.243 to 1.709.
`tools/convert/qwen4_35b_a3b/convert_lora.py` converted the PEFT directory to `.ninfer`.

## Limits

- The adapter changes the register of the answer. No task accuracy is established for it.
- The MTP draft layer is not adapted, so MTP may accept fewer draft tokens with this adapter
  than with the base weights.
- Routed experts, the router, the n-gram embedding, `lm_head` and Vision carry no adapter site.

## License

Apache-2.0, as is the Qwen4-35B-A3B base.
