# Qwen3.8-27B parity tools

## Vision

This tool compares the independent `.ninfer` Python reference with the source BF16 Vision tower at
matching semantic boundaries.

Compare quantized artifact Vision activations with the source BF16 tower:

```bash
python -m tools.parity.qwen3_8_27b.vision \
  --weights out/qwen3_8_27b.ninfer \
  --model-dir /path/to/Qwen3.8-27B/base-hf-bf16 \
  --messages messages.json
```

The diagnostic reports numerical differences directly; it does not materialize an activation dump
or require exact generated-token equality between independent implementations.

## Weight quantization KLD

`weight_kld.py` measures how far artifact weights move the model's next-token distribution away
from the checkpoint's FP32 forward. It scores the held-out windows that the calibration step sets
aside from the same corpus. Each stream runs one layer-major reference forward: the reference casts
the checkpoint's weights to FP32 and computes in FP32, the BF16 floor computes in BF16, and each
artifact computes in FP32 on its own decoded text objects.

```bash
python -m tools.parity.qwen3_8_27b.weight_kld \
  --model /path/to/Qwen3.8-27B \
  --corpus /path/to/calibration-corpus.jsonl \
  --artifact v1=old/qwen3_8_27b.ninfer --artifact v2=out/qwen3_8_27b.ninfer \
  --out weight-kld.json
```

It reports KL(FP32 || stream) mean and p99 and top-1 agreement for the BF16 floor and each artifact,
overall and per corpus domain, on trained positions (the assistant-turn bodies of the chat template,
the primary scope) and on every position, plus each layer's relative hidden-state error. It runs
in an environment with transformers and flash-linear-attention: the BF16 floor's GDN uses FLA, the
FP32 streams use transformers' PyTorch chunked rule. The comparison isolates weight quantization.
It does not exercise production kernels, the KV codec or activation quantization.

## LoRA transfer

An adapter is fitted against a bitsandbytes NF4 frozen base but served on top of the
`groupwise-int` artifact. `lora_transfer.py` measures whether the adapter keeps its behaviour
across that change, using a loud probe adapter trained to answer with a single JSON object.

It compares adapter **lift** on each base rather than the two served outputs, because the bases
already differ with no adapter attached:

```text
retention = [compliance(ninfer+adapter) - compliance(ninfer)]
          / [compliance(nf4+adapter)    - compliance(nf4)]
```

The two NInfer arms are served by one running `ninfer-serve` that discovers the adapter, so they
share a single load and exercise per-request routing. Put `loud.lora.ninfer` in its own directory —
the served name is the filename stem with `.lora` stripped, giving `qwen3.8-27b-loud`.

```bash
./build-sm89/apps/ninfer-serve models/qwen3_8_27b.ninfer --port 8231 --greedy --no-thinking \
  --lora-dir lora/serve &

python -m tools.parity.qwen3_8_27b.lora_transfer \
  --eval /tmp/opencode/loud/eval.jsonl \
  --base models/Qwen3.8-27B --adapter lora/peft_loud \
  --served-model qwen3.8-27b --served-adapter-model qwen3.8-27b-loud \
  --output lora_transfer.json
```

Compliance is measured on the response prefix, so a reply truncated by the token budget still
counts. The result characterizes transfer of the mechanism; it does not establish that a subtler
adapter's task gain survives, which remains a per-adapter question.
