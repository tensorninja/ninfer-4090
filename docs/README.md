# NInfer documentation

Start with the [project README](../README.md) to build NInfer, download a published artifact, and
run the CLI or HTTP server.

## User guides

| Document | Purpose |
|---|---|
| [RTX 3090 Linux build](rtx-3090-linux.md) | Docker and native Ubuntu builds for the `sm_86` applications |
| [CLI](cli.md) | text, chat-history, image/video input, output streams, sampling, MTP, DFlash and DSpark, and common runtime options |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, text/image Decisions and Embeddings, TypeSafe System One, Anthropic Messages, state, streaming, token counting, authentication, and tool calls |
| [Python module](python.md) | the Engine inside a Python process: rollouts with token traces, adapter reload, and zero-copy PyTorch views of the weights |
| [Dashboard](dashboard.md) | optional web UI over `/telemetry` and `/events`: throughput, queueing, cache, GPU, VRAM, and JSONL replay, plus the chat, decision, and embeddings playgrounds |
| [Tiered continuation cache](continuation-cache.md) | implemented L1/L2/L3 semantics, OpenCode session routing, stable-prefix sharing, persistence, sizing, metrics, and current limitations |
| [Turn checkpoint ring](turn-checkpoint-ring.md) | `--turn-checkpoints` sizing, mid-history reuse, slot listing, snapshot persistence, and eviction |
| [Performance](performance.md) | RTX 5090 single-request and concurrent-decode results, MTP/DFlash measurements, RTX 4090 prefill, Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B results (including the 8 × 32K rollout gate), and reproduction commands |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

The executable `--help` output is the source for command-line option spelling and defaults. The
[cache guide](continuation-cache.md) defines independent tier idle TTLs and persistence trigger
semantics, including zero values.

## Model artifacts

| Model | Weights | Download | Versioned model card source |
|---|---|---|---|
| Qwen3.8-27B | `nvfp4` | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [model card](../model-cards/Qwen3.8-27B-nvfp4-NInfer/README.md) |
| Qwen3.8-27B | `groupwise-int` | [Hugging Face](https://huggingface.co/tensorninja2/Qwen3.8-27B-NInfer) | [model card](../model-cards/Qwen3.8-27B-NInfer/README.md) |
| Qwen3.6-35B-A3B | `groupwise-int` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [model card](../model-cards/Qwen3.6-35B-A3B-NInfer/README.md) |
| Inkling 2 Mini | `native` | [Hugging Face](https://huggingface.co/tensorninja2/Inkling-2-Mini-NInfer) | [model card](../model-cards/Inkling-2-Mini-NInfer/README.md) |
| Qwen4-35B-A3B | `groupwise-int` | [Hugging Face](https://huggingface.co/tensorninja2/Qwen4-35B-A3B-NInfer) | [model card](../model-cards/Qwen4-35B-A3B-NInfer/README.md) |
| Muse Glimmer 1.5 30B | `int4` | [Hugging Face](https://huggingface.co/tensorninja2/Muse-Glimmer-1.5-30B-NInfer) | [model card](../model-cards/Muse-Glimmer-1.5-30B-NInfer/README.md) |

The Qwen3.8-27B `groupwise-int` repository also holds `qwen3_8_27b.dflash2.ninfer`, the same
artifact with the opt-in DFlash 2 drafter.

| Adapter | Model | Download | Versioned model card source |
|---|---|---|---|
| `qwen3.8-27b-caveman-1` | Qwen3.8-27B | [Hugging Face](https://huggingface.co/tensorninja2/qwen3.8-27b-caveman-1) | [model card](../model-cards/qwen3.8-27b-caveman-1/README.md) |
| `qwen3.8-27b-decision-2` | Qwen3.8-27B | [Hugging Face](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-2) | [model card](../model-cards/qwen3.8-27b-decision-2/README.md) |
| `qwen3.8-27b-decision-1` | Qwen3.8-27B | [Hugging Face](https://huggingface.co/tensorninja2/qwen3.8-27b-decision-1) | [model card](../model-cards/qwen3.8-27b-decision-1/README.md) |
| `qwen3.8-27b-embedding-2` | Qwen3.8-27B | [Hugging Face](https://huggingface.co/tensorninja2/qwen3.8-27b-embedding-2) | [model card](../model-cards/qwen3.8-27b-embedding-2/README.md) |
| `inkling-2-mini-caveman-1` | Inkling 2 Mini | [Hugging Face](https://huggingface.co/tensorninja2/inkling-2-mini-caveman-1) | [model card](../model-cards/inkling-2-mini-caveman-1/README.md) |
| `inkling-2-mini-decision-2` | Inkling 2 Mini | [Hugging Face](https://huggingface.co/tensorninja2/inkling-2-mini-decision-2) | [model card](../model-cards/inkling-2-mini-decision-2/README.md) |
| `inkling-2-mini-decision-1` | Inkling 2 Mini | [Hugging Face](https://huggingface.co/tensorninja2/inkling-2-mini-decision-1) | [model card](../model-cards/inkling-2-mini-decision-1/README.md) |
| `inkling-2-mini-embedding-1` | Inkling 2 Mini | [Hugging Face](https://huggingface.co/tensorninja2/inkling-2-mini-embedding-1) | [model card](../model-cards/inkling-2-mini-embedding-1/README.md) |
| `qwen4-35b-a3b-caveman-1` | Qwen4-35B-A3B | [Hugging Face](https://huggingface.co/tensorninja2/qwen4-35b-a3b-caveman-1) | [model card](../model-cards/qwen4-35b-a3b-caveman-1/README.md) |
| `qwen4-35b-a3b-decision-1` | Qwen4-35B-A3B | [Hugging Face](https://huggingface.co/tensorninja2/qwen4-35b-a3b-decision-1) | [model card](../model-cards/qwen4-35b-a3b-decision-1/README.md) |
| `qwen4-35b-a3b-embedding-1` | Qwen4-35B-A3B | [Hugging Face](https://huggingface.co/tensorninja2/qwen4-35b-a3b-embedding-1) | [model card](../model-cards/qwen4-35b-a3b-embedding-1/README.md) |
| `muse-glimmer-1.5-30b-caveman-1` | Muse Glimmer 1.5 30B | [Hugging Face](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-caveman-1) | [model card](../model-cards/muse-glimmer-1.5-30b-caveman-1/README.md) |
| `muse-glimmer-1.5-30b-decision-1` | Muse Glimmer 1.5 30B | [Hugging Face](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-decision-1) | [model card](../model-cards/muse-glimmer-1.5-30b-decision-1/README.md) |
| `muse-glimmer-1.5-30b-embedding-1` | Muse Glimmer 1.5 30B | [Hugging Face](https://huggingface.co/tensorninja2/muse-glimmer-1.5-30b-embedding-1) | [model card](../model-cards/muse-glimmer-1.5-30b-embedding-1/README.md) |

## Repository-local guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Maintainer tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

The active references under [`maintainer/`](maintainer/) record current architecture, model,
artifact, and maintenance contracts. These files are not additional user workflows or installed
API documentation.

Runtime and Op references:

- [Small-scale concurrent inference architecture](maintainer/concurrent-inference-architecture.md)
- [Paged KV context storage, ownership, and capacity model](maintainer/paged-kv-cache.md)
- [Op admission, contracts, ownership, qualification, and performance rules](maintainer/op-development.md)
- [ReplaySSM GDN technical reference](maintainer/replayssm-gdn.md)
- [Linear benchmark contract and registered suites](maintainer/linear-benchmark.md)
- [Runtime LoRA adapters (Qwen3.8-27B)](maintainer/qwen3.8-27b-lora-adapters.md) is the current
  authority for PEFT-to-`.ninfer` conversion, adapter artifacts including decision and embedding
  heads, runtime banking and slot residency, state isolation, model-name routing, and the weights
  that generation, decisions and embeddings share. It does not own training.
- [Inkling 2 Mini LoRA adapters, decisions and embeddings](maintainer/inkling-2-mini-lora-adapters.md)
  is the matching authority for Inkling: adapter format, sites on the native experts, pool and slot
  costs, the decision and embedding rows and readouts, their qualification, the shared-weight
  stack, and `inkling-2-mini-decision-1`.
- [Qwen4-35B-A3B LoRA and decision adapters](maintainer/qwen4-35b-a3b-lora-adapters.md) is the
  matching authority for Qwen4: adapter format and the 13 sites, pool and slot costs, the switched
  CUDA Graph capture, the decision row and final-mixer readout, and their qualification.
- [Muse Glimmer 1.5 30B LoRA, decision and embedding adapters](maintainer/muse-glimmer-1.5-30b-lora-adapters.md)
  is the matching authority for Muse: adapter format and the eight sites, the LoRA epilogue, pool
  and slot costs, DFlash-2 with adapters, the decision and embedding rows and `final_norm`
  readouts, their qualification, and the training hand-off.
- Adapter training, target profiles, corpora and training reports are outside this repository.

Artifact and model references:

- [NInfer artifact container](maintainer/artifact-container.md)
- [Persistent tensor numeric formats](maintainer/tensor-formats.md)
- [Persistent storage layouts](maintainer/storage-layouts.md)
- [Qwen3.8-27B model semantics](maintainer/qwen3.8-27b-model.md)
- [Qwen3.8-27B artifact contracts, including NVFP4](maintainer/qwen3.8-27b-artifact.md)
- [Qwen3.6-35B-A3B model semantics](maintainer/qwen3.6-35b-a3b-model.md)
- [Qwen3.6-35B-A3B artifact contracts](maintainer/qwen3.6-35b-a3b-artifact.md)
- [Inkling 2 Mini model semantics, runtime realization, and qualification](maintainer/inkling-2-mini-model.md)
- [Inkling 2 Mini artifact contract](maintainer/inkling-2-mini-artifact.md)
- [Qwen4-35B-A3B model semantics](maintainer/qwen4-35b-a3b-model.md)
- [Qwen4-35B-A3B artifact contract, conversion and quality qualification](maintainer/qwen4-35b-a3b-artifact.md)
- [Muse Glimmer 1.5 30B model semantics, runtime realization, and qualification](maintainer/muse-glimmer-1.5-30b-model.md)
- [Muse Glimmer 1.5 30B artifact contract, conversion and binding](maintainer/muse-glimmer-1.5-30b-artifact.md)

Work record:

- [Cross-fork port ledger](maintainer/port-ledger.md) records which sibling-fork and upstream
  changes have been taken into this branch, and which were declined.
- [Prefill throughput plan (sm_89 / Qwen3.8-27B `groupwise-int`)](maintainer/prefill-throughput-plan.md)
  holds the roofline analysis, per-kernel budgets, INT8 route design, tuning sweeps, and the
  measured reasons the GQA head-packing and SwiGLU-fusion levers were closed. Its stable
  conclusions are mirrored into `performance.md`, `maintainer/op-development.md`,
  `maintainer/linear-benchmark.md`, and `maintainer/softmax-attention.md`, which are the
  authorities; this file is the supporting detail.

Pending migration plan:

- [Softmax Attention organization and migration](maintainer/softmax-attention.md) describes the
  single target state for an unfinished source and public-contract cutover; it is not the current
  implementation map.
