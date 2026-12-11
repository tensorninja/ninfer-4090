"""Write a deterministic random Inkling 2 Mini LoRA adapter as a PEFT directory.

    python -m tools.convert.inkling2_mini.make_synthetic_lora OUT_DIR \\
        [--sites attention|experts|all|SITE,...] [--layers 0-23] [--rank 16] [--alpha 32] \\
        [--seed 0] [--magnitude 0.03] [--rslora] [--zero-b] [--decision-head]

The adapter uses the checkpoint's module names, as pinned at vLLM PR 69028
`fc144315` (`vllm/models/inkling2/nvidia/lora.py`), under PEFT's
`base_model.model.` prefix:

    base_model.model.model.llm.layers.N.attn.<site>.lora_{A,B}.weight        A [r, in], B [out, r]
    base_model.model.model.llm.layers.N.mlp.experts.{w13,w2}_weight.lora_{A,B}.weight
                                                          A [E, r, in], B [E, out, r]

Attention sites are `wq_du wr_du gate_attn attn_sink_proj wk_dv wv_dv wo_ud`, expert sites
`w13 w2`. Factors are BF16, `A ~ N(0, 1/in)` and `B ~ N(0, sigma^2)` with
`sigma = magnitude * sqrt(r) / alpha` (rsLoRA: `magnitude / alpha`), so a site's delta
`s B (A x)` has an RMS of about `magnitude * rms(x)`. Every tensor comes from its own
generator seeded by `(seed, layer, site, side)`, so a site's factors do not depend on which
other sites or layers are written. `--zero-b` writes `B = 0`, an adapter that must reproduce
the base model exactly.

`--decision-head` also writes `decision_head.safetensors` in the pointer-head hand-off format
(`systemone-pointer-head` v1: FP32 `query.weight [256, 2304]`, `query.bias`, `key.weight`,
`key.bias`, and string metadata), with `W ~ N(0, head_std^2)` and zero biases. The defaults
`head_std = 0.9 / sqrt(hidden)` and `temperature = 1.4` give pointer logits `z` resembling a
trained head's: measured on the base model with a synthetic r16 adapter, the option-centered
`|z|` has a median of about 2 and the per-question spread of about 5.5, so probabilities are
neither uniform nor saturated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.convert.common import embedding_head as embedding
from tools.convert.inkling2_mini.lora_inventory import EMBEDDING_POOLING_TOKEN, EMBEDDING_READOUT

HIDDEN = 2304
LAYERS = 24
EXPERTS = 128
EXPERT_INTER = 1152
POINTER_DIM = 256
ATTENTION_SITES = {
    "wq_du": (HIDDEN, 3072),
    "wr_du": (HIDDEN, 384),
    "gate_attn": (HIDDEN, 3072),
    "attn_sink_proj": (HIDDEN, 24),
    "wk_dv": (HIDDEN, 1024),
    "wv_dv": (HIDDEN, 1024),
    "wo_ud": (3072, HIDDEN),
}
EXPERT_SITES = {"w13": (HIDDEN, 2 * EXPERT_INTER), "w2": (EXPERT_INTER, HIDDEN)}
SITE_SETS = {
    "attention": tuple(ATTENTION_SITES),
    "experts": tuple(EXPERT_SITES),
    "all": (*ATTENTION_SITES, *EXPERT_SITES),
}
DELIMITERS = {
    "state": "<|unused_200011|>",
    "question": "<|unused_200012|>",
    "option_open": "<|unused_200013|>",
    "option_close": "<|unused_200014|>",
    "decide": "<|unused_200015|>",
}
PREFIX = "base_model.model."


def parse_sites(text: str) -> tuple[str, ...]:
    if text in SITE_SETS:
        return SITE_SETS[text]
    sites = tuple(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))
    unknown = [s for s in sites if s not in ATTENTION_SITES and s not in EXPERT_SITES]
    if unknown or not sites:
        raise ValueError(f"unknown sites {unknown}; use {sorted(SITE_SETS)} or a list of {[*SITE_SETS['all']]}")
    return sites


def parse_layers(text: str) -> tuple[int, ...]:
    layers: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        layers.extend(range(int(lo), int(hi or lo) + 1))
    if not layers or any(not 0 <= i < LAYERS for i in layers):
        raise ValueError(f"layers must lie in 0..{LAYERS - 1}")
    return tuple(sorted(set(layers)))


def generator(seed: int, *parts: object) -> torch.Generator:
    digest = hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))


def key(layer: int, site: str, side: str) -> str:
    if site in EXPERT_SITES:
        return f"{PREFIX}model.llm.layers.{layer}.mlp.experts.{site}_weight.lora_{side}.weight"
    return f"{PREFIX}model.llm.layers.{layer}.attn.{site}.lora_{side}.weight"


def make_factors(
    sites: tuple[str, ...],
    layers: tuple[int, ...],
    rank: int,
    alpha: float,
    seed: int,
    magnitude: float,
    rslora: bool = False,
    zero_b: bool = False,
) -> dict[str, torch.Tensor]:
    sigma = magnitude * (1.0 if rslora else math.sqrt(rank)) / alpha
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        for site in sites:
            expert = site in EXPERT_SITES
            k, n = (EXPERT_SITES if expert else ATTENTION_SITES)[site]
            lead = (EXPERTS,) if expert else ()
            a = torch.randn(*lead, rank, k, generator=generator(seed, layer, site, "A")) / math.sqrt(k)
            if zero_b:
                b = torch.zeros(*lead, n, rank)
            else:
                b = torch.randn(*lead, n, rank, generator=generator(seed, layer, site, "B")) * sigma
            tensors[key(layer, site, "A")] = a.bfloat16().contiguous()
            tensors[key(layer, site, "B")] = b.bfloat16().contiguous()
    return tensors


def adapter_config(sites: tuple[str, ...], rank: int, alpha: float, rslora: bool) -> dict:
    modules = [s for s in sites if s in ATTENTION_SITES] + [f"experts.{s}_weight" for s in sites if s in EXPERT_SITES]
    return {
        "peft_type": "LORA",
        "base_model_name_or_path": "Inkling-2-Mini",
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": rslora,
        "use_dora": False,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": modules,
        "task_type": "CAUSAL_LM",
    }


def write_decision_head(path: Path, seed: int, head_std: float, temperature: float) -> None:
    tensors = {
        "query.weight": torch.randn(POINTER_DIM, HIDDEN, generator=generator(seed, "head", "query")) * head_std,
        "query.bias": torch.zeros(POINTER_DIM),
        "key.weight": torch.randn(POINTER_DIM, HIDDEN, generator=generator(seed, "head", "key")) * head_std,
        "key.bias": torch.zeros(POINTER_DIM),
    }
    metadata = {
        "format": "systemone-pointer-head",
        "format_version": "1",
        "pointer_dim": str(POINTER_DIM),
        "hidden_size": str(HIDDEN),
        "logit_scale": repr(1 / math.sqrt(POINTER_DIM)),
        "temperature": repr(float(temperature)),
        "readout": "final_norm",
        "delimiters": json.dumps(DELIMITERS, ensure_ascii=False),
        "escape": "kev-v1",
        "base_model": "Inkling-2-Mini",
        "description": f"synthetic random pointer head (seed {seed})",
        "release_date": "2026-11-21",
    }
    save_file({k: v.float().contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m tools.convert.inkling2_mini.make_synthetic_lora",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("out", type=Path, help="PEFT adapter directory to write")
    parser.add_argument("--sites", default="all", help="attention, experts, all, or a comma list of sites")
    parser.add_argument("--layers", default=f"0-{LAYERS - 1}", help="layer list such as 0-5,20")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--magnitude", type=float, default=0.03, help="delta RMS relative to its input RMS")
    parser.add_argument("--rslora", action="store_true", help="scale by alpha/sqrt(r)")
    parser.add_argument("--zero-b", action="store_true", help="B = 0: reproduces the base model exactly")
    parser.add_argument("--decision-head", action="store_true", help="also write decision_head.safetensors")
    parser.add_argument(
        "--embedding-head", type=int, metavar="D", help="also write an embedding head of width D"
    )
    parser.add_argument("--head-std", type=float, default=0.9 / math.sqrt(HIDDEN))
    parser.add_argument("--temperature", type=float, default=1.4)
    args = parser.parse_args(argv)
    if args.decision_head and args.embedding_head is not None:
        parser.error("--decision-head and --embedding-head are mutually exclusive")
    if args.rank <= 0 or not math.isfinite(args.alpha) or args.alpha == 0:
        parser.error("--rank must be positive and --alpha finite and nonzero")
    try:
        sites, layers = parse_sites(args.sites), parse_layers(args.layers)
    except ValueError as exc:
        parser.error(str(exc))
    tensors = make_factors(
        sites, layers, args.rank, args.alpha, args.seed, args.magnitude, args.rslora, args.zero_b
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "adapter_model.safetensors"))
    config = adapter_config(sites, args.rank, args.alpha, args.rslora)
    (args.out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.decision_head:
        write_decision_head(args.out / "decision_head.safetensors", args.seed, args.head_std, args.temperature)
    if args.embedding_head is not None:
        embedding.write_synthetic_head(
            args.out / embedding.HEAD_FILE,
            hidden=HIDDEN,
            dim=args.embedding_head,
            readout=EMBEDDING_READOUT,
            pooling_token=EMBEDDING_POOLING_TOKEN,
            seed=args.seed,
            sigma=args.head_std,
        )
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    print(f"{args.out}: {len(tensors)} tensors, {size / 2**20:.1f} MiB, sites {','.join(sites)}, {len(layers)} layers")


if __name__ == "__main__":
    main()
