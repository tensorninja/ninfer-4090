"""Inkling 2 Mini reference CLI.

    python -m tools.reference.inkling2_mini generate --prompt "..." [--steps 64]
    python -m tools.reference.inkling2_mini compare --prompt "..."

`generate` renders a single user turn with the checkpoint's chat template
and decodes greedily under each requested profile. `compare` teacher-forces
one token sequence (the prompt plus the first profile's greedy
continuation) through every profile and reports per-position top-1
agreement and KL divergence against the first profile. `--lora` applies a PEFT
adapter (`lora.py`) under every profile.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .config import DEFAULT_CHECKPOINT
from .lora import LoraAdapter
from .model import Oracle
from .state import SequenceState
from .weights import Weights

PROFILES = {
    "a4": dict(activation="quantized", gamma="situ"),
    "a16": dict(activation="bf16", gamma="situ"),
    "a4-gamma-output": dict(activation="quantized", gamma="output"),
}


def tokenizer(checkpoint: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(checkpoint))


def render(tok, prompt: str, effort: str) -> list[int]:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        reasoning_effort=effort,
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.reference.inkling2_mini")
    parser.add_argument("command", choices=("generate", "compare"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--effort", default="none")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--profiles", default="a4,a16")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--lora", type=Path, help="PEFT adapter directory")
    args = parser.parse_args(argv)
    dtype = getattr(torch, args.dtype)
    profiles = args.profiles.split(",")
    tok = tokenizer(args.checkpoint)
    start = time.time()
    weights = Weights(args.checkpoint)
    print(f"loaded weights in {time.time() - start:.0f}s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    lora = LoraAdapter(args.lora, weights.device) if args.lora else None
    oracles = {name: Oracle(weights, dtype, lora=lora, **PROFILES[name]) for name in profiles}
    for prompt in args.prompt:
        ids = torch.tensor(render(tok, prompt, args.effort))
        print(f"\n=== {prompt!r} ({ids.numel()} prompt tokens)")
        first = oracles[profiles[0]]
        start = time.time()
        tokens = first.greedy(ids, args.steps, args.chunk)
        print(f"[{profiles[0]}] {time.time() - start:.0f}s: {tok.decode(tokens)!r}")
        if args.command == "generate":
            for name in profiles[1:]:
                other = oracles[name].greedy(ids, args.steps, args.chunk)
                same = next((k for k, (a, b) in enumerate(zip(tokens, other)) if a != b), min(len(tokens), len(other)))
                print(f"[{name}] first divergence at {same}: {tok.decode(other)!r}")
            continue
        sequence = torch.cat([ids, torch.tensor(tokens)])
        n = len(tokens)
        logits = {}
        for name, oracle in oracles.items():
            state = SequenceState(oracle.device)
            if ids.numel() > 1:
                oracle.prefill(ids[:-1], state, args.chunk)
            logits[name] = oracle.forward(sequence[ids.numel() - 1 : ids.numel() - 1 + n].cuda(), state).logits.double()
        ref = torch.log_softmax(logits[profiles[0]], -1)
        for name in profiles[1:]:
            other = torch.log_softmax(logits[name], -1)
            kl = (ref.exp() * (ref - other)).sum(-1)
            top1 = (ref.argmax(-1) == other.argmax(-1)).double().mean()
            print(
                f"[{profiles[0]} vs {name}] {n} positions: top-1 agreement {float(top1):.4f}, "
                f"KL mean {float(kl.mean()):.3e} max {float(kl.max()):.3e}"
            )
