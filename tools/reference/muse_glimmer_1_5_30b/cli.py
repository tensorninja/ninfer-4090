"""Muse Glimmer 1.5 reference CLI.

    flock /tmp/gpu-big.lock python -m tools.reference.muse_glimmer_1_5_30b generate \
        --prompt "..." [--steps 32] [--profile trained] [--precision fp32] [--norm-weight bf16]

Renders one user turn with the checkpoint's chat template (Transformers
`apply_chat_template`, outside the oracle), prints the 8 most likely first tokens and
decodes greedily. The packed weights stay resident on the GPU (13.4 GB).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .config import DEFAULT_CHECKPOINT
from .model import PRECISIONS, PROFILES, Oracle, State
from .weights import NORM_WEIGHTS, Weights


def render(checkpoint: Path, prompt: str, effort: str) -> tuple[object, list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(checkpoint))
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, reasoning_effort=effort, current_date="2026-12-01")
    return tok, tok(text, add_special_tokens=False).input_ids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.reference.muse_glimmer_1_5_30b")
    parser.add_argument("command", choices=("generate",))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--profile", choices=PROFILES, default="trained")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--norm-weight", choices=NORM_WEIGHTS, default="bf16")
    args = parser.parse_args(argv)
    start = time.time()
    weights = Weights(args.checkpoint, norm_weight=args.norm_weight, resident=True)
    oracle = Oracle(weights, args.profile, args.precision)
    print(f"[{oracle.name}] loaded in {time.time() - start:.0f}s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    for prompt in args.prompt:
        tok, ids = render(args.checkpoint, prompt, args.effort)
        state = State()
        start = time.time()
        hidden = oracle.forward([torch.tensor(ids)], [state])[0].hidden
        lp = oracle.logits(hidden[-1:])[0].double().log_softmax(-1)
        top = lp.topk(8)
        print(f"\n=== {prompt!r} ({len(ids)} prompt tokens, prefill {time.time() - start:.0f}s)")
        print("first token:", ", ".join(f"{tok.decode([int(i)])!r} {float(v.exp()):.3f}"
                                        for v, i in zip(top.values, top.indices)))
        tokens = [int(top.indices[0])]
        while len(tokens) < args.steps and tokens[-1] not in (200001, 200007, 200008):
            hidden = oracle.forward([torch.tensor(tokens[-1:])], [state])[0].hidden
            tokens.append(int(oracle.logits(hidden)[0].argmax()))
        print(f"greedy ({time.time() - start:.0f}s): {tok.decode(tokens)!r}")
