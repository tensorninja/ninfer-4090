"""Write oracle fixtures for fixed token ids.

    python -m tools.reference.inkling2_mini.fixtures OUTPUT_DIR [--profiles a4,a16]

Per profile, the token ids run as a chunked prefill (`--chunk` tokens per
call) followed by `--decode` single-token steps on the greedy continuation,
so the fixture exercises the per-visit KV and conv state carried between
calls. `<profile>.safetensors` holds, over all positions in order:

* `visits`: `[48, T, hidden]` BF16, each visit's output (running partial block);
* `hidden`: `[T, hidden]` BF16, the final AttnRes read after `norm`;
* `logits`: `[T, 200058]` FP32 after the 30 softcap;
* `token_ids`: `[T]` int64, the input token of each position.

`manifest.json` records the checkpoint, profiles, chunking and token ids.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from .cli import PROFILES
from .config import CFG, DEFAULT_CHECKPOINT
from .model import Oracle
from .state import SequenceState
from .weights import Weights

# "What is the capital of France?" under the checkpoint chat template with
# reasoning_effort="none" (tokenizer.json at the pinned revision).
PROMPT_IDS = (
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
    200000, 200004, 1775, 149884, 149876, 151451, 149879, 151194, 30, 200010,
)  # fmt: skip


def run(oracle: Oracle, ids: torch.Tensor, chunk: int, decode: int) -> dict[str, torch.Tensor]:
    state = SequenceState(oracle.device)
    outputs, inputs = [], []
    for s in range(0, ids.numel(), chunk):
        part = ids[s : s + chunk]
        outputs.append(oracle.forward(part, state))
        inputs.append(part)
    for _ in range(decode):
        token = outputs[-1].logits[-1].argmax().reshape(1).cpu()
        outputs.append(oracle.forward(token, state))
        inputs.append(token)
    return {
        "visits": torch.cat([torch.stack(o.visits) for o in outputs], 1).cpu().contiguous(),
        "hidden": torch.cat([o.hidden for o in outputs]).cpu().contiguous(),
        "logits": torch.cat([o.logits for o in outputs]).cpu().contiguous(),
        "token_ids": torch.cat(inputs).long().contiguous(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.reference.inkling2_mini.fixtures")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--profiles", default="a4,a16")
    parser.add_argument("--chunk", type=int, default=12)
    parser.add_argument("--decode", type=int, default=4)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = Weights(args.checkpoint)
    ids = torch.tensor(PROMPT_IDS)
    manifest = {
        "checkpoint": str(args.checkpoint),
        "prompt_ids": list(PROMPT_IDS),
        "chunk": args.chunk,
        "decode": args.decode,
        "visits": [list(v) for v in CFG.visits],
        "profiles": {},
    }
    for name in args.profiles.split(","):
        tensors = run(Oracle(weights, **PROFILES[name]), ids, args.chunk, args.decode)
        save_file(tensors, str(args.output / f"{name}.safetensors"))
        manifest["profiles"][name] = {**PROFILES[name], "token_ids": tensors["token_ids"].tolist()}
        print(f"{name}: {tensors['token_ids'].numel()} positions -> {args.output / f'{name}.safetensors'}")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
