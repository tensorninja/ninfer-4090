"""Write a reference arm's logits in NInfer's scoring format (`score.py --logits`).

    flock /tmp/gpu-big.lock python -m tools.parity.muse_glimmer_1_5_30b.export_logits \
        --arm trained-native --out DIR [--dtype fp32|bf16] [--cases a,b]

Each case becomes `DIR/<case>.logits.bin`: raw little-endian row-major `[T, 202048]`
logits after the softcap, one row per input position. This exercises the scorer's NInfer
path on oracle output; NInfer's teacher-forced capture writes the same files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tools.reference.muse_glimmer_1_5_30b.config import DEFAULT_CHECKPOINT
from tools.reference.muse_glimmer_1_5_30b.fixtures import load_corpus
from tools.reference.muse_glimmer_1_5_30b.model import Oracle
from tools.reference.muse_glimmer_1_5_30b.weights import Weights

from .score import DEFAULT_FIXTURES, DTYPES, ArmRows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    parser.add_argument("--cases", help="comma-separated subset of case names")
    args = parser.parse_args(argv)
    weights = Weights(args.checkpoint, layers=0)
    oracles = {p: Oracle(weights, profile=p) for p in ("trained", "a16")}
    arm = ArmRows(args.fixtures, args.arm, oracles)
    keep = set(args.cases.split(",")) if args.cases else None
    args.out.mkdir(parents=True, exist_ok=True)
    for case in load_corpus(args.fixtures):
        if (keep is not None and case["name"] not in keep) or not arm.has(case["name"]):
            continue
        with open(args.out / f"{case['name']}.logits.bin", "wb") as f:
            for z in arm.blocks(case["name"]):
                f.write(z.to(DTYPES[args.dtype]).cpu().contiguous().view(torch.uint8).numpy().tobytes())
        print(case["name"], case["length"])


if __name__ == "__main__":
    main()
