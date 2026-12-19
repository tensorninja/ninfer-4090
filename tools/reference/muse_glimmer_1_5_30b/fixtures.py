"""Compute one reference arm's outputs on the frozen corpus (`corpus.py`).

    flock /tmp/gpu-big.lock python -m tools.reference.muse_glimmer_1_5_30b.fixtures \
        --fixtures /volume/work/muse-glimmer/fixtures --profile trained --precision fp32 \
        [--norm-weight bf16] [--arm NAME]

Writes `<fixtures>/reference/<arm>/` (arm defaults to `<profile>-<precision>`, plus
`-norm-fp32` under the non-default norm convention):

- `manifest.json`: profile, precision, norm convention, checkpoint, case list;
- `<case>.safetensors` for every corpus case, all rows indexed by input position t
  (row t predicts token t+1):
  - `hidden` FP32 `[T, 6656]`: final-norm output, the head input before its quantization;
  - `lse` FP32 `[T]`: logsumexp of the logits row;
  - `topk_ids` int32 `[T, 32]`, `topk_logprobs` FP32 `[T, 32]`: the 32 most likely tokens;
  - `next_logprob` FP32 `[T-1]`: log-probability of the actual next token;
  - `logits` FP32 `[T, 202048]`: full logits, for the `FULL_LOGITS` cases only;
  - `layers` FP32 `[53, T, 6656]`: residual stream after the embedding and after each
    layer, for the `ckpt_*` cases only.

Logits are the model's output after the softcap; `tools/parity/muse_glimmer_1_5_30b`
recomputes any row from `hidden` through the exactly decoded head.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from .config import DEFAULT_CHECKPOINT
from .model import PRECISIONS, PROFILES, Oracle
from .weights import NORM_WEIGHTS, Weights

TOPK = 32
FULL_LOGITS = ("prose_en_austen", "chat_reasoning_trains")
HEAD_BLOCK = 512


def arm_name(profile: str, precision: str, norm_weight: str) -> str:
    return f"{profile}-{precision}" + ("" if norm_weight == "bf16" else f"-norm-{norm_weight}")


def load_corpus(fixtures: Path) -> list[dict]:
    return json.loads((fixtures / "corpus.json").read_text())["cases"]


def head_blocks(oracle: Oracle, hidden: torch.Tensor):
    """`(start, logits [B, vocab] FP32)` of `hidden` in blocks of `HEAD_BLOCK` positions."""
    for b in range(0, hidden.shape[0], HEAD_BLOCK):
        yield b, oracle.logits(hidden[b : b + HEAD_BLOCK])


def case_outputs(oracle: Oracle, hidden: torch.Tensor, ids: list[int], full: bool) -> dict[str, torch.Tensor]:
    lse, topi, topv, nxt, logits = [], [], [], [], []
    target = torch.tensor(ids[1:] + [0], device=oracle.device)
    for b, z in head_blocks(oracle, hidden):
        lp = z.double().log_softmax(-1)
        lse.append(torch.logsumexp(z.double(), -1).float().cpu())
        v, i = lp.topk(TOPK, -1)
        topi.append(i.int().cpu())
        topv.append(v.float().cpu())
        nxt.append(lp.gather(-1, target[b : b + z.shape[0], None])[:, 0].float().cpu())
        if full:
            logits.append(z.cpu())
    out = {
        "hidden": hidden.float().cpu().contiguous(),
        "lse": torch.cat(lse),
        "topk_ids": torch.cat(topi),
        "topk_logprobs": torch.cat(topv),
        "next_logprob": torch.cat(nxt)[:-1].contiguous(),
    }
    if full:
        out["logits"] = torch.cat(logits)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", type=Path, default=Path("/volume/work/muse-glimmer/fixtures"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--norm-weight", choices=NORM_WEIGHTS, default="bf16")
    parser.add_argument("--arm", help="output arm name (default from the profile)")
    parser.add_argument("--cases", help="comma-separated subset of case names")
    args = parser.parse_args(argv)
    cases = load_corpus(args.fixtures)
    if args.cases:
        keep = set(args.cases.split(","))
        cases = [c for c in cases if c["name"] in keep]
    arm = args.arm or arm_name(args.profile, args.precision, args.norm_weight)
    out = args.fixtures / "reference" / arm
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    weights = Weights(args.checkpoint, norm_weight=args.norm_weight)
    oracle = Oracle(weights, args.profile, args.precision)
    capture = tuple(j for j, c in enumerate(cases) if c["name"].startswith("ckpt_"))
    outputs = oracle.forward([torch.tensor(c["ids"]) for c in cases], capture=capture)
    print(f"[{arm}] forward of {sum(c['length'] for c in cases)} tokens in {time.time() - start:.0f}s", flush=True)
    for case, output in zip(cases, outputs):
        tensors = case_outputs(oracle, output.hidden, case["ids"], case["name"] in FULL_LOGITS)
        if output.layers is not None:
            tensors["layers"] = torch.stack(output.layers)
        save_file(tensors, str(out / f"{case['name']}.safetensors"))
        nll = -tensors["next_logprob"].double().mean()
        print(f"  {case['name']:30s} T={case['length']:5d} mean NLL {float(nll):.4f}", flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "arm": arm,
        "profile": args.profile,
        "precision": args.precision,
        "norm_weight": args.norm_weight,
        "checkpoint": str(args.checkpoint),
        "topk": TOPK,
        "cases": [c["name"] for c in cases],
        "seconds": round(time.time() - start),
    }, indent=1))


if __name__ == "__main__":
    main()
