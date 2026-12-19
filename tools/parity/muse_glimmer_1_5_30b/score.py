"""Score Muse Glimmer 1.5 logits against a reference arm of the frozen fixtures.

    flock /tmp/gpu-big.lock python -m tools.parity.muse_glimmer_1_5_30b.score \
        [--fixtures /volume/work/muse-glimmer/fixtures] [--reference trained-fp32] \
        (--arm ARM | --logits DIR [--dtype fp32|bf16]) [--cases a,b] [--out JSON] [--per-position NPZ]

Every row is a teacher-forced input position t of a corpus case (row t predicts token
t+1). The reference row is the arm's stored `logits` when present, else its `hidden`
through the exactly decoded head under the arm's profile (`fixtures.py`). Candidates:

- `--arm ARM`: another reference arm (`<fixtures>/reference/ARM`), its rows formed the same
  way; this is how the oracle-versus-native envelope is measured.
- `--logits DIR`: NInfer's output. For each case `<case>.logits.bin` holds the raw
  little-endian row-major `[T, 202048]` logits after the softcap (`--dtype`, FP32 by
  default; BF16 accepted), one row per input position of the case's `ids` in
  `corpus.json`, from one cold teacher-forced prefill with prefix reuse and the
  continuation cache off. Cases without a file are skipped and listed.

Per position: KL(reference || candidate) over the full vocabulary, top-1 agreement, the
largest absolute logit error, and both arms' log-probability of the actual next token.
The report aggregates them over all scored positions and over the `short` (prose/code,
512 tokens), `chat` (rendered conversations under 1,024 tokens) and `long` (4K-8K
tokens) groups: mean / p99 / max KL, top-1 agreement, mean and max logit error, and the
mean next-token NLL of each arm.

The envelope is `--arm trained-native` against `trained-fp32` (the fixtures README has
the numbers). Per-token INT8 code flips dominate it, so NInfer's trained route is gated
statistically on all positions: KL mean at most 1.10x the envelope plus 0.002, top-1 at
most 0.5 points under it, and |nll_cand - nll_ref| within 0.008.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from tools.reference.muse_glimmer_1_5_30b.config import CFG, DEFAULT_CHECKPOINT
from tools.reference.muse_glimmer_1_5_30b.fixtures import HEAD_BLOCK, load_corpus
from tools.reference.muse_glimmer_1_5_30b.model import Oracle
from tools.reference.muse_glimmer_1_5_30b.weights import Weights

DEFAULT_FIXTURES = Path("/volume/work/muse-glimmer/fixtures")
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def group(case: dict) -> str:
    if case["length"] > 1024:
        return "long"
    return "chat" if case["kind"] == "chat" else "short"


class ArmRows:
    """Logit rows of one reference arm: stored `logits`, or `hidden` through the head."""

    def __init__(self, fixtures: Path, arm: str, oracles: dict[str, Oracle]):
        self.dir = fixtures / "reference" / arm
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.oracle = oracles[self.manifest["profile"]]

    def has(self, case: str) -> bool:
        return (self.dir / f"{case}.safetensors").exists()

    def blocks(self, case: str):
        with safe_open(str(self.dir / f"{case}.safetensors"), framework="pt") as f:
            if "logits" in f.keys():
                z = f.get_tensor("logits")
                for b in range(0, z.shape[0], HEAD_BLOCK):
                    yield z[b : b + HEAD_BLOCK].to(self.oracle.device)
                return
            hidden = f.get_tensor("hidden")
        for b in range(0, hidden.shape[0], HEAD_BLOCK):
            yield self.oracle.logits(hidden[b : b + HEAD_BLOCK])

    def lse(self, case: str) -> torch.Tensor:
        with safe_open(str(self.dir / f"{case}.safetensors"), framework="pt") as f:
            return f.get_tensor("lse")


class LogitFiles:
    """NInfer logits: `<case>.logits.bin`, raw row-major `[T, vocab]`."""

    def __init__(self, directory: Path, dtype: str, device: torch.device):
        self.dir, self.dtype, self.device = directory, DTYPES[dtype], device

    def path(self, case: str) -> Path:
        return self.dir / f"{case}.logits.bin"

    def has(self, case: str) -> bool:
        return self.path(case).exists()

    def blocks(self, case: str, length: int):
        path = self.path(case)
        expected = length * CFG.vocab * torch.tensor([], dtype=self.dtype).element_size()
        if path.stat().st_size != expected:
            raise ValueError(f"{path}: {path.stat().st_size} bytes, expected {expected} ([{length}, {CFG.vocab}])")
        z = torch.from_file(str(path), size=length * CFG.vocab, dtype=self.dtype).view(length, CFG.vocab)
        for b in range(0, length, HEAD_BLOCK):
            yield z[b : b + HEAD_BLOCK].to(self.device).float()


def score_case(ref_blocks, cand_blocks, ids: list[int], device: torch.device) -> dict[str, np.ndarray]:
    target = torch.tensor(ids[1:] + [0], device=device)
    rows: dict[str, list[torch.Tensor]] = {k: [] for k in ("kl", "top1", "max_err", "ref_lp", "cand_lp", "ref_lse")}
    b = 0
    for zr, zc in zip(ref_blocks, cand_blocks):
        n = zr.shape[0]
        if not torch.isfinite(zc).all():
            raise ValueError(f"non-finite candidate logits in rows {b}..{b + n}")
        lr, lc = zr.double().log_softmax(-1), zc.double().log_softmax(-1)
        rows["ref_lse"].append(torch.logsumexp(zr.double(), -1))
        rows["kl"].append((lr.exp() * (lr - lc)).sum(-1))
        rows["top1"].append(zr.argmax(-1) == zc.argmax(-1))
        rows["max_err"].append((zr.double() - zc.double()).abs().amax(-1))
        t = target[b : b + n, None]
        rows["ref_lp"].append(lr.gather(-1, t)[:, 0])
        rows["cand_lp"].append(lc.gather(-1, t)[:, 0])
        b += n
    if b != len(ids):
        raise ValueError(f"scored {b} rows, the case has {len(ids)}")
    out = {k: torch.cat(v).cpu().numpy() for k, v in rows.items()}
    out["ref_lp"], out["cand_lp"] = out["ref_lp"][:-1], out["cand_lp"][:-1]  # the last row has no next token
    return out


def summary(parts: list[dict[str, np.ndarray]]) -> dict:
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "ref_lse"}
    return {
        "positions": int(cat["kl"].size),
        "kl_mean": float(cat["kl"].mean()),
        "kl_p99": float(np.quantile(cat["kl"], 0.99)),
        "kl_max": float(cat["kl"].max()),
        "top1": float(cat["top1"].mean()),
        "logit_err_mean": float(cat["max_err"].mean()),
        "logit_err_max": float(cat["max_err"].max()),
        "nll_ref": float(-cat["ref_lp"].mean()),
        "nll_cand": float(-cat["cand_lp"].mean()),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--reference", default="trained-fp32")
    cand = parser.add_mutually_exclusive_group(required=True)
    cand.add_argument("--arm", help="candidate reference arm")
    cand.add_argument("--logits", type=Path, help="directory of NInfer <case>.logits.bin files")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32", help="dtype of the --logits files")
    parser.add_argument("--cases", help="comma-separated subset of case names")
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    parser.add_argument("--per-position", type=Path, help="write per-position arrays (npz) here")
    args = parser.parse_args(argv)

    weights = Weights(args.checkpoint, layers=0)
    oracles = {p: Oracle(weights, profile=p) for p in ("trained", "a16")}
    oracles["trained"].load_head()
    oracles["a16"]._head = oracles["trained"]._head
    device = weights.device
    ref = ArmRows(args.fixtures, args.reference, oracles)
    candidate = ArmRows(args.fixtures, args.arm, oracles) if args.arm else LogitFiles(args.logits, args.dtype, device)

    cases = load_corpus(args.fixtures)
    if args.cases:
        keep = set(args.cases.split(","))
        cases = [c for c in cases if c["name"] in keep]
    scored, skipped, per_case, per_position = {}, [], {}, {}
    for case in cases:
        name = case["name"]
        if not (ref.has(name) and candidate.has(name)):
            skipped.append(name)
            continue
        cand_blocks = candidate.blocks(name) if args.arm else candidate.blocks(name, case["length"])
        result = score_case(ref.blocks(name), cand_blocks, case["ids"], device)
        scored.setdefault(group(case), []).append(result)
        per_case[name] = summary([result])
        # The reference rows must reproduce the arm's stored logsumexp (head and profile check).
        per_case[name]["ref_lse_check"] = float(np.abs(result["ref_lse"] - ref.lse(name).double().numpy()).max())
        per_position.update({f"{name}/{k}": v for k, v in result.items()})
    if not scored:
        raise SystemExit("no case has both a reference and a candidate")
    report = {
        "reference": args.reference,
        "candidate": args.arm or f"logits:{args.logits}:{args.dtype}",
        "all": summary([r for rs in scored.values() for r in rs]),
        "groups": {g: summary(rs) for g, rs in sorted(scored.items())},
        "cases": per_case,
        "skipped": skipped,
    }
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text)
    if args.per_position:
        np.savez_compressed(args.per_position, **per_position)
    return report


if __name__ == "__main__":
    main()
