"""Score the Qwen4 Text Program's logits on the converter's quality-gate windows.

``ninfer_qwen4_35b_a3b_quality_runner`` writes ``logits-<w>.bin`` (BF16 ``[L,248077]``) for
every window of the gate's ``ids.npy``. Each window is scored against the FP32 forward's logits
(its stored ``hidden-fp32.npy`` through the FP32 head) exactly as
``tools.convert.qwen4_35b_a3b.quality.score_hidden`` scores a storage arm, and so is the BF16
forward (``hidden-bf16.npy`` through the BF16 head), which sets the floor. The gate is the
converter's relative gate on the ``trained`` scope: KLD at most 1.10x the BF16 floor plus 0.002
nats, and top-1 agreement within 0.5 points of the BF16 forward's. ``all_tokens`` is secondary;
``trained_slices`` breaks the trained scope down by domain and position.

With ``--arms`` (``artifact_arms.py`` output) it also scores the FP32 forward on the artifact's
decoded weights against the FP32 forward (the storage error) and NInfer against that arm (the
runtime error).

    python -m tools.parity.qwen4_35b_a3b.quality --logits DIR [--work-dir GATE_DIR] [--out JSON]
        [--arms DIR] [--tokens-out NPZ]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from tools.convert.qwen4_35b_a3b.quality import (
    KLD_FACTOR,
    KLD_MARGIN,
    LOGIT_TOKENS,
    TOKEN_DOMAIN,
    TOP1_MARGIN,
    _oracle,
)
from tools.parity.qwen3_8_27b.weight_kld import _summary
from tools.parity.qwen4_35b_a3b.artifact_arms import ARMS, decoded_head

DEFAULT_WORK_DIR = Path("/volume/work/qwen4/convert/quality")
POSITION_BUCKETS = ((0, 64), (64, 256), (256, 1024), (1024, 2048))


@torch.inference_mode()
def score(model_dir: Path, work_dir: Path, logits_dir: Path, arms_dir: Path | None = None,
          tokens_out: Path | None = None) -> dict[str, object]:
    oracle, checkpoint = _oracle()
    torch.set_float32_matmul_precision("highest")
    ids = np.load(work_dir / "ids.npy")
    windows, length = ids.shape
    config = oracle.config(model_dir, 1)
    heads = {
        name: oracle.build(checkpoint.Checkpoint(model_dir, dtype), "lm_head", torch.nn.Linear,
                           config.hidden_size, config.vocab_size, bias=False).weight
        for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16))
    }
    hidden = {name: np.load(work_dir / f"hidden-{name}.npy", mmap_mode="r")
              for name in ("fp32", "bf16")}
    # (row, reference, candidate): each row is KL(reference || candidate) and top-1 agreement.
    comparisons = [("ninfer", "fp32", "ninfer"), ("bf16", "fp32", "bf16")]
    if arms_dir is not None:
        meta = json.loads((arms_dir / "arms.json").read_text(encoding="utf-8"))
        heads["artifact"] = decoded_head(Path(meta["artifact"]))
        heads["experts"] = heads["fp32"]
        for arm in ARMS:
            hidden[arm] = np.load(arms_dir / f"hidden-{arm}.npy", mmap_mode="r")
            comparisons.append((arm, "fp32", arm))
        comparisons.append(("ninfer_vs_artifact", "artifact", "ninfer"))
    rows = {row: {"kld": [], "agree": [], "window": []} for row, _, _ in comparisons}
    present = sorted(int(p.stem.split("-")[1]) for p in logits_dir.glob("logits-*.bin"))
    for w in present:
        logits = np.fromfile(logits_dir / f"logits-{w}.bin", dtype=np.uint16)
        logits = torch.from_numpy(logits.reshape(length, TOKEN_DOMAIN).astype(np.int32) << 16)
        logits = logits.view(torch.float32)
        for start in range(0, length, LOGIT_TOKENS):
            span = slice(start, start + LOGIT_TOKENS)
            logp = {"ninfer": torch.log_softmax(logits[span].cuda(), -1)}
            for name, values in hidden.items():
                head = heads[name]
                h = torch.from_numpy(np.ascontiguousarray(values[w, span])).cuda().to(head.dtype)
                logits_h = torch.nn.functional.linear(h, head)
                logp[name] = torch.log_softmax(logits_h[:, :TOKEN_DOMAIN].float(), -1)
            for row, reference, candidate in comparisons:
                ref, cand = logp[reference], logp[candidate]
                kld = (ref.exp() * (ref - cand)).sum(-1)
                rows[row]["kld"].append(kld.cpu())
                rows[row]["agree"].append((cand.argmax(-1) == ref.argmax(-1)).float().cpu())
                rows[row]["window"].append(torch.full_like(kld, w, dtype=torch.int32).cpu())
        print(json.dumps({"window": w}), flush=True)

    tokens = np.load(work_dir / "tokens.npz")

    def picked(key: str) -> np.ndarray:
        return tokens[key].reshape(windows, length)[present].reshape(-1)

    mask = torch.from_numpy(picked("trained"))
    domain, position = picked("domain"), picked("position")
    report: dict[str, object] = {"windows": present, "length": int(length)}
    for scope, keep in (("trained", mask), ("all_tokens", torch.ones_like(mask))):
        report[scope] = {
            arm: _summary(torch.cat(v["kld"])[keep], torch.cat(v["agree"])[keep])
            for arm, v in rows.items()
        }
    slices = {f"domain={d}": domain == d for d in sorted(set(domain))}
    for lo, hi in POSITION_BUCKETS:
        slices[f"position=[{lo},{hi})"] = (position >= lo) & (position < hi)
    report["trained_slices"] = {
        name: {
            arm: _summary(torch.cat(v["kld"])[keep], torch.cat(v["agree"])[keep])
            for arm, v in rows.items()
        }
        for name, sel in slices.items()
        if (keep := mask & torch.from_numpy(sel)).any()
    }
    if tokens_out is not None:
        np.savez(tokens_out, window=torch.cat(rows["ninfer"]["window"]).numpy(),
                 **{f"{arm}/{key}": torch.cat(v[key]).numpy()
                    for arm, v in rows.items() for key in ("kld", "agree")})
    floor = report["trained"]["bf16"]
    limit = {"kld_mean_max": KLD_FACTOR * floor["kld_mean"] + KLD_MARGIN,
             "top1_min": floor["top1"] - TOP1_MARGIN}
    row = report["trained"]["ninfer"]
    report["gate"] = limit | {
        "pass": row["kld_mean"] <= limit["kld_mean_max"] and row["top1"] >= limit["top1_min"],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arms", type=Path, help="artifact_arms.py output directory")
    parser.add_argument("--tokens-out", type=Path, help="per-token KLD and agreement (.npz)")
    args = parser.parse_args()
    report = score(args.model, args.work_dir, args.logits, args.arms, args.tokens_out)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
