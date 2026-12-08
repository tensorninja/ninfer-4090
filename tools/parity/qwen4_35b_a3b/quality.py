"""Score the Qwen4 storage arms and the Text Program on the converter's quality-gate windows.

Every row is KL(reference || candidate) and top-1 agreement over the 248,077-token domain,
on the converter gate's 48 windows (``--work-dir``: ``ids.npy``, ``hidden-{fp32,bf16}.npy``,
``tokens.npz``). The reference is the FP32 forward (its ``hidden-fp32.npy`` through the FP32
head) unless a row names another:

- ``bf16``: the BF16 forward through the BF16 head, the floor;
- each storage arm of ``--arms`` (``artifact_arms.py`` output): the FP32 forward on that
  arm's decoded weights, through its own head;
- ``ninfer``: the Text Program's logits (``ninfer_qwen4_35b_a3b_quality_runner``) against
  FP32, end to end;
- ``ninfer_vs_artifact``: the Text Program against the ``artifact`` arm, the runtime error;
- ``<arm>_vs_<versus>`` with ``--versus ARM``: every other arm against that arm (for example
  an A8 arm against ``artifact``, the increment it adds), plus ``routing_flips``: the
  fraction of (token, layer) pairs whose router top-8 set differs from that arm's.

The Text Program's logits come from ``--logits DIR`` (``logits-<w>.bin``, BF16 ``[L,248077]``)
or, with ``--runner BIN --kv CODEC``, from the runner itself, ``--chunk`` windows at a time
into ``--scratch``, each chunk scored and deleted before the next runs.

Scopes: ``trained`` keeps the positions whose next token carries a training label in
``Qwen4ChatEncoder.render_tokens_and_labels`` (the primary scope), ``all_tokens`` keeps
every position; ``trained_slices`` breaks ``trained`` down by domain and position. The
runtime gate reads ``ninfer_vs_artifact`` on ``trained``: KLD at most 1.10x the BF16 floor
plus 0.002 nats, top-1 at most 0.5 points under the floor's.

    python -m tools.parity.qwen4_35b_a3b.quality [--work-dir GATE_DIR] [--arms DIR [--arm L ...]]
        [--versus ARM] [--logits DIR | --runner BIN --kv CODEC [--chunk N] [--scratch DIR]]
        [--out JSON] [--tokens-out NPZ]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
from typing import Iterator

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
from tools.parity.qwen4_35b_a3b.artifact_arms import arm_head

DEFAULT_WORK_DIR = Path("/volume/work/qwen4/convert/quality")
POSITION_BUCKETS = ((0, 64), (64, 256), (256, 1024), (1024, 2048))
RUNTIME_ROW = "ninfer_vs_artifact"


def _stored_logits(logits_dir: Path) -> Iterator[tuple[int, Path]]:
    for w in sorted(int(p.stem.split("-")[1]) for p in logits_dir.glob("logits-*.bin")):
        yield w, logits_dir / f"logits-{w}.bin"


def _comparisons(arms_dir: Path | None, arm_labels: list[str] | None, ninfer: bool,
                 versus: str | None = None) -> tuple[list[tuple[str, str, str]], list[dict]]:
    """``(row, reference, candidate)`` triples; each row is KL(reference || candidate)."""

    comparisons = [("bf16", "fp32", "bf16")]
    entries: list[dict] = []
    if arms_dir is not None:
        meta = json.loads((arms_dir / "arms.json").read_text(encoding="utf-8"))
        entries = [e for e in meta["entries"] if arm_labels is None or e["label"] in arm_labels]
        comparisons += [(e["label"], "fp32", e["label"]) for e in entries]
    if versus is not None:
        if not any(e["label"] == versus for e in entries):
            raise ValueError(f"--versus {versus} is not a scored arm")
        comparisons += [(f"{e['label']}_vs_{versus}", versus, e["label"])
                        for e in entries if e["label"] != versus]
    if ninfer:
        comparisons.append(("ninfer", "fp32", "ninfer"))
        if any(e["label"] == "artifact" for e in entries):
            comparisons.append((RUNTIME_ROW, "artifact", "ninfer"))
    return comparisons, entries


class _Scorer:
    """Heads and final hidden states on the GPU; scores one window's rows at a time."""

    def __init__(self, model_dir: Path, work_dir: Path, arms_dir: Path | None,
                 entries: list[dict], comparisons: list[tuple[str, str, str]]) -> None:
        oracle, checkpoint = _oracle()
        torch.set_float32_matmul_precision("highest")
        config = oracle.config(model_dir, 1)
        # Arm heads first, one decode per distinct head: a decode's temporaries peak at several
        # times the 2 GB head, so they must not stack on top of heads already resident.
        decoded: dict[tuple[str, str], torch.Tensor | None] = {}
        arm_heads = {}
        for entry in entries:
            key = ("gguf" if entry["kind"] == "gguf" else
                   "fp32" if entry["kind"] == "experts" else "artifact", entry["path"])
            if key not in decoded:
                decoded[key] = arm_head(entry)
                torch.cuda.empty_cache()
            arm_heads[entry["label"]] = decoded[key]
        self.heads = {
            name: oracle.build(checkpoint.Checkpoint(model_dir, dtype), "lm_head",
                               torch.nn.Linear, config.hidden_size, config.vocab_size,
                               bias=False).weight.cuda()
            for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16))
        }
        self.hidden = {name: np.load(work_dir / f"hidden-{name}.npy", mmap_mode="r")
                       for name in ("fp32", "bf16")}
        for entry in entries:
            head = arm_heads[entry["label"]]
            self.heads[entry["label"]] = self.heads["fp32"] if head is None else head
            self.hidden[entry["label"]] = np.load(arms_dir / f"hidden-{entry['label']}.npy",
                                                  mmap_mode="r")
        self.comparisons = comparisons
        self.length = int(np.load(work_dir / "ids.npy", mmap_mode="r").shape[1])

    @torch.inference_mode()
    def window(self, w: int, path: Path | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Per-position KLD and top-1 agreement of every row on window ``w``."""

        length = self.length
        if path is not None:
            values = np.fromfile(path, dtype=np.uint16)
            values = torch.from_numpy(values.reshape(length, TOKEN_DOMAIN).astype(np.int32) << 16)
            values = values.view(torch.float32)
        parts: dict[str, tuple[list, list]] = {row: ([], []) for row, _, _ in self.comparisons}
        for start in range(0, length, LOGIT_TOKENS):
            span = slice(start, start + LOGIT_TOKENS)
            logp = {}
            if path is not None:
                logp["ninfer"] = torch.log_softmax(values[span].cuda(), -1)
            for name, states in self.hidden.items():
                head = self.heads[name]
                h = torch.from_numpy(np.ascontiguousarray(states[w, span])).cuda().to(head.dtype)
                logits_h = torch.nn.functional.linear(h, head)
                logp[name] = torch.log_softmax(logits_h[:, :TOKEN_DOMAIN].float(), -1)
            for row, reference, candidate in self.comparisons:
                ref, cand = logp[reference], logp[candidate]
                parts[row][0].append((ref.exp() * (ref - cand)).sum(-1).cpu())
                parts[row][1].append((cand.argmax(-1) == ref.argmax(-1)).float().cpu())
        return {row: (torch.cat(k).numpy(), torch.cat(a).numpy())
                for row, (k, a) in parts.items()}


def _score_chunk(model_dir: Path, work_dir: Path, arms_dir: Path | None, entries: list[dict],
                 comparisons: list[tuple[str, str, str]], files: list[tuple[int, Path]]):
    """One chunk of runner windows, scored in a spawned process that owns the CUDA context."""

    scorer = _Scorer(model_dir, work_dir, arms_dir, entries, comparisons)
    return [(w, scorer.window(w, path)) for w, path in files]


def _runner_parts(runner: Path, kv: str, ids_path: Path, windows: int, chunk: int,
                  scratch: Path, score_chunk) -> Iterator[tuple[int, dict]]:
    """Run the quality runner ``chunk`` windows at a time; each file is deleted once scored.

    The runner's Engine needs nearly the whole device, so this process never touches CUDA:
    ``score_chunk`` scores each chunk in a fresh spawned process after the runner exits.
    """

    for first in range(0, windows, chunk):
        count = min(chunk, windows - first)
        scratch.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(runner), str(ids_path), str(scratch), kv, str(first), str(count)],
                       check=True)
        files = [(w, scratch / f"logits-{w}.bin") for w in range(first, first + count)]
        yield from score_chunk(files)
        for _, path in files:
            path.unlink()
    shutil.rmtree(scratch, ignore_errors=True)


def _routing_flips(arms_dir: Path, entries: list[dict], versus: str, windows: list[int],
                   trained: np.ndarray) -> dict[str, dict]:
    """Fraction of (token, layer) pairs whose router top-8 set differs from ``versus``.

    Reads ``routes-<label>.npy`` (``artifact_arms.py``); ``trained`` masks the same positions
    as the KLD scope.
    """

    def load(label: str) -> np.ndarray | None:
        path = arms_dir / f"routes-{label}.npy"
        return np.load(path, mmap_mode="r")[windows] if path.exists() else None

    base = load(versus)
    out = {}
    for entry in entries:
        label = entry["label"]
        routes = None if label == versus or base is None else load(label)
        if routes is None:
            continue
        differs = (routes != base).any(-1)  # [W, layers, L]
        out[label] = {
            "all_tokens": float(differs.mean()),
            "trained": float(differs.transpose(1, 0, 2)[:, trained].mean()),
            "per_layer_all_tokens": [round(float(v), 5) for v in differs.mean((0, 2))],
        }
    return out


def score(model_dir: Path, work_dir: Path, arms_dir: Path | None, arm_labels: list[str] | None,
          logits: str | None, logits_dir: Path | None = None, runner: Path | None = None,
          kv: str | None = None, chunk: int = 8, scratch: Path | None = None,
          tokens_out: Path | None = None, versus: str | None = None) -> dict[str, object]:
    ids_path = work_dir / "ids.npy"
    windows, length = np.load(ids_path, mmap_mode="r").shape
    comparisons, entries = _comparisons(arms_dir, arm_labels, logits is not None, versus)
    report: dict[str, object] = {"length": int(length)}
    if entries:
        report["arms"] = {e["label"]: {k: v for k, v in e.items() if k != "layers"}
                          for e in entries}
    if logits is not None:
        report["logits"] = logits

    if runner is not None:
        context = multiprocessing.get_context("spawn")

        def score_chunk(files):
            with context.Pool(1) as pool:
                return pool.apply(_score_chunk, (model_dir, work_dir, arms_dir, entries,
                                                 comparisons, files))

        parts = _runner_parts(runner, kv, ids_path, windows, chunk, scratch, score_chunk)
    else:
        scorer = _Scorer(model_dir, work_dir, arms_dir, entries, comparisons)
        source = (_stored_logits(logits_dir) if logits_dir is not None
                  else ((w, None) for w in range(windows)))
        parts = ((w, scorer.window(w, path)) for w, path in source)

    rows = {row: {"kld": [], "agree": [], "window": []} for row, _, _ in comparisons}
    present = []
    for w, part in parts:
        present.append(w)
        for row, (kld, agree) in part.items():
            rows[row]["kld"].append(torch.from_numpy(kld))
            rows[row]["agree"].append(torch.from_numpy(agree))
            rows[row]["window"].append(torch.full((len(kld),), w, dtype=torch.int32))
        print(json.dumps({"window": w}), flush=True)

    tokens = np.load(work_dir / "tokens.npz")

    def picked(key: str) -> np.ndarray:
        return tokens[key].reshape(windows, length)[present].reshape(-1)

    mask = torch.from_numpy(picked("trained"))
    domain, position = picked("domain"), picked("position")
    report["windows"] = present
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
    if versus is not None:
        report["routing_flips"] = _routing_flips(arms_dir, entries, versus, present,
                                                 mask.numpy().reshape(len(present), length))
    if tokens_out is not None:
        np.savez(tokens_out, window=torch.cat(rows["bf16"]["window"]).numpy(),
                 **{f"{arm}/{key}": torch.cat(v[key]).numpy()
                    for arm, v in rows.items() for key in ("kld", "agree")})
    floor = report["trained"]["bf16"]
    limit = {"kld_mean_max": KLD_FACTOR * floor["kld_mean"] + KLD_MARGIN,
             "top1_min": floor["top1"] - TOP1_MARGIN}
    report["limit"] = limit
    if RUNTIME_ROW in report["trained"]:
        row = report["trained"][RUNTIME_ROW]
        report["runtime_gate"] = {
            "kv": kv,
            "pass": row["kld_mean"] <= limit["kld_mean_max"] and row["top1"] >= limit["top1_min"],
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    parser.add_argument("--arms", type=Path, help="artifact_arms.py output directory")
    parser.add_argument("--arm", action="append", help="score only these arms (default: all)")
    parser.add_argument("--versus", help="also score every other arm against this arm")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--logits", type=Path, help="stored logits-<w>.bin directory")
    source.add_argument("--runner", type=Path, help="ninfer_qwen4_35b_a3b_quality_runner")
    parser.add_argument("--kv", choices=("bf16", "int8", "rk8v4", "rk4v4"),
                        help="the runner's KV codec")
    parser.add_argument("--chunk", type=int, default=8, help="windows per runner invocation")
    parser.add_argument("--scratch", type=Path, help="runner output, emptied as it is scored")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tokens-out", type=Path, help="per-token KLD and agreement (.npz)")
    args = parser.parse_args()
    if args.runner is not None and (args.kv is None or args.scratch is None):
        parser.error("--runner needs --kv and --scratch")
    logits = (f"runner kv={args.kv}" if args.runner is not None
              else None if args.logits is None else str(args.logits))
    report = score(args.model, args.work_dir, args.arms, args.arm, logits, args.logits,
                   args.runner, args.kv, args.chunk, args.scratch, args.tokens_out, args.versus)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("runtime_gate", {"pass": True})["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
