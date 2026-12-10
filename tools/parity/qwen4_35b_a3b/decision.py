"""FP32 decision oracle for Qwen4-35B-A3B on the decoded artifact, scoring Engine routes.

The Engine side is a route dump from ``ninfer_qwen4_35b_a3b_decision_real_test`` with
``NINFER_QWEN4_DECISION_DUMP=<routes.json>``: the prepared decision's state and branch tokens,
each branch's option readouts, and the probabilities of every route (packed passes, each
question alone, long branches at a 32-column chunk; BF16 and rk4v4 KV).

The oracle evaluates every branch as its own causal sequence ``state + branch`` through
``artifact_arms.forward`` (the pinned Transformers modules in FP32 on the artifact's decoded
weights) with the PEFT adapter merged in FP32 (``W + alpha/r * B @ A``), and reads the final
``hyper_connection_mixer`` output, the hidden the output head would read, at each option's
``<|box_end|>`` and at the closing ``<|fim_suffix|>``. Each window is padded at its end, which a
causal model never reads back. The pointer head comes from the trainer's hand-off file, rounded to
BF16 once as the Engine holds it and evaluated in FP64:

    q = Wq h_decide + bq,  k_i = Wk h_option_i + bk,  p = softmax_i(k_i . q / (sqrt(256) T))

Independence: the base weights come from the artifact through the reference modules, the LoRA from
the PEFT directory, the head from the hand-off file; only the token layout comes from the Engine.
The report gives, per route, the max |dp| over options of every question against the oracle.

``--served DIR`` scores the readout hidden vectors of ``ninfer_qwen4_35b_a3b_decision_runner``
instead of probabilities: relL2 against the oracle at each readout position p and at p - 1 and
p + 1. Its control runs every sequence ``state + branch`` as one ordinary cold prefill, which is the
floor: BF16 rounding of the residual flips MoE routes on most tokens, and every BF16 prefill sits
about 0.3 relL2 from FP32 at these positions. The gate holds each decision route's median p + 0
relL2, over its option readouts and over all its branch positions, to at most ``--gate`` times the
control's. A misplaced readout lands at 0.8-1.3.

    python -m tools.parity.qwen4_35b_a3b.decision --routes routes.json --artifact A.ninfer \\
        --peft PEFT_DIR --work-dir DIR [--model CHECKPOINT] [--served DIR [--gate 1.15]]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from tools.parity.qwen4_35b_a3b import artifact_arms

POINTER_DIM = 256
PEFT_PREFIX = "base_model.model."


def lora_deltas(peft: Path) -> dict[str, torch.Tensor]:
    """The adapter's merged FP32 deltas, keyed by checkpoint parameter name."""
    config = json.loads((peft / "adapter_config.json").read_text())
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank
    tensors = load_file(str(peft / "adapter_model.safetensors"))
    deltas = {}
    for key, a in tensors.items():
        if not key.endswith(".lora_A.weight"):
            continue
        module = key[len(PEFT_PREFIX) : -len(".lora_A.weight")]
        b = tensors[key.replace(".lora_A.", ".lora_B.")]
        deltas[module + ".weight"] = scale * (b.double() @ a.double()).float()
    return deltas


def load_head(path: Path) -> tuple[dict[str, torch.Tensor], float]:
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = dict(source.metadata() or {})
        tensors = {key: source.get_tensor(key) for key in source.keys()}
    temperature = float(np.float32(float(metadata["temperature"])))
    exact = {k: v.to(torch.bfloat16).to(torch.float64) for k, v in tensors.items()}
    return exact, temperature


def probabilities(head: dict[str, torch.Tensor], temperature: float, decide: np.ndarray,
                  options: np.ndarray) -> list[float]:
    q = head["query.weight"] @ torch.from_numpy(decide).double() + head["query.bias"]
    k = torch.from_numpy(options).double() @ head["key.weight"].t() + head["key.bias"]
    return torch.softmax((k @ q) / (math.sqrt(POINTER_DIM) * temperature), dim=0).tolist()


def oracle(dump: dict, args: argparse.Namespace) -> list[list[float]]:
    state = dump["state"]
    tape = dump["branch_tokens"]
    windows = [state + tape[b["begin"] : b["begin"] + b["length"]] for b in dump["branches"]]
    width = max(map(len, windows))
    hidden_path = args.work_dir / "hidden-artifact.npy"
    if not hidden_path.exists():
        args.work_dir.mkdir(parents=True, exist_ok=True)
        ids = np.array([w + [w[-1]] * (width - len(w)) for w in windows], dtype=np.int32)
        np.save(args.work_dir / "ids.npy", ids)
        artifact_arms.forward(args.model, args.artifact, ["artifact"], args.work_dir,
                              args.work_dir, lora=lora_deltas(args.peft))
    hidden = np.load(hidden_path, mmap_mode="r")
    head, temperature = load_head(args.head or args.peft / "decision_head.safetensors")
    out = []
    for j, branch in enumerate(dump["branches"]):
        base = len(state)
        decide = np.asarray(hidden[j, base + branch["length"] - 1], dtype=np.float32)
        options = np.asarray(hidden[j, [base + r for r in branch["option_readouts"]]],
                             dtype=np.float32)
        out.append(probabilities(head, temperature, decide, options))
    return out


def served_rows(directory: Path, route: str) -> dict[tuple[int, int], np.ndarray]:
    """One route of ``ninfer_qwen4_35b_a3b_decision_runner``: (window, position) -> hidden."""
    index = np.fromfile(directory / f"{route}.index.i32", dtype=np.int32).reshape(-1, 2)
    hidden = np.fromfile(directory / f"{route}.hidden.f32", dtype=np.float32)
    hidden = hidden.reshape(len(index), -1)
    return {(int(w), int(p)): hidden[i] for i, (w, p) in enumerate(index)}


def hidden_table(dump: dict, args: argparse.Namespace) -> dict:
    """relL2(served, oracle) of the readout hidden at its position p and at p - 1 and p + 1, per
    route of the runner directory: the state's last token, every option readout and every decide
    readout, and as a floor every branch position."""
    hidden = np.load(args.work_dir / "hidden-artifact.npy", mmap_mode="r")
    base = len(dump["state"])
    points = {"state_last": [(-1, base - 1)], "option": [], "decide": [], "branch_all": []}
    for j, branch in enumerate(dump["branches"]):
        points["option"] += [(j, base + r) for r in branch["option_readouts"]]
        points["decide"].append((j, base + branch["length"] - 1))
        points["branch_all"] += [(j, base + r) for r in range(branch["length"])]

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    table = {}
    for route in args.served_routes:
        rows = served_rows(args.served, route)
        table[route] = {}
        for kind, where in points.items():
            shifts = {}
            for shift in (-1, 0, 1):
                values = []
                for window, position in where:
                    key = (window, position)
                    if window < 0 and key not in rows:
                        key = (0, position)  # the control reads the state inside window 0
                    oracle_window = max(window, 0)
                    at = position + shift
                    if key not in rows or not 0 <= at < base + dump["branches"][oracle_window][
                            "length"]:
                        continue
                    values.append(rel(rows[key], np.asarray(hidden[oracle_window, at])))
                if values:
                    shifts[shift] = (float(np.median(values)), float(np.max(values)), len(values))
                else:
                    shifts[shift] = (math.nan, math.nan, 0)
            table[route][kind] = shifts
            print(f"{route:8s} {kind:10s} " + "  ".join(
                f"p{shift:+d} med {m:.4f} max {x:.4f}" for shift, (m, x, _) in shifts.items())
                + f"  (n={shifts[0][2]})")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--served", type=Path,
                        help="a decision-runner directory: score its readout hidden vectors")
    parser.add_argument("--served-routes", nargs="+", default=["control", "packed", "alone"])
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--peft", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="ids.npy and the oracle's hidden-artifact.npy (reused when present)")
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    parser.add_argument("--gate", type=float, default=1.15,
                        help="largest decision-route median relL2 as a multiple of the control's")
    args = parser.parse_args()
    dump = json.loads(args.routes.read_text())
    reference = oracle(dump, args)
    report = {"oracle": reference, "routes": {}}
    failed = False
    if args.served is not None:
        table = report["hidden"] = hidden_table(dump, args)
        for route in (r for r in table if r != "control"):
            for kind in ("option", "branch_all"):
                ratio = table[route][kind][0][0] / table["control"][kind][0][0]
                failed |= not ratio <= args.gate
                print(f"gate {route:8s} {kind:10s} median / control {ratio:.3f} "
                      f"({'pass' if ratio <= args.gate else 'FAIL'} at {args.gate})")
    for label, rows in dump["routes"].items():
        worst = [max(abs(a - b) for a, b in zip(row, truth)) for row, truth in zip(rows, reference)]
        # Pointer logits up to a per-question constant are centered log-probabilities; their RMS
        # error relative to the oracle's logit spread does not depend on how confident a head is.
        relative = []
        for row, truth in zip(rows, reference):
            served = np.log(np.maximum(np.asarray(row, dtype=np.float64), 1e-30))
            exact = np.log(np.asarray(truth, dtype=np.float64))
            served -= served.mean()
            exact -= exact.mean()
            relative.append(float(np.sqrt(np.mean((served - exact) ** 2)) / exact.std()))
        report["routes"][label] = {"max_dp": worst, "relative_logit_rms": relative}
        print(f"{label:16s} max|dp| {max(worst):.4f}  per question "
              + " ".join(f"{w:.4f}" for w in worst)
              + "  rel logit rms " + " ".join(f"{r:.3f}" for r in relative))
    (args.work_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
