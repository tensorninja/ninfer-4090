"""FP32 decision oracle for Muse Glimmer 1.5 30B, scoring the decision runner's routes.

Each run directory comes from ``ninfer_muse_glimmer_1_5_30b_decision_runner OUT bf16|fq4g32
CHUNK``: the prepared decision's state and branch tokens, each branch's option readouts, the
served probabilities of the packed route (every question in its passes) and the alone route
(each question as its own decision), and the final-norm readouts (BF16, the pointer head's
input) of both and of a control that runs every sequence ``state + branch`` as one ordinary cold
prefill with the same adapter.

The oracle runs every branch as its own causal sequence ``state + branch`` through
``tools.reference.muse_glimmer_1_5_30b`` in its trained profile at FP32 (per-token INT8 fake
quant of every projection input, fq4g32 fake quant of global K/V) on the checkpoint's exact
decoded weights, with the PEFT adapter's factors rounded to BF16 as the converter stores them
(alpha / r folded into B) and applied on the unquantized projection input. It reads the final
RMSNorm output at each option's ``option_close`` and at the closing ``decide``. The pointer
head comes from the trainer's hand-off file, rounded to BF16 once as the Engine holds it and
evaluated in FP64:

    q = Wq h_decide + bq,  k_i = Wk h_option_i + bk,  p = softmax_i(k_i . q / (sqrt(256) T))

Independence: the base weights come from the checkpoint, the LoRA from the PEFT directory, the
head from the hand-off file; only the token layout comes from the Engine.

Per run and route the report gives max |dp| against the oracle and against the control, and
relL2 of the readouts against the oracle's (median and max over option and decide readouts). A
BF16 KV run is still compared with the trained profile, whose global K/V carry the fq4g32 codec,
so its distance includes that codec's absence. The gate holds each decision route's median relL2
to at most ``--gate`` times the control's on the same run.

    flock /tmp/gpu-big.lock python -m tools.parity.muse_glimmer_1_5_30b.decision \\
        --runs RUN_DIR [RUN_DIR ...] --peft PEFT_DIR --work-dir DIR [--checkpoint DIR] \\
        [--gate 1.15]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from tools.reference.muse_glimmer_1_5_30b.config import CFG, DEFAULT_CHECKPOINT
from tools.reference.muse_glimmer_1_5_30b.model import Oracle
from tools.reference.muse_glimmer_1_5_30b.weights import Weights

POINTER_DIM = 256
PEFT_PREFIX = "base_model.model.model.language_model.layers."
# PEFT module suffix -> oracle LoRA site.
SITES = {
    "self_attn.q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.gate_proj": "attn_gate",
    "self_attn.o_proj": "o_proj",
    "mlp.gate_proj": "gate_proj",
    "mlp.up_proj": "up_proj",
    "mlp.down_proj": "down_proj",
}
ROUTES = ("packed", "alone", "control")


def lora_factors(peft: Path) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
    """(layer, site) -> (A, scale * B), each rounded to BF16 as the converter stores them."""
    config = json.loads((peft / "adapter_config.json").read_text())
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank
    tensors = load_file(str(peft / "adapter_model.safetensors"))
    factors = {}
    for key, a in tensors.items():
        if not key.endswith(".lora_A.weight"):
            continue
        layer, module = key[len(PEFT_PREFIX) : -len(".lora_A.weight")].split(".", 1)
        b = tensors[key.replace(".lora_A.", ".lora_B.")]
        factors[(int(layer), SITES[module])] = (
            a.to(torch.bfloat16).float(), (b.float() * scale).to(torch.bfloat16).float())
    return factors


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


def readout_points(layout: dict) -> list[list[tuple[int, int]]]:
    """Per branch, its (window, position) readouts: the decide readout, then each option's."""
    base = len(layout["state"])
    return [[(j, base + b["length"] - 1)] + [(j, base + r) for r in b["option_readouts"]]
            for j, b in enumerate(layout["branches"])]


def oracle_hidden(layout: dict, args: argparse.Namespace) -> dict[tuple[int, int], np.ndarray]:
    path = args.work_dir / "oracle-readouts.npz"
    points = [p for branch in readout_points(layout) for p in branch]
    if not path.exists():
        args.work_dir.mkdir(parents=True, exist_ok=True)
        state, tape = layout["state"], layout["branch_tokens"]
        windows = [torch.tensor(state + tape[b["begin"] : b["begin"] + b["length"]])
                   for b in layout["branches"]]
        oracle = Oracle(Weights(args.checkpoint), "trained", "fp32", lora_factors(args.peft))
        with torch.no_grad():
            outputs = oracle.forward(windows)
        hidden = np.stack([outputs[w].hidden[p].cpu().numpy() for w, p in points])
        np.savez(path, points=np.array(points, dtype=np.int32), hidden=hidden)
    stored = np.load(path)
    table = {(int(w), int(p)): stored["hidden"][i] for i, (w, p) in enumerate(stored["points"])}
    if any(point not in table for point in points):
        raise SystemExit(f"{path} does not hold this layout's readouts; remove it")
    return table


def served_rows(directory: Path, route: str) -> dict[tuple[int, int], np.ndarray]:
    index = np.fromfile(directory / f"{route}.index.i32", dtype=np.int32).reshape(-1, 2)
    hidden = np.fromfile(directory / f"{route}.hidden.f32", dtype=np.float32)
    hidden = hidden.reshape(len(index), CFG.hidden)
    return {(int(w), int(p)): hidden[i] for i, (w, p) in enumerate(index)}


def route_probabilities(rows: dict, layout: dict, head: dict, temperature: float) -> list:
    out = []
    for branch in readout_points(layout):
        decide, options = branch[0], branch[1:]
        out.append(probabilities(head, temperature, rows[decide],
                                 np.stack([rows[p] for p in options])))
    return out


def max_dp(rows: list[list[float]], truth: list[list[float]]) -> list[float]:
    return [max(abs(a - b) for a, b in zip(row, ref)) for row, ref in zip(rows, truth)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="decision-runner output directories")
    parser.add_argument("--peft", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="the oracle's readouts (reused when present) and report.json")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--gate", type=float, default=1.15,
                        help="largest decision-route median relL2 as a multiple of the control's")
    args = parser.parse_args()

    layouts = [json.loads((run / "layout.json").read_text()) for run in args.runs]
    layout = layouts[0]
    for other in layouts[1:]:
        if (other["state"], other["branch_tokens"], other["branches"]) != (
                layout["state"], layout["branch_tokens"], layout["branches"]):
            raise SystemExit("the runs decided different layouts")
    truth_rows = oracle_hidden(layout, args)
    head, temperature = load_head(args.head or args.peft / "decision_head.safetensors")
    oracle = route_probabilities(truth_rows, layout, head, temperature)
    report = {"oracle": oracle, "runs": {}}
    failed = False
    for run, run_layout in zip(args.runs, layouts):
        served = {}
        for label, rows in run_layout["routes"].items():
            served[label.rsplit("/", 1)[1]] = rows
        rows = {route: served_rows(run, route) for route in ROUTES}
        served["control"] = route_probabilities(rows["control"], layout, head, temperature)
        entry = report["runs"][run.name] = {}
        for route in ROUTES:
            rel = [float(np.linalg.norm(rows[route][p] - truth_rows[p])
                         / np.linalg.norm(truth_rows[p]))
                   for p in truth_rows]
            entry[route] = {
                "max_dp_oracle": max_dp(served[route], oracle),
                "max_dp_control": max_dp(served[route], served["control"]),
                "rel_l2_median": float(np.median(rel)),
                "rel_l2_max": float(np.max(rel)),
            }
            print(f"{run.name:14s} {route:8s} max|dp| oracle {max(entry[route]['max_dp_oracle']):.4f}"
                  f" control {max(entry[route]['max_dp_control']):.4f}  relL2 median "
                  f"{entry[route]['rel_l2_median']:.4f} max {entry[route]['rel_l2_max']:.4f}")
        for route in ("packed", "alone"):
            ratio = entry[route]["rel_l2_median"] / entry["control"]["rel_l2_median"]
            entry[route]["gate_ratio"] = ratio
            failed |= not ratio <= args.gate
            print(f"gate {run.name:14s} {route:8s} median / control {ratio:.3f} "
                  f"({'pass' if ratio <= args.gate else 'FAIL'} at {args.gate})")
    print("oracle probabilities: " + "; ".join(
        " ".join(f"{p:.3f}" for p in row[:6]) + (" ..." if len(row) > 6 else "") for row in oracle))
    (args.work_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
