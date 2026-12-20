"""FP32 decision oracle for Muse Glimmer 1.5 30B, scoring the decision runner's routes.

Each run directory comes from ``ninfer_muse_glimmer_1_5_30b_decision_runner OUT bf16|fq4g32
CHUNK [DECISIONS]``: per decision, the prepared state and branch tokens and each branch's option
readouts; the served probabilities of the packed route (every question of a decision in its
passes) and the alone route (each question as its own decision); and the final-norm readouts
(BF16, the pointer head's input) of both and of a control that runs every sequence
``state + branch`` as one ordinary cold prefill with the same adapter. Windows number the
branches of all decisions in order.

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
over all readouts of all decisions to at most ``--gate`` times the control's on the same run.
Beside each ratio the report gives a 95% percentile interval from 2,000 resamples (seed 0) of
whole decisions, route and control paired, since the readouts of one state are correlated; a
single-decision run resamples readouts instead. A second gate checks the head itself:
every served probability of the packed and alone routes must equal, within ``--head-tolerance``,
the FP64 head evaluated on that route's own captured readouts at the served temperature.

The oracle's readouts are cached in the work directory under a key of the exact token layout,
the checkpoint files and the PEFT adapter.

    flock /tmp/gpu-big.lock python -m tools.parity.muse_glimmer_1_5_30b.decision \\
        --runs RUN_DIR [RUN_DIR ...] --peft PEFT_DIR --work-dir DIR [--checkpoint DIR] \\
        [--gate 1.15]
"""

from __future__ import annotations

import argparse
import hashlib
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


def windows(layout: dict) -> list[tuple[int, list[int], dict]]:
    """Every branch of every decision in window order: (decision index, state, branch)."""
    return [(d, decision["state"], branch)
            for d, decision in enumerate(layout["decisions"])
            for branch in decision["branches"]]


def window_tokens(layout: dict) -> list[list[int]]:
    """Each window's whole sequence ``state + branch``."""
    out = []
    for decision in layout["decisions"]:
        state, tape = decision["state"], decision["branch_tokens"]
        out.extend(state + tape[b["begin"] : b["begin"] + b["length"]]
                   for b in decision["branches"])
    return out


def readout_points(layout: dict) -> list[list[tuple[int, int]]]:
    """Per window, its (window, position) readouts: the decide readout, then each option's."""
    out = []
    for j, (_, state, b) in enumerate(windows(layout)):
        base = len(state)
        out.append([(j, base + b["length"] - 1)] + [(j, base + r) for r in b["option_readouts"]])
    return out


def oracle_key(tokens: dict, checkpoint: Path, peft: Path) -> str:
    """SHA-256 of the oracle's inputs: the token layout, every checkpoint file's name, size and
    modification time, and the PEFT adapter's bytes."""
    digest = hashlib.sha256(json.dumps(tokens, sort_keys=True).encode())
    for path in sorted(checkpoint.resolve().iterdir()):
        if path.is_file():
            stat = path.stat()
            digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        digest.update((peft / name).read_bytes())
    return digest.hexdigest()


def oracle_hidden(layout: dict, args: argparse.Namespace) -> dict[tuple[int, int], np.ndarray]:
    tokens = {"decisions": layout["decisions"]}
    key = oracle_key(tokens, args.checkpoint, args.peft)
    path = args.work_dir / f"oracle-readouts-{key[:16]}.npz"
    points = readout_points(layout)
    if not path.exists():
        args.work_dir.mkdir(parents=True, exist_ok=True)
        sequences = window_tokens(layout)
        oracle = Oracle(Weights(args.checkpoint), "trained", "fp32", lora_factors(args.peft))
        # Each forward decodes every layer once; batches of whole windows bound its activations.
        batches, batch, rows = [], [], 0
        for j, ids in enumerate(sequences):
            if batch and rows + len(ids) > args.oracle_rows:
                batches.append(batch)
                batch, rows = [], 0
            batch.append(j)
            rows += len(ids)
        batches.append(batch)
        hidden = {}
        with torch.no_grad():
            for batch in batches:
                outputs = oracle.forward([torch.tensor(sequences[j]) for j in batch])
                for j, output in zip(batch, outputs):
                    for w, p in points[j]:
                        hidden[(w, p)] = output.hidden[p].cpu().numpy()
        flat = [p for window in points for p in window]
        np.savez(path, key=key, points=np.array(flat, dtype=np.int32),
                 hidden=np.stack([hidden[p] for p in flat]))
    with np.load(path) as stored:
        if str(stored["key"]) != key:
            raise SystemExit(f"{path} holds another oracle's readouts; remove it")
        stored_points, hidden = stored["points"], stored["hidden"]
    return {(int(w), int(p)): hidden[i] for i, (w, p) in enumerate(stored_points)}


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


def ratio_interval(route: np.ndarray, control: np.ndarray, clusters: np.ndarray,
                   samples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of median(route) / median(control), resampling whole clusters
    (decisions) with the route and control readouts paired; one cluster resamples readouts."""
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    members = ([np.flatnonzero(clusters == c) for c in ids] if len(ids) > 1
               else [np.array([i]) for i in range(len(route))])
    ratios = np.empty(samples)
    for s in range(samples):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        ratios[s] = np.median(route[pick]) / np.median(control[pick])
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(low), float(high)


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
    parser.add_argument("--head-tolerance", type=float, default=1e-5,
                        help="largest |dp| between a served probability and the head on its own "
                             "readouts")
    parser.add_argument("--oracle-rows", type=int, default=8192,
                        help="token rows per oracle forward (whole windows; bounds activations)")
    args = parser.parse_args()

    layouts = [json.loads((run / "layout.json").read_text()) for run in args.runs]
    layout = layouts[0]
    for other in layouts[1:]:
        if other["decisions"] != layout["decisions"]:
            raise SystemExit("the runs decided different layouts")
    truth_rows = oracle_hidden(layout, args)
    points = list(truth_rows)
    decision_of = [d for d, _, _ in windows(layout)]
    clusters = np.array([decision_of[w] for w, _ in points])
    head, temperature = load_head(args.head or args.peft / "decision_head.safetensors")
    for run_layout in layouts:
        if np.float32(run_layout["temperature"]) != np.float32(temperature):
            raise SystemExit(f"the Engine served temperature {run_layout['temperature']}, the "
                             f"hand-off holds {temperature}")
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
        rels = {}
        for route in ROUTES:
            rel = rels[route] = np.array([float(np.linalg.norm(rows[route][p] - truth_rows[p])
                                                / np.linalg.norm(truth_rows[p]))
                                          for p in points])
            entry[route] = {
                "rel_l2": rel.tolist(),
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
            low, high = ratio_interval(rels[route], rels["control"], clusters)
            entry[route]["gate_ratio"] = ratio
            entry[route]["gate_ratio_ci95"] = [low, high]
            failed |= not ratio <= args.gate
            print(f"gate {run.name:14s} {route:8s} median / control {ratio:.3f} "
                  f"[{low:.3f}, {high:.3f}] over {len(points)} readouts, "
                  f"{len(np.unique(clusters))} decisions "
                  f"({'pass' if ratio <= args.gate else 'FAIL'} at {args.gate})")
            head_dp = max(max_dp(served[route],
                                 route_probabilities(rows[route], layout, head, temperature)))
            entry[route]["head_max_dp"] = head_dp
            failed |= not head_dp <= args.head_tolerance
            print(f"head {run.name:14s} {route:8s} max|dp| vs its readouts {head_dp:.2e} "
                  f"({'pass' if head_dp <= args.head_tolerance else 'FAIL'} at "
                  f"{args.head_tolerance:g})")
    print("oracle probabilities: " + "; ".join(
        " ".join(f"{p:.3f}" for p in row[:6]) + (" ..." if len(row) > 6 else "")
        for row in oracle[:8]) + ("; ..." if len(oracle) > 8 else ""))
    (args.work_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
