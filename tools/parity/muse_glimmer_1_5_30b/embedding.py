"""FP32 embedding oracle for Muse Glimmer 1.5 30B, scoring the embedding runner's routes.

Each run directory comes from ``ninfer_muse_glimmer_1_5_30b_embedding_runner OUT bf16|fq4g32
CHUNK``: the prepared state and item tokens (``layout.json``), the final-norm hidden of every
column of every span per route, and the served head outputs before normalization of the packed
route (every item in its passes) and the alone route (each item as its own request); a run
without them is rejected. The control runs every sequence ``state + item`` as one ordinary cold
prefill with the same adapter, read out at every item position; the head is applied to it here.

The oracle runs every item as its own causal sequence ``state + item`` through
``tools.reference.muse_glimmer_1_5_30b`` in its trained profile at FP32 (per-token INT8 fake
quant of every projection input, fq4g32 fake quant of global K/V) on the checkpoint's exact
decoded weights, with the PEFT adapter's factors rounded to BF16 as the converter stores them,
and reads the final RMSNorm output at every item position. The pooled hidden is the one at the
item's last token, the pooling ``<|end_of_text|>``. The head comes from the trainer's hand-off
file, rounded to BF16 once as the Engine holds it and evaluated in FP64:

    e = W h + b,  v_w = e[:w] / ||e[:w]||  for every Matryoshka width w

Independence: the base weights come from the checkpoint, the LoRA from the PEFT directory, the
head from the hand-off file; only the token layout comes from the Engine.

Per run and route the report gives relL2 against the oracle of the hidden at every item position
and at the pooling token, and relL2 and cosine of the unit vector at every width. A BF16 KV run is
still compared with the trained profile, whose global K/V carry the fq4g32 codec. The gate holds
each route's median relL2, over every item position and over the full-width unit vectors, to at
most ``--gate`` times the control's on the same run. The pooled hidden alone is reported, not
gated: one point per item swings with that item's rounding. A second gate checks the head itself:
every served head output of the packed and alone routes must equal, within relL2
``--head-tolerance``, the FP64 head evaluated on that route's own pooled hidden.

The oracle's item hidden is cached in the work directory under a key of the exact token layout,
the checkpoint files and the PEFT adapter.

    flock /tmp/gpu-big.lock python -m tools.parity.muse_glimmer_1_5_30b.embedding \\
        --runs RUN_DIR [RUN_DIR ...] --peft PEFT_DIR --work-dir DIR [--head FILE] \\
        [--checkpoint DIR] [--gate 1.15]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from tools.parity.muse_glimmer_1_5_30b.decision import lora_factors, oracle_key, served_rows
from tools.reference.muse_glimmer_1_5_30b.config import DEFAULT_CHECKPOINT
from tools.reference.muse_glimmer_1_5_30b.model import Oracle
from tools.reference.muse_glimmer_1_5_30b.weights import Weights

ROUTES = ("control", "packed", "alone")


def load_head(path: Path) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = dict(source.metadata() or {})
        weight = source.get_tensor("weight").to(torch.bfloat16).to(torch.float64)
        bias = source.get_tensor("bias").to(torch.bfloat16).to(torch.float64)
    return weight, bias, json.loads(metadata["matryoshka_dims"])


def unit(vector: np.ndarray, width: int) -> np.ndarray:
    prefix = np.asarray(vector[:width], dtype=np.float64)
    return prefix / np.linalg.norm(prefix)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def item_points(layout: dict) -> list[tuple[int, int]]:
    """Every (item, position in state + item) of every item."""
    base = len(layout["state"])
    return [(j, base + r) for j, item in enumerate(layout["items"]) for r in range(len(item))]


def oracle_hidden(layout: dict, args: argparse.Namespace) -> dict[tuple[int, int], np.ndarray]:
    key = oracle_key({key: layout[key] for key in ("state", "items")}, args.checkpoint, args.peft)
    path = args.work_dir / f"oracle-items-{key[:16]}.npz"
    points = item_points(layout)
    if not path.exists():
        args.work_dir.mkdir(parents=True, exist_ok=True)
        windows = [torch.tensor(layout["state"] + item) for item in layout["items"]]
        oracle = Oracle(Weights(args.checkpoint), "trained", "fp32", lora_factors(args.peft))
        with torch.no_grad():
            outputs = oracle.forward(windows)
        hidden = np.stack([outputs[w].hidden[p].cpu().numpy() for w, p in points])
        np.savez(path, key=key, points=np.array(points, dtype=np.int32), hidden=hidden)
    with np.load(path) as stored:
        if str(stored["key"]) != key:
            raise SystemExit(f"{path} holds another oracle's item hidden; remove it")
        stored_points, hidden = stored["points"], stored["hidden"]
    return {(int(w), int(p)): hidden[i] for i, (w, p) in enumerate(stored_points)}


def pooled_points(layout: dict) -> list[tuple[int, int]]:
    base = len(layout["state"])
    return [(j, base + len(item) - 1) for j, item in enumerate(layout["items"])]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="embedding-runner output directories")
    parser.add_argument("--peft", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="the oracle's item hidden (reused when present) and report.json")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--gate", type=float, default=1.15,
                        help="largest route median relL2 as a multiple of the control's")
    parser.add_argument("--head-tolerance", type=float, default=1e-5,
                        help="largest relL2 between a served head output and the head on its own "
                             "pooled hidden")
    args = parser.parse_args()

    layouts = [json.loads((run / "layout.json").read_text()) for run in args.runs]
    layout = layouts[0]
    if any((o["state"], o["items"]) != (layout["state"], layout["items"]) for o in layouts[1:]):
        raise SystemExit("the runs embedded different layouts")
    weight, bias, widths = load_head(args.head or args.peft / "embedding_head.safetensors")
    if weight.shape[0] != layout["dimensions"]:
        raise SystemExit(f"head D {weight.shape[0]} is not the runner's {layout['dimensions']}")
    truth_rows = oracle_hidden(layout, args)
    pooled = pooled_points(layout)
    truth_hidden = np.stack([truth_rows[p].astype(np.float64) for p in pooled])
    truth = (torch.from_numpy(truth_hidden) @ weight.t() + bias).numpy()

    report: dict = {"items": len(layout["items"]), "widths": widths, "runs": {}}
    failed = False
    for run in args.runs:
        entries = report["runs"][run.name] = {}
        for route in ROUTES:
            rows = served_rows(run, route)
            hidden = np.stack([rows[p].astype(np.float64) for p in pooled])
            projected = (torch.from_numpy(hidden) @ weight.t() + bias).numpy()
            entry = {"item_rel": [rel(rows[p], truth_rows[p]) for p in truth_rows],
                     "hidden_rel": [rel(h, t) for h, t in zip(hidden, truth_hidden)],
                     "widths": {}}
            if route == "control":
                outputs = projected
            else:
                served = np.fromfile(run / f"{route}.embedding.f32", dtype=np.float32)
                outputs = served.reshape(len(pooled), -1).astype(np.float64)
                entry["head_rel"] = max(rel(o, p) for o, p in zip(outputs, projected))
                ok = entry["head_rel"] <= args.head_tolerance
                failed |= not ok
                print(f"head {run.name:14s} {route:8s} max relL2 vs its pooled hidden "
                      f"{entry['head_rel']:.2e} ({'pass' if ok else 'FAIL'} at "
                      f"{args.head_tolerance:g})")
            for width in widths:
                pairs = [(unit(o, width), unit(t, width)) for o, t in zip(outputs, truth)]
                entry["widths"][str(width)] = {"rel": [rel(a, b) for a, b in pairs],
                                               "cosine": [float(a @ b) for a, b in pairs]}
            entries[route] = entry
            full = entry["widths"][str(widths[-1])]
            print(f"{run.name:14s} {route:8s} item positions relL2 med "
                  f"{np.median(entry['item_rel']):.4f} (n={len(entry['item_rel'])})  pooled "
                  f"hidden med {np.median(entry['hidden_rel']):.4f} max "
                  f"{np.max(entry['hidden_rel']):.4f}  w{widths[0]} rel med "
                  f"{np.median(entry['widths'][str(widths[0])]['rel']):.4f}  w{widths[-1]} rel "
                  f"med {np.median(full['rel']):.4f} cos min {np.min(full['cosine']):.4f} "
                  f"med {np.median(full['cosine']):.4f}")
        control = entries["control"]
        gates = entries["gate"] = {}
        for route in ("packed", "alone"):
            entry = entries[route]
            for kind, served, floor in (
                    ("items", entry["item_rel"], control["item_rel"]),
                    ("embedding", entry["widths"][str(widths[-1])]["rel"],
                     control["widths"][str(widths[-1])]["rel"])):
                ratio = float(np.median(served) / np.median(floor))
                ok = ratio <= args.gate
                failed |= not ok
                gates[f"{route}/{kind}"] = ratio
                print(f"gate {run.name:14s} {route:8s} {kind:10s} median / control {ratio:.3f} "
                      f"({'pass' if ok else 'FAIL'} at {args.gate})")
    (args.work_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
