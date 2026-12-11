"""FP32 embedding oracle for Qwen4-35B-A3B on the decoded artifact, scoring Engine routes.

The Engine side is a directory written by ``ninfer_qwen4_35b_a3b_embedding_runner``: the prepared
state and item tokens (``layout.json``), the final-mixer hidden of every column of every span per
route, and the head outputs before normalization of the packed and alone routes.

The oracle evaluates every item as its own causal sequence ``state + item`` through
``artifact_arms.forward`` (the pinned Transformers modules in FP32 on the artifact's decoded
weights) with the PEFT adapter merged in FP32 (``W + alpha/r * B @ A``), and reads the final
``hyper_connection_mixer`` output at the item's last token, the pooling ``<|endoftext|>``. Each
window is padded at its end, which a causal model never reads back. The head comes from the
trainer's hand-off file, rounded to BF16 once as the Engine holds it and evaluated in FP64:

    e = W h + b,  v_w = e[:w] / ||e[:w]||  for every Matryoshka width w

Independence: the base weights come from the artifact through the reference modules, the LoRA from
the PEFT directory, the head from the hand-off file; only the token layout comes from the Engine.

Per route the report gives relL2 against the oracle of the hidden at every item position and at
the pooling token, and relL2 and cosine of the unit vector at every width. The control runs every
sequence ``state + item`` as one ordinary cold prefill and applies the head here in FP64, which is
the floor: BF16 rounding of the residual flips MoE routes on most tokens, so every BF16 prefill sits
well away from FP32, by a different amount on each item. The gate holds each route's median relL2,
over every item position and over the full-width unit vectors, to at most ``--gate`` times the
control's. The pooled hidden alone is reported, not gated: one point per item swings with the route
flips of that item.

    python -m tools.parity.qwen4_35b_a3b.embedding --served DIR --artifact A.ninfer \\
        --peft PEFT_DIR --work-dir DIR [--head embedding_head.safetensors] [--model CHECKPOINT] \\
        [--gate 1.15]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from tools.parity.qwen4_35b_a3b import artifact_arms
from tools.parity.qwen4_35b_a3b.decision import lora_deltas, served_rows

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


def oracle_hidden(layout: dict, args: argparse.Namespace) -> np.ndarray:
    """The oracle's pooled hidden [items, 2048]."""
    state = layout["state"]
    windows = [state + item for item in layout["items"]]
    width = max(map(len, windows))
    hidden_path = args.work_dir / "hidden-artifact.npy"
    if not hidden_path.exists():
        args.work_dir.mkdir(parents=True, exist_ok=True)
        ids = np.array([w + [w[-1]] * (width - len(w)) for w in windows], dtype=np.int32)
        np.save(args.work_dir / "ids.npy", ids)
        artifact_arms.forward(args.model, args.artifact, ["artifact"], args.work_dir,
                              args.work_dir, lora=lora_deltas(args.peft))
    hidden = np.load(hidden_path, mmap_mode="r")
    return np.stack([np.asarray(hidden[j, len(w) - 1], dtype=np.float64)
                     for j, w in enumerate(windows)])


def item_positions(layout: dict, args: argparse.Namespace, route: str) -> list[float]:
    """relL2 against the oracle of a route's hidden at every item position."""
    hidden = np.load(args.work_dir / "hidden-artifact.npy", mmap_mode="r")
    rows = served_rows(args.served, route)
    base = len(layout["state"])
    return [rel(rows[(j, base + r)], np.asarray(hidden[j, base + r], dtype=np.float64))
            for j, item in enumerate(layout["items"]) for r in range(len(item))]


def route_vectors(layout: dict, args: argparse.Namespace, route: str,
                  head: tuple[torch.Tensor, torch.Tensor, list[int]]) -> tuple[np.ndarray,
                                                                                np.ndarray]:
    """A route's pooled hidden [items, 2048] and head output [items, D]."""
    rows = served_rows(args.served, route)
    base = len(layout["state"])
    pooled = np.stack([rows[(j, base + len(item) - 1)].astype(np.float64)
                       for j, item in enumerate(layout["items"])])
    embedding_path = args.served / f"{route}.embedding.f32"
    if embedding_path.exists():
        outputs = np.fromfile(embedding_path, dtype=np.float32).reshape(len(pooled), -1)
    else:
        weight, bias, _ = head
        outputs = (torch.from_numpy(pooled) @ weight.t() + bias).numpy()
    return pooled, outputs.astype(np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--served", type=Path, required=True,
                        help="an embedding-runner directory")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--peft", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="ids.npy and the oracle's hidden-artifact.npy (reused when present)")
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    parser.add_argument("--gate", type=float, default=1.15,
                        help="largest route median relL2 as a multiple of the control's")
    args = parser.parse_args()
    layout = json.loads((args.served / "layout.json").read_text())
    head = load_head(args.head or args.peft / "embedding_head.safetensors")
    weight, bias, widths = head
    if weight.shape[0] != layout["dimensions"]:
        raise SystemExit(f"head D {weight.shape[0]} is not the runner's {layout['dimensions']}")
    truth_hidden = oracle_hidden(layout, args)
    truth = (torch.from_numpy(truth_hidden) @ weight.t() + bias).numpy()

    report: dict = {"items": len(layout["items"]), "widths": widths, "routes": {}}
    for route in ROUTES:
        pooled, outputs = route_vectors(layout, args, route, head)
        entry = {"item_rel": item_positions(layout, args, route),
                 "hidden_rel": [rel(p, t) for p, t in zip(pooled, truth_hidden)], "widths": {}}
        for width in widths:
            pairs = [(unit(o, width), unit(t, width)) for o, t in zip(outputs, truth)]
            entry["widths"][str(width)] = {"rel": [rel(a, b) for a, b in pairs],
                                           "cosine": [float(a @ b) for a, b in pairs]}
        report["routes"][route] = entry
        full = entry["widths"][str(widths[-1])]
        print(f"{route:8s} item positions relL2 med {np.median(entry['item_rel']):.4f} "
              f"(n={len(entry['item_rel'])})  pooled hidden med "
              f"{np.median(entry['hidden_rel']):.4f} "
              f"max {np.max(entry['hidden_rel']):.4f}  "
              + "  ".join(f"w{w} rel med {np.median(entry['widths'][str(w)]['rel']):.4f} "
                          f"cos min {np.min(entry['widths'][str(w)]['cosine']):.4f}"
                          for w in widths)
              + f"  (full cos med {np.median(full['cosine']):.4f})")

    failed = False
    control = report["routes"]["control"]
    report["gate"] = {}
    for route in (r for r in ROUTES if r != "control"):
        entry = report["routes"][route]
        for kind, served, floor in (
                ("items", entry["item_rel"], control["item_rel"]),
                ("embedding", entry["widths"][str(widths[-1])]["rel"],
                 control["widths"][str(widths[-1])]["rel"])):
            ratio = float(np.median(served) / np.median(floor))
            ok = ratio <= args.gate
            failed |= not ok
            report["gate"][f"{route}/{kind}"] = ratio
            print(f"gate {route:8s} {kind:10s} median / control {ratio:.3f} "
                  f"({'pass' if ok else 'FAIL'} at {args.gate})")
    (args.work_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
