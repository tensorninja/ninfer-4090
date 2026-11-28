"""Independent embedding reference for Inkling 2 Mini.

    python -m tools.reference.inkling2_mini.embedding \\
        --lora ADAPTER_DIR [--embedding-head ADAPTER_DIR/embedding_head.safetensors] \\
        --requests R.jsonl --out V.jsonl [--dtypes float64,float32] \\
        [--modes isolated,continuation,chunked,unbatched] [--chunk 256] [--batch-tokens 2048]

A request is a native `/v1/embeddings` body: `input` is a string, an array of strings, a
`{"content": [...]}` object or an array mixing both, whose parts are `{"type": "text"}` and
`{"type": "image_url"}` with an inline base64 data URL (`detail` is ignored); `instruction` is
optional and defaults to the head's `default_instruction`. Nothing here reads NInfer engine code,
a converted `.lora.ninfer`, or training code.

Layout (kev-v1 escape `<|name|>` -> `<¦name¦>` on all caller text, adjacent text parts of an item
coalesced):

    state = [<|message_system|>, <|content_text|>, instruction..., <|end_message|>]
            (omitted when the instruction is empty), then [<|message_user|>, <|content_text|>]
    item  = parts..., <|end_message|>, <|content_model_end_sampling|> (EOS 200006)

An image is `<|content_image|>` (200005) followed by `ceil(H/40) * ceil(W/40)` placeholders
(200054) whose rows are the FP32 Vision oracle's embeddings, rounded to BF16 in place of the token
embedding, as in `decision.py`.

Item `k` is the causal row `state + item_k`. Its readout is the final normalized hidden (BF16) at
the pooling token; the head is held as the serving artifact holds it (tensors rounded to BF16 once)
and `v = W h + b` is evaluated in FP64. The modes are `decision.py`'s split variation. Output: one
`ninfer-embedding-vectors` JSON line per request whose `runs` maps each `DTYPE/MODE` to the raw head
vectors `[item][D]`; `vectors` repeats the first run. Truncation and normalization are the
consumer's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from safetensors import safe_open

from .config import CFG, DEFAULT_CHECKPOINT
from .decision import (CELL, ESCAPE, IMAGE_MARKER, IMAGE_PAD, MODES, READOUT, Encoder, Job,
                       embedded_inputs, image_rgb, load_requests, run_jobs)

RESULT_FORMAT = "ninfer-embedding-vectors"
FORMAT_VERSION = 1
HEAD_FORMAT = "embedding-head"
HEAD_FORMAT_VERSION = "1"
POOLING_TOKEN = "<|content_model_end_sampling|>"
POOLING = 200006
SYSTEM_OPEN = ("<|message_system|>", "<|content_text|>")
SYSTEM_CLOSE = ("<|end_message|>",)
USER_OPEN = ("<|message_user|>", "<|content_text|>")
ITEM_CLOSE = ("<|end_message|>",)


@dataclass(frozen=True)
class EmbeddingHead:
    weight: torch.Tensor  # FP64 values of the BF16-rounded hand-off, [D, hidden]
    bias: torch.Tensor  # [D]
    matryoshka_dims: tuple[int, ...]
    default_instruction: str

    def project(self, hidden: torch.Tensor) -> list[float]:
        return (self.weight @ hidden.to("cpu", torch.float64) + self.bias).tolist()


def load_head(path: Path) -> EmbeddingHead:
    """Read and validate an `embedding_head.safetensors` hand-off file."""
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = dict(source.metadata() or {})
        tensors = {name: source.get_tensor(name) for name in source.keys()}
    if meta.get("format") != HEAD_FORMAT or meta.get("format_version") != HEAD_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {HEAD_FORMAT} v{HEAD_FORMAT_VERSION} file")
    dim = int(meta["embedding_dim"])
    checks = (("hidden_size", int(meta["hidden_size"]), CFG.hidden),
              ("readout", meta.get("readout"), READOUT), ("escape", meta.get("escape"), ESCAPE),
              ("pooling_token", meta.get("pooling_token"), POOLING_TOKEN))
    for name, actual, expected in checks:
        if actual != expected:
            raise ValueError(f"{path} {name} is {actual!r}, expected {expected!r}")
    if set(tensors) != {"weight", "bias"} or tuple(tensors["weight"].shape) != (dim, CFG.hidden) \
            or tuple(tensors["bias"].shape) != (dim,):
        raise ValueError(f"{path} must hold weight [{dim}, {CFG.hidden}] and bias [{dim}]")
    widths = tuple(int(width) for width in json.loads(meta["matryoshka_dims"]))
    if not widths or widths[-1] != dim or list(widths) != sorted(set(widths)):
        raise ValueError(f"{path} matryoshka_dims must ascend to embedding_dim {dim}")
    held = {name: t.to(torch.bfloat16).to(torch.float64) for name, t in tensors.items()}
    return EmbeddingHead(held["weight"], held["bias"], widths, meta["default_instruction"])


@dataclass
class Item:
    ids: list[int]
    # (item offset of the first placeholder, rows, cols, RGB8) per image, in order.
    images: list[tuple[int, int, int, np.ndarray]]


@dataclass
class Prepared:
    state: list[int]
    items: list[Item]

    @property
    def input_tokens(self) -> int:
        return len(self.state) + sum(len(item.ids) for item in self.items)


def item_parts(value: Any) -> list[list[str | dict]]:
    entries = value if isinstance(value, list) else [value]
    if not entries:
        raise ValueError("input holds no item")
    items = []
    for entry in entries:
        if isinstance(entry, str):
            items.append([entry])
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("content"), list):
            raise ValueError("an item is a string or a {content: [...]} object")
        parts: list[str | dict] = []
        for part in entry["content"]:
            if part.get("type") == "text":
                if parts and isinstance(parts[-1], str):
                    parts[-1] += part["text"]
                else:
                    parts.append(part["text"])
            elif part.get("type") == "image_url":
                url = part["image_url"]
                parts.append({"image_url": url["url"] if isinstance(url, dict) else url})
            else:
                raise ValueError("item parts are text or image_url")
        if not parts:
            raise ValueError("an item has no content")
        items.append(parts)
    return items


def prepare(value: dict, encode: Encoder, head: EmbeddingHead) -> Prepared:
    def named(names: Sequence[str]) -> list[int]:
        ids = [encode.tokenizer.token_to_id(name) for name in names]
        if any(token is None for token in ids):
            raise ValueError(f"the tokenizer lacks one of {names}")
        return ids

    if encode.tokenizer.token_to_id(POOLING_TOKEN) != POOLING:
        raise ValueError(f"{POOLING_TOKEN} is not token {POOLING} in this tokenizer")
    instruction = value.get("instruction")
    if instruction is None:
        instruction = head.default_instruction
    state = [*named(SYSTEM_OPEN), *encode(instruction), *named(SYSTEM_CLOSE)] if instruction else []
    state += named(USER_OPEN)
    items = []
    for parts in item_parts(value["input"]):
        ids: list[int] = []
        images = []
        for part in parts:
            if isinstance(part, str):
                ids += encode(part)
                continue
            rgb = image_rgb(part)
            rows, cols = math.ceil(rgb.shape[0] / CELL), math.ceil(rgb.shape[1] / CELL)
            ids.append(IMAGE_MARKER)
            images.append((len(ids), rows, cols, rgb))
            ids += [IMAGE_PAD] * (rows * cols)
        ids += [*named(ITEM_CLOSE), POOLING]
        items.append(Item(ids, images))
    return Prepared(state, items)


def evaluate(oracle, head: EmbeddingHead, requests: list[Prepared], mode: str, *, chunk: int,
             batch_tokens: int, vision: Callable[[np.ndarray], torch.Tensor]) -> list[list[list[float]]]:
    """Raw head vectors `[request][item][D]` under one evaluation mode."""
    device = oracle.device

    def row(request: Prepared, item: Item, with_state: bool) -> torch.Tensor:
        inputs = embedded_inputs(oracle, item.ids, item.images, vision)
        if not with_state:
            return inputs
        state = torch.tensor(request.state)
        if inputs.dim() == 1:
            return torch.cat([state, inputs])
        return torch.cat([oracle.embed(state.to(device)), inputs])

    jobs: list[tuple[int, Job]] = []
    if mode in ("isolated", "chunked", "unbatched"):
        for n, request in enumerate(requests):
            for item in request.items:
                jobs.append((n, Job(row(request, item, True),
                                    (len(request.state) + len(item.ids) - 1,))))
        run_jobs(oracle, [j for _, j in jobs], chunk if mode == "chunked" else None,
                 1 if mode == "unbatched" else batch_tokens)
    elif mode == "continuation":
        prefixes = [Job(torch.tensor(r.state), (), keep_state=True) for r in requests]
        run_jobs(oracle, prefixes, None, batch_tokens)
        for n, request in enumerate(requests):
            for item in request.items:
                jobs.append((n, Job(row(request, item, False), (len(item.ids) - 1,),
                                    start=prefixes[n].state)))
        run_jobs(oracle, [j for _, j in jobs], None, batch_tokens)
        del prefixes
    else:
        raise ValueError(f"unknown mode {mode!r}")
    results: list[list[list[float]]] = [[] for _ in requests]
    for n, job in jobs:
        results[n].append(head.project(job.hidden[-1]))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.reference.inkling2_mini.embedding",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--lora", type=Path, required=True, help="PEFT adapter directory")
    parser.add_argument("--embedding-head", type=Path,
                        help="default: LORA/embedding_head.safetensors")
    parser.add_argument("--requests", type=Path, required=True,
                        help="/v1/embeddings bodies, .json or .jsonl")
    parser.add_argument("--out", type=Path, required=True, help="JSONL, one line per request")
    parser.add_argument("--modes", default="isolated", help=f"comma list of {','.join(MODES)}")
    parser.add_argument("--dtypes", default="float64",
                        help="comma list of oracle compute dtypes: float64, float32")
    parser.add_argument("--chunk", type=int, default=256, help="tokens per call in chunked mode")
    parser.add_argument("--batch-tokens", type=int, default=2048,
                        help="tokens per forward_many call")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    modes = [m for m in args.modes.split(",") if m]
    if not modes or any(m not in MODES for m in modes):
        parser.error(f"--modes must list {', '.join(MODES)}")
    dtypes = [t for t in args.dtypes.split(",") if t]
    if not dtypes or any(t not in ("float64", "float32") for t in dtypes):
        parser.error("--dtypes must list float64 and/or float32")
    if args.chunk <= 0 or args.batch_tokens <= 0:
        parser.error("--chunk and --batch-tokens must be positive")
    try:
        head = load_head(args.embedding_head or args.lora / "embedding_head.safetensors")
        encode = Encoder(args.checkpoint)
        requests = [prepare(v, encode, head) for v in load_requests(args.requests)]
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))

    from .lora import LoraAdapter
    from .model import Oracle
    from .vision import vision_embeddings
    from .weights import Weights

    started = time.perf_counter()
    weights = Weights(args.checkpoint)
    lora = LoraAdapter(args.lora, weights.device)
    oracles = {t: Oracle(weights, getattr(torch, t), lora=lora) for t in dtypes}
    print(f"LOAD: {time.perf_counter() - started:.1f}s, "
          f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    cells: dict[tuple, torch.Tensor] = {}

    def vision(rgb: np.ndarray) -> torch.Tensor:
        key = (rgb.shape, hashlib.sha256(rgb.tobytes()).digest())
        if key not in cells:
            cells[key] = vision_embeddings(rgb, args.checkpoint, str(weights.device))
        return cells[key]

    items = sum(len(r.items) for r in requests)
    runs = [f"{t}/{m}" for t in dtypes for m in modes]
    results: dict[str, list[list[list[float]]]] = {}
    with torch.inference_mode():
        for run in runs:
            dtype, mode = run.split("/")
            started = time.perf_counter()
            results[run] = evaluate(oracles[dtype], head, requests, mode, chunk=args.chunk,
                                    batch_tokens=args.batch_tokens, vision=vision)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            print(f"RUN {run}: requests={len(requests)} items={items} seconds={seconds:.1f}",
                  flush=True)
    lines = []
    for n, request in enumerate(requests):
        lines.append(json.dumps({
            "format": RESULT_FORMAT, "format_version": FORMAT_VERSION,
            "state_tokens": len(request.state), "input_tokens": request.input_tokens,
            "images": [[[rows, cols] for _, rows, cols, _ in item.images]
                       for item in request.items],
            "vectors": results[runs[0]][n], "runs": {run: results[run][n] for run in runs}}))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
