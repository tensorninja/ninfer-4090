"""Row-form embedding reference for the Qwen3.8-27B target.

    python3 -m tools.reference.qwen3_8_27b.embedding \
        --weights models/qwen3_8_27b.ninfer --lora <peft_dir> \
        --embedding-head <peft_dir>/embedding_head.safetensors \
        --requests requests.jsonl --out vectors.jsonl

A request is a native `/v1/embeddings` body: `input` is a string, an array of strings, a
`{"content": [...]}` object or an array mixing both, whose parts are `{"type": "text"}` and
`{"type": "image_url"}` with a base64 data URL; `instruction` is optional and defaults to the head's
`default_instruction`. The token layout is built here from the artifact's library tokenizer and
processor, not taken from the engine:

    state  = [<|im_start|>system\\n, instruction, <|im_end|>\\n]  (omitted when empty)
             + <|im_start|>user\\n
    item   = parts..., <|im_end|>, <|endoftext|>

Texts are escaped as for decisions (`<|name|>` becomes `<¦name¦>`) and adjacent text parts of an
item coalesce. An image renders `<|vision_start|>`, its pads and `<|vision_end|>`; an item's
three-axis positions start at `state_tokens` and advance past each image grid's maximum.

The state is prefilled once and snapshotted; every item is prefilled from a restore of that
snapshot, so it sees exactly the state and itself. Its readout is the final-norm hidden state (BF16)
at the pooling token, and the head is applied as the engine holds it: the hand-off tensors are
rounded to BF16 once and `v = W h + b` is evaluated in FP64. Each output line holds the raw head
vectors at full width; truncation and normalization are the consumer's.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open

from tools.reference.qwen3_8.common.frontend import Frontend, prepare_decision_image
from tools.reference.qwen3_8.common.multimodal import MultimodalBatch, build_mrope_positions

from .bindings import ArtifactBinding
from .cli import parse_bytes
from .config import CFG
from .decision import IMAGE_PAD, VISION_END, VISION_START, Branch, PreparedDecision, readouts
from .model import COMPILED_CODEC_MIN_TOKENS, RefModel

RESULT_FORMAT = "ninfer-embedding-vectors"
FORMAT_VERSION = 1
HEAD_FORMAT = "embedding-head"
HEAD_FORMAT_VERSION = "1"
READOUT = "final_norm"
POOLING_TOKEN = "<|endoftext|>"

SYSTEM_OPEN = "<|im_start|>system\n"
SYSTEM_CLOSE = "<|im_end|>\n"
USER_OPEN = "<|im_start|>user\n"
ITEM_CLOSE = "<|im_end|>"


@dataclass(frozen=True, slots=True)
class EmbeddingHead:
    weight: torch.Tensor  # FP64 [D, hidden] of the BF16-rounded hand-off
    bias: torch.Tensor  # FP64 [D]
    matryoshka_dims: tuple[int, ...]
    default_instruction: str

    def project(self, hidden: torch.Tensor) -> list[float]:
        return (self.weight @ hidden.to("cpu", torch.float64) + self.bias).tolist()


def load_head(path: str | Path) -> EmbeddingHead:
    """Read and validate the trainer's `embedding_head.safetensors` hand-off."""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        header = dict(source.metadata() or {})
        tensors = {key: source.get_tensor(key) for key in source.keys()}
    if header.get("format") != HEAD_FORMAT or header.get("format_version") != HEAD_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {HEAD_FORMAT} version {HEAD_FORMAT_VERSION} file")
    dim = int(header["embedding_dim"])
    if (int(header["hidden_size"]) != CFG.hidden or header.get("readout") != READOUT
            or header.get("pooling_token") != POOLING_TOKEN):
        raise ValueError(f"{path} does not describe a Qwen3.8-27B final-norm {POOLING_TOKEN} head")
    if set(tensors) != {"weight", "bias"} or tuple(tensors["weight"].shape) != (dim, CFG.hidden) \
            or tuple(tensors["bias"].shape) != (dim,):
        raise ValueError(f"{path} must hold weight [{dim}, {CFG.hidden}] and bias [{dim}]")
    widths = tuple(int(width) for width in json.loads(header["matryoshka_dims"]))
    if not widths or widths[-1] != dim or list(widths) != sorted(set(widths)):
        raise ValueError(f"{path} matryoshka_dims must ascend to embedding_dim {dim}")
    exact = {name: tensor.to(torch.bfloat16).to(torch.float64) for name, tensor in tensors.items()}
    return EmbeddingHead(exact["weight"], exact["bias"], widths, header["default_instruction"])


def items_of(value: Any) -> list[list[str | dict[str, Any]]]:
    """Each item's parts: text strings (adjacent ones coalesced) and image_url parts."""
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
        parts: list[str | dict[str, Any]] = []
        for part in entry["content"]:
            if part["type"] == "text":
                if parts and isinstance(parts[-1], str):
                    parts[-1] += part["text"]
                else:
                    parts.append(part["text"])
            elif part["type"] == "image_url":
                parts.append(part)
            else:
                raise ValueError("item parts are text or image_url")
        if not parts:
            raise ValueError("an item has no content")
        items.append(parts)
    return items


def prepare(value: dict[str, Any], frontend: Frontend, head: EmbeddingHead) -> PreparedDecision:
    tokenizer = frontend.tokenizer

    def framing(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    def encode(text: str) -> list[int]:
        if not text:
            return []
        return framing(re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", text))

    instruction = value.get("instruction")
    if instruction is None:
        instruction = head.default_instruction
    tokens = framing(SYSTEM_OPEN) + encode(instruction) + framing(SYSTEM_CLOSE) if instruction \
        else []
    tokens += framing(USER_OPEN)
    state_tokens = len(tokens)
    pooling = framing(POOLING_TOKEN)
    if len(pooling) != 1:
        raise ValueError(f"{POOLING_TOKEN} is not one token")

    branches = []
    tape_types: list[int] = []
    tape_positions: list[torch.Tensor] = []
    pixels: list[torch.Tensor] = []
    grids: list[torch.Tensor] = []
    for parts in items_of(value["input"]):
        begin = len(tokens)
        types: list[int] = []
        first_grid = len(grids)
        for part in parts:
            if isinstance(part, str):
                ids = encode(part)
                tokens.extend(ids)
                types.extend([0] * len(ids))
                continue
            url = part["image_url"]["url"] if isinstance(part["image_url"], dict) \
                else part["image_url"]
            header, separator, payload = url.partition(",")
            if not url.startswith("data:image/") or not separator or not header.endswith(";base64"):
                raise ValueError("reference images must be base64 image data URLs")
            image = prepare_decision_image(
                frontend.processor.image_processor, base64.b64decode(payload, validate=True),
                part.get("detail") or (part["image_url"].get("detail")
                                       if isinstance(part["image_url"], dict) else None))
            grid = image["image_grid_thw"].cpu()
            count = int(grid.prod().item()) // 4
            tokens.extend([VISION_START, *([IMAGE_PAD] * count), VISION_END])
            types.extend([0, *([1] * count), 0])
            pixels.append(image["pixel_values"].cpu())
            grids.append(grid)
        tail = framing(ITEM_CLOSE) + pooling
        tokens.extend(tail)
        types.extend([0] * len(tail))
        own = grids[first_grid:]
        positions, _ = build_mrope_positions(torch.tensor(types, dtype=torch.long),
                                             torch.cat(own) if own else None, None)
        tape_types.extend(types)
        tape_positions.append(positions + state_tokens)
        branches.append(Branch(begin, len(tokens) - begin, ()))
    branch_batch = None
    if grids:
        branch_batch = MultimodalBatch(
            torch.tensor(tokens[state_tokens:], dtype=torch.long),
            torch.tensor(tape_types, dtype=torch.long), torch.cat(tape_positions, dim=1), 0,
            torch.cat(pixels), torch.cat(grids), None, None,
        )
    return PreparedDecision(tokens, state_tokens, tuple(branches), None, branch_batch)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="Qwen3.8-27B .ninfer artifact")
    parser.add_argument("--lora", required=True, help="PEFT directory of the embedding adapter")
    parser.add_argument("--embedding-head", required=True,
                        help="the trainer's embedding_head.safetensors")
    parser.add_argument("--requests", required=True, help="native /v1/embeddings bodies, JSONL")
    parser.add_argument("--out", required=True, help=f"{RESULT_FORMAT} JSONL, one line per request")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory", default="auto")
    parser.add_argument("--headroom", default="2GiB")
    parser.add_argument("--prefill-chunk", type=int, default=CFG.prefill_chunk)
    parser.add_argument("--kv-dtype", choices=("bf16", "int8"), default="bf16")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if Path(args.weights).suffix != ".ninfer":
        parser.error("--weights must name a .ninfer artifact")
    try:
        memory_bytes = parse_bytes(args.gpu_memory)
        headroom_bytes = parse_bytes(args.headroom)
        head = load_head(args.embedding_head)
        bodies = [json.loads(line) for line in
                  Path(args.requests).read_text(encoding="utf-8").splitlines() if line.strip()]
        with ArtifactBinding.open(args.weights) as binding:
            frontend = Frontend(binding)
            requests = [prepare(body, frontend, head) for body in bodies]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if not requests:
        parser.error("--requests holds no request")

    calls = sum(-(-span // args.prefill_chunk) for request in requests
                for span in (request.state_tokens, *(b.length for b in request.branches)))
    lines = []
    with RefModel(args.weights, device=args.device, memory_bytes=memory_bytes,
                  headroom_bytes=headroom_bytes, kv_dtype=args.kv_dtype,
                  prefill_chunk=args.prefill_chunk,
                  compile_codec=calls >= COMPILED_CODEC_MIN_TOKENS,
                  lora=args.lora) as model, torch.inference_mode():
        if not any(request.branch_batch is not None for request in requests):
            model.prepare(max(request.capacity for request in requests))
        for index, request in enumerate(requests):
            started = time.perf_counter()
            vectors = [head.project(rows[-1]) for rows in readouts(model, request)]
            print(f"EMBEDDING {index}: state_tokens={request.state_tokens} "
                  f"items={len(vectors)} tokens={len(request.tokens)} "
                  f"seconds={time.perf_counter() - started:.3f}", flush=True)
            lines.append(json.dumps({
                "format": RESULT_FORMAT, "format_version": FORMAT_VERSION,
                "input_tokens": len(request.tokens), "state_tokens": request.state_tokens,
                "kv_dtype": args.kv_dtype, "prefill_chunk": args.prefill_chunk,
                "vectors": vectors}))
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
