"""Next-token KLD and top-1 agreement of artifact weights against the FP32 checkpoint forward.

Canonical invocation::

    python -m tools.parity.qwen3_8_27b.weight_kld \
      --model /path/to/Qwen3.8-27B \
      --corpus /path/to/calibration-corpus.jsonl \
      --artifact old=/path/to/a.ninfer --artifact new=/path/to/b.ninfer \
      --out weight-kld.json

Scores the held-out windows that ``tools.convert.qwen3_8_27b.calibrate`` sets
aside from the same corpus, so the calibration data never overlaps the
evaluation.  Every stream runs the same layer-major reference forward
(``tools/reference/qwen3_8_27b/layer_major.py``):

- ``fp32``, the reference: the checkpoint's BF16 weights cast exactly to FP32,
  FP32 arithmetic throughout;
- ``bf16``, the floor: the checkpoint's weights with BF16 arithmetic;
- each artifact: its own decoded text objects (embedding, norms and output head
  included), every signed code times its stored scale in FP32, with FP32
  arithmetic, so the comparison with ``fp32`` isolates weight storage. It does
  not exercise production kernels, KV codecs, or activation quantization.

Every stream is scored as KL(fp32 || stream) and top-1 agreement over the
248,077-token domain, on two scopes: ``trained`` keeps the positions whose next
token lies in an assistant turn the chat template renders (``trained_positions``),
``all_tokens`` keeps every position. Both are reported overall and per domain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Sequence

import numpy as np
import torch

from tools.artifact.container import Artifact, TensorObject
from tools.artifact.layouts import decode_direct, dequantize_row_split
from tools.artifact.numeric import QuantFormat, get_format
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8_27b import calibrate, recipe
from tools.reference.qwen3_8_27b import layer_major
from tools.reference.qwen3_8_27b.config import CFG
from tools.reference.qwen3_8_27b.ops import linear


_LOGIT_TOKENS = 512
REFERENCE = "fp32"
FLOOR = "bf16"
# The role header ends the untrained prefix of an assistant turn; the turn's
# body through <|im_end|> is trained, except the prefilled <think> tag.
_ASSISTANT_TURN = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.DOTALL)
_THINK_OPEN = "<think>"


def decode_object(artifact: Artifact, name: str, device: torch.device) -> torch.Tensor:
    """One text object in FP32: quantized codes times their stored scales, or the direct value."""

    obj = artifact.find(name)
    if not isinstance(obj, TensorObject):
        raise ValueError(f"{name} is not a tensor object")
    if isinstance(get_format(obj.format), QuantFormat):
        return dequantize_row_split(
            artifact.payload(obj), obj.format, obj.shape, device, dtype=torch.float32
        )
    return decode_direct(artifact.payload(obj), obj.format, obj.shape, device).float()


def source_object(reader: ShardReader, name: str, device: torch.device) -> torch.Tensor:
    return recipe.materialize_recipe(recipe.RECIPES_BY_NAME[name], reader).to(device)


def _summary(kld: torch.Tensor, agree: torch.Tensor) -> dict[str, float | int]:
    return {
        "kld_mean": float(kld.mean()),
        "kld_p99": float(kld.quantile(0.99)),
        "top1": float(agree.mean()),
        "tokens": kld.numel(),
    }


def trained_positions(
    corpus_path: str | Path, tokenizer_dir: str | Path, ids: torch.Tensor
) -> torch.Tensor:
    """``[W,2048]`` bool: the logit at ``t`` predicts a token of an assistant turn's body.

    Renders every conversation with the checkpoint's chat template, marks the
    characters from the end of each ``<|im_start|>assistant\\n`` header through
    its ``<|im_end|>`` (the prefilled ``<think>`` tag excluded), labels each
    token by its first character, packs ids and labels exactly as
    ``calibrate.load_corpus`` packs the held-out windows, and requires the
    packed ids to equal ``ids`` token for token.
    """

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    documents: dict[str, list[tuple[str, list[int], list[bool]]]] = {}
    for line in Path(corpus_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = hashlib.sha256(
            json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        trained_chars = np.zeros(len(text) + 1, dtype=bool)
        for turn in _ASSISTANT_TURN.finditer(text):
            begin, end = turn.span(1)
            if text.startswith(_THINK_OPEN, begin):
                begin += len(_THINK_OPEN)
            trained_chars[begin:end] = True
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        labels = [bool(trained_chars[start]) for start, _ in encoded["offset_mapping"]]
        documents.setdefault(row["domain"], []).append((key, encoded["input_ids"], labels))

    windows, length = ids.shape
    packed_ids: list[int] = []
    packed_labels: list[bool] = []
    for domain in sorted(documents):
        eval_ids: list[int] = []
        eval_labels: list[bool] = []
        for _, tokens, labels in sorted(documents[domain], key=lambda item: item[0]):
            if len(eval_ids) >= calibrate.EVAL_WINDOWS * length:
                break
            eval_ids.extend(tokens)
            eval_labels.extend(labels)
        n = min(calibrate.EVAL_WINDOWS, len(eval_ids) // length)
        packed_ids.extend(eval_ids[: n * length])
        packed_labels.extend(eval_labels[: n * length])
    packed = torch.tensor(packed_ids, dtype=torch.long).reshape(-1, length)
    if packed.shape != ids.shape or not torch.equal(packed, ids.cpu().long()):
        raise ValueError("label rendering does not reproduce the scored windows")
    trained = torch.tensor(packed_labels).reshape(windows, length)
    # The logit at t predicts token t+1; the last position predicts nothing in-window.
    return torch.cat([trained[:, 1:], torch.zeros(windows, 1, dtype=torch.bool)], 1)


def measure(
    model_dir: str | Path,
    corpus_path: str | Path,
    artifacts: dict[str, Path],
    *,
    layers: int = CFG.layers,
    device: torch.device = torch.device("cuda"),
) -> dict[str, object]:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    corpus = calibrate.load_corpus(corpus_path, model_dir)
    domains = sorted(corpus.eval)
    ids = torch.cat([corpus.eval[d] for d in domains]).long().to(device)
    domain_of = np.repeat(np.array(domains), [corpus.eval[d].shape[0] for d in domains])
    trained = trained_positions(corpus_path, model_dir, ids)
    opened = {label: Artifact.open(path) for label, path in artifacts.items()}
    report: dict[str, object] = {
        "corpus": corpus.manifest,
        "reference": "FP32 arithmetic on the checkpoint's weights",
        "artifacts": {label: str(path) for label, path in artifacts.items()},
        "layers": [],
    }
    try:
        with ShardReader(model_dir) as reader, torch.no_grad():
            embedding = source_object(reader, "text/token_embedding", device)
            streams = {REFERENCE: embedding[ids].float(), FLOOR: embedding[ids]}
            del embedding
            for label, artifact in opened.items():
                streams[label] = decode_object(artifact, "text/token_embedding", device)[ids]
                torch.cuda.empty_cache()
            for layer in range(layers):
                started = time.perf_counter()
                names = layer_major.layer_object_names(layer)
                source = {name: source_object(reader, name, device) for name in names}
                layer_major.run_layer(source, layer, streams[FLOOR])
                source = {name: value.float() for name, value in source.items()}
                layer_major.run_layer(source, layer, streams[REFERENCE])
                del source
                for label, artifact in opened.items():
                    weights = {name: decode_object(artifact, name, device) for name in names}
                    layer_major.run_layer(weights, layer, streams[label])
                    del weights
                torch.cuda.empty_cache()
                reference = streams[REFERENCE]
                row = {"layer": layer, "seconds": round(time.perf_counter() - started, 1)}
                for label, stream in streams.items():
                    if label != REFERENCE:
                        row[label] = float((stream.float() - reference).norm() / reference.norm())
                report["layers"].append(row)
                print(json.dumps(row), flush=True)

            def head_of(label: str) -> tuple[torch.Tensor, torch.Tensor]:
                if label in opened:
                    return (decode_object(opened[label], "text/final_norm", device),
                            decode_object(opened[label], "text/output_head", device))
                norm = source_object(reader, "text/final_norm", device)
                head = source_object(reader, "text/output_head", device)
                return (norm.float(), head.float()) if label == REFERENCE else (norm, head)

            def logp(stream: torch.Tensor, norm: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
                hidden = layer_major.final_hidden(stream, norm)
                logits = linear(hidden, head, dtype=hidden.dtype)
                return torch.log_softmax(logits[:, : CFG.token_domain].float(), -1)

            reference_norm, reference_head = head_of(REFERENCE)
            results: dict[str, object] = {}
            for label in streams:
                if label == REFERENCE:
                    continue
                norm, head = head_of(label)
                kld, agree = [], []
                for window in range(ids.shape[0]):
                    for start in range(0, ids.shape[1], _LOGIT_TOKENS):
                        span = slice(start, start + _LOGIT_TOKENS)
                        ref = logp(streams[REFERENCE][window, span], reference_norm,
                                   reference_head)
                        cand = logp(streams[label][window, span], norm, head)
                        kld.append((ref.exp() * (ref - cand)).sum(-1).cpu())
                        agree.append((cand.argmax(-1) == ref.argmax(-1)).float().cpu())
                        del ref, cand
                del norm, head
                torch.cuda.empty_cache()
                kld_t = torch.cat(kld).reshape(ids.shape)
                agree_t = torch.cat(agree).reshape(ids.shape)
                scoped = {}
                for scope, keep in (("trained", trained), ("all_tokens", torch.ones_like(trained))):
                    rows = {"all": _summary(kld_t[keep], agree_t[keep])}
                    for d in domains:
                        mask = keep & torch.from_numpy(domain_of == d)[:, None]
                        rows[d] = _summary(kld_t[mask], agree_t[mask])
                    scoped[scope] = rows
                results[label] = scoped
            report["result"] = results
    finally:
        for artifact in opened.values():
            artifact.close()
    return report


def _artifact_argument(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or label in (REFERENCE, FLOOR):
        raise argparse.ArgumentTypeError("expected LABEL=PATH with a label other than fp32 or bf16")
    return label, Path(path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--artifact", required=True, action="append", type=_artifact_argument)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layers", type=int, default=CFG.layers, help="debug: stop early")
    args = parser.parse_args(argv)
    report = measure(args.model, args.corpus, dict(args.artifact), layers=args.layers)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for label, scoped in report["result"].items():
        for scope, rows in scoped.items():
            print(label, scope, json.dumps({d: {k: round(v, 5) if isinstance(v, float) else v
                                                for k, v in s.items()} for d, s in rows.items()}))


if __name__ == "__main__":
    main()
