"""FP32 oracle forward on the artifact's decoded weights: the storage half of the runtime gate.

Two arms run the U1 oracle modules in FP32, layer-streamed over the gate windows (``ids.npy``):

- ``artifact``: every quantized text object (W8/Q4/Q5/Q6 row-split matrices, the Q4 n-gram
  table records) is decoded exactly, each signed code times its stored binary16 scale in
  binary32. Unquantized objects equal the checkpoint (BF16, or an exact FP32 cast), so they
  come from the checkpoint.
- ``experts``: only the routed experts' gate/up and down are decoded; everything else is the
  checkpoint.

Each arm writes ``hidden-<arm>.npy`` FP32 ``[W,L,2048]`` (the LM head's input) to ``--out``.
``quality.py --arms`` scores them through the arm's own head: the decoded Q6 head for
``artifact``, the checkpoint head for ``experts``.

    python -m tools.parity.qwen4_35b_a3b.artifact_arms --artifact A.ninfer --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
from math import prod
from pathlib import Path
import time

import numpy as np
import torch

from tools.artifact.container import Artifact
from tools.artifact.layouts import decode_row_records, dequantize_row_split
from tools.artifact.numeric import QuantFormat, get_format
from tools.convert.common.recipe import (
    Cast,
    Concat,
    Reshape,
    Slice,
    SourceTensor,
    Transpose,
    expression_sources,
)
from tools.convert.qwen4_35b_a3b import inventory, recipe
from tools.convert.qwen4_35b_a3b.quality import _oracle

ARMS = ("artifact", "experts")
EXPERT_OBJECTS = ("moe/routed_gate_up", "moe/routed_down")
DEFAULT_WORK_DIR = Path("/volume/work/qwen4/convert/quality")


def _quantized(artifact: Artifact, name: str) -> bool:
    return isinstance(get_format(artifact.find(name).format), QuantFormat)


def _selected(arm: str, name: str) -> bool:
    if not name.startswith("text/") or name == inventory.PLE_TABLE_OBJECT:
        return False
    return arm == "artifact" or name.endswith(EXPERT_OBJECTS)


def _indices(expression, bases: dict[str, int]) -> torch.Tensor:
    """The global source-element index of every element of ``expression``."""

    match expression:
        case SourceTensor(name=name, shape=shape):
            return torch.arange(bases[name], bases[name] + prod(shape)).reshape(shape)
        case Slice(source=source, axis=axis, begin=begin, end=end):
            return _indices(source, bases).narrow(axis, begin, end - begin)
        case Reshape(source=source, shape=shape):
            return _indices(source, bases).reshape(shape)
        case Transpose(source=source, axes=axes):
            return _indices(source, bases).permute(axes)
        case Concat(sources=sources, axis=axis):
            return torch.cat([_indices(s, bases) for s in sources], axis)
        case Cast(source=source):
            return _indices(source, bases)
    raise TypeError(f"unsupported recipe expression {type(expression).__name__}")


def decoded_sources(artifact: Artifact, name: str) -> dict[str, torch.Tensor]:
    """Decode one quantized object exactly and map it back onto its checkpoint tensors."""

    obj = artifact.find(name)
    values = dequantize_row_split(
        artifact.payload(obj), obj.format, obj.shape, "cuda", dtype=torch.float32
    )
    expression = recipe.DEVICE_RECIPES_BY_NAME[name].expression
    if isinstance(expression, Reshape) and isinstance(expression.source, SourceTensor):
        expression = expression.source
    if isinstance(expression, SourceTensor):
        return {expression.name: values.reshape(expression.shape)}
    sources = {s.name: s.shape for s in expression_sources(expression)}
    bases, total = {}, 0
    for source_name, shape in sources.items():
        bases[source_name] = total
        total += prod(shape)
    index = _indices(expression, bases).reshape(-1).cuda()
    if index.numel() != total or torch.unique(index).numel() != total:
        raise ValueError(f"{name} does not cover its sources exactly once")
    flat = torch.empty(total, dtype=torch.float32, device="cuda")
    flat[index] = values.reshape(-1)
    return {
        source_name: flat[bases[source_name] : bases[source_name] + prod(shape)].reshape(shape)
        for source_name, shape in sources.items()
    }


def module_sources(artifact: Artifact, arm: str, prefix: str) -> dict[str, torch.Tensor]:
    """Decoded tensors of one oracle module, keyed by checkpoint name."""

    out: dict[str, torch.Tensor] = {}
    for item in recipe.DEVICE_RECIPE_SPECS:
        name = item.object_name
        if not _selected(arm, name) or not _quantized(artifact, name):
            continue
        names = [s.name for s in expression_sources(item.expression)]
        if all(n.startswith(prefix + ".") for n in names):
            out |= decoded_sources(artifact, name)
    return out


class ArtifactRows(torch.nn.Module):
    """The n-gram table lookup from the artifact's row records, decoded exactly in FP32."""

    def __init__(self, artifact: Artifact) -> None:
        super().__init__()
        obj = artifact.find(inventory.PLE_TABLE_OBJECT)
        self.format = obj.format
        rows, self.width = obj.shape
        self.records = np.frombuffer(artifact.payload(obj), dtype=np.uint8).reshape(rows, -1)
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        unique, inverse = np.unique(flat, return_inverse=True)
        payload = torch.from_numpy(np.ascontiguousarray(self.records[unique]).reshape(-1))
        codes, scales = decode_row_records(payload, self.format, (len(unique), self.width), "cuda")
        rows = codes.reshape(len(unique), scales.shape[1], -1).float() * scales.float()[..., None]
        rows = rows.reshape(len(unique), self.width)[torch.from_numpy(inverse).cuda()]
        return rows.reshape(*ids.shape, self.width).to(ids.device, torch.float32)


def _apply(module: torch.nn.Module, prefix: str, tensors: dict[str, torch.Tensor]) -> None:
    for key, value in tensors.items():
        parameter = module.get_parameter(key[len(prefix) + 1 :])
        if parameter.shape != value.shape:
            raise ValueError(f"{key}: decoded {tuple(value.shape)} != {tuple(parameter.shape)}")
        parameter.data = value


def decoded_head(artifact_path: Path) -> torch.Tensor:
    """The artifact's Q6 output head, decoded exactly: FP32 ``[248320,2048]`` on the GPU."""

    with Artifact.open(artifact_path) as artifact:
        return decoded_sources(artifact, "text/output_head")["lm_head.weight"]


@torch.inference_mode()
def forward(model_dir: Path, artifact_path: Path, work_dir: Path, out_dir: Path) -> None:
    score, checkpoint = _oracle()
    q = score.q
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [torch.from_numpy(w)[None].long().cuda() for w in np.load(work_dir / "ids.npy")]
    c = score.config(model_dir, len(inventory.TEXT_LAYERS))
    fp32 = checkpoint.Checkpoint(model_dir, torch.float32)
    rotary = q.Qwen4MoeTextRotaryEmbedding(c).cuda()
    artifact = Artifact.open(artifact_path)
    log = []

    def embedding(arm: str) -> list[torch.Tensor]:
        prefix = score.TEXT + ".embed_tokens"
        module = score.build(fp32, prefix, torch.nn.Embedding, c.vocab_size, c.hidden_size)
        _apply(module, prefix, module_sources(artifact, arm, prefix))
        out = [module(x).cpu() for x in ids]
        del module
        return out

    embs = {arm: embedding(arm) for arm in ARMS}
    hs = {arm: [e.repeat(1, 1, c.hc_count) for e in embs[arm]] for arm in ARMS}
    for i in range(c.num_hidden_layers):
        started = time.perf_counter()
        prefix = f"{score.TEXT}.layers.{i}"
        layer = score.build(fp32, prefix, q.Qwen4MoeTextDecoderLayer, c, i)
        original = {k: p.data for k, p in layer.named_parameters()}
        for arm in ARMS:
            decoded = module_sources(artifact, arm, prefix)
            _apply(layer, prefix, decoded)
            if layer.ple is not None:
                emb = layer.ple.ple_embedding
                table = emb.ngram_embedding
                if arm == "artifact":
                    emb.ngram_embedding = ArtifactRows(artifact)
            for j, x in enumerate(ids):
                inputs = score.decoder_inputs(c, rotary, embs[arm][j].cuda(), x)
                hs[arm][j] = layer(hs[arm][j].cuda(), **inputs).cpu()
                del inputs
            if layer.ple is not None:
                emb.ngram_embedding = table
            for k, p in layer.named_parameters():
                p.data = original[k]
            del decoded
            torch.cuda.empty_cache()
        del layer, original
        row = {"layer": i, "seconds": round(time.perf_counter() - started, 1)}
        log.append(row)
        print(json.dumps(row), flush=True)

    prefix = score.TEXT + ".hyper_connection_mixer"
    for arm in ARMS:
        mixer = score.build(fp32, prefix, q.Qwen4MoeTextGatedResidual, c, use_combine=False)
        _apply(mixer, prefix, module_sources(artifact, arm, prefix))
        hidden = np.lib.format.open_memmap(
            out_dir / f"hidden-{arm}.npy", mode="w+", dtype=np.float32,
            shape=(len(ids), ids[0].shape[1], c.hidden_size),
        )
        for j, h in enumerate(hs[arm]):
            hidden[j] = mixer(h.cuda())[0].float().cpu().numpy()
        hidden.flush()
        del hidden, mixer
    meta = {"arms": list(ARMS), "artifact": str(artifact_path), "layers": log}
    (out_dir / "arms.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    args = parser.parse_args()
    forward(args.model, args.artifact, args.work_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
