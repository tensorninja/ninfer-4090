"""FP32 oracle forward on decoded storage: the storage arms of the Qwen4 quality qualification.

Every arm runs the U1 oracle modules in FP32, layer-streamed over the gate windows
(``ids.npy``), with some checkpoint tensors replaced by decoded stored values:

- ``artifact``: every quantized text object of ``--artifact`` (W8/Q4/Q5/Q6 row-split
  matrices, NL4 super-block matrices, the Q4 n-gram table records) decoded exactly in
  binary32, each signed code (or codebook entry times sub-scale) times its stored binary16
  scale. Unquantized objects equal the checkpoint (BF16, or
  an exact FP32 cast), so they come from the checkpoint.
- ``experts``: only the artifact's routed experts' gate/up and down are decoded.
- ``q6-down``: ``artifact`` with routed down of ``Q6_DOWN_LAYERS`` encoded Q6 by the
  converter's own encoder instead of the stored Q5 (a rejected candidate, Section 5.4 of
  the artifact reference).
- ``gguf:LABEL=FIRST.gguf``: every quantized tensor of a llama.cpp GGUF (all shards of
  ``FIRST``, the last one holding the n-gram table) decoded with gguf-py and mapped back
  onto the checkpoint tensors, undoing llama.cpp's merges and its GDN value-head
  reordering. Tensors the GGUF stores unquantized (F32/F16/BF16) come from the
  checkpoint. Each mapped tensor must lie within ``GGUF_MAX_RELATIVE_ERROR`` of its
  checkpoint tensor, which a misplaced row or column would exceed.

Each arm writes ``hidden-<label>.npy`` FP32 ``[W,L,2048]`` (the LM head's input) to
``--out`` and registers itself in ``arms.json`` there, so later runs add arms beside
earlier ones. ``quality.py --arms`` scores them through each arm's own head
(``arm_head``): the decoded artifact head for ``artifact`` and ``q6-down``, the checkpoint
head for ``experts``, the GGUF's decoded ``output.weight`` for a GGUF arm.

    python -m tools.parity.qwen4_35b_a3b.artifact_arms --artifact A.ninfer --out DIR \\
        [--arms artifact experts q6-down gguf:LABEL=FIRST.gguf ...]
"""

from __future__ import annotations

import argparse
import json
import os
from math import prod
from pathlib import Path
import re
import time

import numpy as np
import torch

from tools.artifact.container import Artifact
from tools.artifact.layouts import (
    decode_row_records,
    dequantize_row_split,
    dequantize_superblock,
)
from tools.artifact.numeric import QuantFormat, SuperBlockFormat, get_format
from tools.convert.common.inventory import Q6
from tools.convert.common.quantize import quantize_and_encode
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

DEFAULT_ARMS = ("artifact", "experts")
EXPERT_OBJECTS = ("moe/routed_gate_up", "moe/routed_down")
Q6_DOWN_LAYERS = tuple(range(32, 40))
DEFAULT_WORK_DIR = Path("/volume/work/qwen4/convert/quality")
GGUF_MAX_RELATIVE_ERROR = 0.25
TEXT = "model.language_model"


def _quantized(artifact: Artifact, name: str) -> bool:
    return isinstance(get_format(artifact.find(name).format), (QuantFormat, SuperBlockFormat))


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


def _to_sources(name: str, values: torch.Tensor) -> dict[str, torch.Tensor]:
    """Map one object's logical values back onto its checkpoint tensors."""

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


def decoded_sources(artifact: Artifact, name: str) -> dict[str, torch.Tensor]:
    """Decode one quantized object exactly and map it back onto its checkpoint tensors."""

    obj = artifact.find(name)
    decode = (
        dequantize_superblock
        if isinstance(get_format(obj.format), SuperBlockFormat)
        else dequantize_row_split
    )
    values = decode(artifact.payload(obj), obj.format, obj.shape, "cuda", dtype=torch.float32)
    return _to_sources(name, values)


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


class ArtifactArm:
    """Decoded artifact objects; ``experts_only`` limits them to the routed experts."""

    def __init__(self, label: str, artifact: Artifact, *, experts_only: bool = False,
                 q6_down_layers: tuple[int, ...] = ()) -> None:
        self.label = label
        self.artifact = artifact
        self.experts_only = experts_only
        self.q6_down = {f"text/layers/{i}/moe/routed_down" for i in q6_down_layers}

    def _selected(self, name: str) -> bool:
        if not name.startswith("text/") or name == inventory.PLE_TABLE_OBJECT:
            return False
        return not self.experts_only or name.endswith(EXPERT_OBJECTS)

    def sources(self, prefix: str, checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for item in recipe.DEVICE_RECIPE_SPECS:
            name = item.object_name
            if not self._selected(name) or not _quantized(self.artifact, name):
                continue
            names = [s.name for s in expression_sources(item.expression)]
            if not all(n.startswith(prefix + ".") for n in names):
                continue
            if name in self.q6_down:
                (source,) = names
                weight = checkpoint[source].reshape(self.artifact.find(name).shape)
                payload = quantize_and_encode(weight, Q6, device="cuda")
                values = dequantize_row_split(payload, Q6, tuple(weight.shape), "cuda",
                                              dtype=torch.float32)
                out |= _to_sources(name, values)
            else:
                out |= decoded_sources(self.artifact, name)
        return out

    def rows(self) -> torch.nn.Module | None:
        return None if self.experts_only else ArtifactRows(self.artifact)


# ----------------------------------------------------------------------------- GGUF


def gguf_shards(first: Path) -> list[Path]:
    """Every shard of a split GGUF named ``...-00001-of-0000N.gguf``, in order."""

    match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", first.name)
    if match is None:
        return [first]
    count = int(match.group(2))
    return [first.with_name(f"{match.group(1)}-{i:05d}-of-{count:05d}.gguf")
            for i in range(1, count + 1)]


def _reorder_v_heads(t: torch.Tensor, dim: int, outer: int, inner: int, head: int) -> torch.Tensor:
    """llama.cpp's ``_reorder_v_heads``: view ``dim`` as ``[outer, inner, head]``, swap the two."""

    shape = list(t.shape)
    dim %= len(shape)
    t = t.reshape(*shape[:dim], outer, inner, head, *shape[dim + 1:])
    return t.transpose(dim, dim + 1).reshape(shape)


class GgufArm:
    """A llama.cpp GGUF's quantized tensors, decoded with gguf-py, on the checkpoint's names."""

    def __init__(self, label: str, first: Path, config) -> None:
        from gguf import GGUFReader  # noqa: PLC0415

        self.label = label
        self.paths = gguf_shards(first)
        self.tensors = {}
        for path in self.paths:
            for tensor in GGUFReader(path).tensors:
                self.tensors[tensor.name] = tensor
        self.k_heads = config.linear_num_key_heads
        self.v_per_k = config.linear_num_value_heads // config.linear_num_key_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.weight_bytes = sum(int(t.n_bytes) for t in self.tensors.values())
        self.table_bytes = int(self.tensors["per_layer_token_embd.weight"].n_bytes)
        self.errors: dict[str, float] = {}

    def quantized(self, name: str) -> bool:
        from gguf import GGMLQuantizationType as T  # noqa: PLC0415

        return self.tensors[name].tensor_type not in (T.F32, T.F16, T.BF16)

    def decode(self, name: str) -> torch.Tensor:
        """FP32 on CUDA in PyTorch order (GGUF dimensions reversed)."""

        from gguf.quants import dequantize  # noqa: PLC0415

        tensor = self.tensors[name]
        values = dequantize(tensor.data, tensor.tensor_type)
        shape = tuple(int(d) for d in reversed(tensor.shape))
        return torch.from_numpy(np.ascontiguousarray(values).reshape(shape)).cuda()

    def _ungroup(self, t: torch.Tensor, dim: int, head: int) -> torch.Tensor:
        """Undo llama.cpp's grouped-to-tiled value-head order along ``dim``."""

        return _reorder_v_heads(t, dim, self.v_per_k, self.k_heads, head)

    def _layer(self, i: int, p: str) -> dict[str, torch.Tensor]:
        g = f"blk.{i}."
        out: dict[str, torch.Tensor] = {}

        def put(name: str, value: torch.Tensor) -> None:
            out[name] = value

        def take(gguf_name: str):
            return self.decode(gguf_name) if self.quantized(gguf_name) else None

        if g + "attn_qkv_gate.weight" in self.tensors:
            qkv_z = take(g + "attn_qkv_gate.weight")
            if qkv_z is not None:
                qk = 2 * self.k_heads * self.k_dim
                v_rows = self.k_heads * self.v_per_k * self.v_dim
                qkv = qkv_z[: qk + v_rows]
                put(p + ".linear_attn.in_proj_qkv.weight", torch.cat(
                    [qkv[:qk], self._ungroup(qkv[qk:], 0, self.v_dim)], 0))
                put(p + ".linear_attn.in_proj_z.weight",
                    self._ungroup(qkv_z[qk + v_rows:], 0, self.v_dim))
            beta_alpha = take(g + "ssm_beta_alpha.weight")
            if beta_alpha is not None:
                heads = self.k_heads * self.v_per_k
                put(p + ".linear_attn.in_proj_b.weight", self._ungroup(beta_alpha[:heads], 0, 1))
                put(p + ".linear_attn.in_proj_a.weight", self._ungroup(beta_alpha[heads:], 0, 1))
            out_proj = take(g + "ssm_out.weight")
            if out_proj is not None:
                put(p + ".linear_attn.out_proj.weight", self._ungroup(out_proj, 1, self.v_dim))
        else:
            for gguf_name, hf in (("attn_q", "q_proj"), ("attn_k", "k_proj"),
                                  ("attn_v", "v_proj"), ("attn_output", "o_proj")):
                value = take(g + gguf_name + ".weight")
                if value is not None:
                    put(f"{p}.self_attn.{hf}.weight", value)
        for gguf_name, hf in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            down_inject = take(f"{g}hc_{gguf_name}_down_inject.weight")
            if down_inject is not None:
                rank = down_inject.shape[0] - 4
                put(f"{p}.{hf}.input_mix_weight_down.weight", down_inject[:rank])
                put(f"{p}.{hf}.block_inject_weight.weight", down_inject[rank:])
            up = take(f"{g}hc_{gguf_name}_up.weight")
            if up is not None:
                put(f"{p}.{hf}.input_mix_weight_up.weight", up)
        gate, up = take(g + "ffn_gate_exps.weight"), take(g + "ffn_up_exps.weight")
        if gate is not None and up is not None:
            put(p + ".mlp.experts.gate_up_proj", torch.cat([gate, up], 1))
        down = take(g + "ffn_down_exps.weight")
        if down is not None:
            put(p + ".mlp.experts.down_proj", down)
        for gguf_name, hf in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            value = take(f"{g}ffn_{gguf_name}_shexp.weight")
            if value is not None:
                put(f"{p}.mlp.shared_expert.{hf}.weight", value)
        return out

    def sources(self, prefix: str, checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if prefix == TEXT + ".embed_tokens":
            out = {prefix + ".weight": self.decode("token_embd.weight")}
        elif prefix == TEXT + ".hyper_connection_mixer":
            out = {}
            for gguf_name, hf in (("output_hc_down", "input_mix_weight_down"),
                                  ("output_hc_up", "input_mix_weight_up")):
                if self.quantized(gguf_name + ".weight"):
                    out[f"{prefix}.{hf}.weight"] = self.decode(gguf_name + ".weight")
        else:
            out = self._layer(int(prefix.rsplit(".", 1)[1]), prefix)
        for name, value in out.items():
            reference = checkpoint[name].float()
            if value.shape != reference.shape:
                raise ValueError(f"{self.label} {name}: {tuple(value.shape)} != "
                                 f"{tuple(reference.shape)}")
            error = float((value - reference).norm() / reference.norm())
            if error > GGUF_MAX_RELATIVE_ERROR:
                raise ValueError(f"{self.label} {name}: relative error {error:.3f}, misplaced")
            self.errors[name] = error
        return out

    def rows(self) -> torch.nn.Module:
        return GgufRows(self.tensors["per_layer_token_embd.weight"])

    def head(self) -> torch.Tensor:
        return self.decode("output.weight")


class GgufRows(torch.nn.Module):
    """The n-gram table lookup from the GGUF's quantized ``per_layer_token_embd``."""

    def __init__(self, tensor) -> None:
        super().__init__()
        self.tensor = tensor
        self.width = int(tensor.shape[0])
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        from gguf.quants import dequantize  # noqa: PLC0415

        flat = ids.reshape(-1).cpu().numpy()
        unique, inverse = np.unique(flat, return_inverse=True)
        records = np.ascontiguousarray(self.tensor.data[unique])
        rows = torch.from_numpy(dequantize(records, self.tensor.tensor_type).reshape(-1, self.width))
        rows = rows.cuda()[torch.from_numpy(inverse).cuda()]
        return rows.reshape(*ids.shape, self.width).to(ids.device, torch.float32)


# ----------------------------------------------------------------------------- arms


def _apply(module: torch.nn.Module, prefix: str, tensors: dict[str, torch.Tensor]) -> None:
    for key, value in tensors.items():
        parameter = module.get_parameter(key[len(prefix) + 1 :])
        if parameter.shape != value.shape:
            raise ValueError(f"{key}: decoded {tuple(value.shape)} != {tuple(parameter.shape)}")
        parameter.data = value


def _parameters(module: torch.nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    return {f"{prefix}.{k}": p.data for k, p in module.named_parameters()}


def _arm_entry(spec: str, artifact_path: Path) -> dict[str, str]:
    if spec in ("artifact", "experts", "q6-down"):
        return {"label": spec, "kind": spec, "path": str(artifact_path)}
    kind, _, rest = spec.partition(":")
    label, separator, path = rest.partition("=")
    if kind != "gguf" or not separator or not label:
        raise ValueError(f"unknown arm {spec!r}: artifact|experts|q6-down|gguf:LABEL=FIRST.gguf")
    return {"label": label, "kind": "gguf", "path": path}


def arm_head(entry: dict[str, str]) -> torch.Tensor | None:
    """The arm's decoded output head, FP32 ``[248320,2048]`` on CUDA; ``None``: the checkpoint's."""

    if entry["kind"] == "experts":
        return None
    if entry["kind"] == "gguf":
        from gguf import GGUFReader  # noqa: PLC0415
        from gguf.quants import dequantize  # noqa: PLC0415

        for path in gguf_shards(Path(entry["path"])):
            for tensor in GGUFReader(path).tensors:
                if tensor.name == "output.weight":
                    values = dequantize(tensor.data, tensor.tensor_type)
                    shape = tuple(int(d) for d in reversed(tensor.shape))
                    return torch.from_numpy(np.ascontiguousarray(values).reshape(shape)).cuda()
        raise ValueError(f"{entry['path']} has no output.weight")
    with Artifact.open(Path(entry["path"])) as artifact:
        return decoded_sources(artifact, "text/output_head")["lm_head.weight"]


@torch.inference_mode()
def forward(model_dir: Path, artifact_path: Path, specs: list[str], work_dir: Path,
            out_dir: Path) -> None:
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
    entries = [_arm_entry(spec, artifact_path) for spec in specs]
    arms = {}
    for entry in entries:
        match entry["kind"]:
            case "artifact":
                arms[entry["label"]] = ArtifactArm(entry["label"], artifact)
            case "experts":
                arms[entry["label"]] = ArtifactArm(entry["label"], artifact, experts_only=True)
            case "q6-down":
                arms[entry["label"]] = ArtifactArm(entry["label"], artifact,
                                                   q6_down_layers=Q6_DOWN_LAYERS)
            case "gguf":
                arms[entry["label"]] = GgufArm(entry["label"], Path(entry["path"]), c)
    log = []

    def embedding(arm) -> list[torch.Tensor]:
        prefix = TEXT + ".embed_tokens"
        module = score.build(fp32, prefix, torch.nn.Embedding, c.vocab_size, c.hidden_size)
        _apply(module, prefix, arm.sources(prefix, _parameters(module, prefix)))
        out = [module(x).cpu() for x in ids]
        del module
        torch.cuda.empty_cache()
        return out

    embs = {label: embedding(arm) for label, arm in arms.items()}
    hs = {label: [e.repeat(1, 1, c.hc_count) for e in embs[label]] for label in arms}
    for i in range(c.num_hidden_layers):
        started = time.perf_counter()
        prefix = f"{TEXT}.layers.{i}"
        layer = score.build(fp32, prefix, q.Qwen4MoeTextDecoderLayer, c, i)
        original = _parameters(layer, prefix)
        for label, arm in arms.items():
            _apply(layer, prefix, arm.sources(prefix, original))
            if layer.ple is not None:
                emb = layer.ple.ple_embedding
                table = emb.ngram_embedding
                rows = arm.rows()
                if rows is not None:
                    emb.ngram_embedding = rows
            for j, x in enumerate(ids):
                inputs = score.decoder_inputs(c, rotary, embs[label][j].cuda(), x)
                hs[label][j] = layer(hs[label][j].cuda(), **inputs).cpu()
                del inputs
            if layer.ple is not None:
                emb.ngram_embedding = table
            for key, value in original.items():
                layer.get_parameter(key[len(prefix) + 1 :]).data = value
            torch.cuda.empty_cache()
        del layer, original
        row = {"layer": i, "seconds": round(time.perf_counter() - started, 1)}
        log.append(row)
        print(json.dumps(row), flush=True)

    prefix = TEXT + ".hyper_connection_mixer"
    for label, arm in arms.items():
        mixer = score.build(fp32, prefix, q.Qwen4MoeTextGatedResidual, c, use_combine=False)
        _apply(mixer, prefix, arm.sources(prefix, _parameters(mixer, prefix)))
        hidden = np.lib.format.open_memmap(
            out_dir / f"hidden-{label}.npy", mode="w+", dtype=np.float32,
            shape=(len(ids), ids[0].shape[1], c.hidden_size),
        )
        for j, h in enumerate(hs[label]):
            hidden[j] = mixer(h.cuda())[0].float().cpu().numpy()
        hidden.flush()
        del hidden, mixer

    meta_path = out_dir / "arms.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    registered = {e["label"]: e for e in meta.get("entries", [])}
    for entry in entries:
        arm = arms[entry["label"]]
        if isinstance(arm, GgufArm):
            entry = entry | {
                "weight_bytes": arm.weight_bytes,
                "table_bytes": arm.table_bytes,
                "max_relative_error": max(arm.errors.values()),
            }
        registered[entry["label"]] = entry | {"layers": log}
    meta = {"artifact": str(artifact_path), "entries": list(registered.values())}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS),
                        help="artifact | experts | q6-down | gguf:LABEL=FIRST.gguf")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    args = parser.parse_args()
    forward(args.model, args.artifact, args.arms, args.work_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
