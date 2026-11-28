"""Convert an Inkling 2 Mini PEFT directory to a BF16 adapter without base weights."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from tools.artifact.container import (
    RAW_BYTES_V1,
    ArtifactWriter,
    ResourceSpec,
    TensorSpec,
)
from tools.artifact.layouts import encode_direct
from tools.convert.common import embedding_head as embedding
from tools.convert.inkling2_mini import lora_inventory as inv


@dataclass(frozen=True)
class AdapterConfig:
    rank: int
    alpha: float
    use_rslora: bool
    sites: tuple[inv.Site, ...]
    layers: tuple[int, ...]

    @property
    def scale(self) -> float:
        return self.alpha / (math.sqrt(self.rank) if self.use_rslora else self.rank)


def load_adapter_config(adapter_dir: Path) -> AdapterConfig:
    raw = json.loads((adapter_dir / "adapter_config.json").read_text())
    if raw.get("peft_type") != "LORA" or raw.get("bias", "none") != "none":
        raise ValueError("Inkling requires peft_type='LORA' and bias='none'")
    for field in (
        "use_dora",
        "lora_bias",
        "use_qalora",
        "fan_in_fan_out",
        "modules_to_save",
        "trainable_token_indices",
        "target_parameters",
        "rank_pattern",
        "alpha_pattern",
        "layer_replication",
        "alora_invocation_tokens",
        "use_bdlora",
    ):
        if raw.get(field):
            raise ValueError(f"unsupported PEFT option {field}")
    rank = raw.get("r")
    if type(rank) is not int or rank not in inv.SUPPORTED_RANKS:
        raise ValueError(f"unsupported rank {rank!r}; expected one of {inv.SUPPORTED_RANKS}")
    alpha = raw.get("lora_alpha")
    if type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise ValueError("lora_alpha must be a finite number")
    rs = raw.get("use_rslora", False)
    if not isinstance(rs, bool):
        raise TypeError("use_rslora must be a boolean")

    modules = raw.get("target_modules")
    if not isinstance(modules, list) or not modules:
        raise ValueError("target_modules must be a nonempty list of checkpoint module names")
    selected = set()
    for module in modules:
        # PEFT list entries match a complete module name or a dot-delimited suffix.
        matches = [s for s in inv.SITES if s.module == module or s.module.endswith(f".{module}")]
        if not matches:
            raise ValueError(f"unregistered target module {module!r}")
        selected.update(matches)
    layers = raw.get("layers_to_transform")
    if layers is None:
        layers = list(range(inv.LAYERS))
    elif type(layers) is int:
        layers = [layers]
    if (
        not isinstance(layers, list)
        or not layers
        or any(type(i) is not int or not 0 <= i < inv.LAYERS for i in layers)
    ):
        raise ValueError(f"layers_to_transform must name stored layers 0..{inv.LAYERS - 1}")
    if raw.get("layers_pattern") not in (None, "layers", ["layers"]):
        raise ValueError("only the decoder 'layers' pattern is supported")
    return AdapterConfig(
        rank, alpha, rs, tuple(s for s in inv.SITES if s in selected), tuple(sorted(set(layers)))
    )


@dataclass(frozen=True)
class DecisionHead:
    tensors: dict[str, torch.Tensor]
    metadata: dict[str, object]


def load_decision_head(
    path: Path,
    description: str | None = None,
    release_date: str | None = None,
    temperature: float | None = None,
) -> DecisionHead:
    if path.name != "decision_head.safetensors":
        raise ValueError("--decision-head must name decision_head.safetensors")
    with safe_open(path, framework="pt") as handle:
        header = handle.metadata() or {}
        required = {
            "format": "systemone-pointer-head",
            "format_version": "1",
            "pointer_dim": str(inv.POINTER_DIM),
            "hidden_size": str(inv.HIDDEN),
            "readout": "final_norm",
            "escape": "kev-v1",
        }
        for key, value in required.items():
            if header.get(key) != value:
                raise ValueError(f"{path}: expected {key}={value!r}, got {header.get(key)!r}")
        scale = 1 / math.sqrt(inv.POINTER_DIM)
        if float(header.get("logit_scale", "nan")) != scale:
            raise ValueError("decision head logit_scale must be 1/sqrt(pointer_dim)")
        if json.loads(header.get("delimiters", "null")) != inv.DELIMITERS:
            raise ValueError("decision head delimiters do not match Inkling's five reserved tokens")
        if "delimiter_ids" in header and json.loads(header["delimiter_ids"]) != inv.DELIMITER_IDS:
            raise ValueError("decision head delimiter_ids do not match the Inkling vocabulary")
        if temperature is None:
            temperature = float(header.get("temperature", "nan"))
        # The runtime requires the JSON number to equal its FP32 value exactly.
        try:
            (temperature,) = struct.unpack("<f", struct.pack("<f", temperature))
        except OverflowError as exc:
            raise ValueError("decision temperature exceeds FP32 range") from exc
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("decision temperature must be a positive finite FP32 number")
        date = header.get("release_date") if release_date is None else release_date
        if not date:
            date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        if datetime.date.fromisoformat(date).isoformat() != date:
            raise ValueError(f"release_date must be YYYY-MM-DD, got {date!r}")

        if set(handle.keys()) != inv.HEAD_TENSORS.keys():
            raise ValueError(f"decision head requires exactly {sorted(inv.HEAD_TENSORS)}")
        tensors = {}
        for key, spec in inv.HEAD_TENSORS.items():
            t = handle.get_tensor(key)
            if tuple(t.shape) != spec.shape or t.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"decision head {key} must be FP32 or BF16 with shape {spec.shape}"
                )
            tensors[spec.name] = t.to(torch.bfloat16)
            if not torch.isfinite(tensors[spec.name]).all():
                raise ValueError(f"decision head {key} has a non-finite BF16 value")
    return DecisionHead(
        tensors,
        {
            "format": "ninfer-decision-head",
            "format_version": 1,
            "pointer_dim": inv.POINTER_DIM,
            "hidden_size": inv.HIDDEN,
            "logit_scale": scale,
            "temperature": temperature,
            "readout": "final_norm",
            "escape": "kev-v1",
            "delimiters": inv.DELIMITERS,
            "release_date": date,
            "base_model": header.get("base_model", ""),
            "description": header.get("description", "") if description is None else description,
        },
    )


def convert(
    adapter_dir: Path,
    out_path: Path,
    decision_head: DecisionHead | None = None,
    embedding_head: embedding.EmbeddingHead | None = None,
) -> dict:
    if decision_head is not None and embedding_head is not None:
        raise ValueError("an adapter carries a decision head or an embedding head, not both")
    config = load_adapter_config(adapter_dir)
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as handle:
        # Resolve only the pinned module paths, optionally wrapped by PEFT. Never match a leaf
        # in a different stack (e.g. DSpark), nor silently consume both spellings of one factor.
        sources = {}
        for key in sorted(handle.keys()):
            name = key.removeprefix("base_model.model.")
            if name in sources:
                raise ValueError(f"duplicate adapter factor {name}")
            sources[name] = key
        factors = []
        for layer in config.layers:
            for site in config.sites:
                for side, spec in zip("AB", site.factors(layer, config.rank), strict=True):
                    name = f"model.llm.layers.{layer}.{site.module}.lora_{side}.weight"
                    key = sources.pop(name, None)
                    if key is None:
                        raise ValueError(f"missing adapter factor {name}")
                    desc = handle.get_slice(key)
                    if tuple(desc.get_shape()) != spec.shape:
                        raise ValueError(f"{key}: shape {desc.get_shape()}, expected {spec.shape}")
                    if desc.get_dtype() not in ("F16", "BF16", "F32"):
                        raise ValueError(f"{key}: unsupported factor dtype {desc.get_dtype()}")
                    factors.append((key, spec, side))
        if sources:
            raise ValueError(f"unexpected adapter factor {next(iter(sources.values()))}")

        specs: list[TensorSpec | ResourceSpec] = [spec for _, spec, _ in factors]
        if decision_head is not None:
            metadata = json.dumps(
                decision_head.metadata, separators=(",", ":"), sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
            specs.extend(inv.HEAD_TENSORS.values())
            specs.append(ResourceSpec(inv.METADATA_OBJECT, RAW_BYTES_V1, len(metadata)))
        if embedding_head is not None:
            specs.extend(embedding_head.specs())
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # A rejected adapter must not leave a discoverable partial file in the pool directory.
        with TemporaryDirectory(dir=out_path.parent) as tmp:
            temp = Path(tmp) / "adapter"
            with ArtifactWriter(temp, inv.IDENTITY, specs) as writer:
                for key, spec, side in factors:
                    tensor = handle.get_tensor(key)
                    if side == "B":
                        tensor = tensor.float() * config.scale
                    tensor = tensor.to(torch.bfloat16)
                    if not torch.isfinite(tensor).all():
                        raise ValueError(f"{key}: non-finite BF16 factor after conversion")
                    writer.write(spec.name, encode_direct(tensor, "BF16"))
                if decision_head is not None:
                    for spec in inv.HEAD_TENSORS.values():
                        writer.write(
                            spec.name, encode_direct(decision_head.tensors[spec.name], "BF16")
                        )
                    writer.write(inv.METADATA_OBJECT, metadata)
                if embedding_head is not None:
                    for name, tensor in embedding_head.tensors.items():
                        writer.write(name, encode_direct(tensor, "BF16"))
                    writer.write(embedding.METADATA_OBJECT, embedding_head.metadata_bytes())
            temp.replace(out_path)
    report = {
        "identity": {"model_id": inv.IDENTITY.model_id, "weights_id": inv.IDENTITY.weights_id},
        "source": str(adapter_dir),
        "kind": "decision" if decision_head else "embedding" if embedding_head else "generative",
        "adapter": {
            "rank": config.rank,
            "lora_alpha": config.alpha,
            "use_rslora": config.use_rslora,
            "folded_scale": config.scale,
            "sites": [s.module for s in config.sites],
        },
        "decision": decision_head.metadata if decision_head else None,
        "embedding": embedding_head.metadata if embedding_head else None,
        "artifact": {"path": str(out_path), "bytes": out_path.stat().st_size},
    }
    out_path.with_suffix(out_path.suffix + ".conversion.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path, help="PEFT adapter directory")
    parser.add_argument("--out", required=True, type=Path, help="output .lora.ninfer file")
    parser.add_argument("--decision-head", type=Path, help="trainer's decision_head.safetensors")
    parser.add_argument(
        "--embedding-head", type=Path, help=f"trainer's {embedding.HEAD_FILE}; makes an embedding adapter"
    )
    parser.add_argument("--description", help="override the head's model-card description")
    parser.add_argument("--release-date", help="override the head's release date (YYYY-MM-DD)")
    parser.add_argument(
        "--temperature", type=float, help="override the calibrated decision temperature"
    )
    args = parser.parse_args()
    if args.decision_head is not None and args.embedding_head is not None:
        parser.error("--decision-head and --embedding-head are mutually exclusive")
    if args.decision_head is None and args.temperature is not None:
        parser.error("--temperature requires --decision-head")
    if args.decision_head is None and args.embedding_head is None and (
        args.description is not None or args.release_date is not None
    ):
        parser.error("--description and --release-date need --decision-head or --embedding-head")
    head = (
        load_decision_head(args.decision_head, args.description, args.release_date, args.temperature)
        if args.decision_head
        else None
    )
    embedding_head = (
        embedding.load_embedding_head(
            args.embedding_head,
            hidden=inv.HIDDEN,
            max_dim=inv.HIDDEN,
            pooling_token=inv.EMBEDDING_POOLING_TOKEN,
            description=args.description,
            release_date=args.release_date,
        )
        if args.embedding_head
        else None
    )
    report = convert(args.adapter, args.out, head, embedding_head)
    print(f"wrote {report['kind']} adapter {args.out} ({report['artifact']['bytes']} bytes)")


if __name__ == "__main__":
    main()
