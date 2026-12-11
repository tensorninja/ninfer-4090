"""Convert a trained PEFT LoRA adapter into a Qwen4-35B-A3B ``.ninfer`` adapter.

    python3 -m tools.convert.qwen4_35b_a3b.convert_lora \
        --adapter out/adapters/caveman --out models/adapters/caveman.lora.ninfer

No base checkpoint is needed: every shape is a registered constant in
:mod:`tools.convert.qwen4_35b_a3b.lora_inventory`.  The site set comes from the
complete ``lora_A``/``lora_B`` pairs the weights file stores, matched by dotted
module path against the served decoder modules.  A module that carries no site
(the indexer, PLE, routed experts, router, shared-expert gate, hyper-connection
maps, ``embed_tokens``, ``lm_head``, MTP, Vision) is rejected by name with the
reason, never dropped.

Three transforms happen here and nowhere else: ``alpha / r`` (or
``alpha / sqrt(r)`` under rsLoRA) is folded into ``B``; a rank below a
registered bank rank is zero-padded up to it; and ``q_proj`` is de-interleaved
into its query and gate row selections, which share one ``A``.  Everything is
stored as BF16.

``--decision-head <dir>/decision_head.safetensors`` makes a decision adapter
whose pointer head reads the final mixer's output (readout ``final_mixer``).
``--embedding-head <dir>/embedding_head.safetensors`` instead makes an embedding
adapter whose linear head reads the same output at each item's ``<|endoftext|>``
(:mod:`tools.convert.common.embedding_head`).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from tools.artifact import ArtifactIdentity, ArtifactWriter
from tools.artifact.container import TensorSpec as ArtifactTensorSpec
from tools.artifact.layouts import encode_direct
from tools.convert.common import conversion as family_conversion
from tools.convert.common import decision_head as decision
from tools.convert.common import embedding_head as embedding
from tools.convert.qwen4_35b_a3b import lora_inventory as inventory


TARGET_KEY = "qwen4_35b_a3b"

_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"

_KEY_PATTERN = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*?)layers\.(?P<layer>\d+)\.(?P<module>[A-Za-z0-9_.]+?)"
    r"\.lora_(?P<side>[AB])(?:\.(?P<adapter>[A-Za-z0-9_]+))?\.weight$"
)
# The decoder stack is the only one whose layers are served; MTP layers have their own prefix.
_TEXT_PREFIXES = re.compile(r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?$")
_PEFT_WRAPPER_PREFIX = "base_model.model."
_FACTOR_TAIL = re.compile(
    r"\.(?:lora_(?:embedding_)?[AB](?:\.[A-Za-z0-9_]+)?(?:\.weight)?|base_layer\.weight"
    r"|lora_magnitude_vector(?:\.[A-Za-z0-9_]+)?(?:\.weight)?)$"
)
_BASE_NAME = re.compile(r"(?<![a-z0-9])qwen4[._-]?35b[._-]a3b(?![a-z0-9])", re.IGNORECASE)
_RESIDUAL_BASE_INITS = ("pissa", "olora", "corda", "loftq")


class LoraConversionError(ValueError):
    """A trained adapter does not satisfy the registered adapter contract."""


def _reject(message: str) -> None:
    raise LoraConversionError(message)


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    rank: int
    storage_rank: int
    alpha: float
    scale: float
    use_rslora: bool
    target_modules: tuple[str, ...] | str | None
    base_model_name: str | None


def load_adapter_config(adapter_dir: Path) -> AdapterConfig:
    path = adapter_dir / _ADAPTER_CONFIG
    if not path.is_file():
        _reject(f"{path} is missing; --adapter must be a PEFT adapter directory")
    raw = json.loads(path.read_text())
    if raw.get("peft_type") != "LORA":
        _reject(f"peft_type {raw.get('peft_type')!r} is not supported; only 'LORA' converts")
    for name in ("use_dora", "use_qalora", "lora_bias", "fan_in_fan_out", "modules_to_save",
                 "trainable_token_indices", "target_parameters", "rank_pattern", "alpha_pattern",
                 "layers_to_transform", "layers_pattern", "layer_replication"):
        if raw.get(name):
            _reject(f"{name} is set to {raw[name]!r}; only plain uniform-rank LoRA over whole "
                    "decoder layers converts")
    init = raw.get("init_lora_weights", True)
    if isinstance(init, str) and init.lower().startswith(_RESIDUAL_BASE_INITS):
        _reject(f"init_lora_weights={init!r} corrects a modified base; convert the plain-LoRA "
                "adapter PEFT saves with path_initial_model_for_weight_conversion")
    if raw.get("bias", "none") != "none":
        _reject(f"bias={raw.get('bias')!r} is not supported; train with bias='none'")

    rank = raw.get("r")
    if type(rank) is not int:
        _reject(f"adapter rank r={rank!r} is not an integer")
    try:
        stored = inventory.storage_rank(rank)
    except ValueError as error:
        _reject(str(error))
    alpha = raw.get("lora_alpha")
    if type(alpha) not in (int, float):
        _reject(f"lora_alpha={alpha!r} is not a number")
    use_rslora = bool(raw.get("use_rslora", False))
    scale = float(alpha) / (rank**0.5 if use_rslora else rank)

    modules = raw.get("target_modules")
    if isinstance(modules, list) and all(isinstance(item, str) for item in modules):
        modules = tuple(sorted(modules))
    elif modules is not None and not isinstance(modules, str):
        _reject(f"target_modules={modules!r} is neither a string nor a list of names")

    base = raw.get("base_model_name_or_path") or None
    if base is not None:
        leaf = str(base).rstrip("/").rsplit("/", 1)[-1]
        if _BASE_NAME.search(leaf) is None:
            _reject(f"base_model_name_or_path {base!r} does not name a Qwen4-35B-A3B base")
    return AdapterConfig(rank, stored, float(alpha), scale, use_rslora, modules, base)


def _module_path(key: str) -> str:
    """The dotted module path a factor key belongs to, without the PEFT wrapper prefix."""

    return _FACTOR_TAIL.sub("", key).removeprefix(_PEFT_WRAPPER_PREFIX)


def _contains_parts(path: str, module: str) -> bool:
    parts, wanted = path.split("."), module.split(".")
    return any(parts[i : i + len(wanted)] == wanted for i in range(len(parts) - len(wanted) + 1))


def unserved_reason(path: str) -> str | None:
    """Why a module path carries no site, or None for a module that may carry one."""

    parts = path.split(".")
    if any(part in ("visual", "vision_tower", "vision_model", "vision") for part in parts):
        return "the Vision tower carries no adapter site"
    if "mtp" in parts:
        return "the MTP draft layer carries no adapter site"
    for module, reason in inventory.UNSERVED_MODULES:
        if _contains_parts(path, module):
            return reason
    return None


@dataclass(frozen=True, slots=True)
class ModuleFactors:
    path: str
    sides: dict[str, torch.Tensor] = field(default_factory=dict)


def parse_adapter_state(state: dict[str, torch.Tensor]) -> dict[tuple[int, str], ModuleFactors]:
    """Group ``lora_A``/``lora_B`` pairs by ``(layer, module)``; reject unserved modules."""

    magnitudes = sorted(key for key in state if "lora_magnitude_vector" in key)
    if magnitudes:
        _reject(f"the adapter stores DoRA magnitudes, for example {magnitudes[0]}; retrain "
                "without DoRA")
    unserved: dict[str, str] = {}
    for key in state:
        path = _module_path(key)
        reason = unserved_reason(path)
        if reason is not None:
            unserved.setdefault(path, reason)
    if unserved:
        listed = "; ".join(f"{path}: {reason}" for path, reason in sorted(unserved.items())[:4])
        _reject(f"the adapter trains {len(unserved)} modules NInfer serves no adapter for "
                f"({listed}). Retrain with target_modules limited to "
                f"{sorted({m.rsplit('.', 1)[-1] for m in inventory.SERVED_MODULES})}")

    entries: dict[tuple[int, str], ModuleFactors] = {}
    adapter_names: set[str | None] = set()
    unmatched: list[str] = []
    for key, value in state.items():
        match = _KEY_PATTERN.match(key)
        if match is None or _TEXT_PREFIXES.match(match.group("prefix")) is None:
            unmatched.append(key)
            continue
        layer = int(match.group("layer"))
        if layer >= inventory.LAYERS:
            _reject(f"{key} names layer {layer}; Qwen4-35B-A3B has {inventory.LAYERS} layers")
        module = match.group("module")
        if module not in inventory.SITES_BY_MODULE:
            _reject(f"adapter targets layer module {module!r}, which is not a served decoder "
                    f"linear of Qwen4-35B-A3B; served: {list(inventory.SERVED_MODULES)}")
        adapter_names.add(match.group("adapter"))
        if len(adapter_names) > 1:
            _reject("the adapter mixes PEFT adapter names; save one adapter per file")
        path = match.group("prefix").removeprefix(_PEFT_WRAPPER_PREFIX) + f"layers.{layer}.{module}"
        factors = entries.setdefault((layer, module), ModuleFactors(path=path))
        side = match.group("side")
        if side in factors.sides:
            _reject(f"layer {layer} module {module} stores its {side} factor twice")
        factors.sides[side] = value
    if unmatched:
        _reject(f"{len(unmatched)} adapter tensors name no decoder-layer module, for example "
                f"{sorted(unmatched)[:3]}")
    if not entries:
        _reject("the weights file stores no lora_A/lora_B pair")
    for (layer, module), factors in entries.items():
        missing = {"A", "B"} - set(factors.sides)
        if missing:
            _reject(f"layer {layer} module {module} is missing lora_{sorted(missing)[0]}")
    return entries


def resolve_sites(entries: dict[tuple[int, str], ModuleFactors], config: AdapterConfig
                  ) -> frozenset[str]:
    """The registered site set; every site must cover every layer of its group."""

    present: dict[str, set[int]] = {}
    for layer, module in entries:
        for site_key in inventory.SITES_BY_MODULE[module]:
            site = inventory.SITE_BY_KEY[site_key]
            if layer not in site.layers():
                _reject(f"layer {layer} has no {module}: site {site_key} lives on "
                        f"{site.layer_group} layers")
            present.setdefault(site_key, set()).add(layer)
    for site_key, layers in sorted(present.items()):
        expected = set(inventory.SITE_BY_KEY[site_key].layers())
        if layers != expected:
            _reject(f"site {site_key} covers {len(layers)} layers but its group has "
                    f"{len(expected)}; missing={sorted(expected - layers)[:6]}")
    if isinstance(config.target_modules, tuple):
        stray = sorted(
            factors.path for factors in entries.values()
            if not any(factors.path == t or factors.path.endswith("." + t)
                       for t in config.target_modules)
        )
        if stray:
            _reject(f"the weights file stores modules adapter_config target_modules "
                    f"{list(config.target_modules)} does not name, for example {stray[:3]}")
    return frozenset(present)


def build_site_tensors(entries: dict[tuple[int, str], ModuleFactors], layer: int,
                       site: inventory.LoraSiteSpec, config: AdapterConfig
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(A, B)`` of one site at the storage rank, scale folded, BF16."""

    sides = entries[(layer, site.hf_module)].sides
    a = sides["A"].to(torch.float32)
    b = sides["B"].to(torch.float32)
    if tuple(a.shape) != (config.rank, site.in_features):
        _reject(f"layer {layer} site {site.key}: lora_A has shape {tuple(a.shape)}, expected "
                f"{(config.rank, site.in_features)}")
    if tuple(b.shape) != (site.hf_out_features, config.rank):
        _reject(f"layer {layer} site {site.key}: lora_B has shape {tuple(b.shape)}, expected "
                f"{(site.hf_out_features, config.rank)}")
    if site.is_row_selection:
        b = b.reshape(site.hf_heads, site.hf_head_rows, config.rank)
        b = b[:, site.hf_row_begin : site.hf_row_end, :].reshape(site.out_features, config.rank)
    b = b * config.scale
    padded_a = torch.zeros(config.storage_rank, site.in_features, dtype=torch.bfloat16)
    padded_b = torch.zeros(site.out_features, config.storage_rank, dtype=torch.bfloat16)
    padded_a[: config.rank] = a.to(torch.bfloat16)
    padded_b[:, : config.rank] = b.to(torch.bfloat16)
    # The fused forms mask a column by zeroing its shrink operand, and 0 * Inf is NaN.
    for side, factor in (("lora_A", padded_a), ("lora_B", padded_b)):
        if not bool(torch.isfinite(factor).all()):
            _reject(f"layer {layer} site {site.key}: {side} holds a non-finite value after the "
                    "scale fold and BF16 cast")
    return padded_a, padded_b


def load_decision_head(path: Path, description: str | None = None,
                       release_date: str | None = None, temperature: float | None = None
                       ) -> decision.DecisionHead:
    try:
        return decision.load_decision_head(
            path,
            hidden=inventory.HIDDEN,
            readout=inventory.DECISION_READOUT,
            delimiters=inventory.DECISION_DELIMITERS,
            delimiter_ids=inventory.DECISION_DELIMITER_IDS,
            description=description,
            release_date=release_date,
            temperature=temperature,
        )
    except ValueError as error:
        _reject(str(error))


def load_embedding_head(path: Path, description: str | None = None,
                        release_date: str | None = None) -> embedding.EmbeddingHead:
    try:
        return embedding.load_embedding_head(
            path,
            hidden=inventory.HIDDEN,
            max_dim=inventory.HIDDEN,
            readout=inventory.EMBEDDING_READOUT,
            pooling_token=inventory.EMBEDDING_POOLING_TOKEN,
            description=description,
            release_date=release_date,
        )
    except ValueError as error:
        _reject(str(error))


def convert(adapter_dir: Path, out_path: Path,
            decision_head: decision.DecisionHead | None = None,
            embedding_head: embedding.EmbeddingHead | None = None) -> dict[str, object]:
    started = time.perf_counter()
    if decision_head is not None and embedding_head is not None:
        _reject("an adapter carries a decision head or an embedding head, not both")
    config = load_adapter_config(adapter_dir)
    weights = adapter_dir / _ADAPTER_WEIGHTS
    if not weights.is_file():
        _reject(f"{weights} is missing; only safetensors adapters convert")
    entries = parse_adapter_state(load_file(str(weights)))
    site_keys = resolve_sites(entries, config)

    specs = tuple(
        ArtifactTensorSpec(spec.name, spec.shape, spec.format, spec.layout)
        for spec in inventory.build_tensor_specs(config.storage_rank, site_keys)
    )
    if decision_head is not None:
        specs += decision_head.specs()
    if embedding_head is not None:
        specs += embedding_head.specs()
    identity = ArtifactIdentity(inventory.MODEL_ID, inventory.WEIGHTS_ID)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # A rejected adapter must not leave a discoverable partial file in the pool directory.
    with TemporaryDirectory(dir=out_path.parent) as scratch:
        temporary = Path(scratch) / "adapter"
        writer = ArtifactWriter(temporary, identity, specs)
        emitted: set[str] = set()
        for layer in range(inventory.LAYERS):
            for site in inventory.SITE_SPECS:
                if site.key not in site_keys or layer not in site.layers():
                    continue
                a, b = build_site_tensors(entries, layer, site, config)
                a_name = inventory.a_object_name(layer, site)
                if a_name not in emitted:
                    writer.write(a_name, encode_direct(a, "BF16"))
                    emitted.add(a_name)
                writer.write(inventory.b_object_name(layer, site), encode_direct(b, "BF16"))
        if decision_head is not None:
            for name, tensor in decision_head.tensors.items():
                writer.write(name, encode_direct(tensor, "BF16"))
            writer.write(decision.METADATA_OBJECT, decision_head.metadata_bytes())
        if embedding_head is not None:
            for name, tensor in embedding_head.tensors.items():
                writer.write(name, encode_direct(tensor, "BF16"))
            writer.write(embedding.METADATA_OBJECT, embedding_head.metadata_bytes())
        writer.finish()
        statistics = family_conversion.object_statistics(writer.objects)
        temporary.replace(out_path)

    report: dict[str, object] = {
        "identity": {"model_id": identity.model_id, "weights_id": identity.weights_id},
        "target_key": TARGET_KEY,
        "recipe_id": inventory.RECIPE_ID,
        "source": {"adapter_path": str(adapter_dir),
                   "base_model_name_or_path": config.base_model_name},
        "kind": ("decision" if decision_head is not None
                 else "embedding" if embedding_head is not None else "generative"),
        "adapter": {
            "rank": config.storage_rank,
            "trained_rank": config.rank,
            "lora_alpha": config.alpha,
            "use_rslora": config.use_rslora,
            "folded_scale": config.scale,
            "target_modules": (list(config.target_modules)
                               if isinstance(config.target_modules, tuple)
                               else config.target_modules),
            "sites": sorted(site_keys),
            "stored_parameters": inventory.parameter_count(config.storage_rank, site_keys),
            "trained_parameters": inventory.parameter_count(config.rank, site_keys),
        },
        "decision": (
            {**decision_head.metadata, "head_source": str(decision_head.source),
             "head_source_dtype": decision_head.source_dtype}
            if decision_head is not None else None
        ),
        "embedding": (
            {**embedding_head.metadata, "head_source": str(embedding_head.source)}
            if embedding_head is not None else None
        ),
        "converter": {
            "revision": family_conversion.converter_revision(Path(__file__).resolve().parents[3]),
            "environment": family_conversion.environment(torch.device("cpu")),
        },
        "objects": statistics,
        "elapsed_seconds": time.perf_counter() - started,
        "artifact": {"path": str(out_path), "bytes": out_path.stat().st_size},
    }
    out_path.with_suffix(out_path.suffix + ".conversion.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True, type=Path, help="PEFT adapter directory")
    parser.add_argument("--out", required=True, type=Path, help="output .lora.ninfer path")
    parser.add_argument("--decision-head", type=Path, default=None, metavar="PATH",
                        help=f"the trainer's {decision.HEAD_FILE}; makes a decision adapter")
    parser.add_argument("--embedding-head", type=Path, default=None, metavar="PATH",
                        help=f"the trainer's {embedding.HEAD_FILE}; makes an embedding adapter")
    parser.add_argument("--description", default=None,
                        help="model-card description (overrides the head's)")
    parser.add_argument("--release-date", default=None, metavar="YYYY-MM-DD",
                        help="model-card release date (default: the head's, else today in UTC)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="calibrated pointer temperature (overrides the head's)")
    args = parser.parse_args()
    if args.decision_head is not None and args.embedding_head is not None:
        parser.error("--decision-head and --embedding-head are mutually exclusive")
    has_head = args.decision_head is not None or args.embedding_head is not None
    if not has_head and (args.description is not None or args.release_date):
        parser.error("--description and --release-date need --decision-head or --embedding-head")
    if args.decision_head is None and args.temperature is not None:
        parser.error("--temperature needs --decision-head")
    head = (load_decision_head(args.decision_head, args.description, args.release_date,
                               args.temperature)
            if args.decision_head is not None else None)
    embedding_head = (load_embedding_head(args.embedding_head, args.description,
                                          args.release_date)
                      if args.embedding_head is not None else None)
    report = convert(args.adapter, args.out, head, embedding_head)
    adapter = report["adapter"]
    print(f"wrote {report['kind']} adapter {report['artifact']['path']} "
          f"({report['artifact']['bytes']} bytes)")
    padded = (f" (trained at {adapter['trained_rank']}, zero-padded)"
              if adapter["trained_rank"] != adapter["rank"] else "")
    print(f"  rank {adapter['rank']}{padded}  alpha {adapter['lora_alpha']}  "
          f"scale {adapter['folded_scale']}")
    print(f"  sites {', '.join(adapter['sites'])}")
    if embedding_head is not None:
        head_metadata = report["embedding"]
        print(f"  embedding adapter  D {head_metadata['embedding_dim']}  "
              f"widths {head_metadata['matryoshka_dims']}  "
              f"release {head_metadata['release_date']}")


if __name__ == "__main__":
    main()
