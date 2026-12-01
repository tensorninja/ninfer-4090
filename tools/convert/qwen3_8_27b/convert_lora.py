"""Convert a trained PEFT LoRA adapter into a Qwen3.8-27B ``.ninfer`` adapter.

    python3 -m tools.convert.qwen3_8_27b.convert_lora \
        --adapter out/adapters/math --out models/adapters/math.lora.ninfer

The conversion needs no base checkpoint: a LoRA ``A``/``B`` pair is independent
of the weights it corrects, and every shape this target accepts is a registered
constant in :mod:`tools.convert.qwen3_8_27b.lora_inventory`.

The site set comes from the complete ``lora_A``/``lora_B`` pairs the weights
file holds, matched by their dotted module path against the pinned text-layer
inventory and the two vocabulary modules ``lm_head`` and ``embed_tokens``.
``target_modules`` may be a list of leaf or dotted names, a regex string or
``"all-linear"``.  The converter records it and cross-checks a list against the
stored pairs, and ``"all-linear"`` against the absence of vocabulary factors,
but its form never decides the site set.  The frozen ``base_layer.weight`` copy
PEFT saves beside a targeted vocabulary module is shape-checked and skipped.

Four transforms happen here and nowhere else:

* ``alpha / r`` (or ``alpha / sqrt(r)`` under rsLoRA) is folded into ``B``, so
  the engine carries no scale and the artifact is self-contained;
* a rank below a registered bank rank is zero-padded up to it (``A`` gains zero
  rows and ``B`` zero columns), which leaves ``B @ A`` exactly unchanged;
* the fused query/gate attention parent is de-interleaved into its two row
  selections, which is exact because ``delta = B @ A`` makes a row slice of
  ``B`` a row slice of ``delta``;
* everything is materialised as BF16, the only numeric format an adapter uses.

The converter rejects, with the reason, an adapter that targets a module NInfer
does not serve or a vision-tower or MTP module, or that carries DoRA
magnitudes, a fully trained module copy (``modules_to_save``), a rank above
the served maximum or a base other than Qwen3.8-27B.  It never drops such a
module silently.

``--zero-sites`` writes a registered site's ``B`` plane as zeros while keeping
its full inventory.  ``delta = B @ A`` is then exactly zero, so the site is
inert rather than absent, and the artifact keeps the object count and slab size
of its unmasked peers -- which is what lets a whole ablation series load into
one adapter bank.  ``A`` is left as trained: the fused query/gate parent shares
one ``A`` plane, so zeroing ``A`` would corrupt the unmasked twin.

``--decision-head <dir>/decision_head.safetensors`` makes a System One decision
adapter: the trainer's pointer head (FP32 or BF16 ``query``/``key`` Linear
weights and biases) is rounded to BF16, and its safetensors metadata is
validated against the registered decision contract and stored as the
``decision/metadata`` resource.  ``--description`` and ``--release-date``
override the model-card fields the head file carries.

``--embedding-head <dir>/embedding_head.safetensors`` instead makes an embedding
adapter: the trainer's linear head is rounded to BF16 and stored with its
validated ``embedding/metadata`` (:mod:`tools.convert.common.embedding_head`).
An adapter carries at most one head.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from tools.artifact import ArtifactIdentity, ArtifactWriter
from tools.artifact.container import RAW_BYTES_V1
from tools.artifact.container import ResourceSpec as ArtifactResourceSpec
from tools.artifact.container import TensorSpec as ArtifactTensorSpec
from tools.artifact.layouts import encode_direct
from tools.convert.common import embedding_head as embedding
from tools.convert.qwen3_8.common import conversion as family_conversion
from tools.convert.qwen3_8_27b import lora_inventory as inventory


TARGET_KEY = "qwen3_8_27b"

_ADAPTER_CONFIG = "adapter_config.json"
_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_DECISION_HEAD_FILE = "decision_head.safetensors"

# The trainer's hand-off: safetensors keys of the pointer head and the object each becomes.
_HEAD_FORMAT = "systemone-pointer-head"
_HEAD_FORMAT_VERSION = "1"
_HEAD_OBJECTS = {
    "query.weight": "decision/head/query/weight",
    "query.bias": "decision/head/query/bias",
    "key.weight": "decision/head/key/weight",
    "key.bias": "decision/head/key/bias",
}

# PEFT stores `base_model.model.<module path>.lora_{A,B}.weight`, some tools with the adapter name
# before `.weight`. The module path differs between the multimodal wrapper and a text-only load
# (`model.language_model.layers` or `model.layers`), so the prefix is checked separately.
_KEY_PATTERN = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*?)layers\.(?P<layer>\d+)\.(?P<module>[A-Za-z0-9_.]+?)"
    r"\.lora_(?P<side>[AB])(?:\.(?P<adapter>[A-Za-z0-9_]+))?\.weight$"
)
# The decoder stack is the only one whose layers are served. The Vision tower and the MTP draft
# layer carry no adapter sites, and a leaf-name match must never carry their tensors into text.
_TEXT_PREFIXES = re.compile(r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?$")
# The vocabulary endpoints sit outside the layer stack: `lm_head` at the top of the model and
# `embed_tokens` beside the decoder layers. PEFT wraps the head as a Linear
# (`lora_{A,B}[.<adapter>].weight`) and the table as an Embedding
# (`lora_embedding_{A,B}[.<adapter>]`), and with `save_embedding_layers` it also stores the frozen
# `<module>.base_layer.weight`.
_VOCAB_KEY_PATTERN = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*?)(?P<module>lm_head|embed_tokens)\.(?P<tail>[A-Za-z0-9_.]+)$"
)
_VOCAB_PREFIXES = {
    "lm_head": re.compile(r"^(?:base_model\.model\.)?$"),
    "embed_tokens": _TEXT_PREFIXES,
}
_VOCAB_FACTOR_PATTERNS = {
    "lm_head": re.compile(r"^lora_(?P<side>[AB])(?:\.(?P<adapter>[A-Za-z0-9_]+))?\.weight$"),
    "embed_tokens": re.compile(r"^lora_embedding_(?P<side>[AB])(?:\.(?P<adapter>[A-Za-z0-9_]+))?$"),
}
_BASE_LAYER_TAIL = "base_layer.weight"
_VISION_PARTS = ("visual", "vision_tower", "vision_model", "vision")
_MTP_PARTS = ("mtp",)

# A base name names Qwen3.8-27B when its last path component carries it as a whole token, in any of
# the spellings the Hub id, a local checkpoint directory or this repository's artifact name use. A
# local export may append a suffix after a separator (`Qwen3.8-27B-nf4-20261019`); an alphanumeric
# neighbour (`Qwen3.8-27B0`, `XQwen3.8-27B`) names some other model.
_BASE_NAME = re.compile(r"(?<![a-z0-9])qwen3[._-]?8[._-]27b(?![a-z0-9])", re.IGNORECASE)

# Initializations that move the adapter's starting term out of the base weights. The trained factors
# then correct a modified base, and serve the original one only after PEFT converts them to plain
# LoRA, which also resets init_lora_weights.
_RESIDUAL_BASE_INITS = ("pissa", "olora", "corda", "loftq")


class LoraConversionError(ValueError):
    """A trained adapter does not satisfy the registered adapter contract."""


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    # The rank the adapter was trained at; `scale` derives from it.
    rank: int
    # The registered bank rank its factors are stored at, zero-padded.
    storage_rank: int
    alpha: float
    scale: float
    use_rslora: bool
    # A list of leaf or dotted names, a regex string, "all-linear", or None.
    target_modules: tuple[str, ...] | str | None
    base_model_name: str | None


def _reject(message: str) -> None:
    raise LoraConversionError(message)


def _check_base_model(name: object) -> str | None:
    if name is None or name == "":
        return None
    if not isinstance(name, str):
        _reject(f"base_model_name_or_path={name!r} is not a string")
    leaf = name.rstrip("/").rsplit("/", 1)[-1]
    if _BASE_NAME.search(leaf) is None:
        _reject(
            f"base_model_name_or_path {name!r} does not name a Qwen3.8-27B base; this converter "
            "converts only adapters trained against Qwen3.8-27B"
        )
    return name


def load_adapter_config(adapter_dir: Path) -> AdapterConfig:
    path = adapter_dir / _ADAPTER_CONFIG
    if not path.is_file():
        _reject(f"{path} is missing; --adapter must be a PEFT adapter directory")
    raw = json.loads(path.read_text())

    peft_type = raw.get("peft_type")
    if peft_type != "LORA":
        _reject(f"peft_type {peft_type!r} is not supported; only 'LORA' converts")

    for field, message in (
        (
            "use_dora",
            "DoRA carries a per-row magnitude vector that no registered site stores; retrain "
            "without DoRA",
        ),
        ("use_qalora", "QALoRA is not a registered adapter form"),
        ("lora_bias", "LoRA bias terms are not a registered adapter form"),
    ):
        if raw.get(field):
            _reject(f"{field} is set: {message}")

    init = raw.get("init_lora_weights", True)
    if isinstance(init, str) and init.lower().startswith(_RESIDUAL_BASE_INITS):
        _reject(
            f"init_lora_weights={init!r} trains against base weights with the adapter's initial "
            "term subtracted, so the factors do not correct the original base. Convert the "
            "adapter PEFT saves with path_initial_model_for_weight_conversion, which is plain LoRA"
        )

    bias = raw.get("bias", "none")
    if bias != "none":
        _reject(f"bias={bias!r} is not supported; train with bias='none'")

    if raw.get("modules_to_save"):
        _reject(
            f"modules_to_save is set to {raw['modules_to_save']!r}: those modules were trained "
            "in full, and an adapter carries only low-rank factors, so NInfer would serve the "
            "frozen base copy instead. Retrain without modules_to_save; to adapt lm_head or "
            "embed_tokens, list them in target_modules so they train as LoRA"
        )
    if raw.get("trainable_token_indices"):
        _reject(
            f"trainable_token_indices is set to {raw['trainable_token_indices']!r}: those "
            "embedding rows were trained in full, and an adapter carries only low-rank factors. "
            "Retrain without trainable_token_indices; to adapt embed_tokens, list it in "
            "target_modules so it trains as LoRA"
        )
    if raw.get("target_parameters"):
        _reject("target_parameters is set; only plain low-rank linear sites convert")

    for field in ("rank_pattern", "alpha_pattern"):
        if raw.get(field):
            _reject(
                f"{field} is non-empty; a per-module rank or alpha would break the uniform "
                "adapter bank. Train with one rank and one alpha."
            )

    for field in ("layers_to_transform", "layers_pattern", "layer_replication"):
        if raw.get(field):
            _reject(
                f"{field} is set; a registered site must exist on every layer of its group"
            )

    rank = raw.get("r")
    if not isinstance(rank, int) or isinstance(rank, bool):
        _reject(f"adapter rank r={rank!r} is not an integer")
    try:
        storage_rank = inventory.storage_rank(rank)
    except ValueError as error:
        _reject(str(error))

    alpha = raw.get("lora_alpha")
    if not isinstance(alpha, (int, float)):
        _reject(f"lora_alpha={alpha!r} is not a number")
    alpha = float(alpha)

    # The scale belongs to the trained rank; padding to the storage rank adds only zeros.
    use_rslora = bool(raw.get("use_rslora", False))
    scale = alpha / (rank**0.5) if use_rslora else alpha / rank

    target_modules = raw.get("target_modules")
    modules: tuple[str, ...] | str | None
    if target_modules is None or isinstance(target_modules, str):
        modules = target_modules
    elif isinstance(target_modules, list) and all(isinstance(item, str) for item in target_modules):
        modules = tuple(sorted(target_modules))
    else:
        _reject(f"target_modules={target_modules!r} is neither a string nor a list of names")

    return AdapterConfig(
        rank=rank,
        storage_rank=storage_rank,
        alpha=alpha,
        scale=scale,
        use_rslora=use_rslora,
        target_modules=modules,
        base_model_name=_check_base_model(raw.get("base_model_name_or_path")),
    )


def load_adapter_tensors(adapter_dir: Path) -> dict[str, torch.Tensor]:
    path = adapter_dir / _ADAPTER_WEIGHTS
    if not path.is_file():
        _reject(f"{path} is missing; only safetensors adapters convert")
    return load_file(str(path))


@dataclass(frozen=True, slots=True)
class ModuleFactors:
    """The ``lora_A``/``lora_B`` pair of one wrapped module."""

    # The module's name in the base model, as PEFT matches ``target_modules`` against it, for
    # example ``model.language_model.layers.3.self_attn.q_proj``.
    path: str
    sides: dict[str, torch.Tensor]
    # The key each side was read from, for diagnostics.
    keys: dict[str, str] = field(default_factory=dict)


# The PEFT wrapper adds this prefix to every key; the base model's module names do not carry it.
_PEFT_WRAPPER_PREFIX = "base_model.model."


def _add_side(
    where: str,
    factors: ModuleFactors,
    side: str,
    adapter: str | None,
    key: str,
    value: torch.Tensor,
    adapter_names: dict[str | None, str],
) -> None:
    """File one factor. Every key carries the same PEFT adapter name, or none, and each side once."""

    if adapter not in adapter_names and adapter_names:
        other, other_key = next(iter(adapter_names.items()))
        _reject(
            f"the adapter mixes PEFT adapter names ({_adapter_label(other)} in {other_key}, "
            f"{_adapter_label(adapter)} in {key}); factors of different adapters cannot pair. "
            "Save one adapter per file"
        )
    adapter_names.setdefault(adapter, key)
    if side in factors.sides:
        _reject(f"{where} stores its {side} factor twice, as {factors.keys[side]} and {key}")
    factors.sides[side] = value
    factors.keys[side] = key


def _adapter_label(name: str | None) -> str:
    return "no name" if name is None else repr(name)


def _parse_vocab_key(
    key: str,
    value: torch.Tensor,
    entries: dict[tuple[int | None, str], ModuleFactors],
    adapter_names: dict[str | None, str],
) -> bool:
    """File one ``lm_head``/``embed_tokens`` tensor; False when ``key`` names neither module."""

    match = _VOCAB_KEY_PATTERN.match(key)
    if match is None:
        return False
    module = match.group("module")
    if _VOCAB_PREFIXES[module].match(match.group("prefix")) is None:
        return False
    tail = match.group("tail")
    if tail == _BASE_LAYER_TAIL:
        # PEFT's save_embedding_layers copy of the frozen table or head. It is the base the
        # factors correct, so it carries nothing to serve; a resized vocabulary is still refused.
        expected = (inventory.VOCAB, inventory.HIDDEN)
        if tuple(value.shape) != expected:
            _reject(
                f"{key} has shape {tuple(value.shape)}, expected {expected}: the vocabulary was "
                "resized during training, which Qwen3.8-27B's tokenizer and tables do not serve"
            )
        return True
    side = _VOCAB_FACTOR_PATTERNS[module].match(tail)
    if side is None:
        stored = "lora_A/lora_B" if module == "lm_head" else "lora_embedding_A/lora_embedding_B"
        _reject(
            f"{key} is not a LoRA factor of {module}, which carries only {stored}; a full or "
            "resized copy of the vocabulary module is not a registered adapter form"
        )
    path = match.group("prefix").removeprefix(_PEFT_WRAPPER_PREFIX) + module
    factors = entries.setdefault((None, module), ModuleFactors(path=path, sides={}))
    if factors.path != path:
        _reject(f"{module} is stored under {factors.path} and {path}")
    _add_side(
        f"module {module}", factors, side.group("side"), side.group("adapter"), key, value,
        adapter_names,
    )
    return True


def parse_adapter_state(
    state: dict[str, torch.Tensor],
) -> dict[tuple[int | None, str], ModuleFactors]:
    """Group ``lora_A``/``lora_B`` pairs by ``(layer, dotted module path)``.

    Decoder modules carry their layer index; the model-level ``lm_head`` and ``embed_tokens``
    carry ``None``.
    """

    magnitudes = sorted(key for key in state if "lora_magnitude_vector" in key)
    if magnitudes:
        _reject(
            f"the adapter stores {len(magnitudes)} DoRA lora_magnitude_vector tensors, for "
            f"example {magnitudes[0]}; DoRA carries a per-row magnitude that no registered site "
            "stores. Retrain without DoRA"
        )
    vision = sorted(
        key for key in state if any(part in _VISION_PARTS for part in key.split("."))
    )
    if vision:
        _reject(
            f"the adapter trains {len(vision)} vision-tower tensors, for example {vision[0]}; "
            "NInfer's Vision tower carries no adapter sites. Retrain with target_modules limited "
            "to the language model"
        )
    mtp = sorted(key for key in state if any(part in _MTP_PARTS for part in key.split(".")))
    if mtp:
        _reject(
            f"the adapter trains {len(mtp)} MTP tensors, for example {mtp[0]}; the MTP draft "
            "layer carries no adapter sites"
        )

    entries: dict[tuple[int | None, str], ModuleFactors] = {}
    # PEFT adapter name (None when the keys carry none) -> the first key that used it.
    adapter_names: dict[str | None, str] = {}
    unmatched: list[str] = []
    for key, value in state.items():
        match = _KEY_PATTERN.match(key)
        if match is None or _TEXT_PREFIXES.match(match.group("prefix")) is None:
            if not _parse_vocab_key(key, value, entries, adapter_names):
                unmatched.append(key)
            continue
        layer = int(match.group("layer"))
        if layer >= inventory.LAYERS:
            _reject(f"{key} names layer {layer}; Qwen3.8-27B has {inventory.LAYERS} layers")
        module = match.group("module")
        prefix = match.group("prefix").removeprefix(_PEFT_WRAPPER_PREFIX)
        path = f"{prefix}layers.{layer}.{module}"
        factors = entries.setdefault((layer, module), ModuleFactors(path=path, sides={}))
        if factors.path != path:
            _reject(f"layer {layer} module {module} is stored under {factors.path} and {path}")
        _add_side(
            f"layer {layer} module {module}", factors, match.group("side"),
            match.group("adapter"), key, value, adapter_names,
        )
    if unmatched:
        _reject(
            f"{len(unmatched)} adapter tensors name neither a decoder layer module nor lm_head or "
            f"embed_tokens, for example {sorted(unmatched)[:3]}"
        )
    for (layer, module), factors in entries.items():
        missing = {"A", "B"} - set(factors.sides)
        if missing:
            _reject(f"{_where(layer)}module {module} is missing lora_{sorted(missing)[0]}")
    return entries


def _where(layer: int | None) -> str:
    return "" if layer is None else f"layer {layer} "


def _module_leaf(module: str) -> str:
    return module.rsplit(".", 1)[-1]


def _targets(entry: str, path: str) -> bool:
    """PEFT list semantics: an entry names a module by its whole path or a dotted suffix of it."""

    return path == entry or path.endswith("." + entry)


def resolve_sites(
    entries: dict[tuple[int | None, str], ModuleFactors],
    config: AdapterConfig,
) -> frozenset[str]:
    """Determine the registered site set and verify per-layer completeness."""

    present: dict[str, set[int | None]] = {}
    for (layer, module), _sides in entries.items():
        if layer is not None and module not in inventory.TEXT_LAYER_MODULES:
            expected = inventory.TEXT_MODULE_BY_LEAF.get(_module_leaf(module))
            hint = f"; the text inventory names it {expected!r}" if expected else ""
            _reject(
                f"adapter targets layer module {module!r}, which is not a decoder linear of "
                f"Qwen3.8-27B{hint}"
            )
        for site_key in inventory.SITES_BY_MODULE[module]:
            present.setdefault(site_key, set()).add(layer)
    if not entries:
        _reject("the weights file stores no lora_A/lora_B pair")

    for site_key, layers in sorted(present.items()):
        expected = set(inventory.SITE_BY_KEY[site_key].layers())
        if layers != expected:
            missing = sorted(expected - layers)
            extra = sorted(layers - expected)
            _reject(
                f"site {site_key} covers {len(layers)} layers but its group has "
                f"{len(expected)}; missing={missing[:6]} unexpected={extra[:6]}"
            )

    # A list names every module PEFT wrapped, so a stored pair it does not name means the config
    # and the weights file belong to different adapters. "all-linear" never wraps the vocabulary
    # modules: PEFT excludes the output embedding, and the input embedding is not a Linear. A regex
    # is not checked.
    if config.target_modules == "all-linear":
        vocab = sorted(
            factors.path for (layer, _module), factors in entries.items() if layer is None
        )
        if vocab:
            _reject(
                f"target_modules is 'all-linear', which never wraps lm_head or embed_tokens, but "
                f"the weights file stores factors of {vocab}; the config and the weights belong "
                "to different adapters. Name the vocabulary modules in target_modules explicitly"
            )
    if isinstance(config.target_modules, tuple):
        stray = sorted(
            {
                factors.path
                for factors in entries.values()
                if not any(_targets(entry, factors.path) for entry in config.target_modules)
            }
        )
        if stray:
            _reject(
                f"the weights file stores {len(stray)} modules that adapter_config "
                f"target_modules {list(config.target_modules)} does not name, for example "
                f"{stray[:3]}"
            )
    return frozenset(present)


def build_site_tensors(
    entries: dict[tuple[int | None, str], ModuleFactors],
    layer: int | None,
    site: inventory.LoraSiteSpec,
    config: AdapterConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(A, B)`` for one site: storage-rank shapes, scale folded, BF16.

    ``embed_tokens`` needs no transform beyond the others: PEFT's ``lora_embedding_A [r, vocab]``
    and ``lora_embedding_B [hidden, r]`` already are the ``A [r, K]`` and ``B [N, r]`` of the
    linear form, applied to a one-hot input.
    """

    sides = entries[(layer, site.hf_module)].sides
    a = sides["A"].to(torch.float32)
    b = sides["B"].to(torch.float32)

    expected_a = (config.rank, site.in_features)
    if tuple(a.shape) != expected_a:
        _reject(
            f"{_where(layer)}site {site.key}: lora_A has shape {tuple(a.shape)}, "
            f"expected {expected_a}"
        )
    expected_b = (site.hf_out_features, config.rank)
    if tuple(b.shape) != expected_b:
        _reject(
            f"{_where(layer)}site {site.key}: lora_B has shape {tuple(b.shape)}, "
            f"expected {expected_b}"
        )

    if site.is_row_selection:
        b = b.reshape(site.hf_heads, site.hf_head_rows, config.rank)
        b = b[:, site.hf_row_begin : site.hf_row_end, :]
        b = b.reshape(site.out_features, config.rank)
    b = b * config.scale

    # Zero rows of A and zero columns of B add exact zeros to every entry of B @ A.
    padded_a = torch.zeros(config.storage_rank, site.in_features, dtype=torch.bfloat16)
    padded_b = torch.zeros(site.out_features, config.storage_rank, dtype=torch.bfloat16)
    padded_a[: config.rank] = a.to(torch.bfloat16)
    padded_b[:, : config.rank] = b.to(torch.bfloat16)
    # The fused kernels mask a column's correction by zeroing its shrink operand, and 0 * Inf is
    # NaN, so one non-finite factor would leak into base-only columns of the same batch.
    for side, factor in (("lora_A", padded_a), ("lora_B", padded_b)):
        if not bool(torch.isfinite(factor).all()):
            _reject(
                f"{_where(layer)}site {site.key}: {side} holds a non-finite value after the "
                "scale fold and BF16 cast"
            )
    return padded_a, padded_b


@dataclass(frozen=True, slots=True)
class DecisionHead:
    """A validated pointer head: BF16 tensors by object name and the metadata resource."""

    tensors: dict[str, torch.Tensor]
    metadata: dict[str, object]
    source: Path
    source_dtype: str

    def metadata_bytes(self) -> bytes:
        return json.dumps(
            self.metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")


def _float32(value: float) -> float:
    """The nearest FP32 value, as the Python float that represents it exactly."""

    return struct.unpack("<f", struct.pack("<f", value))[0]


def _release_date(value: str, source: str) -> str:
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError:
        parsed = None
    if parsed is None or parsed.isoformat() != value:
        _reject(f"{source} release date {value!r} is not a YYYY-MM-DD calendar date")
    return value


def load_decision_head(
    path: Path, description: str | None = None, release_date: str | None = None
) -> DecisionHead:
    """Read and validate the trainer's ``decision_head.safetensors`` hand-off."""

    if path.name != _DECISION_HEAD_FILE:
        _reject(f"--decision-head must name a {_DECISION_HEAD_FILE} file, not {path.name!r}")
    if not path.is_file():
        _reject(f"{path} is missing")
    with safe_open(str(path), framework="pt") as handle:
        header = dict(handle.metadata() or {})
        stored = {key: handle.get_tensor(key) for key in handle.keys()}

    if set(stored) != set(_HEAD_OBJECTS):
        _reject(f"{path} holds tensors {sorted(stored)}; a pointer head holds exactly "
                f"{sorted(_HEAD_OBJECTS)}")

    def field(name: str) -> str:
        if name not in header:
            _reject(f"{path} metadata lacks {name!r}")
        return header[name]

    if field("format") != _HEAD_FORMAT or field("format_version") != _HEAD_FORMAT_VERSION:
        _reject(f"{path} is not a {_HEAD_FORMAT} version {_HEAD_FORMAT_VERSION} file")
    if int(field("pointer_dim")) != inventory.DECISION_POINTER_DIM:
        _reject(f"pointer_dim {field('pointer_dim')} is not {inventory.DECISION_POINTER_DIM}")
    if int(field("hidden_size")) != inventory.HIDDEN:
        _reject(f"hidden_size {field('hidden_size')} is not {inventory.HIDDEN}")
    if float(field("logit_scale")) != inventory.DECISION_LOGIT_SCALE:
        _reject(f"logit_scale {field('logit_scale')} is not 1/sqrt(pointer_dim)")
    if field("readout") != inventory.DECISION_READOUT:
        _reject(f"readout {field('readout')!r} is not {inventory.DECISION_READOUT!r}")
    if field("escape") != inventory.DECISION_ESCAPE:
        _reject(f"escape {field('escape')!r} is not {inventory.DECISION_ESCAPE!r}")
    delimiters = json.loads(field("delimiters"))
    if delimiters != inventory.DECISION_DELIMITERS:
        _reject(f"delimiters {delimiters} are not the registered {inventory.DECISION_DELIMITERS}")
    if "delimiter_ids" in header:
        ids = json.loads(header["delimiter_ids"])
        if ids != inventory.DECISION_DELIMITER_IDS:
            _reject(f"delimiter ids {ids} are not the base vocabulary's "
                    f"{inventory.DECISION_DELIMITER_IDS}")

    temperature = _float32(float(field("temperature")))
    if not math.isfinite(temperature) or temperature <= 0.0:
        _reject(f"temperature {field('temperature')} is not a positive finite FP32 number")
    date = release_date if release_date is not None else header.get("release_date", "")
    if not date:
        date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    metadata: dict[str, object] = {
        "format": inventory.DECISION_FORMAT,
        "format_version": inventory.DECISION_FORMAT_VERSION,
        "pointer_dim": inventory.DECISION_POINTER_DIM,
        "hidden_size": inventory.HIDDEN,
        "logit_scale": inventory.DECISION_LOGIT_SCALE,
        "temperature": temperature,
        "readout": inventory.DECISION_READOUT,
        "escape": inventory.DECISION_ESCAPE,
        "delimiters": dict(inventory.DECISION_DELIMITERS),
        "description": description if description is not None else header.get("description", ""),
        "release_date": _release_date(date, "the decision head"),
        "base_model": header.get("base_model", ""),
    }
    if set(metadata) != inventory.DECISION_METADATA_KEYS:
        raise AssertionError("decision metadata disagrees with the registered member set")

    shapes = dict(inventory.DECISION_HEAD_TENSORS)
    dtypes = {str(tensor.dtype).removeprefix("torch.") for tensor in stored.values()}
    tensors: dict[str, torch.Tensor] = {}
    for key, name in _HEAD_OBJECTS.items():
        tensor = stored[key]
        if tensor.dtype not in (torch.float32, torch.bfloat16):
            _reject(f"{key} is {tensor.dtype}; the pointer head converts from FP32 or BF16")
        if tuple(tensor.shape) != shapes[name]:
            _reject(f"{key} has shape {tuple(tensor.shape)}, expected {shapes[name]}")
        if not bool(torch.isfinite(tensor).all()):
            _reject(f"{key} holds a non-finite value")
        tensors[name] = tensor.to(torch.bfloat16).contiguous()
    return DecisionHead(
        tensors=tensors, metadata=metadata, source=path, source_dtype=",".join(sorted(dtypes))
    )


def convert(
    adapter_dir: Path,
    out_path: Path,
    zero_sites: frozenset[str] = frozenset(),
    decision_head: DecisionHead | None = None,
    embedding_head: embedding.EmbeddingHead | None = None,
) -> dict[str, object]:
    if decision_head is not None and embedding_head is not None:
        _reject("an adapter carries a decision head or an embedding head, not both")
    started = time.perf_counter()
    config = load_adapter_config(adapter_dir)
    state = load_adapter_tensors(adapter_dir)
    entries = parse_adapter_state(state)
    site_keys = resolve_sites(entries, config)

    if zero_sites:
        try:
            inventory.require_sites(zero_sites)
        except ValueError as error:
            _reject(str(error))
        absent = sorted(zero_sites - site_keys)
        if absent:
            _reject(
                f"--zero-sites names {absent}, which this adapter does not target; a masked "
                "site must be present in the source adapter for the inventory to be preserved"
            )

    specs = inventory.build_tensor_specs(config.storage_rank, site_keys)
    if decision_head is not None:
        specs += inventory.decision_head_specs()
    container_specs: tuple[ArtifactTensorSpec | ArtifactResourceSpec, ...] = tuple(
        ArtifactTensorSpec(spec.name, spec.shape, spec.format, spec.layout) for spec in specs
    )
    metadata_bytes = decision_head.metadata_bytes() if decision_head is not None else b""
    if decision_head is not None:
        container_specs += (
            ArtifactResourceSpec(
                inventory.DECISION_METADATA_OBJECT, RAW_BYTES_V1, len(metadata_bytes)
            ),
        )
    if embedding_head is not None:
        container_specs += embedding_head.specs()
    identity = ArtifactIdentity(inventory.MODEL_ID, inventory.WEIGHTS_ID)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = ArtifactWriter(out_path, identity, container_specs)

    emitted: set[str] = set()
    for layer in inventory.OBJECT_LAYERS:
        for site in inventory.SITE_SPECS:
            if site.key not in site_keys or layer not in site.layers():
                continue
            a, b = build_site_tensors(entries, layer, site, config)
            if site.key in zero_sites:
                b = torch.zeros_like(b)
            a_name = inventory.a_object_name(layer, site)
            if a_name not in emitted:
                writer.write(a_name, encode_direct(a, "BF16"))
                emitted.add(a_name)
            writer.write(inventory.b_object_name(layer, site), encode_direct(b, "BF16"))
    if decision_head is not None:
        for name, _shape in inventory.DECISION_HEAD_TENSORS:
            writer.write(name, encode_direct(decision_head.tensors[name], "BF16"))
        writer.write(inventory.DECISION_METADATA_OBJECT, metadata_bytes)
    if embedding_head is not None:
        for name, tensor in embedding_head.tensors.items():
            writer.write(name, encode_direct(tensor, "BF16"))
        writer.write(embedding.METADATA_OBJECT, embedding_head.metadata_bytes())
    writer.finish()  # raises unless every planned payload was written

    statistics = family_conversion.object_statistics(writer.objects)
    # Storage is deliberately unchanged by masking and padding, so `stored_parameters` counts the
    # payload at the stored rank, while `effective_parameters` counts the trained factors of the
    # sites that can still move an activation.
    live_sites = site_keys - zero_sites
    report: dict[str, object] = {
        "identity": {"model_id": identity.model_id, "weights_id": identity.weights_id},
        "target_key": TARGET_KEY,
        "recipe_id": inventory.RECIPE_ID,
        "source": {
            "adapter_path": str(adapter_dir),
            "base_model_name_or_path": config.base_model_name,
        },
        "adapter": {
            "rank": config.storage_rank,
            "trained_rank": config.rank,
            "lora_alpha": config.alpha,
            "use_rslora": config.use_rslora,
            "folded_scale": config.scale,
            "target_modules": (
                list(config.target_modules)
                if isinstance(config.target_modules, tuple)
                else config.target_modules
            ),
            "sites": sorted(site_keys),
            "zeroed_sites": sorted(zero_sites),
            "stored_parameters": inventory.parameter_count(config.storage_rank, site_keys),
            "effective_parameters": (
                inventory.parameter_count(config.rank, live_sites) if live_sites else 0
            ),
        },
        "kind": (
            "decision"
            if decision_head is not None
            else "embedding" if embedding_head is not None else "generative"
        ),
        "decision": (
            {
                **decision_head.metadata,
                "head_source": str(decision_head.source),
                "head_source_dtype": decision_head.source_dtype,
            }
            if decision_head is not None
            else None
        ),
        "embedding": (
            {**embedding_head.metadata, "head_source": str(embedding_head.source)}
            if embedding_head is not None
            else None
        ),
        "converter": {
            "revision": family_conversion.converter_revision(Path(__file__).resolve().parents[3]),
            "environment": family_conversion.environment(torch.device("cpu")),
        },
        "objects": statistics,
        "elapsed_seconds": time.perf_counter() - started,
        "artifact": {"path": str(out_path), "bytes": out_path.stat().st_size},
    }
    report_path = out_path.with_suffix(out_path.suffix + ".conversion.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path, help="PEFT adapter directory")
    parser.add_argument("--out", required=True, type=Path, help="output .lora.ninfer path")
    parser.add_argument(
        "--zero-sites",
        nargs="+",
        default=(),
        metavar="SITE",
        help="registered sites to write as an all-zero B plane. The site keeps its full "
             "inventory, so the result stays loadable in one bank alongside its unmasked peers.",
    )
    parser.add_argument(
        "--decision-head",
        type=Path,
        default=None,
        metavar="PATH",
        help=f"the trainer's {_DECISION_HEAD_FILE}; makes a System One decision adapter",
    )
    parser.add_argument(
        "--embedding-head",
        type=Path,
        default=None,
        metavar="PATH",
        help=f"the trainer's {embedding.HEAD_FILE}; makes an embedding adapter",
    )
    parser.add_argument(
        "--description", default=None, help="model-card description (overrides the head)"
    )
    parser.add_argument(
        "--release-date",
        default=None,
        metavar="YYYY-MM-DD",
        help="model-card release date (overrides the head; default: the head's, "
             "else today in UTC)",
    )
    args = parser.parse_args()
    if args.decision_head is not None and args.embedding_head is not None:
        parser.error("--decision-head and --embedding-head are mutually exclusive")
    has_head = args.decision_head is not None or args.embedding_head is not None
    if not has_head and (args.description is not None or args.release_date):
        parser.error("--description and --release-date need --decision-head or --embedding-head")

    head = (
        load_decision_head(args.decision_head, args.description, args.release_date)
        if args.decision_head is not None
        else None
    )
    embedding_head = None
    if args.embedding_head is not None:
        try:
            embedding_head = embedding.load_embedding_head(
                args.embedding_head,
                hidden=inventory.HIDDEN,
                max_dim=inventory.HIDDEN,
                pooling_token=inventory.EMBEDDING_POOLING_TOKEN,
                description=args.description,
                release_date=args.release_date,
            )
        except ValueError as error:
            _reject(str(error))
    report = convert(args.adapter, args.out, frozenset(args.zero_sites), head, embedding_head)
    adapter = report["adapter"]
    objects = report["objects"]
    print(f"wrote {report['artifact']['path']}")
    if head is not None:
        decision = report["decision"]
        print(f"  decision adapter  temperature {decision['temperature']}  "
              f"release {decision['release_date']}")
    if embedding_head is not None:
        head_metadata = report["embedding"]
        print(f"  embedding adapter  D {head_metadata['embedding_dim']}  "
              f"matryoshka {head_metadata['matryoshka_dims']}  "
              f"release {head_metadata['release_date']}")
    padded = (
        f" (trained at {adapter['trained_rank']}, zero-padded)"
        if adapter["trained_rank"] != adapter["rank"]
        else ""
    )
    print(f"  rank {adapter['rank']}{padded}  alpha {adapter['lora_alpha']}  "
          f"scale {adapter['folded_scale']}")
    print(f"  sites {', '.join(adapter['sites'])}")
    if adapter["zeroed_sites"]:
        print(f"  zeroed {', '.join(adapter['zeroed_sites'])}  "
              f"({adapter['effective_parameters']} trained parameters live)")
    print(f"  {objects['count']} objects, {adapter['stored_parameters']} stored parameters, "
          f"{report['artifact']['bytes']} bytes")


if __name__ == "__main__":
    main()
