"""Generate synthetic PEFT LoRA adapters for Muse Glimmer 1.5 30B bring-up.

    python3 -m tools.convert.muse_glimmer_1_5_30b.make_synthetic_lora \
        --kind canary --rank 16 --alpha 32 --out out/synthetic/muse-canary

The output is a PEFT directory in the trainer's hand-off form, so fixtures exercise
``convert_lora.py`` as well as the engine. Kinds:

``zero``     PEFT's own initialisation: ``A`` Kaiming-uniform, ``B`` exactly zero.
``canary``   rank-one one-hot per (layer, site): ``A[0, k0] = 1``, ``B[n0, 0] = c``, so
             ``delta[n0, k0] = c * scale`` and every other entry is zero.
``random``   small dense Gaussian factors.
``distinct`` ``--variant a|b``: two canaries with different constants and coordinates.

``--layers`` confines the correction to those layers: every other layer gets the ``zero`` kind's
factors, so its delta is exactly zero. ``--decision-head`` also writes a seeded pointer head in the
trainer's hand-off form; ``--embedding-head D`` instead writes a seeded embedding head of D rows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.convert.common import decision_head as decision
from tools.convert.common import embedding_head as embedding
from tools.convert.muse_glimmer_1_5_30b import lora_inventory as inventory


KINDS = ("zero", "canary", "random", "distinct")
VARIANTS = ("a", "b")
_VARIANT_CONSTANT = {"a": 1.0, "b": -3.0}
_VARIANT_OFFSET = {"a": 0, "b": 1}
_MODULE_PREFIX = "base_model.model." + inventory.TEXT_PREFIX
_BASE_MODEL = "synthetic/Muse-Glimmer-1.5-30B-INT4"


def canary_indices(layer: int, site_index: int, site: inventory.LoraSiteSpec,
                   offset: int) -> tuple[int, int]:
    """Per-(layer, site) one-hot coordinates ``(n0, k0)``."""

    k0 = (layer * 7 + site_index * 31 + offset * 3) % site.in_features
    n0 = (layer * 13 + site_index * 101 + offset * 5) % site.out_features
    return n0, k0


def build_state_dict(kind: str, rank: int, variant: str, seed: int, site_keys: frozenset[str],
                     sigma: float,
                     layers: frozenset[int] | None = None) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    constant = _VARIANT_CONSTANT[variant]
    offset = _VARIANT_OFFSET[variant]
    state: dict[str, torch.Tensor] = {}
    for layer in range(inventory.LAYERS):
        for site_index, site in enumerate(inventory.SITE_SPECS):
            if site.key not in site_keys:
                continue
            b = torch.zeros(site.out_features, rank)
            if kind == "zero" or (layers is not None and layer not in layers):
                bound = 1.0 / math.sqrt(site.in_features)
                a = torch.empty(rank, site.in_features).uniform_(-bound, bound,
                                                                 generator=generator)
            elif kind == "random":
                a = torch.empty(rank, site.in_features).normal_(0.0, sigma, generator=generator)
                b.normal_(0.0, sigma, generator=generator)
            else:
                a = torch.zeros(rank, site.in_features)
                n0, k0 = canary_indices(layer, site_index, site, offset)
                a[0, k0] = 1.0
                b[n0, 0] = constant
            prefix = f"{_MODULE_PREFIX}layers.{layer}.{site.hf_module}"
            state[f"{prefix}.lora_A.weight"] = a
            state[f"{prefix}.lora_B.weight"] = b
    return state


def expected_canary_entries(variant: str, site_keys: frozenset[str]) -> list[dict[str, object]]:
    """The nonzero delta entries a canary produces, derived independently of the state dict."""

    entries: list[dict[str, object]] = []
    for site_index, site in enumerate(inventory.SITE_SPECS):
        if site.key not in site_keys:
            continue
        for layer in range(inventory.LAYERS):
            n0, k0 = canary_indices(layer, site_index, site, _VARIANT_OFFSET[variant])
            entries.append({"layer": layer, "site": site.key, "row": n0, "column": k0,
                            "value": _VARIANT_CONSTANT[variant]})
    return entries


def build_adapter_config(rank: int, alpha: float, site_keys: frozenset[str],
                         use_rslora: bool) -> dict[str, object]:
    modules = sorted(inventory.SITE_BY_KEY[key].hf_module for key in site_keys)
    return {
        "base_model_name_or_path": _BASE_MODEL,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": modules,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": use_rslora,
    }


def write_adapter(out_dir: Path, kind: str, rank: int, alpha: float, variant: str, seed: int,
                  site_keys: frozenset[str], sigma: float, use_rslora: bool,
                  layers: frozenset[int] | None = None) -> dict[str, object]:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {list(KINDS)}")
    if variant not in VARIANTS or (kind != "distinct" and variant != "a"):
        raise ValueError("--variant b applies only to --kind distinct")
    inventory.storage_rank(rank)
    inventory.require_sites(site_keys)
    if layers is not None and (not layers or not layers <= set(range(inventory.LAYERS))):
        raise ValueError(f"--layers must name layers in 0..{inventory.LAYERS - 1}")
    if layers is not None and kind in ("canary", "distinct"):
        raise ValueError("--layers applies only to --kind random")
    state = build_state_dict(kind, rank, variant, seed, site_keys, sigma, layers)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(
        json.dumps(build_adapter_config(rank, alpha, site_keys, use_rslora), indent=2,
                   sort_keys=True) + "\n")
    manifest: dict[str, object] = {
        "kind": kind,
        "variant": variant if kind == "distinct" else None,
        "rank": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "folded_scale": alpha / (math.sqrt(rank) if use_rslora else rank),
        "seed": seed,
        "sites": sorted(site_keys),
        "layers": sorted(layers) if layers is not None else None,
        "tensors": len(state),
    }
    if kind in ("canary", "distinct"):
        manifest["expected_delta_entries"] = expected_canary_entries(variant, site_keys)
    (out_dir / "synthetic_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def write_decision_head(out_dir: Path, seed: int, sigma: float, temperature: float) -> None:
    decision.write_synthetic_head(
        out_dir / decision.HEAD_FILE,
        hidden=inventory.HIDDEN,
        readout=inventory.DECISION_READOUT,
        delimiters=inventory.DECISION_DELIMITERS,
        seed=seed,
        sigma=sigma,
        temperature=temperature,
        base_model=_BASE_MODEL,
    )


def write_embedding_head(out_dir: Path, dim: int, seed: int, sigma: float) -> None:
    embedding.write_synthetic_head(
        out_dir / embedding.HEAD_FILE,
        hidden=inventory.HIDDEN,
        dim=dim,
        readout=inventory.EMBEDDING_READOUT,
        pooling_token=inventory.EMBEDDING_POOLING_TOKEN,
        seed=seed,
        sigma=sigma,
        # The trainer's hand-off: power-of-two widths from 64 and its default instruction.
        matryoshka_dims=[w for w in (64, 128, 256, 512, 1024, 2048) if w < dim] + [dim],
        default_instruction="Represent this document for retrieval.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", required=True, choices=KINDS)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--variant", choices=VARIANTS, default="a")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--sigma", type=float, default=0.02, help="stddev for --kind random")
    parser.add_argument("--use-rslora", action="store_true")
    parser.add_argument("--sites", nargs="*", default=None,
                        help=f"site keys from {list(inventory.SITE_KEYS)}; default every site")
    parser.add_argument("--layers", nargs="*", type=int, default=None,
                        help="layers that carry the correction; default every layer")
    parser.add_argument("--decision-head", action="store_true",
                        help=f"also write a seeded pointer head ({decision.HEAD_FILE})")
    parser.add_argument("--head-sigma", type=float, default=0.01, help="pointer head stddev")
    parser.add_argument("--temperature", type=float, default=1.0, help="pointer head temperature")
    parser.add_argument("--embedding-head", type=int, default=None, metavar="D",
                        help=f"also write a seeded embedding head of D rows ({embedding.HEAD_FILE})")
    args = parser.parse_args()
    if args.decision_head and args.embedding_head is not None:
        parser.error("--decision-head and --embedding-head are mutually exclusive")
    site_keys = frozenset(args.sites) if args.sites else inventory.ALL_SITE_KEYS
    layers = frozenset(args.layers) if args.layers else None
    manifest = write_adapter(args.out, args.kind, args.rank, args.alpha, args.variant, args.seed,
                             site_keys, args.sigma, args.use_rslora, layers)
    if args.decision_head:
        write_decision_head(args.out, args.seed, args.head_sigma, args.temperature)
    if args.embedding_head is not None:
        write_embedding_head(args.out, args.embedding_head, args.seed, args.head_sigma)
    print(f"wrote {args.out}: {manifest['kind']} rank {manifest['rank']}, "
          f"{manifest['tensors']} tensors")


if __name__ == "__main__":
    main()
