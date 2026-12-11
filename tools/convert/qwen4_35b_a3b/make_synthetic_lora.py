"""Generate synthetic PEFT LoRA adapters for Qwen4-35B-A3B bring-up.

    python3 -m tools.convert.qwen4_35b_a3b.make_synthetic_lora \
        --kind canary --rank 16 --alpha 32 --out out/synthetic/qwen4-canary

The output is a PEFT directory, so fixtures exercise ``convert_lora.py`` as well
as the engine.  Kinds:

``zero``     PEFT's own initialisation: ``A`` Kaiming-uniform, ``B`` exactly zero.
``canary``   rank-one one-hot per (layer, site): ``A[slot, k0] = 1``, ``B[n0, slot] = c``,
             so ``delta[n0, k0] = c * scale`` and every other entry is zero.  Query and
             gate share one ``A`` and take separate rank slots.
``random``   small dense Gaussian factors.
``distinct`` ``--variant a|b``: two canaries with different constants and coordinates.

``--decision-head`` adds a seeded FP32 pointer head in the trainer's hand-off form;
``--embedding-head D`` instead adds a seeded FP32 embedding head of D rows.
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
from tools.convert.qwen4_35b_a3b import lora_inventory as inventory


KINDS = ("zero", "canary", "random", "distinct")
VARIANTS = ("a", "b")
_VARIANT_CONSTANT = {"a": 1.0, "b": -3.0}
_VARIANT_OFFSET = {"a": 0, "b": 1}
_MODULE_PREFIX = "base_model.model.model.language_model"
_BASE_MODEL = "synthetic/Qwen4-35B-A3B"


def _rank_slots() -> dict[str, int]:
    """Rank slot each site occupies inside the ``lora_A`` it may share (query and gate)."""

    slots: dict[str, int] = {}
    used: dict[str, int] = {}
    for site in inventory.SITE_SPECS:
        slots[site.key] = used.get(site.a_object, 0)
        used[site.a_object] = slots[site.key] + 1
    return slots


SITE_RANK_SLOT: dict[str, int] = _rank_slots()


def canary_indices(layer: int, site_index: int, site: inventory.LoraSiteSpec,
                   offset: int) -> tuple[int, int]:
    """Per-(layer, site) one-hot coordinates ``(n0, k0)`` in site space."""

    k0 = (layer * 7 + site_index * 31 + offset * 3) % site.in_features
    n0 = (layer * 13 + site_index * 101 + offset * 5) % site.out_features
    return n0, k0


def hf_row(site: inventory.LoraSiteSpec, n0: int) -> int:
    """A site-space output row in the source ``lora_B`` row space."""

    if not site.is_row_selection:
        return n0
    head, within = divmod(n0, site.hf_row_end - site.hf_row_begin)
    return head * site.hf_head_rows + site.hf_row_begin + within


def build_state_dict(kind: str, rank: int, variant: str, seed: int, site_keys: frozenset[str],
                     sigma: float) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    constant = _VARIANT_CONSTANT[variant]
    offset = _VARIANT_OFFSET[variant]
    modules: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for site_index, site in enumerate(inventory.SITE_SPECS):
        if site.key not in site_keys:
            continue
        for layer in site.layers():
            entry = modules.get((layer, site.hf_module))
            if entry is None:
                if kind == "zero":
                    bound = 1.0 / math.sqrt(site.in_features)
                    a = torch.empty(rank, site.in_features).uniform_(-bound, bound,
                                                                     generator=generator)
                elif kind == "random":
                    a = torch.empty(rank, site.in_features).normal_(0.0, sigma,
                                                                    generator=generator)
                else:
                    a = torch.zeros(rank, site.in_features)
                entry = {"A": a, "B": torch.zeros(site.hf_out_features, rank)}
                modules[(layer, site.hf_module)] = entry
            if kind == "zero":
                continue
            if kind == "random":
                entry["B"].normal_(0.0, sigma, generator=generator)
                continue
            n0, k0 = canary_indices(layer, site_index, site, offset)
            slot = SITE_RANK_SLOT[site.key]
            entry["A"][slot, k0] = 1.0
            entry["B"][hf_row(site, n0), slot] = constant
    return {
        f"{_MODULE_PREFIX}.layers.{layer}.{module}.lora_{side}.weight": sides[side].contiguous()
        for (layer, module), sides in sorted(modules.items())
        for side in ("A", "B")
    }


def expected_canary_entries(variant: str, site_keys: frozenset[str]) -> list[dict[str, object]]:
    """The nonzero delta entries a canary produces, in site space, derived independently of the
    state dict."""

    entries: list[dict[str, object]] = []
    for site_index, site in enumerate(inventory.SITE_SPECS):
        if site.key not in site_keys:
            continue
        for layer in site.layers():
            n0, k0 = canary_indices(layer, site_index, site, _VARIANT_OFFSET[variant])
            entries.append({"layer": layer, "site": site.key, "row": n0, "column": k0,
                            "value": _VARIANT_CONSTANT[variant],
                            "rank_slot": SITE_RANK_SLOT[site.key]})
    return entries


def build_adapter_config(rank: int, alpha: float, site_keys: frozenset[str],
                         use_rslora: bool) -> dict[str, object]:
    modules = sorted({inventory.SITE_BY_KEY[key].hf_module for key in site_keys})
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
                  site_keys: frozenset[str], sigma: float, use_rslora: bool) -> dict[str, object]:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {list(KINDS)}")
    if variant not in VARIANTS or (kind != "distinct" and variant != "a"):
        raise ValueError("--variant b applies only to --kind distinct")
    inventory.storage_rank(rank)
    inventory.require_sites(site_keys)
    if kind in ("canary", "distinct"):
        needed = max(SITE_RANK_SLOT[key] for key in site_keys) + 1
        if rank < needed:
            raise ValueError(f"a {kind} adapter over {sorted(site_keys)} needs rank {needed}: "
                             "query and gate share one lora_A and take separate rank slots")
    state = build_state_dict(kind, rank, variant, seed, site_keys, sigma)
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
    manifest = write_adapter(args.out, args.kind, args.rank, args.alpha, args.variant, args.seed,
                             site_keys, args.sigma, args.use_rslora)
    if args.decision_head:
        write_decision_head(args.out, args.seed, args.head_sigma, args.temperature)
    if args.embedding_head is not None:
        embedding.write_synthetic_head(
            args.out / embedding.HEAD_FILE,
            hidden=inventory.HIDDEN,
            dim=args.embedding_head,
            readout=inventory.EMBEDDING_READOUT,
            pooling_token=inventory.EMBEDDING_POOLING_TOKEN,
            seed=args.seed,
            sigma=args.head_sigma,
            # The trainer's hand-off: power-of-two widths from 64 and its default instruction.
            matryoshka_dims=[w for w in (64, 128, 256, 512, 1024) if w < args.embedding_head]
            + [args.embedding_head],
            default_instruction="Represent this document for retrieval.",
        )
    print(f"wrote {args.out}: {manifest['kind']} rank {manifest['rank']}, "
          f"{manifest['tensors']} tensors")


if __name__ == "__main__":
    main()
