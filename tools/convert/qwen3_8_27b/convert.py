"""Convert the registered Qwen3.8-27B checkpoint into one complete artifact.

Canonical invocation::

    python3 -m tools.convert.qwen3_8_27b.convert \
      --model /path/to/Qwen3.8-27B \
      --importance /path/to/importance.safetensors \
      --out out/qwen3_8_27b.ninfer \
      [--dflash /path/to/Qwen3.8-27B-DFlash2]

The importance file comes from ``tools.convert.qwen3_8_27b.calibrate``. ``--dflash`` appends the
optional DFlash 2 drafter companion (``tools.convert.qwen3_8_27b.dflash``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Mapping, Sequence

import torch

from tools.artifact.container import ArtifactIdentity, ArtifactObject, ArtifactWriter
from tools.convert.common.quantize import pick_device
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8.common import conversion as family_conversion
from tools.convert.qwen3_8_27b import base_convert
from tools.convert.qwen3_8_27b import calibrate, dflash, draft_head, recipe

from . import inventory


RECIPE_ID = "qwen3_8_27b-v2"

OFFICIAL_RESOURCE_SHA256 = {
    "frontend/tokenizer.json": (
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
    ),
    "frontend/tokenizer_config.json": (
        "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27"
    ),
    "frontend/chat_template.jinja": (
        "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
    ),
    "frontend/generation_config.json": (
        "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"
    ),
    "frontend/preprocessor_config.json": (
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"
    ),
    "frontend/video_preprocessor_config.json": (
        "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"
    ),
}

ResourcePayload = family_conversion.ResourcePayload
ObjectPlan = family_conversion.ObjectPlan


@dataclass(frozen=True, slots=True)
class ConversionPreflight:
    model_dir: Path
    config_summary: dict[str, object]
    source: recipe.SourcePreflight
    resources: tuple[ResourcePayload, ...]
    draft: draft_head.DraftHeadContext
    object_plan: ObjectPlan
    object_specs: tuple[inventory.StoredObjectSpec, ...]
    dflash_dir: Path | None = None
    dflash_config: dict[str, object] | None = None
    dflash_source: recipe.SourcePreflight | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def preflight_inventory() -> None:
    if (
        len(inventory.RESOURCE_SPECS),
        len(inventory.TEXT_CORE_TENSOR_SPECS),
        len(inventory.DRAFT_HEAD_TENSOR_SPECS),
        len(inventory.MTP_TENSOR_SPECS),
        len(inventory.VISION_TENSOR_SPECS),
        len(inventory.TENSOR_SPECS),
        len(inventory.OBJECT_SPECS),
    ) != (6, 771, 2, 12, 333, 1118, 1124):
        raise ValueError("registered inventory is incomplete")
    recipe.validate_recipe_coverage()


def object_specs(with_dflash: bool) -> tuple[inventory.StoredObjectSpec, ...]:
    return inventory.OBJECT_SPECS + (dflash.TENSOR_SPECS if with_dflash else ())


def build_object_plan(resources: Mapping[str, bytes], with_dflash: bool = False) -> ObjectPlan:
    preflight_inventory()
    return family_conversion.build_object_plan(object_specs(with_dflash), resources)


def load_resources(model_dir: str | Path) -> tuple[ResourcePayload, ...]:
    expected_names = tuple(OFFICIAL_RESOURCE_SHA256)
    spec_names = tuple(spec.name for spec in inventory.RESOURCE_SPECS)
    if spec_names != expected_names:
        raise ValueError(
            "converter resource inventory does not match the official Qwen3.8 profile: "
            f"expected {expected_names!r}, got {spec_names!r}"
        )
    resources = family_conversion.load_resources(model_dir, inventory.RESOURCE_SPECS)
    actual_names = tuple(resource.name for resource in resources)
    if actual_names != expected_names:
        raise ValueError(
            "Qwen3.8 frontend resource set mismatch: "
            f"expected {expected_names!r}, got {actual_names!r}"
        )
    for resource in resources:
        actual = hashlib.sha256(resource.data).hexdigest()
        expected = OFFICIAL_RESOURCE_SHA256[resource.name]
        if actual != expected:
            filename = resource.name.removeprefix("frontend/")
            raise ValueError(
                f"official Qwen3.8 resource hash mismatch for {filename}: "
                f"expected {expected}, got {actual}"
            )
    return resources


def preflight_conversion(
    model_dir: str | Path, dflash_dir: str | Path | None = None
) -> ConversionPreflight:
    model = Path(model_dir)
    config = family_conversion.load_json(model / "config.json")
    config_summary = base_convert.validate_config(config)
    preflight_inventory()
    source = recipe.preflight_sources(model)
    resources = load_resources(model)
    resource_map = {resource.name: resource.data for resource in resources}
    object_plan = build_object_plan(resource_map, dflash_dir is not None)
    ranking = _repo_root() / draft_head.DEFAULT_RANKING
    draft = draft_head.compute_shortlist(ranking, model)
    drafter = Path(dflash_dir) if dflash_dir is not None else None
    return ConversionPreflight(
        model_dir=model,
        config_summary=config_summary,
        source=source,
        resources=resources,
        draft=draft,
        object_plan=object_plan,
        object_specs=object_specs(drafter is not None),
        dflash_dir=drafter,
        dflash_config=dflash.validate_config(drafter) if drafter is not None else None,
        dflash_source=dflash.preflight(drafter) if drafter is not None else None,
    )


def materialize_tensor(
    spec: inventory.TensorSpec,
    reader: ShardReader,
    draft: draft_head.DraftHeadContext,
) -> torch.Tensor:
    return base_convert.materialize_tensor(spec, reader, draft)


def encode_tensor_payload(
    tensor: torch.Tensor,
    spec: inventory.TensorSpec,
    device: str | torch.device,
    importance: calibrate.Importance,
) -> bytes:
    return family_conversion.encode_tensor_payload(
        tensor, spec, device, importance.vectors.get(spec.name)
    )


def build_conversion_report(
    *,
    model_dir: str | Path,
    out_path: str | Path,
    arguments: Mapping[str, object],
    config_summary: Mapping[str, object],
    source_preflight: recipe.SourcePreflight,
    objects: Sequence[ArtifactObject],
    elapsed_seconds: float,
    final_bytes: int,
    device: torch.device,
    ranking_path: str | Path,
    importance: calibrate.Importance,
    importance_path: str | Path,
    revision: str | None = None,
    environment: Mapping[str, object] | None = None,
) -> dict[str, object]:
    report = family_conversion.build_conversion_report(
        identity=ArtifactIdentity(inventory.MODEL_ID, inventory.WEIGHTS_ID),
        target_key=inventory.TARGET_KEY,
        recipe_id=RECIPE_ID,
        repo_root=_repo_root(),
        model_dir=model_dir,
        out_path=out_path,
        arguments=arguments,
        config_summary=config_summary,
        source_preflight=source_preflight,
        objects=objects,
        elapsed_seconds=elapsed_seconds,
        final_bytes=final_bytes,
        device=device,
        ranking_path=ranking_path,
        revision=revision,
        environment_summary=environment,
    )
    report["calibration"] = {
        "path": str(Path(importance_path).resolve()),
        "sha256": importance.sha256,
        "weighted_objects": len(importance.vectors),
        "manifest": importance.manifest,
    }
    return report


def convert(
    model_dir: str | Path,
    out_path: str | Path,
    importance_path: str | Path,
    *,
    device: str | torch.device = "cuda",
    dflash_dir: str | Path | None = None,
) -> Path:
    started = time.perf_counter()
    model = Path(model_dir)
    output = Path(out_path)
    requested_device = str(device)
    resolved_device = pick_device(device)
    preflight = preflight_conversion(model, dflash_dir)
    importance = calibrate.load_importance(importance_path)

    print(
        f"preflight complete: {len(preflight.object_plan.objects)} objects, "
        f"{preflight.source.source_tensor_count} source tensors, device={resolved_device}",
        flush=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    resources = {resource.name: resource.data for resource in preflight.resources}
    drafter_reader = (
        dflash.open_reader(preflight.dflash_dir) if preflight.dflash_dir is not None else None
    )
    with ShardReader(model) as reader:
        with ArtifactWriter(
            output,
            ArtifactIdentity(inventory.MODEL_ID, inventory.WEIGHTS_ID),
            preflight.object_plan.specs,
        ) as writer:
            if writer.objects != preflight.object_plan.objects:
                raise RuntimeError("writer object plan differs from completed preflight")
            for index, spec in enumerate(preflight.object_specs, start=1):
                if isinstance(spec, inventory.ResourceSpec):
                    payload = resources[spec.name]
                elif spec.name in dflash.RECIPES_BY_NAME:
                    tensor = recipe.materialize_recipe(
                        dflash.RECIPES_BY_NAME[spec.name], drafter_reader, None
                    )
                    if tuple(tensor.shape) != spec.shape:
                        raise ValueError(f"{spec.name}: materialized shape {tuple(tensor.shape)}")
                    payload = encode_tensor_payload(tensor, spec, resolved_device, importance)
                    del tensor
                else:
                    tensor = materialize_tensor(spec, reader, preflight.draft)
                    payload = encode_tensor_payload(
                        tensor, spec, resolved_device, importance
                    )
                    del tensor
                writer.write(spec.name, payload)
                del payload
                print(
                    f"[{index}/{len(preflight.object_specs)}] {spec.name}",
                    flush=True,
                )
    if drafter_reader is not None:
        drafter_reader.close()

    elapsed = time.perf_counter() - started
    final_bytes = output.stat().st_size
    ranking = _repo_root() / draft_head.DEFAULT_RANKING
    arguments = {
        "model": str(model_dir),
        "out": str(out_path),
        "importance": str(importance_path),
        "device": requested_device,
    }
    if dflash_dir is not None:
        arguments["dflash"] = str(dflash_dir)
    report = build_conversion_report(
        model_dir=model,
        out_path=output,
        arguments=arguments,
        config_summary=preflight.config_summary,
        source_preflight=preflight.source,
        objects=preflight.object_plan.objects,
        elapsed_seconds=elapsed,
        final_bytes=final_bytes,
        device=resolved_device,
        ranking_path=ranking,
        importance=importance,
        importance_path=importance_path,
    )
    if preflight.dflash_config is not None:
        report["dflash"] = {
            "path": str(preflight.dflash_dir),
            **preflight.dflash_config,
            "source_tensor_count": preflight.dflash_source.source_tensor_count,
            "objects": len(dflash.TENSOR_SPECS),
        }
    report_path = Path(str(output) + ".conversion.json")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        f"complete: {final_bytes} bytes in {elapsed:.1f}s; report={report_path}",
        flush=True,
    )
    return report_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--importance", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dflash", type=Path, help="DFlash 2 drafter checkpoint directory")
    args = parser.parse_args(argv)
    convert(args.model, args.out, args.importance, device=args.device, dflash_dir=args.dflash)


if __name__ == "__main__":
    main()
