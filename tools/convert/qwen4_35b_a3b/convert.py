"""Convert Qwen4-35B-A3B into its ``.ninfer`` product artifact.

Canonical invocation (pinned Qwen4 environment, repository root)::

    PYTHONPATH=. /volume/venvs/qwen4-ref/bin/python -m tools.convert.qwen4_35b_a3b.convert \
      --model /volume/models/Qwen4-35B-A3B \
      --importance /volume/models/calibration/qwen4_35b_a3b/importance-20261207.safetensors \
      --out /volume/models/qwen4_35b_a3b.ninfer \
      --quality /volume/work/qwen4/convert/quality.json

The importance file comes from :mod:`tools.convert.qwen4_35b_a3b.calibrate`; every
object it names is encoded with its per-column (per-expert for the routed
experts) importance, the rest with equal column weights.

The PLE n-gram table is the last object and the only one whose format varies.
``--reuse BASE`` copies byte for byte every object the importance does not weight
and ``BASE`` stores with the planned descriptor, including the table when ``BASE``
stores it in ``--ple-format``; only the remaining objects (weighted, or with a changed
format) are encoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Iterator, Mapping, Sequence

import torch

from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter
from tools.artifact.layouts import row_record_bytes
from tools.convert.common import conversion as family_conversion
from tools.convert.common.quantize import pick_device, quantize_and_encode_records
from tools.convert.qwen3_8_27b.calibrate import Importance
from tools.convert.common.safetensors import ShardReader

from . import calibrate, inventory, recipe


RECIPE_ID = "qwen4_35b_a3b-v4"
# Grouped formats and the NL4 super-block format each have their own encoder profile.
ENCODER_PROFILES = {
    "grouped": "WEIGHTED_SCALE_SEARCH_F16_RECIP_RNE_V2",
    "superblock": "SUPERBLOCK_CODEBOOK_SEARCH_V1",
}
# Resident-weight budget of the 24 GB plan: ~20.6 GiB, leaving room for 262,144
# positions of rk4v4 KV with index keys plus workspace.
DEVICE_BUDGET_BYTES = int(20.6 * 2**30)
GGUF_EVIDENCE = {
    "source": "unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M (tensor-info header)",
    "ffn_down_exps": {"Q6_K": list(range(32, 40)), "Q5_K": "layers 0-31 and MTP"},
    "ffn_gate_up_exps": {"IQ4_XS": list(range(8)), "Q5_K": list(range(32, 41)), "Q4_K": "other"},
    "per_layer_token_embd": "IQ4_NL",
    "hc_down_up_and_output_hc": "Q8_0",
    "output": "Q8_0",
    "token_embd": "Q5_K",
}

_ROOT_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "tie_word_embeddings": False,
    "image_token_id": 248056,
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
}
_TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "hidden_size": inventory.HIDDEN,
    "num_hidden_layers": len(inventory.TEXT_LAYERS),
    "vocab_size": inventory.VOCAB_ROWS,
    "tie_word_embeddings": False,
    "rms_norm_eps": 1e-06,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "partial_rotary_factor": 0.25,
    "output_gate_type": "sigmoid",
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": inventory.STREAMS,
    "hc_lowrank": inventory.HC_RANK,
    "ngram_size": inventory.NGRAM_SIZE,
    "heads_per_ngram": inventory.NGRAM_HEADS // (inventory.NGRAM_SIZE - 1),
    "ngram_vocab_size_base": inventory.NGRAM_VOCAB_BASE,
    "make_ngram_vocab_size_divisible_by": inventory.NGRAM_ROW_DIVISOR,
    "split_ngram_parts": inventory.PLE_TABLE_SHARDS,
    "ple_layer_ids": [inventory.PLE_LAYER + 1],
    "ple_embed_dim": inventory.HIDDEN,
    "ple_conv_kernel_size": 4,
    "mtp_num_hidden_layers": 1,
}
_ROPE_CONFIG = {
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "mrope_section": [11, 11, 10],
    "mrope_interleaved": True,
}
_VISION_CONFIG = {
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "out_hidden_size": inventory.HIDDEN,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 2304,
    "deepstack_visual_indexes": [],
}

EXPECTED_OBJECT_COUNTS = {
    "resources": 5,
    "text": 801,
    "mtp": 26,
    "vision": 333,
    "ple_table": 1,
}
EXPECTED_DEVICE_TENSOR_BYTES = 22_753_098_208
EXPECTED_DEVICE_ARENA_BYTES = 22_753_108_480
EXPECTED_COMPONENT_BYTES = {
    "token_embedding": 540_344_320,
    "hyper_connections": 367_542_272,
    "dense_text": 1_558_809_600,
    "routed_experts": 18_454_937_600,
    "ple_dense": 22_396_928,
    "output_head": 397_312_000,
    "mtp": 518_612_992,
    "vision": 893_142_496,
}
EXPECTED_PLE_TABLE_BYTES = {
    inventory.Q4: 10_880_243_712,
    inventory.W8: 21_760_487_424,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def component(name: str) -> str:
    """Resident group of one device tensor, as the memory budget counts it."""

    if name.startswith("vision/"):
        return "vision"
    if name.startswith("mtp/"):
        return "mtp"
    if name == "text/token_embedding":
        return "token_embedding"
    if name == "text/output_head":
        return "output_head"
    if name.startswith("text/ple/"):
        return "ple_dense"
    if "_hc/" in name or name.startswith("text/final_mixer/"):
        return "hyper_connections"
    if "/moe/routed_" in name:
        return "routed_experts"
    return "dense_text"


def component_bytes() -> dict[str, int]:
    out = {name: 0 for name in EXPECTED_COMPONENT_BYTES}
    for spec in inventory.DEVICE_TENSOR_SPECS:
        out[component(spec.name)] += family_conversion.tensor_payload_bytes((spec,))
    return out


def validate_config(config: Mapping[str, object]) -> dict[str, object]:
    """Validate every checkpoint fact that fixes storage or execution shape."""

    family_conversion.check_members("config", config, _ROOT_CONFIG)
    text = config.get("text_config")
    vision = config.get("vision_config")
    if not isinstance(text, Mapping) or not isinstance(vision, Mapping):
        raise ValueError("config.json must contain text_config and vision_config")
    family_conversion.check_members("text_config", text, _TEXT_CONFIG)
    expected_layer_types = [
        "full_attention" if layer in inventory.QSA_LAYERS else "linear_attention"
        for layer in inventory.TEXT_LAYERS
    ]
    if text.get("layer_types") != expected_layer_types:
        raise ValueError("text_config.layer_types does not match the 40-layer QSA/GDN schedule")
    mtp = text.get("mtp")
    if not isinstance(mtp, Mapping) or mtp.get("layer_types") != ["full_attention"]:
        raise ValueError("text_config.mtp must describe one full-attention layer")
    rope = text.get("rope_parameters")
    if not isinstance(rope, Mapping):
        raise ValueError("text_config.rope_parameters is missing")
    family_conversion.check_members("text_config.rope_parameters", rope, _ROPE_CONFIG)
    family_conversion.check_members("vision_config", vision, _VISION_CONFIG)
    return {
        "architecture": config["architectures"][0],
        "model_type": config["model_type"],
        "text": {name: text[name] for name in _TEXT_CONFIG},
        "qsa_layers": list(inventory.QSA_LAYERS),
        "rope": {name: rope[name] for name in _ROPE_CONFIG},
        "vision": {name: vision[name] for name in _VISION_CONFIG},
    }


def preflight_inventory() -> None:
    """Prove the target-private inventory before any payload is written."""

    counts = {
        "resources": len(inventory.RESOURCE_SPECS),
        "text": len(inventory.TEXT_CORE_TENSOR_SPECS),
        "mtp": len(inventory.MTP_TENSOR_SPECS),
        "vision": len(inventory.VISION_TENSOR_SPECS),
        "ple_table": 1,
    }
    if counts != EXPECTED_OBJECT_COUNTS:
        raise ValueError(f"target inventory drifted: {counts}")
    device = inventory.DEVICE_TENSOR_SPECS
    if family_conversion.tensor_payload_bytes(device) != EXPECTED_DEVICE_TENSOR_BYTES:
        raise ValueError("device tensor byte total drifted")
    if family_conversion.device_arena_bytes(device) != EXPECTED_DEVICE_ARENA_BYTES:
        raise ValueError("device arena byte total drifted")
    if component_bytes() != EXPECTED_COMPONENT_BYTES:
        raise ValueError(f"component byte totals drifted: {component_bytes()}")
    for ple_format, expected in EXPECTED_PLE_TABLE_BYTES.items():
        actual = family_conversion.tensor_payload_bytes((inventory.ple_table_spec(ple_format),))
        if actual != expected:
            raise ValueError(f"{ple_format} PLE table bytes drifted: {actual}")
    recipe.validate_recipe_coverage()


def load_resources(model_dir: Path) -> tuple[family_conversion.ResourcePayload, ...]:
    """Read the five frontend resources and require their pinned SHA-256 values."""

    resources = []
    for name, (relative, expected) in inventory.RESOURCE_SOURCES.items():
        data = (model_dir / relative).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"{relative}: SHA-256 {actual} != pinned {expected}")
        resources.append(family_conversion.ResourcePayload(name, data))
    return tuple(resources)


def _ple_table_chunks(
    reader: ShardReader, ple_format: str, device: torch.device
) -> Iterator[memoryview]:
    """Encode the 128 checkpoint shards in numeric order, one shard at a time."""

    for shard in recipe.PLE_SHARD_SOURCES:
        rows = reader.get(shard.name)
        if tuple(rows.shape) != shard.shape or rows.dtype != torch.bfloat16:
            raise ValueError(f"{shard.name}: expected BF16 {shard.shape}")
        records = quantize_and_encode_records(rows, ple_format, device=device)
        del rows
        yield memoryview(records.cpu().numpy()).cast("B")
        del records


def _reusable_base(base: Artifact, objects, encoded) -> tuple[frozenset[str], bool]:
    """The non-table objects ``base`` stores with the planned descriptor, and whether its
    n-gram table is stored in the planned format as well.

    Objects in ``encoded`` are encoded afresh. So is every object whose stored descriptor
    differs from the plan (a changed storage choice), which is reported.
    """

    if (base.identity.model_id, base.identity.weights_id) != (
        inventory.MODEL_ID,
        inventory.WEIGHTS_ID,
    ):
        raise ValueError(f"--reuse artifact identity differs: {base.identity}")
    reusable, changed = set(), []
    for planned in objects[:-1]:
        if planned.name in encoded:
            continue
        stored = base.find(planned.name)
        if planned.to_json() | {"offset": 0} == stored.to_json() | {"offset": 0}:
            reusable.add(planned.name)
        else:
            changed.append(planned.name)
    if changed:
        print(f"--reuse: {len(changed)} objects differ from the plan and are encoded "
              f"(first {changed[0]})", flush=True)
    table = objects[-1]
    return frozenset(reusable), (
        table.to_json() | {"offset": 0} == base.find(table.name).to_json() | {"offset": 0})


def _quality_summary(path: Path) -> dict[str, object]:
    """The gate result and the per-arm rows of the storage-choice measurement."""

    report = json.loads(path.read_text(encoding="utf-8"))
    arms = ("bf16", *(f"ple-{f}" for f in inventory.PLE_TABLE_FORMATS), "hc-w8", "hc-w8-final-bf16")
    scopes = {}
    for scope, rows in report["results"].items():
        scopes[scope] = {
            "vs_fp32": {a: rows["vs_fp32"][a] for a in arms if a in rows.get("vs_fp32", {})},
            "next_token": {
                a: rows["next_token"][a]
                for a in ("fp32", *arms)
                if a in rows.get("next_token", {})
            },
        }
    return {
        "path": str(path.resolve()),
        "windows": report["windows"],
        "corpus": report["corpus"],
        "oracle": report["oracle"],
        "primary_scope": report["primary_scope"],
        "decisions": report["decisions"],
        "decisions_all_tokens": report.get("decisions_all_tokens"),
        "results": scopes,
    }


def build_conversion_report(
    *,
    model_dir: Path,
    out_path: Path,
    arguments: Mapping[str, object],
    config_summary: Mapping[str, object],
    source_preflight: recipe.SourcePreflight,
    ple_hash: Mapping[str, object],
    objects,
    elapsed_seconds: float,
    final_bytes: int,
    device: torch.device,
    ple_format: str,
    quality: Mapping[str, object] | None,
    importance: Importance,
    importance_path: Path,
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
        ranking_path=None,
    )
    table = inventory.ple_table_spec(ple_format)
    selected = None if quality is None else quality["decisions"]["ple"]["selected_format"]
    report["storage"] = {
        "encoder_profiles": dict(ENCODER_PROFILES),
        "device_tensor_bytes": EXPECTED_DEVICE_TENSOR_BYTES,
        "device_arena_bytes": EXPECTED_DEVICE_ARENA_BYTES,
        "device_budget_bytes": DEVICE_BUDGET_BYTES,
        "component_bytes": dict(EXPECTED_COMPONENT_BYTES),
        "routed_expert_formats": dict(zip(("gate_up", "down"), inventory.ROUTED_EXPERT_FORMATS)),
        "gguf_evidence": GGUF_EVIDENCE,
    }
    report["ple_table"] = {
        "object": table.name,
        "placement": "MappedHost",
        "layout": table.layout,
        "format": ple_format,
        "selected_by_gate": selected,
        "rows": inventory.PLE_TABLE_ROWS,
        "record_bytes": row_record_bytes(ple_format),
        "mapped_host_bytes": EXPECTED_PLE_TABLE_BYTES[ple_format],
        "format_bytes": dict(EXPECTED_PLE_TABLE_BYTES),
        "hash": dict(ple_hash),
    }
    report["calibration"] = {
        "path": str(importance_path.resolve()),
        "sha256": importance.sha256,
        "weighted_objects": len(importance.vectors),
        "manifest": importance.manifest,
    }
    report["quality"] = quality
    return report


def convert(
    model_dir: Path,
    out_path: Path,
    *,
    importance_path: Path,
    ple_format: str,
    quality_path: Path | None,
    reuse: Path | None,
    device: str = "cuda",
    report_only: bool = False,
) -> Path:
    """Run the conversion and write the report beside the artifact.

    ``report_only`` rewrites the report of an existing artifact whose directory
    equals the plan, for instance after a later quality measurement.
    """

    started = time.perf_counter()
    resolved_device = pick_device(device)
    config_summary = validate_config(family_conversion.load_json(model_dir / "config.json"))
    preflight_inventory()
    source, ple_hash = recipe.preflight_sources(model_dir)
    importance = calibrate.load_importance(importance_path)
    quality = None if quality_path is None else _quality_summary(quality_path)
    resources = {resource.name: resource.data for resource in load_resources(model_dir)}
    plan = family_conversion.build_object_plan(inventory.object_specs(ple_format), resources)
    if plan.objects[-1].name != inventory.PLE_TABLE_OBJECT:
        raise ValueError("the PLE table must be the last object")
    print(
        f"preflight complete: {len(plan.objects)} objects, {source.source_tensor_count} "
        f"source tensors, PLE {ple_format}, device={resolved_device}",
        flush=True,
    )

    report_path = Path(str(out_path) + ".conversion.json")
    if report_only:
        with Artifact.open(out_path) as existing:
            if [o.to_json() for o in existing.objects] != [o.to_json() for o in plan.objects]:
                raise ValueError(f"{out_path} does not match the planned directory")
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        return _write_report(
            report_path, previous["arguments"] | {"quality": str(quality_path)},
            model_dir, out_path, config_summary, source, ple_hash, plan.objects,
            previous["elapsed_seconds"], resolved_device, ple_format, quality,
            importance, importance_path,
        )

    device_specs = {spec.name: spec for spec in inventory.DEVICE_TENSOR_SPECS}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base = Artifact.open(reuse) if reuse is not None else None
    reusable, reuse_table = frozenset(), False
    try:
        if base is not None:
            reusable, reuse_table = _reusable_base(base, plan.objects, importance.vectors)
        with (
            ShardReader.from_index(model_dir / "model.safetensors.index.json") as reader,
            ArtifactWriter(
                out_path, ArtifactIdentity(inventory.MODEL_ID, inventory.WEIGHTS_ID), plan.specs
            ) as writer,
        ):
            for index, obj in enumerate(plan.objects[:-1], start=1):
                weights = importance.vectors.get(obj.name)
                if obj.name in reusable:
                    payload = base.payload(obj.name)
                elif obj.name in resources:
                    payload = resources[obj.name]
                else:
                    spec = device_specs[obj.name]
                    tensor = recipe.materialize_recipe(
                        recipe.DEVICE_RECIPES_BY_NAME[obj.name], reader
                    )
                    payload = family_conversion.encode_tensor_payload(
                        tensor, spec, resolved_device, weights
                    )
                    del tensor
                writer.write(obj.name, payload)
                del payload
                print(f"[{index}/{len(plan.objects)}] {obj.name}", flush=True)
            writer.write(
                inventory.PLE_TABLE_OBJECT,
                base.payload(inventory.PLE_TABLE_OBJECT)
                if reuse_table
                else _ple_table_chunks(reader, ple_format, resolved_device),
            )
            print(f"[{len(plan.objects)}/{len(plan.objects)}] {inventory.PLE_TABLE_OBJECT}",
                  flush=True)
    finally:
        if base is not None:
            base.close()

    elapsed = time.perf_counter() - started
    arguments = {
        "model": str(model_dir),
        "importance": str(importance_path),
        "out": str(out_path),
        "ple_format": ple_format,
        "quality": None if quality_path is None else str(quality_path),
        "reuse": None if reuse is None else str(reuse),
        "device": device,
    }
    return _write_report(
        report_path, arguments, model_dir, out_path, config_summary, source, ple_hash,
        plan.objects, elapsed, resolved_device, ple_format, quality, importance, importance_path,
    )


def _write_report(
    report_path, arguments, model_dir, out_path, config_summary, source, ple_hash,
    objects, elapsed, device, ple_format, quality, importance, importance_path,
) -> Path:
    final_bytes = out_path.stat().st_size
    report = build_conversion_report(
        model_dir=model_dir,
        out_path=out_path,
        arguments=arguments,
        config_summary=config_summary,
        source_preflight=source,
        ple_hash=ple_hash,
        objects=objects,
        elapsed_seconds=elapsed,
        final_bytes=final_bytes,
        device=device,
        ple_format=ple_format,
        quality=quality,
        importance=importance,
        importance_path=importance_path,
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"complete: {final_bytes} bytes; report={report_path}", flush=True)
    return report_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--importance", required=True, type=Path, help="calibrate.py importance file"
    )
    parser.add_argument(
        "--ple-format", choices=inventory.PLE_TABLE_FORMATS, default=inventory.DEFAULT_PLE_FORMAT
    )
    parser.add_argument(
        "--quality", type=Path, help="quality.py report to embed; its gate selects the format"
    )
    parser.add_argument(
        "--reuse", type=Path, help="artifact whose unweighted objects are copied unchanged"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--report-only", action="store_true", help="rewrite the report of an existing --out"
    )
    args = parser.parse_args(argv)
    convert(
        args.model,
        args.out,
        importance_path=args.importance,
        ple_format=args.ple_format,
        quality_path=args.quality,
        reuse=args.reuse,
        device=args.device,
        report_only=args.report_only,
    )


if __name__ == "__main__":
    main()
