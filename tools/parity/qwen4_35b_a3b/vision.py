"""Qwen4 Vision against the pinned reference, from ``ninfer_qwen4_35b_a3b_vision_runner`` dumps.

``prompt``
    The dump's token ids and axis-major ``[3, L]`` MRoPE positions (and ``rope_delta``) must
    equal, exactly, the checkpoint's own ``Qwen4VLProcessor`` (``encoding_qwen4`` rendering,
    thinking off, generation prompt) and the pinned ``get_rope_index``. Grids are compared, and
    the processor's ``pixel_values`` against the dump's patches (reported).
``tower``
    The dump's BF16 merged embeddings ``[N, 2048]`` against the pinned HF vision tower in FP32
    with the artifact's decoded vision weights, fed the dump's own patches. Criterion: NInfer's
    relative L2 at most ``TOWER_FLOOR_RATIO`` times that of the same tower run in BF16 (the BF16
    floor). Reported: the tower on the processor's pixels with decoded and checkpoint weights.
``text``
    The U1 Text oracle in FP32 on the decoded artifact (``artifact_arms``' ``artifact`` arm) over
    the prompt plus the dump's greedy answer, with the pad ids as PLE ids and the reference MRoPE
    positions, in two arms: NInfer's merged rows scattered at the placeholders (``ninfer_rows``,
    the Text path alone, held to the Qwen4 runtime gate ``TEXT_MEAN_KL``, ``TEXT_TOP1``) and the
    FP32 tower's rows on the processor's pixels (``fp32_tower``, end to end, reported). Per
    answer position: KL(reference || NInfer) of the softmax and top-1 agreement. The KL between
    the two oracle arms (``input_sensitivity``) is how far the tower's BF16 floor alone moves the
    answer; ``ninfer_rows`` passes the runtime gate or stays within that sensitivity (mean KL at
    most ``TOWER_FLOOR_RATIO`` times, top-1 within ``SENSITIVITY_TOP1_MARGIN``).

``--kind text`` (a runner ``text`` dump, no media) runs the prompt and Text checks alone: the
Text-only control for the same harness and decode route.

    python -m tools.parity.qwen4_35b_a3b.vision --dump DIR --kind image|video|text \\
        [--media PATH] --question TEXT --artifact A.ninfer [--model CHECKPOINT] [--skip-text] \\
        [--out JSON]

Needs torch, torchvision, av and pillow beside the pinned transformers.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open

from tools.artifact.container import Artifact
from tools.convert.qwen4_35b_a3b import recipe
from tools.convert.qwen4_35b_a3b.quality import _oracle
from tools.parity.qwen4_35b_a3b.artifact_arms import (
    TEXT,
    ArtifactArm,
    _apply,
    _parameters,
    _quantized,
    arm_head,
    decoded_sources,
)

HIDDEN = 2048
DOMAIN = 248077  # the token domain NInfer reads out; the head pads to 248320 rows
# NInfer's relative L2 to the FP32 tower may exceed the pinned tower's own BF16 execution
# (the BF16 floor, which grows with the patch count) by at most this factor.
TOWER_FLOOR_RATIO = 1.25
# The Qwen4 runtime gate: NInfer against FP32 math on the decoded artifact.
TEXT_MEAN_KL = 0.01607
TEXT_TOP1 = 0.9589
# A media answer may instead stay within the input sensitivity: the FP32 Text oracle's own movement
# between NInfer's BF16 rows and the FP32 tower's rows (mean KL times TOWER_FLOOR_RATIO, top-1
# within this margin).
SENSITIVITY_TOP1_MARGIN = 0.02


def reference_processor(model_dir: Path):
    """The checkpoint's processor, built without AutoProcessor's remote-code import check."""

    from tokenizers import AddedToken  # noqa: PLC0415
    from transformers import AutoImageProcessor, AutoVideoProcessor  # noqa: PLC0415

    root = Path(tempfile.mkdtemp())
    (root / "q4ref").mkdir()
    (root / "q4ref" / "__init__.py").write_text("")
    for name in ("tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py"):
        shutil.copy(model_dir / name, root / "q4ref" / name)
    sys.path.insert(0, str(root))
    tokenization = importlib.import_module("q4ref.tokenization_qwen4")
    processing = importlib.import_module("q4ref.processing_qwen4")
    config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer = tokenization.Qwen4Tokenizer(
        vocab_file=str(model_dir / "tiktoken.model"),
        eos_token=config["eos_token"],
        pad_token=config["pad_token"],
        additional_special_tokens=config["additional_special_tokens"],
        added_tokens_decoder={
            int(k): AddedToken(**v) for k, v in config["added_tokens_decoder"].items()
        },
    )
    video_processor = AutoVideoProcessor.from_pretrained(model_dir, local_files_only=True)
    # The pinned default decoder is torchcodec; PyAV (both FFmpeg) decodes the same frames,
    # and frame sampling stays the processor's own.
    def fetch_videos(self, video, sample_indices_fn=None):
        from transformers.video_utils import load_video  # noqa: PLC0415

        if isinstance(video, list):
            return list(zip(*[self.fetch_videos(v, sample_indices_fn=sample_indices_fn)
                              for v in video]))
        return load_video(video, backend="pyav", sample_indices_fn=sample_indices_fn)

    video_processor.fetch_videos = MethodType(fetch_videos, video_processor)
    return processing.Qwen4VLProcessor(
        image_processor=AutoImageProcessor.from_pretrained(model_dir, local_files_only=True),
        tokenizer=tokenizer,
        video_processor=video_processor,
    )


def rope_index(q, config, input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw):
    """The pinned ``Qwen4MoeModel.get_rope_index`` without building the model."""

    model = SimpleNamespace(config=config)
    model.get_vision_position_ids = MethodType(q.Qwen4MoeModel.get_vision_position_ids, model)
    return q.Qwen4MoeModel.get_rope_index(
        model, input_ids, mm_token_type_ids, image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
    )


def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a, e = actual.double(), expected.double()
    rows = torch.nn.functional.cosine_similarity(a, e, dim=-1)
    return {
        "relative_l2": float((a - e).norm() / e.norm()),
        "cosine": float(torch.nn.functional.cosine_similarity(a.flatten(), e.flatten(), dim=0)),
        "min_row_cosine": float(rows.min()),
        "max_abs": float((a - e).abs().max()),
    }


def report_ratio(actual: torch.Tensor, expected: torch.Tensor, floor: dict[str, float]) -> float:
    return metrics(actual, expected)["relative_l2"] / floor["relative_l2"]


def vision_state(model_dir: Path, module: torch.nn.Module) -> dict[str, torch.Tensor]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for name in module.state_dict():
        key = "model.visual." + name
        with safe_open(model_dir / index[key], framework="pt", device="cpu") as f:
            state[name] = f.get_tensor(key).float()
    return state


def decoded_vision(artifact: Artifact) -> dict[str, torch.Tensor]:
    """Every quantized vision object decoded exactly, keyed by the tower's parameter names."""

    out = {}
    for item in recipe.DEVICE_RECIPE_SPECS:
        if item.object_name.startswith("vision/") and _quantized(artifact, item.object_name):
            for key, value in decoded_sources(artifact, item.object_name).items():
                out[key.removeprefix("model.visual.")] = value.float().cpu()
    return out


@torch.inference_mode()
def towers(q, config, model_dir, artifact, pixels, patches, grid):
    """Merged rows ``[N, 2048]`` of the pinned tower: on NInfer's patches with decoded weights in
    FP32 (``decoded``) and in BF16 (``decoded_bf16``, the BF16 floor); on the processor's pixels
    with decoded weights (``reference``, the Text oracle's rows, and ``reference_bf16``) and with
    checkpoint weights (``checkpoint`` and ``checkpoint_bf16``), each in FP32 and BF16."""

    vision_config = config.vision_config
    vision_config._attn_implementation = "sdpa"
    tower = q.Qwen4MoeVisionModel._from_config(vision_config, torch_dtype=torch.float32)
    checkpoint = vision_state(model_dir, tower)
    decoded = decoded_vision(artifact)
    grid = grid.cuda()
    out = {}
    for label, overrides, dtype, source in (
        ("decoded", decoded, torch.float32, patches),
        ("decoded_bf16", decoded, torch.bfloat16, patches),
        ("reference", decoded, torch.float32, pixels),
        ("reference_bf16", decoded, torch.bfloat16, pixels),
        ("checkpoint", {}, torch.float32, pixels),
        ("checkpoint_bf16", {}, torch.bfloat16, pixels),
    ):
        tower.float().load_state_dict(checkpoint | overrides, strict=True)
        tower.to(device="cuda", dtype=dtype).eval()
        out[label] = tower(source.cuda().to(dtype), grid_thw=grid).pooler_output.float().cpu()
        tower.cpu()
        torch.cuda.empty_cache()
    return out, sorted(decoded)


@torch.inference_mode()
def text_logits(score, checkpoint, model_dir, artifact_path, ids, visual_arms, visual_mask,
                positions, rows):
    """FP32 oracle logits of ``rows`` positions of ``ids``, one tensor per ``(visual_rows, text)``
    entry of ``visual_arms``: the visual rows scattered at the placeholders, and the Text weights
    the decoded artifact's (``"artifact"``) or the checkpoint's (``"checkpoint"``)."""

    q = score.q
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    c = score.config(model_dir, 40)
    fp32 = checkpoint.Checkpoint(model_dir, torch.float32)
    rotary = q.Qwen4MoeTextRotaryEmbedding(c).cuda()
    artifact = Artifact.open(artifact_path)
    arm = ArtifactArm("artifact", artifact)
    texts = [text for _, text in visual_arms]
    x = torch.tensor([ids], device="cuda")

    def use(module, prefix, original, text):
        # Each Text arm sets every parameter it reads, so arms never inherit one another's.
        _apply(module, prefix, original)
        if text == "artifact":
            _apply(module, prefix, arm.sources(prefix, original))

    prefix = TEXT + ".embed_tokens"
    embed = score.build(fp32, prefix, torch.nn.Embedding, c.vocab_size, c.hidden_size)
    original = _parameters(embed, prefix)
    base = {}
    for text in set(texts):
        use(embed, prefix, original, text)
        base[text] = embed(x)
    del embed, original
    mask = torch.from_numpy(visual_mask).cuda()
    hs = []
    for visual_rows, text in visual_arms:
        emb = base[text].clone()
        emb[0, mask] = visual_rows.cuda().float()
        hs.append(emb.repeat(1, 1, c.hc_count))
    first = next(iter(base.values()))
    inputs = score.decoder_inputs(c, rotary, first, x)
    inputs["position_embeddings"] = rotary(first, torch.from_numpy(positions)[:, None, :].cuda())
    rows_table = arm.rows()
    for i in range(c.num_hidden_layers):
        prefix = f"{TEXT}.layers.{i}"
        layer = score.build(fp32, prefix, q.Qwen4MoeTextDecoderLayer, c, i)
        original = _parameters(layer, prefix)
        table = layer.ple.ple_embedding.ngram_embedding if layer.ple is not None else None
        for j, text in enumerate(texts):
            use(layer, prefix, original, text)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = (
                    rows_table if text == "artifact" else table)
            hs[j] = layer(hs[j], **inputs)
        del layer, original, table
        torch.cuda.empty_cache()
    prefix = TEXT + ".hyper_connection_mixer"
    mixer = score.build(fp32, prefix, q.Qwen4MoeTextGatedResidual, c, use_combine=False)
    original = _parameters(mixer, prefix)
    picked = torch.tensor(rows, device="cuda")
    hidden = []
    for h, text in zip(hs, texts):
        use(mixer, prefix, original, text)
        hidden.append(mixer(h)[0, picked])
    del mixer, hs, original
    torch.cuda.empty_cache()
    heads = {}
    if "artifact" in texts:
        heads["artifact"] = arm_head({"kind": "artifact", "path": str(artifact_path)})
    if "checkpoint" in texts:
        heads["checkpoint"] = score.build(fp32, "lm_head", torch.nn.Linear, c.hidden_size,
                                          c.vocab_size, bias=False).weight.cuda()
    return [(value.float() @ heads[text].T).double().cpu() for value, text in zip(hidden, texts)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--kind", choices=("image", "video", "text"), required=True)
    parser.add_argument("--media", type=Path)
    parser.add_argument("--question", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=Path(os.environ.get("NINFER_QWEN4_CHECKPOINT",
                                                    "/volume/models/Qwen4-35B-A3B")))
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    score, checkpoint = _oracle()
    q = score.q
    from transformers.models.qwen4_moe import configuration_qwen4_moe  # noqa: PLC0415

    config = configuration_qwen4_moe.Qwen4MoeConfig.from_pretrained(args.model,
                                                                    local_files_only=True)
    dump = json.loads((args.dump / "prompt.json").read_text())
    report: dict[str, object] = {"media": str(args.media), "kind": args.kind}
    failures = []

    # Prompt: ids, grids, positions.
    processor = reference_processor(args.model)
    visual = args.kind != "text"
    if visual and args.media is None:
        parser.error("--media is required for image and video")
    content = [{"type": args.kind, "path": str(args.media)}] if visual else []
    message = [{"role": "user", "content": content + [{"type": "text", "text": args.question}]}]
    batch = processor.apply_chat_template(message, tokenize=True, return_dict=True,
                                          add_generation_prompt=True, enable_thinking=False,
                                          return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    if "mm_token_type_ids" not in batch:
        batch["mm_token_type_ids"] = torch.zeros_like(batch["input_ids"])
    pixels = batch.get("pixel_values" if args.kind == "image" else "pixel_values_videos")
    grid = batch.get("image_grid_thw" if args.kind == "image" else "video_grid_thw")
    position_ids, delta = rope_index(
        q, config, batch["input_ids"], batch["mm_token_type_ids"],
        batch.get("image_grid_thw"), batch.get("video_grid_thw"))
    positions = position_ids[:, 0].numpy().astype(np.int64)
    ninfer_positions = np.asarray(dump["positions"], dtype=np.int64).reshape(3, -1)
    grids = [item["grid"] for item in dump["items"]]
    prompt = {
        "tokens": len(ids),
        "ids_equal": ids == dump["token_ids"],
        "grids": {"reference": grid.tolist() if visual else [], "ninfer": grids},
        "positions_equal": positions.shape == ninfer_positions.shape
        and bool((positions == ninfer_positions).all()),
        "rope_delta": {"reference": int(delta.item()), "ninfer": dump["rope_delta"]},
    }
    patches = np.fromfile(args.dump / "patches.f32", dtype=np.float32).reshape(-1, 1536)
    if visual and patches.shape == tuple(pixels.shape):
        diff = np.abs(patches - pixels.float().numpy())
        prompt["pixels"] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                            "exact_fraction": float((diff == 0).mean())}
    elif visual:
        prompt["pixels"] = {"shape_reference": list(pixels.shape), "shape_ninfer": list(patches.shape)}
    report["prompt"] = prompt
    if not (prompt["ids_equal"] and prompt["positions_equal"]
            and prompt["rope_delta"]["reference"] == prompt["rope_delta"]["ninfer"]):
        failures.append("prompt ids or positions differ from the reference")

    # Tower.
    merged = torch.from_numpy(
        np.fromfile(args.dump / "merged.bf16", dtype=np.uint16).astype(np.int32) << 16
    ).view(torch.float32).reshape(-1, HIDDEN)
    if visual:
        artifact = Artifact.open(args.artifact)
        reference, decoded_names = towers(q, config, args.model, artifact, pixels,
                                          torch.from_numpy(patches), grid)
        floor = metrics(reference["decoded_bf16"], reference["decoded"])
        report["tower"] = {
            "rows": merged.shape[0],
            "decoded_objects": len(decoded_names),
            **{label: metrics(merged, value) for label, value in reference.items()},
            "bf16_floor": floor,
            "floor_ratio": report_ratio(merged, reference["decoded"], floor),
        }
        if not report["tower"]["floor_ratio"] <= TOWER_FLOOR_RATIO:
            failures.append("merged embeddings exceed the tower criterion")

    # Text over the answer span.
    if not args.skip_text:
        generated = dump["generated"]
        sequence = ids + generated[:-1]
        mm = torch.cat([batch["mm_token_type_ids"][0],
                        torch.zeros(len(generated) - 1, dtype=batch["mm_token_type_ids"].dtype)])
        full_positions, _ = rope_index(
            q, config, torch.tensor([sequence]), mm[None],
            batch.get("image_grid_thw"), batch.get("video_grid_thw"))
        visual_mask = (mm != 0).numpy()
        rows = list(range(len(ids) - 1, len(sequence)))
        arms = {"ninfer_rows": (merged, "artifact")}
        if visual:
            arms |= {
                "fp32_tower": (reference["reference"], "artifact"),
                "bf16_tower": (reference["reference_bf16"], "artifact"),
                "checkpoint_tower": (reference["checkpoint"], "artifact"),
                "checkpoint_bf16_tower": (reference["checkpoint_bf16"], "artifact"),
                "fp32_checkpoint": (reference["checkpoint"], "checkpoint"),
            }
        logits = text_logits(score, checkpoint, args.model, args.artifact, sequence,
                             list(arms.values()), visual_mask,
                             full_positions[:, 0].numpy(), rows)
        oracle = {label: torch.log_softmax(value[:, :DOMAIN], -1)
                  for label, value in zip(arms, logits)}
        ninfer = torch.from_numpy(
            np.fromfile(args.dump / "logits.bf16", dtype=np.uint16).astype(np.int32) << 16
        ).view(torch.float32).reshape(-1, DOMAIN).double()
        ninfer_log = torch.log_softmax(ninfer, -1)
        report["text"] = {"answer_positions": len(rows),
                          "answer": processor.tokenizer.decode(generated)}
        for label, ref_log in oracle.items():
            kl = (ref_log.exp() * (ref_log - ninfer_log)).sum(-1)
            top2 = ref_log.topk(2, -1).values
            report["text"][label] = {
                "mean_kl": float(kl.mean()),
                "median_kl": float(kl.median()),
                "p90_kl": float(kl.quantile(0.9)),
                "max_kl": float(kl.max()),
                "positions_kl_over_0.1": int((kl > 0.1).sum()),
                "max_kl_reference_top2_gap": float(top2[kl.argmax(), 0] - top2[kl.argmax(), 1]),
                "per_position_kl": [round(float(value), 6) for value in kl],
                "top1": float((ref_log.argmax(-1) == ninfer_log.argmax(-1)).double().mean()),
                "reference_argmax_equals_greedy": float(
                    (ref_log.argmax(-1) == torch.tensor(generated)).double().mean()),
            }
        if visual:
            # FP32 Text on two visual inputs: KL(first || second) between oracle arms.
            for label, (first, second) in {
                # The rule's sensitivity: the FP32 tower against its own BF16 execution.
                "input_sensitivity": ("fp32_tower", "bf16_tower"),
                # U8's form: NInfer's BF16 rows against the FP32 tower's (reported).
                "ninfer_rows_sensitivity": ("ninfer_rows", "fp32_tower"),
                "checkpoint_sensitivity": ("checkpoint_tower", "checkpoint_bf16_tower"),
                # Vision storage: checkpoint encoder weights against the decoded artifact's.
                "storage_increment": ("checkpoint_tower", "fp32_tower"),
                # Against the full FP32 checkpoint reference (checkpoint encoder and Text).
                "checkpoint_tower_vs_fp32_checkpoint": ("fp32_checkpoint", "checkpoint_tower"),
                "fp32_tower_vs_fp32_checkpoint": ("fp32_checkpoint", "fp32_tower"),
            }.items():
                a, b = oracle[first], oracle[second]
                kl = (a.exp() * (a - b)).sum(-1)
                report["text"][label] = {
                    "mean_kl": float(kl.mean()),
                    "median_kl": float(kl.median()),
                    "max_kl": float(kl.max()),
                    "positions_kl_over_0.1": int((kl > 0.1).sum()),
                    "per_position_kl": [round(float(value), 6) for value in kl],
                    "top1": float((a.argmax(-1) == b.argmax(-1)).double().mean()),
                }
            if not report["text"]["storage_increment"]["mean_kl"] <= TEXT_MEAN_KL:
                failures.append("the vision storage increment exceeds the runtime limit")
        gated = report["text"]["ninfer_rows"]
        runtime_gate = gated["mean_kl"] <= TEXT_MEAN_KL and gated["top1"] >= TEXT_TOP1
        sensitivity = report["text"].get("input_sensitivity")
        sensitivity_gate = sensitivity is not None and (
            gated["mean_kl"] <= TOWER_FLOOR_RATIO * sensitivity["mean_kl"]
            and gated["top1"] >= sensitivity["top1"] - SENSITIVITY_TOP1_MARGIN)
        report["text"]["criterion"] = ("runtime gate" if runtime_gate else
                                       "input sensitivity" if sensitivity_gate else "none")
        if not (runtime_gate or sensitivity_gate):
            failures.append("answer-span logits exceed the runtime gate and the input sensitivity")
    report["failures"] = failures
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
