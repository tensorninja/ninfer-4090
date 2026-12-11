"""Round-trip the trainer hand-off and check exactly what the shared bank will read."""

import json
import math

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact import Artifact, ArtifactIdentity
from tools.artifact.layouts import decode_direct
from tools.convert.common import embedding_head as embedding
from tools.convert.inkling2_mini.convert_lora import (
    convert,
    load_adapter_config,
    load_decision_head,
)

# Checkpoint shapes, independent of the converter's inventory.
ATTENTION = {
    "attn.wq_du": (3072, 2304),
    "attn.wr_du": (384, 2304),
    "attn.gate_attn": (3072, 2304),
    "attn.attn_sink_proj": (24, 2304),
    "attn.wk_dv": (1024, 2304),
    "attn.wv_dv": (1024, 2304),
    "attn.wo_ud": (2304, 3072),
}
EXPERTS = {"mlp.experts.w13_weight": (128, 2304, 2304), "mlp.experts.w2_weight": (128, 2304, 1152)}
DELIMITERS = dict(
    zip(
        ("state", "question", "option_open", "option_close", "decide"),
        (f"<|unused_{i}|>" for i in range(200011, 200016)),
        strict=True,
    )
)


def write_adapter(directory, modules, *, layers=(17,), rslora=False, prefix="base_model.model."):
    config = {
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 23,
        "use_rslora": rslora,
        "target_modules": [m.rsplit(".", 1)[1] for m in modules],
    }
    if tuple(layers) != tuple(range(24)):
        config["layers_to_transform"] = list(layers)
    (directory / "adapter_config.json").write_text(json.dumps(config))
    gen = torch.Generator().manual_seed(713)
    state = {}
    for layer in layers:
        for module, (*planes, rows, cols) in modules.items():
            key = f"{prefix}model.llm.layers.{layer}.{module}.lora_"
            for side, shape in (("A", (*planes, 8, cols)), ("B", (*planes, rows, 8))):
                state[f"{key}{side}.weight"] = 0.015 * torch.randn(shape, generator=gen)
    save_file(state, directory / "adapter_model.safetensors")
    return state


def write_head(directory, **overrides):
    gen = torch.Generator().manual_seed(712)
    state = {
        f"{projection}.{member}": torch.randn(shape, generator=gen)
        for projection in ("query", "key")
        for member, shape in (("weight", (256, 2304)), ("bias", (256,)))
    }
    metadata = {
        "format": "systemone-pointer-head",
        "format_version": "1",
        "hidden_size": "2304",
        "pointer_dim": "256",
        "readout": "final_norm",
        "escape": "kev-v1",
        "temperature": "1.23",
        "logit_scale": "0.0625",
        "delimiters": json.dumps(DELIMITERS),
        "base_model": "trainer-base",
        "description": "trainer",
        "release_date": "2026-11-01",
    }
    path = directory / "decision_head.safetensors"
    save_file(state, path, metadata=metadata | overrides)
    return path, state


def decoded(artifact, name):
    obj = artifact.find(name)
    assert (obj.format, obj.layout) == ("BF16", "contiguous-le-v1")
    return decode_direct(artifact.payload(obj), obj.format, obj.shape)


@pytest.mark.parametrize(
    "experts,rs,prefix", [(False, True, ""), (True, False, "base_model.model.")]
)
def test_factors_round_trip(tmp_path, experts, rs, prefix):
    state = write_adapter(
        tmp_path, ATTENTION | (EXPERTS if experts else {}), rslora=rs, prefix=prefix
    )
    out = tmp_path / "adapter.lora.ninfer"
    report = convert(tmp_path, out)
    scale = 23 / (math.sqrt(8) if rs else 8)
    assert report["kind"] == "generative"
    with Artifact.open(out) as artifact:
        assert artifact.identity == ArtifactIdentity("inkling-2-mini", "lora-bf16")
        assert len(artifact.objects) == len(state)
        for key, t in state.items():
            module, side, _ = key.removeprefix(prefix + "model.llm.layers.17.").rsplit(".", 2)
            name = f"text/layers/17/{module.replace('.', '/')}/{side.lower()}"
            expected = t if side == "lora_A" else t * scale
            # Covers every expert plane and even/odd gate/up row, with no transposition or padding.
            assert torch.equal(decoded(artifact, name), expected.bfloat16())


@pytest.mark.parametrize("override", [True, False])
def test_decision_head_round_trip(tmp_path, override):
    write_adapter(tmp_path, {"attn.wr_du": (384, 2304)})
    path, state = write_head(tmp_path)
    options = ("probe", "2027-01-01", 0.71) if override else ()
    head = load_decision_head(path, *options)
    out = tmp_path / "decision.lora.ninfer"
    convert(tmp_path, out, head)
    with Artifact.open(out) as artifact:
        assert len(artifact.objects) == 7
        for key, t in state.items():
            assert torch.equal(
                decoded(artifact, "decision/head/" + key.replace(".", "/")), t.bfloat16()
            )
        metadata = artifact.find("decision/metadata")
        assert metadata.encoding == "raw-bytes-v1"
        assert json.loads(bytes(artifact.payload(metadata))) == {
            "format": "ninfer-decision-head",
            "format_version": 1,
            "hidden_size": 2304,
            "pointer_dim": 256,
            "logit_scale": 0.0625,
            "delimiters": DELIMITERS,
            "escape": "kev-v1",
            "readout": "final_norm",
            "base_model": "trainer-base",
            "description": "probe" if override else "trainer",
            "release_date": "2027-01-01" if override else "2026-11-01",
            "temperature": torch.tensor(0.71 if override else 1.23, dtype=torch.float32).item(),
        }


@pytest.mark.parametrize(
    "field,value",
    [
        ("hidden_size", "5120"),
        ("pointer_dim", "128"),
        ("delimiters", "{}"),
        ("temperature", "nan"),
        ("temperature", "1e-50"),
        ("temperature", "0"),
    ],
)
def test_invalid_decision_metadata(tmp_path, field, value):
    path, _ = write_head(tmp_path, **{field: value})
    with pytest.raises(ValueError, match=field):
        load_decision_head(path)


@pytest.mark.parametrize(
    "opts,error",
    [
        ({"use_dora": True}, "use_dora"),
        ({"r": 4}, "rank"),
        ({"bias": "all"}, "bias"),
        ({"rank_pattern": {"wq_du": 8}}, "rank_pattern"),
        ({"target_modules": ["qkvr"]}, "unregistered"),
        ({"layers_to_transform": [24]}, "layers_to_transform"),
    ],
)
def test_rejected_config(tmp_path, opts, error):
    config = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["wq_du"]}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config | opts))
    with pytest.raises(ValueError, match=error):
        load_adapter_config(tmp_path)


@pytest.mark.parametrize(
    "defect,error",
    [
        ("extra_layer", "layers.24"),
        ("rank", "shape"),
        ("foreign_stack", "model.visual"),
        ("duplicate", "duplicate"),
        ("missing", "missing adapter factor"),
        ("nonfinite", "non-finite"),
    ],
)
def test_rejected_factors_leave_pool_untouched(tmp_path, defect, error):
    state = write_adapter(tmp_path, {"attn.wq_du": (3072, 2304)}, prefix="")
    key = "model.llm.layers.17.attn.wq_du.lora_B.weight"
    if defect == "extra_layer":
        state[key.replace(".17.", ".24.")] = state[key].clone()
    elif defect == "rank":
        state[key] = state[key][:, :4].contiguous()
    elif defect == "foreign_stack":
        state[key.replace("model.llm", "model.visual")] = state[key].clone()
    elif defect == "duplicate":
        state["base_model.model." + key] = state[key].clone()
    elif defect == "missing":
        del state[key]
    else:
        state[key][0, 0] = float("nan")
    save_file(state, tmp_path / "adapter_model.safetensors")
    out = tmp_path / "adapter.lora.ninfer"
    with pytest.raises(ValueError, match=error):
        convert(tmp_path, out)
    assert not out.exists()


def test_embedding_head_round_trip(tmp_path):
    write_adapter(tmp_path, {"attn.wr_du": (384, 2304)})
    path = tmp_path / embedding.HEAD_FILE
    embedding.write_synthetic_head(
        path, hidden=2304, dim=2304, readout="final_norm",
        pooling_token="<|content_model_end_sampling|>", seed=4,
        sigma=0.02,
    )
    head = embedding.load_embedding_head(
        path, hidden=2304, max_dim=2304, readout="final_norm",
        pooling_token="<|content_model_end_sampling|>",
    )
    out = tmp_path / "embedding.lora.ninfer"
    report = convert(tmp_path, out, embedding_head=head)
    assert report["kind"] == "embedding"
    with Artifact.open(out) as artifact:
        assert len(artifact.objects) == 5
        for name, tensor in head.tensors.items():
            assert torch.equal(decoded(artifact, name), tensor)
        metadata = json.loads(bytes(artifact.payload(artifact.find(embedding.METADATA_OBJECT))))
        assert metadata["pooling_token"] == "<|content_model_end_sampling|>"
        assert metadata["matryoshka_dims"] == [64, 256, 2304]
