"""Muse Glimmer 1.5 30B LoRA adapter inventory and conversion.

The oracle is the stored factors themselves: a canary's one-hot coordinates are derived
independently of the converter, so a transposed factor, a swapped attention/FFN ``gate_proj``,
a missing scale fold or a wrong padding cannot pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tools.artifact import Artifact
from tools.artifact.layouts import decode_direct
from tools.convert.common import decision_head as decision
from tools.convert.common import embedding_head as embedding
from tools.convert.muse_glimmer_1_5_30b import convert_lora, lora_inventory as inventory
from tools.convert.muse_glimmer_1_5_30b import make_synthetic_lora as synthetic

ALPHA = 12.0
PREFIX = "base_model.model.model.language_model.layers"


def _decoded(artifact: Artifact, name: str) -> torch.Tensor:
    obj = artifact.find(name)
    assert (obj.format, obj.layout) == ("BF16", "contiguous-le-v1")
    return decode_direct(artifact.payload(obj), obj.format, obj.shape)


def _source(tmp_path: Path, kind: str = "canary", rank: int = 3,
            sites: frozenset[str] = inventory.ALL_SITE_KEYS, use_rslora: bool = False) -> Path:
    out = tmp_path / f"{kind}_src"
    synthetic.write_adapter(out, kind, rank, ALPHA, "a", 11, sites, 0.02, use_rslora)
    return out


def test_site_table_matches_the_checkpoint_geometry() -> None:
    shapes = {spec.key: (spec.hf_module, spec.in_features, spec.out_features)
              for spec in inventory.SITE_SPECS}
    assert shapes == {
        "attention/query": ("self_attn.q_proj", 6656, 4096),
        "attention/key": ("self_attn.k_proj", 6656, 256),
        "attention/value": ("self_attn.v_proj", 6656, 256),
        "attention/gate": ("self_attn.gate_proj", 6656, 4096),
        "attention/output": ("self_attn.o_proj", 4096, 6656),
        "mlp/gate": ("mlp.gate_proj", 6656, 19968),
        "mlp/up": ("mlp.up_proj", 6656, 19968),
        "mlp/down": ("mlp.down_proj", 19968, 6656),
    }
    # Rank 16 over all eight sites: the ~200 MiB BF16 slab the plan budgets.
    assert inventory.parameter_count(16, inventory.ALL_SITE_KEYS) == 52 * 16 * 125_952


def test_canary_factors_land_at_their_coordinates_padded_and_scaled(tmp_path: Path) -> None:
    rank = 3  # stored at 8: the zero padding and the scale fold of the trained rank are visible
    source = _source(tmp_path, rank=rank)
    out = tmp_path / "canary.lora.ninfer"
    report = convert_lora.convert(source, out)
    assert report["adapter"]["rank"] == 8 and report["adapter"]["trained_rank"] == rank
    assert report["adapter"]["sites"] == sorted(inventory.SITE_KEYS)
    scale = ALPHA / rank
    artifact = Artifact.open(out)
    assert (artifact.identity.model_id, artifact.identity.weights_id) == (
        "muse-glimmer-1.5-30b", "lora-bf16")
    assert len(artifact.objects) == 52 * 8 * 2
    manifest = json.loads((source / "synthetic_manifest.json").read_text())
    for entry in manifest["expected_delta_entries"]:
        site = inventory.SITE_BY_KEY[entry["site"]]
        layer = entry["layer"]
        a = _decoded(artifact, inventory.a_object_name(layer, site)).float()
        b = _decoded(artifact, inventory.b_object_name(layer, site)).float()
        assert tuple(a.shape) == (8, site.in_features)
        assert tuple(b.shape) == (site.out_features, 8)
        expected_a = torch.zeros_like(a)
        expected_a[0, entry["column"]] = 1.0
        expected_b = torch.zeros_like(b)
        expected_b[entry["row"], 0] = torch.tensor(entry["value"] * scale).bfloat16().float()
        assert torch.equal(a, expected_a), (layer, site.key)
        assert torch.equal(b, expected_b), (layer, site.key)


def test_random_factors_keep_their_rows_and_fold_the_rslora_scale(tmp_path: Path) -> None:
    rank = 16
    sites = frozenset({"attention/gate", "mlp/gate"})
    source = _source(tmp_path, kind="random", rank=rank, sites=sites, use_rslora=True)
    out = tmp_path / "random.lora.ninfer"
    convert_lora.convert(source, out)
    state = load_file(str(source / "adapter_model.safetensors"))
    artifact = Artifact.open(out)
    scale = ALPHA / rank**0.5
    for layer in (0, 3, 51):
        for key, module in (("attention/gate", "self_attn.gate_proj"),
                            ("mlp/gate", "mlp.gate_proj")):
            site = inventory.SITE_BY_KEY[key]
            hf = f"{PREFIX}.{layer}.{module}"
            assert torch.equal(_decoded(artifact, inventory.a_object_name(layer, site)),
                               state[f"{hf}.lora_A.weight"].bfloat16())
            assert torch.equal(_decoded(artifact, inventory.b_object_name(layer, site)),
                               (state[f"{hf}.lora_B.weight"] * scale).bfloat16())


@pytest.mark.parametrize(
    ("module", "reason"),
    [
        ("model.language_model.embed_tokens", "token embedding"),
        ("lm_head", "output head"),
        ("model.language_model.layers.0.input_layernorm", "norms"),
        ("model.vision_tower.layers.0.attn.q_proj", "Vision"),
        ("model.vision_adapter.fc1", "Vision"),
        ("model.vision_projection", "Vision"),
        ("layers.0.self_attn.q_proj", "assistant"),
        ("layers.4.mlp.gate_proj", "assistant"),
        ("fc", "assistant"),
        ("layers.2.attention_conv.kernel_projection", "assistant"),
        ("candidate_selector.hidden_projection", "assistant"),
    ],
)
def test_unserved_modules_are_rejected_by_name(tmp_path: Path, module: str, reason: str) -> None:
    source = _source(tmp_path, sites=frozenset({"attention/key"}), rank=8)
    path = source / "adapter_model.safetensors"
    state = load_file(str(path))
    state[f"base_model.model.{module}.lora_A.weight"] = torch.zeros(8, 16)
    state[f"base_model.model.{module}.lora_B.weight"] = torch.zeros(16, 8)
    save_file(state, str(path))
    with pytest.raises(convert_lora.LoraConversionError, match=reason) as error:
        convert_lora.convert(source, tmp_path / "rejected.lora.ninfer")
    assert module in str(error.value)
    assert not (tmp_path / "rejected.lora.ninfer").exists()


def test_unknown_layer_modules_coverage_and_config_are_rejected(tmp_path: Path) -> None:
    source = _source(tmp_path, sites=frozenset({"attention/value"}), rank=8)
    path = source / "adapter_model.safetensors"
    original = load_file(str(path))

    state = dict(original)
    state[f"{PREFIX}.0.self_attn.qkv_proj.lora_A.weight"] = torch.zeros(8, 16)
    state[f"{PREFIX}.0.self_attn.qkv_proj.lora_B.weight"] = torch.zeros(16, 8)
    save_file(state, str(path))
    with pytest.raises(convert_lora.LoraConversionError, match="qkv_proj"):
        convert_lora.convert(source, tmp_path / "out.lora.ninfer")

    state = dict(original)
    for side in "AB":
        del state[f"{PREFIX}.7.self_attn.v_proj.lora_{side}.weight"]
    save_file(state, str(path))
    with pytest.raises(convert_lora.LoraConversionError, match="missing=\\[7\\]"):
        convert_lora.convert(source, tmp_path / "out.lora.ninfer")

    state = dict(original)
    del state[f"{PREFIX}.9.self_attn.v_proj.lora_B.weight"]
    save_file(state, str(path))
    with pytest.raises(convert_lora.LoraConversionError, match="missing lora_B"):
        convert_lora.convert(source, tmp_path / "out.lora.ninfer")

    state = dict(original)
    state[f"{PREFIX}.52.self_attn.v_proj.lora_A.weight"] = torch.zeros(8, 6656)
    save_file(state, str(path))
    with pytest.raises(convert_lora.LoraConversionError, match="52 layers"):
        convert_lora.convert(source, tmp_path / "out.lora.ninfer")

    config_path = source / "adapter_config.json"
    config = json.loads(config_path.read_text())
    for field, value, message in (("r", 65, "maximum 64"), ("use_dora", True, "use_dora"),
                                  ("base_model_name_or_path", "Qwen/Qwen4-35B-A3B", "Muse")):
        config_path.write_text(json.dumps({**config, field: value}))
        with pytest.raises(convert_lora.LoraConversionError, match=message):
            convert_lora.load_adapter_config(source)
    config_path.write_text(json.dumps(
        {**config, "base_model_name_or_path": "/volume/models/Muse-Glimmer-1.5-30B-INT4"}))
    assert convert_lora.load_adapter_config(source).rank == 8


def test_zero_adapter_stores_zero_b(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="zero", rank=16, sites=frozenset({"mlp/down"}))
    out = tmp_path / "zero.lora.ninfer"
    convert_lora.convert(source, out)
    artifact = Artifact.open(out)
    site = inventory.SITE_BY_KEY["mlp/down"]
    for layer in range(52):
        assert not bool(_decoded(artifact, inventory.b_object_name(layer, site)).any())
        assert bool(_decoded(artifact, inventory.a_object_name(layer, site)).any())


def test_decision_head_round_trips_with_the_final_norm_readout(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=frozenset({"attention/value"}))
    synthetic.write_decision_head(source, seed=5, sigma=0.01, temperature=1.37)
    head_path = source / decision.HEAD_FILE
    head = convert_lora.load_decision_head(head_path, description="probe",
                                           release_date="2026-12-19")
    out = tmp_path / "decision.lora.ninfer"
    report = convert_lora.convert(source, out, head)
    assert report["kind"] == "decision"
    artifact = Artifact.open(out)
    names = [obj.name for obj in artifact.objects]
    assert names[-5:] == [name for name, _ in decision.head_tensors(6656)] + ["decision/metadata"]
    stored = load_file(str(head_path))
    for key, name in decision.HANDOFF_OBJECTS.items():
        assert torch.equal(_decoded(artifact, name).view(torch.int16),
                           stored[key].bfloat16().view(torch.int16))
    metadata = json.loads(bytes(artifact.payload(artifact.find("decision/metadata"))))
    assert set(metadata) == decision.METADATA_KEYS
    assert metadata["readout"] == "final_norm"
    assert metadata["hidden_size"] == 6656
    assert metadata["delimiters"] == inventory.DECISION_DELIMITERS
    assert metadata["temperature"] == float(torch.tensor(1.37, dtype=torch.float32))
    assert (metadata["description"], metadata["release_date"]) == ("probe", "2026-12-19")

    # A head trained against a final-mixer readout or other delimiters does not convert here.
    decision.write_synthetic_head(head_path, hidden=6656, readout="final_mixer",
                                  delimiters=inventory.DECISION_DELIMITERS, seed=5, sigma=0.01,
                                  temperature=1.0, base_model="")
    with pytest.raises(convert_lora.LoraConversionError, match="readout"):
        convert_lora.load_decision_head(head_path)
    shifted = {**inventory.DECISION_DELIMITERS, "decide": "<|reserved_special_token_13|>"}
    decision.write_synthetic_head(head_path, hidden=6656, readout="final_norm",
                                  delimiters=shifted, seed=5, sigma=0.01, temperature=1.0,
                                  base_model="")
    with pytest.raises(convert_lora.LoraConversionError, match="delimiter"):
        convert_lora.load_decision_head(head_path)


def test_embedding_head_round_trips_with_the_final_norm_readout(tmp_path: Path) -> None:
    sites = frozenset({"attention/value", "mlp/down"})
    source = _source(tmp_path, kind="random", rank=16, sites=sites)
    synthetic.write_embedding_head(source, dim=4096, seed=5, sigma=0.01)
    head_path = source / embedding.HEAD_FILE
    head = convert_lora.load_embedding_head(head_path, description="probe",
                                            release_date="2026-12-20")
    out = tmp_path / "embedder.lora.ninfer"
    report = convert_lora.convert(source, out, embedding_head=head)
    assert report["kind"] == "embedding"
    assert report["adapter"]["sites"] == sorted(sites)
    artifact = Artifact.open(out)
    names = [obj.name for obj in artifact.objects]
    assert names[-3:] == [embedding.WEIGHT_OBJECT, embedding.BIAS_OBJECT,
                          embedding.METADATA_OBJECT]
    assert not any(name.startswith("decision/") for name in names)
    stored = load_file(str(head_path))
    for key, name, shape in (("weight", embedding.WEIGHT_OBJECT, (4096, 6656)),
                             ("bias", embedding.BIAS_OBJECT, (4096,))):
        decoded = _decoded(artifact, name)
        assert tuple(decoded.shape) == shape
        assert torch.equal(decoded.view(torch.int16), stored[key].bfloat16().view(torch.int16))
    metadata = json.loads(bytes(artifact.payload(artifact.find(embedding.METADATA_OBJECT))))
    assert set(metadata) == embedding.METADATA_KEYS
    assert (metadata["readout"], metadata["pooling_token"], metadata["hidden_size"]) == (
        "final_norm", "<|end_of_text|>", 6656)
    assert metadata["matryoshka_dims"] == [64, 128, 256, 512, 1024, 2048, 4096]
    assert metadata["default_instruction"] == "Represent this document for retrieval."
    assert (metadata["description"], metadata["release_date"]) == ("probe", "2026-12-20")


@pytest.mark.parametrize(("field", "value"), [("readout", "final_mixer"),
                                              ("pooling_token", "<|eot|>"),
                                              ("hidden_size", "2048")])
def test_embedding_head_off_contract_is_rejected(tmp_path: Path, field: str, value: str) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=frozenset({"attention/value"}))
    synthetic.write_embedding_head(source, dim=256, seed=5, sigma=0.01)
    head_path = source / embedding.HEAD_FILE
    with safe_open(str(head_path), framework="pt") as handle:
        metadata = dict(handle.metadata())
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    metadata[field] = value
    save_file(tensors, str(head_path), metadata=metadata)
    with pytest.raises(convert_lora.LoraConversionError, match=field):
        convert_lora.load_embedding_head(head_path)


def test_an_adapter_carries_one_head(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=frozenset({"attention/value"}))
    synthetic.write_decision_head(source, seed=5, sigma=0.01, temperature=1.0)
    synthetic.write_embedding_head(source, dim=256, seed=5, sigma=0.01)
    with pytest.raises(convert_lora.LoraConversionError, match="not both"):
        convert_lora.convert(
            source, tmp_path / "both.lora.ninfer",
            convert_lora.load_decision_head(source / decision.HEAD_FILE),
            convert_lora.load_embedding_head(source / embedding.HEAD_FILE))
