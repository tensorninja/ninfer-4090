"""Qwen4-35B-A3B LoRA adapter inventory and conversion.

The oracle is the stored factors themselves: a canary's one-hot coordinates and the source
``lora_B`` rows are derived independently of the converter, so a transposed factor, a wrong
query/gate de-interleave, a missing scale fold or a wrong padding cannot pass.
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
from tools.convert.qwen4_35b_a3b import convert_lora, lora_inventory as inventory
from tools.convert.qwen4_35b_a3b import make_synthetic_lora as synthetic

ALPHA = 12.0


def _decoded(artifact: Artifact, name: str) -> torch.Tensor:
    obj = artifact.find(name)
    assert (obj.format, obj.layout) == ("BF16", "contiguous-le-v1")
    return decode_direct(artifact.payload(obj), obj.format, obj.shape)


def _source(tmp_path: Path, kind: str = "canary", rank: int = 3,
            sites: frozenset[str] = inventory.ALL_SITE_KEYS, **options) -> Path:
    out = tmp_path / f"{kind}_src"
    synthetic.write_adapter(out, kind, rank, ALPHA, options.pop("variant", "a"), 11, sites,
                            0.02, options.pop("use_rslora", False))
    return out


def test_site_table_matches_the_checkpoint_geometry() -> None:
    shapes = {spec.key: (spec.hf_module, spec.in_features, spec.hf_out_features, spec.layers())
              for spec in inventory.SITE_SPECS}
    qsa, gdn, every = inventory.QSA_LAYERS, inventory.GDN_LAYERS, tuple(range(40))
    assert len(qsa) == 10 and len(gdn) == 30
    assert shapes == {
        "attention/query": ("self_attn.q_proj", 2048, 8192, qsa),
        "attention/gate": ("self_attn.q_proj", 2048, 8192, qsa),
        "attention/key": ("self_attn.k_proj", 2048, 512, qsa),
        "attention/value": ("self_attn.v_proj", 2048, 512, qsa),
        "attention/output": ("self_attn.o_proj", 4096, 2048, qsa),
        "gdn/query_key_value": ("linear_attn.in_proj_qkv", 2048, 8192, gdn),
        "gdn/z": ("linear_attn.in_proj_z", 2048, 4096, gdn),
        "gdn/a": ("linear_attn.in_proj_a", 2048, 32, gdn),
        "gdn/b": ("linear_attn.in_proj_b", 2048, 32, gdn),
        "gdn/output": ("linear_attn.out_proj", 4096, 2048, gdn),
        "moe/shared_gate": ("mlp.shared_expert.gate_proj", 2048, 512, every),
        "moe/shared_up": ("mlp.shared_expert.up_proj", 2048, 512, every),
        "moe/shared_down": ("mlp.shared_expert.down_proj", 512, 2048, every),
    }
    query, gate = inventory.SITE_BY_KEY["attention/query"], inventory.SITE_BY_KEY["attention/gate"]
    assert query.a_object == gate.a_object
    assert query.out_features == gate.out_features == 4096


def test_canary_factors_land_at_their_coordinates_padded_and_scaled(tmp_path: Path) -> None:
    rank = 3  # stored at 8: the zero padding and the scale fold of the trained rank are both visible
    source = _source(tmp_path, rank=rank)
    out = tmp_path / "canary.lora.ninfer"
    report = convert_lora.convert(source, out)
    assert report["adapter"]["rank"] == 8 and report["adapter"]["trained_rank"] == rank
    scale = ALPHA / rank
    artifact = Artifact.open(out)
    assert (artifact.identity.model_id, artifact.identity.weights_id) == (
        "qwen4-35b-a3b", "lora-bf16")
    manifest = json.loads((source / "synthetic_manifest.json").read_text())
    shared_a: dict[str, list[tuple[int, int]]] = {}
    for entry in manifest["expected_delta_entries"]:
        site = inventory.SITE_BY_KEY[entry["site"]]
        layer, slot = entry["layer"], entry["rank_slot"]
        a_name = inventory.a_object_name(layer, site)
        shared_a.setdefault(a_name, []).append((slot, entry["column"]))
        b = _decoded(artifact, inventory.b_object_name(layer, site)).float()
        assert tuple(b.shape) == (site.out_features, 8)
        expected_b = torch.zeros_like(b)
        expected_b[entry["row"], slot] = torch.tensor(entry["value"] * scale).bfloat16().float()
        assert torch.equal(b, expected_b), (layer, site.key)
    for a_name, ones in shared_a.items():
        a = _decoded(artifact, a_name).float()
        expected_a = torch.zeros_like(a)
        for slot, column in ones:
            expected_a[slot, column] = 1.0
        assert torch.equal(a, expected_a), a_name
    # Query and gate share one A, so a QSA layer's attention holds 4 A and 5 B planes.
    assert len(artifact.objects) == 10 * 9 + 30 * 10 + 40 * 6


def test_query_gate_deinterleave_selects_each_heads_rows(tmp_path: Path) -> None:
    rank = 16
    source = _source(tmp_path, kind="random", rank=rank,
                     sites=frozenset({"attention/query", "attention/gate"}), use_rslora=True)
    out = tmp_path / "random.lora.ninfer"
    convert_lora.convert(source, out)
    state = load_file(str(source / "adapter_model.safetensors"))
    artifact = Artifact.open(out)
    scale = ALPHA / rank**0.5
    for layer in inventory.QSA_LAYERS:
        prefix = f"base_model.model.model.language_model.layers.{layer}.self_attn.q_proj"
        hf_b = state[f"{prefix}.lora_B.weight"]
        query_rows = [h * 512 + r for h in range(16) for r in range(256)]
        gate_rows = [h * 512 + 256 + r for h in range(16) for r in range(256)]
        for key, rows in (("attention/query", query_rows), ("attention/gate", gate_rows)):
            site = inventory.SITE_BY_KEY[key]
            stored = _decoded(artifact, inventory.b_object_name(layer, site))
            assert torch.equal(stored, (hf_b[rows] * scale).bfloat16())
        a = _decoded(artifact, f"text/layers/{layer}/attention/query_gate/lora_a")
        assert torch.equal(a, state[f"{prefix}.lora_A.weight"].bfloat16())


@pytest.mark.parametrize(
    ("module", "reason"),
    [
        ("model.language_model.layers.3.self_attn.indexer.index_qk_proj", "indexer"),
        ("model.language_model.layers.1.ple.key_proj", "PLE"),
        ("model.language_model.layers.1.ple.value_proj", "PLE"),
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", "routed experts"),
        ("model.language_model.layers.0.mlp.gate", "router"),
        ("model.language_model.layers.0.mlp.shared_expert_gate", "shared expert's sigmoid gate"),
        ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
         "hyper-connection"),
        ("model.language_model.layers.5.mlp_hyper_connection.block_inject_weight",
         "hyper-connection"),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_up", "hyper-connection"),
        ("model.language_model.embed_tokens", "token embedding"),
        ("lm_head", "output head"),
        ("mtp.layers.0.self_attn.q_proj", "MTP"),
        ("model.visual.blocks.0.attn.qkv", "Vision"),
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
    assert module.removeprefix("base_model.model.") in str(error.value)
    assert not (tmp_path / "rejected.lora.ninfer").exists()


def test_incomplete_layer_coverage_and_bad_ranks_are_rejected(tmp_path: Path) -> None:
    source = _source(tmp_path, sites=frozenset({"gdn/a"}), rank=8)
    path = source / "adapter_model.safetensors"
    state = load_file(str(path))
    for side in "AB":
        del state[f"base_model.model.model.language_model.layers.4.linear_attn.in_proj_a"
                  f".lora_{side}.weight"]
    save_file(state, str(path))
    with pytest.raises(convert_lora.LoraConversionError, match="missing=\\[4\\]"):
        convert_lora.convert(source, tmp_path / "out.lora.ninfer")

    config_path = source / "adapter_config.json"
    config = json.loads(config_path.read_text())
    for field, value, message in (("r", 65, "maximum 64"), ("use_dora", True, "use_dora"),
                                  ("base_model_name_or_path", "Qwen/Qwen3.8-27B", "Qwen4")):
        config_path.write_text(json.dumps({**config, field: value}))
        with pytest.raises(convert_lora.LoraConversionError, match=message):
            convert_lora.load_adapter_config(source)


def test_zero_adapter_stores_zero_b(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="zero", rank=16, sites=frozenset({"moe/shared_down"}))
    out = tmp_path / "zero.lora.ninfer"
    convert_lora.convert(source, out)
    artifact = Artifact.open(out)
    site = inventory.SITE_BY_KEY["moe/shared_down"]
    for layer in range(40):
        assert not bool(_decoded(artifact, inventory.b_object_name(layer, site)).any())
        assert bool(_decoded(artifact, inventory.a_object_name(layer, site)).any())


def test_decision_head_round_trips_with_the_final_mixer_readout(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=frozenset({"attention/value"}))
    synthetic.write_decision_head(source, seed=5, sigma=0.01, temperature=1.37)
    head_path = source / decision.HEAD_FILE
    head = convert_lora.load_decision_head(head_path, description="probe",
                                           release_date="2026-12-09")
    out = tmp_path / "decision.lora.ninfer"
    report = convert_lora.convert(source, out, head)
    assert report["kind"] == "decision"
    artifact = Artifact.open(out)
    names = [obj.name for obj in artifact.objects]
    assert names[-5:] == [name for name, _ in decision.head_tensors(2048)] + ["decision/metadata"]
    stored = load_file(str(head_path))
    for key, name in decision.HANDOFF_OBJECTS.items():
        assert torch.equal(_decoded(artifact, name).view(torch.int16),
                           stored[key].bfloat16().view(torch.int16))
    metadata = json.loads(bytes(artifact.payload(artifact.find("decision/metadata"))))
    assert set(metadata) == decision.METADATA_KEYS
    assert metadata["readout"] == "final_mixer"
    assert metadata["hidden_size"] == 2048
    assert metadata["delimiters"] == inventory.DECISION_DELIMITERS
    assert metadata["temperature"] == float(torch.tensor(1.37, dtype=torch.float32))
    assert (metadata["description"], metadata["release_date"]) == ("probe", "2026-12-09")

    # A head trained against the Qwen3.8 final-norm readout does not convert here.
    decision.write_synthetic_head(head_path, hidden=2048, readout="final_norm",
                                  delimiters=inventory.DECISION_DELIMITERS, seed=5, sigma=0.01,
                                  temperature=1.0, base_model="")
    with pytest.raises(convert_lora.LoraConversionError, match="readout"):
        convert_lora.load_decision_head(head_path)


# The six sites the embedding adapter trains: a subset of the table converts on its own.
EMBEDDING_SITES = frozenset({"attention/query", "attention/gate", "attention/key",
                             "attention/value", "attention/output", "gdn/output",
                             "moe/shared_down"})


def test_embedding_head_round_trips_with_the_final_mixer_readout(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=EMBEDDING_SITES)
    head_path = source / embedding.HEAD_FILE
    embedding.write_synthetic_head(head_path, hidden=2048, dim=2048, readout="final_mixer",
                                   pooling_token="<|endoftext|>", seed=5, sigma=0.01,
                                   matryoshka_dims=[64, 128, 256, 512, 1024, 2048],
                                   default_instruction="Represent this document for retrieval.")
    head = convert_lora.load_embedding_head(head_path, description="probe",
                                            release_date="2026-12-11")
    out = tmp_path / "embedder.lora.ninfer"
    report = convert_lora.convert(source, out, embedding_head=head)
    artifact = Artifact.open(out)
    assert report["kind"] == "embedding"
    assert report["adapter"]["sites"] == sorted(EMBEDDING_SITES)
    names = [obj.name for obj in artifact.objects]
    assert names[-3:] == [embedding.WEIGHT_OBJECT, embedding.BIAS_OBJECT,
                          embedding.METADATA_OBJECT]
    assert not any(name.startswith("decision/") for name in names)
    # Only the trained sites' factors are stored: GDN layers carry out_proj alone.
    assert not any("/gdn/query_key_value/" in name or "/moe/shared_up/" in name
                   for name in names)
    stored = load_file(str(head_path))
    for key, name in (("weight", embedding.WEIGHT_OBJECT), ("bias", embedding.BIAS_OBJECT)):
        assert torch.equal(_decoded(artifact, name).view(torch.int16),
                           stored[key].bfloat16().view(torch.int16))
    metadata = json.loads(bytes(artifact.payload(artifact.find(embedding.METADATA_OBJECT))))
    assert set(metadata) == embedding.METADATA_KEYS
    assert (metadata["readout"], metadata["pooling_token"], metadata["hidden_size"]) == (
        "final_mixer", "<|endoftext|>", 2048)
    assert metadata["matryoshka_dims"] == [64, 128, 256, 512, 1024, 2048]
    assert metadata["default_instruction"] == "Represent this document for retrieval."
    assert (metadata["description"], metadata["release_date"]) == ("probe", "2026-12-11")


@pytest.mark.parametrize(("field", "value"), [("readout", "final_norm"),
                                              ("pooling_token", "<|im_end|>"),
                                              ("hidden_size", "5120")])
def test_embedding_head_off_contract_is_rejected(tmp_path: Path, field: str, value: str) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=EMBEDDING_SITES)
    head_path = source / embedding.HEAD_FILE
    embedding.write_synthetic_head(head_path, hidden=2048, dim=256, readout="final_mixer",
                                   pooling_token="<|endoftext|>", seed=5, sigma=0.01)
    with safe_open(str(head_path), framework="pt") as handle:
        metadata = dict(handle.metadata())
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    metadata[field] = value
    save_file(tensors, str(head_path), metadata=metadata)
    with pytest.raises(convert_lora.LoraConversionError, match=field):
        convert_lora.load_embedding_head(head_path)


def test_an_adapter_carries_one_head(tmp_path: Path) -> None:
    source = _source(tmp_path, kind="random", rank=16, sites=EMBEDDING_SITES)
    synthetic.write_decision_head(source, seed=5, sigma=0.01, temperature=1.0)
    embedding.write_synthetic_head(source / embedding.HEAD_FILE, hidden=2048, dim=256,
                                   readout="final_mixer", pooling_token="<|endoftext|>", seed=5,
                                   sigma=0.01)
    with pytest.raises(convert_lora.LoraConversionError, match="not both"):
        convert_lora.convert(
            source, tmp_path / "both.lora.ninfer",
            convert_lora.load_decision_head(source / decision.HEAD_FILE),
            convert_lora.load_embedding_head(source / embedding.HEAD_FILE))
