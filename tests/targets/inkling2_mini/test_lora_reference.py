"""PEFT adapter parsing and scaling of the Inkling 2 Mini reference (`tools/reference/inkling2_mini/lora.py`)
against adapters written by `tools/convert/inkling2_mini/make_synthetic_lora.py`."""

from __future__ import annotations

import json
import math

import pytest
import torch
from safetensors.torch import load_file, save_file

from tools.convert.inkling2_mini import make_synthetic_lora as synth
from tools.reference.inkling2_mini import lora


def write(tmp_path, sites=("wq_du", "wo_ud"), layers=(3,), rank=4, alpha=8.0, **config):
    tensors = synth.make_factors(sites, layers, rank, alpha, seed=1, magnitude=0.05)
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    body = synth.adapter_config(sites, rank, alpha, rslora=False) | config
    (tmp_path / "adapter_config.json").write_text(json.dumps(body))
    return tensors


def test_attention_and_expert_factors_round_trip_with_shapes(tmp_path):
    tensors = write(tmp_path, sites=("wq_du", "attn_sink_proj", "wo_ud", "w13", "w2"), layers=(0, 17))
    adapter = lora.LoraAdapter(tmp_path)
    assert adapter.rank == 4 and adapter.scale == 2.0
    assert adapter.sites == ("wq_du", "attn_sink_proj", "wo_ud", "w13", "w2") and adapter.has_experts
    assert set(adapter.factors) == {(i, s) for i in (0, 17) for s in adapter.sites}
    f = adapter.factors[(17, "w13")]
    assert f.a.shape == (128, 4, 2304) and f.b.shape == (128, 2304, 4) and f.a.dtype == torch.bfloat16
    assert torch.equal(f.a, tensors[synth.PREFIX + lora.adapter_key(17, "w13", "A")])
    assert adapter.factors[(0, "attn_sink_proj")].b.shape == (24, 4)
    assert adapter.factors[(0, "wo_ud")].a.shape == (4, 3072)


def test_scale_follows_alpha_over_rank_or_rslora(tmp_path):
    write(tmp_path, rank=16, alpha=32.0, use_rslora=True)
    assert lora.LoraAdapter(tmp_path).scale == 32.0 / 4.0
    write(tmp_path, rank=16, alpha=8.0)
    assert lora.LoraAdapter(tmp_path).scale == 0.5


def test_deltas_are_the_scaled_low_rank_product(tmp_path):
    write(tmp_path, sites=("wk_dv", "w2"), layers=(20,))
    adapter = lora.LoraAdapter(tmp_path)
    x = torch.randn(5, 2304, generator=torch.Generator().manual_seed(0)).bfloat16()
    f = adapter.factors[(20, "wk_dv")]
    want = 2.0 * (x.double() @ f.a.double().T) @ f.b.double().T
    got = adapter.delta(20, "wk_dv", x, torch.float64)
    assert torch.allclose(got, want, rtol=1e-12, atol=0)
    assert adapter.delta(20, "wq_du", x, torch.float64) is None
    assert adapter.delta(19, "wk_dv", x, torch.float64) is None
    a = torch.randn(3, 1152, generator=torch.Generator().manual_seed(1)).bfloat16()
    e = adapter.factors[(20, "w2")]
    want = 2.0 * (a.double() @ e.a[7].double().T) @ e.b[7].double().T
    assert torch.allclose(adapter.expert_delta(20, "w2", 7, a, torch.float64), want, rtol=1e-12, atol=0)


def test_zero_b_adapter_has_exactly_zero_deltas(tmp_path):
    tensors = synth.make_factors(("gate_attn", "w13"), (6,), 8, 16.0, seed=2, magnitude=0.05, zero_b=True)
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps(synth.adapter_config(("gate_attn", "w13"), 8, 16.0, False)))
    adapter = lora.LoraAdapter(tmp_path)
    x = torch.randn(4, 2304).bfloat16()
    assert torch.equal(adapter.delta(6, "gate_attn", x, torch.float32), torch.zeros(4, 3072))
    assert torch.equal(adapter.expert_delta(6, "w13", 5, x, torch.float32), torch.zeros(4, 2304))


def test_synthetic_factors_are_deterministic_and_independent_of_other_sites():
    full = synth.make_factors(synth.SITE_SETS["attention"], (0, 1), 4, 8.0, seed=5, magnitude=0.05)
    subset = synth.make_factors(("wv_dv",), (1,), 4, 8.0, seed=5, magnitude=0.05)
    for name, tensor in subset.items():
        assert torch.equal(tensor, full[name])
    other = synth.make_factors(("wv_dv",), (1,), 4, 8.0, seed=6, magnitude=0.05)
    assert not torch.equal(other[synth.key(1, "wv_dv", "A")], subset[synth.key(1, "wv_dv", "A")])


def test_synthetic_magnitude_sets_the_delta_rms():
    rank, alpha, magnitude = 16, 32.0, 0.05
    tensors = synth.make_factors(("wq_du",), (0,), rank, alpha, seed=0, magnitude=magnitude)
    a = tensors[synth.key(0, "wq_du", "A")].double()
    b = tensors[synth.key(0, "wq_du", "B")].double()
    x = torch.randn(256, 2304, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    delta = alpha / rank * (x @ a.T) @ b.T
    ratio = delta.square().mean().sqrt() / x.square().mean().sqrt()
    assert abs(float(ratio) / magnitude - 1) < 0.1


def test_unprefixed_keys_are_accepted(tmp_path):
    tensors = write(tmp_path)
    save_file({k[len(synth.PREFIX) :]: v for k, v in tensors.items()}, str(tmp_path / "adapter_model.safetensors"))
    assert set(lora.LoraAdapter(tmp_path).factors) == {(3, "wq_du"), (3, "wo_ud")}


@pytest.mark.parametrize(
    "option", [{"use_dora": True}, {"bias": "all"}, {"rank_pattern": {"wq_du": 8}}, {"peft_type": "LOHA"}]
)
def test_unsupported_peft_options_are_rejected(tmp_path, option):
    write(tmp_path, **option)
    with pytest.raises(ValueError):
        lora.LoraAdapter(tmp_path)


def test_malformed_factors_are_rejected(tmp_path):
    tensors = write(tmp_path)
    path = str(tmp_path / "adapter_model.safetensors")
    a_key = synth.PREFIX + lora.adapter_key(3, "wq_du", "A")
    cases = [
        {k: v for k, v in tensors.items() if k != a_key},  # missing lora_A
        tensors | {a_key: tensors[a_key][:2].clone()},  # rank 2 under r=4
        tensors | {synth.PREFIX + "model.llm.layers.3.attn.q_proj.lora_A.weight": tensors[a_key].clone()},
        tensors | {synth.PREFIX + lora.adapter_key(24, "wq_du", "A"): tensors[a_key].clone()},
        tensors | {synth.PREFIX + lora.adapter_key(3, "w2", "A"): torch.zeros(4, 1152).bfloat16()},
    ]
    for case in cases:
        save_file(case, path)
        with pytest.raises(ValueError):
            lora.LoraAdapter(tmp_path)


def test_synthetic_cli_writes_peft_directory_and_head(tmp_path):
    synth.main([str(tmp_path), "--sites", "wr_du,w2", "--layers", "5,7-8", "--rank", "2", "--decision-head"])
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["r"] == 2 and config["target_modules"] == ["wr_du", "experts.w2_weight"]
    assert len(load_file(str(tmp_path / "adapter_model.safetensors"))) == 3 * 2 * 2
    adapter = lora.LoraAdapter(tmp_path)
    assert {i for i, _ in adapter.factors} == {5, 7, 8}
    from tools.reference.inkling2_mini.decision import load_head

    head = load_head(tmp_path / "decision_head.safetensors")
    assert head.temperature == 1.399999976158142 and head.query_weight.shape == (256, 2304)
    assert math.isclose(float(head.query_weight.std()), 0.9 / math.sqrt(2304), rel_tol=0.02)
