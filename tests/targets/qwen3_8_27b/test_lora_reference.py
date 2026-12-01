"""Vocabulary-site LoRA application of the Qwen3.8-27B reference (`tools/reference/qwen3_8_27b/lora.py`)
against PEFT adapters written by `tools/convert/qwen3_8_27b/make_synthetic_lora.py`."""

from __future__ import annotations

import torch
from safetensors.torch import load_file, save_file

from tools.convert.qwen3_8_27b import make_synthetic_lora as synthetic
from tools.reference.qwen3_8_27b.lora import LoraAdapter

RANK = 8
ALPHA = 24.0
SCALE = ALPHA / RANK
HEAD = "base_model.model.lm_head"
TABLE = "base_model.model.model.language_model.embed_tokens"


def _adapter(tmp_path) -> tuple[LoraAdapter, dict[str, torch.Tensor]]:
    synthetic.write_adapter(
        out_dir=tmp_path, kind="random", rank=RANK, alpha=ALPHA, variant="a", seed=3,
        site_keys=frozenset({"output_head", "token_embedding", "mlp/down"}), sigma=0.05,
        use_rslora=False,
    )
    weights = tmp_path / "adapter_model.safetensors"
    state = load_file(str(weights))
    # PEFT's save_embedding_layers copy of a frozen base table; the reference must skip it.
    save_file(state | {f"{HEAD}.base_layer.weight": torch.zeros(2, 2)}, str(weights))
    return LoraAdapter(tmp_path, device="cpu"), state


def _bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.bfloat16).to(torch.float64)


def test_vocabulary_factors_are_read_beside_the_layer_sites(tmp_path) -> None:
    adapter, _state = _adapter(tmp_path)
    assert adapter.scale == SCALE
    assert {(None, "lm_head"), (None, "embed_tokens"), (0, "mlp.down_proj")} <= set(adapter.factors)
    a, b = adapter.factors[(None, "embed_tokens")]
    assert a.shape == (RANK, 248320) and b.shape == (5120, RANK)


def test_vocabulary_deltas_follow_peft(tmp_path) -> None:
    adapter, state = _adapter(tmp_path)

    # Embedding: delta(id) = scale * B @ A[:, id].
    ids = torch.tensor([0, 7, 151643, 248319])
    a = _bf16(state[f"{TABLE}.lora_embedding_A"])
    b = _bf16(state[f"{TABLE}.lora_embedding_B"])
    expected = SCALE * (a[:, ids].t() @ b.t())
    got = adapter.apply_token_embedding(ids, torch.zeros(4, 5120, dtype=torch.bfloat16))
    torch.testing.assert_close(got.to(torch.float64), expected, rtol=2e-2, atol=1e-4)

    # Head: delta = scale * B @ (A @ h); |delta| is about 1.5 here and the reference rounds A @ h
    # to BF16 as PEFT does, hence the absolute bound. The draft head's rows carry the same delta at
    # their token ids.
    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn(2, 5120, generator=generator).to(torch.bfloat16)
    a = _bf16(state[f"{HEAD}.lora_A.weight"])
    b = _bf16(state[f"{HEAD}.lora_B.weight"])
    expected = SCALE * ((hidden.to(torch.float64) @ a.t()) @ b.t())
    got = adapter.apply_output_head(hidden, torch.zeros(2, 248320, dtype=torch.bfloat16))
    torch.testing.assert_close(got.to(torch.float64), expected, rtol=2e-2, atol=3e-2)
    draft_ids = torch.tensor([3, 1000, 248000])
    draft = adapter.apply_output_head(
        hidden, torch.zeros(2, 3, dtype=torch.bfloat16), draft_ids
    )
    torch.testing.assert_close(draft.to(torch.float64), expected[:, draft_ids], rtol=2e-2, atol=3e-2)
