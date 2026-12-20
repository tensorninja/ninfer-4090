import os
from pathlib import Path

import pytest
import torch

from tools.convert.common.affine import pack_q4g32, pack_q4g256


def _roundtrip(source, scale, second, group, embedding):
    if group == 32:
        out = pack_q4g32(source, scale, second)
    else:
        out = pack_q4g256(source, scale, second, embedding=embedding)
    n, h = source.shape
    k = h * 2
    assert out.is_contiguous() and out.shape == (n * h + 4 * scale.numel(),)
    words = out[n * h :].view(torch.int16)
    if embedding:
        assert torch.equal(out[: n * h].view_as(source), source)
        params = words.view(n, k // group, 2)
    else:
        # Address individual logical weights, independently of the encoder's byte shuffles.
        i = torch.arange(n)[:, None]
        j = torch.arange(k)[None, :]
        p = ((i // 8 * (k // 128) + j // 128) * 8 + i % 8) * 64
        p = p + (j // 4 % 4) * 16 + (j // 32 % 4) * 4 + j % 4
        decoded = (out[p] >> ((j // 16 % 2) * 4)) & 15
        assert torch.equal(decoded, (source[:, j[0] // 2] >> ((j % 2) * 4)) & 15)
        params = words.view(-1, k // group, 8, 2)[
            i // 8, torch.arange(k // group), i % 8
        ]
    assert torch.equal(params[..., 0], scale.view(torch.int16))
    assert torch.equal(params[..., 1], second.view(torch.int16))


@pytest.mark.parametrize("group,embedding", [(256, False), (256, True), (32, False)])
def test_affine(group, embedding):
    source = torch.randint(0, 256, (16, 512), dtype=torch.uint8)
    words = torch.randint(-32768, 32768, (2, 16, 1024 // group), dtype=torch.int16)
    _roundtrip(source, *words.view(torch.float16), group, embedding)


@pytest.mark.parametrize("shard,group", [(1, 256), (4, 32)])
def test_meta_affine(shard, group):
    root = os.getenv("NINFER_MUSE_GLIMMER_CHECKPOINT")
    if not root:
        pytest.skip("set NINFER_MUSE_GLIMMER_CHECKPOINT to exercise Meta weights")
    path = Path(root) / f"model-{shard:05d}-of-00004.safetensors"
    if not path.exists():
        pytest.skip(f"missing {path.name}")
    from safetensors import safe_open

    prefix = (
        "model.language_model.layers.0.self_attn.k_proj."
        if group == 256
        else "model.vision_tower.layers.0.attn.q_proj."
    )
    names = (
        "weight_packed",
        "weight_scale",
        "weight_offset" if group == 256 else "weight_min",
    )
    with safe_open(path, framework="pt") as model:
        _roundtrip(
            *(model.get_tensor(prefix + name)[:32] for name in names), group, False
        )
