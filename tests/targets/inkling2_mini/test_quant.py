"""Exact checks of the Inkling 2 Mini expert codecs (`tools/reference/inkling2_mini/quant.py`).

Hand-derived values and torch's own float8_e4m3fn conversion (an independent
RNE implementation, used only inside its finite range) are the oracles.
"""

from __future__ import annotations

import struct

import pytest
import torch

from tools.reference.inkling2_mini import quant


def _f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def test_e2m1_ties_round_to_even_code_and_saturate():
    x = torch.tensor(
        [0.25, 0.2500001, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.0001, 7.0, 1e30, float("inf")],
        dtype=torch.float32,
    )
    code, value = quant.e2m1_round(x)
    assert value.tolist() == [0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0]
    assert code.tolist() == [0, 1, 2, 2, 4, 4, 6, 6, 7, 7, 7, 7]


def test_e2m1_sign_comes_from_the_sign_bit():
    code, value = quant.e2m1_round(torch.tensor([-0.1, -0.0, 0.0, -3.0]))
    assert code.tolist() == [8, 8, 0, 13]
    assert torch.signbit(value).tolist() == [True, True, False, True]
    assert quant.e2m1_decode(code).tolist() == [0.0, 0.0, 0.0, -3.0]


def test_e4m3_decode_matches_torch_for_every_code():
    bits = torch.arange(256, dtype=torch.int64).to(torch.uint8)
    ours = quant.e4m3_decode(bits)
    theirs = bits.view(torch.float8_e4m3fn).float()
    nan = torch.isnan(theirs)
    assert torch.equal(torch.isnan(ours), nan)
    assert torch.equal(ours[~nan], theirs[~nan])


def test_e4m3_round_matches_torch_rne_in_range():
    generator = torch.Generator().manual_seed(0)
    # Log-uniform over the whole finite range, plus every midpoint between
    # consecutive representable values (the tie cases).
    x = torch.exp2(torch.empty(200_000).uniform_(-12, 8.8, generator=generator)).float()
    x = x.clamp(max=448.0)
    values = quant.e4m3_decode(torch.arange(0, 0x7F).to(torch.uint8)).double()
    mids = ((values[1:] + values[:-1]) / 2).float()
    x = torch.cat([x, mids, values.float()])
    ours = quant.e4m3_round(x)
    theirs = x.to(torch.float8_e4m3fn).float()
    assert torch.equal(ours, theirs)
    assert torch.equal(quant.e4m3_bits(ours), theirs.to(torch.float8_e4m3fn).view(torch.uint8))


def test_e4m3_round_saturates_and_handles_subnormals():
    x = torch.tensor([448.0, 464.0, 1e6, float("inf"), 2.0**-10, 3 * 2.0**-10, 2.0**-9, 0.0])
    # 2**-10 ties 0 and 2**-9: even code 0; 3 * 2**-10 ties codes 1 and 2: 2**-8.
    assert quant.e4m3_round(x).tolist() == [448.0, 448.0, 448.0, 448.0, 0.0, 2.0**-8, 2.0**-9, 0.0]


def test_nibbles_pack_even_element_low():
    code = torch.tensor([[1, 2, 15, 0, 7, 8]], dtype=torch.uint8)
    packed = quant.pack_nibbles(code)
    assert packed.tolist() == [[0x21, 0x0F, 0x87]]
    assert torch.equal(quant.unpack_nibbles(packed), code)


def test_nvfp4_hand_example_prefers_the_4_scale_only_when_strictly_better():
    # Row amax 1: enc = 1536, s6 = e4m3(256) = 256 with inverse 6; s4 = 384
    # with inverse 4. Block 0 = powers of two: s6 misrepresents 0.125
    # (0.75 -> 1.0, error 1/6 - 1/8) while s4 is exact, so s4 wins. Block 1 =
    # constant 1.0: both candidates are exact, the tie keeps s6.
    block0 = [1.0, 0.5, 0.25, 0.125] * 4
    block1 = [1.0] * 16
    x = torch.tensor([block0 + block1], dtype=torch.bfloat16)
    q = quant.nvfp4_quantize(x)
    assert q.amax.tolist() == [1.0]
    assert q.scales.tolist() == [[384.0, 256.0]]
    assert quant.e2m1_decode(q.codes[0, :4]).tolist() == [4.0, 2.0, 1.0, 0.5]
    assert quant.e2m1_decode(q.codes[0, 16:]).unique().tolist() == [6.0]
    outer = _f32(1.0 * quant.INV_1536)
    assert torch.equal(q.block_values() * outer, x.float())


def test_nvfp4_zero_row_and_zero_block():
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[1, 3] = 2.0  # block 1 of row 1 stays zero
    q = quant.nvfp4_quantize(x)
    assert q.amax.tolist() == [0.0, 2.0]
    assert q.scales.tolist() == [[0.0, 0.0], [256.0, 0.0]]
    assert torch.equal(q.dequantize(), x.float())


def test_nvfp4_chooses_the_smaller_reconstruction_error_per_block():
    generator = torch.Generator().manual_seed(1)
    x = (torch.randn(64, 256, generator=generator) * torch.rand(64, 1, generator=generator) * 10).bfloat16()
    q = quant.nvfp4_quantize(x)
    xf = x.float().reshape(64, -1, 16)
    outer = (q.amax * quant.INV_1536)[:, None, None]
    enc = (1536.0 / q.amax)[:, None]
    dec = 1.0 / enc
    errors = []
    for factor in (quant.INV_6, 0.25):
        bmax = xf.abs().amax(-1)
        s = quant.e4m3_round(torch.clamp(bmax * (enc * factor), max=448.0))
        _, v = quant.e2m1_round(xf * (1.0 / (s * dec))[..., None])
        errors.append(((v * s[..., None]) * outer - xf).abs().double().sum(-1))
    chosen = ((q.block_values().reshape(64, -1, 16) * outer) - xf).abs().double().sum(-1)
    assert torch.all(chosen <= torch.minimum(errors[0], errors[1]) * (1 + 1e-6) + 1e-30)
    # The row-amax block always gets s6 = 256 or s4 = 384.
    first = xf.abs().amax(-1).argmax(-1)
    top = q.scales.gather(1, first[:, None]).squeeze(1)
    assert set(top.unique().tolist()) <= {256.0, 384.0}


def _ue8m0_bits(raw: torch.Tensor) -> torch.Tensor:
    """The plan's bit formulation, independent of `ue8m0_round_up`."""
    bits = raw.view(torch.int32).to(torch.int64)
    e = ((bits + 0x7FFFFF) & 0x7F800000) >> 23
    e = torch.where(raw <= 2.0**-127, 0, torch.clamp(e, max=254))
    return torch.where(torch.isnan(raw), 255, e)


def test_ue8m0_round_up_matches_the_bit_formula():
    generator = torch.Generator().manual_seed(2)
    raw = torch.exp2(torch.empty(100_000).uniform_(-140, 128, generator=generator)).float()
    special = torch.tensor(
        [0.0, 2.0**-127, 2.0**-126, 1.5 * 2.0**-127, 1.0, 1.5, 2.0, quant.FLT_MAX, float("inf"), float("nan")]
    )
    raw = torch.cat([raw, special])
    assert torch.equal(quant.ue8m0_round_up(raw), _ue8m0_bits(raw))
    assert quant.ue8m0_round_up(special).tolist() == [0, 0, 1, 1, 127, 128, 128, 254, 254, 255]


def test_mxfp8_matches_torch_e4m3_of_the_power_of_two_scaled_block():
    generator = torch.Generator().manual_seed(3)
    x = (torch.randn(16, 128, generator=generator) * torch.exp2(torch.randint(-20, 20, (16, 1)).float())).bfloat16()
    x[0] = 0
    q = quant.mxfp8_quantize(x)
    blocks = x.float().reshape(16, -1, 32)
    inverse = torch.exp2((127 - q.exponents).double()).float()
    expect = torch.clamp(blocks * inverse[..., None], -448, 448).to(torch.float8_e4m3fn).float()
    assert torch.equal(q.values.reshape(16, -1, 32), expect)
    assert q.exponents[0].tolist() == [0, 0, 0, 0]
    assert torch.equal(q.dequantize()[0], torch.zeros(128))


def test_mxfp8_block_amax_448_scale_follows_the_fp32_reciprocal():
    # raw = 448 * fp32(1/448) is rounded once in FP32; whether it lands on
    # 1.0 decides between exponents 127 and 128.
    raw = _f32(448.0 * quant.INV_448)
    q = quant.mxfp8_quantize(torch.full((1, 32), 448.0, dtype=torch.bfloat16))
    assert q.exponents.item() == (127 if raw <= 1.0 else 128)


@pytest.mark.parametrize("seed", [0, 1])
def test_weight_decoders(seed: int):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (4, 64), generator=generator).to(torch.uint8)
    scales = torch.randint(0, 0x7F, (4, 4), generator=generator).to(torch.uint8)
    got = quant.nvfp4_weight_block_values(quant.pack_nibbles(codes), scales.view(torch.float8_e4m3fn))
    expect = quant.e2m1_decode(codes) * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    assert torch.equal(got, expect)
    values = torch.randn(4, 64, generator=generator).to(torch.float8_e4m3fn)
    exps = torch.randint(100, 150, (4, 2), generator=generator).to(torch.uint8)
    got = quant.mxfp8_weight_values(values, exps)
    expect = values.float() * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)
    assert torch.equal(got, expect)
