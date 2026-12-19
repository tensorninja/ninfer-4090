from __future__ import annotations

import struct

import pytest
import torch

from tools.artifact.layouts import (
    RowPlanes,
    assemble_row_planes,
    block_scale_geometry,
    decode_direct,
    decode_nvfp4_words,
    decode_row_records,
    decode_row_split_codes,
    decode_affine_words,
    decode_superblock_words,
    dequantize_row_records,
    dequantize_row_split,
    dequantize_superblock,
    encode_direct,
    encode_nvfp4,
    encode_row_records,
    encode_row_split,
    encode_superblock,
    encoded_size,
    gather_row_planes,
    row_record_bytes,
    row_split_geometry,
    split_row_planes,
)


def _signed_word(word: int, bits: int) -> int:
    return word if word < 1 << (bits - 1) else word - (1 << bits)


@pytest.mark.parametrize(
    ("format_name", "tensor", "words", "word_format", "word_view"),
    [
        (
            "BF16",
            torch.tensor(
                [_signed_word(word, 16) for word in (0x0000, 0x8000, 0x0001, 0x7FC1)],
                dtype=torch.int16,
            ).view(torch.bfloat16),
            (0x0000, 0x8000, 0x0001, 0x7FC1),
            "H",
            torch.int16,
        ),
        (
            "FP32",
            torch.tensor(
                [
                    _signed_word(word, 32)
                    for word in (0x00000000, 0x80000000, 0x00000001, 0x7FC01234)
                ],
                dtype=torch.int32,
            ).view(torch.float32),
            (0x00000000, 0x80000000, 0x00000001, 0x7FC01234),
            "I",
            torch.int32,
        ),
        (
            "I32",
            torch.tensor((0, -1, -(1 << 31), (1 << 31) - 1), dtype=torch.int32),
            (0, -1, -(1 << 31), (1 << 31) - 1),
            "i",
            torch.int32,
        ),
    ],
)
def test_direct_layout_preserves_exact_little_endian_words(
    format_name, tensor, words, word_format, word_view
):
    expected = struct.pack("<" + word_format * len(words), *words)
    payload = encode_direct(tensor, format_name)
    assert payload == expected
    decoded = decode_direct(payload, format_name, tensor.shape)
    assert torch.equal(decoded.view(word_view), tensor.view(word_view))

    if format_name == "BF16":
        with pytest.raises(TypeError):
            encode_direct(tensor.float(), format_name)


def test_row_split_geometry_and_encoded_size_are_derived_from_format_and_shape():
    geometry = row_split_geometry("Q5G64_F16S", (2, 130))
    assert (
        geometry.k_pad,
        geometry.groups_per_row,
        geometry.base_bytes,
        geometry.high_offset,
        geometry.high_bytes,
        geometry.scale_offset,
        geometry.scale_bytes,
        geometry.payload_bytes,
    ) == (256, 4, 256, 256, 64, 512, 16, 528)
    assert encoded_size("row-split-k128-v1", "Q5G64_F16S", (2, 130)) == 528

    q4 = row_split_geometry("Q4G64_F16S", (1, 4304))
    w8 = row_split_geometry("W8G32_F16S", (1, 4304))
    assert (q4.k_pad, q4.groups_per_row, q4.base_row_bytes, q4.high_row_bytes) == (
        4352,
        68,
        2176,
        0,
    )
    assert (w8.k_pad, w8.groups_per_row, w8.base_row_bytes, w8.high_row_bytes) == (
        4352,
        136,
        4352,
        0,
    )


@pytest.mark.parametrize(
    ("format_name", "k", "prefix", "base_prefix", "high_prefix"),
    [
        ("Q4G64_F16S", 65, (-8, -7, -1, 0, 1, 7), b"\x98\x0f\x71", b""),
        ("Q5G64_F16S", 65, (-16, -15, -1, 0, 1, 15), b"\x10\x0f\xf1", b"\x07"),
        (
            "Q6G64_F16S",
            65,
            (-32, -31, -17, -16, -1, 0, 15, 31),
            b"\x10\x0f\x0f\xff",
            b"\xea\x43",
        ),
        ("W8G32_F16S", 33, (-127, -1, 0, 1, 127), b"\x81\xff\x00\x01\x7f", b""),
    ],
)
def test_row_split_plane_bit_order_and_round_trip(
    format_name, k, prefix, base_prefix, high_prefix
):
    geometry = row_split_geometry(format_name, (1, k))
    group_size = geometry.k_pad // geometry.groups_per_row
    codes = torch.zeros((1, geometry.groups_per_row, group_size), dtype=torch.int8)
    codes[0, 0, : len(prefix)] = torch.tensor(prefix, dtype=torch.int8)
    scales = torch.zeros((1, geometry.groups_per_row), dtype=torch.float16)
    scales[0, 0] = 1.5
    scales[0, 1] = 0.25

    payload = encode_row_split(codes, scales, format_name, (1, k))
    assert len(payload) == geometry.payload_bytes
    planes = split_row_planes(payload, geometry)
    assert bytes(planes.base[: len(base_prefix)]) == base_prefix
    assert bytes(planes.high[: len(high_prefix)]) == high_prefix
    assert payload[geometry.base_bytes : geometry.high_offset] == bytes(
        geometry.high_offset - geometry.base_bytes
    )
    assert payload[
        geometry.high_offset + geometry.high_bytes : geometry.scale_offset
    ] == bytes(geometry.scale_offset - geometry.high_offset - geometry.high_bytes)

    decoded_scales, decoded_codes = decode_row_split_codes(
        payload, format_name, (1, k)
    )
    assert torch.equal(decoded_scales, scales)
    assert torch.equal(decoded_codes, codes)


def test_consecutive_views_arbitrary_gathers_and_standalone_assembly():
    format_name = "Q5G64_F16S"
    shape = (4, 130)
    geometry = row_split_geometry(format_name, shape)
    codes = (
        torch.arange(geometry.n * geometry.groups_per_row * 64, dtype=torch.int32)
        .remainder(32)
        .sub(16)
        .to(torch.int8)
        .reshape(geometry.n, geometry.groups_per_row, 64)
    )
    codes.reshape(geometry.n, geometry.k_pad)[:, geometry.k :] = 0
    scales = torch.tensor(
        [
            [0.25, 0.5, 1.0, 0.0],
            [0.5, 1.0, 1.5, 0.0],
            [1.0, 1.5, 2.0, 0.0],
            [1.5, 2.0, 2.5, 0.0],
        ],
        dtype=torch.float16,
    )
    payload = encode_row_split(codes, scales, format_name, shape)

    consecutive = split_row_planes(payload, geometry, 1, 2)
    assert isinstance(consecutive.base, memoryview)
    assert consecutive.base.obj is payload
    standalone = assemble_row_planes(consecutive, format_name, shape[1])
    consecutive_scales, consecutive_codes = decode_row_split_codes(
        standalone, format_name, (2, shape[1])
    )
    assert torch.equal(consecutive_scales, scales[1:3])
    assert torch.equal(consecutive_codes, codes[1:3])

    gathered = gather_row_planes(payload, geometry, [3, 1])
    assert isinstance(gathered, RowPlanes)
    gathered_payload = assemble_row_planes(gathered, format_name, shape[1])
    gathered_scales, gathered_codes = decode_row_split_codes(
        gathered_payload, format_name, (2, shape[1])
    )
    assert torch.equal(gathered_scales, scales[[3, 1]])
    assert torch.equal(gathered_codes, codes[[3, 1]])
    expected = (
        codes[[3, 1]].float() * scales[[3, 1]].float().unsqueeze(-1)
    ).reshape(2, geometry.k_pad)[:, : shape[1]]
    actual = dequantize_row_split(
        gathered, format_name, (2, shape[1]), dtype=torch.float32
    )
    assert torch.equal(actual, expected)

    resident = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    tensor_gather = gather_row_planes(
        resident, geometry, torch.tensor([2, 0], dtype=torch.long)
    )
    assert all(
        isinstance(plane, torch.Tensor)
        for plane in (tensor_gather.base, tensor_gather.high, tensor_gather.scale)
    )
    tensor_payload = assemble_row_planes(tensor_gather, format_name, shape[1])
    tensor_scales, tensor_codes = decode_row_split_codes(
        tensor_payload, format_name, (2, shape[1])
    )
    assert torch.equal(tensor_scales, scales[[2, 0]])
    assert torch.equal(tensor_codes, codes[[2, 0]])


def test_nvfp4_known_vector_geometry_swizzle_tail_and_round_trip():
    shape = (128, 64)
    geometry = block_scale_geometry("NVFP4", shape)
    assert (
        geometry.code_plane_bytes,
        geometry.scale_plane_offset,
        geometry.scale_plane_bytes,
        geometry.weight_divisor_offset,
        geometry.payload_bytes,
    ) == (4096, 4096, 512, 4608, 4612)

    packed = (
        torch.arange(geometry.code_plane_bytes, dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(128, 32)
    )
    packed[0, 0] = 0x10
    scales = (
        torch.arange(128 * 4, dtype=torch.int64)
        .remainder(0x7F)
        .to(torch.uint8)
        .reshape(128, 4)
    )
    divisor = struct.pack("<f", 2.5)
    payload = encode_nvfp4(packed, scales, divisor, shape)

    assert len(payload) == 4612
    assert payload[0] == 0x10  # low nibble is K=0; high nibble is K=1.
    for row, lane in ((0, 0), (31, 3), (32, 0), (127, 3)):
        offset = (
            geometry.scale_plane_offset
            + (row % 32) * 16
            + (row // 32) * 4
            + lane
        )
        assert payload[offset] == int(scales[row, lane])
    assert payload[geometry.weight_divisor_offset :] == divisor

    decoded_packed, decoded_scales, decoded_divisor = decode_nvfp4_words(
        payload, shape
    )
    assert torch.equal(decoded_packed, packed)
    assert torch.equal(decoded_scales, scales)
    assert bytes(decoded_divisor.reshape(1).view(torch.uint8).numpy()) == divisor


@pytest.mark.parametrize(
    ("layout", "format_name", "shape", "message"),
    [
        ("blockscale-k16-m128x4-v1", "NVFP4", (128,), "rank 2"),
        (
            "blockscale-k16-m128x4-v1",
            "NVFP4",
            (127, 64),
            "N divisible by 128",
        ),
        (
            "blockscale-k16-m128x4-v1",
            "NVFP4",
            (128, 65),
            "K divisible by 64",
        ),
        (
            "blockscale-k16-m128x4-v1",
            "Q4G64_F16S",
            (128, 64),
            "does not accept",
        ),
        (
            "row-split-k128-v1",
            "NVFP4",
            (128, 64),
            "does not accept",
        ),
    ],
)
def test_nvfp4_layout_rejects_out_of_contract_signatures(
    layout, format_name, shape, message
):
    with pytest.raises(ValueError, match=message):
        encoded_size(layout, format_name, shape)


@pytest.mark.parametrize(
    ("format_name", "record", "prefix", "code_prefix", "scale_bytes"),
    [
        ("Q4G64_F16S", 68, (-8, -7, -1, 0, 1, 7), b"\x98\x0f\x71", struct.pack("<ee", 1.5, 0.25)),
        (
            "W8G32_F16S",
            136,
            (-127, -1, 0, 1, 127),
            b"\x81\xff\x00\x01\x7f",
            struct.pack("<eeee", 1.5, 0.25, 0.0, 0.0),
        ),
    ],
)
def test_row_record_bytes_and_exact_decode(format_name, record, prefix, code_prefix, scale_bytes):
    group = 64 if format_name.startswith("Q4") else 32
    codes = torch.zeros((2, 128 // group, group), dtype=torch.int8)
    codes[1, 0, : len(prefix)] = torch.tensor(prefix, dtype=torch.int8)
    scales = torch.zeros((2, 128 // group), dtype=torch.float16)
    scales[1, 0], scales[1, 1] = 1.5, 0.25

    assert row_record_bytes(format_name) == record
    assert encoded_size("row-record-k128-v1", format_name, (2, 128)) == 2 * record
    payload = bytes(encode_row_records(codes, scales, format_name).numpy())
    assert len(payload) == 2 * record
    assert payload[:record] == bytes(record)
    row = payload[record:]
    assert row[: len(code_prefix)] == code_prefix
    assert row[record - len(scale_bytes) :] == scale_bytes

    decoded_codes, decoded_scales = decode_row_records(payload, format_name, (2, 128))
    assert torch.equal(decoded_codes, codes.reshape(2, 128))
    assert torch.equal(decoded_scales, scales)
    values = dequantize_row_records(payload, format_name, (2, 128))
    expected = (codes.float() * scales.float().unsqueeze(-1)).reshape(2, 128).to(torch.bfloat16)
    assert torch.equal(values, expected)


@pytest.mark.parametrize("format_name", ["Q5G64_F16S", "BF16"])
def test_row_record_rejects_other_formats(format_name):
    with pytest.raises(ValueError):
        encoded_size("row-record-k128-v1", format_name, (2, 128))


def _nl4_oracle(payload: bytes, n: int, k: int) -> torch.Tensor:
    """Independent scalar decode of superblock-k256-v1 bytes: d * (u - 32) * codebook[c]."""

    codebook = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    records = (n * k // 2 + 255) // 256 * 256
    out = torch.empty(n, k, dtype=torch.float32)
    for row in range(n):
        for column in range(k):
            block = row * (k // 256) + column // 256
            (word,) = struct.unpack_from("<Q", payload, records + 8 * block)
            d = struct.unpack("<e", struct.pack("<H", word & 0xFFFF))[0]
            level = ((word >> (16 + 6 * ((column % 256) // 32))) & 63) - 32
            byte = payload[(row * k + column) // 2]
            index = byte & 0x0F if column % 2 == 0 else byte >> 4
            out[row, column] = float(torch.tensor(d, dtype=torch.float32) * level * codebook[index])
    return out


def test_superblock_round_trip_covers_every_index_level_and_signed_scale() -> None:
    n, k = 3, 512
    codes = (torch.arange(n * k) % 16).to(torch.uint8).reshape(n, k)
    sub_scales = (torch.arange(n * k // 32) % 64 - 32).to(torch.int8).reshape(n, k // 32)
    scales = torch.tensor(
        [[1.0, -0.5], [2.0**-24, -0.0], [65504.0 / 4096, -3.0e-3]], dtype=torch.float16
    )
    payload = encode_superblock(codes, sub_scales, scales, "NL4B256_F16S")
    assert payload.numel() == encoded_size("superblock-k256-v1", "NL4B256_F16S", (n, k))
    raw = payload.numpy().tobytes()

    got_codes, got_sub, got_scales = decode_superblock_words(raw, "NL4B256_F16S", (n, k))
    assert torch.equal(got_codes, codes)
    assert torch.equal(got_sub, sub_scales.to(got_sub.dtype))
    assert torch.equal(got_scales.view(torch.int16), scales.view(torch.int16))
    values = dequantize_superblock(raw, "NL4B256_F16S", (n, k))
    assert torch.equal(values, _nl4_oracle(raw, n, k))


def test_superblock_rejects_out_of_range_sub_scale_and_nonfinite_scale() -> None:
    codes = torch.zeros(1, 256, dtype=torch.uint8)
    with pytest.raises(ValueError):
        encode_superblock(codes, torch.full((1, 8), 32, dtype=torch.int8),
                          torch.ones(1, 1, dtype=torch.float16), "NL4B256_F16S")
    with pytest.raises(ValueError):
        encode_superblock(codes, torch.zeros(1, 8, dtype=torch.int8),
                          torch.full((1, 1), float("inf"), dtype=torch.float16), "NL4B256_F16S")


@pytest.mark.parametrize(
    "layout,format,shape",
    [
        ("affine-n8-k128-v1", "Q4G256_F16SO", (24, 512)),
        ("affine-row-v1", "Q4G256_F16SO", (5, 768)),
        ("affine-n8-k128-v1", "Q4G32_F16SM", (16, 384)),
    ],
)
def test_affine_layout_round_trip(layout, format, shape):
    from tools.convert.common.affine import pack_q4g32, pack_q4g256

    n, k = shape
    group = 32 if format == "Q4G32_F16SM" else 256
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    words = torch.randint(-32768, 32768, (2, n, k // group), dtype=torch.int16)
    scale, second = words.view(torch.float16)
    if format == "Q4G32_F16SM":
        payload = pack_q4g32(packed, scale, second)
    else:
        payload = pack_q4g256(packed, scale, second, embedding=layout == "affine-row-v1")
    assert payload.numel() == encoded_size(layout, format, shape) == n * k // 2 + 4 * n * k // group
    got = decode_affine_words(payload.numpy().tobytes(), layout, format, shape)
    assert torch.equal(got[0], packed)
    assert torch.equal(got[1].view(torch.int16), scale.view(torch.int16))
    assert torch.equal(got[2].view(torch.int16), second.view(torch.int16))
    with pytest.raises(ValueError):
        encoded_size("affine-row-v1", "Q4G32_F16SM", shape)
    with pytest.raises(ValueError):
        encoded_size("affine-n8-k128-v1", format, (n + 4, k))
