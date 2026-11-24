import hashlib
import json
from collections import Counter

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.container import Artifact, TensorSpec
from tools.artifact.layouts import encoded_size
from tools.convert.inkling2_mini import inventory
from tools.convert.inkling2_mini.convert import convert
from tools.convert.inkling2_mini.verify import verify


def test_registered_source_coverage():
    bindings = inventory.bindings()
    assert Counter(b.region for b in bindings) == {
        "text": 822,
        "dspark": 54,
        "vision": 422,
    }
    assert len({b.spec.name for b in bindings}) == len(bindings)
    assert len({(b.region == "dspark", b.source) for b in bindings}) == len(bindings)
    # Main index total_size plus the MTP file's tensor payload (no headers).
    expected = {"text": 18_889_358_496, "vision": 636_512_256, "dspark": 635_795_744}
    for region, size in expected.items():
        assert (
            sum(
                encoded_size(b.spec.layout, b.spec.format, b.spec.shape)
                for b in bindings
                if b.region == region
            )
            == size
        )


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    main, draft = {}, {}
    bindings, payloads = [], {}

    # Byte patterns include negative zero and NaN words; no numeric equality is used.
    def add(region, key, fmt, dtype, source_dtype, shape, data):
        source = inventory.REGION_PREFIX[region] + key
        name = region + "/" + key.replace(".", "/")
        physical = (*shape[:-1], shape[-1] // 2) if fmt == "E2M1" else shape
        layout = (
            "contiguous-le-v1"
            if fmt in ("FP32", "BF16")
            else "expert-plane-row-major-v1"
        )
        target = draft if region == "dspark" else main
        target[source] = torch.frombuffer(bytearray(data), dtype=dtype).reshape(
            physical
        )
        bindings.append(
            inventory.Binding(
                TensorSpec(name, shape, fmt, layout),
                source,
                source_dtype,
                physical,
                region,
            )
        )
        payloads[name] = data

    add(
        "text",
        "unembed.weight",
        "BF16",
        torch.bfloat16,
        "BF16",
        (3,),
        bytes.fromhex("0080c17f0100"),
    )
    add(
        "text",
        "mlp.gate.weight",
        "FP32",
        torch.float32,
        "F32",
        (2,),
        bytes.fromhex("000000803412c07f"),
    )
    add(
        "text",
        "mlp.experts.w13_weight",
        "E2M1",
        torch.uint8,
        "U8",
        (2, 2, 128),
        bytes(range(256)),
    )
    add(
        "text",
        "mlp.experts.w13_weight_scale",
        "E4M3FN",
        torch.float8_e4m3fn,
        "F8_E4M3",
        (2, 2, 8),
        bytes(range(32)),
    )
    add(
        "text",
        "mlp.experts.w13_weight_amax",
        "FP32",
        torch.float32,
        "F32",
        (2,),
        b"12345678",
    )
    add(
        "text",
        "mlp.experts.w13_weight_outer_scale_denominator",
        "FP32",
        torch.float32,
        "F32",
        (1,),
        b"abcd",
    )
    add(
        "text",
        "mlp.experts.w2_weight",
        "E4M3FN",
        torch.float8_e4m3fn,
        "F8_E4M3",
        (2, 2, 64),
        bytes(range(256)),
    )
    add(
        "text",
        "mlp.experts.w2_weight_scale",
        "UE8M0",
        torch.uint8,
        "U8",
        (2, 2, 2),
        bytes(range(8)),
    )
    add("dspark", "mask_embed", "BF16", torch.bfloat16, "BF16", (1,), b"yz")
    add("vision", "proj_out.weight", "BF16", torch.bfloat16, "BF16", (1,), b"vw")
    main["not_registered"] = torch.zeros(1)
    weight_map = {}
    for i, keys in enumerate((list(main)[::2], list(main)[1::2])):
        shard = f"model-{i}.safetensors"
        save_file({k: main[k] for k in keys}, tmp_path / shard)
        weight_map.update(dict.fromkeys(keys, shard))
    save_file(draft, tmp_path / "mtp.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    monkeypatch.setattr(inventory, "bindings", lambda: bindings)
    for attr in ("RESOURCES", "CONFIGS"):
        digests = {}
        for name in getattr(inventory, attr):
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            data = b"{}" if attr == "CONFIGS" else name.encode()
            path.write_bytes(data)
            digests[name] = hashlib.sha256(data).hexdigest()
            if attr == "RESOURCES":
                payloads["frontend/" + name] = data
        monkeypatch.setattr(inventory, attr, digests)
    return tmp_path, payloads, bindings


@pytest.mark.parametrize(
    "dspark,vision", [(True, True), (False, True), (True, False), (False, False)]
)
def test_every_byte_and_inventory_decision(checkpoint, dspark, vision):
    model, payloads, bindings = checkpoint
    out = model / "test.ninfer"
    report = json.loads(convert(model, out, dspark=dspark, vision=vision).read_text())
    enabled = {"frontend": True, "text": True, "dspark": dspark, "vision": vision}
    expected = {k: v for k, v in payloads.items() if enabled[k.split("/")[0]]}
    with Artifact(out) as artifact:
        assert artifact.identity == inventory.IDENTITY
        assert {
            o.name: bytes(artifact.payload(o)) for o in artifact.objects
        } == expected
    assert report["artifact"]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert {b["source"] for b in report["bound"]} == {
        b.source for b in bindings if enabled[b.region]
    }
    rejected = {r["source"]: r["reason"] for r in report["rejected"]}
    assert "no binding" in rejected.pop("not_registered")
    assert rejected == {
        b.source: f"{b.region} region omitted by request"
        for b in bindings
        if not enabled[b.region]
    }
    assert report["source_preflight"]["tensors"] == len(bindings) + 1
    assert verify(model, out) == (len(expected), sum(map(len, expected.values())))


def test_verifier_detects_changed_word(checkpoint):
    model, _, _ = checkpoint
    out = model / "changed.ninfer"
    convert(model, out)
    with Artifact(out) as artifact:
        offset = artifact.payload_offset + artifact.find("text/unembed/weight").offset
    with out.open("r+b") as handle:
        handle.seek(offset)
        handle.write(b"\x01")
    with pytest.raises(ValueError, match="text/unembed/weight: payload differs"):
        verify(model, out)


@pytest.mark.parametrize(
    "failure",
    [
        "index/header mismatch",
        "expected BF16",
        "missing registered",
        "differs from revision",
    ],
)
def test_refuses_invalid_input_before_writing(checkpoint, failure):
    model, _, _ = checkpoint
    index = model / "model.safetensors.index.json"
    weights = json.loads(index.read_text())["weight_map"]
    if failure == "index/header mismatch":
        del weights["not_registered"]
        index.write_text(json.dumps({"weight_map": weights}))
    elif failure == "expected BF16":
        save_file({"mask_embed": torch.zeros(1)}, model / "mtp.safetensors")
    elif failure == "missing registered":
        save_file({}, model / "mtp.safetensors")
    else:
        (model / "tokenizer.json").write_bytes(b"different")
    out = model / "invalid.ninfer"
    with pytest.raises(ValueError, match=failure):
        convert(model, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "fmt,shape", [("E2M1", (2, 3, 5)), ("E4M3FN", (2, 32)), ("NVFP4", (2, 32, 64))]
)
def test_rejects_incompatible_expert_descriptors(fmt, shape):
    with pytest.raises(ValueError):
        encoded_size("expert-plane-row-major-v1", fmt, shape)
