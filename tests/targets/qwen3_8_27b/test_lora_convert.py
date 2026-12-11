"""Registered LoRA adapter inventory, conversion, and synthetic-fixture behavior.

The oracle here is the delta itself.  For every registered site the test
reconstructs ``delta = B @ A`` from the stored artifact and compares it against
a value derived independently of the converter, so a transposed factor, a
mis-selected row range, or a missing scale fold cannot pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tools.artifact import Artifact
from tools.artifact.layouts import decode_direct
from tools.convert.qwen3_8_27b import convert_lora, lora_inventory as inventory
from tools.convert.common import embedding_head as embedding
from tools.convert.qwen3_8_27b import make_synthetic_lora as synthetic


RANK = 8
ALPHA = 24.0
SCALE = ALPHA / RANK  # 3.0: not 1.0, so an omitted or doubled fold is visible


# --------------------------------------------------------------------------
# inventory
# --------------------------------------------------------------------------


def test_registered_site_table_is_closed_and_consistent() -> None:
    assert inventory.MODEL_ID == "qwen3.8-27b"
    assert inventory.WEIGHTS_ID == "lora-bf16"
    assert len(inventory.FULL_ATTENTION_LAYERS) == 16
    assert len(inventory.GDN_LAYERS) == 48

    for spec in inventory.SITE_SPECS:
        assert spec.out_features == spec.hf_heads * (spec.hf_row_end - spec.hf_row_begin)
        assert 0 <= spec.hf_row_begin < spec.hf_row_end <= spec.hf_head_rows
        assert spec.hf_out_features == spec.hf_heads * spec.hf_head_rows

    # The fused query/gate parent is the only row selection, and its two sites
    # partition the source rows exactly.
    selections = [spec for spec in inventory.SITE_SPECS if spec.is_row_selection]
    assert [spec.key for spec in selections] == ["attention/query", "attention/gate"]
    query, gate = selections
    assert query.hf_module == gate.hf_module == "self_attn.q_proj"
    assert query.a_object == gate.a_object
    assert (query.hf_row_begin, query.hf_row_end) == (0, 256)
    assert (gate.hf_row_begin, gate.hf_row_end) == (256, 512)
    assert query.out_features + gate.out_features == query.hf_out_features

    # Every decoder linear of the text model is served, and so are both vocabulary modules.
    assert set(inventory.SITES_BY_MODULE) == (
        set(inventory.TEXT_LAYER_MODULES) | set(inventory.VOCAB_MODULES)
    )

    # The GDN input sites correct the convolution input in HF `in_proj_qkv` row order, which is
    # the order the artifact's Q4 query/key parent and Q5 value rows are concatenated in.
    qkv = inventory.SITE_BY_KEY["gdn/query_key_value"]
    z = inventory.SITE_BY_KEY["gdn/z"]
    assert (qkv.hf_module, qkv.in_features, qkv.out_features) == (
        "linear_attn.in_proj_qkv", 5120, 4096 + 6144,
    )
    assert (z.hf_module, z.in_features, z.out_features) == ("linear_attn.in_proj_z", 5120, 6144)
    assert qkv.layers() == z.layers() == inventory.GDN_LAYERS

    # The MLP gate and up sites correct the two halves of the fused gate/up parent in every layer,
    # and follow every earlier site so the slab offsets of those stay where they were.
    gate = inventory.SITE_BY_KEY["mlp/gate"]
    up = inventory.SITE_BY_KEY["mlp/up"]
    assert (gate.hf_module, gate.in_features, gate.out_features) == ("mlp.gate_proj", 5120, 17408)
    assert (up.hf_module, up.in_features, up.out_features) == ("mlp.up_proj", 5120, 17408)
    assert gate.a_object != up.a_object
    assert gate.layers() == up.layers() == tuple(range(inventory.LAYERS))
    assert inventory.SITE_KEYS[-6:-4] == ("mlp/gate", "mlp/up")

    # The GDN control sites correct the BF16 `in_proj_a` and `in_proj_b` projections and follow
    # every earlier site.
    a = inventory.SITE_BY_KEY["gdn/a"]
    b = inventory.SITE_BY_KEY["gdn/b"]
    assert (a.hf_module, a.in_features, a.out_features) == ("linear_attn.in_proj_a", 5120, 48)
    assert (b.hf_module, b.in_features, b.out_features) == ("linear_attn.in_proj_b", 5120, 48)
    assert a.a_object != b.a_object
    assert a.layers() == b.layers() == inventory.GDN_LAYERS
    assert inventory.SITE_KEYS[-4:-2] == ("gdn/a", "gdn/b")

    # The vocabulary sites are model-level, in PEFT orientation, and come last: the head maps
    # hidden to vocabulary rows, and the table's factor maps a one-hot token to hidden.
    head = inventory.SITE_BY_KEY["output_head"]
    table = inventory.SITE_BY_KEY["token_embedding"]
    assert (head.hf_module, head.in_features, head.out_features) == ("lm_head", 5120, 248320)
    assert (table.hf_module, table.in_features, table.out_features) == (
        "embed_tokens", 248320, 5120,
    )
    assert head.layers() == table.layers() == (None,)
    assert head.is_model_level and table.is_model_level
    assert inventory.a_object_name(None, head) == "text/output_head/lora_a"
    assert inventory.b_object_name(None, table) == "text/token_embedding/lora_b"
    assert inventory.SITE_KEYS[-2:] == ("output_head", "token_embedding")


def test_full_inventory_geometry() -> None:
    specs = inventory.build_tensor_specs(16, inventory.ALL_SITE_KEYS)
    assert len(specs) == 368 + 4 * 48 + 4 * 64 + 4 * 48 + 4
    # The two vocabulary sites add 16 x (5120 + 248320) twice.
    assert inventory.parameter_count(16, inventory.ALL_SITE_KEYS) == 116_727_808 + 8_110_080

    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert all(spec.format == "BF16" for spec in specs)
    assert all(spec.layout == "contiguous-le-v1" for spec in specs)
    assert all(len(spec.shape) == 2 for spec in specs)

    # A shared lora_A is stored once, at its first use inside the layer.
    layer3 = [name for name in names if name.startswith("text/layers/3/")]
    assert layer3[0] == "text/layers/3/attention/query_gate/lora_a"
    assert layer3[1] == "text/layers/3/attention/query/lora_b"
    assert layer3[2] == "text/layers/3/attention/gate/lora_b"
    assert sum(1 for name in layer3 if name.endswith("query_gate/lora_a")) == 1

    # The model-level objects follow the last layer.
    assert names[-4:] == [
        "text/output_head/lora_a",
        "text/output_head/lora_b",
        "text/token_embedding/lora_a",
        "text/token_embedding/lora_b",
    ]
    assert [spec.shape for spec in specs[-4:]] == [
        (16, 5120), (248320, 16), (16, 248320), (5120, 16),
    ]


def test_partial_site_sets_are_valid() -> None:
    attention_only = frozenset(
        key for key in inventory.SITE_KEYS if key.startswith("attention/")
    )
    specs = inventory.build_tensor_specs(16, attention_only)
    assert len(specs) == 16 * 9
    assert all("/mlp/" not in spec.name and "/gdn/" not in spec.name for spec in specs)

    with pytest.raises(ValueError, match="at least one registered site"):
        inventory.build_tensor_specs(16, frozenset())
    with pytest.raises(ValueError, match="not registered"):
        inventory.build_tensor_specs(12, inventory.ALL_SITE_KEYS)


# --------------------------------------------------------------------------
# conversion round trip
# --------------------------------------------------------------------------


def _convert(tmp_path: Path, kind: str, tag: str = "", **kwargs) -> tuple[Artifact, dict, dict]:
    stem = f"{kind}_{kwargs.get('variant', 'a')}{tag}"
    source = tmp_path / f"src_{stem}"
    manifest = synthetic.write_adapter(
        out_dir=source,
        kind=kind,
        rank=kwargs.get("rank", RANK),
        alpha=kwargs.get("alpha", ALPHA),
        variant=kwargs.get("variant", "a"),
        seed=kwargs.get("seed", 11),
        site_keys=kwargs.get("site_keys", inventory.ALL_SITE_KEYS),
        sigma=kwargs.get("sigma", 0.02),
        use_rslora=kwargs.get("use_rslora", False),
    )
    out = tmp_path / f"{stem}.lora.ninfer"
    report = convert_lora.convert(source, out)
    return Artifact.open(out), manifest, report


def _decoded(artifact: Artifact, name: str) -> torch.Tensor:
    obj = artifact.find(name)
    return decode_direct(artifact.payload(obj), obj.format, tuple(obj.shape))


def _site_delta(
    artifact: Artifact, layer: int | None, site: inventory.LoraSiteSpec
) -> torch.Tensor:
    a = _decoded(artifact, inventory.a_object_name(layer, site)).to(torch.float32)
    b = _decoded(artifact, inventory.b_object_name(layer, site)).to(torch.float32)
    assert a.shape == (RANK, site.in_features)
    assert b.shape == (site.out_features, RANK)
    return b @ a


def _site_delta_support(
    artifact: Artifact, layer: int | None, site: inventory.LoraSiteSpec
) -> dict[tuple[int, int], float]:
    """The nonzero entries of ``B @ A``, without materialising a vocabulary-sized delta.

    Only rows where ``B`` is nonzero and columns where ``A`` is nonzero can hold a nonzero entry,
    so the product over those is exact and small for a sparse canary.
    """

    a = _decoded(artifact, inventory.a_object_name(layer, site)).to(torch.float32)
    b = _decoded(artifact, inventory.b_object_name(layer, site)).to(torch.float32)
    rows = torch.nonzero(b.abs().sum(dim=1)).flatten()
    columns = torch.nonzero(a.abs().sum(dim=0)).flatten()
    product = b[rows] @ a[:, columns]
    return {
        (int(rows[i]), int(columns[j])): float(product[i, j])
        for i, j in torch.nonzero(product).tolist()
    }


def test_zero_adapter_produces_an_exactly_zero_delta(tmp_path: Path) -> None:
    artifact, _manifest, report = _convert(tmp_path, "zero")
    assert artifact.identity.model_id == "qwen3.8-27b"
    assert artifact.identity.weights_id == "lora-bf16"
    assert all(obj.kind == "tensor" for obj in artifact.objects)

    for site in inventory.SITE_SPECS:
        for layer in (site.layers()[0], site.layers()[-1]):
            a = _decoded(artifact, inventory.a_object_name(layer, site))
            b = _decoded(artifact, inventory.b_object_name(layer, site))
            # B is exactly zero; A is deliberately not, so the A-projection is
            # still exercised at run time.
            assert torch.count_nonzero(b) == 0
            assert torch.count_nonzero(a) > 0
    assert report["adapter"]["folded_scale"] == SCALE


def test_canary_delta_is_exactly_one_scaled_entry_per_site(tmp_path: Path) -> None:
    artifact, manifest, _report = _convert(tmp_path, "canary")
    expected = manifest["expected_delta_entries"]
    assert len(expected) == 16 * 5 + 48 * 5 + 64 * 3 + 2

    by_site: dict[tuple[int | None, str], dict] = {
        (entry["layer"], entry["site"]): entry for entry in expected
    }
    for site in inventory.SITE_SPECS:
        for layer in site.layers():
            entry = by_site[(layer, site.key)]
            support = _site_delta_support(artifact, layer, site)
            assert len(support) == 1, f"layer {layer} site {site.key}: {len(support)} entries"
            ((row, column), value), = support.items()
            assert (row, column) == (entry["row"], entry["column"])
            assert value == pytest.approx(entry["value"] * SCALE, rel=1e-2)


def test_query_gate_deinterleave_maps_every_head_boundary(tmp_path: Path) -> None:
    """A canary at source row p must land in the site and row the parent implies."""

    query = inventory.SITE_BY_KEY["attention/query"]
    gate = inventory.SITE_BY_KEY["attention/gate"]
    layer = inventory.FULL_ATTENTION_LAYERS[0]

    source = tmp_path / "deinterleave"
    state: dict[str, torch.Tensor] = {}
    probes = [0, 255, 256, 511, 512, 767, 6143, 6144, 12287]

    for probe in probes:
        head, within = divmod(probe, query.hf_head_rows)
        if within < query.hf_row_end:
            site, expected_row = query, head * 256 + within
        else:
            site, expected_row = gate, head * 256 + (within - gate.hf_row_begin)

        a = torch.zeros(RANK, query.in_features, dtype=torch.float32)
        a[0, probe % query.in_features] = 1.0
        b = torch.zeros(query.hf_out_features, RANK, dtype=torch.float32)
        b[probe, 0] = 1.0
        state.clear()
        stem = f"base_model.model.model.language_model.layers.{layer}.self_attn.q_proj"
        state[f"{stem}.lora_A.weight"] = a
        state[f"{stem}.lora_B.weight"] = b

        entries = convert_lora.parse_adapter_state(dict(state))
        config = convert_lora.AdapterConfig(
            rank=RANK, storage_rank=RANK, alpha=ALPHA, scale=SCALE, use_rslora=False,
            target_modules=("q_proj",), base_model_name=None,
        )
        _a_q, b_q = convert_lora.build_site_tensors(entries, layer, query, config)
        _a_g, b_g = convert_lora.build_site_tensors(entries, layer, gate, config)

        selected = b_q if site is query else b_g
        other = b_g if site is query else b_q
        nonzero = torch.nonzero(selected.to(torch.float32))
        assert nonzero.shape[0] == 1, f"probe {probe} produced {nonzero.shape[0]} rows"
        assert int(nonzero[0, 0]) == expected_row, (
            f"probe {probe}: landed in row {int(nonzero[0, 0])}, expected {expected_row} "
            f"of {site.key}"
        )
        assert torch.count_nonzero(other) == 0, f"probe {probe} leaked into the peer site"
    assert source == source  # tmp_path is unused on this path by design


def test_scale_fold_is_applied_exactly_once(tmp_path: Path) -> None:
    plain, manifest, report_plain = _convert(tmp_path, "canary", tag="_plain")
    assert report_plain["adapter"]["folded_scale"] == ALPHA / RANK

    rs, _m2, report_rs = _convert(tmp_path, "canary", tag="_rs", use_rslora=True)
    assert report_rs["adapter"]["use_rslora"] is True
    assert report_rs["adapter"]["folded_scale"] == pytest.approx(ALPHA / (RANK**0.5))

    site = inventory.SITE_BY_KEY["attention/output"]
    layer = inventory.FULL_ATTENTION_LAYERS[0]
    entry = next(
        e for e in manifest["expected_delta_entries"]
        if e["layer"] == layer and e["site"] == site.key
    )

    # A canary carries constant 1.0, so the stored delta is the fold itself.
    plain_delta = _site_delta(plain, layer, site)[entry["row"], entry["column"]].item()
    rs_delta = _site_delta(rs, layer, site)[entry["row"], entry["column"]].item()
    assert plain_delta == pytest.approx(entry["value"] * ALPHA / RANK, rel=1e-2)
    assert rs_delta == pytest.approx(entry["value"] * ALPHA / (RANK**0.5), rel=1e-2)
    assert rs_delta / plain_delta == pytest.approx(RANK**0.5, rel=1e-2)


def test_distinct_variants_disagree_everywhere(tmp_path: Path) -> None:
    a_art, a_manifest, _ = _convert(tmp_path, "distinct", variant="a")
    b_art, b_manifest, _ = _convert(tmp_path, "distinct", variant="b")

    a_entries = {(e["layer"], e["site"]): e for e in a_manifest["expected_delta_entries"]}
    b_entries = {(e["layer"], e["site"]): e for e in b_manifest["expected_delta_entries"]}
    assert a_entries.keys() == b_entries.keys()

    differing = 0
    for key, a_entry in a_entries.items():
        b_entry = b_entries[key]
        if (a_entry["row"], a_entry["column"], a_entry["value"]) != (
            b_entry["row"], b_entry["column"], b_entry["value"]
        ):
            differing += 1
    assert differing == len(a_entries), "every site must differ between routing variants"

    site = inventory.SITE_BY_KEY["mlp/down"]
    assert not torch.equal(_site_delta(a_art, 0, site), _site_delta(b_art, 0, site))


def test_random_adapter_is_dense_and_bounded(tmp_path: Path) -> None:
    artifact, _manifest, _report = _convert(tmp_path, "random", sigma=0.02)
    site = inventory.SITE_BY_KEY["attention/key"]
    delta = _site_delta(artifact, inventory.FULL_ATTENTION_LAYERS[0], site)
    density = torch.count_nonzero(delta) / delta.numel()
    assert density > 0.99
    assert torch.isfinite(delta).all()


def test_report_records_the_adapter_contract(tmp_path: Path) -> None:
    out = tmp_path / "reported.lora.ninfer"
    source = tmp_path / "reported_src"
    synthetic.write_adapter(
        out_dir=source, kind="canary", rank=RANK, alpha=ALPHA, variant="a",
        seed=5, site_keys=inventory.ALL_SITE_KEYS, sigma=0.02, use_rslora=False,
    )
    report = convert_lora.convert(source, out)
    sidecar = json.loads(out.with_suffix(out.suffix + ".conversion.json").read_text())
    assert sidecar == report
    assert report["identity"] == {"model_id": "qwen3.8-27b", "weights_id": "lora-bf16"}
    assert report["objects"]["formats"] == {"BF16": 1012}
    assert report["objects"]["layouts"] == {"contiguous-le-v1": 1012}
    assert report["objects"]["resources"] == 0
    assert sorted(report["adapter"]["sites"]) == sorted(inventory.SITE_KEYS)


# --------------------------------------------------------------------------
# decision adapters
# --------------------------------------------------------------------------


def _decision_source(tmp_path: Path, temperature: float = 1.38) -> Path:
    source = tmp_path / "decision_src"
    synthetic.write_adapter(
        out_dir=source, kind="random", rank=RANK, alpha=ALPHA, variant="a",
        seed=9, site_keys=inventory.ALL_SITE_KEYS, sigma=0.02, use_rslora=False,
    )
    synthetic.write_decision_head(source, seed=9, sigma=0.01, temperature=temperature)
    return source


def test_decision_head_round_trips_as_bf16_with_its_metadata(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    source = _decision_source(tmp_path)
    head = convert_lora.load_decision_head(
        source / "decision_head.safetensors", description="probe", release_date="2026-09-30"
    )
    out = tmp_path / "decider.lora.ninfer"
    report = convert_lora.convert(source, out, decision_head=head)
    artifact = Artifact.open(out)

    # Head objects follow every factor and the metadata resource is last, so a generative
    # prefix of the directory is exactly the generative adapter.
    names = [obj.name for obj in artifact.objects]
    assert names[-5:] == [name for name, _ in inventory.DECISION_HEAD_TENSORS] + [
        inventory.DECISION_METADATA_OBJECT
    ]
    assert report["kind"] == "decision"
    assert report["objects"]["resources"] == 1

    # BF16 round-to-nearest-even of the trainer's FP32 values, bit for bit.
    stored = load_file(str(source / "decision_head.safetensors"))
    for key, name in (("query.weight", "decision/head/query/weight"),
                      ("query.bias", "decision/head/query/bias"),
                      ("key.weight", "decision/head/key/weight"),
                      ("key.bias", "decision/head/key/bias")):
        expected = stored[key].to(torch.bfloat16)
        assert torch.equal(_decoded(artifact, name).view(torch.int16),
                           expected.view(torch.int16))

    metadata = json.loads(bytes(artifact.payload(artifact.find(inventory.DECISION_METADATA_OBJECT))))
    assert set(metadata) == inventory.DECISION_METADATA_KEYS
    assert metadata["delimiters"] == inventory.DECISION_DELIMITERS
    assert metadata["description"] == "probe"
    assert metadata["release_date"] == "2026-09-30"
    # The temperature is stored as the FP32 value the engine divides by, exactly.
    assert metadata["temperature"] == float(torch.tensor(1.38, dtype=torch.float32))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pointer_dim", "128", "pointer_dim"),
        ("logit_scale", "0.125", "logit_scale"),
        ("readout", "last_token", "readout"),
        ("escape", "none", "escape"),
        ("delimiters", json.dumps({**inventory.DECISION_DELIMITERS, "decide": "<|im_end|>"}),
         "delimiters"),
        ("delimiter_ids", json.dumps({**inventory.DECISION_DELIMITER_IDS, "state": 1}),
         "delimiter ids"),
        ("temperature", "0", "temperature"),
        ("release_date", "2026-02-30", "release date"),
    ],
)
def test_decision_head_contract_violations_are_rejected(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = _decision_source(tmp_path)
    path = source / "decision_head.safetensors"
    with safe_open(str(path), framework="pt") as handle:
        metadata = dict(handle.metadata())
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    metadata[field] = value
    save_file(tensors, str(path), metadata=metadata)
    with pytest.raises(convert_lora.LoraConversionError, match=message):
        convert_lora.load_decision_head(path)


def test_decision_head_with_a_foreign_tensor_is_rejected(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = _decision_source(tmp_path)
    path = source / "decision_head.safetensors"
    with safe_open(str(path), framework="pt") as handle:
        metadata = dict(handle.metadata())
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    tensors["key.weight"] = tensors["key.weight"][:, :4096].contiguous()
    save_file(tensors, str(path), metadata=metadata)
    with pytest.raises(convert_lora.LoraConversionError, match="shape"):
        convert_lora.load_decision_head(path)


# --------------------------------------------------------------------------
# embedding adapters
# --------------------------------------------------------------------------


def _embedding_source(tmp_path: Path, dim: int = 512, **head) -> Path:
    source = tmp_path / "embedding_src"
    synthetic.write_adapter(
        out_dir=source, kind="random", rank=RANK, alpha=ALPHA, variant="a",
        seed=9, site_keys=frozenset({"attention/query", "mlp/down"}), sigma=0.02,
        use_rslora=False,
    )
    embedding.write_synthetic_head(
        source / embedding.HEAD_FILE, hidden=inventory.HIDDEN, dim=dim,
        readout=inventory.EMBEDDING_READOUT, pooling_token=inventory.EMBEDDING_POOLING_TOKEN,
        seed=9, sigma=0.01, **head,
    )
    return source


def _load_embedding_head(path: Path, **overrides) -> embedding.EmbeddingHead:
    return embedding.load_embedding_head(
        path, hidden=inventory.HIDDEN, max_dim=inventory.HIDDEN,
        readout=inventory.EMBEDDING_READOUT, pooling_token=inventory.EMBEDDING_POOLING_TOKEN,
        **overrides,
    )


def test_embedding_head_round_trips_as_bf16_with_its_metadata(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    source = _embedding_source(tmp_path, matryoshka_dims=[64, 128, 512])
    head = _load_embedding_head(source / embedding.HEAD_FILE, description="probe")
    out = tmp_path / "embedder.lora.ninfer"
    report = convert_lora.convert(source, out, embedding_head=head)
    artifact = Artifact.open(out)

    names = [obj.name for obj in artifact.objects]
    assert names[-3:] == [embedding.WEIGHT_OBJECT, embedding.BIAS_OBJECT, embedding.METADATA_OBJECT]
    assert report["kind"] == "embedding"
    stored = load_file(str(source / embedding.HEAD_FILE))
    for key, name in (("weight", embedding.WEIGHT_OBJECT), ("bias", embedding.BIAS_OBJECT)):
        expected = stored[key].to(torch.bfloat16)
        assert torch.equal(_decoded(artifact, name).view(torch.int16), expected.view(torch.int16))

    metadata = json.loads(bytes(artifact.payload(artifact.find(embedding.METADATA_OBJECT))))
    assert metadata == {
        "format": "ninfer-embedding-head",
        "format_version": 1,
        "embedding_dim": 512,
        "hidden_size": 5120,
        "matryoshka_dims": [64, 128, 512],
        "readout": "final_norm",
        "pooling_token": "<|endoftext|>",
        "escape": "kev-v1",
        "default_instruction": "Represent this text for retrieval.",
        "max_item_tokens": 8192,
        "description": "probe",
        "release_date": "2026-11-28",
        "base_model": "",
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("embedding_dim", "6000", "embedding_dim"),
        ("hidden_size", "4096", "hidden_size"),
        ("matryoshka_dims", "[64, 256]", "matryoshka_dims"),
        ("matryoshka_dims", "[256, 64, 512]", "matryoshka_dims"),
        ("pooling_token", "<|im_end|>", "pooling_token"),
        ("readout", "mean", "readout"),
        ("max_item_tokens", "1", "max_item_tokens"),
        ("release_date", "2026-02-30", "release date"),
    ],
)
def test_embedding_head_contract_violations_are_rejected(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = _embedding_source(tmp_path) / embedding.HEAD_FILE
    with safe_open(str(path), framework="pt") as handle:
        metadata = dict(handle.metadata())
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    metadata[field] = value
    save_file(tensors, str(path), metadata=metadata)
    with pytest.raises(ValueError, match=message):
        _load_embedding_head(path)


def test_an_adapter_carries_one_head(tmp_path: Path) -> None:
    source = _embedding_source(tmp_path)
    synthetic.write_decision_head(source, seed=9, sigma=0.01, temperature=1.0)
    with pytest.raises(convert_lora.LoraConversionError, match="not both"):
        convert_lora.convert(
            source,
            tmp_path / "both.lora.ninfer",
            decision_head=convert_lora.load_decision_head(source / "decision_head.safetensors"),
            embedding_head=_load_embedding_head(source / embedding.HEAD_FILE),
        )


# --------------------------------------------------------------------------
# rejections
# --------------------------------------------------------------------------


def _write_config(tmp_path: Path, **overrides) -> Path:
    directory = tmp_path / f"cfg{len(list(tmp_path.iterdir()))}"
    directory.mkdir(parents=True, exist_ok=True)
    config = synthetic.build_adapter_config(RANK, ALPHA, inventory.ALL_SITE_KEYS, False)
    config.update(overrides)
    (directory / "adapter_config.json").write_text(json.dumps(config))
    return directory


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"peft_type": "IA3"}, "only 'LORA' converts"),
        ({"use_dora": True}, "use_dora is set: DoRA"),
        ({"lora_bias": True}, "lora_bias is set"),
        ({"bias": "all"}, "train with bias='none'"),
        (
            {"modules_to_save": ["lm_head"]},
            "modules_to_save is set to \\['lm_head'\\].*list them in target_modules",
        ),
        (
            {"trainable_token_indices": [248044, 248045]},
            "trainable_token_indices is set to \\[248044, 248045\\].*list it in target_modules",
        ),
        ({"target_parameters": ["experts.gate_up_proj"]}, "target_parameters is set"),
        ({"rank_pattern": {"q_proj": 32}}, "rank_pattern is non-empty"),
        ({"alpha_pattern": {"q_proj": 64}}, "alpha_pattern is non-empty"),
        ({"layers_to_transform": [0, 1]}, "layers_to_transform is set"),
        ({"r": 96}, "exceeds the served maximum 64"),
        ({"r": 0}, "must be positive"),
        ({"target_modules": {"q_proj": 1}}, "neither a string nor a list"),
        ({"base_model_name_or_path": "Qwen/Qwen3.6-35B-A3B"}, "does not name a Qwen3.8-27B"),
        ({"base_model_name_or_path": "meta-llama/Llama-3.1-8B"}, "does not name a Qwen3.8-27B"),
        ({"base_model_name_or_path": "Qwen/Qwen3.8-27B0"}, "does not name a Qwen3.8-27B"),
        ({"base_model_name_or_path": "Qwen/Qwen3.8-270B"}, "does not name a Qwen3.8-27B"),
        ({"base_model_name_or_path": "Qwen/XQwen3.8-27B"}, "does not name a Qwen3.8-27B"),
        ({"init_lora_weights": "pissa"}, "init_lora_weights='pissa' trains against base weights"),
        ({"init_lora_weights": "pissa_niter_16"}, "init_lora_weights='pissa_niter_16'"),
        ({"init_lora_weights": "olora"}, "init_lora_weights='olora'"),
        ({"init_lora_weights": "corda"}, "init_lora_weights='corda'"),
        ({"init_lora_weights": "loftq"}, "init_lora_weights='loftq'"),
    ],
)
def test_rejected_adapter_configurations(tmp_path: Path, overrides: dict, message: str) -> None:
    directory = _write_config(tmp_path, **overrides)
    with pytest.raises(convert_lora.LoraConversionError, match=message):
        convert_lora.load_adapter_config(directory)


def _resolution_state(prefix: str = "base_model.model.model.language_model") -> dict:
    state = {}
    for layer in inventory.GDN_LAYERS:
        state |= _pair(layer, "linear_attn.in_proj_z", 6144, 5120, prefix=prefix)
    for layer in inventory.FULL_ATTENTION_LAYERS:
        state |= _pair(layer, "self_attn.q_proj", 12288, 5120, prefix=prefix)
    return state


def _fully_qualified(stack: str) -> list[str]:
    return [f"{stack}.layers.{layer}.linear_attn.in_proj_z" for layer in inventory.GDN_LAYERS] + [
        f"{stack}.layers.{layer}.self_attn.q_proj" for layer in inventory.FULL_ATTENTION_LAYERS
    ]


@pytest.mark.parametrize(
    ("target_modules", "prefix"),
    [
        ("all-linear", "base_model.model.model.language_model"),
        (r".*\.(q_proj|in_proj_z)", "base_model.model.model.language_model"),
        (["in_proj_z", "self_attn.q_proj"], "base_model.model.model.language_model"),
        (_fully_qualified("model.language_model"), "base_model.model.model.language_model"),
        (_fully_qualified("model"), "base_model.model.model"),
        (None, "base_model.model.model.language_model"),
    ],
)
def test_target_module_forms_resolve_the_stored_sites(
    tmp_path: Path, target_modules: object, prefix: str
) -> None:
    """A list entry names a module by its whole path in the base model or a dotted suffix of it."""

    config = convert_lora.load_adapter_config(_write_config(tmp_path, target_modules=target_modules))
    entries = convert_lora.parse_adapter_state(_resolution_state(prefix))
    assert convert_lora.resolve_sites(entries, config) == {
        "gdn/z", "attention/query", "attention/gate"
    }


@pytest.mark.parametrize(
    "target_modules",
    [
        # One fully qualified module missing.
        _fully_qualified("model.language_model")[1:],
        # A whole path from the other wrapper, and a partial component that is not a dotted suffix.
        _fully_qualified("model"),
        ["proj_z", "q_proj"],
    ],
)
def test_list_entries_that_miss_a_stored_module_are_rejected(
    tmp_path: Path, target_modules: list[str]
) -> None:
    config = convert_lora.load_adapter_config(_write_config(tmp_path, target_modules=target_modules))
    entries = convert_lora.parse_adapter_state(_resolution_state())
    with pytest.raises(convert_lora.LoraConversionError, match="does not name"):
        convert_lora.resolve_sites(entries, config)


@pytest.mark.parametrize(
    "base",
    [
        "Qwen/Qwen3.8-27B",
        "/volume/models/Qwen3.8-27B-nf4-20261019/",
        "models/qwen3_8_27b",
        "models/qwen3_8_27b.ninfer",
        "",
    ],
)
def test_qwen3_8_27b_bases_are_accepted(tmp_path: Path, base: str) -> None:
    directory = _write_config(tmp_path, base_model_name_or_path=base)
    assert convert_lora.load_adapter_config(directory).base_model_name == (base or None)


# A public exact-base adapter_config.json (PEFT 0.18.1, all twelve decoder linears), as published.
_PUBLIC_ALL_LINEAR_CONFIG = {
    "alpha_pattern": {}, "arrow_config": None, "auto_mapping": None,
    "base_model_name_or_path": "Qwen/Qwen3.8-27B", "bias": "none", "corda_config": None,
    "ensure_weight_tying": False, "eva_config": None, "exclude_modules": None,
    "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True,
    "layer_replication": None, "layers_pattern": None, "layers_to_transform": None,
    "loftq_config": {}, "lora_alpha": 32, "lora_bias": False, "lora_dropout": 0.0,
    "megatron_config": None, "megatron_core": "megatron.core", "modules_to_save": None,
    "peft_type": "LORA", "peft_version": "0.18.1", "qalora_group_size": 16, "r": 16,
    "rank_pattern": {}, "revision": None,
    "target_modules": [
        "in_proj_b", "gate_proj", "o_proj", "in_proj_qkv", "v_proj", "up_proj", "in_proj_z",
        "k_proj", "in_proj_a", "q_proj", "out_proj", "down_proj",
    ],
    "target_parameters": None, "task_type": "CAUSAL_LM", "trainable_token_indices": None,
    "use_dora": False, "use_qalora": False, "use_rslora": False,
}


def test_public_all_linear_config_converts_every_decoder_linear(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    directory = tmp_path / "public"
    directory.mkdir()
    (directory / "adapter_config.json").write_text(json.dumps(_PUBLIC_ALL_LINEAR_CONFIG))
    config = convert_lora.load_adapter_config(directory)
    assert (config.rank, config.storage_rank, config.scale) == (16, 16, 2.0)

    # Zero factors at every module's real shape in every layer it exists in, with seeded control
    # factors in one GDN layer so their objects can be checked against the source.
    rank = 16
    layer = inventory.GDN_LAYERS[0]
    generator = torch.Generator().manual_seed(5)
    control = {
        module: (
            torch.randn(rank, 5120, generator=generator).to(torch.bfloat16),
            torch.randn(48, rank, generator=generator).to(torch.bfloat16),
        )
        for module in ("linear_attn.in_proj_a", "linear_attn.in_proj_b")
    }
    state: dict[str, torch.Tensor] = {}
    for module in inventory.TEXT_LAYER_MODULES:
        site = inventory.SITE_BY_KEY[inventory.SITES_BY_MODULE[module][0]]
        for index in site.layers():
            stem = f"base_model.model.model.language_model.layers.{index}.{module}"
            if index == layer and module in control:
                a, b = control[module]
            else:
                # Fresh tensors per key: safetensors refuses to save shared storage.
                a = torch.zeros(rank, site.in_features, dtype=torch.bfloat16)
                b = torch.zeros(site.hf_out_features, rank, dtype=torch.bfloat16)
            state[f"{stem}.lora_A.weight"] = a
            state[f"{stem}.lora_B.weight"] = b
    save_file(state, str(directory / "adapter_model.safetensors"))

    out = tmp_path / "public.lora.ninfer"
    convert_lora.convert(directory, out)
    artifact = Artifact.open(out)
    decoder_sites = frozenset(
        key for key in inventory.SITE_KEYS if not inventory.SITE_BY_KEY[key].is_model_level
    )
    assert len(artifact.objects) == len(inventory.build_tensor_specs(rank, decoder_sites))
    for key, module in (("gdn/a", "linear_attn.in_proj_a"), ("gdn/b", "linear_attn.in_proj_b")):
        site = inventory.SITE_BY_KEY[key]
        a, b = control[module]
        assert torch.equal(_decoded(artifact, inventory.a_object_name(layer, site)), a)
        # The scale 2 folds into B exactly.
        assert torch.equal(
            _decoded(artifact, inventory.b_object_name(layer, site)), (2 * b.float()).bfloat16()
        )


_HEAD_STEM = "base_model.model.lm_head"
_TABLE_STEM = "base_model.model.model.language_model.embed_tokens"


def _vocab_factors() -> dict[str, torch.Tensor]:
    """PEFT's keys for both vocabulary modules (a Linear head and an Embedding table); the parse
    and site resolution under test never read the shapes."""

    return {
        f"{_HEAD_STEM}.lora_A.weight": torch.zeros(RANK, 8),
        f"{_HEAD_STEM}.lora_B.weight": torch.zeros(8, RANK),
        f"{_TABLE_STEM}.lora_embedding_A": torch.zeros(RANK, 8),
        f"{_TABLE_STEM}.lora_embedding_B": torch.zeros(8, RANK),
    }


def test_vocabulary_factors_convert_in_peft_orientation(tmp_path: Path) -> None:
    """The head stores PEFT's lora_A/lora_B and the table its lora_embedding_A/B unchanged but for
    the scale fold, so delta(id) = B @ A[:, id] is the table's correction of token `id`."""

    site_keys = frozenset({"output_head", "token_embedding"})
    source = tmp_path / "vocab"
    synthetic.write_adapter(
        out_dir=source, kind="random", rank=RANK, alpha=ALPHA, variant="a",
        seed=7, site_keys=site_keys, sigma=0.05, use_rslora=False,
    )
    config = json.loads((source / "adapter_config.json").read_text())
    assert config["target_modules"] == ["embed_tokens", "lm_head"]
    out = tmp_path / "vocab.lora.ninfer"
    report = convert_lora.convert(source, out)
    assert sorted(report["adapter"]["sites"]) == sorted(site_keys)
    assert report["adapter"]["stored_parameters"] == 2 * RANK * (5120 + 248320)
    artifact = Artifact.open(out)
    assert [obj.name for obj in artifact.objects] == [
        "text/output_head/lora_a",
        "text/output_head/lora_b",
        "text/token_embedding/lora_a",
        "text/token_embedding/lora_b",
    ]

    from safetensors.torch import load_file

    peft = load_file(str(source / "adapter_model.safetensors"))
    for key, a_key, b_key in (
        ("output_head", f"{_HEAD_STEM}.lora_A.weight", f"{_HEAD_STEM}.lora_B.weight"),
        ("token_embedding", f"{_TABLE_STEM}.lora_embedding_A", f"{_TABLE_STEM}.lora_embedding_B"),
    ):
        site = inventory.SITE_BY_KEY[key]
        a = _decoded(artifact, inventory.a_object_name(None, site))
        b = _decoded(artifact, inventory.b_object_name(None, site))
        assert torch.equal(a, peft[a_key].to(torch.bfloat16))
        assert torch.equal(b, (peft[b_key].to(torch.float32) * SCALE).to(torch.bfloat16))

    # The table's correction of a token is column `id` of A through B, PEFT's Embedding form.
    site = inventory.SITE_BY_KEY["token_embedding"]
    a = _decoded(artifact, inventory.a_object_name(None, site)).to(torch.float64)
    b = _decoded(artifact, inventory.b_object_name(None, site)).to(torch.float64)
    ids = torch.tensor([0, 151643, 248319])
    one_hot = torch.zeros(248320, ids.numel(), dtype=torch.float64)
    one_hot[ids, torch.arange(ids.numel())] = 1.0
    assert torch.equal(b @ (a @ one_hot), b @ a[:, ids])


@pytest.mark.parametrize(
    "table_stem",
    [_TABLE_STEM, "base_model.model.model.embed_tokens"],
)
def test_vocabulary_base_layer_copies_are_skipped(table_stem: str) -> None:
    """PEFT's save_embedding_layers stores each targeted module's frozen base table."""

    frozen = torch.zeros(1, 1, dtype=torch.bfloat16).expand(248320, 5120)
    state = _pair(3, "self_attn.k_proj", 1024, 5120)
    state |= {
        f"{_HEAD_STEM}.lora_A.weight": torch.zeros(RANK, 5120),
        f"{_HEAD_STEM}.lora_B.weight": torch.zeros(248320, RANK),
        f"{_HEAD_STEM}.base_layer.weight": frozen,
        f"{table_stem}.lora_embedding_A": torch.zeros(RANK, 248320),
        f"{table_stem}.lora_embedding_B": torch.zeros(5120, RANK),
        f"{table_stem}.base_layer.weight": frozen,
    }
    entries = convert_lora.parse_adapter_state(state)
    assert {key: factors.path for key, factors in entries.items()} == {
        (3, "self_attn.k_proj"): "model.language_model.layers.3.self_attn.k_proj",
        (None, "lm_head"): "lm_head",
        (None, "embed_tokens"): table_stem.removeprefix("base_model.model."),
    }
    assert all(set(factors.sides) == {"A", "B"} for factors in entries.values())


def test_all_linear_never_implies_the_vocabulary_sites(tmp_path: Path) -> None:
    state = _resolution_state() | _vocab_factors()
    entries = convert_lora.parse_adapter_state(state)

    config = convert_lora.load_adapter_config(_write_config(tmp_path, target_modules="all-linear"))
    with pytest.raises(convert_lora.LoraConversionError, match="never wraps lm_head or embed_tokens"):
        convert_lora.resolve_sites(entries, config)

    # A list must name the vocabulary modules like any other stored module.
    config = convert_lora.load_adapter_config(
        _write_config(tmp_path, target_modules=["in_proj_z", "q_proj"])
    )
    with pytest.raises(convert_lora.LoraConversionError, match="does not name"):
        convert_lora.resolve_sites(entries, config)
    config = convert_lora.load_adapter_config(
        _write_config(tmp_path, target_modules=["in_proj_z", "q_proj", "lm_head", "embed_tokens"])
    )
    assert convert_lora.resolve_sites(entries, config) == {
        "gdn/z", "attention/query", "attention/gate", "output_head", "token_embedding"
    }

    # all-linear over the decoder stack alone still converts.
    config = convert_lora.load_adapter_config(_write_config(tmp_path, target_modules="all-linear"))
    entries = convert_lora.parse_adapter_state(_resolution_state())
    assert "output_head" not in convert_lora.resolve_sites(entries, config)


def test_a_vocabulary_module_missing_a_factor_is_rejected() -> None:
    state = _vocab_factors()
    del state[f"{_TABLE_STEM}.lora_embedding_B"]
    with pytest.raises(convert_lora.LoraConversionError,
                       match="module embed_tokens is missing lora_B"):
        convert_lora.parse_adapter_state(state)


def _pair(layer: int, module: str, rows: int, columns: int, rank: int = RANK,
          prefix: str = "base_model.model.model.language_model") -> dict[str, torch.Tensor]:
    stem = f"{prefix}.layers.{layer}.{module}" if prefix else f"layers.{layer}.{module}"
    return {
        f"{stem}.lora_A.weight": torch.zeros(rank, columns),
        f"{stem}.lora_B.weight": torch.zeros(rows, rank),
    }


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight", "vision-tower"),
        ("base_model.model.model.visual.merger.linear_fc1.lora_B.weight", "vision-tower"),
        ("base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight", "MTP"),
        ("base_model.model.model.layers.3.self_attn.q_proj.lora_magnitude_vector", "DoRA"),
        ("base_model.model.model.lm_head.lora_A.weight", "name neither a decoder layer"),
        ("base_model.model.lm_head.lora_embedding_A", "not a LoRA factor of lm_head"),
        ("base_model.model.model.embed_tokens.lora_A.weight", "not a LoRA factor of embed_tokens"),
        ("base_model.model.model.embed_tokens.weight", "resized copy of the vocabulary module"),
        ("base_model.model.lm_head.base_layer.weight", "the vocabulary was resized"),
    ],
)
def test_non_text_and_dora_tensors_are_rejected(key: str, message: str) -> None:
    state = _pair(3, "self_attn.k_proj", 1024, 5120)
    state[key] = torch.zeros(RANK, 8)
    with pytest.raises(convert_lora.LoraConversionError, match=message):
        convert_lora.parse_adapter_state(state)


def test_unknown_layer_module_paths_are_rejected(tmp_path: Path) -> None:
    config = convert_lora.load_adapter_config(_write_config(tmp_path, target_modules="all-linear"))
    entries = convert_lora.parse_adapter_state(_pair(0, "self_attn.in_proj_qkv", 10240, 5120))
    with pytest.raises(convert_lora.LoraConversionError,
                       match="text inventory names it 'linear_attn.in_proj_qkv'"):
        convert_lora.resolve_sites(entries, config)


def test_a_list_that_does_not_name_a_stored_pair_is_rejected(tmp_path: Path) -> None:
    config = convert_lora.load_adapter_config(_write_config(tmp_path, target_modules=["q_proj"]))
    state = {}
    for layer in inventory.GDN_LAYERS:
        state |= _pair(layer, "linear_attn.in_proj_z", 6144, 5120)
    entries = convert_lora.parse_adapter_state(state)
    with pytest.raises(convert_lora.LoraConversionError, match="does not name"):
        convert_lora.resolve_sites(entries, config)


@pytest.mark.parametrize(("trained", "stored"), [(1, 8), (3, 8), (12, 16), (16, 16), (40, 64)])
def test_sub_registered_ranks_are_zero_padded_exactly(
    tmp_path: Path, trained: int, stored: int
) -> None:
    """Padding adds zero rows to A and zero columns to B, so B @ A is the trained delta."""

    site_keys = frozenset({"gdn/query_key_value", "attention/query", "attention/gate"})
    source = tmp_path / f"rank{trained}"
    synthetic.write_adapter(
        out_dir=source, kind="random", rank=trained, alpha=ALPHA, variant="a",
        seed=trained, site_keys=site_keys, sigma=0.05, use_rslora=False,
    )
    out = tmp_path / f"rank{trained}.lora.ninfer"
    report = convert_lora.convert(source, out)
    assert (report["adapter"]["rank"], report["adapter"]["trained_rank"]) == (stored, trained)
    assert report["adapter"]["folded_scale"] == ALPHA / trained
    # Per unit rank: 48 GDN layers x (5120 + 10240), and 16 attention layers x one shared 5120-wide
    # lora_A plus the two 6144-row lora_B selections.
    per_rank = 48 * (5120 + 10240) + 16 * (5120 + 2 * 6144)
    assert report["adapter"]["stored_parameters"] == per_rank * stored
    assert report["adapter"]["effective_parameters"] == per_rank * trained
    artifact = Artifact.open(out)

    from safetensors.torch import load_file

    peft = load_file(str(source / "adapter_model.safetensors"))
    for key in ("gdn/query_key_value", "attention/query"):
        site = inventory.SITE_BY_KEY[key]
        layer = site.layers()[1]
        a = _decoded(artifact, inventory.a_object_name(layer, site))
        b = _decoded(artifact, inventory.b_object_name(layer, site))
        assert a.shape == (stored, site.in_features)
        assert b.shape == (site.out_features, stored)
        assert torch.count_nonzero(a[trained:]) == 0
        assert torch.count_nonzero(b[:, trained:]) == 0

        stem = f"base_model.model.model.language_model.layers.{layer}.{site.hf_module}"
        # The registered fold: the FP32 scale product, rounded to BF16 once.
        source_b = peft[f"{stem}.lora_B.weight"].to(torch.float32) * (ALPHA / trained)
        if site.is_row_selection:
            source_b = source_b.reshape(site.hf_heads, site.hf_head_rows, trained)[
                :, site.hf_row_begin:site.hf_row_end, :
            ].reshape(site.out_features, trained)
        # The padding contributes exactly nothing, so the stored product equals the product of the
        # trained BF16 factors (every partial sum here is exact in FP64).
        trained_a = peft[f"{stem}.lora_A.weight"].to(torch.bfloat16).to(torch.float64)
        trained_b = source_b.to(torch.bfloat16).to(torch.float64)
        assert torch.equal(a[:trained].to(torch.float64), trained_a)
        assert torch.equal(b[:, :trained].to(torch.float64), trained_b)
        assert torch.equal(
            b.to(torch.float64) @ a.to(torch.float64), trained_b @ trained_a
        )


def test_partial_layer_coverage_is_rejected(tmp_path: Path) -> None:
    site_keys = frozenset({"mlp/down"})
    source = tmp_path / "partial"
    synthetic.write_adapter(
        out_dir=source, kind="canary", rank=RANK, alpha=ALPHA, variant="a",
        seed=1, site_keys=site_keys, sigma=0.02, use_rslora=False,
    )
    from safetensors.torch import load_file, save_file

    weights = source / "adapter_model.safetensors"
    state = load_file(str(weights))
    dropped = [key for key in state if ".layers.7." in key]
    assert dropped
    for key in dropped:
        del state[key]
    save_file(state, str(weights))

    with pytest.raises(convert_lora.LoraConversionError, match="covers 63 layers"):
        convert_lora.convert(source, tmp_path / "partial.lora.ninfer")


@pytest.mark.parametrize(
    ("side", "value", "message"),
    [
        ("lora_B", float("nan"), "lora_B holds a non-finite value"),
        ("lora_A", float("inf"), "lora_A holds a non-finite value"),
        # Finite in FP32, but the BF16 cast overflows it.
        ("lora_B", 3.0e38, "lora_B holds a non-finite value"),
    ],
)
def test_non_finite_factors_are_rejected(
    tmp_path: Path, side: str, value: float, message: str
) -> None:
    """A non-finite factor would leak into base-only columns of a mixed-adapter batch."""

    site_keys = frozenset({"mlp/gate", "mlp/up"})
    source = tmp_path / "nonfinite"
    synthetic.write_adapter(
        out_dir=source, kind="canary", rank=RANK, alpha=ALPHA, variant="a",
        seed=1, site_keys=site_keys, sigma=0.02, use_rslora=False,
    )
    from safetensors.torch import load_file, save_file

    weights = source / "adapter_model.safetensors"
    state = load_file(str(weights))
    key = next(
        key for key in state if ".layers.5.mlp.up_proj." in key and f".{side}." in key
    )
    poisoned = state[key].to(torch.float32).clone()
    poisoned[0, 0] = value
    state[key] = poisoned
    save_file(state, str(weights))

    with pytest.raises(convert_lora.LoraConversionError, match=f"site mlp/up: {message}"):
        convert_lora.convert(source, tmp_path / "nonfinite.lora.ninfer")


def test_unmatched_adapter_tensors_are_rejected() -> None:
    state = {"base_model.model.model.norm.lora_A.weight": torch.zeros(RANK, 8)}
    with pytest.raises(convert_lora.LoraConversionError, match="name neither a decoder layer"):
        convert_lora.parse_adapter_state(state)


def test_missing_pair_side_is_rejected() -> None:
    stem = "base_model.model.model.layers.3.self_attn.k_proj"
    state = {f"{stem}.lora_A.weight": torch.zeros(RANK, 5120)}
    with pytest.raises(convert_lora.LoraConversionError, match="missing lora_B"):
        convert_lora.parse_adapter_state(state)


def test_a_consistent_peft_adapter_name_is_accepted() -> None:
    stem = "base_model.model.model.layers.3.self_attn.k_proj"
    state = {
        f"{stem}.lora_A.red.weight": torch.zeros(RANK, 5120),
        f"{stem}.lora_B.red.weight": torch.zeros(1024, RANK),
        f"{_HEAD_STEM}.lora_A.red.weight": torch.zeros(RANK, 5120),
        f"{_HEAD_STEM}.lora_B.red.weight": torch.zeros(248320, RANK),
        f"{_TABLE_STEM}.lora_embedding_A.red": torch.zeros(RANK, 248320),
        f"{_TABLE_STEM}.lora_embedding_B.red": torch.zeros(5120, RANK),
    }
    entries = convert_lora.parse_adapter_state(state)
    assert set(entries) == {(3, "self_attn.k_proj"), (None, "lm_head"), (None, "embed_tokens")}


@pytest.mark.parametrize(
    ("a_key", "b_key"),
    [
        ("{layer}.lora_A.red.weight", "{layer}.lora_B.blue.weight"),
        ("{layer}.lora_A.weight", "{layer}.lora_B.blue.weight"),
        ("{head}.lora_A.red.weight", "{head}.lora_B.blue.weight"),
        ("{table}.lora_embedding_A.red", "{table}.lora_embedding_B"),
    ],
)
def test_mixed_peft_adapter_names_are_rejected(a_key: str, b_key: str) -> None:
    stems = {
        "layer": "base_model.model.model.layers.3.self_attn.k_proj",
        "head": _HEAD_STEM,
        "table": _TABLE_STEM,
    }
    state = {
        a_key.format(**stems): torch.zeros(RANK, 8),
        b_key.format(**stems): torch.zeros(8, RANK),
    }
    with pytest.raises(convert_lora.LoraConversionError, match="mixes PEFT adapter names"):
        convert_lora.parse_adapter_state(state)


def test_a_side_stored_twice_is_rejected() -> None:
    # Two spellings of one module path: with and without PEFT's wrapper prefix.
    state = {
        "base_model.model.model.layers.3.self_attn.k_proj.lora_A.weight": torch.zeros(RANK, 5120),
        "model.layers.3.self_attn.k_proj.lora_A.weight": torch.zeros(RANK, 5120),
        "model.layers.3.self_attn.k_proj.lora_B.weight": torch.zeros(1024, RANK),
    }
    with pytest.raises(convert_lora.LoraConversionError,
                       match="layer 3 module self_attn.k_proj stores its A factor twice"):
        convert_lora.parse_adapter_state(state)


def test_text_only_key_prefix_is_accepted() -> None:
    """`text_only=True` collapses the VLM wrapper; both module paths must parse."""

    layer = inventory.FULL_ATTENTION_LAYERS[0]
    for stem in (
        f"base_model.model.model.language_model.layers.{layer}.self_attn.k_proj",
        f"base_model.model.model.layers.{layer}.self_attn.k_proj",
    ):
        state = {
            f"{stem}.lora_A.weight": torch.zeros(RANK, 5120),
            f"{stem}.lora_B.weight": torch.zeros(1024, RANK),
        }
        entries = convert_lora.parse_adapter_state(state)
        assert list(entries) == [(layer, "self_attn.k_proj")]


@pytest.mark.parametrize(
    "site_keys", [{"attention/query", "attention/gate"}, {"attention/gate"}]
)
def test_canary_rank_below_its_rank_slots_is_rejected(tmp_path: Path, site_keys: set[str]) -> None:
    """The gate canary takes rank slot 1 of the lora_A it shares with the query."""

    with pytest.raises(ValueError, match="needs rank 2 or more"):
        synthetic.write_adapter(
            out_dir=tmp_path / "canary", kind="canary", rank=1, alpha=ALPHA, variant="a",
            seed=1, site_keys=frozenset(site_keys), sigma=0.02, use_rslora=False,
        )
