import torch

from tools.convert.qwen4_35b_a3b import convert, inventory, recipe


class TensorReader:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors

    def get(self, name: str) -> torch.Tensor:
        return self.tensors[name]


def test_qsa_recipe_deinterleaves_query_gate_and_appends_index_rows() -> None:
    prefix = "model.language_model.layers.3.self_attn."
    rows = lambda n, base: (torch.arange(n, dtype=torch.int32) + base).view(-1, 1).expand(-1, 2048)
    fused = recipe.materialize_recipe(
        recipe.DEVICE_RECIPES_BY_NAME["text/layers/3/attention/query_key_gate_value_index"],
        TensorReader(
            {
                prefix + "q_proj.weight": rows(8192, 0),
                prefix + "k_proj.weight": rows(512, 10_000),
                prefix + "v_proj.weight": rows(512, 20_000),
                prefix + "indexer.index_qk_proj.weight": rows(640, 30_000),
            }
        ),
    )

    query = torch.cat([torch.arange(h * 512, h * 512 + 256) for h in range(16)])
    gate = torch.cat([torch.arange(h * 512 + 256, h * 512 + 512) for h in range(16)])
    assert fused.shape == (9856, 2048)
    assert torch.equal(fused[:4096, 0], query.int())
    assert torch.equal(fused[4096:4608, 0], torch.arange(512, dtype=torch.int32) + 10_000)
    assert torch.equal(fused[4608:8704, 0], gate.int())
    assert torch.equal(fused[8704:9216, 0], torch.arange(512, dtype=torch.int32) + 20_000)
    assert torch.equal(fused[9216:, 0], torch.arange(640, dtype=torch.int32) + 30_000)


def test_ple_hash_constants_match_the_table_geometry() -> None:
    buffers = recipe.expected_ple_buffers()
    sizes = buffers[recipe.PLE_BUFFER_NAMES[1]]
    offsets = buffers[recipe.PLE_BUFFER_NAMES[2]]
    assert sizes[:3] == [10000019, 10000079, 10000103] and sizes[-1] == 10000339
    assert offsets[15] == 150002747
    assert sum(sizes) == 160003086
    assert -(-sum(sizes) // 512) * 512 == inventory.PLE_TABLE_ROWS


def test_inventory_byte_totals_and_table_last() -> None:
    convert.preflight_inventory()
    for ple_format in inventory.PLE_TABLE_FORMATS:
        specs = inventory.object_specs(ple_format)
        assert specs[-1].name == inventory.PLE_TABLE_OBJECT
        assert specs[:-1] == inventory.object_specs(inventory.DEFAULT_PLE_FORMAT)[:-1]
