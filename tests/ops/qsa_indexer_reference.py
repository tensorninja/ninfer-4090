"""Run pinned PyTorch function bodies on the same post-projection input as the C++ Op.

Usage: python qsa_indexer_reference.py <ninfer_qsa_indexer_test> <ref-src>
Set TMPDIR to the scratch volume. Requires CUDA torch, but not a transformers installation.
"""

import ast
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


def reference(src):
    # The snapshot is a set of source files, not necessarily an importable package.
    # Strip only HF decorators (default fixed rope, no kernel override or deprecated kwargs).
    env = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "is_flash_attention_requested": lambda _: False,
    }
    for file, names in [
        (
            "modeling_qwen4_moe.py",
            (
                "Qwen4MoeTextRMSNorm",
                "Qwen4MoeTextRotaryEmbedding",
                "select_topk_indices",
                "prepare_compression_groups",
                "select_compression_indices",
                "rotate_half",
                "apply_rotary_pos_emb",
                "Qwen4MoeTextQSAIndexer",
            ),
        ),
        (
            "masking_utils.py",
            (
                "create_compression_mask",
                "build_selection_mask",
                "build_attention_mask_from_topk",
            ),
        ),
    ]:
        nodes = [
            n
            for n in ast.parse((src / file).read_text()).body
            if getattr(n, "name", None) in names
        ]
        assert len(nodes) == len(names)
        for node in nodes:
            for n in ast.walk(node):
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)):
                    n.decorator_list = [
                        d
                        for d in n.decorator_list
                        if isinstance(d, ast.Name) and d.id == "staticmethod"
                    ]
        code = "from __future__ import annotations\n" + ast.unparse(
            ast.Module(body=nodes, type_ignores=[])
        )
        exec(compile(code, str(src / file), "exec"), env)  # noqa: S102 -- explicitly supplied trusted reference
    return env


@torch.no_grad()
def run(exe, src, tmp):
    torch.manual_seed(1973)
    torch.set_float32_matmul_precision("highest")
    env = reference(src)
    cfg = SimpleNamespace(
        **json.loads((src / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "sdpa"
    n = 4099  # includes the dense/sparse boundary, zero-score cutoff ties and a full tail
    index = env["Qwen4MoeTextQSAIndexer"](cfg, 3).cuda()
    assert tuple(index.index_qk_proj.weight.shape) == (640, 2048)
    index.index_qk_proj = (
        nn.Identity()
    )  # this Op starts after the family's ordinary linear
    x = torch.randn((1, n, 640), device="cuda", dtype=torch.bfloat16)
    for norm in (index.q_layernorm, index.k_layernorm):
        norm.weight.normal_(0, 0.15)
    pos = (
        torch.arange(n, device="cuda")[None, None, :]
        + torch.tensor([5, 43, 61], device="cuda")[:, None, None]
    )
    rotary = env["Qwen4MoeTextRotaryEmbedding"](cfg).cuda()
    cs = rotary(x, pos)
    mask = env["create_compression_mask"](cfg, x, None)
    # Observe the actual intermediate q/k and scores, without altering the forward results.
    rotations = []
    rotate, choose = env["apply_rotary_pos_emb"], env["select_compression_indices"]

    def observe_rotation(*args, **kwargs):
        result = rotate(*args, **kwargs)
        rotations.append(result)
        return result

    recorded = []

    def observe_scores(s, *args, **kwargs):
        recorded.append(s)
        return choose(s, *args, **kwargs)

    env.update(
        apply_rotary_pos_emb=observe_rotation, select_compression_indices=observe_scores
    )
    token_ids = index(x, cs, mask)
    scores = recorded.pop()[0, :, : n // 4]
    for name, value in [
        ("projection", x),
        ("positions", pos.int()),
        ("qw", index.q_layernorm.weight),
        ("kw", index.k_layernorm.weight),
    ]:
        value.contiguous().view(torch.uint8).cpu().numpy().tofile(tmp / name)
    subprocess.run([exe, str(tmp), str(n)], check=True)

    def read(name, dtype):
        path = tmp / name
        return torch.from_file(
            str(path), dtype=dtype, size=path.stat().st_size // dtype.itemsize
        ).cuda()

    q = read("queries", torch.bfloat16).reshape(n, 4, 128)
    k = read("keys", torch.bfloat16).reshape(-1, 128)[: n // 4]
    for name, actual, expect in [
        ("q", q, rotations[0].reshape_as(q)),
        ("k", k, rotations[1].reshape(-1, 128)[: n // 4]),
    ]:
        e = actual.float() - expect.float()
        rms = e.norm() / expect.float().norm()
        print(f"{name}: rel_l2={float(rms):.6g} max_abs={float(e.abs().max()):.6g}")
        assert rms < 0.004 and e.abs().max() < 0.06
    tail = read("tail", torch.bfloat16)
    assert torch.equal(tail[:384], x[0, -3:, 512:].flatten())
    assert torch.equal(tail[384:], torch.cat([v[0, -3, :32] for v in cs]))
    ids = read("ids", torch.int32).reshape(n, 512)
    visible = (torch.arange(n, device="cuda") + 1) // 4
    invalid = torch.arange(n // 4, device="cuda") >= visible[:, None]
    # Scores from exactly the CUDA Op's represented q/k, but PyTorch's FP32 association.
    same = ((q.float() @ k.float().T).relu().sum(1) / math.sqrt(128)).masked_fill(
        invalid, -torch.inf
    )
    scores = scores.masked_fill(invalid, -torch.inf)

    def stable_set(s):
        rank = env["select_topk_indices"](s, 512, deterministic=True)
        return (
            rank.masked_fill(rank < 0, n)
            .sort()
            .values.masked_fill(
                torch.arange(512, device="cuda") >= visible[:, None], -1
            )
        )

    stable = stable_set(same)
    same_diff = (stable != ids).any(-1)
    dense = visible <= 512
    assert not same_diff[dense].any()
    # Where association changes a cutoff, the rank loss must be within score tolerance.
    if same_diff.any():
        loss = same.gather(1, stable.clamp_min(0))[same_diff].amin(-1) - same.gather(
            1, ids.clamp_min(0).long()
        )[same_diff].amin(-1)
        assert loss.max() < 2e-5
    # Compare physical attended positions, not upstream topk order. Chunk this mask
    # construction to keep peak memory independent of a full quadratic boolean mask.
    orig_diff = []
    for j in range(0, n, 128):
        sl = slice(j, j + 128)
        actual = (
            (ids[sl, :, None] * 4 + torch.arange(4, device="cuda"))
            .clamp_min(-1)
            .flatten(1)
        )
        tail_ids = visible[sl, None] * 4 + torch.arange(3, device="cuda")
        actual = torch.cat(
            (
                actual,
                tail_ids.masked_fill(
                    tail_ids > torch.arange(n, device="cuda")[sl, None], -1
                ),
            ),
            dim=-1,
        )
        mask_fn = env["build_attention_mask_from_topk"]
        a = mask_fn(cfg, actual[None], q, n)
        r = mask_fn(cfg, token_ids[:, sl], q, n)
        orig_diff.append((a != r).any(-1).flatten())
    orig_diff = torch.cat(orig_diff)
    assert not orig_diff[dense].any()
    # End-to-end cutoff loss cannot exceed two score perturbations (one for
    # the excluded group and one for the admitted one), plus FP32 association.
    row_err = (scores - same).masked_fill(invalid, 0).abs().amax(-1)
    ref_set = stable_set(scores)
    sparse = ~dense
    ref_floor = scores[sparse].gather(1, ref_set[sparse]).amin(-1)
    ours_floor = scores[sparse].gather(1, ids[sparse].long()).amin(-1)
    assert torch.all(ref_floor - ours_floor <= 2 * row_err[sparse] + 2e-5)
    print(
        f"module mask differs {orig_diff.sum().item()}/{n}; among sparse queries {orig_diff[~dense].sum().item()}/{(~dense).sum().item()}; "
        f"module stable-set mismatches {(ref_set != ids).any(-1).sum().item()}; "
        f"same-input stable mismatches {same_diff.sum().item()}"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        run(sys.argv[1], Path(sys.argv[2]), Path(d))
