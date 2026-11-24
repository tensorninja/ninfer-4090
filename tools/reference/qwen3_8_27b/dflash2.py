"""Independent FP32 oracle for the Qwen3.8-27B DFlash 2 drafter.

Written from the published z-lab DFlash 2 mathematics (``DFlash2DraftModel`` in
https://github.com/z-lab/dflash, drafter revision pinned in ``DRAFTER_REVISION``), not from the
NInfer runtime. Every value is evaluated in FP32 from the source BF16 tensors.

Inputs are the target's captured post-layer residuals for the committed context, the context
positions, and the anchor token. The output is the ordered greedy proposal of ``block - 1``
tokens, plus the intermediate values a production comparison needs.

Usage (features are a ``torch.save`` dict ``{"features": [T, 25600], "positions": [T],
"anchor": int}``)::

    python -m tools.reference.qwen3_8_27b.dflash2 \
      --drafter /path/to/Qwen3.8-27B-DFlash2 --target /path/to/Qwen3.8-27B \
      --features captured.pt --block 8
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch

DRAFTER_REPOSITORY = "z-lab/Qwen3.8-27B-DFlash2"
DRAFTER_REVISION = "50307d4c4cde6860d4eee73e2547cd786fe8e8a4"

HIDDEN = 5120
INTERMEDIATE = 17408
LAYERS = 5
QUERY_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
WINDOW = 2048
ROPE_THETA = 1.0e7
EPSILON = 1.0e-6
BLOCK = 8
MASK_TOKEN = 248070
CONV_TAPS = 2
CONV_GROUP = 16
CONV_GROUPS = HIDDEN // CONV_GROUP
SELECTOR_TOP_K = 16
SELECTOR_RANK = 256
TARGET_LAYERS = (5, 19, 33, 47, 61)
FEATURE_ROWS = len(TARGET_LAYERS) * HIDDEN
TOKEN_DOMAIN = 248077


@dataclass
class DFlash2Weights:
    fc: torch.Tensor
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    layers: list[dict[str, torch.Tensor]]
    hidden_projection: torch.Tensor
    predecessor_codebook: torch.Tensor
    successor_codebook: torch.Tensor
    embedding: torch.Tensor
    output_head: torch.Tensor


def load_weights(drafter: str | Path, target: str | Path, device: str = "cpu") -> DFlash2Weights:
    from safetensors import safe_open

    def f32(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=device, dtype=torch.float32)

    with safe_open(str(Path(drafter) / "model.safetensors"), "pt") as source:
        layers = []
        for layer in range(LAYERS):
            prefix = f"layers.{layer}."
            layers.append(
                {
                    name: f32(source.get_tensor(prefix + key))
                    for name, key in (
                        ("input_norm", "input_layernorm.weight"),
                        ("q", "self_attn.q_proj.weight"),
                        ("k", "self_attn.k_proj.weight"),
                        ("v", "self_attn.v_proj.weight"),
                        ("o", "self_attn.o_proj.weight"),
                        ("q_norm", "self_attn.q_norm.weight"),
                        ("k_norm", "self_attn.k_norm.weight"),
                        ("post_norm", "post_attention_layernorm.weight"),
                        ("gate", "mlp.gate_proj.weight"),
                        ("up", "mlp.up_proj.weight"),
                        ("down", "mlp.down_proj.weight"),
                        ("attention_base", "attention_conv.base_kernel"),
                        ("attention_projection", "attention_conv.kernel_projection.weight"),
                        ("mlp_base", "mlp_conv.base_kernel"),
                        ("mlp_projection", "mlp_conv.kernel_projection.weight"),
                    )
                }
            )
        fc = f32(source.get_tensor("fc.weight"))
        hidden_norm = f32(source.get_tensor("hidden_norm.weight"))
        norm = f32(source.get_tensor("norm.weight"))
        hidden_projection = f32(source.get_tensor("candidate_selector.hidden_projection.weight"))
        predecessor = f32(source.get_tensor("candidate_selector.predecessor_codebook"))
        successor = f32(source.get_tensor("candidate_selector.successor_codebook"))

    embedding, output_head = _target_vocabulary(Path(target), device)
    return DFlash2Weights(
        fc=fc,
        hidden_norm=hidden_norm,
        norm=norm,
        layers=layers,
        hidden_projection=hidden_projection,
        predecessor_codebook=predecessor,
        successor_codebook=successor,
        embedding=embedding,
        output_head=output_head,
    )


def _target_vocabulary(target: Path, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
    wanted = {
        "embedding": "model.language_model.embed_tokens.weight",
        "output_head": "lm_head.weight",
    }
    out: dict[str, torch.Tensor] = {}
    for role, name in wanted.items():
        with safe_open(str(target / index[name]), "pt") as source:
            out[role] = source.get_tensor(name).to(device=device, dtype=torch.float32)
    return out["embedding"], out["output_head"]


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiplicative Qwen3 RMSNorm over the last dimension."""

    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPSILON) * weight


def rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Split-half one-dimensional RoPE over every head dimension. x: [T, heads, 128]."""

    half = HEAD_DIM // 2
    inv = 1.0 / (ROPE_THETA ** (torch.arange(half, dtype=torch.float64, device=x.device) * 2 / HEAD_DIM))
    angle = positions.to(torch.float64)[:, None] * inv[None, :]
    cos = torch.cos(angle).to(torch.float32)[:, None, :]
    sin = torch.sin(angle).to(torch.float32)[:, None, :]
    first, second = x[..., :half], x[..., half:]
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def block_convolution(
    hidden: torch.Tensor, dynamic: torch.Tensor, base: torch.Tensor
) -> torch.Tensor:
    """Block-local two-tap causal convolution with grouped dynamic coefficients.

    hidden [T, H]; dynamic [T, taps, groups] (coefficients of row t); base [taps, H].
    out[t, c] = sum_o (base[o, c] + dynamic[t, o, c // 16]) * hidden[t - o, c], with rows before
    the block start treated as zero.
    """

    rows = hidden.shape[0]
    out = torch.zeros_like(hidden)
    for offset in range(CONV_TAPS):
        if offset >= rows:
            break
        coefficient = base[offset][None, :] + dynamic[:, offset, :].repeat_interleave(CONV_GROUP, dim=1)
        shifted = torch.zeros_like(hidden)
        shifted[offset:] = hidden[: rows - offset]
        out = out + coefficient * shifted
    return out


def context_kv(
    weights: DFlash2Weights, features: torch.Tensor, positions: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per-layer context K/V: [T, 8, 128] each, keys normalized and rotated."""

    context = rmsnorm(features @ weights.fc.T, weights.hidden_norm)
    out = []
    for layer in weights.layers:
        key = (context @ layer["k"].T).view(-1, KV_HEADS, HEAD_DIM)
        key = rope(rmsnorm(key, layer["k_norm"]), positions)
        value = (context @ layer["v"].T).view(-1, KV_HEADS, HEAD_DIM)
        out.append((key, value))
    return out


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
) -> torch.Tensor:
    """Non-causal symmetric sliding-window GQA: admit |p_j - p_i| < WINDOW."""

    group = QUERY_HEADS // KV_HEADS
    key = key.repeat_interleave(group, dim=1)
    value = value.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query, key) / (HEAD_DIM**0.5)
    distance = (key_positions[None, :] - query_positions[:, None]).abs()
    scores = scores.masked_fill((distance >= WINDOW)[None], float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, value)


@dataclass
class Proposal:
    drafts: list[int]
    hidden: torch.Tensor
    logits: torch.Tensor
    candidates: torch.Tensor
    scores: torch.Tensor


def propose(
    weights: DFlash2Weights,
    features: torch.Tensor,
    context_positions: torch.Tensor,
    anchor: int,
    block: int = BLOCK,
) -> Proposal:
    """One drafter forward over [anchor, MASK * (block - 1)] at the positions after the context."""

    if not 2 <= block <= BLOCK:
        raise ValueError("block must be in [2, 8]")
    if features.shape[0] != context_positions.shape[0]:
        raise ValueError("features and positions differ in length")
    start = int(context_positions[-1]) + 1 if context_positions.numel() else 0
    device = weights.fc.device
    features = features.to(device=device, dtype=torch.float32)
    context_positions = context_positions.to(device=device)
    query_positions = torch.arange(start, start + block, device=device)
    ids = torch.tensor([anchor] + [MASK_TOKEN] * (block - 1), device=device)
    hidden = weights.embedding[ids]
    contexts = context_kv(weights, features, context_positions)
    key_positions = torch.cat((context_positions, query_positions))

    for layer, (context_key, context_value) in zip(weights.layers, contexts):
        normalized = rmsnorm(hidden, layer["input_norm"])
        dynamic = (normalized @ layer["attention_projection"].T).view(
            block, 2, CONV_TAPS, CONV_GROUPS
        )
        convolved = block_convolution(normalized, dynamic[:, 0], layer["attention_base"][0])
        query = (convolved @ layer["q"].T).view(block, QUERY_HEADS, HEAD_DIM)
        query = rope(rmsnorm(query, layer["q_norm"]), query_positions)
        key = (convolved @ layer["k"].T).view(block, KV_HEADS, HEAD_DIM)
        key = rope(rmsnorm(key, layer["k_norm"]), query_positions)
        value = (convolved @ layer["v"].T).view(block, KV_HEADS, HEAD_DIM)
        attended = attention(
            query,
            torch.cat((context_key, key)),
            torch.cat((context_value, value)),
            query_positions,
            key_positions,
        ).reshape(block, QUERY_HEADS * HEAD_DIM)
        projected = attended @ layer["o"].T
        hidden = hidden + block_convolution(projected, dynamic[:, 1], layer["attention_base"][1])

        normalized = rmsnorm(hidden, layer["post_norm"])
        dynamic = (normalized @ layer["mlp_projection"].T).view(block, 2, CONV_TAPS, CONV_GROUPS)
        convolved = block_convolution(normalized, dynamic[:, 0], layer["mlp_base"][0])
        mlp = (torch.nn.functional.silu(convolved @ layer["gate"].T) * (convolved @ layer["up"].T)) @ layer[
            "down"
        ].T
        hidden = hidden + block_convolution(mlp, dynamic[:, 1], layer["mlp_base"][1])

    proposal_hidden = rmsnorm(hidden, weights.norm)[1:]
    logits = proposal_hidden @ weights.output_head.T
    drafts, candidates, scores = select(weights, proposal_hidden, logits, anchor)
    return Proposal(drafts, proposal_hidden, logits, candidates, scores)


def select(
    weights: DFlash2Weights, hidden: torch.Tensor, logits: torch.Tensor, anchor: int
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    """Greedy sequential candidate selector over the per-position top-16 head candidates.

    score_j(k) = logit_j(c_jk) + sum_r P[prev_j, r] * (W_h h_j)[r] * S[c_jk, r], where prev_0 is the
    anchor and prev_(j+1) is the chosen candidate at position j.
    """

    unary, candidates = torch.topk(logits[:, :TOKEN_DOMAIN], SELECTOR_TOP_K, dim=-1)
    projected = hidden @ weights.hidden_projection.T
    previous = anchor
    path: list[int] = []
    all_scores = []
    for position in range(hidden.shape[0]):
        pair = weights.predecessor_codebook[previous] * projected[position]
        scores = unary[position] + weights.successor_codebook[candidates[position]] @ pair
        all_scores.append(scores)
        previous = int(candidates[position, int(torch.argmax(scores))])
        path.append(previous)
    return path, candidates, torch.stack(all_scores)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drafter", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    captured = torch.load(args.features)
    weights = load_weights(args.drafter, args.target, args.device)
    proposal = propose(
        weights, captured["features"], captured["positions"], int(captured["anchor"]), args.block
    )
    print(json.dumps({"drafts": proposal.drafts}))


if __name__ == "__main__":
    main()
