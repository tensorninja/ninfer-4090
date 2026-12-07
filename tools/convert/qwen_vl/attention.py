"""Source transform for Qwen gated attention shared by Qwen3.8 and Qwen4 targets."""

from __future__ import annotations

from tools.convert.common.recipe import Expression, Reshape, Slice, source


def attention_qproj_part(
    source_name: str,
    gate: bool,
    *,
    num_heads: int,
    hidden_size: int,
) -> Expression:
    """Extract query or output-gate rows from a head-interleaved 256-wide Q projection.

    The source stores each head as ``[query_256, gate_256]`` rows.
    """

    source_tensor = source(source_name, (num_heads * 512, hidden_size))
    per_head = Reshape(source_tensor, (num_heads, 512, hidden_size))
    begin = 256 if gate else 0
    return Reshape(
        Slice(per_head, 1, begin, begin + 256),
        (num_heads * 256, hidden_size),
    )


__all__ = ["attention_qproj_part"]
