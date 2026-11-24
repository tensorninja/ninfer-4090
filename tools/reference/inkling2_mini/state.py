"""Explicit per-visit decoder state of one Inkling 2 Mini sequence.

Each of the 48 layer visits owns, independently of every other visit
(including the other passes of the same core layer):

* its keys and values (BF16, after the K/V short convolutions, the K clip
  and the V norm): the whole history for the 8 global visits, the last
  `window - 1` positions for the 40 sliding visits;
* four static short-convolution histories: the last `sconv - 1` inputs of
  the K projection, the V projection, the attention output (`attn_sconv`)
  and the MoE output (`mlp_sconv`), BF16, zero before position 0.

Dynamic K/V taps of global layers depend only on the current token, so they
carry no state. Nothing else persists between calls: block states, messages
and the prelude snapshot are recomputed per token from these.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import CFG

CONV_STREAMS = ("k", "v", "attn", "mlp")


@dataclass
class VisitState:
    sliding: bool
    k: torch.Tensor  # [S, kv_heads, head_dim] bf16
    v: torch.Tensor
    conv: dict[str, torch.Tensor] = field(default_factory=dict)  # [sconv - 1, C] bf16, oldest first

    def clone(self) -> "VisitState":
        return VisitState(self.sliding, self.k.clone(), self.v.clone(), {n: c.clone() for n, c in self.conv.items()})


class SequenceState:
    def __init__(self, device: torch.device):
        self.device = device
        self.position = 0
        self.visits: list[VisitState] = []
        kv_width = CFG.kv_heads * CFG.head_dim
        widths = {"k": kv_width, "v": kv_width, "attn": CFG.hidden, "mlp": CFG.hidden}
        for layer, _ in CFG.visits:
            empty = torch.zeros(0, CFG.kv_heads, CFG.head_dim, dtype=torch.bfloat16, device=device)
            conv = {n: torch.zeros(CFG.sconv - 1, w, dtype=torch.bfloat16, device=device) for n, w in widths.items()}
            self.visits.append(VisitState(not CFG.is_global(layer), empty, empty.clone(), conv))

    def snapshot(self) -> "SequenceState":
        copy = SequenceState.__new__(SequenceState)
        copy.device = self.device
        copy.position = self.position
        copy.visits = [v.clone() for v in self.visits]
        return copy

    def restore(self, snapshot: "SequenceState") -> None:
        self.position = snapshot.position
        self.visits = [v.clone() for v in snapshot.visits]
