"""Checkpoint tensors of the Inkling 2 Mini text decoder, resident on one device.

Every tensor keeps its stored dtype: BF16 projections, FP32 pseudo-queries
and router bias, and the packed expert codes with their block scales. Weights
are widened to the compute dtype only at the point of use, and an expert is
decoded only when a token routes to it, so the full model fits in 24 GB and
no FP32 copy of the experts ever exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from . import quant
from .config import CFG, DEFAULT_CHECKPOINT, check_checkpoint_config

PREFIX = "model.llm."


class Weights:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cuda"):
        check_checkpoint_config(checkpoint)
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        shards: dict[str, list[str]] = {}
        for name, shard in index["weight_map"].items():
            if name.startswith(PREFIX):
                shards.setdefault(shard, []).append(name)
        self.device = torch.device(device)
        self.t: dict[str, torch.Tensor] = {}
        for shard, names in shards.items():
            with safe_open(str(checkpoint / shard), framework="pt", device=str(self.device)) as f:
                for name in names:
                    self.t[name[len(PREFIX) :]] = f.get_tensor(name)
        formats = {
            i: ("mxfp8" if self.t[f"layers.{i}.mlp.experts.w13_weight"].dtype == torch.float8_e4m3fn else "nvfp4")
            for i in range(CFG.layers)
        }
        mxfp8 = tuple(i for i, f in formats.items() if f == "mxfp8")
        if mxfp8 != CFG.mxfp8_layers:
            raise ValueError(f"MXFP8 expert layers are {mxfp8}, expected {CFG.mxfp8_layers}")
        self.expert_format = formats

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.t[name]

    def layer(self, i: int, name: str) -> torch.Tensor:
        return self.t[f"layers.{i}.{name}"]

    def expert(self, layer: int, projection: str, expert: int, dtype: torch.dtype) -> torch.Tensor:
        """Exactly decoded weights `[N, K]` of one expert projection (`w13` or `w2`).

        NVFP4: `e2m1 * e4m3_block_scale * (weight_amax[e] / outer_scale_denominator)`.
        MXFP8: `e4m3 * 2**(ue8m0 - 127)`, each row with its own 1x32 scales as stored.
        """
        base = f"layers.{layer}.mlp.experts.{projection}_weight"
        codes, scales = self.t[base][expert], self.t[f"{base}_scale"][expert]
        if self.expert_format[layer] == "mxfp8":
            return quant.mxfp8_weight_values(codes, scales).to(dtype)
        block = quant.nvfp4_weight_block_values(codes, scales).to(dtype)
        return block * self.expert_global_scale(layer, projection, expert)

    def expert_global_scale(self, layer: int, projection: str, expert: int) -> float:
        base = f"layers.{layer}.mlp.experts.{projection}_weight"
        amax = float(self.t[f"{base}_amax"][expert])
        return amax / float(self.t[f"{base}_outer_scale_denominator"][0])
