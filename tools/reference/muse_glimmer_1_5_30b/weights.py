"""Muse Glimmer 1.5 text weights read straight from Meta's packed INT4 safetensors.

Every fractional_q4 matrix is decoded on the device to its exact trained BF16 values and
widened to FP32 only at the point of use; a decoder layer is ~1.9 GB in FP32, so the
oracle decodes one layer at a time. With `resident=True` the packed codes (13.4 GB) stay
on the device between calls (token-by-token generation); otherwise each call reads them
from the (page-cached) shards.

Norm weights are BF16 as stored. The four centered norms of a layer apply `1 + w`; the
`norm_weight` convention decides whether that sum is rounded to BF16 (`"bf16"`, the
values Meta ships in its own GGUF) or kept in FP32 (`"fp32"`, Transformers
`MuseGlimmerTextCenteredRMSNorm`). The final norm applies `w` itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from . import quant
from .config import CFG, DEFAULT_CHECKPOINT, check_checkpoint_config

TEXT = "model.language_model."
ATTN = ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
CENTERED = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
NORM_WEIGHTS = ("bf16", "fp32")


class Weights:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cuda",
                 norm_weight: str = "bf16", resident: bool = False, layers: int = CFG.layers):
        if norm_weight not in NORM_WEIGHTS:
            raise ValueError(f"norm_weight must be one of {NORM_WEIGHTS}, got {norm_weight!r}")
        check_checkpoint_config(checkpoint)
        self.checkpoint = checkpoint
        self.device = torch.device(device)
        self.norm_weight = norm_weight
        self.layers = layers  # a truncated model runs layers [0, layers) and the final norm/head
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        self.shard = {n: checkpoint / s for n, s in index.items() if n.startswith(TEXT) or n.startswith("lm_head.")}
        self.resident = resident
        self._packed: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._norms = {}
        for i in range(layers):
            for n in CENTERED:
                self._norms[(i, n)] = self._centered(self._read(f"{TEXT}layers.{i}.{n}.weight"))
        self.final_norm = self._read(f"{TEXT}norm.weight").float()
        if resident:
            for name in self.matrix_names():
                self._packed[name] = self._read_packed(name)

    # ------------------------------------------------------------------ reading

    def _read(self, name: str) -> torch.Tensor:
        with safe_open(str(self.shard[name]), framework="pt", device=str(self.device)) as f:
            return f.get_tensor(name)

    def _read_packed(self, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The three parts of one matrix may sit in different shards.
        return tuple(self._read(f"{name}.weight_{part}") for part in ("packed", "scale", "offset"))

    def packed(self, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._packed[name] if name in self._packed else self._read_packed(name)

    def matrix_names(self) -> list[str]:
        names = [f"{TEXT}embed_tokens", "lm_head"]
        for i in range(self.layers):
            names += [f"{TEXT}layers.{i}.self_attn.{p}" for p in ATTN]
            names += [f"{TEXT}layers.{i}.mlp.{p}" for p in MLP]
        return names

    def _centered(self, w: torch.Tensor) -> torch.Tensor:
        if w.dtype != torch.bfloat16:
            raise TypeError(f"norm weight dtype {w.dtype}, expected bfloat16")
        return (w + 1.0).float() if self.norm_weight == "bf16" else w.float() + 1.0

    # ------------------------------------------------------------------ decoded values

    def matrix_bf16(self, name: str, rows: int = 16384) -> torch.Tensor:
        """Exact trained weight `[N, K]` (BF16), decoded `rows` rows at a time."""
        packed, scale, offset = self.packed(name)
        return torch.cat([quant.decode_weight(packed[b : b + rows], scale[b : b + rows], offset[b : b + rows],
                                              CFG.weight_group) for b in range(0, packed.shape[0], rows)])

    def matrix(self, name: str) -> torch.Tensor:
        """Exact trained weight `[N, K]` widened to FP32."""
        return self.matrix_bf16(name).float()

    def layer(self, i: int) -> dict[str, torch.Tensor]:
        """Layer `i`: decoded FP32 projections (`q_proj`, ..., `down_proj`; the attention
        gate is `attn_gate`) and the four centered-norm gains `1 + w`."""
        out = {("attn_gate" if p == "gate_proj" else p): self.matrix(f"{TEXT}layers.{i}.self_attn.{p}") for p in ATTN}
        out.update({p: self.matrix(f"{TEXT}layers.{i}.mlp.{p}") for p in MLP})
        out.update({n: self._norms[(i, n)] for n in CENTERED})
        return out

    def embedding_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Trained BF16 embedding rows of `ids` (the un-normed embedding), as FP32."""
        packed, scale, offset = self.packed(f"{TEXT}embed_tokens")
        ids = ids.to(packed.device)
        return quant.decode_weight(packed[ids], scale[ids], offset[ids], CFG.weight_group).float()

    def head(self) -> torch.Tensor:
        """`lm_head` `[vocab, hidden]` as its exact BF16 values (2.7 GB)."""
        return self.matrix_bf16("lm_head")
