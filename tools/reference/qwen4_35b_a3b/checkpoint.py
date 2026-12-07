"""Load exactly one HF module or a sparse set of BF16 PLE rows."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn


@lru_cache(maxsize=33)
def header(path):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        return 8 + length, json.loads(f.read(length))


class Checkpoint:
    def __init__(self, path, dtype):
        self.path = Path(path)
        self.files = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.dtype = dtype

    def load(self, module, prefix, device="cuda"):
        # Modules are constructed on meta. assign=True replaces their tensors, rather
        # than allocating another full set of weights first. I64 hash buffers stay I64.
        if getattr(module, "ple", None) is not None:
            emb = module.ple.ple_embedding
            names = [
                f"{prefix}.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
                for i in range(128)
            ]
            emb.ngram_embedding = MappedRows(
                self, names, emb.ngram_embedding.weight.shape
            )
        state = {}
        for name, expected in module.state_dict().items():
            key = f"{prefix}.{name}"
            with safe_open(
                self.path / self.files[key], framework="pt", device="cpu"
            ) as f:
                value = f.get_tensor(key)
                if value.shape != expected.shape:
                    raise ValueError(
                        f"{key}: expected {expected.shape}, got {value.shape}"
                    )
                state[name] = value.to(
                    device, self.dtype if value.is_floating_point() else value.dtype
                )
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval()


class MappedRows(nn.Module):
    """The only replaced HF operation: embedding lookup; preserve the exact BF16 bits."""

    def __init__(self, checkpoint, names, shape):
        super().__init__()
        self.dtype = checkpoint.dtype
        self.maps = []
        ends = []
        for key in names:  # numeric shard order, not file or lexicographic order
            path = checkpoint.path / checkpoint.files[key]
            base, tensors = header(path)
            info = tensors[key]
            rows, width = info["shape"]
            lo, hi = info["data_offsets"]
            if (
                info["dtype"] != "BF16"
                or width != shape[1]
                or hi - lo != rows * width * 2
            ):
                raise ValueError(f"invalid BF16 table shard: {key}")
            self.maps.append(
                np.memmap(
                    path, mode="r", dtype="<u2", offset=base + lo, shape=(rows, width)
                )
            )
            ends.append(rows)
        self.ends = np.cumsum(ends)
        if self.ends[-1] != shape[0]:
            raise ValueError("ngram table size differs from config")
        self.width = shape[1]
        # Pinned HF reads .weight.device to decide where to send the indices.
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)

    def forward(self, ids):
        flat = ids.cpu().numpy().reshape(-1)
        parts = np.searchsorted(self.ends, flat, side="right")
        rows = np.empty((len(flat), self.width), dtype="<u2")
        for i in np.unique(parts):
            at = np.flatnonzero(parts == i)
            rows[at] = self.maps[i][flat[at] - (self.ends[i - 1] if i else 0)]
        return (
            torch.from_numpy(rows)
            .view(torch.bfloat16)
            .reshape(*ids.shape, self.width)
            .to(ids.device, self.dtype)
        )
