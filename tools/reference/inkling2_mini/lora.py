"""Independent LoRA application for the Inkling 2 Mini reference.

The reference reads the **PEFT adapter directory** (`adapter_config.json`,
`adapter_model.safetensors`), never a converted `.lora.ninfer`, so a fault in the
adapter converter cannot be shared with the path that checks it.

Adapter keys use the checkpoint's module names, the format pinned at vLLM PR 69028
`fc144315` (`vllm/models/inkling2/nvidia/lora.py`), optionally behind PEFT's
`base_model.model.` prefix:

    model.llm.layers.N.attn.<site>.lora_{A,B}.weight
        site in wq_du, wr_du, gate_attn, attn_sink_proj, wk_dv, wv_dv, wo_ud;
        A [r, in], B [out, r]
    model.llm.layers.N.mlp.experts.{w13,w2}_weight.lora_{A,B}.weight
        A [E, r, in], B [E, out, r]; w13 B rows interleave gate/up like the base

Semantics (the logical formula, `s = alpha / r`, or `alpha / sqrt(r)` under rsLoRA):

* an attention projection `y = bf16(W x + s B (A x))`, from the projection's BF16
  input, before the conv, clip or norm that follows it; `wo_ud` likewise from the
  BF16 attention output. A core layer (6-17) applies the same factors at each of
  its three visits.
* a routed expert `gu = bf16(W13_e Q(x) + s B13_e (A13_e x))` with `x` the BF16
  expert input before the NVFP4/MXFP8 activation quantization `Q`, and
  `y_e = bf16(W2_e Q(a) + s B2_e (A2_e a))` with `a` the BF16 SiTU row before its
  re-quantization.

The factors are the adapter's values rounded once to BF16 (the represented
adapter, as the serving artifact stores it); `s`, the rank-r intermediate and the
sum with the base product are evaluated in the oracle's compute dtype with no
further rounding before the projection's own BF16 output.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from .config import CFG

PEFT_PREFIX = "base_model.model."

# Attention sites: (input width, output width).
ATTENTION_SITES: dict[str, tuple[int, int]] = {
    "wq_du": (CFG.hidden, CFG.heads * CFG.head_dim),
    "wr_du": (CFG.hidden, CFG.heads * CFG.d_rel),
    "gate_attn": (CFG.hidden, CFG.heads * CFG.head_dim),
    "attn_sink_proj": (CFG.hidden, CFG.heads),
    "wk_dv": (CFG.hidden, CFG.kv_heads * CFG.head_dim),
    "wv_dv": (CFG.hidden, CFG.kv_heads * CFG.head_dim),
    "wo_ud": (CFG.heads * CFG.head_dim, CFG.hidden),
}
# Routed-expert sites: (input width, output width) of each expert's projection.
EXPERT_SITES: dict[str, tuple[int, int]] = {
    "w13": (CFG.hidden, 2 * CFG.expert_inter),
    "w2": (CFG.expert_inter, CFG.hidden),
}
SITES = (*ATTENTION_SITES, *EXPERT_SITES)

_ATTENTION_KEY = re.compile(
    r"^model\.llm\.layers\.(\d+)\.attn\.(" + "|".join(ATTENTION_SITES) + r")\.lora_([AB])\.weight$"
)
_EXPERT_KEY = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight\.lora_([AB])\.weight$")

# PEFT options that change the adapter's mathematics beyond plain or rsLoRA.
_UNSUPPORTED = {
    "use_dora": lambda v: bool(v),
    "lora_bias": lambda v: bool(v),
    "fan_in_fan_out": lambda v: bool(v),
    "bias": lambda v: v not in (None, "none"),
    "modules_to_save": lambda v: bool(v),
    "rank_pattern": lambda v: bool(v),
    "alpha_pattern": lambda v: bool(v),
    "layer_replication": lambda v: bool(v),
}


def adapter_key(layer: int, site: str, side: str) -> str:
    """The canonical (prefix-free) adapter key of one factor."""
    if site in EXPERT_SITES:
        return f"model.llm.layers.{layer}.mlp.experts.{site}_weight.lora_{side}.weight"
    return f"model.llm.layers.{layer}.attn.{site}.lora_{side}.weight"


def parse_key(key: str) -> tuple[int, str, str]:
    """`(layer, site, side)` of an adapter key, with or without PEFT's prefix."""
    name = key[len(PEFT_PREFIX) :] if key.startswith(PEFT_PREFIX) else key
    match = _ATTENTION_KEY.match(name) or _EXPERT_KEY.match(name)
    if match is None:
        raise ValueError(f"unrecognized adapter key: {key}")
    layer = int(match.group(1))
    if not 0 <= layer < CFG.layers:
        raise ValueError(f"adapter key {key} names layer {layer} outside 0..{CFG.layers - 1}")
    return layer, match.group(2), match.group(3)


def adapter_scale(config: dict) -> tuple[int, float]:
    """`(rank, scale)` from a PEFT LoRA config; rejects options it does not implement."""
    peft_type = config.get("peft_type", "LORA")
    if peft_type != "LORA":
        raise ValueError(f"peft_type {peft_type!r} is not LORA")
    for name, unsupported in _UNSUPPORTED.items():
        if name in config and unsupported(config[name]):
            raise ValueError(f"unsupported PEFT option {name}={config[name]!r}")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank <= 0:
        raise ValueError(f"adapter rank r={rank!r} is not a positive integer")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        raise ValueError(f"lora_alpha={alpha!r} is not a finite number")
    divisor = math.sqrt(rank) if config.get("use_rslora") else rank
    return rank, float(alpha) / divisor


@dataclass(frozen=True)
class Factors:
    a: torch.Tensor  # BF16 [r, in] or [E, r, in]
    b: torch.Tensor  # BF16 [out, r] or [E, out, r]


class LoraAdapter:
    """The factors of one PEFT adapter directory, resident on `device` in BF16."""

    def __init__(self, path: str | Path, device: str | torch.device = "cpu"):
        path = Path(path)
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        self.path = path
        self.rank, self.scale = adapter_scale(config)
        sides: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        with safe_open(str(path / "adapter_model.safetensors"), framework="pt", device="cpu") as source:
            for key in source.keys():
                layer, site, side = parse_key(key)
                pair = sides.setdefault((layer, site), {})
                if side in pair:
                    raise ValueError(f"adapter holds lora_{side} of layer {layer} {site} twice")
                tensor = source.get_tensor(key)
                if not tensor.is_floating_point():
                    raise ValueError(f"{key} is {tensor.dtype}, not floating point")
                pair[side] = tensor
        if not sides:
            raise ValueError(f"{path} holds no LoRA factors")
        self.factors: dict[tuple[int, str], Factors] = {}
        for (layer, site), pair in sorted(sides.items()):
            if set(pair) != {"A", "B"}:
                raise ValueError(f"layer {layer} {site} lacks a lora_A or lora_B factor")
            a, b = pair["A"], pair["B"]
            self._check_shape(layer, site, a, b)
            self.factors[(layer, site)] = Factors(
                a.to(device=device, dtype=torch.bfloat16), b.to(device=device, dtype=torch.bfloat16)
            )
        self.sites = tuple(sorted({site for _, site in self.factors}, key=SITES.index))

    def _check_shape(self, layer: int, site: str, a: torch.Tensor, b: torch.Tensor) -> None:
        r = self.rank
        if site in EXPERT_SITES:
            k, n = EXPERT_SITES[site]
            want_a, want_b = (CFG.experts, r, k), (CFG.experts, n, r)
        else:
            k, n = ATTENTION_SITES[site]
            want_a, want_b = (r, k), (n, r)
        if tuple(a.shape) != want_a or tuple(b.shape) != want_b:
            raise ValueError(
                f"layer {layer} {site}: lora_A {tuple(a.shape)} / lora_B {tuple(b.shape)}, "
                f"expected {want_a} / {want_b} at r={r}"
            )

    @property
    def has_experts(self) -> bool:
        return any(site in EXPERT_SITES for _, site in self.factors)

    def delta(self, layer: int, site: str, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
        """`s B (A x)` of an attention site for BF16 rows `x` `[T, in]`, in `dtype`; None without the site."""
        f = self.factors.get((layer, site))
        if f is None:
            return None
        return self.scale * ((x.to(dtype) @ f.a.to(dtype).T) @ f.b.to(dtype).T)

    def expert_delta(
        self, layer: int, site: str, expert: int, x: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor | None:
        """`s B_e (A_e x)` of a routed expert's `w13` or `w2` for BF16 rows `x`; None without the site."""
        f = self.factors.get((layer, site))
        if f is None:
            return None
        return self.scale * ((x.to(dtype) @ f.a[expert].to(dtype).T) @ f.b[expert].to(dtype).T)
