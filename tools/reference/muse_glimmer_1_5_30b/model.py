"""Independent reference forward of the Muse Glimmer 1.5 30B text decoder.

Written from the model formulas (`/volume/work/muse-glimmer/DESIGN.md`, checked against
Transformers `modeling_muse_glimmer.py` at be298fb8), with no Transformers import:

    x0 = norm(embed[ids])                                   weightless RMSNorm, eps 1e-5
    layer:  h = Cnorm_in(x)                                 Cnorm(x) = x / rms(x, eps) * (1 + w)
            q, k, v, g = h Wq, h Wk, h Wv, h Wg             (INT8 per-token input, trained)
            q = norm(q) * 3.87, k = norm(k)                 per head, weightless, eps 1e-5
            q, k = RoPE(q, k)                               sliding layers only (theta 5e5,
                                                            half-split); global layers NoPE
            k, v = KVQ4(k), KVQ4(v)                         global layers, trained profile
            o = softmax(q k^T / sqrt(128) + mask) v         GQA 32/2; sliding: p - k < 2048
            x = x + Cnorm_post(((o * sigmoid(g)) Wo)        (INT8 o_proj input, trained)
            h = Cnorm_pre(x)
            x = x + Cnorm_post_ffn((silu(h Wgate) * h Wup) Wdown)   (INT8 inputs, trained)
    out:    y = rmsnorm(x, eps 1e-5) * w_final
            logits = 20 tanh((y Whead) * 0.19611613513818404 / 20)  (INT8 y, trained)

Post-attention / post-FFN norms use eps 1e-8. Profiles:

- `profile="trained"`: Meta's QAT recipe (`quant.py`): per-token INT8 fake-quant of every
  projection input and of the head input, and fractional_q4 group-32 fake-quant of K
  (after the q/k norm) and V on the 13 global layers; the 39 sliding layers keep K/V as is.
- `profile="a16"`: no activation or KV quantization.

Precisions:

- `precision="fp32"` (the oracle): every intermediate in FP32 (TF32 off), exact
  transcendentals, RoPE angles in FP64; only the quantization boundaries round.
- `precision="native"`: the same math with each tensor that a BF16 implementation
  materializes rounded to BF16: the embedding output, every norm output, every projection
  output, the post-norm/RoPE q and k, the dequantized global K/V, the attention output, the
  gated attention output, the SwiGLU output, and the residual stream. Inside each of those
  steps (norms, q/k norm with scale and RoPE, softmax, SwiGLU, the head epilogue) arithmetic
  stays FP32, as a fused kernel's would; the logits are FP32.

`lora` adds a LoRA correction `B (A x)` (alpha / r folded into B) to a projection's output, with
`x` the projection's input before its INT8 fake-quant, as PEFT applies it to the trained
module: the attention-input-normed hidden for q/k/v/attention gate, the gated attention
output for o, the pre-feedforward-normed hidden for FFN gate/up (before silu * up), and the
SwiGLU product for down.

`forward` is layer-major over several independent sequences: each layer's weights are
decoded once, every per-token stage runs on the concatenated rows, and attention runs per
sequence against that sequence's own keys. A `State` keeps a sequence's K/V across calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import quant
from .config import CFG
from .weights import Weights

PROFILES = ("trained", "a16")
PRECISIONS = ("fp32", "native")
# LoRA site names, as `Weights.layer` keys its projections.
LORA_SITES = ("q_proj", "k_proj", "v_proj", "attn_gate", "o_proj", "gate_proj", "up_proj",
              "down_proj")


@dataclass
class State:
    """K/V of one sequence: per layer `[S, kv_heads, head_dim]` effective values (FP32)."""

    position: int = 0
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


@dataclass
class Output:
    hidden: torch.Tensor  # [T, hidden] FP32: final-norm output (head input before its quantization)
    layers: list[torch.Tensor] | None  # embedding output and the 52 layer outputs (residual stream)


class Oracle:
    # Rows per MLP block and per head block (bounds the [rows, 19968] / [rows, vocab] temporaries).
    ROWS = 4096
    # Queries per attention block.
    QUERIES = 256
    # Head rows widened to FP32 at once.
    HEAD_ROWS = 32768

    def __init__(self, weights: Weights, profile: str = "trained", precision: str = "fp32",
                 lora: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] | None = None):
        """`lora` maps (layer, site in LORA_SITES) to FP32 factors `(A [r, in], B [out, r])`
        with alpha / r already folded into B."""
        if lora is not None and any(site not in LORA_SITES for _, site in lora):
            raise ValueError(f"LoRA sites must be among {LORA_SITES}")
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.w = weights
        self.device = weights.device
        self.profile = profile
        self.precision = precision
        self._head: torch.Tensor | None = None
        self.lora = {key: (a.to(self.device).float(), b.to(self.device).float())
                     for key, (a, b) in (lora or {}).items()}
        d = CFG.head_dim
        self._inv_freq = 1.0 / CFG.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)

    @property
    def name(self) -> str:
        return f"{self.profile}/{self.precision}"

    # ------------------------------------------------------------ primitives

    def r(self, x: torch.Tensor) -> torch.Tensor:
        """A BF16 materialization in the native precision; identity in FP32."""
        return x.to(torch.bfloat16).float() if self.precision == "native" else x

    def aq(self, x: torch.Tensor) -> torch.Tensor:
        """Activation input of a projection: per-token INT8 fake-quant in the trained profile."""
        return quant.fake_quant_activation(x) if self.profile == "trained" else x

    def project(self, i: int, site: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """`aq(x) W^T`, plus the LoRA correction `B (A x)` of (layer i, site) on unquantized x."""
        y = self.aq(x) @ weight.T
        factors = self.lora.get((i, site))
        if factors is not None:
            a, b = factors
            y = y + (x @ a.T) @ b.T
        return y

    @staticmethod
    def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    def rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Half-split (rotate_half) RoPE of `x [T, H, 128]` at absolute `positions [T]`."""
        angle = positions.to(torch.float64)[:, None].cpu() * self._inv_freq[None, :]
        angle = torch.cat((angle, angle), -1)
        cos = angle.cos().float().to(x.device)[:, None, :]
        sin = angle.sin().float().to(x.device)[:, None, :]
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), -1)
        return x * cos + rotated * sin

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: int, sliding: bool) -> torch.Tensor:
        """Causal GQA of `q [T, 32, 128]` (positions start..start+T-1) over `k, v [S, 2, 128]`
        (positions 0..S-1, S = start + T). Returns `[T, 32, 128]` FP32."""
        t = q.shape[0]
        group = CFG.heads // CFG.kv_heads
        out = torch.empty_like(q)
        scale = 1.0 / math.sqrt(CFG.head_dim)
        for b in range(0, t, self.QUERIES):
            e = min(t, b + self.QUERIES)
            qp = torch.arange(start + b, start + e, device=q.device)
            lo = max(0, start + b - (CFG.window - 1)) if sliding else 0
            hi = start + e
            kp = torch.arange(lo, hi, device=q.device)
            allowed = kp[None, :] <= qp[:, None]
            if sliding:
                allowed &= qp[:, None] - kp[None, :] < CFG.window
            qb = q[b:e].view(e - b, CFG.kv_heads, group, CFG.head_dim)
            s = torch.einsum("qjgd,kjd->jgqk", qb, k[lo:hi]) * scale
            s = s.masked_fill(~allowed, float("-inf")).softmax(-1)
            out[b:e] = torch.einsum("jgqk,kjd->qjgd", s, v[lo:hi]).reshape(e - b, CFG.heads, CFG.head_dim)
        return out

    # ------------------------------------------------------------ forward

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.r(self.rms(self.w.embedding_rows(ids), CFG.eps))

    def layer(self, i: int, x: torch.Tensor, spans: list[tuple[int, int]], states: list[State | None],
              starts: list[int], weights: dict[str, torch.Tensor]) -> torch.Tensor:
        r, w = self.r, weights

        def proj(site: str, h: torch.Tensor) -> torch.Tensor:
            return self.project(i, site, h, w[site])

        is_global = CFG.is_global(i)
        h = r(self.rms(x, CFG.eps) * w["input_layernorm"])
        q = r(proj("q_proj", h)).view(-1, CFG.heads, CFG.head_dim)
        k = r(proj("k_proj", h)).view(-1, CFG.kv_heads, CFG.head_dim)
        v = r(proj("v_proj", h)).view(-1, CFG.kv_heads, CFG.head_dim)
        g = r(proj("attn_gate", h))
        del h
        q = self.rms(q, CFG.eps) * CFG.qk_scale
        k = self.rms(k, CFG.eps)
        attn = torch.empty_like(q)
        for (a, b), state, start in zip(spans, states, starts):
            qs, ks, vs = q[a:b], k[a:b], v[a:b]
            if not is_global:
                positions = torch.arange(start, start + b - a)
                qs, ks = self.rope(qs, positions), self.rope(ks, positions)
            qs, ks = r(qs), r(ks)
            if is_global and self.profile == "trained":
                ks, vs = r(quant.fake_quant_kv(ks, CFG.kv_group)), r(quant.fake_quant_kv(vs, CFG.kv_group))
            if state is not None:
                if i in state.kv:
                    ks = torch.cat((state.kv[i][0], ks))
                    vs = torch.cat((state.kv[i][1], vs))
                state.kv[i] = (ks, vs)
            attn[a:b] = r(self.attention(qs, ks, vs, start, sliding=not is_global))
        del q, k, v
        a = r(attn.view(-1, CFG.heads * CFG.head_dim) * torch.sigmoid(g))
        del attn, g
        o = r(proj("o_proj", a))
        del a
        x = r(x + r(self.rms(o, CFG.post_eps) * w["post_attention_layernorm"]))
        del o
        out = torch.empty_like(x)
        for b in range(0, x.shape[0], self.ROWS):
            xb = x[b : b + self.ROWS]
            h = r(self.rms(xb, CFG.eps) * w["pre_feedforward_layernorm"])
            s = r(F.silu(r(proj("gate_proj", h))) * r(proj("up_proj", h)))
            d = r(proj("down_proj", s))
            out[b : b + self.ROWS] = r(xb + r(self.rms(d, CFG.post_eps) * w["post_feedforward_layernorm"]))
        return out

    def forward(self, sequences: list[torch.Tensor], states: list[State | None] | None = None,
                capture: tuple[int, ...] = (), *,
                vision_runs: tuple[tuple[int, int, torch.Tensor], ...] = ()) -> list[Output]:
        """Run each id sequence (continuing its `State` when given) through the decoder.

        Returns each sequence's final-norm hidden states and, for the sequences whose index is
        in `capture`, the residual stream after the embedding and after every layer (CPU).
        Vision runs (sequence index, local token offset, normalized perception rows)
        replace only the corresponding placeholder embeddings, after token normalization."""
        if states is None:
            states = [None] * len(sequences)
        starts = [0 if s is None else s.position for s in states]
        spans, n = [], 0
        for ids in sequences:
            spans.append((n, n + len(ids)))
            n += len(ids)
        x = self.embed(torch.cat([ids.to(self.device) for ids in sequences]))
        for j, offset, features in vision_runs:
            a, b = spans[j]
            if offset < 0 or a + offset + len(features) > b or features.shape[1:] != (CFG.hidden,):
                raise ValueError("invalid vision feature run")
            ids = sequences[j][offset:offset + len(features)]
            if not ((ids == 200091) | (ids == 200092)).all():
                raise ValueError("vision features must cover only placeholders")
            x[a + offset:a + offset + len(features)] = self.r(features.to(self.device).float())
        captured = {j: [x[a:b].cpu()] for j, (a, b) in enumerate(spans) if j in capture}
        for i in range(self.w.layers):
            weights = self.w.layer(i)
            x = self.layer(i, x, spans, states, starts, weights)
            del weights
            for j, c in captured.items():
                c.append(x[spans[j][0] : spans[j][1]].cpu())
        for state, (a, b) in zip(states, spans):
            if state is not None:
                state.position += b - a
        y = self.r(self.rms(x, CFG.eps) * self.w.final_norm)
        return [Output(y[a:b], captured.get(j)) for j, (a, b) in enumerate(spans)]

    # ------------------------------------------------------------ head

    def load_head(self) -> None:
        if self._head is None:
            self._head = self.w.head()

    def release_head(self) -> None:
        self._head = None

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """FP32 logits `[T, vocab]` of final-norm hidden states. The head is decoded on first
        use and kept as its exact BF16 values, widened to FP32 one vocabulary block at a time."""
        self.load_head()
        h = self.aq(hidden.to(self.device).float())
        z = torch.empty(h.shape[0], CFG.vocab, device=self.device)
        for b in range(0, CFG.vocab, self.HEAD_ROWS):
            z[:, b : b + self.HEAD_ROWS] = h @ self._head[b : b + self.HEAD_ROWS].float().T
        return torch.tanh(z * CFG.output_multiplier / CFG.softcap) * CFG.softcap

    def greedy(self, ids: torch.Tensor, steps: int) -> list[int]:
        state = State()
        out = self.forward([ids], [state])[0]
        tokens = []
        for _ in range(steps):
            tokens.append(int(self.logits(out.hidden[-1:]).argmax()))
            if tokens[-1] in CFG.eos:
                break
            out = self.forward([torch.tensor(tokens[-1:])], [state])[0]
        return tokens
