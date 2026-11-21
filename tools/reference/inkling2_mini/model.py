"""Independent FP32 (or FP64) reference forward of the Inkling 2 Mini text decoder.

The forward follows `docs/maintainer/inkling-2-mini-model.md` directly: no
fused kernels, no production staging. Arithmetic runs in the compute dtype
(FP32 by default, TF32 disabled; FP64 on request) with exact transcendentals.
Values are rounded to BF16 only where the trained graph materializes them
in BF16 (sublayer inputs, projection outputs, short-conv outputs, KV, the
block states, the expert SiTU) -- the boundary list is in the model doc.

Expert activations follow the pinned recipe (`activation="quantized"`:
NVFP4 4-over-6 MAE for layers 0-19, MXFP8 for 20-23) or stay BF16
(`activation="bf16"`, the A16 profile). `gamma` selects where the routing
weight is applied: `"situ"` (inside the SiTU, before the down-projection
input is rounded and quantized; vLLM) or `"output"` (on the down-projection
output; transformers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import quant
from .config import CFG
from .state import SequenceState, VisitState
from .weights import Weights

BF16 = torch.bfloat16


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(BF16)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


@dataclass
class ForwardOutput:
    visits: list[torch.Tensor]  # 48 x [T, hidden] bf16: each visit's output (running partial block)
    hidden: torch.Tensor  # [T, hidden] bf16: final AttnRes read after `norm`
    logits: torch.Tensor | None  # [T, vocab] fp32 after the softcap (real vocabulary only)

    def dspark_taps(self) -> list[torch.Tensor]:
        """Target states DSpark reads: inputs of visits 5, 23 and 41 (the
        outputs of visits 4, 22 and 40) and the final normed hidden (48)."""
        return [self.visits[v - 1] for v in CFG.dspark_taps[:-1]] + [self.hidden]


class Oracle:
    def __init__(
        self,
        weights: Weights,
        dtype: torch.dtype = torch.float32,
        activation: str = "quantized",
        gamma: str = "situ",
    ):
        if activation not in ("quantized", "bf16"):
            raise ValueError(f"activation must be 'quantized' or 'bf16', got {activation!r}")
        if gamma not in ("situ", "output"):
            raise ValueError(f"gamma must be 'situ' or 'output', got {gamma!r}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.w = weights
        self.dt = dtype
        self.activation = activation
        self.gamma = gamma
        self.device = weights.device
        d = CFG.hidden
        q = weights["middle_cycle_cross_pass_queries"].view(-1, 2, d)
        kv = weights["middle_cycle_cross_pass_kv_queries"].view(-1, 2, d)
        # Streams (q, k, v, mlp) = (queries[:, 0], kv[:, 0], kv[:, 1], queries[:, 1]).
        self.message_queries = torch.stack((q[:, 0], kv[:, 0], kv[:, 1], q[:, 1]), 1)

    # ------------------------------------------------------------ primitives

    def linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x.to(self.dt) @ w.to(self.dt).T

    def rms(self, x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        x = x.to(self.dt)
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + CFG.eps)
        return y if weight is None else y * weight.to(self.dt)

    def attn_res(self, sources: list[torch.Tensor], queries: torch.Tensor) -> torch.Tensor:
        """Block attention residual: per pseudo-query `[Q, D]`, a softmax over
        the RMS-normalized sources of `q . x_n / sqrt(D)`, mixing the
        normalized sources. Returns `[Q, T, D]` in the compute dtype."""
        x = torch.stack([s.to(self.dt) for s in sources])  # [N, T, D]
        xn = self.rms(x)
        q = queries.to(self.dt).view(-1, CFG.hidden)
        logits = torch.einsum("qd,ntd->qtn", q, xn) / math.sqrt(CFG.hidden)
        return torch.einsum("qtn,ntd->qtd", torch.softmax(logits, -1), xn)

    def l2_clip(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return x * torch.clamp(threshold / (norm + 1e-6), max=1.0)

    def tau(self, positions: torch.Tensor) -> torch.Tensor:
        ratio = ((positions + 1).double() / CFG.tau_floor).clamp(min=1.0)
        return (1.0 + CFG.tau_alpha * torch.log(ratio)).to(self.dt)

    # ------------------------------------------------------- short convolutions

    def static_conv(self, vs: VisitState, stream: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """`(sum_k w[c, k] x[t - 3 + k] + x[t]) / sqrt(5)`, oldest tap first."""
        full = torch.cat([vs.conv[stream], x])  # bf16 [3 + T, C]
        vs.conv[stream] = full[-(CFG.sconv - 1) :].clone()
        f = full.to(self.dt)
        w = weight.squeeze(1).to(self.dt)  # [C, 4]
        t = x.shape[0]
        y = sum(w[:, k] * f[k : k + t] for k in range(CFG.sconv))
        return (y + x.to(self.dt)) / math.sqrt(CFG.sconv + 1)

    def dynamic_conv(
        self, vs: VisitState, stream: str, x: torch.Tensor, static_w: torch.Tensor, taps: torch.Tensor
    ) -> torch.Tensor:
        """`(sum_l (static_w[l, c] + taps[t, head(c), l]) x[t - l] + x[t]) / 3`."""
        full = torch.cat([vs.conv[stream], x])
        vs.conv[stream] = full[-(CFG.sconv - 1) :].clone()
        f = full.to(self.dt)
        t, c = x.shape
        per_head = c // CFG.kv_heads
        dyn = taps.to(self.dt).view(t, CFG.kv_heads, 1, CFG.sconv).expand(-1, -1, per_head, -1).reshape(t, c, CFG.sconv)
        w = static_w.to(self.dt).T[None] + dyn  # [T, C, lag]
        last = CFG.sconv - 1
        y = sum(w[:, :, lag] * f[last - lag : last - lag + t] for lag in range(CFG.sconv))
        return (y + x.to(self.dt)) / math.sqrt(2 * CFG.sconv + 1)

    # ---------------------------------------------------------------- attention

    def attention(
        self, layer: int, vs: VisitState, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        a = f"layers.{layer}.attn."
        w = self.w
        t = xq.shape[0]
        h, kvh, hd, dr = CFG.heads, CFG.kv_heads, CFG.head_dim, CFG.d_rel
        is_global = CFG.is_global(layer)
        q = bf16(self.linear(xq, w[a + "wq_du.weight"])).view(t, h, hd)
        r = bf16(self.linear(xq, w[a + "wr_du.weight"])).view(t, h, dr)
        gate = bf16(self.linear(xq, w[a + "gate_attn.weight"])).view(t, h, hd)
        sink = bf16(self.linear(xq, w[a + "attn_sink_proj.weight"]))  # [T, H]
        k_lin = bf16(self.linear(xk, w[a + "wk_dv.weight"]))
        v_lin = bf16(self.linear(xv, w[a + "wv_dv.weight"]))

        q = bf16(self.l2_clip(q.to(self.dt) * w[a + "q_l2_clip.scale"].to(self.dt), CFG.qk_clip))
        r = bf16(self.l2_clip(r.to(self.dt) * w[a + "rel_l2_clip.scale"].to(self.dt), CFG.rel_clip))
        if is_global:
            tau = self.tau(positions)[:, None, None]
            q = bf16(q.to(self.dt) * tau)
            r = bf16(r.to(self.dt) * tau)
            k_taps = bf16(self.linear(xk, w[a + "k_sconv.weight_proj"]))
            v_taps = bf16(self.linear(xv, w[a + "v_sconv.weight_proj"]))
            k = self.dynamic_conv(vs, "k", k_lin, w[a + "k_sconv.static_w"], k_taps)
            v = self.dynamic_conv(vs, "v", v_lin, w[a + "v_sconv.static_w"], v_taps)
        else:
            k = self.static_conv(vs, "k", k_lin, w[a + "k_sconv.weight"])
            v = self.static_conv(vs, "v", v_lin, w[a + "v_sconv.weight"])
        k = bf16(self.l2_clip(bf16(k).to(self.dt).view(t, kvh, hd), CFG.qk_clip))
        v = bf16(self.rms(bf16(v).view(t, kvh, hd)))

        start = int(positions[0])
        cached = vs.k.shape[0]
        keys = torch.cat([vs.k, k])
        values = torch.cat([vs.v, v])
        key_pos = torch.arange(start - cached, start + t, device=self.device)
        keep = CFG.window - 1 if vs.sliding else keys.shape[0]
        vs.k, vs.v = keys[-keep:].clone(), values[-keep:].clone()

        dist = positions[:, None] - key_pos[None, :]  # [T, S]
        visible = dist >= 0
        if vs.sliding:
            visible &= dist < CFG.window
        in_extent = (dist >= 0) & (dist < CFG.rel_extent)
        rel = torch.einsum("thr,re->the", r.to(self.dt), w[a + "rel_logits_proj.proj"].to(self.dt))
        index = dist.clamp(0, CFG.rel_extent - 1)[:, None, :].expand(t, h, -1)
        bias = torch.where(in_extent[:, None, :], rel.gather(-1, index), 0.0)  # [T, H, S]

        group = h // kvh
        kf = keys.to(self.dt).repeat_interleave(group, dim=1)  # [S, H, hd]
        vf = values.to(self.dt).repeat_interleave(group, dim=1)
        scores = torch.einsum("thd,shd->ths", q.to(self.dt), kf) / math.sqrt(hd) + bias
        scores = scores.masked_fill(~visible[:, None, :], float("-inf"))
        scores = torch.cat([scores, sink.to(self.dt)[:, :, None]], -1)
        probs = torch.softmax(scores, -1)[..., :-1]
        out = torch.einsum("ths,shd->thd", probs, vf) * torch.sigmoid(gate.to(self.dt))
        return bf16(self.linear(bf16(out.reshape(t, h * hd)), w[a + "wo_ud.weight"]))

    # ----------------------------------------------------------------------- MoE

    def expert_input(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """The represented value of a BF16 expert-GEMM input under the
        configured activation profile."""
        if self.activation == "bf16":
            return x.to(self.dt)
        if self.w.expert_format[layer] == "mxfp8":
            q = quant.mxfp8_quantize(x)
            return q.dequantize().to(self.dt)
        q = quant.nvfp4_quantize(x)
        return q.block_values().to(self.dt) * (q.amax.double() / 1536.0).to(self.dt)[:, None]

    def route(self, layer: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sigmoid router: top-8 of `sigmoid(logit) + bias` (ties to the lower
        expert id), weights `8 * s / sum(s)` over the selected sigmoids."""
        m = f"layers.{layer}.mlp.gate."
        logits = x.double() @ self.w[m + "weight"].double().T
        scores = torch.sigmoid(logits)
        choice = scores + self.w[m + "bias"].double()
        ids = torch.sort(choice, dim=-1, descending=True, stable=True).indices[:, : CFG.topk]
        selected = scores.gather(1, ids)
        return ids, selected / selected.sum(-1, keepdim=True) * CFG.route_scale

    def moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        ids, gammas = self.route(layer, x)
        x_in = self.expert_input(layer, x)
        out = torch.zeros(x.shape, dtype=self.dt, device=self.device)
        for e in torch.unique(ids).tolist():
            rows, slots = torch.nonzero(ids == e, as_tuple=True)
            gamma = gammas[rows, slots].to(self.dt)[:, None]
            gate_up = bf16(x_in[rows] @ self.w.expert(layer, "w13", e, self.dt).T).to(self.dt)
            g, u = gate_up[:, 0::2], gate_up[:, 1::2]
            situ = softcap(g, CFG.gate_cap) * torch.sigmoid(g) * softcap(u, CFG.up_cap)
            situ = bf16(situ * gamma) if self.gamma == "situ" else bf16(situ)
            down = bf16(self.expert_input(layer, situ) @ self.w.expert(layer, "w2", e, self.dt).T).to(self.dt)
            out.index_add_(0, rows, down if self.gamma == "situ" else down * gamma)
        return bf16(out)

    # -------------------------------------------------------------- controllers

    def blend(self, layer: int, stream: str, dest: torch.Tensor, message: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        """`rms((1 - tanh(W_f h)) * dest + tanh(W_g h) * message) * norm`,
        `h = W_down [rms(dest), rms(message)]` (BF16)."""
        c = f"layers.{layer}.controllers.{stream}."
        pair = torch.cat([bf16(self.rms(dest)), bf16(self.rms(message))], -1)
        h = bf16(self.linear(pair, self.w[c + "down_weight"]))
        gain = self.linear(h, self.w[c + "gain_weight"])
        forget = self.linear(h, self.w[c + "forget_weight"])
        mixed = (1.0 - torch.tanh(forget)) * dest.to(self.dt) + torch.tanh(gain) * message.to(self.dt)
        return bf16(self.rms(mixed, norm))

    # ------------------------------------------------------------------ forward

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return bf16(self.rms(self.w["embed.weight"][ids], self.w["embed_norm.weight"]))

    def forward(
        self,
        ids: torch.Tensor,
        state: SequenceState,
        embeds: torch.Tensor | None = None,
        logits: str = "all",
    ) -> ForwardOutput:
        """Run the tokens `ids` (or BF16 `embeds`) after the state's prefix and
        advance the state. `logits`: "all", "last" or "none"."""
        x = self.embed(ids.to(self.device)) if embeds is None else bf16(embeds)
        t = x.shape[0]
        positions = torch.arange(state.position, state.position + t, device=self.device)
        w = self.w
        blocks: list[torch.Tensor] = []
        partial = x
        prelude: tuple[list[torch.Tensor], torch.Tensor] | None = None
        bank: tuple[torch.Tensor, torch.Tensor] | None = None
        visits: list[torch.Tensor] = []
        for v, (i, p) in enumerate(CFG.visits):
            looped = p > 0
            if i == CFG.core_start and not looped:
                prelude = (list(blocks), partial)
            elif i == CFG.core_start:
                assert prelude is not None
                bank = (blocks[len(prelude[0]) + 1], partial)
                blocks, partial = list(prelude[0]), prelude[1]
            vs = state.visits[v]
            first = i % CFG.block_size == 0
            is_global = CFG.is_global(i)
            if is_global:
                norms = [w.layer(i, f"{s}_input_norm.weight") for s in ("q", "k", "v")]
            else:
                norms = [w.layer(i, "attn_norm.weight")] * 3

            if i == 0:
                mixes = partial.to(self.dt)[None]
            else:
                mixes = self.attn_res(blocks + [partial], w[f"attn_res.attn_queries.{i - 1}"])
            if not is_global:
                mixes = mixes.expand(3, -1, -1)
            messages = None
            if looped:
                assert bank is not None
                messages = self.attn_res(list(bank), self.message_queries[i - CFG.core_start])
                xq, xk, xv = (
                    self.blend(i, s, mixes[j], messages[j], norms[j]) for j, s in enumerate(("attn", "k", "v"))
                )
            else:
                xq, xk, xv = (bf16(self.rms(mixes[j], norms[j])) for j in range(3))

            attn = self.attention(i, vs, xq, xk, xv, positions)
            attn_out = bf16(self.static_conv(vs, "attn", attn, w.layer(i, "attn_sconv.weight")))
            if first:
                mlp_mix = self.attn_res(blocks + [partial, attn_out], w[f"attn_res.mlp_queries.{i}"])[0]
                blocks = blocks + [partial]
                residual = attn_out.to(self.dt)
            else:
                residual = partial.to(self.dt) + attn_out.to(self.dt)
                mlp_mix = self.attn_res(blocks + [residual], w[f"attn_res.mlp_queries.{i}"])[0]
            mlp_norm = w.layer(i, "mlp_norm.weight")
            if messages is not None:
                mlp_in = self.blend(i, "mlp", mlp_mix, messages[3], mlp_norm)
            else:
                mlp_in = bf16(self.rms(mlp_mix, mlp_norm))
            mlp_out = bf16(self.static_conv(vs, "mlp", self.moe(i, mlp_in), w.layer(i, "mlp_sconv.weight")))
            partial = bf16(residual + mlp_out.to(self.dt))
            visits.append(partial)

        final = self.attn_res(blocks + [partial], w["attn_res.output_query"])[0]
        hidden = bf16(self.rms(final, w["norm.weight"]))
        state.position += t
        out_logits = None
        if logits != "none":
            rows = hidden if logits == "all" else hidden[-1:]
            out_logits = self.unembed(rows)
        return ForwardOutput(visits=visits, hidden=hidden, logits=out_logits)

    def unembed(self, hidden: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        table = self.w["unembed.weight"]
        h = hidden.to(self.dt)
        parts = [h @ table[s : min(s + chunk, CFG.vocab)].to(self.dt).T for s in range(0, CFG.vocab, chunk)]
        return softcap(torch.cat(parts, -1), CFG.logit_cap).float()

    # ------------------------------------------------------------- generation

    def prefill(self, ids: torch.Tensor, state: SequenceState, chunk: int = 512) -> ForwardOutput:
        """Chunked prefill; returns the last chunk's output (logits of its last token)."""
        out = None
        for s in range(0, ids.numel(), chunk):
            out = self.forward(ids[s : s + chunk], state, logits="last")
        assert out is not None
        return out

    def greedy(self, prompt: torch.Tensor, steps: int, chunk: int = 512) -> list[int]:
        state = SequenceState(self.device)
        out = self.prefill(prompt, state, chunk)
        tokens: list[int] = []
        for _ in range(steps):
            token = int(out.logits[-1].argmax())
            tokens.append(token)
            if token == CFG.eos:
                break
            out = self.forward(torch.tensor([token], device=self.device), state, logits="last")
        return tokens
