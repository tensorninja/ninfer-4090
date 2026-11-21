"""FP32 eager oracle for one seven-proposal Inkling DSpark round (vLLM fc144315).

Only the draft checkpoint and three shared tensors are mapped, not the target decoder.
Positions 0..L-1 have verified target taps; the root at L is the next (bonus or
replacement) token. Its target taps do not exist yet. No KV or frontier mutation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from .config import CFG, DEFAULT_CHECKPOINT


def _round(x):
    return x.bfloat16().float()


def _rms(x, gain):
    return _round(
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + CFG.eps) * gain.float()
    )


def _rope(x, positions):
    freq = 1e6 ** (-torch.arange(0, 128, 2, device=x.device, dtype=torch.float32) / 128)
    angle = positions[:, None, None] * freq
    a, b = x.chunk(2, dim=-1)
    return _round(
        torch.cat(
            (a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()), -1
        )
    )


class DraftOracle:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device="cpu"):
        checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        with safe_open(
            checkpoint / "mtp.safetensors", framework="pt", device=str(device)
        ) as f:
            names = f.keys()  # safe_open exposes keys(), not the Mapping iterator.
            self.w = {k: f.get_tensor(k) for k in names}
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        for name in ("embed.weight", "embed_norm.weight", "unembed.weight"):
            key = "model.llm." + name
            with safe_open(
                checkpoint / index[key], framework="pt", device=str(device)
            ) as f:
                self.w[name] = f.get_tensor(key)
        self.alpha = _round(self.w["fuse_weight"].float().softmax(-1))
        # Fold in double, round both results to BF16 *before* recurrent use. Chunking
        # avoids a second FP64-sized copy of the tied-in output head.
        weight = self.w["markov_head.hidden_out.weight"].double()
        bias = self.w["markov_head.hidden_out.bias"].double()
        self.fold = torch.empty((CFG.vocab, 256), dtype=torch.bfloat16, device=device)
        self.fold_bias = torch.empty(CFG.vocab, dtype=torch.bfloat16, device=device)
        for lo in range(0, CFG.vocab, 2048):
            hi = min(lo + 2048, CFG.vocab)
            head = self.w["unembed.weight"][lo:hi].double()
            self.fold[lo:hi] = head @ weight
            self.fold_bias[lo:hi] = head @ bias

    @torch.inference_mode()
    def logits(self, taps, anchor: int, previous_ids=None):
        """taps: BF16 [L,4,2304], in absolute position order. Return BF16 [7,200058].

        By default feed each argmax back. For stochastic replay pass the first six
        actual sampled draft IDs; this fixes the history, not the output logits.
        """
        if (
            taps.dtype != torch.bfloat16
            or taps.ndim != 3
            or taps.shape[1:] != (4, 2304)
            or len(taps) < 1
        ):
            raise ValueError("expected nonempty BF16 [L,4,2304] target taps")
        if not 0 <= anchor < CFG.vocab or (
            previous_ids is not None and len(previous_ids) != 6
        ):
            raise ValueError("invalid anchor or recurrent history")
        taps = taps.to(self.device).float()
        w = self.w
        ctx_pos = torch.arange(len(taps), device=self.device)
        pos = torch.arange(len(taps), len(taps) + 8, device=self.device)
        root = _rms(w["embed.weight"][anchor].float(), w["embed_norm.weight"])
        x = torch.cat((root[None], w["mask_embed"].float().expand(7, -1)))
        for l in range(3):
            pre = f"layers.{l}."

            def lin(v, name, pre=pre):
                return _round(v @ w[pre + name + ".weight"].float().T)

            def norm(v, name, pre=pre):
                return _rms(v, w[pre + name + ".weight"])

            visible = slice(-1024, None) if l != 1 else slice(None)
            ctx = norm((taps[visible] * self.alpha[l, :, None]).sum(1), "dflare_norm")
            kctx = norm(
                lin(ctx, "self_attn.k_proj_ctx").reshape(-1, 8, 128),
                "self_attn.k_norm_ctx",
            )
            kctx = _rope(kctx, ctx_pos[visible])
            vctx = lin(ctx, "self_attn.v_proj_ctx").reshape(-1, 8, 128)
            y = norm(x, "input_layernorm")
            q = _rope(
                norm(lin(y, "self_attn.q_proj").view(8, 24, 128), "self_attn.q_norm"),
                pos,
            )
            k = _rope(
                norm(lin(y, "self_attn.k_proj").view(8, 8, 128), "self_attn.k_norm"),
                pos,
            )
            v = lin(y, "self_attn.v_proj").view(8, 8, 128)
            keys = torch.cat((kctx, k)).repeat_interleave(3, 1)
            vals = torch.cat((vctx, v)).repeat_interleave(3, 1)
            prob = (torch.einsum("qhd,khd->hqk", q, keys) / math.sqrt(128)).softmax(-1)
            attn = _round(torch.einsum("hqk,khd->qhd", prob, vals)).reshape(8, -1)
            x = _round(x + lin(attn, "self_attn.o_proj"))
            y = norm(x, "post_attention_layernorm")
            mlp = _round(
                torch.nn.functional.silu(lin(y, "mlp.gate_proj"))
                * lin(y, "mlp.up_proj")
            )
            x = _round(x + lin(mlp, "mlp.down_proj"))
        hidden = _rms(x[1:], w["norm.weight"])
        f = _rms(
            (taps[-1] * self.alpha[3, :, None]).sum(0),
            w["markov_head.dflare_norm.weight"],
        )
        proj = w["markov_head.rnn_proj.weight"].float()
        ctx = (
            torch.cat((hidden, f.expand_as(hidden)), -1) @ proj[:, 512:].T
            + w["markov_head.rnn_proj.bias"].float()
        )
        base = torch.cat(
            [
                _round(hidden @ rows.float().T)
                for rows in w["unembed.weight"][: CFG.vocab].split(4096)
            ],
            -1,
        )
        state = torch.zeros(256, device=self.device)
        prev = anchor
        logits = []
        for i in range(7):
            emb = w["markov_head.markov_w1.weight"][prev].float()
            gate, cand, out = _round(
                ctx[i] + proj[:, :512] @ torch.cat((state, emb))
            ).chunk(3)
            gate = _round(gate.sigmoid())
            state = _round(
                _round(gate * state) + _round(_round(1 - gate) * _round(cand.tanh()))
            )
            delta = _round(
                self.fold.float() @ _round(out.tanh()) + self.fold_bias.float()
            )
            result = (30 * (_round(base[i] + delta) / 30).tanh()).bfloat16()
            logits.append(result)
            if i < 6:
                prev = result.argmax() if previous_ids is None else previous_ids[i]
        return torch.stack(logits)


def main():
    """Extract taps and golden logits from an existing target fixture (no target GPU load)."""
    import argparse

    from safetensors.torch import load_file, save_file

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("target_fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    data = load_file(args.target_fixture)
    taps = torch.stack([data["visits"][i] for i in (4, 22, 40)] + [data["hidden"]], 1)
    anchor = data["logits"][-1].argmax().reshape(1)
    logits = DraftOracle(args.checkpoint).logits(taps, int(anchor.item()))
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "taps": taps,
            "anchor": anchor,
            "logits": logits,
            "predictions": logits.argmax(1),
        },
        args.output / args.target_fixture.name,
    )
    # Bench input uses four contiguous visit slabs, as provided by the runtime.
    taps.transpose(0, 1).contiguous().view(torch.uint16).numpy().tofile(
        args.output / "taps.bin"
    )
    print(f"anchor={anchor.item()} proposals={logits.argmax(1).tolist()}")


if __name__ == "__main__":
    main()
