"""Independent FP32 oracle for the Muse Glimmer 1.5 30B DFlash-2 drafter (the "assistant").

Written from the DFlash-2 mathematics of the checkpoint (`Muse-Glimmer-1.5-30B-INT4-assistant`,
`config.json`, `packed_quant_config.json`) and llama.cpp's DFlash2 graph and selector walk
(`src/models/dflash2.cpp`, `common/speculative.cpp`), with no Transformers import and no NInfer
code. Every value is evaluated in FP32 from the exact trained BF16 weights (fractional_q4 decoded
per `quant.decode_weight`); activations, K/V and logits are not quantized (W4A16 drafter):

    feat_p  = concat_i(target residual after layer i at p), i in (1, 13, 25, 37, 49)
    ctx_p   = rmsnorm(fc feat_p) * w_hidden_norm                     eps 1e-5 everywhere
    per layer l: K_p = rope(rmsnorm_head(ctx_p W_k) * w_k_norm, p), V_p = ctx_p W_v
    block   = raw target embedding rows of [anchor, MASK * 15] at positions L .. L+15
              (the target's weightless embedding norm is not applied)
    layer:  n = rmsnorm(x) * w_in;  c = n W_attn_conv  -> [2 sides, 2 taps, 416 groups]
            a = conv(n, c[0], base_attn[0])            two-tap block-local causal, tap 0 = row t
            q = rope(rmsnorm_head(a W_q) w_qn), k = rope(rmsnorm_head(a W_k) w_kn), v = a W_v
            o = attention over context K/V and the block's own k/v, non-causal, admitted
                while |p_q - p_k| < 2048, GQA 32/8, scale 1/sqrt(128)
            x = x + conv(o W_o, c[1], base_attn[1])
            n = rmsnorm(x) * w_post; same with the MLP conv around silu(n W_g) * (n W_u) W_d
    h       = rmsnorm(x) * w_norm, rows 1..15
    logits  = h W_head^T  (the target head, raw: output multiplier 1, no softcap)
    select  = greedy walk over each row's top-16 logits:
              score_j(k) = logit_j(c_jk) + S[c_jk] . (P[prev_j] * (W_h h_j)), prev_1 = anchor

The norm is the plain multiplicative RMSNorm (all weights positive, HF
`MuseGlimmerAssistantRMSNorm`), not the target's centered `1 + w` form.

Commands (run under `flock /tmp/gpu-big.lock`):

    # 1. target taps and greedy targets of a token sequence (teacher-forced, one forward)
    python -m tools.reference.muse_glimmer_1_5_30b.dflash2 capture --ids ids.json --out run.pt
    # or render a prompt and decode `--steps` greedy tokens with the target oracle
    python -m tools.reference.muse_glimmer_1_5_30b.dflash2 capture --prompt "..." --steps 128 --out run.pt
    # 2. greedy-acceptance simulation of every K over the generated span
    python -m tools.reference.muse_glimmer_1_5_30b.dflash2 simulate --run run.pt [--logits raw|target]
    # 3. one proposal from saved features (oracle taps or BF16 taps dumped by NInfer)
    python -m tools.reference.muse_glimmer_1_5_30b.dflash2 propose --features f.pt --out p.pt

`ids.json` is `{"ids": [...], "prompt_length": P}`; a features file is a `torch.save` dict
`{"features": [T, 33280], "positions": [T], "anchor": int}`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import quant
from .config import CFG, DEFAULT_CHECKPOINT

DEFAULT_ASSISTANT = Path("/volume/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-assistant")

HIDDEN = 6656
INTERMEDIATE = 19968
LAYERS = 5
QUERY_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
WINDOW = 2048  # a block query at p admits a key at k while |p - k| < WINDOW
ROPE_THETA = 500000.0
EPSILON = 1.0e-5
BLOCK = 16
MASK_TOKEN = 201818
CONV_TAPS = 2
CONV_GROUP = 16
CONV_GROUPS = HIDDEN // CONV_GROUP
SELECTOR_TOP_K = 16
SELECTOR_RANK = 256
TARGET_LAYERS = (1, 13, 25, 37, 49)
FEATURE_ROWS = len(TARGET_LAYERS) * HIDDEN
VOCAB = CFG.vocab
QUANTIZED = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def check_assistant_config(assistant: Path) -> None:
    config = json.loads((assistant / "config.json").read_text())
    dflash = config["dflash_config"]
    expected = {
        "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "num_hidden_layers": LAYERS,
        "num_attention_heads": QUERY_HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "rms_norm_eps": EPSILON, "sliding_window": WINDOW, "vocab_size": VOCAB,
    }
    wrong = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
    if config["rope_parameters"]["rope_theta"] != ROPE_THETA:
        wrong["rope_theta"] = config["rope_parameters"]["rope_theta"]
    for k, v in {"block_size": BLOCK, "mask_token_id": MASK_TOKEN, "target_layer_ids": list(TARGET_LAYERS),
                 "conv_kernel_size": CONV_TAPS, "conv_group_size": CONV_GROUP,
                 "selector_rank": SELECTOR_RANK, "selector_top_k": SELECTOR_TOP_K}.items():
        if dflash.get(k) != v:
            wrong[k] = (dflash.get(k), v)
    if wrong:
        raise ValueError(f"{assistant} differs from the reference constants: {wrong}")


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPSILON) * weight


def rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE, theta 5e5, angles in FP64. x: [T, heads, 128]."""
    half = HEAD_DIM // 2
    inv = 1.0 / (ROPE_THETA ** (torch.arange(half, dtype=torch.float64, device=x.device) * 2 / HEAD_DIM))
    angle = positions.to(device=x.device, dtype=torch.float64)[:, None] * inv[None, :]
    cos = torch.cos(angle).float()[:, None, :]
    sin = torch.sin(angle).float()[:, None, :]
    first, second = x[..., :half], x[..., half:]
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def block_convolution(hidden: torch.Tensor, dynamic: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """hidden [N, B, H] (N blocks of B rows); dynamic [N, B, taps, groups]; base [taps, H].

    out[t, c] = sum_o (base[o, c] + dynamic[t, o, c // 16]) * hidden[t - o, c], rows before the
    block start are zero."""
    rows = hidden.shape[1]
    out = torch.zeros_like(hidden)
    for offset in range(min(CONV_TAPS, rows)):
        coefficient = base[offset] + dynamic[:, :, offset, :].repeat_interleave(CONV_GROUP, dim=-1)
        shifted = torch.zeros_like(hidden)
        shifted[:, offset:] = hidden[:, : rows - offset]
        out = out + coefficient * shifted
    return out


@dataclass
class Proposal:
    drafts: list[int]          # block - 1 selected tokens
    hidden: torch.Tensor       # [block - 1, H] final-norm hidden of rows 1..block-1
    candidates: torch.Tensor   # [block - 1, 16] top-16 token ids per row (descending logit)
    unary: torch.Tensor        # [block - 1, 16] their logits
    scores: torch.Tensor       # [block - 1, 16] selector scores of the walk
    logits: torch.Tensor | None = None  # [block - 1, vocab] when requested


class Drafter:
    """The assistant's weights (exact BF16, widened per use) plus the target's embedding and head."""

    HEAD_ROWS = 32768

    def __init__(self, assistant: Path = DEFAULT_ASSISTANT, target: Path = DEFAULT_CHECKPOINT, device: str = "cuda"):
        from safetensors import safe_open

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        check_assistant_config(assistant)
        self.device = torch.device(device)
        with safe_open(str(assistant / "model.safetensors"), "pt", device=str(self.device)) as f:
            def bf16(name: str) -> torch.Tensor:
                t = f.get_tensor(name)
                if t.dtype != torch.bfloat16:
                    raise TypeError(f"{name}: {t.dtype}")
                return t

            def q4(name: str) -> torch.Tensor:
                parts = [f.get_tensor(f"{name}.weight_{p}") for p in ("packed", "scale", "offset")]
                return quant.decode_weight(*parts, CFG.weight_group)

            self.fc = q4("fc")
            self.hidden_norm = bf16("hidden_norm.weight").float()
            self.norm = bf16("norm.weight").float()
            self.layers = []
            for i in range(LAYERS):
                p = f"layers.{i}."
                layer = {n: q4(p + ("self_attn." if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp.") + n)
                         for n in QUANTIZED}
                layer.update(
                    input_norm=bf16(p + "input_layernorm.weight").float(),
                    post_norm=bf16(p + "post_attention_layernorm.weight").float(),
                    q_norm=bf16(p + "self_attn.q_norm.weight").float(),
                    k_norm=bf16(p + "self_attn.k_norm.weight").float(),
                    attention_base=bf16(p + "attention_conv.base_kernel").float(),
                    attention_projection=bf16(p + "attention_conv.kernel_projection.weight"),
                    mlp_base=bf16(p + "mlp_conv.base_kernel").float(),
                    mlp_projection=bf16(p + "mlp_conv.kernel_projection.weight"),
                )
                self.layers.append(layer)
            self.hidden_projection = bf16("candidate_selector.hidden_projection.weight").float()
            self.predecessor = bf16("candidate_selector.predecessor_codebook")
            self.successor = bf16("candidate_selector.successor_codebook")
        index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]

        def target_packed(name: str) -> tuple[torch.Tensor, ...]:
            out = []
            for part in ("packed", "scale", "offset"):
                key = f"{name}.weight_{part}"
                with safe_open(str(target / index[key]), "pt", device=str(self.device)) as f:
                    out.append(f.get_tensor(key))
            return tuple(out)

        self._embedding = target_packed("model.language_model.embed_tokens")
        head = target_packed("lm_head")
        self.head = torch.cat([quant.decode_weight(*(t[b : b + 16384] for t in head), CFG.weight_group)
                               for b in range(0, VOCAB, 16384)])
        del head

    @staticmethod
    def linear(x: torch.Tensor, w: torch.Tensor, rows: int = 8192) -> torch.Tensor:
        """x [T, K] FP32 times the exact BF16 weight w [N, K]^T, widened `rows` rows at a time."""
        if w.shape[0] <= rows:
            return x @ w.float().T
        return torch.cat([x @ w[b : b + rows].float().T for b in range(0, w.shape[0], rows)], dim=-1)

    def embedding_rows(self, ids: torch.Tensor) -> torch.Tensor:
        packed, scale, offset = self._embedding
        ids = ids.to(packed.device)
        return quant.decode_weight(packed[ids], scale[ids], offset[ids], CFG.weight_group).float()

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        z = torch.empty(hidden.shape[0], VOCAB, device=self.device)
        for b in range(0, VOCAB, self.HEAD_ROWS):
            z[:, b : b + self.HEAD_ROWS] = hidden @ self.head[b : b + self.HEAD_ROWS].float().T
        return z

    # ------------------------------------------------------------------ context

    def context(self, features: torch.Tensor, positions: torch.Tensor, rows: int = 1024
                ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per layer context (K, V) `[T, 8, 128]` FP32 of every captured position."""
        out = [([], []) for _ in self.layers]
        for b in range(0, features.shape[0], rows):
            f = features[b : b + rows].to(self.device, torch.float32)
            ctx = rmsnorm(self.linear(f, self.fc), self.hidden_norm)
            for (keys, values), layer in zip(out, self.layers):
                k = self.linear(ctx, layer["k_proj"]).view(-1, KV_HEADS, HEAD_DIM)
                keys.append(rope(rmsnorm(k, layer["k_norm"]), positions[b : b + rows]))
                values.append(self.linear(ctx, layer["v_proj"]).view(-1, KV_HEADS, HEAD_DIM))
        return [(torch.cat(k), torch.cat(v)) for k, v in out]

    # ------------------------------------------------------------------ block

    def propose(self, contexts: list[tuple[torch.Tensor, torch.Tensor]], context_positions: torch.Tensor,
                anchors: list[tuple[int, int]], block: int = BLOCK, keep_logits: bool = False,
                logits_mode: str = "raw") -> list[Proposal]:
        """Proposals for blocks `anchors = [(anchor_token, L)]`: rows at positions L .. L+block-1
        attend the context positions in `context_positions` below L (and within the window)."""
        n = len(anchors)
        device = self.device
        context_positions = context_positions.to(device)
        ids = torch.tensor([[a] + [MASK_TOKEN] * (block - 1) for a, _ in anchors], device=device)
        positions = torch.tensor([[L + j for j in range(block)] for _, L in anchors], device=device)
        x = self.embedding_rows(ids.flatten()).view(n, block, HIDDEN)
        group = QUERY_HEADS // KV_HEADS
        for layer, (ck, cv) in zip(self.layers, contexts):
            h = rmsnorm(x, layer["input_norm"])
            dyn = self.linear(h.view(n * block, HIDDEN), layer["attention_projection"]).view(n, block, 2, CONV_TAPS, CONV_GROUPS)
            a = block_convolution(h, dyn[:, :, 0], layer["attention_base"][0]).view(n * block, HIDDEN)
            q = rope(rmsnorm(self.linear(a, layer["q_proj"]).view(-1, QUERY_HEADS, HEAD_DIM), layer["q_norm"]),
                     positions.flatten()).view(n, block, QUERY_HEADS, HEAD_DIM)
            k = rope(rmsnorm(self.linear(a, layer["k_proj"]).view(-1, KV_HEADS, HEAD_DIM), layer["k_norm"]),
                     positions.flatten()).view(n, block, KV_HEADS, HEAD_DIM)
            v = self.linear(a, layer["v_proj"]).view(n, block, KV_HEADS, HEAD_DIM)
            o = torch.empty(n, block, QUERY_HEADS * HEAD_DIM, device=device)
            for i, (_, L) in enumerate(anchors):
                keep = (context_positions < L) & (context_positions > L + block - 1 - WINDOW)
                kp = torch.cat((context_positions[keep], positions[i]))
                kk = torch.cat((ck[keep], k[i])).repeat_interleave(group, dim=1)
                vv = torch.cat((cv[keep], v[i])).repeat_interleave(group, dim=1)
                s = torch.einsum("qhd,khd->hqk", q[i], kk) / HEAD_DIM**0.5
                far = (kp[None, :] - positions[i][:, None]).abs() >= WINDOW
                s = s.masked_fill(far[None], float("-inf"))
                o[i] = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vv).reshape(block, -1)
            projected = self.linear(o.view(n * block, -1), layer["o_proj"]).view(n, block, HIDDEN)
            x = x + block_convolution(projected, dyn[:, :, 1], layer["attention_base"][1])

            h = rmsnorm(x, layer["post_norm"])
            dyn = self.linear(h.view(n * block, HIDDEN), layer["mlp_projection"]).view(n, block, 2, CONV_TAPS, CONV_GROUPS)
            m = block_convolution(h, dyn[:, :, 0], layer["mlp_base"][0]).view(n * block, HIDDEN)
            m = self.linear(F.silu(self.linear(m, layer["gate_proj"])) * self.linear(m, layer["up_proj"]), layer["down_proj"])
            x = x + block_convolution(m.view(n, block, HIDDEN), dyn[:, :, 1], layer["mlp_base"][1])
        hidden = rmsnorm(x, self.norm)[:, 1:]
        out = []
        for i, (anchor, _) in enumerate(anchors):
            z = self.logits(hidden[i])
            if logits_mode == "target":  # the target's own head transform, for comparison only
                z = torch.tanh(z * CFG.output_multiplier / CFG.softcap) * CFG.softcap
            drafts, candidates, unary, scores = self.select(hidden[i], z, anchor)
            out.append(Proposal(drafts, hidden[i], candidates, unary, scores, z if keep_logits else None))
        return out

    def select(self, hidden: torch.Tensor, logits: torch.Tensor, anchor: int):
        unary, candidates = torch.topk(logits, SELECTOR_TOP_K, dim=-1)
        projected = hidden @ self.hidden_projection.T
        previous, path, scores = anchor, [], []
        for j in range(hidden.shape[0]):
            pair = self.predecessor[previous].float() * projected[j]
            s = unary[j] + self.successor[candidates[j]].float() @ pair
            scores.append(s)
            previous = int(candidates[j, int(torch.argmax(s))])
            path.append(previous)
        return path, candidates, unary, torch.stack(scores)


# ---------------------------------------------------------------------- target side


def capture(ids: list[int] | None, prompt: str | None, steps: int, effort: str, out: Path) -> None:
    """Target taps (FP32 oracle, trained profile) and argmax targets of one sequence."""
    from .cli import render
    from .model import Oracle, State
    from .weights import Weights

    weights = Weights(DEFAULT_CHECKPOINT, resident=True)
    oracle = Oracle(weights, "trained", "fp32")
    taps = tuple(i + 1 for i in TARGET_LAYERS)  # Output.layers[0] is the embedding output
    start = time.time()
    state = State()
    if ids is None:
        _, ids = render(DEFAULT_CHECKPOINT, prompt, effort)
        prompt_length = len(ids)
        chunks = [torch.tensor(ids)]
    else:
        prompt_length = ids["prompt_length"]
        chunks = [torch.tensor(ids["ids"])]
        ids = ids["ids"]
        steps = 0
    features, argmax = [], []
    sequence = list(ids)
    for step in range(steps + 1):
        o = oracle.forward([chunks[-1]], [state], capture=(0,))[0]
        features.append(torch.cat([o.layers[t] for t in taps], dim=-1).to(torch.float32))
        best = oracle.logits(o.hidden).argmax(-1).cpu()
        argmax.append(best)
        if step < steps:
            token = int(best[-1])
            sequence.append(token)
            chunks.append(torch.tensor([token]))
            if token in CFG.eos:
                break
    torch.save({"ids": torch.tensor(sequence), "prompt_length": prompt_length,
                "features": torch.cat(features), "argmax": torch.cat(argmax)[: len(sequence)]}, out)
    print(f"captured {len(sequence)} positions ({prompt_length} prompt) in {time.time() - start:.0f}s -> {out}")


def simulate(drafter: Drafter, run: dict, block: int, batch: int, logits_mode: str) -> dict:
    """Greedy acceptance of every K = 1..block-1 over the run's continuation.

    At anchor position L the drafts d_j (j = 1..) are checked against the target argmax y at
    position L+j-1, which is the token the verify column j-1 emits; the sequence itself must also
    follow that argmax so the next column's context equals the drafted prefix."""
    ids, y = run["ids"].tolist(), run["argmax"].tolist()
    T, P = len(ids), int(run["prompt_length"])
    positions = torch.arange(T)
    contexts = drafter.context(run["features"], positions)
    anchors = list(range(P, T - 1))
    accepted = {}
    for b in range(0, len(anchors), batch):
        chunk = anchors[b : b + batch]
        for L, p in zip(chunk, drafter.propose(contexts, positions, [(ids[L], L) for L in chunk], block,
                                               logits_mode=logits_mode)):
            a = 0
            while a < len(p.drafts) and L + a + 1 < T and p.drafts[a] == y[L + a] and ids[L + a + 1] == y[L + a]:
                a += 1
            accepted[L] = a
    result = {"positions": T - P, "acceptance_by_depth": [], "per_k": {}}
    depth = [sum(1 for a in accepted.values() if a >= j) / len(accepted) for j in range(1, block)]
    result["acceptance_by_depth"] = [round(d, 4) for d in depth]
    for K in range(1, block):
        L, rounds, tokens = P, 0, 0
        while L < T - 1:
            a = min(accepted[L], K, T - 2 - L)
            rounds += 1
            tokens += a + 1
            L += a + 1
        result["per_k"][K] = round(tokens / rounds, 3)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.reference.muse_glimmer_1_5_30b.dflash2",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("capture", "simulate", "propose"))
    parser.add_argument("--assistant", type=Path, default=DEFAULT_ASSISTANT)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--run", type=Path, action="append")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--logits", choices=("raw", "target"), default="raw")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "capture":
        if (args.ids is None) == (args.prompt is None):
            parser.error("capture needs exactly one of --ids and --prompt")
        ids = json.loads(args.ids.read_text()) if args.ids else None
        capture(ids, args.prompt, args.steps, args.effort, args.out)
        return
    drafter = Drafter(args.assistant)
    if args.command == "simulate":
        for path in args.run:
            print(json.dumps({"run": str(path), **simulate(drafter, torch.load(path), args.block, args.batch, args.logits)}))
        return
    captured = torch.load(args.features)
    positions = captured["positions"].to(torch.int64)
    contexts = drafter.context(captured["features"], positions)
    L = int(positions[-1]) + 1 if positions.numel() else 0
    p = drafter.propose(contexts, positions, [(int(captured["anchor"]), L)], args.block, keep_logits=True,
                        logits_mode=args.logits)[0]
    if args.out:
        torch.save({"drafts": p.drafts, "hidden": p.hidden.cpu(), "candidates": p.candidates.cpu(),
                    "unary": p.unary.cpu(), "scores": p.scores.cpu(), "logits": p.logits.cpu()}, args.out)
    print(json.dumps({"drafts": p.drafts}))


if __name__ == "__main__":
    main()
