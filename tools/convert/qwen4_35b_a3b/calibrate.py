"""Collect per-column activation importance for the Qwen4-35B-A3B converter.

Canonical invocation (pinned Qwen4 environment, repository root, under the GPU lock)::

    PYTHONPATH=. /volume/venvs/qwen4-ref/bin/python -m tools.convert.qwen4_35b_a3b.calibrate \
      --model /volume/models/Qwen4-35B-A3B \
      --corpus /volume/models/calibration/qwen3_8_27b/corpus-20261112.jsonl \
      --out /volume/models/calibration/qwen4_35b_a3b/importance-20261207.safetensors

The windows are the calibration half of
``tools.convert.qwen3_8_27b.calibrate.load_corpus``, rendered with the
checkpoint's compatibility chat template, so the held-out windows that
``tools/parity/qwen4_35b_a3b`` scores are never seen. The BF16 U1 oracle modules
(``tools/reference/qwen4_35b_a3b``) run layer-streamed over those windows, then
the final mixer and the MTP layer as ``score.stream`` runs them.

For every importance-weighted object the file stores the mean squared input
activation of each input column, ``float32[K]``, keyed by the artifact object
name. The stacked routed experts store one row per expert, ``float32[256,K]``:

- ``moe/routed_gate_up`` reads the tokens routed to that expert, and
  ``moe/routed_down`` that expert's SwiGLU output. Each routed token is weighted
  by the square of its renormalized top-8 weight, the factor that scales the
  expert's output, so the weighted mean is proportional to the expected squared
  output error a column's quantization error causes.
- An expert routed fewer than ``MIN_EXPERT_TOKENS`` tokens takes the layer's
  pooled statistics: the all-token MoE input for gate/up, and every expert's
  weighted SwiGLU output for down.

The token embedding is a lookup and Vision sees no text calibration, so both keep
equal column weights; the n-gram table is a row-record table, equal by contract.
The file metadata carries the corpus manifest and the expert routing counts.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tools.convert.common.inventory import ROW_SPLIT_LAYOUT, SUPERBLOCK_LAYOUT
from tools.convert.common.quantize import pick_device
from tools.convert.common.recipe import expression_sources
from tools.convert.qwen3_8_27b import calibrate as corpus_split

from . import inventory, recipe
from .quality import _oracle


FORMAT = corpus_split.FORMAT
EXPERTS = 256
MIN_EXPERT_TOKENS = 256
ROUTER_WEIGHTING = "renormalized top-8 weight squared"
_QUANTIZED = (inventory.NL4, inventory.Q4, inventory.Q5, inventory.Q6, inventory.W8)
_EXPERT_SOURCES = {"routed_gate_up": "experts.gate_up_proj", "routed_down": "experts.down_proj"}


def _expert_object(name: str) -> str | None:
    tail = name.rpartition("/")[2]
    return tail if tail in _EXPERT_SOURCES else None


def importance_shapes() -> dict[str, tuple[int, ...]]:
    """Every object the converter weights by calibration, with its importance shape."""

    shapes: dict[str, tuple[int, ...]] = {}
    for spec in inventory.TEXT_CORE_TENSOR_SPECS + inventory.MTP_TENSOR_SPECS:
        if (
            spec.format not in _QUANTIZED
            or spec.layout not in (ROW_SPLIT_LAYOUT, SUPERBLOCK_LAYOUT)
            or spec.name == "text/token_embedding"
        ):
            continue
        k = spec.shape[1]
        shapes[spec.name] = (EXPERTS, k) if _expert_object(spec.name) else (k,)
    return shapes


def _source_names(name: str) -> list[str]:
    expression = recipe.DEVICE_RECIPES_BY_NAME[name].expression
    return list(dict.fromkeys(s.name for s in expression_sources(expression)))


class _Moments:
    """Running column sums of squared activations, keyed by checkpoint weight name."""

    def __init__(self) -> None:
        self.sums: dict[str, torch.Tensor] = {}
        self.rows: dict[str, int] = {}

    def add(self, key: str, activations: torch.Tensor) -> None:
        flat = activations.reshape(-1, activations.shape[-1]).float()
        total = flat.square().sum(dim=0, dtype=torch.float64)
        self.sums[key] = self.sums[key] + total if key in self.sums else total
        self.rows[key] = self.rows.get(key, 0) + flat.shape[0]

    def mean(self, key: str) -> torch.Tensor:
        return self.sums[key] / self.rows[key]


class _ExpertMoments:
    """Per-expert router-weighted sums for one stacked expert module."""

    def __init__(self, hidden: int, intermediate: int, device: torch.device) -> None:
        f64 = dict(dtype=torch.float64, device=device)
        self.inputs = torch.zeros(EXPERTS, hidden, **f64)
        self.middles = torch.zeros(EXPERTS, intermediate, **f64)
        self.weights = torch.zeros(EXPERTS, **f64)
        self.tokens = torch.zeros(EXPERTS, dtype=torch.int64, device=device)

    def add(self, expert: int, x: torch.Tensor, middle: torch.Tensor, p: torch.Tensor) -> None:
        w = p.double().square()
        self.inputs[expert] += (x.float().square().double() * w[:, None]).sum(dim=0)
        self.middles[expert] += (middle.float().square().double() * w[:, None]).sum(dim=0)
        self.weights[expert] += w.sum()
        self.tokens[expert] += x.shape[0]


def _record_experts(experts: torch.nn.Module, moments: _ExpertMoments) -> None:
    """Replace the eager expert loop with the same loop that also records its inputs.

    The arithmetic is ``Qwen4MoeTextExperts.forward`` of the pinned Transformers
    modeling file (``score.HF_PIN``), unchanged.
    """

    def forward(hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=experts.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == experts.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, experts.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = experts.act_fn(gate) * up
            routing = top_k_weights[token_idx, top_k_pos]
            moments.add(int(expert_idx), current_state, current_hidden_states, routing)
            current_hidden_states = F.linear(current_hidden_states, experts.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * routing[:, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states

    experts.forward = forward


class _Recorder:
    """Attach input recorders to the linear layers and experts whose weights are weighted."""

    def __init__(self, wanted: set[str], device: torch.device) -> None:
        self.wanted = wanted
        self.device = device
        self.linear = _Moments()
        self.experts: dict[str, _ExpertMoments] = {}

    def attach(self, module: torch.nn.Module, prefix: str) -> list:
        """Record ``module``'s weighted inputs; returns the handles ``detach`` takes."""

        hooks = []
        for name, child in module.named_modules():
            path = f"{prefix}.{name}" if name else prefix
            if isinstance(child, torch.nn.Linear) and f"{path}.weight" in self.wanted:
                key = f"{path}.weight"
                hooks.append(child.register_forward_pre_hook(
                    lambda _m, args, key=key: self.linear.add(key, args[0])
                ))
            elif hasattr(child, "gate_up_proj") and f"{path}.gate_up_proj" in self.wanted:
                moments = _ExpertMoments(
                    child.hidden_dim, child.intermediate_dim, self.device
                )
                self.experts[path] = moments
                _record_experts(child, moments)
                hooks.append(child)
        return hooks

    @staticmethod
    def detach(hooks: list) -> None:
        """Remove the hooks and the expert forwards, whose closures would keep a layer alive."""

        for hook in hooks:
            if isinstance(hook, torch.nn.Module):
                del hook.forward
            else:
                hook.remove()

    def expert_importance(
        self, name: str, sources: list[str]
    ) -> tuple[torch.Tensor, dict[str, object]]:
        (source,) = sources
        prefix = source.rpartition(".experts.")[0]
        moments = self.experts[prefix + ".experts"]
        tokens = moments.tokens.cpu()
        if _expert_object(name) == "routed_gate_up":
            per_expert, pooled = moments.inputs, self.linear.mean(
                prefix + ".shared_expert.gate_proj.weight"
            )
        else:
            per_expert = moments.middles
            pooled = per_expert.sum(dim=0) / moments.weights.sum()
        mean = per_expert / moments.weights.clamp(min=1e-300)[:, None]
        fallback = tokens < MIN_EXPERT_TOKENS
        mean[fallback.to(mean.device)] = pooled
        stats = {
            "fallback_experts": int(fallback.sum()),
            "min_tokens": int(tokens.min()),
            "median_tokens": int(tokens.median()),
            "max_tokens": int(tokens.max()),
        }
        return mean, stats

    def importance(self) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        vectors: dict[str, torch.Tensor] = {}
        experts: dict[str, object] = {}
        divergence = 0.0
        for name, shape in importance_shapes().items():
            sources = _source_names(name)
            if _expert_object(name):
                value, experts[name] = self.expert_importance(name, sources)
            else:
                sums = sum(self.linear.sums[s] for s in sources)
                value = sums / sum(self.linear.rows[s] for s in sources)
                for s in sources:
                    gap = (self.linear.mean(s) - value).abs().max() / value.abs().max()
                    divergence = max(divergence, float(gap))
            if tuple(value.shape) != shape:
                raise ValueError(f"{name}: importance {tuple(value.shape)} != {shape}")
            vectors[name] = value.float().cpu().contiguous()
        summary = {
            "router_weighting": ROUTER_WEIGHTING,
            "min_expert_tokens": MIN_EXPERT_TOKENS,
            "fallback_experts": sum(e["fallback_experts"] for e in experts.values()),
            "expert_objects": experts,
            "max_shared_input_divergence": divergence,
        }
        return vectors, summary


@torch.inference_mode()
def collect_importance(
    model_dir: Path, windows: torch.Tensor, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """BF16 layer-streamed forward over ``windows`` recording every weighted input."""

    score, checkpoint = _oracle()
    q = score.q
    wanted = {s for name in importance_shapes() for s in _source_names(name)}
    recorder = _Recorder(wanted, device)
    c = score.config(model_dir, len(inventory.TEXT_LAYERS))
    bf16 = checkpoint.Checkpoint(model_dir, torch.bfloat16)
    rotary = q.Qwen4MoeTextRotaryEmbedding(c).to(device)
    ids = [window[None].long() for window in windows]

    embed = score.build(bf16, score.TEXT + ".embed_tokens", torch.nn.Embedding,
                        c.vocab_size, c.hidden_size)
    embs = [embed(x.to(device)).cpu() for x in ids]
    del embed
    hs = [e.repeat(1, 1, c.hc_count) for e in embs]
    for i in range(c.num_hidden_layers):
        started = time.perf_counter()
        prefix = f"{score.TEXT}.layers.{i}"
        layer = score.build(bf16, prefix, q.Qwen4MoeTextDecoderLayer, c, i)
        hooks = recorder.attach(layer, prefix)
        for j, x in enumerate(ids):
            x = x.to(device)
            inputs = score.decoder_inputs(c, rotary, embs[j].to(device), x)
            hs[j] = layer(hs[j].to(device), **inputs).cpu()
            del inputs
        recorder.detach(hooks)
        del layer, hooks
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps({"layer": i, "seconds": round(time.perf_counter() - started, 1)}),
              flush=True)

    # The final mixer feeds the output head; the MTP layer continues from the
    # pre-mixer streams exactly as ``score.stream`` runs it.
    draft = copy.deepcopy(c)
    draft.layer_types = c.mtp_layer_types
    draft.num_hidden_layers = 1
    draft.ple_layer_ids = []
    modules = {
        score.TEXT + ".hyper_connection_mixer": score.build(
            bf16, score.TEXT + ".hyper_connection_mixer", q.Qwen4MoeTextGatedResidual, c,
            use_combine=False),
        "mtp": score.build(bf16, "mtp", score.DraftStem, draft),
        "mtp.layers.0": score.build(bf16, "mtp.layers.0", q.Qwen4MoeTextDecoderLayer, draft, 0),
        "mtp.hyper_connection_mixer": score.build(
            bf16, "mtp.hyper_connection_mixer", q.Qwen4MoeTextGatedResidual, draft,
            use_combine=False),
    }
    for prefix, module in modules.items():
        recorder.attach(module, prefix)
    mixer, stem, mtp_layer, mtp_mixer = modules.values()
    for j, x in enumerate(ids):
        x = x.to(device)
        h = hs[j].to(device)
        recorder.linear.add("lm_head.weight", mixer(h))
        e = embs[j].to(device)
        dh = stem(e[:, 1:], h[:, :-1])
        dh = mtp_layer(dh, **score.decoder_inputs(draft, rotary, e[:, 1:], x[:, 1:]))
        mtp_mixer(dh)
    return recorder.importance()


def load_importance(path: str | Path) -> corpus_split.Importance:
    """Load and validate a calibration file against the registered inventory."""

    file = Path(path)
    expected = importance_shapes()
    with safe_open(str(file), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError(f"{file}: not a {FORMAT} importance file")
        names = set(handle.keys())
        if names != set(expected):
            missing = sorted(set(expected) - names)[:3]
            extra = sorted(names - set(expected))[:3]
            raise ValueError(f"{file}: importance objects differ (missing {missing}, extra {extra})")
        vectors = {name: handle.get_tensor(name) for name in expected}
    for name, vector in vectors.items():
        if vector.dtype != torch.float32 or tuple(vector.shape) != expected[name]:
            raise ValueError(f"{file}: {name} must be float32{list(expected[name])}")
        if not bool(torch.isfinite(vector).all()) or bool((vector < 0).any()):
            raise ValueError(f"{file}: {name} must be finite and nonnegative")
    return corpus_split.Importance(
        vectors=vectors,
        manifest=json.loads(metadata["manifest"]),
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )


def calibrate(
    model_dir: Path,
    corpus_path: Path,
    out_path: Path,
    *,
    calibration_windows: int = corpus_split.CALIBRATION_WINDOWS,
    device: str = "cuda",
) -> Path:
    started = time.perf_counter()
    resolved = pick_device(device)
    corpus = corpus_split.load_corpus(
        corpus_path, model_dir / "tokenizer-compat", calibration_windows=calibration_windows
    )
    windows = torch.cat([corpus.calibration[d] for d in sorted(corpus.calibration)])
    print(json.dumps(corpus.manifest, indent=2), flush=True)
    importance, summary = collect_importance(model_dir, windows, resolved)
    manifest = dict(corpus.manifest)
    manifest["model"] = str(Path(model_dir).resolve())
    manifest["reference"] = "tools/reference/qwen4_35b_a3b BF16, layer-streamed"
    manifest["calibration"] = summary
    manifest["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_split.write_importance(out_path, importance, manifest)
    print(json.dumps({k: v for k, v in summary.items() if k != "expert_objects"}), flush=True)
    print(f"wrote {len(importance)} importance objects to {out_path}", flush=True)
    return out_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--calibration-windows", type=int, default=corpus_split.CALIBRATION_WINDOWS,
        help="calibration windows per domain (default: the calibrate.py split)",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    calibrate(args.model, args.corpus, args.out,
              calibration_windows=args.calibration_windows, device=args.device)


if __name__ == "__main__":
    main()
