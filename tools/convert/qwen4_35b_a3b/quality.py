"""Select the Qwen4 PLE table format and HC precision against the unquantized checkpoint forward.

This measures two storage choices, each in isolation: every other tensor stays BF16. It does
not qualify the artifact: the routed experts, the W8 dense objects and the Q6 head are scored
only by the whole-artifact arms of ``tools/parity/qwen4_35b_a3b`` (artifact reference,
"Quality qualification").

Canonical invocation (pinned Qwen4 Transformers environment, repository root)::

    flock /tmp/gpu-big.lock /volume/venvs/qwen4-ref/bin/python \
      -m tools.convert.qwen4_35b_a3b.quality \
      --model /volume/models/Qwen4-35B-A3B \
      --corpus /volume/models/calibration/qwen3_8_27b/corpus-20261112.jsonl \
      --out /volume/work/qwen4/convert/quality.json \
      --work-dir /volume/work/qwen4/convert/quality

The forward stores each arm's final hidden state (the LM head's input) in the work
directory, so ``--rescore`` scores them again, against any stored arm as the
reference, without a forward pass. A forward from a corrected oracle only adds its
own ``hidden-<name>.npy`` there.

The held-out windows are those ``tools.convert.qwen3_8_27b.calibrate.load_corpus``
sets aside, rendered with the checkpoint's compatibility chat template. Every
arm runs the layer-streamed U1 oracle modules (``tools/reference/qwen4_35b_a3b``)
and differs from the BF16 forward in exactly one respect:

* ``ple-<format>``: each gathered PLE row is stored as a ``row-record-k128-v1``
  record by the converter's encoder and decoded exactly. Quantization is
  row-local, so this equals gathering from a converted table.
* ``ple-identity``: the same row wrapper with the BF16 rows unchanged.
* ``ple-noise``: Gaussian noise with each row's W8 reconstruction RMS, fixed per
  table row, instead of quantization.
* ``hc-w8``: every HC down/up (40 x 2 sublayers and the final mixer) stored as
  W8G32 row-split and decoded exactly; ``hc-w8-final-bf16`` keeps the final
  mixer's down/up BF16.
* ``fp32``: the whole forward with FP32 weights and activations.

Metrics follow ``tools/parity/qwen3_8_27b/weight_kld.py`` over the 248,077-token
domain, plus the perplexity ratio of the teacher-forced next token. Every arm is
scored against the BF16 forward and, when ``fp32`` runs, against FP32, and on its
own against the true next token (NLL, perplexity, top-1). Every metric is reported
overall, per corpus domain and per position bucket within the 2,048-token window.

The gate reads the ``trained`` scope: only positions whose next token carries a
training label in ``Qwen4ChatEncoder.render_tokens_and_labels``. Tool results
and user text are loss-masked in the checkpoint's SFT, so its predictions there
are untrained and their divergence says nothing about generation. The
``all_tokens`` scope is reported as secondary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np
import torch

from tools.artifact.layouts import dequantize_row_records, dequantize_row_split, row_record_bytes
from tools.convert.common.inventory import W8
from tools.convert.common.quantize import quantize_and_encode, quantize_and_encode_records
from tools.convert.qwen3_8_27b import calibrate
from tools.parity.qwen3_8_27b.weight_kld import _summary

from . import inventory


TOKEN_DOMAIN = 248077
LOGIT_TOKENS = 256
BF16_REFERENCE = "bf16"
FP32_REFERENCE = "fp32"
PLE_ARMS = {f"ple-{f}": f for f in inventory.PLE_TABLE_FORMATS}
ARMS = (
    "ple-identity",
    *PLE_ARMS,
    "ple-noise",
    "hc-w8",
    "hc-w8-final-bf16",
    FP32_REFERENCE,
)
# Relative gate against the FP32 forward: a storage choice passes if its KLD is at
# most 1.10x the BF16 forward's own KLD plus 0.002 nats, and its top-1 is within
# 0.5 points of the BF16 forward's.
KLD_FACTOR = 1.10
KLD_MARGIN = 0.002
TOP1_MARGIN = 0.005
HC_KLD_TIE = 0.001
# hc-w8 and hc-w8-final-bf16 share one residual stream; they differ only in the final mixer.
HC_STREAM = "hc-w8"
POSITION_BUCKETS = ((0, 64), (64, 256), (256, 1024), (1024, 2048))

_REFERENCE_DIR = Path(__file__).resolve().parents[2] / "reference" / "qwen4_35b_a3b"


def _oracle():
    sys.path.insert(0, str(_REFERENCE_DIR))
    import checkpoint  # noqa: PLC0415
    import score  # noqa: PLC0415

    return score, checkpoint


def _row_noise(rows: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Standard normal ``[N,128]`` fixed by table row id (counter hash + Box-Muller)."""

    column = torch.arange(128, dtype=torch.float64, device=rows.device)
    base = rows.to(torch.float64)[:, None] * 0.6180339887 + column * 0.7548776662

    def uniform(salt: float) -> torch.Tensor:
        value = torch.sin(base * 12.9898 + salt) * 43758.5453
        return (value - value.floor()).clamp(1e-12, 1 - 1e-12)

    normal = torch.sqrt(-2 * torch.log(uniform(1.0))) * torch.cos(2 * math.pi * uniform(2.0))
    return normal * scale.to(torch.float64)


def _row_transform(mapped_rows_class, base, transform):
    """Wrap the oracle's BF16 row reader; ``transform(rows, ids)`` sees ``[N,128]`` on CUDA."""

    class TransformedRows(mapped_rows_class):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.__dict__.update(
                {k: v for k, v in base.__dict__.items() if not k.startswith("_")}
            )
            self.register_buffer("weight", base.weight, persistent=False)

        def forward(self, ids):
            rows = super().forward(ids)
            flat = rows.reshape(-1, 128).cuda()
            out = transform(flat, ids.reshape(-1).cuda())
            return out.reshape(rows.shape).to(rows.device, rows.dtype)

    return TransformedRows()


def _cached_rows(mapped_rows_class, base, cache: dict[bytes, torch.Tensor]):
    """The oracle's row reader, gathering each distinct id tensor from disk once.

    Every arm and the FP32 forward look up the same hashed ids, so a window's
    rows are read once and served from ``cache`` (BF16, host) afterwards. The
    table mappings are advised random: a 256-byte row should not pull readahead.
    """

    for table in base.maps:
        table._mmap.madvise(mmap.MADV_RANDOM)

    class CachedRows(mapped_rows_class):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.__dict__.update(
                {k: v for k, v in base.__dict__.items() if not k.startswith("_")}
            )
            self.register_buffer("weight", base.weight, persistent=False)

        def forward(self, ids):
            key = hashlib.sha256(ids.cpu().numpy().tobytes()).digest()
            rows = cache.get(key)
            if rows is None:
                rows = super().forward(ids.cpu()).to(torch.bfloat16)
                cache[key] = rows
            return rows.to(ids.device, self.dtype)

    return CachedRows()


def _w8_records(flat: torch.Tensor, numeric_format: str) -> torch.Tensor:
    records = quantize_and_encode_records(flat, numeric_format, device="cuda")
    return dequantize_row_records(records, numeric_format, flat.shape, "cuda")


def _ple_transforms():
    def identity(flat, ids):
        return flat

    def noise(flat, ids):
        decoded = _w8_records(flat, W8).float()
        rms = (decoded - flat.float()).pow(2).mean(-1, keepdim=True).sqrt()
        return (flat.double() + _row_noise(ids, rms)).to(torch.bfloat16)

    transforms = {"ple-identity": identity, "ple-noise": noise}
    for arm, numeric_format in PLE_ARMS.items():
        transforms[arm] = lambda flat, ids, f=numeric_format: _w8_records(flat, f)
    return transforms


def _w8_matrix(weight: torch.Tensor) -> torch.Tensor:
    payload = quantize_and_encode(weight.detach(), W8, device="cuda")
    return dequantize_row_split(payload, W8, tuple(weight.shape), "cuda").to(weight.dtype)


class _HcSwap:
    """Swap HC down/up weights between their BF16 and exact-W8-decoded values."""

    def __init__(self, residuals) -> None:
        self.linears = [
            linear
            for residual in residuals
            for linear in (residual.input_mix_weight_down, residual.input_mix_weight_up)
        ]
        self.original = [linear.weight.data for linear in self.linears]
        self.quantized = [_w8_matrix(linear.weight.data) for linear in self.linears]

    def set(self, quantized: bool) -> None:
        for linear, original, decoded in zip(self.linears, self.original, self.quantized):
            linear.weight.data = decoded if quantized else original


def _gate_logits(layer, capture: dict[str, torch.Tensor]):
    """Hook the PLE norms to recover the pre-sqrt gate d[t,s] in the oracle's dtype."""

    ple = layer.ple
    hooks = [
        ple.norm_key.register_forward_hook(lambda m, a, o: capture.__setitem__("key", o)),
        ple.norm_query.register_forward_hook(lambda m, a, o: capture.__setitem__("query", o)),
    ]

    def gate() -> torch.Tensor:
        shape = (ple.hc_count, ple.hidden_size)
        k = capture["key"].unflatten(-1, shape)
        q = capture["query"].unflatten(-1, shape)
        return ((k * q).sum(-1) / math.sqrt(ple.hidden_size))[0].float().cpu()

    return hooks, gate


def _stream_arms(arms: Sequence[str]) -> list[str]:
    """Arms that carry their own residual stream through the layers."""

    out = [BF16_REFERENCE]
    for arm in arms:
        arm = HC_STREAM if arm.startswith("hc-") else arm
        if arm not in out:
            out.append(arm)
    return out


def _final_arms(arms: Sequence[str]) -> list[str]:
    return [BF16_REFERENCE, *(a for a in arms if a != BF16_REFERENCE)]


def _uses_fp32_head(arm: str) -> bool:
    return arm == FP32_REFERENCE or arm.startswith(FP32_REFERENCE + "-")


class _StreamError:
    """Relative L2 error of each of the four 2048-wide residual streams, accumulated by window."""

    def __init__(self) -> None:
        self.num = torch.zeros(4, dtype=torch.float64, device="cuda")
        self.den = torch.zeros(4, dtype=torch.float64, device="cuda")

    def add(self, candidate: torch.Tensor, reference: torch.Tensor) -> None:
        c = candidate.double().unflatten(-1, (4, 2048))
        r = reference.double().unflatten(-1, (4, 2048))
        self.num += (c - r).pow(2).sum((0, 1, 3))
        self.den += r.pow(2).sum((0, 1, 3))

    def value(self) -> list[float]:
        return [round(float(v), 6) for v in (self.num / self.den).sqrt()]


@torch.inference_mode()
def forward(
    model_dir: Path,
    corpus_path: Path,
    arms: Sequence[str],
    eval_windows: int,
    work_dir: Path,
) -> None:
    """Run every arm over the held-out windows and store the final hidden states.

    Writes ``ids.npy`` ``[W,2048]``, ``hidden-<arm>.npy`` FP32 ``[W,2048,2048]`` (the
    final mixer's output, the LM head's input), ``gates.npz`` and ``windows.json``.
    Residual streams stay on the host between layers; each window visits the GPU.
    """

    score, checkpoint = _oracle()
    q = score.q
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    work_dir.mkdir(parents=True, exist_ok=True)

    corpus = calibrate.load_corpus(
        corpus_path, model_dir / "tokenizer-compat", eval_windows=eval_windows
    )
    domains = sorted(d for d in corpus.eval if corpus.eval[d].shape[0])
    ids = [window[None].long().cuda() for d in domains for window in corpus.eval[d]]
    domain_of = [d for d in domains for _ in range(corpus.eval[d].shape[0])]
    np.save(work_dir / "ids.npy", torch.cat(ids).cpu().numpy())

    c = score.config(model_dir, len(inventory.TEXT_LAYERS))
    bf16 = checkpoint.Checkpoint(model_dir, torch.bfloat16)
    fp32 = checkpoint.Checkpoint(model_dir, torch.float32) if FP32_REFERENCE in arms else None
    streams = [a for a in _stream_arms(arms) if a != FP32_REFERENCE]
    ple_arms = [a for a in streams if a.startswith("ple-")]
    transforms = _ple_transforms()
    rotary = q.Qwen4MoeTextRotaryEmbedding(c).cuda()

    def embed(ckpt):
        module = score.build(ckpt, score.TEXT + ".embed_tokens", torch.nn.Embedding,
                             c.vocab_size, c.hidden_size)
        out = [module(x).cpu() for x in ids]
        del module
        return out

    embs = {BF16_REFERENCE: embed(bf16)}
    hs: dict[str, list[torch.Tensor | None]] = {
        BF16_REFERENCE: [e.repeat(1, 1, c.hc_count) for e in embs[BF16_REFERENCE]]
    }
    if HC_STREAM in streams:
        hs[HC_STREAM] = [h.clone() for h in hs[BF16_REFERENCE]]
    if fp32 is not None:
        embs[FP32_REFERENCE] = embed(fp32)
        hs[FP32_REFERENCE] = [e.repeat(1, 1, c.hc_count) for e in embs[FP32_REFERENCE]]

    gates: dict[str, list[torch.Tensor]] = {}
    row_cache: dict[bytes, torch.Tensor] = {}
    layer_log = []
    for i in range(c.num_hidden_layers):
        started = time.perf_counter()
        layer = score.build(bf16, f"{score.TEXT}.layers.{i}", q.Qwen4MoeTextDecoderLayer, c, i)
        swap = (
            _HcSwap((layer.attn_hyper_connection, layer.mlp_hyper_connection))
            if HC_STREAM in streams else None
        )
        has_ple = layer.ple is not None
        if has_ple:
            for arm in ple_arms:
                hs.setdefault(arm, [None] * len(ids))  # starts from the BF16 stream here
            base = layer.ple.ple_embedding.ngram_embedding
            cached = _cached_rows(checkpoint.MappedRows, base, row_cache)
            readers = {
                arm: _row_transform(type(cached), cached, transforms[arm]) for arm in ple_arms
            }
            capture: dict[str, torch.Tensor] = {}
            hooks, gate = _gate_logits(layer, capture)
        errors = {arm: _StreamError() for arm in hs if arm != BF16_REFERENCE}
        for j, x in enumerate(ids):
            inputs = score.decoder_inputs(c, rotary, embs[BF16_REFERENCE][j].cuda(), x)
            base_in = hs[BF16_REFERENCE][j].cuda()
            outs = {}
            for arm in streams:
                if arm not in hs:
                    continue
                h = hs[arm][j]
                h = base_in if h is None or arm == BF16_REFERENCE else h.cuda()
                if swap is not None:
                    swap.set(arm == HC_STREAM)
                if has_ple:
                    layer.ple.ple_embedding.ngram_embedding = readers.get(arm, cached)
                outs[arm] = layer(h, **inputs)
                if has_ple:
                    gates.setdefault(arm, []).append(gate())
            del base_in, inputs
            for arm, out in outs.items():
                if arm != BF16_REFERENCE:
                    errors[arm].add(out, outs[BF16_REFERENCE])
                hs[arm][j] = out.cpu()
            del outs
        if has_ple:
            for hook in hooks:
                hook.remove()
            layer.ple.ple_embedding.ngram_embedding = base
        del layer, swap
        if fp32 is not None:
            layer = score.build(fp32, f"{score.TEXT}.layers.{i}", q.Qwen4MoeTextDecoderLayer, c, i)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = _cached_rows(
                    checkpoint.MappedRows, layer.ple.ple_embedding.ngram_embedding, row_cache
                )
            for j, x in enumerate(ids):
                inputs = score.decoder_inputs(c, rotary, embs[FP32_REFERENCE][j].cuda(), x)
                out = layer(hs[FP32_REFERENCE][j].cuda(), **inputs)
                errors[FP32_REFERENCE].add(out, hs[BF16_REFERENCE][j].cuda())
                hs[FP32_REFERENCE][j] = out.cpu()
                del out, inputs
            del layer
        row_cache.clear()
        row = {"layer": i, "seconds": round(time.perf_counter() - started, 1)}
        row |= {arm: error.value() for arm, error in errors.items()}
        layer_log.append(row)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()

    def final_mixer(ckpt):
        return score.build(ckpt, score.TEXT + ".hyper_connection_mixer",
                           q.Qwen4MoeTextGatedResidual, c, use_combine=False)

    shape = (len(ids), ids[0].shape[1], c.hidden_size)

    def output(arm):
        return np.lib.format.open_memmap(
            work_dir / f"hidden-{arm}.npy", mode="w+", dtype=np.float32, shape=shape
        )

    mixer = final_mixer(bf16)
    swap = _HcSwap((mixer,)) if HC_STREAM in streams else None
    for arm in _final_arms(arms):
        if arm == FP32_REFERENCE:
            continue
        stream = HC_STREAM if arm.startswith("hc-") else arm
        if swap is not None:
            swap.set(arm == "hc-w8")
        hidden = output(arm)
        for j, h in enumerate(hs[stream]):
            hidden[j] = mixer(h.cuda())[0].float().cpu().numpy()
        hidden.flush()
        del hidden
    del mixer, swap
    if fp32 is not None:
        mixer = final_mixer(fp32)
        hidden = output(FP32_REFERENCE)
        for j, h in enumerate(hs[FP32_REFERENCE]):
            hidden[j] = mixer(h.cuda())[0].float().cpu().numpy()
        hidden.flush()
        del hidden, mixer

    np.savez_compressed(
        work_dir / "gates.npz", **{arm: torch.cat(values).numpy() for arm, values in gates.items()}
    )
    meta = {
        "method": "layer-streamed U1 oracle; each arm differs from the BF16 forward in one storage choice",
        "oracle": {"path": "tools/reference/qwen4_35b_a3b", "transformers": score.HF_PIN},
        "corpus": corpus.manifest,
        "domain_of_window": domain_of,
        "arms": _final_arms(arms),
        "layers": layer_log,
    }
    (work_dir / "windows.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def trained_positions(
    model_dir: Path, corpus_path: Path, ids: np.ndarray, eval_windows: int = calibrate.EVAL_WINDOWS
) -> np.ndarray:
    """``[W,2048]`` bool: the logit at ``t`` predicts a token the model was trained on.

    Renders every corpus conversation with the checkpoint's own
    ``Qwen4ChatEncoder.render_tokens_and_labels`` (tool results, user and system
    text are loss-masked), packs ids and labels exactly as
    ``calibrate.load_corpus`` packs the held-out windows, and requires the packed
    ids to equal the scored windows token for token.
    """

    import hashlib  # noqa: PLC0415

    sys.path.insert(0, str(_REFERENCE_DIR))
    sys.path.insert(0, str(model_dir))
    from encoding_qwen4 import IGNORE_INDEX, Qwen4ChatEncoder  # noqa: PLC0415
    from render_chat import SegmentTokenizer  # noqa: PLC0415

    encoder = Qwen4ChatEncoder(SegmentTokenizer(model_dir))
    documents: dict[str, list[tuple[str, list[int], list[int]]]] = {}
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = hashlib.sha256(
            json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        tokens, labels = encoder.render_tokens_and_labels(row["messages"])
        documents.setdefault(row["domain"], []).append((key, tokens, labels))

    windows, length = ids.shape
    packed_ids: list[int] = []
    packed_labels: list[int] = []
    for domain in sorted(documents):
        items = sorted(documents[domain], key=lambda item: item[0])
        domain_ids: list[int] = []
        domain_labels: list[int] = []
        for _, tokens, labels in items:
            if len(domain_ids) >= eval_windows * length:
                break
            domain_ids.extend(tokens)
            domain_labels.extend(labels)
        n = min(eval_windows, len(domain_ids) // length)
        packed_ids.extend(domain_ids[: n * length])
        packed_labels.extend(domain_labels[: n * length])
    packed = np.asarray(packed_ids, dtype=np.int64).reshape(-1, length)
    if packed.shape != ids.shape or not np.array_equal(packed, ids):
        raise ValueError("encoder rendering does not reproduce the scored windows")
    trained = np.asarray(packed_labels).reshape(windows, length) != IGNORE_INDEX
    # The logit at t predicts token t+1; the last position predicts nothing in-window.
    return np.concatenate([trained[:, 1:], np.zeros((windows, 1), dtype=bool)], axis=1)


def _position_bucket(position: np.ndarray) -> np.ndarray:
    labels = np.empty(position.shape, dtype=object)
    for lo, hi in POSITION_BUCKETS:
        labels[(position >= lo) & (position < hi)] = f"[{lo},{hi})"
    return labels


@torch.inference_mode()
def score_hidden(
    model_dir: Path, work_dir: Path, references: Sequence[str], trained: np.ndarray | None
) -> dict[str, object]:
    """Score every stored ``hidden-<arm>.npy`` against each reference and the true next token.

    Results are scoped twice: ``trained`` keeps only the positions whose next token
    the model was trained to predict (``trained_positions``), and ``all_tokens``
    keeps every position, including loss-masked tool results and user text.

    A reference is any stored arm, so a forward from a corrected oracle only has to add
    its own ``hidden-<name>.npy``; arms named ``fp32`` or ``fp32-*`` use the FP32 head.
    Per-token arrays are written to ``tokens.npz``.
    """

    score, checkpoint = _oracle()
    torch.set_float32_matmul_precision("highest")
    meta = json.loads((work_dir / "windows.json").read_text(encoding="utf-8"))
    ids = torch.from_numpy(np.load(work_dir / "ids.npy")).long()
    arms = sorted(
        (p.name[len("hidden-"):-len(".npy")] for p in work_dir.glob("hidden-*.npy")),
        key=lambda a: (a != BF16_REFERENCE, a),
    )
    references = [r for r in references if r in arms]
    hidden = {arm: np.load(work_dir / f"hidden-{arm}.npy", mmap_mode="r") for arm in arms}
    c = score.config(model_dir, len(inventory.TEXT_LAYERS))
    heads = {}
    for dtype, wanted in ((torch.bfloat16, False), (torch.float32, True)):
        if any(_uses_fp32_head(a) == wanted for a in arms):
            heads[wanted] = score.build(checkpoint.Checkpoint(model_dir, dtype), "lm_head",
                                        torch.nn.Linear, c.hidden_size, c.vocab_size, bias=False)

    pairs = [(ref, arm) for ref in references for arm in arms if arm != ref]
    own = {arm: {"nll": [], "argmax": []} for arm in arms}
    vs = {pair: {"kld": [], "agree": []} for pair in pairs}
    windows, length = ids.shape
    for j in range(windows):
        x = ids[j].cuda()
        for start in range(0, length, LOGIT_TOKENS):
            span = slice(start, start + LOGIT_TOKENS)
            labels = torch.full((LOGIT_TOKENS,), -1, dtype=torch.long, device="cuda")
            target = x[start + 1 : start + 1 + LOGIT_TOKENS]
            labels[: target.numel()] = target
            valid = labels >= 0
            logp = {}
            for arm in arms:
                head = heads[_uses_fp32_head(arm)]
                h = torch.from_numpy(np.ascontiguousarray(hidden[arm][j, span])).cuda()
                logp[arm] = torch.log_softmax(
                    head(h.to(head.weight.dtype))[:, :TOKEN_DOMAIN].float(), -1
                )
                nll = -logp[arm].gather(1, labels.clamp(min=0)[:, None])[:, 0]
                own[arm]["nll"].append(torch.where(valid, nll, torch.nan).cpu())
                own[arm]["argmax"].append(logp[arm].argmax(-1).int().cpu())
            for (ref, arm), bucket in vs.items():
                bucket["kld"].append((logp[ref].exp() * (logp[ref] - logp[arm])).sum(-1).cpu())
                bucket["agree"].append((logp[arm].argmax(-1) == logp[ref].argmax(-1)).float().cpu())
            del logp

    own_t = {arm: {k: torch.cat(v) for k, v in b.items()} for arm, b in own.items()}
    vs_t = {pair: {k: torch.cat(v) for k, v in b.items()} for pair, b in vs.items()}
    target = torch.cat([ids[:, 1:], torch.full((windows, 1), -1, dtype=torch.long)], 1).reshape(-1)
    position = np.tile(np.arange(length), windows)
    groups = {
        "domain": np.repeat(np.array(meta["domain_of_window"]), length),
        "position": _position_bucket(position),
    }
    has_target = (target >= 0).numpy()

    def own_summary(values, mask):
        m = torch.from_numpy(mask & has_target)
        if not bool(m.any()):
            return {"tokens": 0}
        nll = values["nll"][m].double()
        return {
            "nll_mean": float(nll.mean()),
            "ppl": float(torch.exp(nll.mean())),
            "top1_target": float((values["argmax"][m].long() == target[m]).double().mean()),
            "tokens": int(m.sum()),
        }

    def vs_summary(values, ref_values, arm_values, mask):
        if not mask.any():
            return {"tokens": 0}
        result = _summary(values["kld"][torch.from_numpy(mask)], values["agree"][torch.from_numpy(mask)])
        m = torch.from_numpy(mask & has_target)
        result["ppl_ratio"] = float(
            torch.exp(arm_values["nll"][m].double().mean() - ref_values["nll"][m].double().mean())
        )
        return result

    def scoped(base):
        def grouped(fn):
            out = {"all": fn(base)}
            for name, labels in groups.items():
                out[f"by_{name}"] = {
                    str(key): fn(base & (labels == key)) for key in dict.fromkeys(labels.tolist())
                }
            return out

        rows: dict[str, object] = {
            "next_token": {arm: grouped(lambda m, v=own_t[arm]: own_summary(v, m)) for arm in arms}
        }
        for (ref, arm), values in vs_t.items():
            rows.setdefault(f"vs_{ref}", {})[arm] = grouped(
                lambda m, v=values, r=own_t[ref], a=own_t[arm]: vs_summary(v, r, a, m)
            )
        return rows

    results: dict[str, object] = {"all_tokens": scoped(np.ones(position.shape, dtype=bool))}
    if trained is not None:
        results["trained"] = scoped(trained.reshape(-1))

    arrays = {"target": target.numpy(), "position": position, "domain": groups["domain"].astype(str)}
    if trained is not None:
        arrays["trained"] = trained.reshape(-1)
    arrays |= {f"{arm}/{k}": v.numpy() for arm, b in own_t.items() for k, v in b.items()}
    arrays |= {f"{ref}/{arm}/{k}": v.numpy() for (ref, arm), b in vs_t.items() for k, v in b.items()}
    np.savez_compressed(work_dir / "tokens.npz", **arrays)

    report = {k: v for k, v in meta.items() if k != "domain_of_window"}
    report |= {
        "windows": windows,
        "token_domain": TOKEN_DOMAIN,
        "position_buckets": [f"[{lo},{hi})" for lo, hi in POSITION_BUCKETS],
        "primary_scope": "trained" if trained is not None else "all_tokens",
        "work_dir": str(work_dir),
        "results": results,
    }
    return report


def decide(results: dict[str, object], reference: str = FP32_REFERENCE) -> dict[str, object]:
    """Apply the relative gate against ``reference`` to the PLE formats and the HC final mixer."""

    vs_ref = results.get(f"vs_{reference}")
    if vs_ref is None or BF16_REFERENCE not in vs_ref:
        return {"note": f"no {reference} arm; the relative gate needs it as the reference"}
    floor = vs_ref[BF16_REFERENCE]["all"]
    kld_limit = KLD_FACTOR * floor["kld_mean"] + KLD_MARGIN
    top1_limit = floor["top1"] - TOP1_MARGIN

    def passes(arm: str) -> bool:
        row = vs_ref[arm]["all"]
        return row["kld_mean"] <= kld_limit and row["top1"] >= top1_limit

    gate = {
        "reference": reference,
        "bf16_floor": floor,
        "kld_mean_max": kld_limit,
        "top1_min": top1_limit,
        "rule": f"kld <= {KLD_FACTOR} * bf16_kld + {KLD_MARGIN}; top1 >= bf16_top1 - {TOP1_MARGIN}",
    }
    decisions: dict[str, object] = {"gate": gate}
    formats = {f: passes(arm) for arm, f in PLE_ARMS.items() if arm in vs_ref}
    passing = [f for f, ok in formats.items() if ok]
    decisions["ple"] = {
        "passes": formats,
        "selected_format": min(passing, key=row_record_bytes) if passing else None,
    }
    if "hc-w8" in vs_ref and "hc-w8-final-bf16" in vs_ref:
        all_w8 = vs_ref["hc-w8"]["all"]["kld_mean"]
        final_bf16 = vs_ref["hc-w8-final-bf16"]["all"]["kld_mean"]
        all_ok = passes("hc-w8") and abs(all_w8 - final_bf16) <= HC_KLD_TIE
        decisions["hc"] = {
            "all_w8_passes": passes("hc-w8"),
            "kld_difference": all_w8 - final_bf16,
            "final_mixer_format": W8 if all_ok else "BF16",
        }
    return decisions


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path, help="calibration corpus")
    parser.add_argument("--out", required=True, type=Path, help="report JSON")
    parser.add_argument("--work-dir", required=True, type=Path,
                        help="hidden states, token ids and per-token arrays")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument(
        "--eval-windows", type=int, default=calibrate.EVAL_WINDOWS,
        help="held-out windows per domain (default: the calibrate.py split)",
    )
    parser.add_argument("--rescore", action="store_true",
                        help="skip the forward and score the hidden states already in --work-dir")
    parser.add_argument("--references", nargs="+", default=[BF16_REFERENCE, FP32_REFERENCE])
    parser.add_argument("--gate-reference", default=FP32_REFERENCE)
    args = parser.parse_args(argv)
    if not args.rescore:
        forward(args.model, args.corpus, args.arms, args.eval_windows, args.work_dir)
    trained = trained_positions(
        args.model, args.corpus, np.load(args.work_dir / "ids.npy"), args.eval_windows
    )
    report = score_hidden(args.model, args.work_dir, args.references, trained)
    results = report["results"]
    report["decisions"] = decide(results["trained"], args.gate_reference)
    report["decisions_all_tokens"] = decide(results["all_tokens"], args.gate_reference)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for scope in ("trained", "all_tokens"):
        for arm, row in results[scope]["next_token"].items():
            print(scope, "next_token", arm, json.dumps(row["all"]))
        for ref in args.references:
            for arm, row in results[scope].get(f"vs_{ref}", {}).items():
                print(scope, f"vs_{ref}", arm, json.dumps(row["all"]))
    print("decisions", json.dumps(report["decisions"]))
    print("decisions_all_tokens", json.dumps(report["decisions_all_tokens"]))

if __name__ == "__main__":
    main()
