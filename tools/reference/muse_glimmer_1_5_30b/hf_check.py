"""Check the oracle against the pinned Transformers Muse Glimmer text model.

Both run a truncated model (the first `--layers` decoder layers, then the final norm and
head) on the exactly decoded BF16 weights. Transformers has no QAT fake-quant and computes
`1 + w` in FP32, so the oracle runs `a16` with `norm_weight="fp32"`. Transformers runs eager
attention in FP32 on the CPU (IEEE matmuls) and in BF16 on the GPU. Reported rows:

- `hf_fp32 vs oracle_fp32`: must agree to FP32 noise (the oracle's validity check);
- `hf_bf16 vs hf_fp32` and `oracle_native vs oracle_fp32`: the BF16 noise of each;
- `hf_bf16 vs oracle_native`: BF16 implementation against BF16 implementation.

    PYTHONPATH=/volume/venvs/muse-tf:. /volume/venvs/qwen4-ref/bin/python \
        -m tools.reference.muse_glimmer_1_5_30b.hf_check [--layers 4] [--tokens 2600]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .config import CFG, DEFAULT_CHECKPOINT
from .model import Oracle
from .weights import ATTN, CENTERED, MLP, TEXT, Weights

HF_PIN = "be298fb8"


def hf_model(checkpoint: Path, weights: Weights, layers: int, dtype: torch.dtype, device: str):
    from transformers.models.muse_glimmer import configuration_muse_glimmer as cfgm
    from transformers.models.muse_glimmer import modeling_muse_glimmer as m

    text = json.loads((checkpoint / "config.json").read_text())["text_config"]
    text["num_hidden_layers"] = layers
    text["layer_types"] = text["layer_types"][:layers]
    text["layer_rope_theta"] = text["layer_rope_theta"][:layers]
    config = cfgm.MuseGlimmerTextConfig(**text)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = m.MuseGlimmerTextModel(config)
    sd = {"embed_tokens.weight": weights.matrix_bf16(f"{TEXT}embed_tokens"), "norm.weight": weights.final_norm}
    for i in range(layers):
        for p in ATTN:
            sd[f"layers.{i}.self_attn.{p}.weight"] = weights.matrix(f"{TEXT}layers.{i}.self_attn.{p}")
        for p in MLP:
            sd[f"layers.{i}.mlp.{p}.weight"] = weights.matrix(f"{TEXT}layers.{i}.mlp.{p}")
        for n in CENTERED:
            sd[f"layers.{i}.{n}.weight"] = weights._read(f"{TEXT}layers.{i}.{n}.weight").float()
    sd = {k: v.to(device=device, dtype=dtype) for k, v in sd.items()}
    model.load_state_dict(sd, assign=True, strict=True)
    model.rotary_emb.inv_freq = model.rotary_emb.compute_default_rope_parameters(config)[0].to(device)
    return model.eval(), m


def hf_logits(model, ids: torch.Tensor, head: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Final hidden state and logits as `MuseGlimmerForConditionalGeneration.forward` forms them."""
    with torch.no_grad():
        h = model(input_ids=ids[None].to(head.device)).last_hidden_state[0]
        logits = h @ head.T
        logits = logits * CFG.output_multiplier
        logits = logits / CFG.softcap
        logits = torch.tanh(logits) * CFG.softcap
    return h.float().cpu(), logits.float().cpu()


def compare(ref: tuple[torch.Tensor, torch.Tensor], other: tuple[torch.Tensor, torch.Tensor]) -> dict:
    (hr, lr), (ho, lo) = ref, other
    lpr, lpo = lr.double().log_softmax(-1), lo.double().log_softmax(-1)
    kl = (lpr.exp() * (lpr - lpo)).sum(-1)
    return {
        "hidden_rel_l2": float((ho - hr).double().norm() / hr.double().norm()),
        "hidden_max_abs": float((ho - hr).abs().max()),
        "logit_max_abs": float((lo - lr).abs().max()),
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
        "top1": float((lr.argmax(-1) == lo.argmax(-1)).double().mean()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=2600)
    parser.add_argument("--text", type=Path, default=Path("docs/maintainer/qwen4-35b-a3b-model.md"))
    args = parser.parse_args(argv)
    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    body = tok.encode(args.text.read_text(), add_special_tokens=False).ids
    ids = torch.tensor([CFG.bos] + body[: args.tokens - 1])
    assert len(ids) == args.tokens, f"{args.text} has fewer than {args.tokens} tokens"

    weights = Weights(args.checkpoint, norm_weight="fp32", layers=args.layers)
    results = {}
    for precision in ("fp32", "native"):
        oracle = Oracle(weights, profile="a16", precision=precision)
        h = oracle.forward([ids])[0].hidden
        results[f"oracle_{precision}"] = (h.cpu(), oracle.logits(h).cpu())
        oracle.release_head()
        torch.cuda.empty_cache()

    cpu = Weights(args.checkpoint, device="cpu", norm_weight="fp32", layers=args.layers)
    for name, dtype, device in (("hf_bf16", torch.bfloat16, "cuda"), ("hf_fp32", torch.float32, "cpu")):
        model, m = hf_model(args.checkpoint, cpu, args.layers, dtype, device)
        if name == "hf_fp32":
            print("Transformers", HF_PIN, m.__file__, hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:16])
        head = cpu.head().to(device=device, dtype=dtype)
        results[name] = hf_logits(model, ids, head)
        del model, head
        torch.cuda.empty_cache()

    report = {"layers": args.layers, "tokens": args.tokens}
    for a, b in (("hf_fp32", "oracle_fp32"), ("hf_fp32", "hf_bf16"), ("oracle_fp32", "oracle_native"),
                 ("oracle_native", "hf_bf16"), ("oracle_fp32", "hf_bf16")):
        report[f"{b} vs {a}"] = compare(results[a], results[b])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
