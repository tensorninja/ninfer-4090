"""Score JSONL token-ID arrays with the pinned Qwen4 Text modules, one layer at a time."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from checkpoint import Checkpoint
from torch import nn
from transformers import masking_utils
from transformers.models.qwen4_moe import configuration_qwen4_moe as config_module
from transformers.models.qwen4_moe import modeling_qwen4_moe as q

TEXT = "model.language_model"
HF_PIN = "e814abe910680a233bdf6be4892c45b4a2015185"
MTP_PIN = "bdb329b616c55f12c455258b1f37ec7363e6c1dc"


def config(path, layers):
    for module, digest in (
        (q, "ff34d512504dd73889af616de171a8b00130c38efd94f1d89ac1312ec6dd757b"),
        (
            config_module,
            "5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a",
        ),
        (
            masking_utils,
            "3166bf68728cd98ef3325eb341bda7e62d1c5d48b99ef64b63b38f4a456c982d",
        ),
    ):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{module.__file__} differs from Transformers {HF_PIN}")
    cfg = config_module.Qwen4MoeTextConfig.from_pretrained(path, local_files_only=True)
    cfg.layer_types = cfg.layer_types[:layers]
    cfg.num_hidden_layers = layers
    cfg.ple_layer_ids = [i for i in cfg.ple_layer_ids if i <= layers]
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    return cfg


def build(ckpt, prefix, cls, *args, **kwargs):
    with torch.device("meta"):
        module = cls(*args, **kwargs)
    return ckpt.load(module, prefix)


class DraftStem(nn.Module):
    # Adapted from sgl-project/sglang, python/sglang/srt/models/qwen4_exp_mtp.py
    # at MTP_PIN: _fuse_residual_linear_shared; HF modules supply the norm and decoder.
    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.pre_fc_norm_embedding = q.Qwen4MoeTextRMSNorm(h, eps=c.rms_norm_eps)
        self.pre_fc_norm_hidden = q.Qwen4MoeTextRMSNorm(
            h * c.hc_count, eps=c.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.stream_shape = (c.hc_count, h)

    def forward(self, emb, hidden):
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        streams = self.pre_fc_norm_hidden(hidden).unflatten(-1, self.stream_shape)
        return (e.unsqueeze(-2) + self.fc_hidden(streams)).flatten(-2)


def decoder_inputs(c, rotary, emb, ids):
    pos = torch.arange(ids.size(1), device=ids.device)[None, None, :]
    masks = {"config": c, "inputs_embeds": emb, "attention_mask": None, "cache": None}
    return {
        "position_embeddings": rotary(emb, pos),
        "attention_mask": q.create_compression_mask(**masks),
        "conv_mask": q.create_recurrent_attention_mask(**masks),
        "ple_input_ids": ids,
        "cache": None,
    }


def stream(ckpt, c, ids, mtp, taps, positions):
    embed = build(
        ckpt, TEXT + ".embed_tokens", nn.Embedding, c.vocab_size, c.hidden_size
    )
    embs = [embed(x) for x in ids]
    del embed
    rotary = q.Qwen4MoeTextRotaryEmbedding(c).cuda()  # inv_freq stays FP32
    inputs = [decoder_inputs(c, rotary, e, x) for e, x in zip(embs, ids)]
    hs = [e.repeat(1, 1, c.hc_count) for e in embs]
    for i in range(c.num_hidden_layers):
        layer = build(ckpt, f"{TEXT}.layers.{i}", q.Qwen4MoeTextDecoderLayer, c, i)
        for j in range(len(hs)):
            hs[j] = layer(hs[j], **inputs[j])
            if taps:
                np.save(
                    taps / f"seq{j}.layer{i}.npy",
                    hs[j][0, positions].float().cpu().numpy(),
                )
        del layer
    mixer = build(
        ckpt,
        TEXT + ".hyper_connection_mixer",
        q.Qwen4MoeTextGatedResidual,
        c,
        use_combine=False,
    )
    target = [mixer(h) for h in hs]
    del mixer
    if not mtp:
        return target, []

    draft = copy.deepcopy(c)
    draft.layer_types = c.mtp_layer_types
    draft.num_hidden_layers = 1
    draft.ple_layer_ids = []
    stem = build(ckpt, "mtp", DraftStem, draft)
    # At p_t, consume e(x_{t+1}) and target HC_t. Singleton prompts have no such pair.
    dh = [stem(e[:, 1:], h[:, :-1]) for e, h in zip(embs, hs)]
    del stem
    layer = build(ckpt, "mtp.layers.0", q.Qwen4MoeTextDecoderLayer, draft, 0)
    for j, x in enumerate(ids):
        if x.size(1) > 1:
            dh[j] = layer(
                dh[j], **decoder_inputs(draft, rotary, embs[j][:, 1:], x[:, 1:])
            )
    del layer
    mixer = build(
        ckpt,
        "mtp.hyper_connection_mixer",
        q.Qwen4MoeTextGatedResidual,
        draft,
        use_combine=False,
    )
    return target, [mixer(h) for h in dh]


def plain_logits(ckpt, c, ids):
    """Ordinary HF CausalLM.forward with real layers 0 and 1, not the stream loop.

    Placement-only hooks bound peak device memory; the big embedding still gathers mapped rows.
    Keep full logits on CPU only for this short-prompt equivalence check.
    """
    with torch.device("meta"):
        model = q.Qwen4MoeForCausalLM(c)
    model.model.rotary_emb = q.Qwen4MoeTextRotaryEmbedding(c).cuda()
    modules = [
        (model.model.embed_tokens, TEXT + ".embed_tokens"),
        *((m, f"{TEXT}.layers.{i}") for i, m in enumerate(model.model.layers)),
        (model.model.hyper_connection_mixer, TEXT + ".hyper_connection_mixer"),
        (model.lm_head, "lm_head"),
    ]

    def stage(module, args):
        module.cuda()

    def release(module, args, output):
        module.cpu()

    for module, prefix in modules:
        ckpt.load(module, prefix, device="cpu")
        module.register_forward_pre_hook(stage)
        module.register_forward_hook(release)
    model.eval()
    return [model(x, use_cache=False).logits[0].cpu() for x in ids]


def summarize(head, rows, ids, k, shift, expected=None):
    chunks = {
        key: []
        for key in ("top_ids", "top_logprobs", "logsumexp", "argmax", "next_logprob")
    }
    for j, h in enumerate(rows):
        chunk = h.size(1) if expected is not None else 32
        for start in range(0, h.size(1), chunk):
            logits = head(h[:, start : start + chunk])[0]
            if expected is not None:
                torch.testing.assert_close(
                    logits.cpu(), expected[j][start : start + chunk], atol=0, rtol=0
                )
            logits = logits.float()
            z = logits.logsumexp(-1)
            values, ix = logits.topk(k)
            next_ids = ids[j][0, start + shift : start + shift + len(z)]
            truth = torch.full_like(z, torch.nan)
            truth[: len(next_ids)] = (
                logits[: len(next_ids)].gather(1, next_ids[:, None])[:, 0]
                - z[: len(next_ids)]
            )
            for key, tensor in zip(
                chunks,
                (ix.int(), values - z[:, None], z, logits.argmax(-1).int(), truth),
            ):
                chunks[key].append(tensor.cpu().numpy())
    result = {}
    for key, parts in chunks.items():
        shape = (0, k) if key in ("top_ids", "top_logprobs") else (0,)
        dtype = np.int32 if key in ("top_ids", "argmax") else np.float32
        result[key] = np.concatenate(parts) if parts else np.empty(shape, dtype=dtype)
    result["offsets"] = np.cumsum([0] + [h.size(1) for h in rows])
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--ids", type=Path, required=True, help="one nonempty JSON array per line"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--layers", type=int, default=40, choices=range(1, 41), metavar="1..40"
    )
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument(
        "--check-two",
        action="store_true",
        help="compare every logit with HF forward (short inputs)",
    )
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument(
        "--taps", type=Path, help="output directory for post-layer HC arrays"
    )
    p.add_argument(
        "--positions",
        type=int,
        nargs="+",
        default=[-1],
        help="per-sequence tap indices",
    )
    a = p.parse_args()
    if a.check_two and a.layers != 2:
        p.error("--check-two needs --layers 2")
    if a.mtp and a.layers != 40:
        p.error("--mtp requires full target conditioning")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    c = config(a.model, a.layers)
    ckpt = Checkpoint(a.model, torch.float32 if a.fp32 else torch.bfloat16)
    seqs = [json.loads(line) for line in a.ids.read_text().splitlines() if line.strip()]
    if not seqs or any(
        not isinstance(s, list)
        or not s
        or any(type(i) is not int or not 0 <= i < c.vocab_size for i in s)
        for s in seqs
    ):
        p.error("expected nonempty sequences of vocabulary ids")
    if not 1 <= a.top_k <= c.vocab_size:
        p.error("top-k out of range")
    if a.taps:
        a.taps.mkdir(exist_ok=True, parents=True)
        if any(not -len(s) <= i < len(s) for s in seqs for i in a.positions):
            p.error("tap position outside sequence")
    ids = [torch.tensor([s], device="cuda") for s in seqs]
    expected = plain_logits(ckpt, c, ids) if a.check_two else None
    target, draft = stream(ckpt, c, ids, a.mtp, a.taps, a.positions)
    head = build(ckpt, "lm_head", nn.Linear, c.hidden_size, c.vocab_size, bias=False)
    result = summarize(head, target, ids, a.top_k, 1, expected)
    if a.mtp:
        result.update(
            {"mtp_" + k: v for k, v in summarize(head, draft, ids, a.top_k, 2).items()}
        )
    np.savez_compressed(
        a.out,
        **result,
        input_ids=np.concatenate(seqs).astype(np.int32),
        layers=a.layers,
        dtype=str(ckpt.dtype),
        hf_commit=HF_PIN,
        mtp_source=MTP_PIN if a.mtp else "",
    )
    print(
        f"{len(ids)} sequences, {sum(map(len, seqs))} positions; peak allocated CUDA "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        + ("; every logit equal" if a.check_two else "")
    )


if __name__ == "__main__":
    main()
