"""Create one A4 qualification case, or compare its teacher-forced Program capture.

Run from the checkout with PYTHONPATH=.; pass the case directory as
NINFER_INKLING2_MINI_FIXTURES and a fresh NINFER_INKLING2_MINI_CAPTURE output
directory to ninfer_inkling2_mini_program_parity_test to produce a capture.
`--lora` makes the case under a PEFT adapter (the reference's `lora.py`).
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from tools.reference.inkling2_mini.cli import PROFILES
from tools.reference.inkling2_mini.lora import LoraAdapter
from tools.reference.inkling2_mini.model import Oracle
from tools.reference.inkling2_mini.state import SequenceState
from tools.reference.inkling2_mini.weights import Weights

# Natural-language, code, mathematical specification, structured data and template.
CASES = [
    ("README.md", 40),
    ("scripts/prefill_probe.py", 700),
    ("docs/maintainer/inkling-2-mini-model.md", 2700),
    ("config.json", 10),
    ("chat_template.jinja", 100),
]


def make(args):
    path, offset = CASES[args.case]
    if args.case >= 3:
        path = str(args.checkpoint / path)
    tok = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    special = [
        tok.token_to_id(x)
        for x in ("<|message_user|>", "<|content_text|>", "<|end_message|>")
    ]
    body = tok.encode(Path(path).read_text(), add_special_tokens=False).ids[
        offset : offset + 224
    ]
    ids = (
        special[:2]
        + tok.encode("Explain the following excerpt:\n").ids
        + body
        + [special[2]]
    )
    assert len(body) == 224 and None not in ids
    weights = Weights(args.checkpoint)
    lora = LoraAdapter(args.lora, weights.device) if args.lora else None
    oracle = Oracle(weights, lora=lora, **PROFILES["a4"])
    state = SequenceState(oracle.device)
    output = oracle.forward(torch.tensor(ids), state, logits="last")
    forced, logits, visits = [], [], []
    for step in range(9):
        logits.append(output.logits[-1].cpu())
        visits.append(torch.stack([v[-1] for v in output.visits]).cpu())
        if step < 8:
            forced.append(int(logits[-1].argmax()))
            output = oracle.forward(torch.tensor(forced[-1:]), state)
    args.directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {"visits": torch.stack(visits, 1), "logits": torch.stack(logits)},
        str(args.directory / "reference.safetensors"),
    )
    (args.directory / "manifest.json").write_text(
        json.dumps(
            {
                "prompt_ids": ids,
                "continuation_ids": forced,
                "chunk": len(ids),
                "source": path,
                "lora": None if args.lora is None else str(args.lora),
            }
        )
    )


def compare(args):
    ref = load_file(str(args.directory / "reference.safetensors"))

    def read(name, dtype):
        shape = ref[name].shape
        return torch.from_file(
            str(args.capture / (name + ".bin")), size=shape.numel(), dtype=dtype
        ).reshape(shape)

    ref_logp = ref["logits"].double().log_softmax(-1)
    ours = read("logits", torch.float32).double()
    kl = (ref_logp.exp() * (ref_logp - ours.log_softmax(-1))).sum(-1)
    visits = ref["visits"].double()
    print(
        json.dumps(
            {
                "n": len(kl),
                "agree": int((ref_logp.argmax(-1) == ours.argmax(-1)).sum()),
                "kl": kl.tolist(),
                "diff_sq": (read("visits", torch.bfloat16) - visits)
                .square()
                .sum((1, 2))
                .tolist(),
                "ref_sq": visits.square().sum((1, 2)).tolist(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("/volume/models/Inkling-2-Mini")
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", type=int, choices=range(len(CASES)))
    group.add_argument("--capture", type=Path)
    parser.add_argument("--lora", type=Path, help="PEFT adapter directory (with --case)")
    args = parser.parse_args()
    if args.case is not None:
        make(args)
    else:
        compare(args)
