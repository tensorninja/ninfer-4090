"""Render a JSON array of messages with Qwen's checkpoint-local ChatEncoder."""

import argparse
import base64
import json
import sys
from pathlib import Path

import tiktoken


class SegmentTokenizer:
    # Qwen/Qwen4-35B-A3B: tokenization_qwen4.py:56–76,170–179. Only the segment
    # protocol is needed; its PreTrainedTokenizer wrapper imports a Transformers 4 module.
    def __init__(self, path):
        cfg = json.loads((path / "tokenizer_config.json").read_text())
        with (path / "tiktoken.model").open("rb") as f:
            ranks = {
                base64.b64decode(b): int(i) for b, i in (line.split() for line in f)
            }
        named = cfg["added_tokens_decoder"]
        specials = {
            named.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
            for i in range(len(ranks), len(ranks) + 276)
        }
        self.bpe = tiktoken.Encoding(
            "qwen4",
            pat_str=cfg["pretokenize_regex"],
            mergeable_ranks=ranks,
            special_tokens=specials,
            explicit_n_vocab=248320,
        )

    def tokenize_segment(self, text, *, allow_special=False):
        return (
            self.bpe.encode(text, allowed_special="all")
            if allow_special
            else self.bpe.encode_ordinary(text)
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        type=Path,
        help="trusted local Qwen4 checkpoint directory",
    )
    p.add_argument(
        "--encoder-dir",
        type=Path,
        help="directory containing encoding_qwen4.py (default: checkpoint)",
    )
    p.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="off")
    args = p.parse_args()
    sys.path.insert(0, str(args.encoder_dir or args.model))
    from encoding_qwen4 import Qwen4ChatEncoder

    encoder = Qwen4ChatEncoder(SegmentTokenizer(args.model))
    ids = encoder.to_tokens(
        encoder.encode(
            json.load(sys.stdin),
            add_generation_prompt=True,
            reasoning_effort=args.effort,
        )
    )
    print(json.dumps(ids))


if __name__ == "__main__":
    main()
