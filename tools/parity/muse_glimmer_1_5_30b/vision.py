"""Freeze post-media teacher-forced rows, then qualify a Program runner output.

python -m tools.parity.muse_glimmer_1_5_30b.vision DIR --freeze
ninfer_muse_glimmer_1_5_30b_program_runner ARTIFACT DIR/post-media.json OUT --chunk 128
python -m tools.parity.muse_glimmer_1_5_30b.vision DIR --logits OUT

DIR holds the frozen Vision fixtures from the standalone encoder qualification.
The sibling corpus.json supplies the longer text excerpts. Both reference Text arms
use the trained activation and global KV codecs. Score each production KV profile
against the same reference.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from tools.reference.muse_glimmer_1_5_30b.config import CFG, DEFAULT_CHECKPOINT
from tools.reference.muse_glimmer_1_5_30b.fixtures import load_corpus
from tools.reference.muse_glimmer_1_5_30b.model import Oracle
from tools.reference.muse_glimmer_1_5_30b.vision import GRIDS, vision, weights
from tools.reference.muse_glimmer_1_5_30b.weights import Weights

from .score import LogitFiles, score_case, summary


def cases(tokenizer, excerpts):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompts = [
        (
            "rectangle",
            ["odd"],
            "Describe the colors and pattern. The picture contains a series of adjacent bands of color. Their appearance changes steadily from left to right. There are also abrupt changes at the boundaries between different shades. At the top of the image, the background appears to be darker than it is at the bottom. What is the dominant color in the upper left corner?",
        ),
        (
            "interleaved",
            ["ramp", "movie", "single"],
            "Compare the first picture to the final frame. The first is a square with bright colors, whereas the final frame has a different aspect ratio. The video between them shows colors shifting with time. Describe which parts of the scene change the most and whether there is motion in the foreground. Explain how you reached your conclusion.",
        ),
    ]
    # Distinct fixed-length prose, code and documentation excerpts from the frozen
    # Text corpus. Pair them with different media, including an image/video pair.
    inputs = [
        ["ramp"],
        ["odd"],
        ["movie"],
        ["single"],
        ["medium"],
        ["contrast"],
        ["ramp", "movie"],
        ["single", "odd"],
        ["odd", "ramp"],
        ["medium", "single"],
        ["movie", "ramp"],
    ]
    for case, items in zip(excerpts, inputs, strict=True):
        task = encode("Does the preceding media illustrate the following excerpt?\n")
        prompts.append((case["name"], items, task + case["ids"][1:]))
    for name, items, tail in prompts:
        ids = encode(
            "<|begin_of_text|><|start|>user<|message|>Look at the following media:\n"
        )
        media = []
        for item in items:
            video = item in ("movie", "single")
            h, w = GRIDS[item]
            ids.extend(
                encode("<|vid_start|>Time: 0.0s" if video else "<|image_start|>")
            )
            media.append(
                {
                    "name": item,
                    "begin": len(ids),
                    "source": item + (".mkv" if video else ".png"),
                }
            )
            ids.extend([200091 if video else 200092] * (h * w // 4))
            ids.extend(encode("<|vid_end|>" if video else "<|image_end|>"))
            ids.extend(encode("\n"))
        start = len(ids) - 2
        ids.extend(encode(tail) if isinstance(tail, str) else tail)
        ids.extend(encode("<|eot|><|start|>assistant"))
        yield {"name": name, "ids": ids, "media": media, "start": start}


def compare(ref, candidate, case):
    ids = case["ids"][case["start"] :]
    return score_case([ref], [candidate], ids, ref.device)


@torch.inference_mode()
def freeze(root, checkpoint):
    excerpts = [c for c in load_corpus(root.parent) if len(c["ids"]) == 512]
    corpus = list(
        cases(Tokenizer.from_file(str(checkpoint / "tokenizer.json")), excerpts)
    )
    tower = weights(checkpoint)
    runs = [[], []]
    cached = {}
    for i, case in enumerate(corpus):
        for item in case["media"]:
            name = item["name"]
            if name not in cached:
                x = torch.from_numpy(
                    np.fromfile(root / (name + ".u8"), np.uint8)
                ).cuda()
                ref = (
                    torch.from_numpy(np.fromfile(root / (name + ".f32"), np.float32))
                    .cuda()
                    .reshape(-1, CFG.hidden)
                )
                cached[name] = (ref, vision(tower, x, *GRIDS[name], native=True))
            for run, features in zip(runs, cached[name]):
                run.append((i, item["begin"], features))
    del tower
    sequences = [torch.tensor(c["ids"]) for c in corpus]
    text = Weights(checkpoint)
    parts = []
    for precision, run in zip(["fp32", "native"], runs):
        model = Oracle(text, precision=precision)
        outputs = model.forward(sequences, vision_runs=tuple(run))
        for out, case in zip(outputs, corpus):
            z = model.logits(out.hidden[case["start"] :])
            path = root / (case["name"] + ".post.f32")
            if precision == "fp32":
                z.cpu().numpy().tofile(path)
            else:
                ref = (
                    torch.from_numpy(np.fromfile(path, np.float32)).cuda().reshape_as(z)
                )
                parts.append(compare(ref, z, case))
                case["native_lp"] = parts[-1]["cand_lp"].tolist()
        model.release_head()
    baseline = summary(parts)
    print("native:", baseline, interval(parts), flush=True)
    (root / "post-media.json").write_text(
        json.dumps({"cases": corpus, "native": baseline}, indent=2)
    )


def interval(parts):
    # Resample whole continuations rather than treating adjacent rows as independent.
    values = [p["ref_lp"] - p["cand_lp"] for p in parts]
    rows = np.concatenate(values)
    lengths = np.array([len(v) for v in values])
    sums = np.array([v.sum() for v in values])
    draws = np.random.default_rng(42).integers(len(parts), size=(10000, len(parts)))
    means = sums[draws].sum(1) / lengths[draws].sum(1)
    return {
        "n": len(rows),
        "delta": float(rows.mean()),
        "row_se": float(rows.std(ddof=1) / np.sqrt(len(rows))),
        "case_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def passes(native, actual, native_ci, program_ci):
    # FP32 is the oracle. The native arm estimates the precision envelope, not
    # a target likelihood. Only excess NLL indicates degraded likelihood on
    # the continuation tokens; lower NLL than FP32 is not a quality defect.
    bound = max(abs(x) for x in native_ci)
    return (
        actual["kl_mean"] <= 1.25 * native["kl_mean"] + 0.001
        and actual["top1"] >= native["top1"] - 0.03
        and program_ci[1] <= bound
    )


def score(root, directory):
    corpus = json.loads((root / "post-media.json").read_text())
    files = LogitFiles(directory, "fp32", torch.device("cuda"))
    parts = []
    for case in corpus["cases"]:
        name = case["name"]
        ref = (
            torch.from_numpy(np.fromfile(root / (name + ".post.f32"), np.float32))
            .cuda()
            .reshape(-1, CFG.vocab)
        )
        rows = torch.cat(list(files.blocks(name, len(case["ids"]))))[case["start"] :]
        parts.append(compare(ref, rows, case))
        print(name, summary(parts[-1:])["kl_mean"])
    native, actual = corpus["native"], summary(parts)
    print("native:", native, "\nprogram:", actual)
    program_nll = interval(parts)
    native_nll = interval(
        [
            {"ref_lp": p["ref_lp"], "cand_lp": np.asarray(c["native_lp"])}
            for c, p in zip(corpus["cases"], parts, strict=True)
        ]
    )
    print("Native NLL difference vs FP32:", native_nll)
    print("Program NLL difference vs FP32:", program_nll)
    if not passes(native, actual, native_nll["case_ci95"], program_nll["case_ci95"]):
        raise SystemExit("post-media logits outside the trained native envelope")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--logits", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.fixtures, args.checkpoint)
    else:
        score(args.fixtures, args.logits)
