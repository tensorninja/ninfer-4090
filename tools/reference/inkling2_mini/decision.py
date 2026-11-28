"""Independent System One decision reference for Inkling 2 Mini.

    python -m tools.reference.inkling2_mini.decision \\
        --lora ADAPTER_DIR [--decision-head ADAPTER_DIR/decision_head.safetensors] \\
        (--typesafe-requests R.json[l] | --openai-requests R.json[l]) --out P.jsonl \\
        [--dtypes float64,float32] [--modes isolated,continuation,chunked,unbatched] \\
        [--chunk 256] [--batch-tokens 2048] [--temperature T]

Inputs are request bodies as clients send them: TypeSafe System One (`POST /v1/systemone`)
or OpenAI `POST /v1/decisions`, one JSON object per file or one per line of a `.jsonl` file.
OpenAI images must be inline base64 `data:image/...` URLs; `detail` is accepted and ignored.
The adapter is a PEFT directory (`lora.py`) and the head the trainer's
`decision_head.safetensors` (`systemone-pointer-head` v1). Nothing here reads
NInfer engine code, a converted `.lora.ninfer`, or training code.

Layout (kev, `kev-v1` escape `<|name|>` -> `<¦name¦>` on all caller text): the state row
`[STATE, state...]` and per question the branch
`[QUESTION, instructions..., (OPEN, option..., CLOSE)..., DECIDE]` with the Inkling delimiters
`<|unused_200011|>` .. `<|unused_200015|>`. TypeSafe text is kev's `render`/`option_text`;
both APIs reject a state above 65,536 tokens (delimiter included) by default. TypeSafe can
opt into truncation. Both reject a state plus branch above 73,728 tokens. An image in an
OpenAI state is `<|content_image|>` (200005) followed by `ceil(H/40) * ceil(W/40)`
placeholders (200054) whose rows are the FP32 Vision oracle's embeddings (`vision.py`,
native resolution padded to 40 pixels), rounded to BF16 in place of the token embedding.
OpenAI question instructions may hold `input_text` and `input_image` parts; an image renders
the same run inside the branch, and the state never sees it.

Question `k` is the causal row `state + branch_k` at positions `0 .. F + L - 1`. Its readouts
are the final normalized hidden (`ForwardOutput.hidden`: the final attention-residual read
plus `norm`, BF16; no unembed or softcap) at DECIDE and at each option CLOSE, and the pointer
head gives `p = softmax_i((W_k h_i + b_k) . (W_q h_d + b_q) / (sqrt(P) T))`. The head is
held as the serving artifact holds it: its tensors are rounded to BF16 once, then evaluated in
FP64; `T` is the head's or `--temperature`'s value rounded to FP32.

Modes (the reference's own split variation, against which an engine is qualified):

* `isolated`: each row is one forward from an empty state;
* `continuation`: the state is prefilled once, then each branch continues a copy of it;
* `chunked`: each row is prefilled in `--chunk`-token calls;
* `unbatched`: `isolated` with one row per call.

Rows (or branches) of all requests are evaluated together in `forward_many` calls of up to
`--batch-tokens` tokens: per-token stages share the expert decode while attention and the
short convolutions run per row, so batching changes only reduction shapes. Under the A4/A8
expert numerics those shapes matter: an FP32 last-bit difference that flips one BF16 rounding
changes NVFP4 codes, and 48 visits amplify it, so every mode (batching included) is its own
sample of the reference's split variation. The default FP64 evaluation removes it: its
modes agree exactly. An FP32 run of the same formula (`--dtypes float64,float32`) measures the
deviation natural FP32 precision causes, the bar `tools/parity/inkling2_mini/decision.py`
applies to a served result.

Output: one `ninfer-decision-probabilities` JSON line per request. `runs` maps each
`DTYPE/MODE` to its probabilities `[question][option]`; `questions` repeats the first run.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from safetensors import safe_open

from .config import CFG, DEFAULT_CHECKPOINT

RESULT_FORMAT = "ninfer-decision-probabilities"
FORMAT_VERSION = 1

# Delimiters (kev order) and Vision tokens of the Inkling vocabulary.
STATE, QUESTION, OPTION_OPEN, OPTION_CLOSE, DECIDE = 200011, 200012, 200013, 200014, 200015
DELIMITERS = {
    "state": "<|unused_200011|>",
    "question": "<|unused_200012|>",
    "option_open": "<|unused_200013|>",
    "option_close": "<|unused_200014|>",
    "decide": "<|unused_200015|>",
}
IMAGE_MARKER, IMAGE_PAD = 200005, 200054
CELL = 40

# kev serving limits: the state (delimiter included) and one row (state plus a branch).
MAX_STATE = 65536
MAX_ROW = MAX_STATE + 8192
MAX_OPTIONS = 255

HEAD_FORMAT = "systemone-pointer-head"
HEAD_FORMAT_VERSION = "1"
POINTER_DIM = 256
READOUT = "final_norm"
ESCAPE = "kev-v1"
HEAD_SHAPES = {
    "query.weight": (POINTER_DIM, CFG.hidden),
    "query.bias": (POINTER_DIM,),
    "key.weight": (POINTER_DIM, CFG.hidden),
    "key.bias": (POINTER_DIM,),
}
MODES = ("isolated", "continuation", "chunked", "unbatched")

_SPECIAL = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def fp32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def escape(text: str) -> str:
    """kev-v1: no caller text can produce a delimiter or other control token."""
    return _SPECIAL.sub(r"<¦\1¦>", text)


# ------------------------------------------------------------------ TypeSafe text (kev)


def kev_render(value: Any, indent: int = 0) -> str:
    """kev `api.render`: None is empty, scalars are `str()`, lists `- item` lines, objects
    `key: value` lines with nested containers indented two spaces per level."""
    pad = "  " * indent
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    if isinstance(value, list):
        return "\n".join(f"{pad}- {kev_render(x, indent + 1).lstrip()}" for x in value)
    return "\n".join(
        f"{pad}{k}:\n{kev_render(x, indent + 1)}" if isinstance(x, (dict, list)) else f"{pad}{k}: {kev_render(x)}"
        for k, x in value.items()
    )


def kev_option_text(name: str, description: Any) -> str:
    return name if description is None or description == "" else f"{name}: {kev_render(description)}"


@dataclass(frozen=True)
class Question:
    name: str
    instructions: tuple[str | dict, ...]  # texts and OpenAI `input_image` parts, in order
    options: tuple[str, ...]
    keys: tuple[str, ...]  # the names probabilities are reported under, in option order


def typesafe_questions(value: dict) -> tuple[Any, list[Question]]:
    """kev `to_record` over a System One body: `(state, questions)` in request order."""
    if not isinstance(value, dict) or "state" not in value:
        raise ValueError("a System One request needs a state")
    questions = value.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("a System One request needs a nonempty questions object")
    out = []
    for qid, q in questions.items():
        kind = q.get("type") if isinstance(q, dict) else None
        criteria = q.get("criteria") if isinstance(q, dict) else None
        if kind == "noul":
            c = criteria or {}
            if not isinstance(c, dict):
                raise ValueError(f"question {qid}: noul criteria must be an object")
            options, keys = [kev_option_text("no", c.get("false")), kev_option_text("yes", c.get("true"))], ["false", "true"]
        elif kind == "choice":
            if not isinstance(criteria, dict) or not 1 <= len(criteria) <= MAX_OPTIONS:
                raise ValueError(f"question {qid}: choice criteria must have 1..{MAX_OPTIONS} options")
            options, keys = [kev_option_text(k, v) for k, v in criteria.items()], list(criteria)
        elif kind == "score":
            if not isinstance(criteria, list) or not 1 <= len(criteria) <= MAX_OPTIONS:
                raise ValueError(f"question {qid}: score criteria must have 1..{MAX_OPTIONS} levels")
            options, keys = [kev_render(x) for x in criteria], [str(i) for i in range(len(criteria))]
        else:
            raise ValueError(f"question {qid}: type must be noul, choice or score")
        out.append(Question(qid, (kev_render(q.get("instructions")),), tuple(options), tuple(keys)))
    return value["state"], out


# ---------------------------------------------------------------------- OpenAI Decisions


def openai_state_parts(value: Any) -> list[str | dict]:
    """User messages flattened without a chat template; messages are joined by a blank line
    and adjacent text fragments coalesce."""
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        raise ValueError("OpenAI input must be a string or a user-message array")
    parts: list[str | dict] = []

    def text(fragment: Any) -> None:
        if not isinstance(fragment, str):
            raise ValueError("decision text must be a string")
        if parts and isinstance(parts[-1], str):
            parts[-1] += fragment
        else:
            parts.append(fragment)

    for index, message in enumerate(value):
        if not isinstance(message, dict) or message.get("role") != "user" or message.get("type", "message") != "message":
            raise ValueError("only user messages are supported")
        if index:
            text("\n\n")
        content = message.get("content")
        if isinstance(content, str):
            text(content)
            continue
        if not isinstance(content, list):
            raise ValueError("message content must be text or an array")
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "input_text":
                text(part.get("text"))
            elif kind == "input_image":
                parts.append(part)
            else:
                raise ValueError("decision state supports only input_text and input_image")
    return parts


def openai_questions(value: dict) -> list[Question]:
    questions = value.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= 200:
        raise ValueError("a decision needs 1 to 200 questions")
    out = []
    for question in questions:
        kind = question.get("type")
        if kind == "predicate":
            labels, descriptions, keys = ["no", "yes"], ["", ""], ["false", "true"]
        elif kind == "choice":
            entries = question.get("choices")
            if not isinstance(entries, list) or not 2 <= len(entries) <= MAX_OPTIONS:
                raise ValueError(f"a choice needs 2 to {MAX_OPTIONS} options")
            values = [e.get("value") for e in entries]
            if any(not isinstance(v, (str, bool)) for v in values):
                raise ValueError("choice values must be strings or booleans")
            boolean = any(isinstance(v, bool) for v in values)
            labels = [json.dumps(v, ensure_ascii=False) if boolean else v for v in values]
            descriptions = [e.get("description", "") for e in entries]
            keys = labels
        elif kind == "score":
            entries = question.get("levels")
            if not isinstance(entries, list) or not 2 <= len(entries) <= 10:
                raise ValueError("a score needs 2 to 10 levels")
            labels = [e.get("label") for e in entries]
            descriptions = [e.get("description", "") for e in entries]
            keys = labels
        else:
            raise ValueError("questions must be predicate, choice or score")
        if any(not isinstance(x, str) for x in (*labels, *descriptions)):
            raise ValueError("option labels and descriptions must be text")
        options = tuple(label + (": " + d if d else "") for label, d in zip(labels, descriptions))
        instructions = openai_instructions(question.get("instructions"))
        out.append(Question(str(question.get("name", "")), instructions, options, tuple(keys)))
    return out


def openai_instructions(value: Any) -> tuple[str | dict, ...]:
    """A question's instructions: a string, or `input_text` and `input_image` parts whose
    adjacent texts coalesce."""
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list) or not value:
        raise ValueError("question instructions must be text or a nonempty part array")
    parts: list[str | dict] = []
    for part in value:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "input_text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("decision text must be a string")
            if parts and isinstance(parts[-1], str):
                parts[-1] += text
            else:
                parts.append(text)
        elif kind == "input_image":
            parts.append(part)
        else:
            raise ValueError("question instructions support only input_text and input_image")
    return tuple(parts)


# --------------------------------------------------------------------------- images


def decode_image(data: bytes) -> np.ndarray:
    """HWC RGB8 of encoded image bytes; alpha is composited on the 8-pixel 204/153
    checkerboard (the pinned vLLM `processing.py` recipe)."""
    from PIL import Image

    if data.startswith(b"\xff\xd8") and not data.endswith(b"\xff\xd9"):
        data += b"\xff\xd9"
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if not image.has_transparency_data:
            return np.array(image.convert("RGB"), dtype=np.uint8)
        rgba = np.array(image.convert("RGBA")).astype(np.uint16)
    height, width, _ = rgba.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    blended = rgba[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127
    return (blended // 255).astype(np.uint8)


def image_rgb(part: dict) -> np.ndarray:
    url = part.get("image_url")
    if not isinstance(url, str) or not url.startswith("data:image/"):
        raise ValueError("reference images must be inline base64 image data URLs")
    header, separator, payload = url.partition(",")
    if not separator or not header.endswith(";base64"):
        raise ValueError("reference images need base64 data URLs")
    return decode_image(base64.b64decode(payload, validate=True))


# --------------------------------------------------------------------------- layout


@dataclass
class Branch:
    ids: list[int]
    options: tuple[int, ...]  # branch-relative offsets of each option's CLOSE
    decide: int  # branch-relative offset of DECIDE (the last token)
    # (branch offset of the first placeholder, rows, cols, RGB8) per question image, in order.
    images: list[tuple[int, int, int, np.ndarray]] = field(default_factory=list)


@dataclass
class Prepared:
    surface: str
    state: list[int]
    branches: list[Branch]
    questions: list[Question]
    state_truncated: bool = False
    # (state offset of the first placeholder, rows, cols, RGB8) per image, in order.
    images: list[tuple[int, int, int, np.ndarray]] = field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return len(self.state) + sum(len(b.ids) for b in self.branches)


def layout_branches(encode: Callable[[str], list[int]], state_len: int, questions: list[Question]) -> list[Branch]:
    branches = []
    for q in questions:
        ids, images = [QUESTION], []
        for part in q.instructions:
            if isinstance(part, str):
                ids += encode(part)
                continue
            rgb = image_rgb(part)
            rows, cols = math.ceil(rgb.shape[0] / CELL), math.ceil(rgb.shape[1] / CELL)
            ids.append(IMAGE_MARKER)
            images.append((len(ids), rows, cols, rgb))
            ids += [IMAGE_PAD] * (rows * cols)
        closes = []
        for option in q.options:
            ids += [OPTION_OPEN, *encode(option), OPTION_CLOSE]
            closes.append(len(ids) - 1)
        ids.append(DECIDE)
        if state_len + len(ids) > MAX_ROW:
            raise ValueError(f"question {q.name!r}: state plus branch is {state_len + len(ids)} tokens, above {MAX_ROW}")
        branches.append(Branch(ids, tuple(closes), len(ids) - 1, images))
    return branches


class Encoder:
    """The checkpoint's own tokenizer (`tokenizer.json`), with the kev-v1 escape."""

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        ids = dict(zip(DELIMITERS, (STATE, QUESTION, OPTION_OPEN, OPTION_CLOSE, DECIDE)))
        for name, token in DELIMITERS.items():
            expected = ids[name]
            if self.tokenizer.token_to_id(token) != expected:
                raise ValueError(f"delimiter {token} is not token {expected} in this tokenizer")

    def __call__(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("decision text must be a string")
        return self.tokenizer.encode(escape(text), add_special_tokens=False).ids


def prepare_typesafe(value: dict, encode: Encoder, *, truncate_states: bool = False) -> Prepared:
    state_value, questions = typesafe_questions(value)
    text = encode(kev_render(state_value))
    if len(text) + 1 > MAX_STATE and not truncate_states:
        raise ValueError(f"state is {len(text) + 1:,} tokens, over the {MAX_STATE:,}-token limit")
    state = [STATE, *text[: MAX_STATE - 1]]
    return Prepared(
        "typesafe", state, layout_branches(encode, len(state), questions), questions, len(text) + 1 > MAX_STATE
    )


def prepare_openai(value: dict, encode: Encoder) -> Prepared:
    if not isinstance(value, dict) or "input" not in value:
        raise ValueError("an OpenAI decision request needs an input")
    questions = openai_questions(value)
    state, images = [STATE], []
    for part in openai_state_parts(value["input"]):
        if isinstance(part, str):
            state += encode(part)
            continue
        rgb = image_rgb(part)
        rows, cols = math.ceil(rgb.shape[0] / CELL), math.ceil(rgb.shape[1] / CELL)
        state.append(IMAGE_MARKER)
        images.append((len(state), rows, cols, rgb))
        state += [IMAGE_PAD] * (rows * cols)
    if len(state) > MAX_STATE:
        raise ValueError(f"state is {len(state)} tokens, above {MAX_STATE}")
    return Prepared("openai", state, layout_branches(encode, len(state), questions), questions, False, images)


def load_requests(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    values = [json.loads(line) for line in text.splitlines() if line.strip()] if path.suffix == ".jsonl" else [json.loads(text)]
    if not values:
        raise ValueError(f"{path} holds no requests")
    return values


# ---------------------------------------------------------------------- pointer head


@dataclass(frozen=True)
class PointerHead:
    query_weight: torch.Tensor  # FP64 values of the BF16-rounded hand-off tensors
    query_bias: torch.Tensor
    key_weight: torch.Tensor
    key_bias: torch.Tensor
    temperature: float  # FP32 value

    def probabilities(self, options: torch.Tensor, decide: torch.Tensor, temperature: float | None = None) -> list[float]:
        """Softmax over one question's options from BF16 readouts `[K, hidden]` and `[hidden]`."""
        t = self.temperature if temperature is None else fp32(temperature)
        q = self.query_weight @ decide.to("cpu", torch.float64) + self.query_bias
        k = options.to("cpu", torch.float64) @ self.key_weight.T + self.key_bias
        return torch.softmax((k @ q) / (math.sqrt(POINTER_DIM) * t), dim=0).tolist()


def load_head(path: Path) -> PointerHead:
    """Read and validate a `decision_head.safetensors` hand-off file."""
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = dict(source.metadata() or {})
        tensors = {name: source.get_tensor(name) for name in source.keys()}

    def field_(name: str) -> str:
        if name not in meta:
            raise ValueError(f"{path} metadata lacks {name!r}")
        return meta[name]

    if field_("format") != HEAD_FORMAT or field_("format_version") != HEAD_FORMAT_VERSION:
        raise ValueError(f"{path} is not a {HEAD_FORMAT} v{HEAD_FORMAT_VERSION} file")
    checks = (
        ("pointer_dim", int(field_("pointer_dim")), POINTER_DIM),
        ("hidden_size", int(field_("hidden_size")), CFG.hidden),
        ("logit_scale", field_("logit_scale"), repr(1 / math.sqrt(POINTER_DIM))),
        ("readout", field_("readout"), READOUT),
        ("escape", field_("escape"), ESCAPE),
        ("delimiters", json.loads(field_("delimiters")), DELIMITERS),
    )
    for name, actual, expected in checks:
        if actual != expected:
            raise ValueError(f"{path} {name} is {actual!r}, expected {expected!r}")
    temperature = fp32(float(field_("temperature")))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"{path} temperature {temperature} is not positive and finite")
    if set(tensors) != set(HEAD_SHAPES):
        raise ValueError(f"{path} holds {sorted(tensors)}, expected {sorted(HEAD_SHAPES)}")
    for name, shape in HEAD_SHAPES.items():
        t = tensors[name]
        if t.dtype not in (torch.float32, torch.bfloat16) or tuple(t.shape) != shape:
            raise ValueError(f"{path} {name} is {t.dtype} {tuple(t.shape)}, expected float32 {shape}")
    held = {name: t.to(torch.bfloat16).to(torch.float64) for name, t in tensors.items()}
    return PointerHead(held["query.weight"], held["query.bias"], held["key.weight"], held["key.bias"], temperature)


# ------------------------------------------------------------------------ evaluation


@dataclass
class Job:
    """One sequence to run: `inputs` (ids or BF16 embeddings) after `start`'s prefix (None:
    empty), collecting the final hidden at `readouts` (offsets into `inputs`)."""

    inputs: torch.Tensor
    readouts: tuple[int, ...]
    start: Any = None  # SequenceState snapshot to continue, copied per job
    keep_state: bool = False
    hidden: torch.Tensor | None = None
    state: Any = None


def run_jobs(oracle, jobs: list[Job], chunk: int | None, batch_tokens: int) -> None:
    """Run every job, `chunk` tokens per call (None: whole), grouping jobs into
    `forward_many` calls of up to `batch_tokens` tokens."""
    from .state import SequenceState

    groups: list[list[Job]] = []
    for job in jobs:
        if groups and sum(j.inputs.shape[0] for j in groups[-1]) + job.inputs.shape[0] <= batch_tokens:
            groups[-1].append(job)
        else:
            groups.append([job])
    for group in groups:
        states = [SequenceState(oracle.device) if j.start is None else j.start.snapshot() for j in group]
        collected: list[list[torch.Tensor]] = [[] for _ in group]
        longest = max(j.inputs.shape[0] for j in group)
        step = longest if chunk is None else chunk
        for begin in range(0, longest, step):
            live = [n for n, j in enumerate(group) if begin < j.inputs.shape[0]]
            outs = oracle.forward_many(
                [group[n].inputs[begin : begin + step] for n in live], [states[n] for n in live], logits="none", keep_visits=False
            )
            for n, out in zip(live, outs):
                wanted = [r - begin for r in group[n].readouts if begin <= r < begin + out.hidden.shape[0]]
                if wanted:
                    collected[n].append(out.hidden[wanted])
        for n, job in enumerate(group):
            job.hidden = torch.cat(collected[n]) if collected[n] else None
            job.state = states[n] if job.keep_state else None
        del states


def state_inputs(oracle, prepared: Prepared, vision: Callable[[np.ndarray], torch.Tensor]) -> torch.Tensor:
    """Token ids of a text state, else BF16 embeddings with the Vision rows in place."""
    return embedded_inputs(oracle, prepared.state, prepared.images, vision)


def embedded_inputs(
    oracle, ids: list[int], images: list[tuple[int, int, int, np.ndarray]], vision: Callable[[np.ndarray], torch.Tensor]
) -> torch.Tensor:
    """Token ids of a text sequence, else BF16 embeddings with the Vision rows in place."""
    tokens = torch.tensor(ids)
    if not images:
        return tokens
    x = oracle.embed(tokens.to(oracle.device)).clone()
    for offset, rows, cols, rgb in images:
        cells = vision(rgb).to(oracle.device)
        if cells.shape != (rows * cols, CFG.hidden):
            raise ValueError(f"Vision returned {tuple(cells.shape)} rows for a {rows}x{cols} grid")
        x[offset : offset + rows * cols] = cells.to(torch.bfloat16)
    return x


def evaluate(
    oracle,
    head: PointerHead,
    decisions: list[Prepared],
    mode: str,
    *,
    chunk: int,
    batch_tokens: int,
    temperature: float | None,
    vision: Callable[[np.ndarray], torch.Tensor],
) -> list[list[list[float]]]:
    """Probabilities `[decision][question][option]` under one evaluation mode."""
    device = oracle.device
    states = [state_inputs(oracle, d, vision) for d in decisions]

    def branch_inputs(n: int, branch: Branch, with_state: bool) -> torch.Tensor:
        inputs = embedded_inputs(oracle, branch.ids, branch.images, vision)
        if not with_state:
            return inputs
        state = states[n]
        if state.dim() == 1 and inputs.dim() == 1:
            return torch.cat([state, inputs])
        if state.dim() == 1:
            state = oracle.embed(state.to(device))
        if inputs.dim() == 1:
            inputs = oracle.embed(inputs.to(device))
        return torch.cat([state, inputs])

    jobs: list[tuple[int, Job]] = []
    if mode in ("isolated", "chunked", "unbatched"):
        for n, d in enumerate(decisions):
            f = len(d.state)
            for b in d.branches:
                jobs.append((n, Job(branch_inputs(n, b, True), tuple(f + o for o in (*b.options, b.decide)))))
        run_jobs(
            oracle,
            [j for _, j in jobs],
            chunk if mode == "chunked" else None,
            1 if mode == "unbatched" else batch_tokens,
        )
    elif mode == "continuation":
        prefixes = [Job(states[n], (), keep_state=True) for n in range(len(decisions))]
        run_jobs(oracle, prefixes, None, batch_tokens)
        for n, d in enumerate(decisions):
            for b in d.branches:
                jobs.append((n, Job(branch_inputs(n, b, False), (*b.options, b.decide), start=prefixes[n].state)))
        run_jobs(oracle, [j for _, j in jobs], None, batch_tokens)
        del prefixes
    else:
        raise ValueError(f"unknown mode {mode!r}")
    results: list[list[list[float]]] = [[] for _ in decisions]
    for n, job in jobs:
        rows = job.hidden
        results[n].append(head.probabilities(rows[:-1], rows[-1], temperature))
    return results


# ------------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.reference.inkling2_mini.decision",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--lora", type=Path, help="PEFT adapter directory (omit for the base model)")
    parser.add_argument("--decision-head", type=Path, help="default: LORA/decision_head.safetensors")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--typesafe-requests", type=Path, help="System One bodies, .json or .jsonl")
    parser.add_argument("--systemone-truncate-states", action="store_true", help="truncate overlong TypeSafe states")
    inputs.add_argument("--openai-requests", type=Path, help="/v1/decisions bodies, .json or .jsonl")
    parser.add_argument("--out", type=Path, required=True, help="JSONL, one line per request")
    parser.add_argument("--modes", default="isolated", help=f"comma list of {','.join(MODES)}")
    parser.add_argument("--dtypes", default="float64", help="comma list of oracle compute dtypes: float64, float32")
    parser.add_argument("--chunk", type=int, default=256, help="tokens per call in chunked mode")
    parser.add_argument("--batch-tokens", type=int, default=2048, help="tokens per forward_many call")
    parser.add_argument("--temperature", type=float, help="override the head's temperature")
    parser.add_argument("--emit-tokens", action="store_true", help="include the token layout in the output")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    modes = [m for m in args.modes.split(",") if m]
    if not modes or any(m not in MODES for m in modes):
        parser.error(f"--modes must list {', '.join(MODES)}")
    dtypes = [t for t in args.dtypes.split(",") if t]
    if not dtypes or any(t not in ("float64", "float32") for t in dtypes):
        parser.error("--dtypes must list float64 and/or float32")
    if args.chunk <= 0 or args.batch_tokens <= 0:
        parser.error("--chunk and --batch-tokens must be positive")
    if args.temperature is not None and not (math.isfinite(args.temperature) and args.temperature > 0):
        parser.error("--temperature must be positive and finite")
    head_path = args.decision_head or (args.lora / "decision_head.safetensors" if args.lora else None)
    if head_path is None:
        parser.error("--decision-head is required without --lora")
    try:
        head = load_head(head_path)
        encode = Encoder(args.checkpoint)
        if args.typesafe_requests:
            decisions = [prepare_typesafe(v, encode, truncate_states=args.systemone_truncate_states)
                         for v in load_requests(args.typesafe_requests)]
        else:
            decisions = [prepare_openai(v, encode) for v in load_requests(args.openai_requests)]
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))
    temperature = head.temperature if args.temperature is None else fp32(args.temperature)

    from .lora import LoraAdapter
    from .model import Oracle
    from .vision import vision_embeddings
    from .weights import Weights

    started = time.perf_counter()
    weights = Weights(args.checkpoint)
    lora = LoraAdapter(args.lora, weights.device) if args.lora else None
    oracles = {t: Oracle(weights, getattr(torch, t), lora=lora) for t in dtypes}
    print(f"LOAD: {time.perf_counter() - started:.1f}s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    # Each distinct decoded image's Vision rows, computed once for every use and mode.
    cells: dict[tuple, torch.Tensor] = {}

    def vision(rgb: np.ndarray) -> torch.Tensor:
        key = (rgb.shape, hashlib.sha256(rgb.tobytes()).digest())
        if key not in cells:
            cells[key] = vision_embeddings(rgb, args.checkpoint, str(weights.device))
        return cells[key]

    questions = sum(len(d.branches) for d in decisions)
    runs = [(t, m) for t in dtypes for m in modes]
    results: dict[str, list[list[list[float]]]] = {}
    seconds: dict[str, float] = {}
    with torch.inference_mode():
        for dtype, mode in runs:
            run = f"{dtype}/{mode}"
            started = time.perf_counter()
            results[run] = evaluate(
                oracles[dtype],
                head,
                decisions,
                mode,
                chunk=args.chunk,
                batch_tokens=args.batch_tokens,
                temperature=temperature,
                vision=vision,
            )
            torch.cuda.synchronize()
            seconds[run] = time.perf_counter() - started
            print(
                f"RUN {run}: decisions={len(decisions)} questions={questions} "
                f"seconds={seconds[run]:.1f} per_question={seconds[run] / questions:.2f}"
            )
    first = f"{runs[0][0]}/{runs[0][1]}"
    for run in list(results)[1:]:
        pairs = [(qa, qb) for x, y in zip(results[first], results[run]) for qa, qb in zip(x, y)]
        dp = [abs(a - b) for qa, qb in pairs for a, b in zip(qa, qb)]
        flips = sum(qa.index(max(qa)) != qb.index(max(qb)) for qa, qb in pairs)
        print(f"DIFF {run} vs {first}: max |dp| {max(dp):.3e} mean |dp| {sum(dp) / len(dp):.3e} argmax flips {flips}")
    if torch.cuda.is_available():
        print(f"CUDA_PEAK: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    lines = []
    for n, d in enumerate(decisions):
        record = {
            "format": RESULT_FORMAT,
            "format_version": FORMAT_VERSION,
            "surface": d.surface,
            "temperature": temperature,
            "state_tokens": len(d.state),
            "input_tokens": d.input_tokens,
            "state_truncated": d.state_truncated,
            "images": [[rows, cols] for _, rows, cols, _ in d.images],
            "question_images": [[[rows, cols] for _, rows, cols, _ in b.images] for b in d.branches],
            "names": [q.name for q in d.questions],
            "keys": [list(q.keys) for q in d.questions],
            "questions": results[first][n],
            "runs": {run: results[run][n] for run in results},
            "seconds_per_question": {run: seconds[run] / questions for run in results},
        }
        if args.emit_tokens:
            record["tokens"] = {
                "state": d.state,
                "branches": [{"ids": b.ids, "options": list(b.options), "decide": b.decide} for b in d.branches],
            }
        lines.append(json.dumps(record, ensure_ascii=False))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
