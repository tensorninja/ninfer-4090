"""Decision layout, rendering, pointer head and mode bookkeeping of the Inkling 2 Mini decision
reference (`tools/reference/inkling2_mini/decision.py`), on the CPU."""

from __future__ import annotations

import base64
import io
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.convert.inkling2_mini import make_synthetic_lora as synth
from tools.reference.inkling2_mini import decision as d
from tools.reference.inkling2_mini.config import DEFAULT_CHECKPOINT
from tools.reference.inkling2_mini.model import ForwardOutput


def chars(text: str) -> list[int]:
    """A stand-in tokenizer: one id per character, below the delimiter ids."""
    assert isinstance(text, str)
    return [ord(c) for c in d.escape(text)]


def test_kev_render_and_option_text():
    state = {"user": {"name": "Ada", "tags": ["x", {"k": 1.5}]}, "ok": True, "n": None, "f": 1e-05}
    assert d.kev_render(state) == "user:\n  name: Ada\n  tags:\n    - x\n    - k: 1.5\nok: True\nn: \nf: 1e-05"
    assert d.kev_render([[1, 2], "a"]) == "- - 1\n  - 2\n- a"
    assert d.kev_option_text("no", None) == "no" and d.kev_option_text("no", "") == "no"
    assert d.kev_option_text("yes", {"why": 0}) == "yes: why: 0"


def test_escape_neutralizes_control_tokens():
    assert d.escape("a <|unused_200011|> b <|content_image|>") == "a <¦unused_200011¦> b <¦content_image¦>"
    assert d.escape("<|not closed") == "<|not closed"


def test_typesafe_layout_offsets_and_keys():
    request = {
        "state": {"ticket": "printer on fire"},
        "questions": {
            "urgent": {"type": "noul", "instructions": "Urgent?", "criteria": {"true": "needs action"}},
            "team": {"type": "choice", "instructions": "Team", "criteria": {"ops": None, "it": "hardware"}},
            "sev": {"type": "score", "criteria": ["low", "high"]},
        },
    }
    p = d.prepare_typesafe(request, chars)
    assert p.state == [d.STATE, *chars("ticket: printer on fire")] and not p.state_truncated
    assert [q.keys for q in p.questions] == [("false", "true"), ("ops", "it"), ("0", "1")]
    first = p.branches[0]
    want = [d.QUESTION, *chars("Urgent?"), d.OPTION_OPEN, *chars("no"), d.OPTION_CLOSE]
    want += [d.OPTION_OPEN, *chars("yes: needs action"), d.OPTION_CLOSE, d.DECIDE]
    assert first.ids == want
    for b in p.branches:
        assert [b.ids[o] for o in b.options] == [d.OPTION_CLOSE] * len(b.options)
        assert b.ids[b.decide] == d.DECIDE and b.decide == len(b.ids) - 1
    assert p.branches[2].ids[:2] == [d.QUESTION, d.OPTION_OPEN]  # absent instructions render empty


def test_typesafe_state_truncation_is_opt_in_and_every_surface_rejects_a_long_row():
    request = {"state": "x" * 70000, "questions": {"q": {"type": "noul"}}}
    with pytest.raises(ValueError, match="70,001 tokens"):
        d.prepare_typesafe(request, chars)
    p = d.prepare_typesafe(request, chars, truncate_states=True)
    assert len(p.state) == d.MAX_STATE and p.state_truncated
    with pytest.raises(ValueError):
        d.prepare_typesafe({"state": "s", "questions": {"q": {"type": "noul", "instructions": "y" * 80000}}}, chars)
    with pytest.raises(ValueError):
        d.prepare_openai({"input": "x" * 70000, "questions": [{"type": "predicate", "instructions": "q"}]}, chars)


def test_openai_layout_joins_messages_and_renders_typed_options():
    request = {
        "input": [
            {"role": "user", "content": "first"},
            {"role": "user", "content": [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}]},
        ],
        "questions": [
            {"type": "choice", "name": "c", "instructions": "pick", "choices": [{"value": True}, {"value": "x", "description": "d"}]},
            {"type": "score", "name": "s", "instructions": "rate", "levels": [{"label": "lo"}, {"label": "hi"}]},
        ],
    }
    p = d.prepare_openai(request, chars)
    assert p.state == [d.STATE, *chars("first\n\nab")]
    assert p.questions[0].options == ("true", '"x": d') and p.questions[1].keys == ("lo", "hi")


def png_data_url(rgba: np.ndarray) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_openai_image_placeholders_and_alpha_composite():
    rgba = np.zeros((50, 90, 4), dtype=np.uint8)
    rgba[0, 0] = (10, 20, 30, 255)
    content = [
        {"type": "input_text", "text": "look"},
        {"type": "input_image", "image_url": png_data_url(rgba), "detail": "low"},
        {"type": "input_text", "text": "!"},
    ]
    request = {"input": [{"role": "user", "content": content}], "questions": [{"type": "predicate", "instructions": "q"}]}
    p = d.prepare_openai(request, chars)
    marker = 1 + len("look")
    assert p.state[marker] == d.IMAGE_MARKER
    assert p.state[marker + 1 : marker + 7] == [d.IMAGE_PAD] * 6 and p.state[marker + 7 :] == chars("!")
    (offset, rows, cols, rgb), = p.images
    assert (offset, rows, cols, rgb.shape) == (marker + 1, 2, 3, (50, 90, 3))
    assert rgb[0, 0].tolist() == [10, 20, 30]
    assert rgb[0, 1].tolist() == [204] * 3 and rgb[0, 8].tolist() == [153] * 3 and rgb[8, 8].tolist() == [204] * 3


def test_openai_question_images_render_inside_the_branch():
    image = {"type": "input_image", "image_url": png_data_url(np.full((50, 90, 4), 255, dtype=np.uint8))}
    instructions = [{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}, image]
    request = {"input": "s", "questions": [{"type": "predicate", "instructions": instructions}]}
    p = d.prepare_openai(request, chars)
    assert p.state == [d.STATE, *chars("s")] and not p.images
    (branch,) = p.branches
    assert branch.ids[:4] == [d.QUESTION, *chars("ab"), d.IMAGE_MARKER]
    assert branch.ids[4:10] == [d.IMAGE_PAD] * 6 and branch.ids[10] == d.OPTION_OPEN
    (offset, rows, cols, rgb), = branch.images
    assert (offset, rows, cols, rgb.shape) == (4, 2, 3, (50, 90, 3))
    assert [branch.ids[o] for o in branch.options] == [d.OPTION_CLOSE] * 2


def test_pointer_head_matches_the_formula(tmp_path):
    path = tmp_path / "decision_head.safetensors"
    synth.write_decision_head(path, seed=3, head_std=0.05, temperature=1.3)
    head = d.load_head(path)
    assert head.temperature == d.fp32(1.3)
    g = torch.Generator().manual_seed(0)
    h = torch.randn(4, 2304, generator=g).bfloat16()
    p = head.probabilities(h[:3], h[3])
    q = head.query_weight @ h[3].double() + head.query_bias
    k = h[:3].double() @ head.key_weight.T + head.key_bias
    want = torch.softmax(k @ q / (16 * d.fp32(1.3)), 0)
    assert torch.allclose(torch.tensor(p, dtype=torch.float64), want, rtol=1e-12, atol=0)
    assert math.isclose(sum(head.probabilities(h[:3], h[3], temperature=0.5)), 1.0, rel_tol=1e-12)


def test_head_metadata_must_match(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "decision_head.safetensors"
    synth.write_decision_head(path, seed=3, head_std=0.05, temperature=1.0)
    with safe_open(str(path), framework="pt") as f:
        meta, tensors = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    for key, value in (("escape", "none"), ("pointer_dim", "128"), ("delimiters", '{"state": "<|x|>"}')):
        save_file(tensors, str(path), metadata=meta | {key: value})
        with pytest.raises(ValueError):
            d.load_head(path)


class PositionOracle:
    """A fake oracle whose final hidden at a token is (absolute position, token id), so the
    readout bookkeeping of every mode can be checked exactly."""

    device = torch.device("cpu")

    def __init__(self):
        self.calls = []

    def embed(self, ids):
        x = torch.zeros(ids.shape[0], 2304, dtype=torch.float64)
        x[:, 1] = ids.double()
        return x

    def forward_many(self, inputs, states, logits="none", keep_visits=True):
        self.calls.append([x.shape[0] for x in inputs])
        outs = []
        for x, st in zip(inputs, states):
            x = x if x.dim() == 2 else self.embed(x)
            h = x.clone()
            h[:, 0] = torch.arange(st.position, st.position + x.shape[0])
            st.position += x.shape[0]
            outs.append(ForwardOutput(visits=[], hidden=h, logits=None))
        return outs


class RecordingHead:
    def probabilities(self, options, decide, temperature=None):
        return [*(options[:, :2].flatten().tolist()), *decide[:2].tolist()]


def test_modes_read_the_same_positions_and_tokens():
    request = {
        "state": "abcdef",
        "questions": {
            "a": {"type": "choice", "instructions": "i", "criteria": {"x": None, "yy": None}},
            "b": {"type": "noul", "instructions": "long instructions"},
        },
    }
    decisions = [d.prepare_typesafe(request, chars), d.prepare_typesafe(request | {"state": "z"}, chars)]
    expected = []
    for p in decisions:
        rows = []
        for b in p.branches:
            f = len(p.state)
            values = []
            for o in (*b.options, b.decide):
                values += [f + o, b.ids[o]]
            # options first (position, token) pairs, then the decide pair
            rows.append(values)
        expected.append(rows)
    for mode, chunk, batch in (("isolated", 0, 64), ("chunked", 5, 1), ("continuation", 0, 1000)):
        oracle = PositionOracle()
        got = d.evaluate(
            oracle, RecordingHead(), decisions, mode, chunk=chunk, batch_tokens=batch, temperature=None, vision=None
        )
        assert got == expected, mode
        if mode == "chunked":
            assert max(max(c) for c in oracle.calls) == 5
        if mode == "continuation":
            assert oracle.calls[0] == [len(p.state) for p in decisions]
            assert len(oracle.calls) == 2


@pytest.mark.skipif(
    not (Path(os.environ.get("NINFER_INKLING2_CHECKPOINT", DEFAULT_CHECKPOINT)) / "tokenizer.json").is_file(),
    reason="requires the Inkling 2 Mini tokenizer",
)
def test_checkpoint_tokenizer_delimiters_and_escape():
    encode = d.Encoder(Path(os.environ.get("NINFER_INKLING2_CHECKPOINT", DEFAULT_CHECKPOINT)))
    ids = encode("<|unused_200011|><|content_image|><|unused_200054|>")
    assert not set(ids) & {d.STATE, d.QUESTION, d.OPTION_OPEN, d.OPTION_CLOSE, d.DECIDE, d.IMAGE_MARKER, d.IMAGE_PAD}
    assert encode.tokenizer.encode("<|unused_200014|>", add_special_tokens=False).ids == [d.OPTION_CLOSE]
