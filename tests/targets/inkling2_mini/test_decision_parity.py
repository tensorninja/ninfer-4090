"""Statistics and the FP32 bar of `tools/parity/inkling2_mini/decision.py`."""

from __future__ import annotations

import json

import pytest

from tools.parity.inkling2_mini import decision as parity


def write(path, *requests, runs=None):
    lines = []
    for n, questions in enumerate(requests):
        record = {"format": "ninfer-decision-probabilities", "questions": questions}
        if runs:
            record["runs"] = {name: run[n] for name, run in runs.items()}
        lines.append(json.dumps(record))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_statistics_flips_and_bar(tmp_path):
    ref = write(tmp_path / "ref.jsonl", [[0.6, 0.4], [0.1, 0.2, 0.7]], [[0.5, 0.5]],
                runs={"float32/isolated": [[[0.55, 0.45], [0.1, 0.25, 0.65]], [[0.5, 0.5]]]})
    served = write(tmp_path / "served.jsonl", [[0.4, 0.6], [0.1, 0.2, 0.7]], [[0.5, 0.5]])
    stats = parity.statistics(parity.load(ref), parity.load(served))
    assert stats["questions"] == 3 and stats["options"] == 7 and stats["argmax_flips"] == 1
    assert stats["max_abs_dp"] == pytest.approx(0.2) and stats["mean_abs_dp"] == pytest.approx(0.4 / 7)
    bar = parity.statistics(parity.load(ref), parity.load(ref + "::float32/isolated"))
    assert bar["argmax_flips"] == 0 and bar["max_abs_dp"] == pytest.approx(0.05)
    assert parity.main([ref, served, "--bar", ref + "::float32/isolated"]) == 1
    assert parity.main([ref, ref + "::float32/isolated", "--bar", ref + "::float32/isolated"]) == 0


def test_mismatched_layouts_are_rejected(tmp_path):
    ref = write(tmp_path / "ref.jsonl", [[0.6, 0.4]])
    other = write(tmp_path / "other.jsonl", [[0.2, 0.3, 0.5]])
    with pytest.raises(ValueError):
        parity.statistics(parity.load(ref), parity.load(other))
