import os
from pathlib import Path

import pytest
import torch

from tools.reference.inkling2_mini.config import DEFAULT_CHECKPOINT
from tools.reference.inkling2_mini.dspark import DraftOracle


def test_checkpoint_draft_history():
    root = Path(os.environ.get("NINFER_INKLING2_CHECKPOINT", DEFAULT_CHECKPOINT))
    if not (root / "mtp.safetensors").is_file():
        pytest.skip("requires the Inkling 2 Mini checkpoint")
    oracle = DraftOracle(root)
    taps = torch.randn(
        (3, 4, 2304), generator=torch.Generator().manual_seed(42)
    ).bfloat16()
    logits = oracle.logits(taps, 200004)
    assert logits.shape == (7, 200058) and logits.dtype == torch.bfloat16
    assert logits.isfinite().all() and logits.abs().max() <= 30
    history = logits.argmax(1)[:6]
    assert torch.equal(logits, oracle.logits(taps, 200004, history))
    history[4] = (history[4] + 1) % 200058
    forced = oracle.logits(taps, 200004, history)
    assert torch.equal(forced[:5], logits[:5])
    assert not torch.equal(forced[5], logits[5])
