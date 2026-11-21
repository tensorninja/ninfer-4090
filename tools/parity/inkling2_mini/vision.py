"""Compare graph-replayed vision embeddings from the artifact with the FP32 checkpoint oracle."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runner", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("NINFER_INKLING2_CHECKPOINT")
    )
    p.add_argument(
        "--artifact", type=Path, default=os.environ.get("NINFER_INKLING2_MINI_WEIGHTS")
    )
    args = p.parse_args()
    if not args.artifact or not args.checkpoint:
        return 77
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([args.runner, args.artifact, tmp], check=True)
        for w, h in [(640, 480), (1280, 960)]:
            path = Path(tmp) / "reference.npy"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.reference.inkling2_mini.vision",
                    "--checkpoint",
                    str(args.checkpoint),
                    "--device",
                    "cuda",
                    "--test-size",
                    str(w),
                    str(h),
                    "--output",
                    str(path),
                ],
                check=True,
            )
            ref = np.load(path)
            got = (
                (
                    np.fromfile(Path(tmp) / f"vision-{w}.bf16", dtype="<u2").astype(
                        "<u4"
                    )
                    << 16
                )
                .view("<f4")
                .reshape(ref.shape)
            )
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            print(
                f"{w}x{h} shape={ref.shape} relative_l2={rel:.6g} max_abs={np.max(np.abs(got - ref)):.6g}"
            )
            if not rel < 0.05:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
