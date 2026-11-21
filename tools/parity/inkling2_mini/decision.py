"""Compare decision probabilities against the Inkling 2 Mini FP64 decision reference.

    python -m tools.parity.inkling2_mini.decision REFERENCE CANDIDATE [--bar BAR] [--json]

Every file is a `ninfer-decision-probabilities` JSONL with one line per request, in the same
request order (`tools/reference/inkling2_mini/decision.py` writes them; a served dump uses the
same format). A file's probabilities are its `questions` field, or a run that the reference
recorded under `runs`, selected as `FILE::RUN` (for example `ref.jsonl::float32/isolated`).

The statistics of `CANDIDATE` against `REFERENCE` are taken over every option probability
(`|dp|` mean, p95 and max), over every question (the max `|dp|` within a question), and as
argmax flips (questions whose most likely option differs). With `--bar` (normally the FP32
evaluation of the same requests by the reference), the same statistics of `BAR` against
`REFERENCE` are the bar: the candidate passes when none of its statistics exceeds the bar's.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

STATISTICS = ("mean_abs_dp", "p95_abs_dp", "max_abs_dp", "p95_question_max_dp", "argmax_flips")


def load(spec: str) -> list[list[list[float]]]:
    path, _, run = spec.partition("::")
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"{path} holds no records")
    out = []
    for n, record in enumerate(records):
        questions = record["runs"][run] if run else record["questions"]
        if not questions or any(not q or not math.isclose(sum(q), 1.0, abs_tol=1e-6) for q in questions):
            raise ValueError(f"{path} line {n + 1}: questions are not probability vectors")
        out.append(questions)
    return out


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolation quantile (numpy's default)."""
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def argmax(p: list[float]) -> int:
    return max(range(len(p)), key=p.__getitem__)


def statistics(reference: list[list[list[float]]], candidate: list[list[list[float]]]) -> dict[str, float]:
    if len(reference) != len(candidate):
        raise ValueError(f"{len(reference)} reference requests but {len(candidate)} candidate requests")
    option_dp, question_dp, flips, questions = [], [], 0, 0
    for n, (ref, got) in enumerate(zip(reference, candidate)):
        if len(ref) != len(got):
            raise ValueError(f"request {n}: {len(ref)} reference questions but {len(got)} candidate questions")
        for k, (p, q) in enumerate(zip(ref, got)):
            if len(p) != len(q):
                raise ValueError(f"request {n} question {k}: {len(p)} reference options but {len(q)}")
            dp = [abs(a - b) for a, b in zip(p, q)]
            option_dp += dp
            question_dp.append(max(dp))
            flips += argmax(p) != argmax(q)
            questions += 1
    return {
        "requests": len(reference),
        "questions": questions,
        "options": len(option_dp),
        "mean_abs_dp": sum(option_dp) / len(option_dp),
        "p95_abs_dp": quantile(option_dp, 0.95),
        "max_abs_dp": max(option_dp),
        "p95_question_max_dp": quantile(question_dp, 0.95),
        "argmax_flips": flips,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.parity.inkling2_mini.decision",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("reference", help="FP64 reference probabilities (FILE or FILE::RUN)")
    parser.add_argument("candidate", help="probabilities to judge (FILE or FILE::RUN)")
    parser.add_argument("--bar", help="the bar's probabilities, normally the FP32 reference (FILE or FILE::RUN)")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    reference = load(args.reference)
    result = {"candidate": statistics(reference, load(args.candidate))}
    if args.bar:
        result["bar"] = statistics(reference, load(args.bar))
        result["pass"] = all(result["candidate"][s] <= result["bar"][s] for s in STATISTICS)
    if args.json:
        print(json.dumps(result))
    else:
        c = result["candidate"]
        print(f"{c['requests']} requests, {c['questions']} questions, {c['options']} options")
        for s in STATISTICS:
            line = f"{s:>22}: candidate {c[s]:.4g}"
            if args.bar:
                b = result["bar"][s]
                line += f"  bar {b:.4g}  {'ok' if c[s] <= b else 'WORSE'}"
            print(line)
        if args.bar:
            print("PASS" if result["pass"] else "FAIL")
    return 0 if result.get("pass", True) else 1


if __name__ == "__main__":
    sys.exit(main())
