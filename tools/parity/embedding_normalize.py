"""Writes the exact reference of the embedding Matryoshka truncate-and-normalize.

The engine keeps the first `d` head outputs, divides them by their Euclidean norm, both evaluated
in FP64 with the squares summed in index order, and rounds each quotient to FP32. A zero vector
stays zero. This script evaluates that formula with Python floats (IEEE FP64) and writes every
input and output as FP32 bit patterns, which ninfer_runtime_embedding_test compares exactly.

    python3 tools/parity/embedding_normalize.py tests/fixtures/embedding/normalize.json
"""

import argparse
import json
import math
import random
import struct


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def normalize(head: list[float], dimensions: int) -> list[float]:
    kept = head[:dimensions]
    squares = 0.0
    for value in kept:
        squares += value * value
    if squares == 0.0:
        return [0.0] * dimensions
    norm = math.sqrt(squares)
    return [f32(value / norm) for value in kept]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    args = parser.parse_args()

    rng = random.Random(20261128)
    width = 512
    vectors = {
        "gaussian": [f32(rng.gauss(0.0, 1.0)) for _ in range(width)],
        # Squares underflow FP32 but not FP64.
        "tiny": [f32(rng.uniform(-1.0, 1.0) * 1e-30) for _ in range(width)],
        # Squares overflow FP32 but not FP64.
        "huge": [f32(rng.uniform(-1.0, 1.0) * 1e30) for _ in range(width)],
        "zero": [0.0] * width,
        "one_hot": [0.0] * (width - 1) + [f32(-3.5)],
    }
    cases = []
    for name, head in vectors.items():
        cases.append(
            {
                "name": name,
                "head": [bits(value) for value in head],
                "outputs": [
                    {
                        "dimensions": dimensions,
                        "expected": [bits(value) for value in normalize(head, dimensions)],
                    }
                    for dimensions in (width, 128, 7, 1)
                ],
            }
        )
    with open(args.out, "w", encoding="utf-8") as out:
        json.dump({"cases": cases}, out, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
