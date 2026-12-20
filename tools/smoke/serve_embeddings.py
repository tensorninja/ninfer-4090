"""Run OpenAI `POST /v1/embeddings` against one real ninfer-serve process per Vision mode.

The embedding adapter is linked into a temporary `--lora-dir` under its pool name. Raw HTTP checks
cover discovery (`/v1/models` card fields), every input shape (string, array, typed-content items,
mixed arrays), float and base64 encodings of the same vectors, Matryoshka `dimensions`, the
`instruction` extension and its default, images (or `vision_disabled` with Vision off), the wire
errors, generation and decisions refusing the embedding model, `/telemetry` and `/metrics` totals,
and the request log. An optional `--openai-sdk-python` interpreter (Python 3.11 with
openai>=3.26.0 and numpy) then drives `client.embeddings.create` with its default base64 decoding,
`encoding_format="float"`, `dimensions`, `extra_body={"instruction": ...}`, a typed image item and
SDK errors. Servers already running are left alone; no package is installed.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.smoke.serve_systemone_sdk import (
    API_KEY,
    ManagedServer,
    SmokeFailure,
    authorized,
    http,
    image_data_url,
    require,
)

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Refund the duplicate subscription charge before Friday.",
    "Photosynthesis converts light energy into chemical energy.",
]

# Least cosine between an item embedded alone and beside another. Batch composition changes BF16
# GEMM widths, not semantics: a cross-item or wrong-column readout moves a vector far beyond 0.99.
# Muse's per-token INT8 activations amplify those roundings to the floor of its plain prefill
# (alone against packed reaches 0.83, tools/parity/muse_glimmer_1_5_30b/embedding.py), so its
# bar catches only gross failures and its Engine test's bitwise checks carry the readout.
PACKING_COSINE = {"muse-glimmer-1.5-30b": 0.7}


def embed(base_url: str, payload: dict[str, Any]) -> tuple[int, Any]:
    status, _, body = http(base_url, "POST", "/v1/embeddings", payload, headers=authorized())
    return status, body


def embed_ok(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    status, body = embed(base_url, payload)
    require(status == 200, f"/v1/embeddings returned {status}: {body}")
    return body


def vectors(body: dict[str, Any]) -> list[list[float]]:
    data = body["data"]
    require([entry["index"] for entry in data] == list(range(len(data))), "indices out of order")
    require(all(entry["object"] == "embedding" for entry in data), "entry object is not embedding")
    out = []
    for entry in data:
        value = entry["embedding"]
        if isinstance(value, str):
            raw = base64.b64decode(value)
            value = list(struct.unpack(f"<{len(raw) // 4}f", raw))
        out.append(value)
    return out


def float32(values: list[float]) -> list[float]:
    return list(struct.unpack(f"<{len(values)}f", struct.pack(f"<{len(values)}f", *values)))


def norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (norm(a) * norm(b))


def error(status: int, body: Any, expected_status: int, code: str, param: str | None = None) -> str:
    require(status == expected_status and isinstance(body, dict) and "error" in body,
            f"expected {expected_status} {code}, got {status}: {body}")
    detail = body["error"]
    require(detail["code"] == code and detail["type"] in {"invalid_request_error"},
            f"expected code {code}: {detail}")
    if param is not None:
        require(detail["param"] == param, f"expected param {param}: {detail}")
    return detail["message"]


def card_of(base_url: str, name: str) -> dict[str, Any]:
    status, _, listing = http(base_url, "GET", "/v1/models", headers=authorized())
    require(status == 200, f"/v1/models returned {status}")
    cards = {model["id"]: model for model in listing["data"]}
    require(name in cards, f"{name} is not listed: {sorted(cards)}")
    status, _, card = http(base_url, "GET", f"/v1/models/{name}", headers=authorized())
    stable = lambda model: {key: value for key, value in model.items() if key != "created"}
    require(status == 200 and stable(card) == stable(cards[name]),
            "model detail disagrees with discovery")
    return card


def check_discovery(base_url: str, name: str, vision: bool) -> dict[str, Any]:
    card = card_of(base_url, name)
    require(card["supported_endpoints"] == ["/v1/embeddings"], f"endpoints: {card}")
    require(card["modalities"] == {"vision": vision}, f"vision modality: {card}")
    dims = card["matryoshka_dimensions"]
    require(isinstance(card["embedding_dimensions"], int) and dims == sorted(dims)
            and dims[-1] == card["embedding_dimensions"], f"dimensions: {card}")
    require(card["max_item_tokens"] > 0 and isinstance(card["default_instruction"], str)
            and card["context_window"] > 0, f"limits: {card}")
    return card


def check_shapes(base_url: str, name: str, card: dict[str, Any],
                 base_model: str) -> dict[str, Any]:
    width = card["embedding_dimensions"]
    listed = embed_ok(base_url, {"model": name, "input": TEXTS})
    require(listed["object"] == "list" and listed["model"] == name, f"list envelope: {listed}")
    usage = listed["usage"]
    require(usage["prompt_tokens"] == usage["total_tokens"] > 0 and set(usage) ==
            {"prompt_tokens", "total_tokens"}, f"usage: {usage}")
    floats = vectors(listed)
    require(len(floats) == 3 and all(len(v) == width for v in floats), "float vector widths")
    require(all(abs(norm(v) - 1.0) < 1e-5 for v in floats), "float vectors are not unit length")

    encoded = embed_ok(base_url, {"model": name, "input": TEXTS, "encoding_format": "base64"})
    require(all(isinstance(entry["embedding"], str) for entry in encoded["data"]),
            "base64 entries are not strings")
    require(vectors(encoded) == [float32(v) for v in floats],
            "float decimals do not round to the base64 FP32 values")

    single = vectors(embed_ok(base_url, {"model": name, "input": TEXTS[0]}))[0]
    content = vectors(embed_ok(base_url, {"model": name, "input": {"content": TEXTS[0]}}))[0]
    parts = vectors(embed_ok(base_url, {"model": name, "input": [
        TEXTS[1], {"content": [{"type": "text", "text": TEXTS[0]}]}]}))
    require(content == single, "a content string differs from the same plain string")
    moved = (cosine(parts[1], single), cosine(parts[0], floats[1]))
    require(min(moved) > PACKING_COSINE.get(base_model, 0.99),
            f"an item's vector depends on its batch neighbours: cosine {moved}")

    smallest = card["matryoshka_dimensions"][0]
    narrow = vectors(embed_ok(base_url, {"model": name, "input": TEXTS, "dimensions": smallest}))
    for full, cut in zip(floats, narrow):
        prefix = full[:smallest]
        scale = norm(prefix)
        require(len(cut) == smallest and all(abs(a - b / scale) < 2e-6 for a, b in zip(cut, prefix)),
                "dimensions is not the renormalized Matryoshka prefix")

    default = card["default_instruction"]
    explicit = vectors(embed_ok(base_url, {"model": name, "input": TEXTS[0], "instruction": default}))
    require(explicit[0] == single, "an explicit default instruction differs from the default")
    bare = embed_ok(base_url, {"model": name, "input": TEXTS[0], "instruction": ""})
    other = embed_ok(base_url, {"model": name, "input": TEXTS[0],
                                "instruction": "Represent the sentence for clustering by topic."})
    require(vectors(other)[0] != single, "the instruction does not reach the state")
    require((vectors(bare)[0] != single) == bool(default),
            "an empty instruction differs from omitting an empty default, or matches a nonempty one")
    if default:
        plain = embed_ok(base_url, {"model": name, "input": TEXTS[0]})
        require(bare["usage"]["prompt_tokens"] < plain["usage"]["prompt_tokens"],
                "an empty instruction did not drop the system turn")
    return {"usage": usage, "width": width, "smallest": smallest,
            "cosine_0_1": cosine(floats[0], floats[1])}


def check_images(base_url: str, name: str, vision: bool) -> dict[str, Any]:
    item = {"content": [{"type": "text", "text": "A red square."},
                        {"type": "image_url", "image_url": {"url": image_data_url(), "detail": "auto"}}]}
    status, body = embed(base_url, {"model": name, "input": ["A red square.", item]})
    if not vision:
        error(status, body, 400, "vision_disabled", "input")
        return {"vision_disabled": True}
    require(status == 200, f"image embedding returned {status}: {body}")
    text, image = vectors(body)
    require(abs(norm(image) - 1.0) < 1e-5 and image != text, "image item vector")
    bad = {"content": [{"type": "text", "text": "x"},
                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    status, body = embed(base_url, {"model": name, "input": ["fine", bad]})
    error(status, body, 400, "invalid_media", "input[1].content[1].image_url")
    return {"image_text_cosine": cosine(text, image)}


def check_errors(base_url: str, name: str, card: dict[str, Any], base_model: str) -> dict[str, Any]:
    messages: dict[str, str] = {}
    status, body = embed(base_url, {"model": "no-such-model", "input": "x"})
    messages["unknown"] = error(status, body, 404, "model_not_found", "model")
    status, body = embed(base_url, {"model": base_model, "input": "x"})
    messages["base"] = error(status, body, 404, "model_not_found", "model")
    require("does not serve embeddings" in messages["base"], messages["base"])
    for payload, code, param in [
        ({"model": name, "input": [1, 2, 3]}, "invalid_type", "input"),
        ({"model": name, "input": [[1, 2], [3]]}, "invalid_type", "input[0]"),
        ({"model": name, "input": ""}, "invalid_value", "input"),
        ({"model": name, "input": []}, "invalid_value", "input"),
        ({"model": name, "input": "x", "extra": 1}, "unknown_parameter", "extra"),
        ({"model": name, "input": "x", "dimensions": card["embedding_dimensions"] + 1},
         "invalid_value", "dimensions"),
        ({"model": name, "input": "x", "dimensions": "64"}, "invalid_type", "dimensions"),
        ({"model": name, "input": "x", "encoding_format": "binary"}, "invalid_value",
         "encoding_format"),
        ({"model": name, "input": {"content": [{"type": "input_text", "text": "x"}]}},
         "invalid_value", "input.content[0].type"),
        ({"model": name, "input": ["x"] * 2049}, "invalid_value", "input"),
    ]:
        status, body = embed(base_url, payload)
        messages[param + ":" + code] = error(status, body, 400, code, param)
    words = min(card["max_item_tokens"], card["context_window"]) + 64
    status, body = embed(base_url, {"model": name, "input": ["short", " a" * words]})
    messages["long"] = error(status, body, 400, "context_length_exceeded", "input")
    status, _, body = http(base_url, "POST", "/v1/chat/completions",
                           {"model": name, "messages": [{"role": "user", "content": "hi"}]},
                           headers=authorized())
    messages["chat"] = error(status, body, 404, "model_not_found", "model")
    status, _, body = http(base_url, "POST", "/v1/decisions",
                           {"model": name, "input": "x",
                            "questions": [{"type": "predicate", "instructions": "Is it?"}]},
                           headers=authorized())
    messages["decision"] = error(status, body, 404, "model_not_found", "model")
    return messages


def check_accounting(base_url: str, name: str, request_log: Path) -> dict[str, Any]:
    status, _, telemetry = http(base_url, "GET", "/telemetry", headers=authorized())
    require(status == 200, f"/telemetry returned {status}")
    totals = telemetry["embeddings"]
    by_adapter = {entry["adapter"]: entry for entry in totals["by_adapter"]}
    require(totals["total"] > 0 and totals["items"] >= totals["total"]
            and by_adapter[name]["embeddings"] == totals["total"]
            and by_adapter[name]["errors"] == totals["errors"],
            f"/telemetry embeddings: {totals}")
    pool = {entry["name"]: entry for entry in telemetry["adapters"]["pool"]}
    require(pool[name]["kind"] == "embedding" and pool[name]["model_id"] == name,
            f"adapter inventory: {pool[name]}")
    status, _, metrics = http(base_url, "GET", "/metrics", headers=authorized())
    match = re.search(r"^ninfer:embeddings_total (\S+)$", metrics, re.MULTILINE)
    require(status == 200 and match and float(match.group(1)) == totals["total"],
            "/metrics embeddings_total disagrees with /telemetry")
    events = [json.loads(line) for line in request_log.read_text(encoding="utf-8").splitlines()]
    # Validation rejects before admission, so only an admitted failure writes embedding_error.
    kinds = [event["event"] for event in events]
    require({"embedding_start", "embedding_done"} <= set(kinds)
            and kinds.count("embedding_error") == totals["errors"],
            f"request log events: {sorted(set(kinds))}")
    done = next(event for event in events if event["event"] == "embedding_done")
    require(done["request"]["adapter"] == name and done["result"]["item_passes"] >= 1,
            f"embedding_done record: {done}")
    return {"total": totals["total"], "items": totals["items"], "errors": totals["errors"]}


def run_openai_sdk_client(base_url: str, name: str) -> dict[str, Any]:
    import numpy
    import openai

    version = re.match(r"(\d+)\.(\d+)\.(\d+)", openai.__version__)
    require(version is not None and tuple(int(part) for part in version.groups()) >= (3, 26, 0),
            f"openai>=3.26.0 is required, found {openai.__version__}")
    client = openai.OpenAI(api_key=API_KEY, base_url=base_url + "/v1", max_retries=0, timeout=600.0)
    try:
        require(name in [model.id for model in client.models.list()], "SDK discovery")
        card = client.models.retrieve(name).model_dump()
        width = card["embedding_dimensions"]
        default = client.embeddings.create(model=name, input=TEXTS)
        floats = client.embeddings.create(model=name, input=TEXTS, encoding_format="float")
        require(default.model == name and len(default.data) == 3, "SDK envelope")
        require(default.usage.prompt_tokens == default.usage.total_tokens > 0, "SDK usage")
        for decoded, plain in zip(default.data, floats.data):
            require(len(decoded.embedding) == width, "SDK base64 width")
            require(numpy.array_equal(numpy.asarray(decoded.embedding, dtype=numpy.float32),
                                      numpy.asarray(plain.embedding, dtype=numpy.float32)),
                    "SDK base64 decoding differs from float")
        smallest = card["matryoshka_dimensions"][0]
        narrow = client.embeddings.create(model=name, input=TEXTS[0], dimensions=smallest)
        require(len(narrow.data[0].embedding) == smallest, "SDK dimensions")
        instructed = client.embeddings.create(
            model=name, input=TEXTS[0], extra_body={"instruction": "Represent the topic."})
        require(instructed.data[0].embedding != default.data[0].embedding, "SDK instruction")
        typed: list[Any] = ["plain text", {"content": [{"type": "text", "text": "typed text"}]}]
        if card["modalities"]["vision"]:
            typed.append({"content": [{"type": "image_url", "image_url": {"url": image_data_url()}}]})
        mixed = client.embeddings.create(model=name, input=typed)
        require(len(mixed.data) == len(typed), "SDK typed-content items")
        errors: dict[str, str] = {}
        try:
            client.embeddings.create(model="no-such-model", input="x")
            raise SmokeFailure("SDK embedded with an unknown model")
        except openai.NotFoundError as caught:
            errors["404"] = str(caught)
        try:
            client.embeddings.create(model=name, input=[[1, 2, 3]])
            raise SmokeFailure("SDK embedded token ids")
        except openai.BadRequestError as caught:
            require(caught.code == "invalid_type", f"SDK token-id error: {caught}")
            errors["400"] = str(caught)
        return {"sdk": openai.__version__, "width": width, "items": len(mixed.data),
                "errors": errors}
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--openai-client-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--base-url", help=argparse.SUPPRESS)
    parser.add_argument("--server-bin", type=Path, default=Path("build/apps/ninfer-serve"))
    parser.add_argument("--artifact", type=Path, required=False)
    parser.add_argument("--adapter", type=Path, help="the embedding adapter's .lora.ninfer file")
    parser.add_argument("--name", help="the adapter's pool name (default: from its file name)")
    parser.add_argument("--openai-sdk-python", type=Path,
                        help="optional Python 3.11 interpreter with openai>=3.26.0 and numpy")
    parser.add_argument("--server-arg", action="append", default=[],
                        help="an extra ninfer-serve argument; repeatable")
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--vision-mode", choices=("off", "on", "both"), default="both")
    args = parser.parse_args()

    if args.openai_client_mode:
        print(json.dumps(run_openai_sdk_client(args.base_url, args.name)))
        return
    if args.artifact is None or args.adapter is None:
        parser.error("--artifact and --adapter are required")
    artifact, adapter = args.artifact.resolve(), args.adapter.resolve()
    server_bin = args.server_bin.resolve()
    for path in (artifact, adapter, server_bin):
        require(path.is_file(), f"{path} does not exist")
    name = args.name or re.sub(r"(\.lora)?\.ninfer$", "", adapter.name)
    if args.openai_sdk_python:
        probe = subprocess.run([str(args.openai_sdk_python), "-c",
                                "import sys, openai, numpy; assert sys.version_info[:2] == (3, 11)"],
                               capture_output=True, text=True, check=False)
        require(probe.returncode == 0, f"{args.openai_sdk_python}: {probe.stderr}")

    def run_mode(vision: bool, temporary: Path) -> dict[str, Any]:
        pool = temporary / f"pool-{vision}"
        pool.mkdir()
        os.symlink(adapter, pool / f"{name}.lora.ninfer")
        request_log = temporary / f"requests-vision-{vision}.jsonl"
        launch = [str(artifact), "--api-key", API_KEY, "--lora-dir", str(pool),
                  "--max-context", "4096", "--kv-capacity", "8192", "--max-concurrency", "2",
                  "--max-pending-requests", "1", "--log-stats-interval-ms", "0",
                  "--no-prefix-reuse", "--request-log-jsonl", str(request_log),
                  "--vision", "on" if vision else "off", *args.server_arg]
        with ManagedServer(server_bin, launch, temporary / f"server-vision-{vision}.log",
                           args.startup_timeout, args.port) as server:
            base_url = server.base_url
            status, _, listing = http(base_url, "GET", "/v1/models", headers=authorized())
            require(status == 200, f"/v1/models returned {status}")
            base_model = listing["data"][0]["id"]
            card = check_discovery(base_url, name, vision)
            report: dict[str, Any] = {
                "card": card,
                "shapes": check_shapes(base_url, name, card, base_model),
                "images": check_images(base_url, name, vision),
                "errors": check_errors(base_url, name, card, base_model),
            }
            report["accounting"] = check_accounting(base_url, name, request_log)
            if args.openai_sdk_python:
                completed = subprocess.run(
                    [str(args.openai_sdk_python), str(Path(__file__).resolve()),
                     "--openai-client-mode", "--base-url", base_url, "--name", name],
                    capture_output=True, text=True, check=False)
                if completed.returncode != 0:
                    raise SmokeFailure(f"OpenAI SDK client failed:\n{completed.stderr}")
                report["openai_sdk"] = json.loads(completed.stdout.strip().splitlines()[-1])
            return report

    modes = (False, True) if args.vision_mode == "both" else (args.vision_mode == "on",)
    with tempfile.TemporaryDirectory(prefix="ninfer-embeddings-") as temporary:
        reports = {"on" if vision else "off": run_mode(vision, Path(temporary)) for vision in modes}
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(main())
