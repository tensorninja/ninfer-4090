"""Real-artifact checks of the in-process ninfer module on Muse Glimmer 1.5 30B, in the
configuration that serves beside a trainer: DFlash-2 with 15 drafts, dynamic Vision and fq4g32 KV.

Needs NINFER_MUSE_GLIMMER_WEIGHTS (an artifact with the assistant), the checkpoint in
NINFER_MUSE_GLIMMER_CHECKPOINT and the assistant checkpoint in NINFER_MUSE_GLIMMER_ASSISTANT.
NINFER_MUSE_GLIMMER_LORA_POOL, a directory holding strong.lora.ninfer and zero.lora.ninfer,
enables the adapter checks. NINFER_CONTINUATION_CACHE_DIR reuses the artifact fingerprint records.
"""

import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from module_checks import as_f32, check_one_context, check_views, first_matrix, gpu_process_mib

ARTIFACT = os.environ.get("NINFER_MUSE_GLIMMER_WEIGHTS")
CHECKPOINT = os.environ.get("NINFER_MUSE_GLIMMER_CHECKPOINT")
ASSISTANT = os.environ.get("NINFER_MUSE_GLIMMER_ASSISTANT")
LORA_POOL = os.environ.get("NINFER_MUSE_GLIMMER_LORA_POOL")
CACHE_DIR = os.environ.get("NINFER_CONTINUATION_CACHE_DIR")
REPO = Path(__file__).resolve().parents[2]
WAIT_MS = 8000

pytestmark = pytest.mark.skipif(
    not ARTIFACT or not CHECKPOINT or not ASSISTANT,
    reason="needs the Muse Glimmer artifact and its checkpoint and assistant checkpoint",
)

ENGINE_ARGS = dict(
    max_context=4096,
    kv_capacity="auto",  # the KV pool must hold the dynamic Vision lease
    max_concurrency=2,
    kv_cache="fq4g32",
    spec="dflash",
    draft_tokens=15,
    vision="dynamic",
    lora_slots=1,
    continuation_cache="off",
    prefix_reuse=False,
)
QUESTION = [{"role": "user", "content": "Name three rivers in Europe and one fact about each."}]
MAX_TOKENS = 48
SEEDED = dict(
    max_tokens=MAX_TOKENS, temperature=0.8, top_p=0.9, top_k=20, min_p=0.0, seed=7,
    presence_penalty=0.0, frequency_penalty=0.0, logprobs=True, logprob_mode="sampler",
    return_token_ids=True,
)


def engine_kwargs(pool=None):
    kwargs = dict(ENGINE_ARGS)
    if CACHE_DIR:
        kwargs["continuation_cache_dir"] = CACHE_DIR
    if pool:
        kwargs["lora_dir"] = str(pool)
    return kwargs


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    if not LORA_POOL:
        return None
    directory = tmp_path_factory.mktemp("pool")
    shutil.copyfile(Path(LORA_POOL) / "strong.lora.ninfer", directory / "policy.lora.ninfer")
    return directory


@pytest.fixture(scope="module")
def engine(pool):
    import torch  # torch first: imported before ninfer in this process
    import ninfer

    sys.path.insert(0, str(REPO))
    engine = ninfer.Engine(ARTIFACT, **engine_kwargs(pool))
    after_engine = gpu_process_mib()
    torch.zeros(1, device="cuda")
    print(f"\nGPU MiB after Engine load {after_engine}, after torch init {gpu_process_mib()}")
    yield engine
    engine.close()


def test_one_context_and_private_runtime(engine):
    check_one_context(engine, first_matrix(engine.weight_table(), "uint8", rank=4))


def test_weight_table_matches_checkpoint(engine):
    from tools.parity.muse_glimmer_1_5_30b.weight_table import check

    check_views(engine)
    # Like a trainer, read the weights while the Engine lends its execution memory.
    engine.suspend()
    try:
        started = time.monotonic()
        counts = check(engine.weight_table(), Path(CHECKPOINT), Path(ASSISTANT))
    finally:
        engine.resume()
    print(f"\n{counts} in {time.monotonic() - started:.1f} s")
    assert counts["assistant"] and not counts["vision"]


def test_rollouts(engine, pool):
    results = [engine.submit(QUESTION, **SEEDED).wait() for _ in range(2)]
    greedy = dict(SEEDED, temperature=0.0)
    results.append(engine.submit(QUESTION, **greedy).wait())
    if pool is not None:
        results.append(engine.submit(QUESTION, adapter="policy", **greedy).wait())
        assert results[-1].token_ids != results[2].token_ids
    for result in results:
        assert result.prompt_token_ids and len(result.token_ids) == MAX_TOKENS
        assert len(result.token_logprobs) == len(result.token_ids)
        assert all(math.isfinite(s) and s <= 1e-6 for s in result.token_logprobs)
    assert all(s == 0.0 for s in results[2].token_logprobs)

    # A seeded cold prefill is reproducible, and the chat prompt's ids are the same input.
    by_ids = engine.submit(results[0].prompt_token_ids, **SEEDED).wait()
    for other in (results[1], by_ids):
        assert other.token_ids == results[0].token_ids
        assert as_f32(other.token_logprobs) == as_f32(results[0].token_logprobs)

    # G concurrent samples of one prompt; unseeded requests draw distinct seeds.
    unseeded = {k: v for k, v in SEEDED.items() if k != "seed"}
    handles = [engine.submit(QUESTION, **unseeded) for _ in range(8)]
    assert len({h.sampling["seed"] for h in handles}) == 8
    assert all(len(h.wait().token_logprobs) == MAX_TOKENS for h in handles)


def test_suspend_lends_memory(engine):
    import ninfer
    import torch

    before = engine.submit(QUESTION, **SEEDED).wait()
    plane = torch.from_dlpack(first_matrix(engine.weight_table(), "uint8", rank=4))
    reference = plane[:64].sum(dtype=torch.int64).item()
    free_running = torch.cuda.mem_get_info()[0]
    with pytest.raises(ValueError):
        engine.suspend(release_weights=True)  # Muse holds no releasable weights
    assert not engine.suspended
    engine.suspend()
    try:
        freed = torch.cuda.mem_get_info()[0] - free_running
        assert freed > 256 << 20, freed
        borrowed = torch.empty(freed - (64 << 20), dtype=torch.uint8, device="cuda")
        assert plane[:64].sum(dtype=torch.int64).item() == reference
        with pytest.raises(ninfer.RequestError):
            engine.submit(QUESTION, **SEEDED)
        del borrowed
        torch.cuda.empty_cache()
    finally:
        started = time.monotonic()
        engine.resume()
        print(f"\nfreed {freed / 2**30:.2f} GiB; resume {time.monotonic() - started:.2f} s")
    after = engine.submit(QUESTION, **SEEDED).wait()
    assert after.token_ids == before.token_ids
    assert as_f32(after.token_logprobs) == as_f32(before.token_logprobs)


def test_reload_adapter(engine, pool):
    import ninfer

    if pool is None:
        pytest.skip("needs NINFER_MUSE_GLIMMER_LORA_POOL")
    path = pool / "policy.lora.ninfer"
    first = next(m for m in engine.models() if m["id"] == "policy")
    assert first["fingerprint"] == hashlib.sha256(path.read_bytes()).hexdigest()
    greedy = dict(SEEDED, temperature=0.0, adapter="policy")
    before = engine.submit(QUESTION, **greedy).wait().token_ids

    with pytest.raises(ninfer.AdapterReloadError) as missing:
        engine.reload_adapter("absent")
    assert missing.value.reason == "unknown_adapter"
    replacement = pool / "replacement.tmp"
    shutil.copyfile(Path(LORA_POOL) / "zero.lora.ninfer", replacement)
    replacement.replace(path)
    info = engine.reload_adapter("policy")
    assert info["fingerprint"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert info["fingerprint"] != first["fingerprint"]
    after = engine.submit(QUESTION, **greedy).wait().token_ids
    assert after != before
    # The zero adapter adds nothing: its rollout is the base model's.
    assert after == engine.submit(QUESTION, **dict(greedy, adapter=None)).wait().token_ids


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def post(url, path, body=None, stream=False):
    request = urllib.request.Request(
        url + path,
        data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def chat(url, model="test", stream=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Name three rivers in Europe."}],
        "max_tokens": 24,
        "temperature": 0.0,
        "stream": stream,
    }
    return post(url, "/v1/chat/completions", body)


def error_code(status, body):
    return status, json.loads(body)["error"]["code"]


def test_serve_suspended_admission(engine, tmp_path):
    """ninfer.serve on its own Muse Engine (after the shared fixture's Engine closes) in the
    training configuration: a request made while suspended waits and completes after resume, and
    the owner status passes through without a `mode`. With an adapter pool, an HTTP reload while a
    request on that adapter waits applies at once, and an adapter file changed without a reload,
    or removed, fails the request that stages it with 409 `adapter_unavailable` (an SSE error
    event on a stream that has already started)."""
    import gc

    import ninfer
    import torch

    engine.close()
    gc.collect()  # weight views share ownership of the Engine
    torch.cuda.empty_cache()
    argv = [
        ARTIFACT, "--host", "127.0.0.1", "--port", str(free_port()), "--model-id", "test",
        "--max-context", "4096", "--kv-capacity", "auto", "--max-concurrency", "2",
        "--kv-dtype", "fq4g32",
        "--spec", "dflash", "--draft-tokens", "15", "--vision", "dynamic",
        "--continuation-cache", "off", "--no-prefix-reuse",
        "--suspended-admission-timeout-ms", str(WAIT_MS),
    ]
    if CACHE_DIR:
        argv += ["--continuation-cache-dir", CACHE_DIR]
    if LORA_POOL:
        shutil.copyfile(Path(LORA_POOL) / "strong.lora.ninfer", tmp_path / "policy.lora.ninfer")
        argv += ["--lora-dir", str(tmp_path), "--lora-slots", "1"]
    with ninfer.serve(argv) as server, concurrent.futures.ThreadPoolExecutor(2) as threads:
        url, shared = server.url, server.engine
        status, expected = chat(url)
        assert status == 200, expected
        expected = json.loads(expected)["choices"][0]["message"]
        assert shared.weight_table()
        shared.set_owner_status({"phase": "train", "step": 3})
        with urllib.request.urlopen(url + "/telemetry") as response:
            owner = json.load(response)["owner"]
        assert owner.pop("updated_unix_ms") > 0 and owner == {"phase": "train", "step": 3}

        shared.suspend()
        waiting = threads.submit(chat, url)
        assert shared.wait_demand(10.0)
        started = time.monotonic()
        shared.resume()
        status, body = waiting.result()
        print(f"\nresume and waiting request: {time.monotonic() - started:.2f} s")
        assert status == 200, body
        assert json.loads(body)["choices"][0]["message"] == expected
        if LORA_POOL:
            check_served_reload(url, shared, threads, tmp_path, expected)
        server.stop()


def check_served_reload(url, shared, threads, pool, expected):
    path = pool / "policy.lora.ninfer"

    def replace(name):
        shutil.copyfile(Path(LORA_POOL) / f"{name}.lora.ninfer", pool / "replacement.tmp")
        (pool / "replacement.tmp").replace(path)

    status, body = chat(url, "test-policy")
    assert status == 200, body
    assert json.loads(body)["choices"][0]["message"] != expected

    # The zero adapter adds nothing, so the waiter's answer is the base model's.
    shared.suspend()
    waiting = threads.submit(chat, url, "test-policy")
    assert shared.wait_demand(10.0)
    replace("zero")
    started = time.monotonic()
    status, body = post(url, "/v1/adapters/test-policy/reload")
    assert status == 200, body
    assert time.monotonic() - started < 2.0 and shared.suspended and shared.demand() == 1
    shared.resume()
    status, body = waiting.result()
    assert status == 200, body
    assert json.loads(body)["choices"][0]["message"] == expected

    # A suspended reload to other bytes empties the one slot (a serving one restages it at once),
    # so the next request stages the file.
    shared.suspend()
    replace("strong")
    status, body = post(url, "/v1/adapters/test-policy/reload")
    assert status == 200, body
    replace("zero")  # without a reload
    shared.resume()
    assert error_code(*chat(url, "test-policy")) == (409, "adapter_unavailable")
    status, body = chat(url, "test-policy", stream=True)
    assert status == 200 and b"adapter_unavailable" in body, body
    path.unlink()
    assert error_code(*chat(url, "test-policy")) == (409, "adapter_unavailable")
    replace("strong")
    status, body = chat(url, "test-policy")
    assert status == 200, body
