"""Real-artifact checks of the in-process ninfer module on Qwen4-35B-A3B.

Needs NINFER_QWEN4_35B_A3B_WEIGHTS and the training-base export in
NINFER_QWEN4_35B_A3B_TRAINING_BASE. NINFER_QWEN4_35B_A3B_LORA_TRAINED and
NINFER_QWEN4_35B_A3B_LORA_ZERO enable the adapter checks. NINFER_CONTINUATION_CACHE_DIR reuses the
artifact fingerprint records. NINFER_HTTP_ROLLOUTS names a file written by

    python test_module.py record-http http://127.0.0.1:8080 rollouts.json

against ninfer-serve started with the options in SERVE_ARGS.
"""

import concurrent.futures
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

ARTIFACT = os.environ.get("NINFER_QWEN4_35B_A3B_WEIGHTS")
EXPORT = os.environ.get("NINFER_QWEN4_35B_A3B_TRAINING_BASE")
LORA = os.environ.get("NINFER_QWEN4_35B_A3B_LORA_TRAINED")
LORA_ZERO = os.environ.get("NINFER_QWEN4_35B_A3B_LORA_ZERO")
CACHE_DIR = os.environ.get("NINFER_CONTINUATION_CACHE_DIR")
REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not ARTIFACT or not EXPORT, reason="needs the Qwen4 artifact and its training-base export"
)

ENGINE_ARGS = dict(
    max_context=4096,
    max_concurrency=2,
    kv_cache="bf16",
    spec="none",
    vision="off",
    lora_slots=1,
    continuation_cache="off",
    prefix_reuse=False,
)
SERVE_ARGS = (
    "--model-id test --max-context 4096 --max-concurrency 2 --kv-dtype bf16 --vision off "
    "--lora-slots 1 --continuation-cache off --no-prefix-reuse --lora-dir POOL"
)

QUESTION = [{"role": "user", "content": "Name three rivers in Europe and one fact about each."}]
# One generation per entry: binding keywords, and the adapter or None.
ROLLOUTS = [
    dict(temperature=0.0, logprob_mode="sampler", thinking=False, adapter=None),
    dict(
        temperature=0.8, top_p=0.9, top_k=20, min_p=0.0, seed=7, logprob_mode="sampler",
        thinking=False, adapter=None,
    ),
    dict(temperature=1.0, seed=11, logprob_mode="model", thinking=False, adapter=None),
    dict(temperature=0.6, seed=3, logprob_mode="sampler", thinking=True, adapter=None),
    dict(temperature=0.0, logprob_mode="sampler", thinking=False, adapter="policy"),
]
MAX_TOKENS = 48
SAFETENSORS_DTYPES = {
    "bfloat16": "BF16", "float32": "F32", "int32": "I32", "float16": "F16", "int8": "I8",
    "uint8": "U8",
}


def submit_kwargs(spec):
    kwargs = {k: v for k, v in spec.items() if k not in ("thinking", "adapter")}
    return dict(
        kwargs,
        max_tokens=MAX_TOKENS,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        logprobs=True,
        return_token_ids=True,
        enable_thinking=spec["thinking"],
        adapter=spec["adapter"],
    )


def http_body(spec):
    body = {k: v for k, v in spec.items() if k not in ("thinking", "adapter", "logprob_mode")}
    body |= {
        "model": "test-" + spec["adapter"] if spec["adapter"] else "test",
        "messages": QUESTION,
        "max_tokens": MAX_TOKENS,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "logprobs": True,
        "logprobs_mode": spec["logprob_mode"],
        "return_token_ids": True,
    }
    if not spec["thinking"]:
        body["reasoning_effort"] = "none"
    return body


def record_http(url, out):
    records = []
    for spec in ROLLOUTS:
        request = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(http_body(spec)).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.load(response)
        choice = payload["choices"][0]
        records.append(
            {
                "prompt_token_ids": payload["prompt_token_ids"],
                "token_ids": choice["token_ids"],
                "token_logprobs": choice["token_logprobs"],
                "finish_reason": choice["finish_reason"],
                "content": choice["message"].get("content") or "",
                "reasoning": choice["message"].get("reasoning_content") or "",
            }
        )
    Path(out).write_text(json.dumps(records))


def gpu_process_mib():
    rows = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    for row in rows:
        pid, used = (field.strip() for field in row.split(","))
        if int(pid) == os.getpid():
            return int(used)
    return 0


def first_matrix(table, dtype):
    return next(
        plane
        for obj in table
        if obj.placement == "device"
        for plane in obj.planes
        if plane.dtype == dtype and len(plane.shape) == 2 and min(plane.shape) >= 64
    )


def export_tensor(key, device):
    from safetensors import safe_open

    manifest = json.loads((Path(EXPORT) / "qwen4_export.json").read_text())
    with safe_open(Path(EXPORT) / manifest["weight_map"][key], framework="pt", device=device) as f:
        return f.get_tensor(key)


def engine_kwargs(pool=None):
    kwargs = dict(ENGINE_ARGS)
    if CACHE_DIR:
        kwargs["continuation_cache_dir"] = CACHE_DIR
    if pool:
        kwargs["lora_dir"] = str(pool)
    return kwargs


@pytest.mark.parametrize("drafts", [0, 2])
def test_route_replay(drafts):
    import ninfer
    import numpy as np

    options = engine_kwargs()
    options.update(prefix_reuse=True, spec="mtp" if drafts else "none", draft_tokens=drafts)
    engine = ninfer.Engine(ARTIFACT, **options)
    prompt = [{"role": "user", "content": "List the squares of integers from 1 to 100."}]
    greedy = dict(temperature=0.0, reasoning_effort="none", max_tokens=96, return_token_ids=True)
    try:
        plain = engine.submit(prompt, **greedy).wait()
        assert plain.routes is None
        rollout = engine.submit(prompt, return_routes=True, **greedy).wait()
        assert rollout.reused_prompt_tokens == 0
        assert rollout.token_ids == plain.token_ids
        ids = rollout.prompt_token_ids + rollout.token_ids
        trace = rollout.routes
        assert trace.shape == (len(ids), 40, 8) and trace.dtype == np.uint8
        assert np.all(np.diff(np.sort(trace), axis=-1) != 0)
        cold = engine.submit(ids, max_tokens=1, temperature=0.0, return_routes=True).wait()
        assert cold.reused_prompt_tokens == 0
        expected = cold.routes[:-1]
        start = rollout.prompt_tokens
        assert len(ids) - start >= 32
        matches = (trace[start:] == expected[start:]).all(axis=-1)
        sets = (np.sort(trace[start:]) == np.sort(expected[start:])).all(axis=-1)
        print(f"K={drafts} ordered top-8 matches/{len(matches)}:", matches.sum(axis=0).tolist())
        print(f"K={drafts} top-8 set matches/{len(sets)}:", sets.sum(axis=0).tolist())
        # A position shift destroys early-layer agreement even when later layers diverge.
        assert sets[:, :4].mean() > 0.9
        assert matches[:, :4].mean() > 0.7
        repeat = engine.submit(prompt, return_routes=True, **greedy).wait()
        assert np.array_equal(trace, repeat.routes)
        short = engine.submit(rollout.prompt_token_ids, max_tokens=1, return_routes=True).wait()
        assert np.array_equal(trace[:start], short.routes[:start])
    finally:
        engine.close()


def test_module_first_then_torch():
    """Loading the Engine before torch initializes CUDA leaves both on one primary context."""
    script = f"""
import ninfer, json, sys
engine = ninfer.Engine({ARTIFACT!r}, **{engine_kwargs()!r})
import torch
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_module import first_matrix, export_tensor
plane = first_matrix(engine.weight_table(), "bfloat16")
view = torch.from_dlpack(plane)
x = torch.randn(view.shape[1], 8, dtype=torch.bfloat16, device="cuda")
expected = export_tensor(plane.key, "cuda")
assert torch.equal(view, expected) and torch.equal(view @ x, expected @ x)
print(json.dumps({{"plane": plane.key}}))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    if not LORA or not LORA_ZERO:
        return None
    directory = tmp_path_factory.mktemp("pool")
    shutil.copyfile(LORA, directory / "policy.lora.ninfer")
    return directory


@pytest.fixture(scope="module")
def loaded(pool):
    import torch  # torch first: imported before ninfer in this process
    import ninfer

    sys.path.insert(0, str(REPO))
    from tools.parity.qwen4_35b_a3b.weight_table import export_planes

    manifest = json.loads((Path(EXPORT) / "qwen4_export.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(1) as hashing:
        expected = hashing.submit(export_planes, Path(EXPORT), manifest)
        engine = ninfer.Engine(ARTIFACT, **engine_kwargs(pool))
        after_engine = gpu_process_mib()
        torch.zeros(1, device="cuda")
        after_torch = gpu_process_mib()
        print(f"\nGPU MiB after Engine load {after_engine}, after torch init {after_torch}")
        yield engine, expected.result()
    engine.close()


def test_one_context_and_private_runtime(loaded):
    import ninfer
    import torch

    engine, _ = loaded
    needed = subprocess.run(["readelf", "-d", ninfer.__file__], capture_output=True, text=True)
    assert "libcudart" not in needed.stdout
    cuda = ctypes.CDLL("libcuda.so.1")
    current, primary = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuCtxGetCurrent(ctypes.byref(current)) == 0
    assert cuda.cuDevicePrimaryCtxRetain(ctypes.byref(primary), 0) == 0
    cuda.cuDevicePrimaryCtxRelease(0)

    def context_of(pointer):
        context = ctypes.c_void_p()
        attribute = 1  # CU_POINTER_ATTRIBUTE_CONTEXT
        status = cuda.cuPointerGetAttribute(
            ctypes.byref(context), attribute, ctypes.c_uint64(pointer)
        )
        assert status == 0
        return context.value

    plane = first_matrix(engine.weight_table(), "bfloat16")
    tensor = torch.ones(4, device="cuda")
    assert current.value == primary.value
    assert context_of(torch.from_dlpack(plane).data_ptr()) == primary.value
    assert context_of(tensor.data_ptr()) == primary.value


def test_weight_views(loaded):
    import torch

    engine, expected = loaded
    table = engine.weight_table()
    dtypes = {
        "bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32,
        "float16": torch.float16, "int8": torch.int8, "uint8": torch.uint8,
    }
    sampled = {}
    for obj in table:
        for plane in obj.planes:
            view = torch.from_dlpack(plane)
            assert view.dtype == dtypes[plane.dtype]
            assert list(view.shape) == plane.shape
            assert view.data_ptr() == obj.base + plane.offset_bytes
            assert view.device.type == ("cuda" if obj.placement == "device" else "cpu")
            if view.dim() > 1:
                assert view.stride(0) * view.element_size() == plane.row_pitch_bytes
            sampled.setdefault((obj.placement, plane.dtype, view.dim()), plane)
    for plane in sampled.values():
        if plane.key not in expected or plane.key.endswith(".records"):
            continue
        view = torch.from_dlpack(plane)
        assert torch.equal(view, export_tensor(plane.key, str(view.device))), plane.key

    weights = first_matrix(table, "bfloat16")
    view = torch.from_dlpack(weights)
    x = torch.randn(view.shape[1], 16, dtype=torch.bfloat16, device="cuda")
    reference = export_tensor(weights.key, "cuda")
    assert torch.equal(view @ x, reference @ x)

    mapped = next(obj for obj in table if obj.placement == "mapped_host")
    host = torch.from_dlpack(mapped.planes[0])
    remapped = engine.weight_table(mapped_host_device="cuda")[table.index(mapped)]
    device = torch.from_dlpack(remapped.planes[0])
    assert device.device.type == "cuda"
    rows = torch.arange(0, host.shape[0], host.shape[0] // 1024)
    assert torch.equal(device[rows.cuda()].cpu(), host[rows])


def test_full_table_digest(loaded):
    import torch
    from tools.parity.qwen4_35b_a3b.weight_table import check

    engine, expected = loaded
    objects = []
    for obj in engine.weight_table():
        planes = []
        for plane in obj.planes:
            data = torch.from_dlpack(plane).view(torch.uint8).cpu().contiguous()
            planes.append(
                {
                    "suffix": plane.suffix,
                    "dtype": SAFETENSORS_DTYPES[plane.dtype],
                    "shape": plane.shape,
                    "offset": plane.offset_bytes,
                    "pitch": plane.row_pitch_bytes,
                    "sha256": hashlib.sha256(data.numpy()).hexdigest(),
                }
            )
        objects.append(
            {
                "name": obj.name, "shape": obj.shape, "format": obj.format,
                "mapped": obj.placement == "mapped_host", "bytes": obj.bytes, "planes": planes,
            }
        )
    fingerprint = engine.load_summary()["artifact_fingerprint"]
    assert check({"sha256": fingerprint, "objects": objects}, Path(EXPORT))


def wire_finish(reason):
    length = ("output_limit", "context_capacity", "repetition_cycle")
    return "length" if reason in length else "stop"


def as_f32(values):
    return [struct.pack("<f", v) for v in values]


def test_rollouts(loaded, pool):
    engine, _ = loaded
    specs = [s for s in ROLLOUTS if s["adapter"] is None or pool is not None]
    results = [engine.submit(QUESTION, **submit_kwargs(s)).wait() for s in specs]
    for spec, result in zip(specs, results):
        assert result.prompt_token_ids and len(result.token_ids) <= MAX_TOKENS
        assert len(result.token_logprobs) == len(result.token_ids)
        assert all(math.isfinite(s) and s <= 1e-6 for s in result.token_logprobs)
        if spec["temperature"] == 0.0:
            assert all(s == 0.0 for s in result.token_logprobs)

    # A cold prefill is reproducible, and the chat prompt's ids are the same prefill input.
    seeded = submit_kwargs(ROLLOUTS[1])
    again = engine.submit(QUESTION, **seeded).wait()
    del seeded["enable_thinking"]
    by_ids = engine.submit(results[1].prompt_token_ids, **seeded).wait()
    for other in (again, by_ids):
        assert other.token_ids == results[1].token_ids
        assert as_f32(other.token_logprobs) == as_f32(results[1].token_logprobs)

    # G concurrent samples of one prompt; unseeded requests draw distinct seeds.
    unseeded = {k: v for k, v in submit_kwargs(ROLLOUTS[1]).items() if k != "seed"}
    handles = [engine.submit(QUESTION, **unseeded) for _ in range(8)]
    assert len({h.sampling["seed"] for h in handles}) == 8
    group = [h.wait() for h in handles]
    assert all(len(r.token_logprobs) == len(r.token_ids) > 0 for r in group)

    recorded = os.environ.get("NINFER_HTTP_ROLLOUTS")
    if not recorded:
        pytest.skip("NINFER_HTTP_ROLLOUTS not set")
    for spec, result, http in zip(specs, results, json.loads(Path(recorded).read_text())):
        assert result.prompt_token_ids == http["prompt_token_ids"], spec
        assert result.token_ids == http["token_ids"], spec
        assert as_f32(result.token_logprobs) == as_f32(http["token_logprobs"]), spec
        assert wire_finish(result.finish_reason) == http["finish_reason"], spec
        assert (result.content, result.reasoning) == (http["content"], http["reasoning"]), spec


def test_suspend_lends_memory(loaded):
    import ninfer
    import torch

    engine, _ = loaded
    spec = submit_kwargs(ROLLOUTS[1])
    before = engine.submit(QUESTION, **spec).wait()
    plane = torch.from_dlpack(first_matrix(engine.weight_table(), "bfloat16"))
    reference = plane[:64].float().sum().item()
    free_running = torch.cuda.mem_get_info()[0]
    engine.suspend()
    try:
        freed = torch.cuda.mem_get_info()[0] - free_running
        assert freed > 256 << 20, freed  # 2 lanes x 4,096 positions: about 0.4 GiB
        borrowed = torch.empty(freed - (64 << 20), dtype=torch.uint8, device="cuda")
        assert plane[:64].float().sum().item() == reference
        with pytest.raises(ninfer.RequestError):
            engine.submit(QUESTION, **spec)
        del borrowed
        torch.cuda.empty_cache()
    finally:
        engine.resume()
    after = engine.submit(QUESTION, **spec).wait()
    assert after.token_ids == before.token_ids
    assert as_f32(after.token_logprobs) == as_f32(before.token_logprobs)


def test_reload_adapter(loaded, pool):
    import ninfer

    if pool is None:
        pytest.skip("needs NINFER_QWEN4_35B_A3B_LORA_TRAINED and NINFER_QWEN4_35B_A3B_LORA_ZERO")
    engine, _ = loaded
    path = pool / "policy.lora.ninfer"
    first = next(m for m in engine.models() if m["id"] == "policy")
    assert first["fingerprint"] == hashlib.sha256(path.read_bytes()).hexdigest()
    greedy = submit_kwargs(ROLLOUTS[4])
    before = engine.submit(QUESTION, **greedy).wait().token_ids

    with pytest.raises(ninfer.AdapterReloadError) as missing:
        engine.reload_adapter("absent")
    assert missing.value.reason == "unknown_adapter"
    replacement = pool / "replacement.tmp"
    shutil.copyfile(LORA_ZERO, replacement)
    replacement.replace(path)
    info = engine.reload_adapter("policy")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert info["fingerprint"] == digest != first["fingerprint"]
    assert info["rank"] > 0 and info["sites"]
    listed = next(m for m in engine.models() if m["id"] == "policy")
    assert listed["fingerprint"] == info["fingerprint"]
    assert engine.submit(QUESTION, **greedy).wait().token_ids != before


if __name__ == "__main__":
    if sys.argv[1:2] == ["record-http"]:
        record_http(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
