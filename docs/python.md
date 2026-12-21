# Python module

The `ninfer` extension module runs the public Engine inside a Python process. A trainer can
generate rollouts with token ids and scores, reload a LoRA adapter after an update, and read the
frozen weights as zero-copy PyTorch tensors from the same GPU allocation the Engine uses. It is
the Engine route that `ninfer-serve` uses. `ninfer.serve` also runs the `ninfer-serve` HTTP
server in the same process, on an Engine Python shares.

## Build

The module is opt-in. Configure with the interpreter that will import it and nanobind's CMake
package:

```bash
python -m venv /path/to/nanobind-venv && /path/to/nanobind-venv/bin/pip install nanobind
cmake -S . -B build-py -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DNINFER_BUILD_PYTHON=ON -DPython_EXECUTABLE=$(which python) \
  -Dnanobind_DIR=$(/path/to/nanobind-venv/bin/python -m nanobind --cmake_dir)
cmake --build build-py --target ninfer_python
export PYTHONPATH=$PWD/build-py/apps/python
```

`NINFER_BUILD_PYTHON` compiles every archive as position-independent code and links the static
CUDA runtime into all binaries of that build tree. The module keeps that runtime's symbols
private, so it does not conflict with the runtime PyTorch ships. Import order does not matter.

## Engine

```python
import ninfer

engine = ninfer.Engine(
    "models/qwen4_35b_a3b.ninfer",
    max_context=8192, max_concurrency=8, kv_cache="rk4v4",
    spec="none", vision="off",
    lora_dir="adapters", lora_slots=1,
    continuation_cache="off", continuation_cache_dir="cache",
    prefix_reuse=False,
)
```

The keywords mirror the `ninfer-serve` flags: `device`, `max_context`, `kv_capacity` (a token
count or `"auto"`; default `max_context`), `max_concurrency`, `max_pending_requests`,
`pending_timeout_ms`, `prefill_chunk`, `kv_cache` (`bf16`, `int8`, `rk8v4`, `rk4v4`,
`rk2v4-e8`, `fq4g32`; omitted selects the package default), `spec` (`none`, `mtp`, `dflash`,
`dspark`) with `draft_tokens`, `vision` (`off`, `on`, `dynamic`; omitted selects Auto),
`lora_dir`, `lora_slots`, `lora_rank`, `continuation_cache` (`off`, `l1`, `l1-l2`, `l1-l2-l3`),
`continuation_cache_dir`, `prefix_reuse`, `repetition_guard` and `cuda_graph`. The module-only
`releasable_weights=True` keeps a page-locked host copy of the weights the target can release.
Only Qwen4 has any: its routed experts, 17.19 GiB of host RAM on top of the PLE table. On other
targets the flag keeps nothing. As with the server,
a cache directory without explicit tiers selects `l1-l2-l3`. The directory also holds the artifact
fingerprint records, so `continuation_cache="off"` with a directory still skips the SHA-256 scan
of an unchanged artifact on later loads.

`engine.load_summary()` returns the loaded identity, load time, mapped host bytes, the resolved
`vision_mode` and its `vision_mode_reason`, and the adapter bank. `engine.memory_summary()` returns
the startup device plan that `ninfer-serve` logs: the resolved `kv_capacity` and its page groups,
`kv_cache`, the weight, sequence and workspace arena bytes, the runtime reservation, the free bytes
after weights and after startup, the automatic-capacity headroom, and the CUDA Graph allowance and
observed bytes. A trainer that shares the GPU can read its own budget from
`available_after_startup_bytes`.

The constructor, generation waits, `reload_adapter`, `suspend` and `resume` release the GIL. `engine.close()` drops the
module's reference; the Engine is destroyed when the last weight view or pending handle that holds
it is gone.

## Generation

`engine.submit(prompt, **options)` queues one request and returns a `GenerationHandle` at once;
`handle.wait()` blocks without the GIL and returns a `GenerationResult`. Submit a whole group
before waiting: the Engine runs up to `max_concurrency` of them per decode round and queues the
rest, up to `max_pending_requests`.

`prompt` is either a list of token ids, prefilled as given, or a list of chat messages in the
Chat Completions shape (`role`, string or text-part `content`, `reasoning_content`, `tool_calls`,
`tool_call_id`), rendered by the model's frontend. Media parts are not accepted.

| Keyword | Meaning |
|---|---|
| `max_tokens` | output limit; 0 leaves only the context limit |
| `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty` | sampling overrides; omitted fields use the model preset |
| `seed` | sampling seed; omitted draws a fresh one, reported in `handle.sampling["seed"]` |
| `adapter` | pool adapter name; omitted selects the base weights |
| `logprobs`, `top_logprobs`, `logprob_mode` | score every generated token under `"model"` or `"sampler"` ([token trace](serving.md#token-trace)) |
| `return_token_ids` | fill `prompt_token_ids` |
| `return_routes` | Qwen4 only. Record main-model expert choices for every input position. |
| `stop`, `stop_token_ids` | extra stop strings and token ids |
| `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `tools` | chat only; `tools` takes JSON strings of OpenAI function tools |

`reasoning_effort` follows Chat Completions: `"none"` (and on Qwen4 `"minimal"`) turns thinking
off, and other names or numbers must be supported by the loaded frontend. A token-id prompt uses
the thinking sampling preset, so a sampled request in sampler mode passes both penalties as 0.

`GenerationResult` has `prompt_token_ids`, `token_ids` (every committed token, stop and control
tokens included), `token_logprobs` (one score per entry of `token_ids`), `content`, `reasoning`,
`tool_calls`, `finish_reason` (`output_limit`, `context_capacity`, `stop_token`, `stop_string`,
`cancelled`, `repetition_cycle`), `prompt_tokens`, `reused_prompt_tokens`, `slot` and `timings`.

With `return_routes=True`, `result.routes` is a contiguous NumPy `uint8` array of shape
`(prompt_tokens + len(token_ids), 40, 8)`. `torch.from_numpy(result.routes)` shares its storage.
It is `None` when disabled or cancelled. Pass `return_token_ids=True` as well to get the prompt ids.

Row `i` holds the eight expert ids per layer, in selection order, from the forward that **consumed**
input `i` in `prompt_token_ids + token_ids`. To score generated token `j`, use the hidden state
at `prompt_tokens + j - 1`. Prompt rows come from cold prefill. Generated rows come from decode
or the committed inputs of MTP verification, never from the draft layer. If the last token has
not run as an input, the Engine consumes it once without sampling again.

Tracing disables prefix reuse. Set a positive `max_tokens` and leave at least one free context
position after the prompt. The Engine caps generation at `max_context - prompt_tokens` and
reserves KV for that capped budget, including the last input.

With tracing, prefix reuse and the continuation cache off, a request through the module equals the same
request through Chat Completions: the same prompt ids, token ids, scores and text.

Errors from the Engine raise `ninfer.RequestError` with a `kind` such as `overloaded`,
`unknown_adapter` or `incompatible_options`. A request on an adapter whose file was replaced
without a reload, or can no longer be read, raises `kind` `adapter_unavailable`. Invalid options
raise `ValueError`. Ctrl-C during a wait on the main thread cancels that request.

## Adapters

`engine.models()` lists the base model and every pool adapter with its `fingerprint` (the
lowercase SHA-256 of the file). `engine.reload_adapter(name)` behaves like
`POST /v1/adapters/{model}/reload`: it re-reads the adapter's startup file after earlier requests
on it finish (at once while suspended) and returns `id`, `kind`, `fingerprint`, `rank` and
`sites`. It raises `ninfer.AdapterReloadError` with a `reason` of `unknown_adapter`,
`profile_mismatch` or `invalid_file`.

## Suspend and resume

`engine.suspend()` and `engine.resume()` wrap `Engine::suspend` and `Engine::resume`. A suspend
waits for admitted requests to finish, drops retained lanes and frees the KV pool, workspace and
CUDA Graphs; weights, weight views and LoRA slots stay where they are. While suspended, `submit`
on an Engine built with `ninfer.Engine(...)` raises `ninfer.RequestError` with `kind`
`unavailable`. On the Engine of a server (below), it waits for `resume` like HTTP requests.
`reload_adapter` never waits for `resume`: while suspended it applies at once, and submissions
already waiting on that adapter run the new file after `resume`. A trainer publishes each version
this way before it resumes. `resume` rebuilds the execution resources at the original capacity.
If it runs out of memory it raises, the Engine stays suspended, and a later `resume` can retry
after the caller frees memory, for example with `torch.cuda.empty_cache()`. Runtime counters
restart at each resume.

On Muse Glimmer and Qwen4, the Engine keeps the Program's pinned host buffers while suspended, so
`suspend` and `resume` do not free and pin them again. `resume` also skips CUDA Graph capture. It
sets aside the device memory each graph took at startup, plus an eighth, as far as the device can
provide it. PyTorch cannot allocate that memory until the Engine releases it right before the
graph's capture, and in the short gap between that release and the capture another allocation can
still take it. A graph is captured by the first decode round that needs it or while the Engine has
no work. A round that meets a batch size or context range for the first time since resume waits for
that capture, and so does every request in the round. While idle, the Engine captures one graph at a
time, so a request that arrives then waits for at most one capture. If a capture fails and the
CUDA context still works, its rounds run eagerly with the same output. A fault that breaks the
context, such as an illegal address, fails the Engine instead: its requests raise, `suspend` still
returns and `resume` raises. `memory_summary()["cuda_graphs_pending"]` counts the decode graphs
resume left to capture. It reaches 0 once each one is captured or runs eagerly after a failed
capture, and stays above 0 after a fault that broke the context. On Qwen4 it leaves out the graphs
a `return_routes` request captures when it first needs them.
`memory_summary()["cuda_graph_observed_bytes"]` counts the memory still set aside plus the drop in
free device memory across each capture, so allocations a trainer makes meanwhile show up in it.
Startup still captures every graph. A failed startup capture raises instead of ending the
process, and constructing the Engine again in the same thread works.

Do not run a CUDA Graph capture in global mode, which is the default of `torch.cuda.graph`,
while the Engine serves. Global capture makes some CUDA calls on the Engine's threads fail.
Capture while the Engine is suspended, or pass `capture_error_mode="thread_local"`.

`engine.suspend(release_weights=True)` also frees the device memory of the releasable weights
(`load_summary()["releasable_weight_bytes"]`, about 17.19 GiB on Qwen4). It waits for all device
work first, PyTorch's included, and applies to an Engine that is already suspended. Their device
views must not be read until `resume`, which uploads them again from the host copies at the same
addresses (about 1.4 s over PCIe 3.0). It raises `ValueError` unless the Engine holds releasable
weights, so it always raises on Muse Glimmer, which keeps all its weights resident.

The Engine never resumes itself. An owner decides from these readings:

| Member | Meaning |
|---|---|
| `engine.suspended` | `True` from the start of `suspend` until `resume` succeeds |
| `engine.demand()` | callers (HTTP requests and submissions) waiting for `resume` right now |
| `engine.wait_demand(timeout_s)` | blocks without the GIL until `demand()` is positive or the timeout passes; returns whether it is positive |
| `engine.activity()` | a dict: `in_flight`, the accepted requests not yet finished (queued, running, or with an unread result); `pending`, the same count as `demand()`; `seconds_since_last_finish`, a float, or `None` until a request has finished or a waiting caller has given up |

## Server

```python
server = ninfer.serve(
    ["models/qwen4_35b_a3b.ninfer", "--port", "8080", "--web-dir", "apps/web/dist",
     "--suspended-admission-timeout-ms", "120000"],
    releasable_weights=True,
)
engine = server.engine
```

`ninfer.serve(argv, *, releasable_weights=False)` takes the `ninfer-serve` arguments without the
program name and parses them with the same parser, so every [server option](serving.md#server-options)
works, `--web-dir` included. `--releasable-weights` in `argv` and `releasable_weights=True` both
keep the host copy. The call binds the port, loads the Engine, warms it up and starts accepting
connections on a background thread. It holds no GIL while it loads. `--help` or an invalid flag
raises `ValueError`.

`server.engine` is a `ninfer.Engine` on the server's Engine, with every method above. Generation
through it uses the server's prefix-reuse setting. `server.url` and `server.port` give the address.
`server.stop()` fails requests waiting for `resume` with HTTP 503, waits for running ones, stops
the listener and drops the server's reference to the Engine. It is idempotent, and leaving a
`with ninfer.serve(...) as server:` block calls it. The Engine stays alive while a `ninfer.Engine`
handle, weight view or pending generation holds it; `server.engine` raises `RuntimeError` after
`stop()`.

A typical owner trains while the Engine is suspended with released weights, checks
`engine.demand()` between passes, frees its activations and calls `engine.resume()` when demand
is positive, then suspends again once `activity()` shows no request in flight or pending for its
idle period. Requests that arrive while it is suspended wait up to
`--suspended-admission-timeout-ms` and then fail with 503 and `Retry-After`
([serving](serving.md#suspended-engine)). After `stop()`, later calls that would wait fail at once
until the next `resume`.

Each suspend and resume writes an `engine_state` record to the server's `/events` stream and
request log. The owner can publish its own status there too:

```python
engine.set_owner_status({"phase": "train", "step": 1200})
```

`engine.set_owner_status(status)` serializes the dict with `json.dumps` and hands the string to the
server, which never interprets it. Each call writes an `owner` record, and `/telemetry` reports the
latest object as `owner` with `updated_unix_ms` added
([serving](serving.md#suspended-engine)). It raises `RuntimeError` on an Engine that is not a
server's, or after `stop()`.

## Weight views

`engine.weight_table()` returns the Engine's frozen weight objects on Qwen4-35B-A3B and Muse
Glimmer 1.5 30B. Other targets return an empty list. Each `WeightObject` has `name`, `format`, the
logical `shape`, `placement` (`device` or `mapped_host`), `base` and `bytes`, and `planes`. Each
`WeightPlane` has the export `key`, `suffix`, `dtype`, `shape`, `offset_bytes` and
`row_pitch_bytes`, and implements the DLPack protocol:

```python
import torch

planes = {p.key: torch.from_dlpack(p) for obj in engine.weight_table() for p in obj.planes}
```

A device plane becomes a CUDA tensor on the Engine's device; its stride along axis 0 is
`row_pitch_bytes`. Mapped-host planes are CPU tensors over pinned memory;
`weight_table(mapped_host_device="cuda")` returns CUDA tensors over the same pages instead, for
GPU gathers across PCIe.

On Qwen4 the keys and bytes match the training-base export
(`tools/convert/qwen4_35b_a3b/export_training_base.py`), and the PLE table is mapped host memory.

On Muse Glimmer the planes are the stored artifact layout, not a dense export. A plane key is the
object name, plus `.` and the suffix when the suffix is not empty. The projections and output heads
of the text and the DFlash-2 assistant use `affine-n8-k128-v1`, with planes `codes` (`uint8`
`[N/8, K/128, 8, 64]`) and `scale_offset` (`float16` `[N/8, K/256, 8, 2]`). BF16 tensors, such
as the norms, are single planes keyed by the object name. The token table `text/embedding` is
mapped host memory in `affine-row-v1`, with `codes` `[V, K/2]` and `scale_offset`
`[V, K/256, 2]`. Vision objects are listed only with `vision="on"`. With dynamic Vision they sit
pinned in host RAM and are not listed.
[Muse Glimmer storage](maintainer/muse-glimmer-1.5-30b-artifact.md) gives the codec and the object
names.

A releasable object (Qwen4's routed experts with `releasable_weights=True`) also has a
`host_copy` address, and each of its planes a `host` attribute: a pinned CPU array over the
immutable host copy, with the same bytes and layout, readable at any time. A trainer can stream
layers from it with `non_blocking` copies while the device planes are released:

```python
host = {p.key: torch.from_dlpack(p.host) for obj in engine.weight_table() for p in obj.planes
        if p.host is not None}
```

The views are read-only by contract: the Engine reads the same bytes, and nothing checks for
writes. Every view keeps the Engine alive. Before the Engine frees the weights, it waits for all
work on the device, PyTorch's streams included.

NInfer and PyTorch share the device's primary context, so pointers from either are valid in the
other's kernels.
