# HTTP serving

`build/apps/ninfer-serve` loads one registered artifact and exposes OpenAI- and
Anthropic-compatible HTTP endpoints, including OpenAI Decisions and TypeSafe System One for
Qwen3.8-27B, Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B decision adapters, over one
resident NInfer Engine.

## Start the server

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 16384 \
  --kv-capacity 32768 \
  --max-concurrency 2 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

For the 35B-A3B artifact, select its artifact path; the public model ID follows the container
identity automatically. This package is optional and requires
`-DNINFER_BUILD_QWEN3_6_35B_A3B=ON` at configure time:

```bash
./build/apps/ninfer-serve models/qwen3_6_35b_a3b.ninfer \
  --max-context 16384 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

When `--model-id` is omitted, the server advertises and accepts the loaded container's exact
`identity.model_id`. An explicit `--model-id` remains a public HTTP alias override and does not
select or alter the artifact.

The default build also serves `inkling-2-mini`. It supports text
generation on Chat Completions, Responses, and Messages. With `--lora-dir` it also serves
generative adapters and decision adapters such as `inkling-2-mini-decision-2`
([adapter authority](maintainer/inkling-2-mini-lora-adapters.md)). Unless Vision is off, it also
accepts still images, including in token-count requests. With `--vision off`, image requests
return HTTP 400 `vision_disabled`. Inkling does not accept video. Its speculative backend is
DSpark (`--spec dspark --draft-tokens K`). With an adapter, the drafter proposes from the base
weights and the target verifies with the adapter.

The default build also serves `qwen4-35b-a3b` on Chat Completions, Responses, and Messages, with
images and video unless Vision is off. Its speculative backend is MTP with one to three draft
tokens; two is the recommended setting. It drafts with the full output head, so it rejects
`--lm-head-draft`, and it rejects DFlash and `--kv-dtype rk2v4-e8`. With `--lora-dir` it serves
generative, decision and embedding adapters
([adapter authority](maintainer/qwen4-35b-a3b-lora-adapters.md)). The MTP layer drafts from the
base weights and the target verifies with the adapter. The test adapter
`qwen4-35b-a3b-caveman-1`, the decision adapter `qwen4-35b-a3b-decision-1` and the embedding
adapter `qwen4-35b-a3b-embedding-1` are on Hugging Face. Its reasoning-effort mapping is under
[OpenAI Chat Completions](#openai-chat-completions) and its token-id tool calls under
[Tool calls](#tool-calls). The artifact keeps its 10.13 GiB n-gram table in pinned host RAM, so
the host needs that much free memory on top of the device weights:

```bash
./build/apps/ninfer-serve models/qwen4_35b_a3b.ninfer \
  --max-context 262144 --max-concurrency 8 --kv-capacity auto \
  --spec mtp --draft-tokens 2
```

Muse Glimmer 1.5 30B accepts images and video with or without its DFlash-2 assistant. For
`--vision dynamic`, use `--kv-capacity auto`. The encoder pins 1.54 GiB of host RAM and borrows
1.83 GiB of KV storage plus alignment padding. Startup requires enough space outside that lease
for one full `--max-context` prompt, even on a single lane. With `--lora-dir` it serves generative,
decision and embedding adapters
([adapter authority](maintainer/muse-glimmer-1.5-30b-lora-adapters.md)). A rank-16 slot with all
eight sites is 199.88 MiB. DFlash-2 runs with adapters: the assistant drafts from the base
weights and the target verifies with the adapter. An adapter that changes the model's style
lowers acceptance: the test adapter `muse-glimmer-1.5-30b-caveman-1` accepted 11.3% of K = 7
drafts against 27.0% for the base weights. That adapter, the decision adapter
`muse-glimmer-1.5-30b-decision-1` and the embedding adapter `muse-glimmer-1.5-30b-embedding-1` are
on Hugging Face.

Without `--vision`, the server selects `off` for Qwen DFlash, Qwen3.6-35B-A3B and artifacts
without Vision weights. Otherwise it selects `dynamic` if the lease and the required prompt
space fit the KV pool, and `on` if they do not. The startup log line
`model loaded in ... s, vision MODE (REASON)`, the request log's `server_start` record (`vision`
and `vision_reason`), and the image capability in `GET /v1/models` report the selected mode.
`--vision dynamic` pins the encoder weights in host RAM (about 282 MiB on Qwen3.8-27B, 852 MiB on
Qwen4-35B-A3B and 636 MB on Inkling 2 Mini). Image prefill borrows a tail of the main KV pool; a
blocked image waits without preempting live requests. Text can use the whole pool again after prefill. On the
measured Qwen and Inkling configurations, dynamic costs at most one 64-token KV page per lane compared with off
([context capacity](performance.md#context-capacity)). `--vision on` keeps the encoder on the
GPU. With `--vision off`, the weights, Vision scratch phase, and frozen request-transient buffer
are not allocated, and media requests and token-count requests fail with HTTP 400
`vision_disabled`. Speculative residency is likewise frozen by
`--spec mtp|dflash|dspark` and `--draft-tokens`; omitting `--spec` loads no drafter.
`--lm-head-draft` additionally loads the optimized proposal head. Qwen DFlash is text-only and
cannot be combined with `--vision on`, `--vision dynamic` or `--lora-dir`. The Engine refuses
Qwen DFlash with `--lora-dir` at startup, and the server reports its error. Muse Glimmer's DFlash-2
accepts all three. On Qwen3.8-27B Qwen DFlash is opt-in and needs an artifact converted with
`--dflash`. DSpark is Inkling 2 Mini's only drafter and has no optimized proposal head. A later
request cannot enable a capability omitted at startup.

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | process health |
| `GET /v1/models` | lists the base model and adapters; generation models report reasoning efforts and the top logprobs limit |
| `GET /v1/models/{id}` | lookup of a listed OpenAI model object |
| `POST /v1/adapters/{model}/reload` | reload an existing adapter from its startup path |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/decisions` | [OpenAI Decisions](#openai-decisions): typed questions over text, JSON, conversation and tool history and, unless Vision is off, images, answered by a decision adapter |
| `POST /v1/embeddings` | [OpenAI Embeddings](#openai-embeddings): vectors for text and, unless Vision is off, image items, from an embedding adapter |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |
| `POST /typesafe/v1/systemone` | [System One](#system-one-decisions) decision answered by a decision adapter |
| `GET /typesafe/v1/models` | System One model cards: each decision adapter, then the bound `jev-latest` alias |
| `GET /slots` | per-slot occupancy from the Engine lane table: processing/retained, depths, `session_digest` |
| `POST /slots/{id}?action=save\|restore\|erase` | session persistence; requires `--slot-save-path` |
| `GET /metrics` | Prometheus text exposition; each feature's section lists its counters |
| `GET /telemetry` | one live JSON snapshot: board sensors, scheduler occupancy, lane work, VRAM, cache fill, adapter pool and bank residency, System One surface, decision and embedding totals |
| `GET /events` | SSE stream of the schema-30 records `--request-log-jsonl` writes |
| `GET /experts` | tokens routed to each expert of each MoE layer since startup, split into prefill and decode; see [Expert routing](#expert-routing) |

`/metrics`, `/telemetry`, `/events`, and `/experts` are always registered and cannot be
disabled. Like every path except `/health`, they require the API key when `--api-key` is set.

### Reload an adapter

Use the `id` from `GET /v1/models`: `<base>-<name>` for generation or `<name>` for a decision
or embedding adapter. Each adapter model reports `fingerprint`, the lowercase SHA-256 of its
complete `.ninfer` file. The base model omits this field.

Write the replacement to a temporary file and rename it atomically over the original file in
`--lora-dir`. Do not modify a mapped file in place. Send an empty POST, for example:

```bash
curl -X POST http://127.0.0.1:8080/v1/adapters/qwen4-35b-a3b-caveman-1/reload
```

The server checks the file, then lets earlier submissions for this adapter finish before it
changes the weights. Later submissions for that adapter wait for the swap. A successful response
returns `model`, `fingerprint`, `rank` and `sites`, the adapter's trained site kinds without the
layer prefix (for example `gdn/z` or `moe/shared_down`). Reloading identical
bytes leaves retained state intact. The server does not watch the directory or add new names.

An unknown model or the base model returns 404. A valid adapter returns 409 if it changes kind or
embedding width, exceeds the startup bank rank, or needs sites outside the startup union. An
embedding adapter also returns 409 if it changes its Matryoshka widths, default instruction or
item limit: requests are validated and framed with the values `GET /v1/models` advertised at
startup. An unreadable or invalid file returns 422. Rejection leaves the bank unchanged. An
engine that has [failed](#abandoned-rounds) or is shutting down returns 503 `service_unavailable`.

The engine stages an adapter from its file whenever a request selects it and it holds no slot. It
checks the file against the active fingerprint first. If the file was replaced without a reload,
or can no longer be read, that request fails and the slot keeps its previous occupant. A
non-streaming request gets HTTP 409. A streaming request has already received HTTP 200 when
staging fails, so the error arrives in the stream. The error's shape follows each API:

| API | Non-streaming (409) | Streaming (200, then) |
|---|---|---|
| Chat Completions | `code` `adapter_unavailable`, `param` `model` | a `data:` error event with the same `code` and `param` |
| Responses | `code` `adapter_unavailable`, `param` `model` | `response.failed` whose `error` holds `code` and `message`, no `param` |
| Messages | `error.type` `invalid_request_error` and `message`, no `code` | an `event: error` event of the same shape |
| Decisions, Embeddings | `code` `adapter_unavailable`, `param` `model` | not streamed |

A successful reload or restoring the previous file clears the error. On a
[suspended engine](#suspended-engine), a reload applies at once (see there).

### Telemetry and events

`GET /telemetry` returns a complete instantaneous snapshot rather than a delta, so a reader
resynchronizes by fetching it again rather than by replaying anything. It carries what `/metrics`
cannot express: NVML board readings (utilization, temperature, power, clocks, and decoded
clock-throttle reasons), the scheduler's own `running`/`prefilling`/`decode_ready`/`waiting`
occupancy, the execution thread's wall-clock split with its admission decomposition, the
`MemorySummary` VRAM budget, continuation-cache occupancy paired with the configured tier
capacities it is measured against, the per-lane table (`slots`), the LoRA pool and bank
(`adapters`), the [System One](#system-one-decisions) surface (`systemone`), and lifetime decision
and embedding counts (`decisions`, `embeddings`). NVML failure is reported as `gpu.available = false` with an `error` string
rather than failing the request. The engine's readings (scheduler occupancy, lanes, bank residency
and `MemorySummary`) are the ones the execution thread published at its last unit boundary, so the
endpoint never waits for the unit in flight and stays responsive while chat and decisions keep the
GPU busy.

Each `slots[]` entry adds to the `/slots` occupancy what the lane is doing for which system:
`work` is `generation`, `decision` or `embedding` for the request a lane runs, or the kind of state it retains
when idle, and `none` for an empty lane; `adapter` names the adapter that request or state belongs
to, empty for the base weights. A lane retaining a decision state therefore reads as System One
work even between decisions.

The adapter bank is one device arena committed at startup, outside the weights arena and before
KV capacity is resolved. It holds `--lora-slots` slabs, not one per servable adapter: the pool
discovered from `--lora-dir` is unbounded and costs no device memory, and an adapter outside the
slots is swapped in when a request for it is admitted. `memory.lora_bank_bytes` reports the arena
so the division of the board accounts for it; without that field the bank is visible only as
reduced free memory. `adapters` carries:

| Field | Meaning |
|---|---|
| `count`, `rank`, `slots` | pool size, the shared bank rank, and the number of device slots |
| `device_bytes`, `file_bytes` | the bank arena and the pool's adapter files on disk |
| `pool[]` | every discovered adapter in pool order: `name`, `kind` (`generative`, `decision` or `embedding`), `rank`, and the served `model_id`; a decision adapter adds `temperature`, `pointer_dim`, `description`, and `release_date`; an embedding adapter adds `embedding_dim`, `matryoshka_dims`, `max_item_tokens`, `default_instruction`, `description`, and `release_date` |
| `resident[]` | one entry per device slot: the `adapter` it holds (empty while unfilled) and whether a running lane `pinned` it |
| `stages`, `stage_seconds` | adapters staged into a slot since startup, a swap or the first fill of an empty slot, and the execution-thread time they took |
| `slot_waits` | requests whose admission waited because every slot was pinned by a running lane using another adapter |

A generative adapter's `model_id` is `<model>-<name>` on `/v1`; a decision adapter's is its bare
name on both `/v1/decisions` and `/typesafe`; an embedding adapter's is its bare name on
`/v1/embeddings`. The pool comes from the load summary rather than
from served model ids, so an adapter that has taken no traffic is still reported. `systemone`
carries `supported` (the target can answer decisions), `alias` (`jev-latest`), `binding` (the
decision adapter the alias resolves to, empty when it is unbound), `target` (the loaded target,
such as `qwen3_8_27b` or `inkling2_mini`), `kv_cache` (the startup KV codec), and the target's
declared decision limits `max_state_tokens` and `max_row_tokens`, before the lane context caps
them. The playground reads its codec caution and truncation note from these fields.

`decisions` counts decisions from both decision surfaces since the server started: `total`
answered, their `questions`, `images` and `vision_tokens`, `state_tokens` and
`reused_state_tokens`, and `errors`, the decisions that ended in a `decision_error` record. A
request rejected before its `decision_start` (malformed body, unknown model) is not an error here.
`by_adapter[]` splits `decisions`, `questions` and `errors` by the adapter the records name. These
are the only totals a reader that connects mid-run can get, because `/events` replays only a
bounded ring of recent records.

`embeddings` counts `/v1/embeddings` requests the same way: `total` answered, the `items` they
returned, their `input_tokens`, `images` and `vision_tokens`, and `errors`, the requests that ended
in an `embedding_error` record. `by_adapter[]` splits `embeddings`, `items` and `errors` by adapter.

`cache.l2` and `cache.l3` additionally carry `evictions` and `evicted_bytes`, counting only
entries pushed out because the live working set exceeded that tier's byte budget. A TTL expiry is
deliberately not counted as one, and neither is a promotion that was refused for want of room,
since neither is the tier being too small for what is in use. `cache.restore_deferrals` is
reported apart from `restore_failures` because a deferral leaves the candidate live for a retry
and a failure does not. The same counters appear on the throughput record as cumulative totals
paired with interval deltas, so churn is readable from a replayed log as well as live.

`GET /events` streams the same schema-30 records `--request-log-jsonl` appends, as named SSE
frames whose event name is the record's own `event` field. The records are formatted once and
fanned out to both sinks, so a live reader and a post-hoc reader of the file see identical lines.
A connecting reader is replayed the retained `server_start` record, the latest `owner` record,
and a bounded ring of recent records, then receives live ones. `owner` records do not enter the
ring, so frequent owner updates cannot push request records out of it. Subscribers are bounded and lossy by construction: a
reader that stops consuming has its oldest records dropped rather than applying backpressure to
the execution thread. `--request-log-jsonl` is not required for `/events`.

### Expert routing

`GET /experts` reports how many tokens the router sent to each routed expert since the server
started, summed over all lanes. `/telemetry` does not carry these counts because the matrix is
large, two phases of 48 × 128 counts on Inkling 2 Mini.

| Field | Meaning |
|---|---|
| `attached` | `false` while the model is still loading; no other field is meaningful then |
| `available` | `false` for a dense target (Qwen3.8-27B), which reports no other fields |
| `model_id`, `timestamp_unix_ms` | the served model and when the snapshot was taken |
| `experts`, `top_k` | routed experts per layer and experts each token selects |
| `rows[]` | `label`, `layer` and `pass` of each row, in execution order |
| `prefill`, `decode` | cumulative token counts, row-major `[rows][experts]` |

Inkling 2 Mini has 48 rows, one per layer visit: layers 0 to 5, layers 6 to 17 three times
(labelled `L6·1` to `L17·3`, `pass` 1 to 3), then layers 18 to 23. Qwen3.6-35B-A3B has 41
rows: `L0` to `L39`, then `MTP`.

`prefill` counts every prompt token the Engine computes, including decision and embedding states
and branches. Tokens restored from prefix reuse or the continuation cache are not computed again
and are not counted. `decode` counts every decode column and every speculative verify column,
whether or not the drafts were accepted. The Qwen `MTP` row counts draft proposals, which are
reported under `decode`. Both phases include the server's startup warm-up request. Each token
adds `top_k` to its row, so a row's sum divided by `top_k` is the number of tokens that row
processed.

The device keeps 32-bit counters, which the execution thread copies to the host between execution
units, at most every 250 ms while work runs and once more before it goes idle. A snapshot can lag
the GPU by that interval plus the unit in flight. Totals are 64-bit and do not wrap.

### Session persistence

`--slot-save-path DIR` enables llama.cpp-compatible slot persistence. `save` writes slot
`{id}`'s complete resident session - paged Text and MTP KV in logical page order, GDN
linear-attention state, the MTP tail hidden, the turn checkpoint, and the resident prefix
identity - to `DIR/filename` from a `{"filename": NAME}` body; `restore` rebuilds the slot
from such a file (evicting whatever it retained); `erase` evicts the slot and reports its
depth. Names are one conservative path component: 1-128 bytes of `[A-Za-z0-9._-]` with no
leading dot.

A restored slot is indistinguishable from one the engine retained itself: a request that
extends the saved conversation reuses the cache (`AppendAtFrontier`, or the saved turn
checkpoint on a rewritten last turn) instead of re-prefilling, across server restarts. The
device round trip runs at a request boundary while file I/O stays outside the GPU lock; a
slot with an active request answers 409.

Sessions are identified by a `session_digest` (a stable hash of the resident token ledger;
treat it as opaque). Successful chat completions report `id_slot` and, when the lane retained
the finished session, its `session_digest` top-level next to `timings` (final stream chunk
included); `GET /slots` reports each idle retained lane's digest; save and restore responses
echo the digest of the session they moved. `save` and `erase` accept an optional
`{"if_digest": DIGEST}` precondition, checked atomically with the operation, so a client
always persists or evicts exactly the session it means - a mismatch (including a since-evicted
session) answers 409 `slot_session_mismatch`. Snapshots bind to the exact weights identity, KV
dtype/geometry, and speculative configuration, and restore refuses anything mismatched.
Sizing: roughly the configured KV bytes per token times session depth, plus a fixed GDN
state block (about 300 MiB with a held turn checkpoint on Qwen3.8-27B); a 6.9k-token
session measures 416 MiB, saving in ~0.24 s and restoring in ~0.12 s on NVMe. The DFlash
backend is not supported.

When `--turn-checkpoints` is active, a snapshot also carries the slot's checkpoint ring at
about 147 MiB per entry. The snapshot format is version 6, which records the media preprocessing
identity, adapter fingerprint and ring section and stores packed 4-bit KV pages in the midrise codec;
earlier versions are rejected. The restored
ring lets a later mid-history edit reuse the session; see
[turn-checkpoint-ring.md](turn-checkpoint-ring.md).

A successful save or restore binds the slot to its file. With `--auto-save-evicted`, an
involuntary eviction (a fresh session claiming the slot, a restore over it, or a
KV-pressure eviction) first spills the resident session back to that file, so the client's
next restore recovers the session at its latest frontier instead of the last explicit
save. Sessions never saved or restored have no binding and are not spilled; an explicit
`erase` is a deletion request and never auto-saves. The console reports each spill as
`slot auto-save file=... n_saved=...`.

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `system`, `developer`, `user`, `assistant`, and `tool` history;
- string content and ordered text, `image_url`, and `video_url` parts;
- `max_completion_tokens` and the legacy `max_tokens` spelling;
- `temperature`, `top_p`, `top_k`, `min_p`, presence/frequency penalties, and a nonnegative `seed`
  (`top_k` and `min_p` are NInfer extensions);
- one stop string or an array of stop strings;
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`;
- non-strict function tools, `tool_choice` `auto`/`none`, assistant tool-call history, and tool-result
  messages;
- `prompt_cache_key` as a continuation-session routing hint, subject to exact prefix checks;
- the top-level `reasoning_effort` field;
- `logprobs: true` for chosen-token scores and optional `top_logprobs` (0–20) for alternatives;
- the `logprobs_mode` and `return_token_ids` extensions ([token trace](#token-trace));
- the `enable_thinking` extension;
- `chat_template_kwargs.preserve_thinking` and the top-level `preserve_thinking` alias.

The request `model` must equal the public model ID: the artifact `identity.model_id` by default, or
the explicit `--model-id` override. Reasoning is returned separately as `reasoning_content`; answer
text remains in `content`. Chat tool definitions are non-strict only. Tool choice is limited to
`auto` and `none`, and logit bias is not implemented.

Tool schemas with `strict:true` return `strict_tools_not_supported`; `tool_choice:required` and
named choices return `tool_choice_not_supported`. Omitted, null, or false `strict` values are
accepted. Omitted, null, or empty `logit_bias` is accepted as a client default, while a nonempty map
returns `logit_bias_not_supported` because token bias is not applied by the sampler. Unknown request
fields are rejected rather than silently ignored.

At startup, NInfer resolves prompt capabilities from the exact `frontend/chat_template.jinja`
resource embedded in the loaded artifact. It does not infer them from the request's `model` field,
the artifact identity, or a target profile. The effort-capable Qwen template exposes `low`,
`medium`, and `xhigh`; omitting effort uses that template's declared default. An explicit effort
not exposed by the loaded template returns HTTP 400 with code
`reasoning_effort_not_supported` before prompt preparation.

For Chat Completions, `reasoning_effort: "none"` disables thinking. `low`, `medium`, and `xhigh`
select the corresponding template effort when available. The other OpenAI protocol values
`minimal`, `high`, and `max` are parsed but rejected when the loaded template does not expose them.
`enable_thinking` controls the same new-turn thinking switch; a contradictory combination with
`reasoning_effort` returns `conflicting_template_option`.

On generation models, `GET /v1/models` lists the accepted Chat Completions names in
`reasoning_efforts.levels`. `default` is the name used when the request omits effort, or `null` if
there is no known name. `can_disable` says whether `none` turns thinking off. `numeric` gives the
inclusive `min` and `max` for JSON numbers, or `null` if the model accepts only names.
`logprobs.max_top_logprobs` is the maximum number of alternatives per token (20).
Decision and embedding models omit both objects.

Qwen4-35B-A3B has no template resource. Its encoder writes the system line `Reasoning effort is
set to {off|low|high|xhigh}.`, and the server maps the OpenAI names onto it:

| `reasoning_effort` | Qwen4 effort | Sampling preset |
|---|---|---|
| `none`, `minimal` | `off` (the turn opens with an empty `<think></think>`) | non-thinking |
| `low` | `low` | thinking |
| `medium`, `high`, omitted | `high` | thinking |
| `xhigh` | `xhigh` | thinking |
| `max`, a number | rejected with `reasoning_effort_not_supported` | |

`minimal` with `enable_thinking: true` returns `conflicting_template_option`. Anthropic thinking
follows the same rule as on the other targets: `disabled` selects `off`, while `enabled` (whatever
its `budget_tokens`) and `adaptive` keep `high` unless `output_config.effort` names `low`,
`medium`, `high` or `xhigh`.

Inkling accepts all seven names. Its template writes a system message with level `0` (none),
`0.1` (minimal), `0.2` (low), `0.7` (medium), `0.9` (high), or `0.99` (xhigh and max).
The default is `0.9`. Chat `reasoning_effort` and Responses `reasoning.effort` also accept a JSON
number between `0` and `0.99` inclusive. Zero selects the same prompt as `none`.

`preserve_thinking` controls whether reasoning from closed assistant turns remains in later
prompts. It defaults to the server setting, which is on, as in the model's chat template, unless
`--no-preserve-thinking` is used. If
both OpenAI spellings are present they must carry the same boolean value. Unknown non-null
`chat_template_kwargs` are rejected.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage.

Tool calls stream in `delta.tool_calls` while the model writes them. The first entry for a call
`index` carries `id`, `type: "function"`, and `function.name`, with `function.arguments: ""`.
Later entries carry only `index` and an argument fragment. See [Tool calls](#tool-calls) for
announcement, argument conversion, and the finish reason of a call the output cut short.

### Token logprobs

Chat Completions returns `choices[0].logprobs` with `content` and `reasoning_content` arrays
and `refusal: null`. The reasoning array is an NInfer extension. Each entry contains `token`,
`logprob`, `bytes`, and ranked `top_logprobs` with the same three token fields. `bytes` is the
exact byte sequence; `token` is display text with invalid UTF-8 replaced. A streaming chunk
carries only newly released entries. A chunk can have scores and an empty `delta`; a choice
without scores in a chunk, or with scoring disabled, has `logprobs: null`.

Responses uses `include: ["message.output_text.logprobs"]`. Scores appear on `output_text` and
`summary_text` parts and their text delta and done events. A delta carries only new entries;
done events and stored parts carry the full list for that part. Replaying a scored part as input
does not score the history.

By default a score is the raw log-softmax of the target head at temperature 1, after LoRA and
before penalties, `top_k`, `top_p` or `min_p`. It measures model confidence, not the probability
of selection by the sampler. Chat Completions can ask for the sampler's probability instead with
`logprobs_mode: "sampler"` ([token trace](#token-trace)). Speculative tokens use the target
verification step, not the draft. Only published content and reasoning have entries here: tool
calls, control markers, stop tokens and text removed by a stop string have none. The token trace
scores those tokens too. The Qwen3.8, Qwen4, Inkling 2 and Muse Glimmer generation packages
support scoring. A target without scoring support returns HTTP 400 `logprobs_not_supported` before admission.

### Token trace

Two Chat Completions extensions give a client what it needs to train on its own rollouts, such as
the importance ratio of a policy-gradient update.

`return_token_ids: true` adds top-level `prompt_token_ids` and `choices[0].token_ids`.
`prompt_token_ids` are the ids the request was prefilled with: the rendered and tokenized prompt,
media placeholders included. `token_ids` are every token the model committed, in order. That
includes the stop token that ended the turn, `</think>` and other control markers, and the tokens
of a tool call. With `logprobs: true` as well, `choices[0].token_logprobs` holds one score per
entry of `token_ids`, under the same `logprobs_mode` as `choices[0].logprobs`. In a stream, all
three fields arrive on the finish-reason chunk.

`logprobs_mode` selects what every score means, in `logprobs.content`, `logprobs.reasoning_content`
and `token_logprobs`:

| `logprobs_mode` | Score |
|---|---|
| `"model"` (default) | the raw log-softmax above |
| `"sampler"` | log μ(token), the probability with which the sampler drew the token |

μ is the sampler's distribution for that step. The head logits are divided by the temperature and
cut to the 20 best tokens, or to `top_k` when it is between 1 and 19. Muse Glimmer samples from 64
candidates instead: its cut is 64 tokens, or `top_k` between 1 and 63. Ties go to the lower token
id. `min_p` then removes tokens below `min_p` times the best weight, and `top_p` keeps the shortest
prefix whose weight reaches `top_p` times the total of those candidates. μ renormalizes what is
kept. A greedy request (`temperature: 0`) scores its argmax 0. `top_k: 0` and `top_p: 1` still
leave the cut to 20 tokens (64 on Muse Glimmer), so a sampler score differs from the model score
even at temperature 1.
Speculative decoding preserves μ: drafted, corrected and bonus tokens are scored under the main
model's verification logits like any other token. In sampler mode `top_logprobs` lists only tokens
μ keeps, so an entry can have fewer alternatives than requested.

A token outside μ's support would have probability zero, and its score would be `null`. No
supported sampling path commits such a token, so a `null` score points to an engine defect.

Sampler mode cannot reproduce presence or frequency penalties, because the token counts a penalty
reads at each draw are not part of the score. A sampled request (`temperature` above 0) in sampler
mode must therefore resolve both penalties to 0. Otherwise it fails with HTTP 400
`incompatible_options`. The penalties resolve from the model's sampling preset when the request
omits them, and some presets set one (Qwen4's thinking preset uses `presence_penalty: 1.5`), so
pass `presence_penalty: 0` and `frequency_penalty: 0` explicitly. `logprobs_mode: "sampler"`
without `logprobs: true` returns `logprobs_mode_requires_logprobs`, and a value other than the two
names returns `invalid_logprobs_mode`.

Both fields are Chat Completions only. Responses rejects them as unknown parameters. Anthropic
Messages ignores them, as it ignores every field it does not know.

### Multimodal request

On Muse Glimmer, `image_url` and `video_url` parts may be interleaved with text. Each image uses
up to 4,096 visual tokens. The video processor samples at most 600 frames, targeting two per
second, and encodes adjacent pairs with up to 256 visual tokens per pair. A single frame is
repeated to form a pair. The combined visual tokens must fit `--vision-max-tokens` (default
8,192); timestamps and delimiters also count toward the context limit. A cached prefix covers
only the images or frame pairs it contains. Changing the pixels invalidates reuse at those
positions even if the placeholder token IDs match.

Inkling keeps the decoded resolution. It pads the right and bottom edges to multiples of 40
pixels using the model's pad value, rather than replicating edge pixels. An image contributes
one marker followed by `ceil(height / 40) * ceil(width / 40)` image tokens. Only the latter
count toward `--vision-max-tokens`, summed across the request. Both generation and token
counts reject images over that budget.

For Inkling Chat Completions, `image_url.detail` values `low`, `high`, `auto` (the default),
and `original` all use this native grid. Inkling has no low-resolution or tiled profile. To
reduce token use, resize the image before sending it. The Qwen Decisions detail profiles below
do not apply to Inkling; Responses still accepts only omitted or `auto` detail.

Media needs a server whose Vision is not off:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs.

## OpenAI Responses Core

NInfer implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
registered artifact identities use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | NInfer Responses Core contract |
|---|---|
| `model` | required non-empty string; must equal the artifact-derived public model ID or explicit `--model-id` override |
| `input` | required string or non-empty typed Item array |
| `input[].type=item_reference` | substitutes the exact retained output Item with that ID in place; independent of `previous_response_id`; stale, deleted, or evicted IDs return `item_not_found` |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `prompt_cache_key` | optional continuation-session routing hint; reuse is authorized only by exact prefix and runtime compatibility checks |
| `prompt_cache_options` | optional `{"mode": "implicit"}` (default) or `{"mode": "explicit"}`; see [Prompt cache breakpoints](#prompt-cache-breakpoints); any other member, including retention, returns `parameter_not_supported` |
| `max_output_tokens` | integer at least `16`; default is `--default-max-tokens` |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `reasoning.effort` | Same named levels as Chat Completions; Inkling also accepts a number in `[0, 0.99]` |
| `reasoning.summary` | optional `auto` or `detailed`; omitted uses the effective default `auto`; generated Qwen thinking is always disclosed as native Responses `summary_text` Items and SSE events |
| `chat_template_kwargs.preserve_thinking` | optional boolean controlling whether closed-turn reasoning remains in reconstructed prompts |
| `preserve_thinking` | top-level alias for the same option; conflicting values are rejected |
| `text.format` | omitted or `{"type":"text"}` only |
| `tools` | flat Responses function definitions; see below |
| `tool_choice` | `auto` or `none` |
| `parallel_tool_calls` | omitted or `true` |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | integer 0–20; a positive count requires `message.output_text.logprobs` in `include` |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | optional array; `message.output_text.logprobs` enables [token scores](#token-logprobs); `reasoning.encrypted_content` is accepted and ignored |
| `stream_options` | omitted or `{"include_obfuscation":false}` |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text`; optional `prompt_cache_breakpoint` |
| `output_text` | assistant-message replay part containing string `text`; optional `prompt_cache_breakpoint` |
| `input_image` | user-message part with HTTP(S) or data-URI `image_url`; detail omitted or `auto`; requires a server whose Vision is not off |
| `input_video` | NInfer extension with HTTP(S) or data-URI `video_url`; requires a server whose Vision is not off |
| `reasoning` | native `summary_text` replay Item; legacy raw `reasoning_text` content is also accepted; `encrypted_content` may be null for SDK compatibility but non-null values return `encrypted_reasoning_not_supported` |
| `function_call` | completed assistant call with optional `id`, and required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed tool result with required `call_id`; `output` may be a string or a non-empty array of `input_text` and `input_image` parts; an `input_text` part accepts `prompt_cache_breakpoint` |

Adjacent function-call Items are grouped into one assistant history turn. A reasoning Item attaches
to the following assistant message or function call. Input Item IDs are preserved when supplied and
generated otherwise; duplicate IDs fail.

`input_file`, `input_audio`, image `file_id`, non-`auto` image detail, message `phase`, and other
Item/content types are not supported. Rich function outputs support text and images, but not files.
HTTP media
URLs stored in a response chain are fetched again when that chain is continued; use data URIs when
the historical media bytes must be immutable.

### Prompt cache breakpoints

Every prompt is content-addressed at a small set of boundaries. A boundary is a token depth at
which the Engine can restore a previously published continuation image (KV pages plus the GDN and
speculative state needed to continue) into whichever request shares the exact tokens through that
depth, whether or not that request carries the same `prompt_cache_key`. By default the boundaries
are implicit: the end of the system/developer/tools prefix, and every `<|im_start|>assistant`
opener in the history. Implicit boundaries are looked up on every request; the system/tools
boundary and the opener at the turn-rewrite frontier are also published, so a repeated prefix is
found without any client cooperation.

A client that knows where its stable content ends can mark it instead:

```json
{
  "model": "qwen3.8-27b",
  "prompt_cache_options": {"mode": "explicit"},
  "input": [
    {"role": "developer", "content": [
      {"type": "input_text", "text": "...long instructions...",
       "prompt_cache_breakpoint": {"mode": "explicit"}}]},
    {"role": "user", "content": [
      {"type": "input_text", "text": "...large document...",
       "prompt_cache_breakpoint": {"mode": "explicit"}},
      {"type": "input_text", "text": "Summarize the document."}]}
  ]
}
```

`prompt_cache_breakpoint` is accepted on `input_text`, `output_text`, and `function_call_output`
`input_text` parts, and must be exactly `{"mode": "explicit"}` (`invalid_value` otherwise; other
members return `parameter_not_supported`). A marked part that ends its message places the boundary
after the rendered message close, so the whole message including its template framing is
cacheable; a marked part followed by more parts places the boundary at the end of that part's
text. On the final message the boundary sits at the assistant opener the request appends, which
is exactly the prefix the next turn's history reproduces. A breakpoint on a system or developer
message lands on the system/tools boundary. Marked boundaries are always looked up and always
published. A byte cut inside a merged token snaps back to the deepest exact token prefix before
it, and a boundary past the turn-rewrite frontier is dropped because the lane must end the
request holding state there. At most four breakpoints are accepted per request; a fifth returns
`too_many_prompt_cache_breakpoints`. Top-level `instructions` is a string and cannot carry a
breakpoint.

Publishing is not free in the same way everywhere. The boundary at the turn-rewrite frontier
(the generation opener, and therefore a final-message breakpoint) is published from the
completed lane's image after the last token, off the request's own latency path. Every other
boundary is captured during prefill, which stops at that depth and copies the state through it
to the host before continuing; a request pays that once per unpublished prefix, and concurrent
requests needing the same one wait for a single builder. Mark a large stable prefix once, not
every block.

`prompt_cache_options.mode` selects how the implicit boundaries combine with marked ones.
`implicit` keeps them all, so a marked request still benefits from template boundaries.
`explicit` suppresses the implicit system/tools and opener boundaries and content-addresses only
the marked parts. Neither mode changes `prompt_cache_key` session routing or the lane-local
checkpoints that serve a resident conversation; both keep working without breakpoints.

Breakpoints are content-addressed, so they never grant access to state: a request reaches a
boundary's image only by presenting the exact tokens, token types, and MRoPE positions through
that depth under the same artifact/runtime compatibility key. The images live in the L2/L3
continuation tiers selected at startup (`--continuation-cache l1-l2` or `l1-l2-l3`); without
those tiers, breakpoints are accepted but publish nothing, and only resident-lane prefix reuse and
retained L1 lanes apply.

### Function tools

Responses function definitions are flat rather than Chat Completions' nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  },
  "strict": false
}
```

NInfer renders these definitions in the Qwen prompt and parses model output into separate
`function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
`call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item in
a later request. NInfer does not execute functions or enforce JSON Schema through constrained
decoding, so `strict:true`, `tool_choice:required`, named tool choice, hosted tools, MCP tools, and
custom free-form tools are rejected.

A `function_call` Item is `completed` when the model closed the call and `incomplete` when the
output ended inside it; a message Item followed by calls is always `completed`. See
[Tool calls](#tool-calls).

### Response object and usage

A terminal wire response has `object: "response"` and exactly one of `completed`, `incomplete`, or
`failed` in `status`, plus a typed `output` array. `cancelled` is not emitted. NInfer may emit:

- when generated reasoning is non-empty, a `reasoning` Item containing it as native `summary_text`;
- an assistant `message` containing an `output_text` part;
- one or more `function_call` Items.

Reasoning disclosure is always enabled. Omitting `reasoning.summary` selects the truthful effective
default `auto`, which is echoed in the response envelope; an explicit `auto` or `detailed` value is
echoed unchanged. Ordinary model/string stops produce `completed`. Output-token or
context-capacity exhaustion produces `incomplete` with
`incomplete_details.reason: "max_output_tokens"`. Errors accepted after an SSE response has started,
including cancellation while the connection remains writable, produce `response.failed` with an
error; validation and preparation errors remain normal HTTP error responses.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17, "cache_write_tokens": 25},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
prompt prefix the Engine reused, whether from a resident lane or a restored continuation image.
`cache_write_tokens` is the depth of the deepest boundary this request captured for publication
beyond what it reused, clamped so that `cached_tokens + cache_write_tokens <= input_tokens`; it is
`0` when the request published nothing new, including when every boundary was already in the
cache. Neither value is a billing category.
`output_tokens` is the count of accepted generated token IDs, including a withheld stop token when
applicable. `reasoning_tokens` is counted in the Qwen output decoder while accepted tokens are
still in the reasoning channel; it is not estimated by re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added`, followed by a reasoning-summary or message content part;
3. zero or more `response.reasoning_summary_text.delta` or `response.output_text.delta` events;
4. matching summary/content completion and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

Each function call is its own Item and streams while the model writes it:

1. `response.output_item.added` with an `in_progress` `function_call` Item whose `arguments` is
   empty;
2. `response.function_call_arguments.delta` events for the argument fragments;
3. `response.function_call_arguments.done` and `response.output_item.done` when the model closes
   the call.

The reasoning and message Items are finished before the first call's Item is added, so Items never
interleave. If the output ends inside a call, that call's `.done` events come at the end of the
stream, with status `incomplete`. IDs, output indices, and content indices remain stable, and
concatenated deltas equal the terminal Item. Responses SSE does not emit the Chat Completions
`[DONE]` sentinel.

With tools enabled, ordinary answer text still streams immediately. The only text held back is
trailing whitespace and a possible `<tool_call>` prefix, until the next output settles them.
Malformed tool markup is flushed back as ordinary text without losing bytes.

For stored streams, successful storage is the commit point before staged completion events are sent.
A disconnect or cancellation before that point does not create a retrievable record; a disconnect
while flushing after commit does not erase it. The server emits at most one terminal event.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so resident
prefix reuse applies naturally.

`item_reference` is a separate mechanism: each occurrence is replaced in place by the exact stored
output Item it names, preserving surrounding input order. It neither implies nor rewrites
`previous_response_id`; both mechanisms may be used in one request. Deleting or evicting the owner
invalidates its Item references, while contexts already copied into stored descendants remain usable.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
identity then determines whether the Engine restores a turn checkpoint or performs a full reset.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found` |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`) |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A single Response larger than the configured store
capacity fails with `response_store_capacity_exceeded` rather than silently pretending it was
stored.

Stateless replay uses the public `summary_text` from a reasoning Item as the following assistant
turn's `reasoning_content`. This works with `store:false` and does not depend on server-side state.
AI SDK clients may still send `include:["reasoning.encrypted_content"]`; NInfer accepts that hint
with either store value but ignores it and never emits `encrypted_content`.

### Responses input token count

`POST /v1/responses/input_tokens` accepts `model`, `input`, and the thinking-history options
`preserve_thinking` / `chat_template_kwargs.preserve_thinking`. It performs the same typed Item,
template, and media expansion and does not run generation:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management, hosted
moderation, safety/user identifiers, Structured Outputs/JSON mode, background execution,
compaction, files/audio, and OpenAI-hosted/MCP/custom tools. `prompt_cache_key` is a continuation
routing hint and never bypasses exact prepared-prefix checks. No encrypted field is produced. These
are explicit compatibility boundaries; unsupported values return capability errors rather than
being silently accepted.

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint supports system text, user/assistant history, text and image blocks, thinking blocks,
tool-use history, tool results, client-defined tools, non-streaming responses, and Anthropic SSE
events. `thinking.type: "disabled"` disables thinking; other supported values enable it.
The independent top-level `preserve_thinking` boolean controls closed-turn history and otherwise
uses the server default. Sampling accepts `temperature`, `top_p`, and `top_k`, plus `min_p` as a
NInfer extension.

A stream opens content blocks in output order with contiguous indices: thinking, then text, then
one `tool_use` block per call. A `tool_use` block starts as soon as its call is announced, with the
call's `id`, its `name`, and `input: {}`. It then streams `input_json_delta` fragments that
concatenate to the call's input and stops when the model closes the call. See
[Tool calls](#tool-calls).

Anthropic `output_config.effort` accepts the protocol values `low`, `medium`, `high`, `xhigh`, and
`max`. The value is then checked against the loaded chat template in the same way as the OpenAI
endpoints; Qwen's effort-capable template exposes `low`, `medium`, and `xhigh`. Inkling accepts
all five levels. `thinking.budget_tokens` does not set a numeric effort or cap reasoning tokens;
`thinking.type` controls whether thinking is enabled. Combining
an effort with `thinking.type: "disabled"` is rejected as contradictory.

Anthropic's `model` field is treated as a response label and does not select the loaded artifact.

`cache_control: {"type": "ephemeral"}` on a `text` or `tool_result` block marks a
[prompt cache breakpoint](#prompt-cache-breakpoints) at the end of that block, with the same
placement, snapping, and four-per-request limit as the Responses field
(`too_many_cache_control_breakpoints`). On `system` blocks and `tools[]` entries it is accepted and
counts toward the limit, but changes nothing: that prefix is already an implicit boundary. Only the
ephemeral kind exists (`invalid_value` otherwise) and `ttl` returns `parameter_not_supported`,
because retention is the server's continuation-cache idle timers. The Messages API has no mode
switch; implicit boundaries stay active.

Usage follows the Anthropic split: `input_tokens` counts only the uncached prompt tokens,
`cache_read_input_tokens` the prefix restored from a lane or continuation image, and
`cache_creation_input_tokens` the tokens this request captured for publication beyond that; the
three sum to the prompt. Streaming reports the whole prompt as `input_tokens` in `message_start`,
before admission decides what is reused, and the final split in the `message_delta` usage.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without running GPU generation:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

## OpenAI Decisions

`POST /v1/decisions` implements the generally available request and response wire contract of the
[OpenAI Decisions guide](https://developers.openai.com/api/docs/guides/decisions) and
[API reference](https://developers.openai.com/api/reference/resources/decisions/methods/create),
inspected 2026-11-27. The [OpenAI Python SDK](https://github.com/openai/openai-python) requires version
**3.26.0 or newer** for `client.decisions.create`, and a release with the GA request types to send
part-array instructions, `input_json`, tool items or prompt-cache fields as typed values; its generated
[request types](https://github.com/openai/openai-python/blob/main/src/openai/types/decision_create_params.py)
and [response types](https://github.com/openai/openai-python/blob/main/src/openai/types/decision.py)
describe the SDK wire shape. NInfer runs a local decision adapter for the loaded model, not Luna. This
compatibility does not promise Luna outputs, image preprocessing, confidence calibration or refusal policy.
There is no trained refusal detector, and NInfer does not fabricate `refusal` answers.

Both decision surfaces use the same Engine, weights, `--lora-slots`, bounded FIFO, KV pool and
continuation cache as chat. They are prefill-only: one state, then one independent branch per
question. Use the decision adapter's pool name, such as `qwen3.8-27b-decision-2`. There is no
`gpt-6-luna` alias, and `jev-latest` exists only on TypeSafe. Root `/v1/models` and
`/v1/models/{id}` advertise decision adapters as OpenAI model objects with
`supported_endpoints: ["/v1/decisions"]`, `modalities.vision` reflecting startup Vision capability,
and `context_window` capped
by the target's decision row budget and configured lane context. `max_state_tokens` is the smaller
of the target's state limit and the configured lane context. Every registered decision target
declares 65,536 state tokens and 73,728 row tokens. Generative endpoints still reject these
models, and Decisions rejects base and generative models. Anthropic Messages and its token-count
endpoint retain the ordinary Claude-name fallback but reject registered decision model names.

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.decisions.create(
    model="qwen3.8-27b-decision-2",
    input="I was charged twice this month. Please refund one charge before Friday.",
    questions=[
        {"type": "predicate", "name": "billing",
         "instructions": "Is this message about billing?"},
        {"type": "choice", "name": "tone", "instructions": "What is the tone?",
         "choices": [{"value": "calm"}, {"value": "angry", "description": "An upset message"}]},
        {"type": "score", "name": "urgency", "instructions": "How urgent is it?",
         "levels": [{"label": "Can wait"}, {"label": "Today"}]},
    ],
)
print(result.answers[0].probability)
```

### Decisions request and rendering

`model`, `input` and `questions` are required. `questions` is an ordered array of **1–400**
questions; duplicate names and option values are preserved, not keyed or deduplicated. Each
question requires `instructions` and one of these types:

| Type | Options | Result |
|---|---|---|
| `predicate` | implicit `no`, `yes` | `probability` of `yes` |
| `choice` | `choices`: 2–255 objects with `value` (string or boolean) and optional string `description` | most likely typed `choice`, ordered `probabilities`, `confidence` |
| `score` | `levels`: 2–10 objects with string `label` and optional string `description` | probability-weighted zero-based level index `score`, ordered `probabilities`, `confidence` |

`instructions` is a string or a non-empty array of `input_text`, `input_image` and `input_json`
parts. Adjacent text parts concatenate verbatim. Question images are described under
[Decisions image input](#decisions-image-input); a `prompt_cache_breakpoint` is invalid here.

Each question may have a string `name`; the answer echoes it, or carries `name: null` when it
was absent. Explicit null names or descriptions, numeric choice values and unknown fields are
invalid. Optional `safety_identifier` is a string of at most 128 characters or null. It is
accepted caller metadata, never authentication or prompt text. `prompt_cache_key` and
`prompt_cache_options` are described under [Decisions prompt caching](#decisions-prompt-caching).

`input` is a string or an array of at most 131,072 items:

| Item | Content |
|---|---|
| user message (`role: "user"`) | a string or `input_text`, `input_image` and `input_json` parts |
| developer or system message | a string or `input_text` parts; a system message is a developer message |
| assistant message | a string or `output_text` and `refusal` parts; `phase` is accepted and not rendered |
| `function_call` | `call_id`, `name`, `arguments`, optional `namespace`, `id` and `status` |
| `custom_tool_call` | `call_id`, `name`, `input`, optional `namespace`, `id` and `status` |
| `function_call_output`, `custom_tool_call_output` | `call_id` and an `output` string or `input_text` and `input_image` parts |

Messages may carry `type: "message"`. Each output must follow a call of the same kind with the
same `call_id`; two calls cannot share a `call_id`, and a call needs no output. Video, audio,
files and `file_id` are not supported. Images require a server whose Vision is not off; no image
is stripped when the server cannot process it.

An `input_json` part carries `data`, an object or an array of objects whose nested values may be
any JSON. It renders in place as compact JSON text with its key order and non-ASCII characters
unchanged, as Python's `json.dumps(data, separators=(",", ":"), ensure_ascii=False)` writes it.
Keys such as `role` or `image_url` inside `data` are data: they create no message and fetch no
image. A part is limited to 32 container levels, 10,000 values (every value node, containers
included) and 256 KiB of rendered UTF-8. Python keeps an integer of any size exactly; NInfer
rejects a request with an integer outside the 64-bit range rather than rounding it.

A state of only user messages renders as before: adjacent text parts concatenate verbatim within
each message, and messages join with exactly `\n\n`, without trimming. Images keep their position
among the text parts. Any other item makes the target render the whole state as its own chat
transcript after the state delimiter:

- a developer message is a system turn, at any position;
- consecutive calls attach to the preceding assistant turn as its tool calls, or open an assistant
  turn without content;
- a custom call renders as a tool call with arguments `{"input": <input>}`, and a namespaced call
  as `namespace.name`;
- function arguments that are not a JSON object render as no arguments;
- outputs render as tool turns with their text and images in order;
- there is no generation prompt, tool declaration or reasoning block. Both Qwen families still
  close each assistant turn's empty thinking block, as they do for chat history.

Qwen3.8 uses its chat template's role and XML tool-call framing; Inkling 2 Mini uses its role
tokens and tool format. Qwen4-35B-A3B uses its native encoder with reasoning effort `off`, so the
transcript opens with the encoder's system turn `Reasoning effort is set to off.` A Qwen4
user-only state also opens with that system turn, then the state text, so both state forms share
one prefix. Muse Glimmer 1.5 30B opens every state with `<|begin_of_text|>` and a compact system
turn that holds only its chat template's identity line, `You are an open source large language
model trained by Meta Superintelligence Labs`, with no date, reasoning strength or recipient
guide. A user-only state then opens a user turn for the state text. In a transcript, a leading
developer message joins that system turn, assistant text renders as a `to=user` turn, calls use
the template's recipient form, and outputs render as `tool` turns holding `<tool_output>`. Payload
text is escaped as state text always is, so a message cannot spell a `<|...|>` control token. Muse
escapes each run of adjacent text parts as one string, so a control token split across parts,
such as `<` then `|eot|>`, cannot form either. Muse also escapes tool-call arguments and renders
arguments that are not a JSON object as `{}`. **The decision-2 adapters were trained on user-only
states.** They run conversation and tool states, but their accuracy on them is not qualified.

String-only choices render as `value` or `value: description`, matching TypeSafe's choice
rendering. If any choice is boolean, **every** value renders as a JSON scalar label, so boolean
`true` remains distinct from string `"true"`. Score levels render as `label` or
`label: description`; descriptions do not change the echoed labels or zero-based indices.

The state budget is **65,536 tokens including its delimiter**; each state-plus-branch row must
fit **73,728 tokens** and the configured lane's `--max-context`. Expanded visual tokens and image
delimiters count toward these limits. OpenAI rejects overflow during preparation rather than
silently truncating; an image span is never clipped. Only [System One](#system-one-decisions)
allows the server to opt into truncation.

### Decisions image input

The server accepts images unless its Vision is off. A request cannot enable Vision. When Vision
is off, a valid image request returns HTTP 400 `vision_disabled`
and the decision model cards report `modalities.vision: false`. TypeSafe's state format is unchanged;
this image contract belongs only to OpenAI Decisions.

An image part has `type: "input_image"`, a string `image_url` and optional `detail`. The URL is an
inline base64 data URL or a public HTTP(S) URL; local paths, other schemes and `file_id` are
rejected. The server fetches remote images with the generation endpoints' policy: private and
loopback addresses are refused, connecting may take 5 s and the transfer 60 s, at most three
redirects are followed, and every fetched byte counts toward the request's media budget. A failed
fetch returns 502 `media_fetch_failed` and a timed-out one 504 `media_fetch_timeout`, with `param`
naming the image.

Images may appear in user messages, in tool outputs and in question instructions. At most
**128 image parts** may appear across the whole request, counting every occurrence. Image count is
only one limit: the whole request must also fit its byte, Vision and context budgets. Image
acquisition/preparation uses the same bounded media permit and request lifetime as chat, with
cancellation and deadline handling.

A question image belongs to that question's branch only: it never enters the shared state, its
cache identity or any other question. To compare candidates against shared evidence, put the
evidence in `input` and one candidate in each question:

```json
{
  "model": "qwen3.8-27b-decision-2",
  "input": [{"role": "user", "content": [
    {"type": "input_text", "text": "The shared image is reference image A."},
    {"type": "input_image", "image_url": "data:image/png;base64,..."}]}],
  "questions": [{"type": "predicate", "name": "candidate_1",
    "instructions": [
      {"type": "input_text", "text": "Is candidate image B a variant of reference image A?"},
      {"type": "input_image", "image_url": "https://example.com/candidate-1.jpg"}]}]
}
```

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
image = base64.b64encode(Path("product.png").read_bytes()).decode("ascii")
result = client.decisions.create(
    model="qwen3.8-27b-decision-2",
    input=[{"role": "user", "content": [
        {"type": "input_text", "text": "Inspect this product."},
        {"type": "input_image", "image_url": f"data:image/png;base64,{image}",
         "detail": "original"},
    ]}],
    questions=[{"type": "predicate", "name": "damage",
                "instructions": "Is there visible damage to the product?"}],
)
print(result.answers[0].probability)
```

The image profiles are **Qwen-specific**, not a promise of Luna's image preprocessing:

| `detail` | Transformation |
|---|---|
| `low` | native aspect-preserving, 32-aligned smart resize, with the embedded minimum pixel area and a maximum capped at **262,144 pixels / 256 merged image tokens**; this is an area ceiling, not a limit of 512 on each edge |
| `high` | native smart resize using the checkpoint's embedded minimum/maximum pixel-area settings; one image grid, without hidden tiling |
| `auto`, omitted or null | deterministically resolves to `high` |
| `original` | preserve the decoded, orientation-corrected RGB pixels; replicate the trailing row/column to pad dimensions up to multiples of 32, without resize, crop or minimum-area enlargement |

Padding is real image content, not masked tokens. Detail does not change based on question count,
queue state or cache reuse. Every transformed image must fit the resource bounds; `high`/`auto`
can therefore fail even after native resizing. The server never silently lowers detail or retries
an oversized `original` image at a reduced resolution. The existing generation preprocessing and
generation endpoints' accepted `detail` values are unchanged.

Inkling 2 Mini accepts and ignores `detail`, as in its [chat requests](#multimodal-request): each
image keeps its decoded resolution, padded right and bottom to multiples of 40 pixels, and
contributes one marker plus `ceil(H/40) × ceil(W/40)` image tokens. The raw-patch and
attention-pair figures that follow are Qwen's. Inkling's images are bounded by the request
byte limits, `--vision-max-tokens`, and the state and row token limits.

Muse Glimmer 1.5 30B also accepts and ignores `detail`. Each image goes through the checkpoint's
own processor, as in [chat requests](#multimodal-request), and contributes `<|image_start|>`, up to
4,096 visual tokens and `<|image_end|>`. Every image in the request counts toward
`--vision-max-tokens`. The distinct question images of one decision also share one Vision output
of **4,096 visual rows**: a decision whose distinct question images need more is rejected with 413
`media_budget_exceeded` and is never downscaled. A question image is encoded again for the
branches even when the state shows it. The Qwen raw-patch and attention-pair limits do not apply;
Muse images are bounded by the request byte limits, `--vision-max-tokens`, the 4,096-row question
image limit, and the state and row token limits.

For an aligned still image, raw patches are `P = (H/16) * (W/16)`, merged image tokens are
`V = P/4 = H*W/1024`, and the attention-work charge is **`P*P`**, not `V*V`. Request-wide Vision
charges count a question image once however many questions show it, and not at all when the
state shows the same content under the same effective preprocessing. Questions sharing an image
share one encoding of it. Inkling 2 Mini also reuses the state's encoding of an image the state
shows; Qwen encodes that image again for the branches. Each occurrence of an image within the state
is charged and encoded. An image's tokens count in every row that contains it. The limits are:

| Resource | Limit |
|---|---|
| HTTP request body, including base64 expansion | `--max-request-mib` |
| One image's bytes after base64 decoding | 256 MiB, also bounded by the remaining request media-byte budget |
| One decoded raster, before transformation | 64 Mi pixels |
| Aggregate merged Vision tokens | `--vision-max-tokens`, default 8,192 |
| Aggregate raw patches | 131,072 |
| Aggregate attention pairs | 134,217,728 |
| State / state-plus-branch | 65,536 / 73,728 tokens and the configured lane context |

The startup execution envelope also limits each whole image to the smaller of context capacity and
`--vision-max-tokens`. That flag is a capacity limit, not a resize target, and raising it does not
raise the attention-pair limit. Attention alone permits at most 2,896 merged tokens in one still
image, with aligned geometry potentially reducing that ceiling. For example, a 1920×1080 original
image pads to 1920×1088 (2,040 tokens and 66,585,600 pairs), whereas 2048×1536 already requires
150,994,944 pairs and is rejected even at the default 8,192-token setting.

Vision runs once per state image needed to compute the shared state, never once per question, and
once per distinct question image. An exact cached state reuses its KV/GDN state without rerunning
Vision. Identity includes image content and effective preprocessing: resizing and edge-padding the
same image to the same grid cannot alias.

**Image execution support is not image-task qualification.** The existing decision adapters were
trained on text, and never saw an image inside a question. Their image-task accuracy and
confidence calibration need separate evaluation; the text-only fidelity and mixed-load
measurements do not establish either. Image decisions use
the same pointer head and LoRA factors as text decisions, and no image-trained adapter or refusal
detector is fabricated.

Numerical integration checked on 2026-10-07 with RTX 4090 (`sm_89`, CUDA 13.2), the groupwise-int
27B artifact, `qwen3.8-27b-decision-1` and BF16 KV: 10 cold synthetic image requests / 30 questions
had max |Δp| **0.001869**, mean per-question max |Δp| **0.000397**, **zero changed argmax answers**,
and exact input-token accounting against the independent PyTorch reference. Cases covered all
effective detail profiles, same-grid resize versus padding, changed pixels, multiple images and a
1,185-token branch. Engine/reference pass widths were 128/1,024; prefix and continuation reuse were
off. The reference independently decodes and transforms the original inputs with embedded frontend
resources, evaluates Vision and the shared state, restores that state for each branch, and evaluates
the BF16 pointer-head parameters in FP64. This checks implementation fidelity, not image-task
accuracy. To compare another native requests JSONL, use `image-capture` and then `image-gates` in
[`tools/parity/qwen3_8_27b/decision.py`](../tools/parity/qwen3_8_27b/decision.py); capture from a cold
BF16 server and stop it before running the reference on the same GPU. Inkling 2 Mini's image
results are in [Inkling 2 Mini fidelity](#inkling-2-mini-fidelity).

Question images were checked the same way on 2026-11-28 (CUDA 13.4, the v2 groupwise-int 27B
artifact, `qwen3.8-27b-decision-1`, BF16 KV): 4 cold requests with 9 questions put one to three
images in question instructions, with one image also in the state. Max |Δp| was **0.0111**,
mean **0.0046**, no answer changed and input-token accounting was exact. Text-only decisions are
bit-identical with and without question-image support on both targets.

### Decisions prompt caching

A decision's reusable prefix is its shared state: the rendered `input`. Questions, including
their images, are outside it and are never cached. By default the whole state is one implicit
boundary, so a repeated `input` reuses its state without client changes. A client can mark
boundaries inside the state with `"prompt_cache_breakpoint": {"mode": "explicit"}` (or null, for
none) on an `input_text` or `input_image` part of a user, developer or system message or of a tool
output. A text marker sits at the end of that part's tokens, moved back to a token boundary when
the part ends inside a token; an image marker sits after the image's last token, so no boundary
divides an image. Markers do not change the rendered tokens.

```json
{
  "model": "qwen3.8-27b-decision-2",
  "prompt_cache_key": "refund-policy",
  "input": [{"role": "user", "content": [
    {"type": "input_text", "text": "...long policy document...",
     "prompt_cache_breakpoint": {"mode": "explicit"}},
    {"type": "input_text", "text": "\n\nCustomer: I want my money back."}]}],
  "questions": [{"type": "predicate", "instructions": "Is the customer eligible for a refund?"}]
}
```

`prompt_cache_options.mode` selects the boundaries a request writes and looks up:

| Mode | Writes | Looks up |
|---|---|---|
| `implicit`, null or omitted | the whole state and the latest three markers | the whole state, the written markers and up to the latest 80 markers |
| `explicit` | the latest four markers | the written markers and up to the latest 80 markers |

In explicit mode a request without markers reuses nothing, from a retained lane or a cached image,
and publishes nothing. A restore takes the deepest boundary whose exact prefix (tokens, image
identities, preprocessing and positions) was published, then prefills the rest of the state. The
answers then reproduce the input semantics of a cold decision, not its arithmetic. With prefix
reuse on, every decision leaves its whole state in a retained lane, whatever its mode, and the next
request decides by its own mode whether to continue it. A retained lane continues only within its
own `prompt_cache_key` partition; in explicit mode it continues only from a frontier that is one of
the request's boundaries.

`prompt_cache_key` is a string of at most 64 characters or null. It partitions reuse: a request
reuses only states written under the same key, and requests without a key share one partition.
An empty key is the same as no key.
`prompt_cache_options.ttl` accepts only `"30m"`. Every decision state this server publishes stays
in the L2 and L3 tiers for at least 30 idle minutes, unless capacity eviction drops it sooner. The
reusable prefix has no minimum length. Breakpoints are written to the
[continuation cache](continuation-cache.md#system-one-decision-states) only when it is enabled and
prefix reuse is not disabled.

### Decisions answers, usage and errors

The response contains exactly `model`, `answers` and `usage`: no generated ID, `latency_ms`,
`compute_units` or generation envelope. `answers` preserves question order and has unrounded
probabilities. Choice distributions are arrays of `{value, probability}` with original JSON
value types. Score distributions are arrays of `{value, label, probability}`, with integer
indices starting at zero. Ties select the first most likely option.

NInfer uses the existing System One confidence formulas, **not a Luna-guaranteed calibration**.
For normalized probabilities `p` over `K` options, choice confidence is
`(max(p) - 1/K) / (1 - 1/K)`. Score confidence is
`max(0, 1 - sum(p[i] * abs(i - mode)) / D)`, where `mode` is the first most likely level and
`D = sum(abs(i - (K-1)/2)) / K`. The score itself is `sum(i * p[i])` over the returned
probabilities. A predicate has no separate confidence.

| Usage field | Meaning |
|---|---|
| `input_tokens` | expanded state tokens, including visual tokens counted once, plus **all** question-branch tokens, including their visual tokens |
| `input_tokens_details.cached_tokens` | state tokens actually reused, including retained or restored state; zero on a cold request |
| `input_tokens_details.cache_write_tokens` | state tokens this request queues for publication beyond the reused ones: its deepest written boundary minus `cached_tokens`, or zero. Publication finishes after the answer, so the count includes a write that later fails or that a concurrent identical write makes redundant |
| `output_tokens` | zero: decisions do not generate tokens |
| `output_tokens_details.reasoning_tokens` | zero |
| `total_tokens` | equals `input_tokens` |

Errors use the standard OpenAI `{"error": {"message": ..., "type": ..., "param": ..., "code": ...}}`
shape: **400** for validation, disabled Vision, invalid media, unsupported modality and token overflow;
**413** for request/media resource budgets; **404** for unknown or
non-decision models; **401** for authentication failure. Queue saturation and timeout retain the
existing **429**/`server_overloaded` and **503**/`request_queue_timeout` codes and retry headers.
HTTP request-size limits still apply. Responses carry `x-request-id`, not TypeSafe's request-ID header.

Decision events and metrics are shared with TypeSafe, not a second accounting path:
`decision_start`, `decision_done` and `decision_error` identify the protocol as
`openai_decisions` or `systemone` (schema 24 and later). The `ninfer:decision_*` metrics aggregate both
surfaces, and both use the same retained-state and continuation-cache reuse rules described below.

## OpenAI Embeddings

`POST /v1/embeddings` follows the OpenAI embeddings request and response shape and adds two
extensions: typed-content items with images, in llama.cpp's multimodal shape, and an
`instruction`. An embedding adapter answers it. The adapter is a LoRA adapter plus a linear
embedding head, converted with `--embedding-head`, and lives in the same `--lora-dir` pool and
`--lora-slots` as generative and decision adapters. Name it by its pool name. Qwen3.8-27B,
Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B serve embeddings. Embeddings use the same
Engine, weights, bounded FIFO and KV pool as chat. An embedding is prefill-only: the instruction
state, then one branch per item. Nothing is sampled, decoded or cached; the lane
retains nothing afterwards.

```python
from openai import OpenAI

client = OpenAI(api_key="local", base_url="http://127.0.0.1:8080/v1")
result = client.embeddings.create(
    model="qwen3.8-27b-embedding-2",
    input=["A refund request for a duplicate charge.", "Photosynthesis in plants."],
    dimensions=256,
    extra_body={"instruction": "Represent the customer message for retrieval."},
)
print(len(result.data[0].embedding))
```

The OpenAI Python SDK sends `encoding_format: "base64"` when the caller names none and decodes
the vectors itself, so `result.data[i].embedding` is a list of floats in both encodings.

### Embeddings request

| Field | Contract |
|---|---|
| `model` | required; an embedding adapter's pool name |
| `input` | required; see the input shapes below |
| `dimensions` | optional integer from the adapter's smallest Matryoshka width to its `embedding_dimensions`; default `embedding_dimensions` |
| `encoding_format` | `float` (default) or `base64` |
| `instruction` | NInfer extension, optional string; see below |
| `user` | optional string, accepted and ignored |

Unknown fields return 400 `unknown_parameter`. A null optional field reads as absent.

`input` is one of:

- a non-empty string, which is one item;
- a content object `{"content": ...}`, which is one item;
- an array of 1 to 2,048 items, each a non-empty string or a content object, in any mix.

A content object holds exactly `content`: a non-empty string, or an array of parts in order.
A part is `{"type": "text", "text": ...}` or
`{"type": "image_url", "image_url": {"url": ..., "detail": ...}}`, the Chat Completions part
shape. `image_url` must be an object; a bare URL string is rejected. An item needs non-empty
text or an image. The `url` is an inline `data:image/...;base64,` URL or a public HTTP(S) URL,
fetched with the [Decisions image policy](#decisions-image-input), and `detail` (`auto`, `low`,
`high` or `original`) selects the same per-family profile as Decisions. A request holds at most
128 image parts. A server whose Vision is off answers an image item with 400 `vision_disabled`.

Token-id input (an array of integers, or an array of integer arrays) returns 400 `invalid_type`.
Client token ids come from another tokenizer and cannot be read. An empty string returns 400
`invalid_value`, as OpenAI does. Limits reject a request; nothing is truncated.

The state is the family's system turn holding the instruction, then the user-turn opener. On
Qwen4-35B-A3B the native encoder's effort-off system turn,
`<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n`, comes first. On Muse
Glimmer 1.5 30B `<|begin_of_text|>` comes first, the instruction's system turn is
`<|start|>system<|message|>` + instruction + `<|eot|>`, and the user opener is
`<|start|>user<|message|>`. Without `instruction` the server uses the adapter's
`default_instruction`. `"instruction": ""` omits the instruction's system turn. Each item
continues the state alone as its own text and images, the end of the user turn, and the pooling
token. Every family escapes text with the kev-v1 rule and tokenizes it with added-token parsing.
The adapter's head reads the final hidden state at the pooling token. On Qwen4-35B-A3B, which has
no final norm, that is the final mixer's output. On Muse Glimmer 1.5 30B an item ends with
`<|eot|><|end_of_text|>`, and the head reads the final norm at `<|end_of_text|>`. A Muse head has
up to 6,656 rows, the model's hidden width; `muse-glimmer-1.5-30b-embedding-1` has 4,096 with
Matryoshka widths from 64 to 4,096. The server truncates the head output to `dimensions` and
divides it by its Euclidean norm, in FP64, then rounds to FP32. A zero vector stays zero.

Similarity scores rank candidates but are not calibrated confidences, so clients should not apply
fixed score or gap cutoffs to decide whether a top result answers a query.

On Qwen3.8-27B, embedding passes use the INT8 activation routes of chat prefill, unlike decision
question passes, which stay on BF16 activations. Against BF16 activations, served development
MRR@10 moved by at most 0.002 at every width, and throughput rose from 2,215 to 5,300 tokens/s
([performance](performance.md#embedding-passes-on-the-a8-route)). Inkling 2 Mini runs its native
4-bit and 8-bit experts for embeddings, as it does for everything else. Qwen4-35B-A3B runs BF16
activations, eagerly and without MTP, as for decisions. Muse Glimmer 1.5 30B runs its trained
per-token INT8 activations, as it does for everything else, eagerly and without DFlash-2.
`muse-glimmer-1.5-30b-embedding-1` ran 72.0 items/s on the 17,369 development texts
([performance](performance.md#muse-lora-adapters)). Its image items follow the Muse decision image
policy, so the distinct images of one request share 4,096 visual rows.

The instruction state is at most 8,192 tokens. An item is at most 32,768 tokens and the adapter's
`max_item_tokens`. The state plus all items is at most 262,144 tokens. The state plus the longest
item must also fit the configured lane context. Image tokens count toward these limits.

### Embeddings response and errors

```json
{"object": "list",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456]}],
 "model": "qwen3.8-27b-embedding-2",
 "usage": {"prompt_tokens": 42, "total_tokens": 42}}
```

`data` keeps request order. A `float` embedding prints each component as the shortest decimal
that reads back as the same FP32 value, with `.0` after an integral one. A `base64` embedding is
standard base64 of the vector's little-endian IEEE-754 float32 bytes, which
`numpy.frombuffer(base64.b64decode(s), dtype="<f4")` decodes. Both usage counts are the expanded
input tokens: the state once, then every item with its image tokens.

Errors use the OpenAI error object of [Decisions](#decisions-answers-usage-and-errors). A
validation error names its wire path in `param`, such as `input[2].content[0].image_url`:

| Status and code | Cause |
|---|---|
| 400 `invalid_type`, `invalid_value`, `missing_required_parameter`, `unknown_parameter`, `invalid_json` | malformed request, token ids, empty strings, `dimensions` out of range |
| 400 `vision_disabled` | an image item on a server whose Vision is off |
| 400 `context_length_exceeded` (`param: "instruction"` or `"input"`) | the instruction, or an item or the request, exceeds its token limit |
| 400 `invalid_media`, 413 `media_budget_exceeded` | an image that cannot be decoded or exceeds the media budget, with `param` naming its `image_url` |
| 404 `model_not_found` | a name that is not an embedding adapter; for a served base, generative or decision model the message says it does not serve embeddings |
| 429, 502, 503, 504 | queue saturation, failed or timed-out image fetch, and queue timeout, as for Decisions |
| 499 `client_disconnected` | the client disconnected before the embedding finished |

Chat Completions, Responses and Decisions reject an embedding adapter's name with 404
`model_not_found`; Messages rejects it with an Anthropic 404 `not_found_error`.

### Embeddings discovery and accounting

`/v1/models` and `/v1/models/{id}` list each embedding adapter by its pool name with
`supported_endpoints: ["/v1/embeddings"]`, `context_window` (the server's `--max-context`),
`modalities.vision` (startup Vision), `embedding_dimensions`, `matryoshka_dimensions` (ascending,
the last equals `embedding_dimensions`), `max_item_tokens`, `default_instruction`, and
`description` and `release_date` when the adapter carries them.

The request log records each submitted embedding as `embedding_start` and `embedding_done` or
`embedding_error`. `/metrics` counts `ninfer:embeddings_total`, `ninfer:embedding_errors_total`,
`ninfer:embedding_items_total`, `ninfer:embedding_input_tokens_total`,
`ninfer:embedding_images_total` and `ninfer:embedding_execution_seconds_total`. `/telemetry`
reports the lifetime embedding, item, input-token, image, vision-token and error counts in its
`embeddings` object, with per-adapter embedding, item and error counts.

`tools/smoke/serve_embeddings.py` starts its own server for each Vision mode and checks the wire
contract, encodings, `dimensions`, instructions, images, errors and accounting. With
`--openai-sdk-python` (Python 3.11, openai 3.26.0 or newer, and numpy) it also drives
`client.embeddings.create`:

```bash
/path/to/python3.11 tools/smoke/serve_embeddings.py \
  --server-bin build-sm89/apps/ninfer-serve --artifact models/qwen3_8_27b.ninfer \
  --adapter /path/to/qwen3.8-27b-embedding.lora.ninfer \
  --openai-sdk-python /path/to/openai/bin/python
```

## System One decisions

Qwen3.8-27B, Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B also serve TypeSafe's System
One protocol: one state and a set of typed questions (`noul`, `choice`, `score`) in, calibrated
option probabilities out. A System One model is a *decision adapter* in the `--lora-dir` pool: a
LoRA adapter plus a pointer head, converted with the target's `convert_lora.py --decision-head`
(see the [Qwen3.8-27B](maintainer/qwen3.8-27b-lora-adapters.md),
[Inkling](maintainer/inkling-2-mini-lora-adapters.md),
[Qwen4-35B-A3B](maintainer/qwen4-35b-a3b-lora-adapters.md) and
[Muse Glimmer 1.5 30B](maintainer/muse-glimmer-1.5-30b-lora-adapters.md) adapter authorities).
Decisions run in the same process as chat and OpenAI Decisions and share their weights, KV pool,
lanes, and `--lora-slots` residency; they are prefill-only and never sample, decode, or draft.
Qwen3.6-35B-A3B has no adapter pool and serves no System One model.

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --lora-dir lora --systemone-default qwen3.8-27b-decision-2 --max-context 16384
```

TypeSafe's `GET /v1/models` shares OpenAI's path but not its body, so the System One routes live
under `/typesafe`, the base path Vercel AI Gateway also gives the TypeSafe API beside its OpenAI-
and Anthropic-compatible ones, and the root `/v1/models` stays OpenAI's. Point the TypeSafe SDK at
it with `base_url`; the SDK requires a key even for an open server:

```python
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

client = TypeSafeClient(api_key="local", base_url="http://127.0.0.1:8080/typesafe")
result = client.system_one(
    state="I was charged twice this month. Please refund one charge before Friday.",
    questions={
        "billing": Noul(instructions="Is this message about billing?"),
        "tone": Choice(instructions="What is the tone?", criteria={"calm": None, "angry": None}),
        "urgency": Score(instructions="How urgent is it?", criteria=["Can wait", "Today"]),
    },
)
```

Request validation, rendering, the token layout, answers, confidences, rounding, and usage follow
kev's System One server exactly, including FastAPI's 422 error list for invalid bodies. `model`
names a decision adapter by its pool name. `jev-latest`, the SDK's default and the value used when
`model` is omitted, answers with `--systemone-default`, or with the pool's only decision adapter
when the flag is unset; with several decision adapters and no flag it is unbound. The response
`model` is the adapter that answered, not the alias. Generative adapters and the base model are not
System One models. Decision adapters are discoverable OpenAI models for `/v1/decisions` only,
not OpenAI or Anthropic generation models.

A `noul` answer is `{"type": "noul", "noul": p}` and carries no `confidence`; `choice` answers
(`choice`, `confidence`, `probabilities`) and `score` answers (`score`, `legend`, `probabilities`,
`confidence`) do, as in TypeSafe's API.
`usage.input_tokens` counts the state and every question branch; `usage.output_tokens` is the token
count of the answers' Python `json.dumps` text. `latency_ms` is the engine's time on the decision,
to 0.1 ms: the restore of a cached state image, if any, plus execution from admission to result,
excluding the queue wait.

By default, System One rejects a rendered, encoded state over 65,536 tokens, including the state
delimiter. For a state one token over the limit, HTTP 422 has this body:

```json
{"detail":"state is 65,537 tokens, over the 65,536-token limit (the <state> token included): shorten the document or split it across requests; or start the server with KEV_TRUNCATE_STATES=1 to read only its first 65,536 tokens (responses then say truncated: true)"}
```

Start `ninfer-serve` with `--systemone-truncate-states` or set `KEV_TRUNCATE_STATES=1` to read only
the first 65,536 tokens. Every successful answer in this mode includes `truncated` (true or false),
`usage.state_tokens` (the original count) and `usage.state_tokens_used` (the count the model read).
Both counts include the delimiter. The default mode omits all three fields. Each System One model
card, including `jev-latest`, reports `max_state_tokens` and `truncate_states`.

In either mode, each question branch plus the state the model reads must fit both the 73,728-token
row limit and the lane's `--max-context`. A row that exceeds either limit gets HTTP 422.

| Status | When |
|---|---|
| 400 | the body cannot be decoded: ill-formed UTF-8, a lone UTF-16 surrogate, an integer of more than 4,300 digits, or nesting deeper than 1,000 |
| 401 | `--api-key` is set and the request carries no matching bearer or `x-api-key` key; also sends `www-authenticate: Bearer` |
| 404 | no System One model answers to `model`, or the path is unknown (`{"detail": "Not Found"}`) |
| 413 | the body exceeds `--max-request-mib` |
| 422 | validation errors (FastAPI's list), or a decision beyond its token budgets |
| 429 | the pending queue is full; sends `Retry-After: 1` and `retry-after-ms: 1000` |
| 503 | the pending deadline passed; same retry headers |
| 500 | an internal error, `{"detail": "Internal Server Error"}` |

Every response under `/typesafe/`, errors included, carries `x-typesafe-request-id`: the request's
own value when it sends one, otherwise a fresh uuid4 hex. A repeated state is not recomputed: it
continues from a lane that retained it or, once no lane does, is restored from the exact-state image
its first decision published to the L2/L3 continuation tiers
([decision states](continuation-cache.md#system-one-decision-states)); `--no-prefix-reuse` disables
both. A decision that reuses its exact state, retained or restored, reads the bytes the cold
decision computed and repeats its probabilities exactly. One that continues a shorter retained state
reproduces the input semantics of a cold decision, not its arithmetic. On Qwen3.8-27B its
probabilities agree within kev's 0.03 tolerance rather than bit for bit. On Inkling 2 Mini the
native A4 route moves them further ([Inkling 2 Mini fidelity](#inkling-2-mini-fidelity)).
On Qwen4-35B-A3B they are held to the BF16 floor of a plain prefill rather than to kev's tolerance
([Qwen4-35B-A3B fidelity](#qwen4-35b-a3b-fidelity)), and on Muse Glimmer 1.5 30B to its
cold-prefill floor ([Muse Glimmer 1.5 30B fidelity](#muse-glimmer-15-30b-fidelity)). kev's demo
routes (`/permute`, `/separate`) are not served, and only `jev-latest` is an alias, exclusively
under `/typesafe`.

The request log records each submitted decision as `decision_start` and `decision_done` or
`decision_error` (see [Structured request log](#structured-request-log)). `/metrics` counts answered
decisions from both surfaces in `ninfer:decisions_total`, `ninfer:decision_questions_total`,
`ninfer:decision_images_total`, `ninfer:decision_vision_tokens_total`,
`ninfer:decision_state_tokens_total`, `ninfer:decision_reused_state_tokens_total`,
`ninfer:decision_branch_tokens_total`, and `ninfer:decision_execution_seconds_total`.
`ninfer:decision_errors_total` counts the decisions that ended in a `decision_error` record.
In-flight decisions count toward `llamacpp:requests_processing` and `llamacpp:requests_deferred`.
`/telemetry` reports the same lifetime counts in its `decisions` object
([Telemetry and events](#telemetry-and-events)).

With `--web-dir`, the [playground](dashboard.md#playground) at `/playground` switches between
TypeSafe System One and OpenAI Decisions, with separate native request drafts, protocol-specific
validation, answer views, and curl/Python snippets. It joins each answer to its decision's records
through TypeSafe's `x-typesafe-request-id` or OpenAI's response `x-request-id`.

### SDK smoke checks

`tools/smoke/serve_systemone_sdk.py` starts and stops its own server, leaving existing servers
alone. Supply Python 3.11 environments with TypeSafe SDK 0.6 and 0.7 installed and, optionally,
OpenAI SDK ≥3.26.0. The optional OpenAI interpreter exercises the real SDK against the same
process; raw HTTP checks cover both surfaces regardless. No SDK is installed by the script.

```bash
/path/to/python3.11 tools/smoke/serve_systemone_sdk.py \
  --server-bin build-sm89/apps/ninfer-serve --artifact models/qwen3_8_27b.ninfer \
  --lora-dir lora --adapter qwen3.8-27b-decision-2 \
  --sdk-python /path/to/typesafe-0.6/bin/python \
  --sdk-python /path/to/typesafe-0.7/bin/python \
  --openai-sdk-python /path/to/openai/bin/python
```

The smoke checks discovery, errors, ordered typed answers, equivalent text rendering, usage,
cross-surface probabilities with TypeSafe's four-decimal rounding allowance, and both decision
surfaces beside greedy chat. It reads the state and row limits that overflow checks use from
`/telemetry`, so it runs unchanged against any decision target. By default `--vision-mode both`
runs with Vision disabled and enabled; image checks cover detail profiles, budgets, accounting,
overload-before-decode and queued cancellation/recovery. The script disables prefix reuse to
compare cold requests.

`tools/smoke/serve_inkling.py` runs the same checks against Inkling 2 Mini. Give it a decision
adapter and a generative adapter, and it links both into a temporary pool. It also checks base
chat tool round trips over the OpenAI and Anthropic SDKs, chat with the generative adapter, and
System One by pool name, by `jev-latest` and with `model` omitted. It waits at least 120 s for
startup.

```bash
/path/to/python3.11 tools/smoke/serve_inkling.py \
  --server-bin build-sm89/apps/ninfer-serve --artifact "$NINFER_INKLING2_MINI_WEIGHTS" \
  --decision-adapter lora/inkling-2-mini/inkling-2-mini-decision-2.lora.ninfer \
  --generative-adapter /path/to/generative.lora.ninfer \
  --sdk-python /path/to/typesafe-0.6/bin/python \
  --sdk-python /path/to/typesafe-0.7/bin/python \
  --openai-sdk-python /path/to/openai/bin/python
```

### System One fidelity

kev holds a served decision model to two bars (its Kev-27B model card): every question's
probabilities within max |Δp| ≤ 0.03 of the evaluation path, with at most one changed answer per 280
questions; and each question asked alone within the same bar of the full request.
`tools/parity/qwen3_8_27b/decision.py gates` measures both over kev's sample, the first 200 clean
decision-v7 development records (280 questions), plus three long cases with multi-chunk states and
branches longer than a pass: 290 questions, every state computed cold. Its evaluation path is a
PyTorch row-form reference: the trainer's PEFT adapter and head over the served artifact's own base
weights, with BF16 KV.

A decision's state chunks run the INT8 activation routes of chat prefill. Its question passes and
long-branch chunks run BF16 activations. The KV codec is the one lossy choice left to the operator,
and it touches only the state: a branch pass attends its own question tokens from their BF16 values
and writes no KV, so only a branch longer than one pass stores its tokens through the codec.

The INT8 state was qualified on an RTX 4090, 2026-12-06, with `qwen3.8-27b-decision-2`, on kev's
sample and on 78 cold states from kev's longdoc-v1 development split: 13 CUAD contract files and 13
synthetic documents at each of about 4K, 8K and 16K tokens, with 307 questions. BF16 state
activations are shown for comparison. The alone-vs-full column is the larger of the two sets.

| `--kv-dtype` | State activations | kev sample, max \|Δp\| (mean), changed / 280 | longdoc-v1, max \|Δp\| (mean), changed / 307 | Alone vs full request, max \|Δp\| | kev's bars |
|---|---|---:|---:|---:|---|
| `bf16` | INT8 (served) | 0.020 (0.0022), 0 | 0.024 (0.0011), 0 | 0.011 | met |
| `bf16` | BF16 | 0.020 (0.0017), 0 | 0.020 (0.0009), 0 | 0.018 | met |
| `rk4v4` | INT8 (served) | 0.051 (0.0047), 3 | 0.060 (0.0028), 0 | 0.013 | missed |
| `rk4v4` | BF16 | 0.055 (0.0045), 3 | 0.098 (0.0030), 0 | 0.017 | missed |

The gates tool's three synthetic long cases are not in the table. On one of them, a state of about
4,000 tokens built from repeated template sentences, one question moves by up to 0.033 with INT8
state activations against 0.003 with BF16, so `decision.py gates` reports a failure on `bf16` KV.
The 78 longdoc-v1 states, of that length and longer, stay within 0.024. A cold 4K- to 16K-token
state is about 2.5 times faster ([performance](performance.md#system-one-decision-latency)).

The codecs, measured on 2026-09-30 with `qwen3.8-27b-decision-1` and BF16 state activations:

| `--kv-dtype` | Served vs reference, max \|Δp\| (mean) | Changed answers / 290 | Alone vs full request, max \|Δp\| | kev's bars |
|---|---:|---:|---:|---|
| `bf16` | 0.018 (0.0026) | 0 | 0.006 | met |
| `int8` | 0.025 (0.0028) | 0 | 0.008 | met |
| `rk8v4` | 0.041 (0.0042) | 0 | 0.007 | missed |
| `rk4v4` | 0.048 (0.0048) | 1 | 0.004 | missed |

A repeated cold decision is bit-identical on every codec. In that measurement the rotated codecs
missed only the probability bar, and only on a few questions: 5 of kev's 280 exceeded 0.03 on
`rk8v4` and 6 on `rk4v4`, none by more than 0.018, while their changed answers stayed within kev's
one per 280. With `qwen3.8-27b-decision-2`, `rk4v4` also changes 3 of the 280 answers, so it misses
both bars. At the task level the codec made no measurable difference even before the current 4-bit
codec: over the development partition's 1,264 clean questions, probed before the segmented branch
Ops, accuracy was 0.870–0.872, Brier 0.184–0.185 and ECE 0.024–0.031 for `bf16`, `int8`, `rk8v4` and
the since-removed `rk4v4-e8`, whose largest deviation (0.205) was four times the current `rk4v4`'s,
against an accuracy standard error of about 0.009.

`bf16`, the `ninfer-serve` default, is the qualified configuration for decisions. `int8` met both
bars with BF16 state activations, but measured 0.031 before the segmented branch Ops, so it sits
near the bar rather than well inside it, and it has not been measured with INT8 state activations.
Choose a rotated codec for chat context capacity (`rk4v4` stores about 3.8 times as
many tokens per GiB as `bf16`) knowing that decisions served beside chat on it keep task-level
quality but are not qualified to kev's bar. A trainer on another quantization of the
base, such as the NF4 QLoRA base the adapters were trained on, differs from any served codec by more than
the codec does ([adapter authority](maintainer/qwen3.8-27b-lora-adapters.md#33-revisit-decision-adapters-use-only-these-six-modules)).

### Inkling 2 Mini fidelity

Inkling 2 Mini has no A16 expert path. Every decision unit runs the checkpoint's native A4/A8
experts, so there is no BF16-activation evaluation path to hold it to. Across 48 visits the A4
route is chaotic. A moved BF16 rounding, router choice or NVFP4 scale shifts the probabilities
more than it would on Qwen. NInfer therefore measures fidelity against the independent reference
[`tools/reference/inkling2_mini/decision.py`](../tools/reference/inkling2_mini/decision.py),
evaluated in FP64 with one isolated state-plus-branch row per question. The bar is the
reference's own variation, taken per column as the worst of its FP32 isolated, continuation,
chunked and unbatched evaluations against FP64. A codec meets the bar when its mean and max |Δp|
and its changed answers are each no larger.
[`tools/parity/inkling2_mini/decision.py`](../tools/parity/inkling2_mini/decision.py) compares
captured probabilities with the reference, given as `REFERENCE ENGINE --bar BAR` JSONL files.

Measured on an RTX 4090 (CUDA 13.4) on 2026-11-22 with `inkling-2-mini-decision-1` and cold
states, through `ninfer --systemone` for text and the server for images. The text set is 28
TypeSafe requests with 55 questions. The image set is 10 OpenAI requests with 26 questions over
20 to 329 state tokens, and every token count matches the reference.

| Set | Evaluation | Mean \|Δp\| | p95 \|Δp\| | Max \|Δp\| | Changed answers |
|---|---|---:|---:|---:|---:|
| text | FP32 reference, isolated | 0.0302 | 0.0761 | 0.113 | 8 |
| text | FP32 reference, worst mode (bar) | 0.0302 | 0.0803 | 0.137 | 10 |
| text | engine, `bf16` | 0.0250 | 0.0698 | 0.0974 | 6 |
| text | engine, `rk4v4` | 0.0289 | 0.0701 | 0.1114 | 9 |
| image | FP32 reference, isolated | 0.0155 | 0.0469 | 0.122 | 1 |
| image | FP32 reference, worst mode (bar) | 0.0253 | 0.1537 | 0.3355 | 3 |
| image | engine, `bf16` | 0.0226 | 0.0964 | 0.151 | 3 |
| image | engine, `rk4v4` | 0.0263 | 0.0757 | 0.366 | 2 |

`bf16` meets the bar on both sets. `rk4v4` meets it on text and misses it on images in mean
(0.0263 against 0.0253) and max (0.366 against 0.3355). That max comes from one question whose
four options nearly tie. Reordering a request's questions and repeating a cold decision both give
bit-identical probabilities. Asking a question alone instead of packed with others changes its
probabilities by up to about 0.05.

Question images were measured on 2026-11-28 with `inkling-2-mini-decision-2`. The question set is
12 OpenAI requests with 27 questions that carry their images in question instructions. The state
set asks the same questions with those images moved into the state, which separates question
images from image decisions in general. Each row has its own bar:

| Set | Evaluation | Mean \|Δp\| | p95 \|Δp\| | Max \|Δp\| | p95 question max | Changed answers |
|---|---|---:|---:|---:|---:|---:|
| question images | FP32 reference, worst mode (bar) | 0.0324 | 0.1043 | 0.157 | 0.1063 | 1 |
| question images | engine, `bf16` | 0.0274 | 0.0861 | 0.123 | 0.0917 | 1 |
| question images | engine, `rk4v4` | 0.0299 | 0.0959 | 0.127 | 0.1099 | 0 |
| state images | FP32 reference, worst mode (bar) | 0.0322 | 0.1074 | 0.163 | 0.1046 | 2 |
| state images | engine, `bf16` | 0.0245 | 0.0742 | 0.0959 | 0.0791 | 0 |
| state images | engine, `rk4v4` | 0.0333 | 0.1115 | 0.164 | 0.1253 | 2 |

`bf16` meets both bars. `rk4v4` misses the question-image bar on one statistic, the p95
per-question max, and the state-image bar on four. Its shortfall therefore belongs to image
decisions on `rk4v4`, not to question images.

Task quality, through an engine-agnostic System One probe with four lanes of 8,192 tokens, on
decision-v7's clean knowable questions. The trainer's row is its own evaluation of the same
weights:

| Evaluation | Split | Questions | Accuracy | Brier | NLL | ECE |
|---|---|---:|---:|---:|---:|---:|
| trainer | development | 1,264 | 0.8576 | 0.2047 | 0.3971 | 0.0321 |
| served, `bf16` | development | 1,264 | 0.8513 | 0.2047 | 0.3903 | 0.0218 |
| served, `rk4v4` | development | 1,264 | 0.8544 | 0.2003 | 0.3829 | 0.0170 |
| served, `bf16` | locked test | 1,200 | 0.8367 | 0.2156 | 0.3867 | 0.0133 |
| served, `rk4v4` | locked test | 1,200 | 0.8358 | 0.2155 | 0.3889 | 0.0129 |

The locked test ran once per codec, under a procedure declared before the run. The codec makes no
measurable difference to task quality. Question by question, though, served probabilities do not
meet kev's bar against the trainer's rows. With `bf16` the median |Δp| is 0.0064, the p95 0.097
and the max 0.52, with 43 changed answers in 1,468 questions, where kev allows about 5. `rk4v4`
gives 0.0068, 0.101, 0.40 and 44. The trainer shows the same A4 route noise against itself. Its
check of packed against alone on the same weights reaches a max of 0.53, with 1 changed answer
in 8 questions. Choose `bf16` for the closer image fidelity and `rk4v4` for context capacity.

### Qwen4-35B-A3B fidelity

Qwen4-35B-A3B has no INT8 activation route, so every decision unit runs BF16 activations. kev's
0.03 bar is still out of reach. Rounding the residual stream to BF16 changes at least one of a
token's top-8 experts on up to 90% of tokens by layer 30. One plain BF16 prefill therefore sits
about 0.3 relative L2 from FP32 at the readout positions. With the routers forced onto FP32's
choices, the same prefill sits about 0.011 away. Two BF16 decompositions of one decision also
differ by that much. Through the untrained heads of synthetic adapters, packed, alone and
32-column chunked runs of one question differed by up to 0.53 in max |Δp|.

NInfer therefore holds the served readout to the BF16 floor of plain prefill.
[`tools/parity/qwen4_35b_a3b/decision.py`](../tools/parity/qwen4_35b_a3b/decision.py) runs each
state-plus-branch sequence through the pinned Transformers modules in FP32, on the artifact's
decoded weights with the PEFT adapter merged in FP32. It reads the final mixer's output at each
option's `<|box_end|>` and at the closing `<|fim_suffix|>`. With `--served DIR` it compares the
Engine's readout hidden vectors with that oracle. The control computes each sequence as one cold
prefill. `--gate 1.15` fails a decision route whose median relative L2, over its option readouts
or over every branch position, exceeds 1.15 times the control's. On the synthetic adapters the
packed and alone routes measured 0.97 to 1.07 times the control.

This checks execution fidelity, not a probability bound. With `qwen4-35b-a3b-decision-1`, measured
on 2026-12-11 on an RTX 4090, the control sat at a median relative L2 of 0.11 to 0.14 at the
option readouts. The packed and alone routes measured 0.94 to 1.02 times the control on `bf16`
at prefill chunks 256 and 32, and 0.94 to 0.95 times it on `rk4v4`.

Question by question, served probabilities stay outside kev's bar against the trainer's own
rows. On decision-v7's 1,468 development questions with `bf16` KV at the trainer's temperature,
1.481, the median |Δp| per option is 0.0001, the p95 0.017 and the max 0.25, with 31 changed
answers. The trainer's own check of packed against alone on the same weights reaches a max of
0.092 in 8 questions. On the 1,264 clean questions, served accuracy is 0.872 and the trainer's
0.868. A repeated cold decision, and a decision on
a state restored from L2, repeat the cold probabilities bit for bit.

### Muse Glimmer 1.5 30B fidelity

Muse Glimmer 1.5 30B quantizes every projection input to per-token INT8, in decisions as in chat,
because that is how the checkpoint was trained. A BF16 rounding difference flips some INT8 codes,
and 52 layers amplify the flips, so kev's 0.03 bar is out of reach here too. Measured with
synthetic rank-16 adapters on BF16 and `fq4g32` KV, one cold prefill sits at a median relative L2
of 0.41 to 0.47 from FP32 at the readout positions, and two cold prefills of the same sequences at
prefill chunks 256 and 2,048 sit 0.37 to 0.46 apart.

NInfer therefore holds the served readout to the floor of a cold prefill.
[`tools/parity/muse_glimmer_1_5_30b/decision.py`](../tools/parity/muse_glimmer_1_5_30b/decision.py)
runs each state-plus-branch sequence through the FP32 reference in the checkpoint's trained
quantization profile, on its exactly decoded weights with the PEFT adapter applied. It reads the
final norm at each option's closing delimiter and at the decide delimiter. The control computes
each sequence as one cold prefill. `--gate 1.15` fails a decision route whose median relative L2
exceeds 1.15 times the control's. On synthetic adapters and a single decision of 60 readouts, the
packed and alone routes measured 0.95 to 1.16 times the control, too few readouts to settle the
arm at 1.158. The same script recomputes every served probability from its own readouts and
requires agreement within 1e-5; the largest measured difference was 4.8e-7.

This checks execution fidelity, not a probability bound. With `muse-glimmer-1.5-30b-decision-1`,
measured on 2026-12-20 on an RTX 4090 over 24 decisions and 1,440 readouts, the control sat at a
median relative L2 of 0.32 to 0.33. The packed and alone routes measured 0.998 to 1.002 times the
control on `bf16` and `fq4g32` KV at prefill chunks 256 and 2,048. Every 95% interval lies
within 0.993 to 1.007.

Question by question, served probabilities stay outside kev's bar against the trainer's own
rows. On decision-v7's 1,468 development questions with `fq4g32` KV at the trainer's temperature,
1.447, the median |Δp| per option is 0.0001, the p95 0.018 and the max 0.25, with 22 changed
answers. The trainer's own check of packed against alone on the same weights reaches a max of
0.11 in 8 questions. On the 1,264 clean questions, served accuracy is 0.879 and the trainer's
0.873. A repeated cold decision, and a decision on a state restored from L2, repeat the cold
probabilities bit for bit.

## Tool calls

Chat Completions, Responses, and Messages use the loaded model's tool-call format. NInfer renders
function definitions into the prompt. It does not execute tools or constrain decoding to the
client's JSON Schema.

Inkling puts function declarations in a `tool_declare` block with `<|content_xml|>`. A generated
call has the form `<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>`.
The server announces the call when it reads the `args` key and colon, streams the JSON object as
written, and completes the call at the end marker. Text after a call remains visible. Inkling's
thinking blocks stay on the reasoning channel, outside the tool parser.

Qwen4-35B-A3B writes the XML form below too, but the engine parses its calls from the
`<tool_call>` and `</tool_call>` control tokens, as the model's reference detector does. Call
markup written with ordinary tokens stays content. The model sometimes opens a call before it
closes its think block. The reference parser rejects such a turn; NInfer ends the reasoning at the
`<tool_call>` token and parses the call as usual. The server publishes a call when its
`</tool_call>` arrives: the announcement, all of its arguments as one fragment, and its end at
once. Its arguments are the
detector's JSON: each value is converted by its declared parameter type, and a value that does not
fit that type stays a string. Text before the first call streams as content, nothing after a call
is published except further calls, and a call the output ends inside is dropped. Stop strings match
content and reasoning text, never a call. These calls do not depend on the request declaring tools.
The rest of this section describes the Qwen3.8 parser.

Qwen writes a call in the template's XML form:

```text
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

NInfer converts this to the protocol's JSON while the model is still generating it, so a client can
show the tool and its arguments as they arrive. A request uses the parser when it declares tools or
carries tool-call history.

A call is announced once `<tool_call>`, optional whitespace, and `<function=NAME>` have arrived and
`NAME` is a valid function name: 1 to 64 characters from `[A-Za-z0-9_-]`, or up to 128 on the
Messages endpoint. The name does not have to be a declared tool. The announcement carries the call
ID and name with empty arguments. The arguments then stream as JSON fragments that concatenate to
the call's `arguments`. Each parameter's type comes from the request's own tool schema:

| Declared parameter type, ignoring `null` | Streamed as |
|---|---|
| `string` | an escaped JSON string, as the model writes it |
| `object`, `array`, or both | the model's JSON as written, once the value starts with `{` or `[` |
| anything else, including undeclared tools and parameters | the whole value at `</parameter>`: its JSON when it parses, otherwise a JSON string |

The parser strips exactly one framing newline from each end of a value and keeps indentation and
inner whitespace. A `string` parameter stays a string even when its text looks like JSON. The
closing `}` arrives only when the model closes the call with `</function>` or a bare
`</tool_call>`. Until then the client never holds a complete-looking argument object for an
unfinished call.

A Hermes-style JSON body inside `<tool_call>` is different: the parser validates it whole at
`</tool_call>` and emits it as one argument fragment.

Text before the first call streams as ordinary content. If some markup never becomes a valid call,
it is released as text with no bytes lost. After the first call, any output that is not another call
is dropped, as the reference Qwen parser does. The request log counts the dropped bytes. Calls are
numbered in output order, and every protocol closes its text block or message before the first
call.

A call that the output ends inside stays incomplete. It keeps exactly the argument prefix that was
streamed and is never closed automatically. The turn then keeps the engine's finish reason instead
of handing control to the client. For the output limit, the context limit, and the repetition guard
the protocols report:

| Outcome | Chat Completions | Responses | Anthropic Messages |
|---|---|---|---|
| every call closed | `finish_reason: "tool_calls"` | each call Item `completed` | `stop_reason: "tool_use"` |
| a call cut short | `finish_reason: "length"` | that Item `incomplete`; the response is `incomplete` | `stop_reason: "max_tokens"` |

Tool-call history must carry JSON-object arguments. An incomplete call cannot be sent back as
history, and neither can a completed call whose arguments are not an object. For the same reason,
stored Responses continuation history keeps only closed calls with object arguments.

A call written inside a `<think>` block that is still open is held back rather than streamed as
reasoning. If `</think>` arrives later, the held text is released as reasoning. If the block never
closes, the call reaches the parser only when generation ends and arrives all at once, not while it
is being written. Reasoning after that `<tool_call>` is held until then as well.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health` and CORS preflight requests remain unauthenticated.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

Every HTTP response, including errors and SSE, carries `x-request-id`. HTTP 429 overload and HTTP
503 queue-timeout responses also carry `Retry-After: 1`. Under `/typesafe/`, a missing or wrong
key is answered in System One's shape (`{"detail": ...}` with `www-authenticate: Bearer`), and
every response also carries `x-typesafe-request-id`. `--cors` adds permissive browser headers,
allows unauthenticated `OPTIONS` preflight, permits SDK authentication/content headers, and exposes
`x-request-id`, `x-typesafe-request-id`, `Retry-After`, and `retry-after-ms`; it is disabled by
default.

Response retrieval rejects unsupported query options explicitly. Input-Item retrieval supports
`after`, `limit=1..100`, and `order=asc|desc`; duplicate, unknown, and invalid pagination parameters
are errors. Delete and cancel routes accept no query parameters.

## Server options

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--model-id ID` | override the public OpenAI model alias | artifact `identity.model_id` |
| `--max-context N` | logical context ceiling of each sequence | `8192` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `--max-context` | `8192` |
| `--max-concurrency N` | maximum admitted requests; valid range `1..8` | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `16` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `30000` |
| `--merge-max-tokens N` | branch-token cap of one merged embedding or same-state decision request; `0` disables [admission merging](maintainer/concurrent-inference-architecture.md) | `16384` |
| `--merge-window-us N` | how long a mergeable request at the queue head waits, from submission, for others to join while a lane is free | `2000` |
| `--prefill-chunk N` | text-prefill chunk | `1024` |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--device N` | CUDA device index | `0` |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--request-log-jsonl FILE` | append full-precision server/request records; `/events` streams the same records regardless | disabled |
| `--web-dir DIR` | serve the built dashboard (`apps/web/dist`) from `/` on this port, and its playgrounds from `/playground/chat` (chat), `/playground` (TypeSafe/OpenAI decisions), and `/playground/embeddings` | disabled |
| `--slot-save-path DIR` | enable `/slots/{id}?action=save\|restore\|erase` session persistence into DIR | disabled |
| `--turn-checkpoints N` | retained turn checkpoints per slot for mid-history prompt reuse; see [turn-checkpoint-ring.md](turn-checkpoint-ring.md) | `0` |
| `--auto-save-evicted` | spill an involuntarily evicted session back to its bound slot file; requires `--slot-save-path` | off |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--kv-dtype bf16\|int8\|rk8v4\|rk4v4\|rk2v4-e8\|fq4g32` | KV-cache storage; the Hadamard-rotated modes trade key/value precision for capacity. Muse Glimmer accepts only `fq4g32` and `bf16` | `fq4g32` for Muse Glimmer, `bf16` otherwise |
| `--spec mtp\|dflash\|dspark` | speculative backend | off |
| `--draft-tokens N` | MTP `1..5`; DFlash `1..7` on 27B, `1..15` on 35B-A3B and Muse Glimmer; DSpark `1..7` | unset |
| `--lm-head-draft` | optimized proposal head | off |
| `--default-max-tokens N` | output limit when omitted by a request | `8192` |
| `--lora-dir DIR` | discover the adapter pool: each `NAME.lora.ninfer` is chat model `<model id>-NAME`, decision model `NAME` on OpenAI Decisions and TypeSafe, or embedding model `NAME` on `/v1/embeddings`. Startup fails on an adapter converted for another model, naming both models | unset |
| `--lora-slots N` | device-resident adapter slabs; the rest swap in on admission | `2` |
| `--systemone-default NAME` | decision adapter the System One default model `jev-latest` answers with | the only decision adapter |
| `--systemone-truncate-states` | read only the first 65,536 state tokens on TypeSafe requests; same as `KEV_TRUNCATE_STATES=1` | reject longer states |
| `--vision off\|on\|dynamic` | disable media, keep Vision resident, or borrow KV capacity for Vision | dynamic; on when the lease does not fit the KV pool; off for Qwen DFlash, Qwen3.6-35B-A3B or artifacts without Vision weights |
| `--vision-max-tokens N` | aggregate prepared Vision-token limit and startup Vision capacity; does not change the image profile or attention-pair budget | `8192` |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--prefix-checkpoint-policy stable-turn\|rolling-tool` | choose a stable first-assistant rewrite checkpoint or advance it after completed tool history | `rolling-tool` |
| `--continuation-cache off\|l1\|l1-l2\|l1-l2-l3` | retained VRAM only, plus host RAM, or plus persistent local storage | `l1-l2`, or `l1-l2-l3` when a directory is supplied |
| `--continuation-cache-policy adaptive` | byte/value-aware implemented cache policy | `adaptive` |
| `--continuation-cache-dir DIR` | L3 parent; entries use `DIR/NAMESPACE` | unset |
| `--continuation-cache-namespace NAME` | safe single-component L3 namespace | `local` |
| `--continuation-cache-l1-mib N` | retained-lane VRAM eviction budget | `768` |
| `--continuation-cache-l2-mib N` | host continuation-image budget | `16384` |
| `--continuation-cache-l3-mib N` | durable unique chunk plus manifest budget | `49152` |
| `--continuation-cache-l1-idle-seconds N` | retained-lane idle eviction threshold; `0` means no expiry | `600` |
| `--continuation-cache-l2-idle-seconds N` | independent host-image idle TTL; `0` means no expiry | `7200` |
| `--continuation-cache-l3-ttl-seconds N` | independent durable-manifest idle TTL; `0` means no expiry | `86400` |
| `--continuation-cache-persist-interval-seconds N` | timer persistence trigger; `0` disables only this trigger | `60` |
| `--continuation-cache-persist-min-tokens N` | frontier-growth trigger; `0` makes every publication due | `8192` |
| `--continuation-cache-filesystem-reserve-mib N` | minimum free space retained below the L3 root | `0` |
| `--prefix-checkpoint-history N` | IDs retained per mutable session alias, including current head | `4` |
| `--no-thinking` | disable thinking by default | thinking on |
| `--no-preserve-thinking` | drop closed-turn assistant reasoning from later prompts by default | reasoning preserved |
| `--no-repetition-guard` | let a generation that has locked into a repeating cycle run to its output limit | guard on |
| `--repetition-guard-window N` | how far back a repeat may reach, which also bounds the detectable period | `512` |
| `--repetition-guard-ngram N` | token n-gram whose recurrence proposes a period | `24` |
| `--repetition-guard-cycles N` | whole periods confirmed before the cycle counts as locked | `3` |
| `--repetition-guard-min-tokens N` | confirmed tokens required regardless of period | `64` |
| `--cors` | permissive browser CORS headers | off |
| `--temperature F` | process-level temperature override for both modes | unset |
| `--top-p F` | process-level top-p override for both modes | unset |
| `--top-k N` | process-level top-k override for both modes | unset |
| `--min-p F` | process-level min-p override for both modes | unset |
| `--presence-penalty F` | process-level presence-penalty override for both modes | unset |
| `--frequency-penalty F` | process-level frequency-penalty override for both modes | unset |
| `--thinking-<field> V` | the same override for thinking requests only, for each field above | unset |
| `--non-thinking-<field> V` | the same override for non-thinking requests only, for each field above | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--greedy` | force exact argmax for all requests | off |
| `--releasable-weights` | keep a page-locked host copy of the weights the target can release while [suspended](#suspended-engine); only Qwen4 has any (the routed experts, 17.19 GiB) | off |
| `--suspended-admission-timeout-ms N` | how long a request that arrives while the Engine is [suspended](#suspended-engine) waits for resume | `0` (fail at once) |

Engine selects sampling defaults from the loaded model and the request's resolved thinking mode.
Qwen3.8-27B uses `1.0/0.95/20/0/0` for
temperature/top-p/top-k/min-p/presence penalty in thinking mode and `0.7/0.80/20/0/1.5` in
non-thinking mode. Qwen4-35B-A3B uses the same two presets, and its efforts `none` and `minimal`
select the non-thinking one. Qwen3.6-35B-A3B differs only in its thinking presence penalty, which
is `1.5`.
Frequency penalty is `0` for all registered presets. Process flags override registered values,
request fields override process flags, and `--greedy` finally forces temperature `0`. An unprefixed
flag applies to both modes, so `--temperature 0.6` alone also replaces the non-thinking preset's
`0.7`; use `--thinking-temperature 0.6` to change one mode. A mode flag takes precedence over the
unprefixed flag in any argument order. The `server_start` record lists the process overrides for
each mode under `sampling_defaults.server_overrides.thinking` and `.non_thinking`.

Run `./build/apps/ninfer-serve --help` for the exact option contract.

## Continuation sessions and persistence

Use a stable, distinct `prompt_cache_key` for each of two or three OpenCode sessions, such as
`repo-a`, `repo-b`, and `repo-c`. The key selects a candidate session head; it is not trusted as
prompt identity. NInfer verifies the complete artifact/runtime compatibility domain and exact
tokens, positions, media ledger, and boundary before restore, so accidental key reuse is a safe
miss. Prompt boundaries — the system/developer/tool prefix, assistant openers, and client
[prompt cache breakpoints](#prompt-cache-breakpoints) — also receive content-addressed immutable
aliases and can be shared across independent requests with different suffixes.

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --max-context 262144 --kv-capacity 262144 --max-concurrency 1 \
  --kv-dtype rk4v4 --spec mtp --draft-tokens 3 --lm-head-draft \
  --continuation-cache l1-l2-l3 \
  --continuation-cache-dir "$HOME/.cache/ninfer/continuations" \
  --continuation-cache-namespace opencode \
  --continuation-cache-filesystem-reserve-mib 8192
```

The server user needs create/read/write ownership of the cache path; Linux directories and files
are secured to `0700`/`0600`. The configured directory also stores a local artifact SHA-256 sidecar
under `DIR/NAMESPACE/artifacts`: an unchanged Linux reopen reports `fingerprint-cache` and avoids
rescanning unchanged base and adapter files on restart, while any path, identity, metadata, permission, format, or I/O mismatch
falls back to the byte-reporting `fingerprint` scan. The sidecar trusts the same local OS user and is
disabled on platforms that cannot provide the complete file identity; it is an optimization, not
artifact authority. Reuse the same writable path, namespace, exact artifact, KV/backend
profile, and session key after restart. L3 publication is asynchronous and coalesced, due after 60
seconds or 8,192 new tokens by default. Interval `0` disables only the timer trigger; token growth
and orderly shutdown still persist the latest publication. Stored Responses and `previous_response_id` are separate
process-local state and still disappear on restart. Do not point multiple server processes at one
namespace; cross-process cache-root coordination is not implemented.

The published Qwen3.8 artifact SHA-256
`b450e1bdea29f8ce5f82fd9995e716d0cbb620dc9ba31ed9fcabca4b7999a75d` is compatible only with cache
entries made from those exact artifact bytes. The on-disk cache manifest remains a development
format; version mismatches are ignored as misses and may require rotating the namespace.

Size L2 to hold the session heads that should switch without disk reads and L3 for durable heads,
history, and stable prefixes. L1 uses the active GPU KV pool, so increasing it can reduce useful
request headroom. The default 768 MiB/16 GiB/48 GiB profile is a starting point, not a guarantee.
Set a nonzero filesystem reserve in production. See the
[cache guide](continuation-cache.md) for tier TTL and persistence semantics, limitations, and
the complete metric list.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or MTP blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

```bash
./build/apps/ninfer-serve models/qwen3_8_27b.ninfer \
  --request-log-jsonl profiles/bench/run/server.requests.jsonl
```

Every line is one `ninfer_serve_request_log` schema-30 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Generation request records retain that numeric `request_id` for metrics and
also carry `x_request_id`, matching the client-visible HTTP response header for log correlation.
On `request_start`, `request_done` and `request_error`, `request.logprobs` is the requested number
of alternatives (zero for chosen-token scores alone), or `null` when scoring was off.

| Event | Contents |
|---|---|
| `server_start` | target/weights identity and artifact, resolved Engine, registered thinking/non-thinking sampler defaults plus process overrides, thinking-history defaults, weights/sequence/workspace/request-transient arenas, KV sizing ledger, CUDA Graph observed/allowance bytes, CUDA/GPU environment, the adapter pool (`adapters`, as in [telemetry](#telemetry-and-events) without residency), the System One surface (`systemone`), and redacted argv |
| `request_start` | protocol, resolved sampler and seed, thinking modes, Responses semantic-change flag, output budget, stream/message/tool shape |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call counts, unrounded phase seconds, complete speculative-decoding counters, and a structured `continuation_cache` diagnostic |
| `request_error` | the resolved request configuration and `error` (`message`, `status`, `reason`) |
| `decision_start` | a submitted decision: `protocol` (`systemone` or `openai_decisions`), `model`, the answering `adapter`, reuse flag, question/option/image counts, visual/state/branch/longest-branch tokens, and state truncation |
| `decision_done` | output tokens, reused and computed state tokens with their `state_source`, branch passes, long-branch chunks, slot, unrounded `prepare`/`queue`/`restore`/`state`/`vision`/`branch`/`execution`/`total` seconds, and state/branch prefill rates |
| `decision_error` | the submitted decision and `error` (`message`, `status`, `reason`); a 500 logs the internal error the client does not see |
| `embedding_start` | a submitted embedding: `protocol` (`openai_embeddings`), `model` and `adapter` (the pool name), `dimensions`, item/image/encoded-image counts, visual/state/item/longest-item tokens and `input_tokens` |
| `embedding_done` | `dimensions`, item passes, long-item chunks, slot, unrounded `prepare`/`queue`/`state`/`vision`/`item`/`execution`/`total` seconds, and state/item prefill rates |
| `embedding_error` | the submitted embedding and `error` (`message`, `status`, `reason`); a 500 logs the internal error the client does not see |
| `engine_state` | a [suspended engine](#suspended-engine) transition |
| `owner` | the status object an [owner](#suspended-engine) passed to `set_owner_status` |
| `throughput` | interval token deltas and rates with the decision and embedding shares of computed prefill (`tokens.decision_prefill`, `tokens.embedding_prefill`), board energy, scheduler occupancy, decode-round batch statistics, cumulative/delta LoRA bank `stages` and `slot_waits` (`adapters`), and cumulative/delta continuation tier and latency summaries |

Decision `timings_seconds.vision` is the Vision time of state images plus question images. It is
not an additional phase to add to total execution time: state-image encoding is part of `state`, and
question-image encoding is part of `branch`. It is zero for text-only requests without question
images, and a reused state adds no state-image Vision time. State throughput includes Vision time
when a state image is encoded. Image counts and visual tokens describe the prepared input,
not necessarily newly computed work. The log never stores image bytes or base64 data URLs.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `queue`, `restore`, `publish`,
`prefill`, `decode`, and `total` as full-precision JSON numbers. When Muse Glimmer encodes media,
`result.encoded_vision_tokens` counts the rows it computed and `timings_seconds.vision_upload`
reports the encoder weight transfer separately from `vision` (zero for resident or still-valid
weights). `publish` is only the completion
path's hand-off of the retained lane to the publication worker; the export itself runs there and is
reported through the throughput record's `continuation_cache.latency_microseconds` `export_*`
fields and the `continuation_export_*` metrics. Its `speculative` object contains
`backend`, `draft_window`, `rounds`, `drafted_tokens`, `accepted_tokens`, `fallback_steps`, and
`accepted_per_position`. Rates can be derived downstream from raw token counts and seconds instead
of rounded stderr strings.

Every done and error record of a generation, decision or embedding carries the time its admission
waited for a [suspended engine](#suspended-engine) in `timings_seconds`, next to `queue`:

- `suspended_wait_pass`: seconds the Engine was `suspended` during the wait;
- `suspended_wait_resume`: seconds it was `resuming`;
- `suspended_wait`: their sum.

The top-level `cold` is `true` when `suspended_wait` is above zero. `queue` stays the FIFO wait
after admission. On a generation, `ttft` and `total` include the suspended wait. On decisions and
embeddings, `total` includes it. The console line adds `suspended_wait=Nms(pass=N resume=N)`
before `queue=` when the request waited.

An error record's `error.status` is the HTTP status, or `null` when the request ended without one,
such as a client disconnect. `error.reason` is `"suspended_timeout"` when the request gave up
waiting for resume, and `null` otherwise. A request that fails while waiting for resume has no
start record, so its error record holds only the request facts known before submission.

`request_done.result.finish_reason` is always the engine's reason. The result also carries
`tool_call_count` and three [tool-call](#tool-calls) quality counters:

- `tool_calls_incomplete`: calls the output ended inside;
- `tool_calls_invalid_arguments`: closed calls whose arguments are not a JSON object;
- `tool_call_discarded_bytes`: non-whitespace bytes of non-call output after the first call,
  which were dropped.

The human completion line prints `finish=tool_calls` only when every call closed. Otherwise it prints
the engine's reason. It adds `tool_calls=`, and prints the three counters when they are nonzero.

`request_done.continuation_cache` reports stable `source` (`none`, `l1`, `l2`, `l3`), `alias_kind`
(`none`, `routed_session`, `stable_prefix`), and `final_miss_reason` names, plus lookup/preflight/restore
microseconds, restored tokens/bytes, destructive rollback, and completion-publication state. It never
contains the raw session key or internal stable alias. The corresponding human completion line uses
`cache_source=`, `cache_alias=`, `cache_miss=`, `cache_lookup=...ms`,
`cache_preflight=...ms`, `cache_restore=...ms`, restored tokens/bytes, rollback, and queued
publication state. L1 identifies resident GPU reuse, not a host restore. L2/L3 identify where the
selected image bytes were actually obtained. L3 persistence latency is asynchronous aggregate data
and is present only in throughput and Prometheus metrics, never in request completion latency.

The JSONL file contains no generated response text and never records an API-key value; `argv`
replaces that value with `<redacted>`. The existing stderr summaries remain available for operators
but are rounded and are not the aggregation source. Console lines use local
`[YYYY-MM-DD HH:MM:SS.mmm] [level]` timestamps. Structured request events cover successfully
prepared OpenAI Responses, OpenAI Chat, and Anthropic generation requests and errors during their
generation, and decisions from either surface and embeddings once submitted; schema rejection
and token-count-only calls are not measurement requests and do not receive request IDs. A decision
record's `x_request_id` is its `x-typesafe-request-id` for `systemone`, or `x-request-id` for
`openai_decisions`; `protocol` also accompanies terminal decision records.
`server_start.adapters.pool` gives each
adapter's `kind` and served `model_id`, and `server_start.systemone.binding` the decision adapter
`jev-latest` resolves to, so a replayed log reads both systems without a live server.

By default the server also reports aggregate activity every five seconds. `prefill` counts prompt
suffix tokens actually computed during the interval, excluding prefix-cache hits; the record's
`tokens.decision_prefill` is the part of it decisions evaluated, state chunks and branch passes
alike, `tokens.embedding_prefill` the part embeddings evaluated, and the remainder is chat prefill. `decode` counts tokens finally committed by decode
rounds, excluding the first token produced by prefill. For MTP and DFlash this is the accepted
committed output, not draft or rejected tokens. `avg_decode_batch` is decode row-rounds divided by
decode rounds during the same interval. The `running`, `prefilling`, `decode_ready`, and `waiting`
fields are the Engine scheduler snapshot at the end of the interval. Fully idle zero intervals are
omitted. The JSONL `throughput` event keeps the raw token and round deltas as well as derived
rates; downstream measurement should prefer those raw values.

The throughput `continuation_cache` object reports cumulative values and interval deltas for tier
restore counts/tokens/bytes, routed-session/stable-prefix selections, terminal miss reasons,
lookup/preflight/restore operation timing, L2 admission, L3 persistence, and publication outcomes;
`occupancy` reports current L1/L2/L3 entries/bytes plus cumulative L1 evictions/demotions. Counter
deltas tolerate a server/counter restart: when a current value is below the prior snapshot, the
current value starts the new interval instead of underflowing.

### Energy

The throughput `energy` object reports the interval's board energy, or `null` where the GPU exposes
no cumulative energy counter. Many GeForce boards do not implement one; `null` means the server
could not measure energy, which is not the same as measuring none, so it is never reported as zero.

`board_joules` is measured by the board itself and is exact. `prefill_joules` and `decode_joules`
are estimates: the executor brackets every execution unit with two instantaneous board-power reads
and integrates trapezoidally, because the cumulative counter costs milliseconds to read and advances
in roughly 100 ms steps, which is coarser than a decode round. `idle_joules` prices the part of the
interval that no execution unit claimed at `idle_watts`, itself measured over intervals during which
nothing ran and nothing was queued. `residual_joules` and `residual_fraction` are what those three
together fail to explain. The residual is published rather than distributed into a phase, so a
consumer can see the estimator's error instead of inheriting it silently.

`joules_per_token` carries four derived figures. `served` divides all board energy by all tokens,
including the idle draw between requests, and is what the work costs; it degrades on a mostly idle
server even when nothing about the engine changed. `active` removes the idle baseline and tracks the
schedule rather than the duty cycle. `prefill` divides prefill energy by computed prefill tokens, so
prefix-cache hits do not flatter the kernels. `decode` divides decode energy by committed decode
tokens, which under MTP counts accepted tokens only — that is where speculation shows up as a net
energy win or loss. Any of the four is `null` when its denominator is zero.

A watt-second is a joule, so tokens per watt-second and tokens per joule are the same quantity.
Energy is reported per token rather than as a rate because energy composes additively across phases
and a rate does not: joules-per-token figures can be combined against their own token counts,
whereas averaging tokens-per-joule arithmetically is wrong.

The record carries only joules per token. The per-million-token restatement the dashboard and CLI
also display is an exact rescale by `1e6/3600` into watt-hours, and is derived at display rather
than stored: it is the denominator inference is priced in, so multiplying it by a local electricity
rate gives a figure comparable to a published $/1M-token price, but it is the same measurement and
carrying both in the schema would be redundancy that can drift.

`GET /metrics` exports energy as counters only — `ninfer:board_energy_joules_total`,
`ninfer:prefill_energy_joules_total`, `ninfer:decode_energy_joules_total`,
`ninfer:energy_accounted_seconds_total`, `ninfer:energy_samples_total`, and the
`ninfer:board_idle_watts` gauge. The token denominators are already exported, so a scraper divides
two rates over a window it chose; the series are omitted entirely on a board with no counter.
`ninfer:board_energy_joules_total` counts energy since this server started, not since driver load,
and a driver-reload counter reset drops one difference rather than corrupting the total. `GET
/telemetry` additionally reports the raw board counter as `gpu.energy_joules_total`.

To verify interpretation, capture `/metrics`, send a cold request and a repeated routed request,
then compare the completion records and counters. Retained reuse reports L1; evicting that lane and
repeating reports L2; after persistence succeeds and the server restarts with the same compatibility
domain, the first restore reports L3. A mismatching prompt with the same routing key should report a
safe terminal reason such as `preflight_rejected`, without logging the key itself.

## Execution behavior

The server owns one resident Engine with a startup-fixed capacity of `1..8` active generation
requests. At each decode boundary, every decode-ready request is compacted into one batch and
processed by one model traversal and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded`. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does not occur in time.
There is no admission ETA or unbounded overflow queue.

### Suspended engine

`ninfer-serve` never suspends its Engine. A server started in-process with
[`ninfer.serve`](python.md#server) shares its Engine with a Python owner, such as a trainer, that
may suspend it to use the GPU and resume it when requests arrive. No HTTP route suspends or
resumes.

While the Engine is suspended or resuming, a generation, decision or embedding request waits for
resume in arrival order, up to `--suspended-admission-timeout-ms`. The owner sees these waiting
requests as demand. The wait counts toward `max_concurrency + max_pending_requests`, so a full
capacity still returns 429, and it does not consume the `--pending-timeout-ms` budget. When the
wait expires, or when the owner stops the server, the request fails with HTTP 503
`service_unavailable` and `Retry-After: 1` in its protocol's error shape. With the default `0`, it
fails at once. Slot save, restore and erase fail at once with 503.

An adapter reload does not wait for resume and does not count as demand. On a suspended Engine it
applies at once: the new fingerprint is live, and the adapter's slot is emptied so that the first
request after resume stages the new file. Requests already waiting on that adapter run the new
version. A reload that arrives during a suspend or resume waits for that transition to finish. An
owner that trains while suspended can therefore publish each version before it resumes.

A waiting request pays for the rest of the owner's current pass and then for resume. Resume
rebuilds the Program. On Muse Glimmer and Qwen4 it reuses the pinned host buffers the Engine kept
while suspended, and it captures no CUDA Graph. It sets aside, as far as the device allows, the
memory each graph took at startup plus an eighth. A graph is captured by the first decode round
that needs it, which delays every request in that round once, or while the Engine has no work.
If a capture fails and the CUDA context still works, its rounds run eagerly with the same output;
a fault that breaks the context fails the Engine. On an RTX 4090, Muse Glimmer
1.5 30B with DFlash-2 (`--draft-tokens 15`), dynamic Vision and eight lanes suspends in a median
0.13 s and resumes in 0.018 s. Its first 16-token request after resume took 0.34 s, against
0.30 s once every graph was captured. During two live SFT runs, requests waited a median 1.78 s
and 2.13 s, nearly all of it for the pass to end; resume took 0.02 s. On Qwen4-35B-A3B, resume
took 0.02 s in the suspend test, and 1.4 to 1.7 s after `suspend(release_weights=True)`, which
uploads the routed experts again.

Monitoring routes keep answering and report the state, `serving`, `suspended` or `resuming`:

| Route | While suspended |
|---|---|
| `GET /health` | `"status": "ok"` and `"state"` |
| `GET /telemetry` | an `engine` object: `state`, `state_since_unix_ms` (when the state was entered), `in_flight`, `pending` (waiting requests), `seconds_since_last_finish` (`null` until a request has finished) and `resumes`; scheduler and cache readings are the values at suspend with no running requests |
| `GET /metrics` | gauges `ninfer:engine_suspended`, `ninfer:engine_resuming`, `ninfer:engine_admission_waiters` and the counter `ninfer:engine_resumes_total` |
| `GET /slots` | one idle, empty entry per lane |
| `GET /experts` | `"state"`, with the routing counts captured at suspend |
| `GET /v1/models` | unchanged |

Runtime counters, such as tokens and request totals in `/metrics`, restart at each resume. The
periodic throughput log skips the interval that spans a resume and does not sample idle power
while the Engine is suspended.

Each state change writes one `engine_state` record to `/events` and the request log:

| Field | Meaning |
|---|---|
| `state`, `previous` | the state entered and the state left: `serving`, `suspended` or `resuming` |
| `timestamp_unix_ms` | when `state` was entered; `suspended` is entered when admission closes |
| `previous_seconds` | time spent in `previous` |
| `transition_seconds` | entering `suspended`: the drain of running requests and the release of execution resources; entering `serving`: the resume rebuild; otherwise `0` |
| `release_weights` | whether the releasable weights are released; `false` outside `suspended` |
| `waiters` | requests waiting for admission at the transition |
| `resumes` | successful resumes so far |

A failed resume goes from `resuming` back to `suspended`. A request that times out waiting returns
503 and logs its protocol's error record with `error.reason` set to `"suspended_timeout"`.

The owner can publish its own status with
[`Engine.set_owner_status`](python.md#server). NInfer does not interpret it. Each call writes an
`owner` record whose `status` is the object as given. `/telemetry` then carries `owner`, the
latest object with `updated_unix_ms` added (this field replaces an owner field of the same name).
`owner` is absent until the first call.

### Repetition guard

A generation that locks into a repeating token cycle otherwise runs to its output-token limit. The
guard watches each request's committed tokens: a recurring n-gram proposes a period, the period is
then confirmed token by token against history, and the request is terminated once the confirmed run
covers `--repetition-guard-cycles` whole periods and at least `--repetition-guard-min-tokens`
tokens. Speculative drafts that were proposed and rejected are never observed, and no logits are
read, so a generation that does not lock into a cycle is unchanged by the guard being enabled.

Termination is reported as a server-side truncation in each protocol's own vocabulary, because none
of the three defines a repetition reason: Chat Completions returns `finish_reason: "length"`,
Responses returns `status: "incomplete"` with `incomplete_details.reason: "max_output_tokens"`, and
Anthropic Messages returns `stop_reason: "max_tokens"`. The exact cause appears only in the
structured request log, as `finish_reason: "repetition_cycle"`.

Disable it with `--no-repetition-guard` when comparing against a reference implementation, since a
terminated cycle is a behavioral difference from an engine that has no guard.

### Generated text

The model generates byte-level tokens, so the bytes it writes need not be well-formed UTF-8: a
multi-byte character can be interrupted or cut short, and a token can carry a byte UTF-8 never uses.
Published text is always well-formed UTF-8. Each maximal subpart of an ill-formed sequence becomes
one U+FFFD replacement character, the substitution the Unicode Standard recommends and Python's
`errors="replace"` applies, and so does a character cut short when generation ends. The bytes alone
decide the text, not how tokens or decode rounds split them, so streamed deltas and a
non-streaming response agree; token IDs and usage counts are the tokens generated.

### Abandoned rounds

A decode round resolves each lane into a licensed prefix: how many of the tokens it produced are
committed, and whether the request ends there. Only a cancelled lane may commit nothing; every
other lane commits at least one token, and only a terminating lane may commit fewer than all of
them. A round whose rows disagree with the state that produced them is abandoned rather than
folded: the requests it was serving fail with an internal error, their lanes are aborted, and the
server keeps accepting work, including the retry a client is about to send.

The counter `decode_rounds_abandoned` in `/metrics` and in the telemetry stream reports how often
this happened. It is zero on a healthy server. Any sustained rate is a generation-state bug, and
the offending round writes the lane, the committed and produced counts, and the sequence frontiers
to the request log. Faults that outlive the round, such as a lost device context, still retire the
engine, after which every request is rejected with `503 service_unavailable` until it is
restarted.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Media requests additionally share one preparation permit, so a waiting
media request retains the same cancellation and timeout deadline. Model output is bounded by the
same finite request count and each request's effective output-token limit; output callbacks and
network serialization run outside the GPU executor and do not delay formation of the next batch.

`--max-context` and the resolved `--kv-capacity` are independent limits. The former is each
sequence's logical ceiling; the latter sizes the shared Main Text KV pool used by all active
requests and retained prefixes. Both are represented with 64-token pages internally, while a
sequence can never cross the exact `--max-context` frontier. `--kv-capacity N` requests an explicit
capacity; `--kv-capacity auto` chooses the largest legal capacity that fits the memory remaining
after weights are loaded while keeping the target's sizing headroom free (1 GiB, or 176 MiB on
Qwen4-35B-A3B). When omitted it follows
`--max-context`, preserving one full-length request's capacity. The shared pool is fixed at startup
and is not divided evenly among request lanes.

Automatic sizing evaluates the complete target runtime layout for the chosen concurrency, KV
dtype, speculative backend, draft window, Vision setting, workspace, and CUDA Graph allowance. It
uses a direct page-capacity calculation rather than allocation probing. Startup reports the policy,
resolved capacity, runtime reservation, free memory after weights, automatic headroom, planned
slack, actual free memory after complete startup, and observed Graph memory. An explicit capacity
is never silently reduced, and neither policy permits request-time pool growth.

Admission reserves the full prompt-plus-effective-output page entitlement, so an admitted request
can finish within its declared bound. A later request waits in FIFO order when the remaining shared
pages cannot satisfy its complete entitlement; the Engine never admits it and later truncates an
older request to recover capacity. Startup rejects a KV pool smaller than one sequence, too small to
provide one page per configured lane, or larger than all configured lanes could use.

Compatible resident prefixes are reused for both text and multimodal histories unless the server is
started with `--no-prefix-reuse`. A multimodal hit requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans; changing an earlier image or video
therefore resets the prefix instead of reusing placeholder-token KV. Media wholly inside a matched
prefix skips Vision execution, while new suffix media is encoded normally. The completion log
reports the reused token count as `cache=`.

The shared family runtime distinguishes `full_reset`, `append_frontier`,
`restore_turn_checkpoint`, and `restore_user_turn_anchor`. A turn checkpoint includes the recurrent
and selected speculative-backend continuation state required to recompute a rewritten suffix;
matching KV tokens alone never authorize a partial hit. The default `rolling-tool` policy replaces
that checkpoint at the latest generation opener after completed tool-call results, so serial tool
loops recompute only their newest suffix. `stable-turn` retains the first assistant opener after the
last real user query, preserving the earlier rewrite anchor used when closed-turn thinking is
removed. Both policies remain subject to exact prepared-prefix identity. The JSONL completion record
exposes the selected path as `prefix_reuse_path` and server-start records expose
`prefix_checkpoint_policy`.

A lane holds a second, independent anchor at the opener of the last real user query, restored as
`restore_user_turn_anchor`. Both checkpoint policies place their anchor after that message's
content, so a client that rewrites the tail of an earlier user message - for example one that moves
a synthetic reminder block onto whichever user message is currently last - invalidates every deeper
anchor and would otherwise recompute the whole history. The user-turn anchor sits upstream of that
edit and is stationary for the duration of a turn, so it is captured once when a new user query
arrives and retained across the tool loop that follows. It is held in host memory rather than a
device slot because it is read at most once per turn, and it is lane-local: continuation images
carry no user-turn anchor, and a restored image starts without one.
Changing reasoning effort changes the rendered prompt and therefore does not reuse a prefix whose
effort instruction differs.

A request's output limit is a limit, not a reservation. Admission holds KV pages for the prompt plus
a fixed decode window; pages beyond it are acquired per round as they are generated. A large
`max_tokens` therefore costs nothing when a turn is short, and it no longer crowds concurrent
sessions out of the shared KV pool. When several long generations compete for the last pages, the
Engine first reclaims a retained session and then, if that is not enough, ends the request at its
current length with `length`/ `max_tokens` — its session is still retained and published, so the
next turn of that conversation still restores. A single request is never shortened this way.

Speculative decoding is an engine option and does not change protocol output shapes, stop behavior,
or usage accounting. If a stop truncates a multi-token MTP or DFlash round, the Engine commits the
exact accepted target prefix so a following compatible turn can still reuse it. Output-limit and
context-capacity finishes map to `length`/ `max_tokens`; ordinary model or string stops map to
`stop`/ `end_turn`.

Function tools are rendered into the model prompt, and generated calls are parsed and streamed as
[Tool calls](#tool-calls) describes.

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
