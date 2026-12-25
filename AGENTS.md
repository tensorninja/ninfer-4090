# AGENTS.md

These rules apply to the whole repository.

## Governing objective

Complete the user's explicit deliverable within the applicable product contract. For the declared
product target and requested outcome, choose the technically strongest coherent solution. Optimize
for architectural integrity, clear ownership, functional and numerical correctness, and maximum
relevant performance. Never optimize a solution for a small diff, few changed files, low
implementation effort, short-term simplicity, backward compatibility, or preservation of a
superseded internal path. Make every affected implementation, test, tool, and active authority
consistent with the selected design.

Correctness, performance, tests, profiling, documentation, provenance, cleanup, and tooling are
means to the requested outcome, not independent objectives. Do not let supporting work replace,
delay, or materially enlarge the requested deliverable.

## Responding to user corrections

When the user points out an error in the agent's execution or reasoning, never reply with the
formulaic opening “你说得对，……” ("you're right, ..."). This phrase and cosmetic variants of it
are strictly prohibited in correction responses because they sound reflexive and insincere. Do not
replace it with another generic agreement such as “确实如此”, “完全正确”, or “好问题”. Instead,
state the specific mistake directly, explain its concrete effect when relevant, and say what has
been or will be changed. Keep the response proportionate; do not add performative apology or praise.

When choosing between possible work, use this order:

1. respect applicable product and external-contract constraints;
2. satisfy the user's explicit deliverable and acceptance criteria;
3. preserve functional and numerical correctness of supported behavior;
4. choose the strongest architecture and clearest ownership for the declared product model;
5. maximize performance at the scope relevant to the task;
6. gather only the evidence and provenance needed to support the result.

The product and architecture described here are the current contract for ordinary work. A task may
explicitly change that contract; when it does, update the affected implementation, tests, and active
authorities consistently rather than treating the current description as an immutable prohibition.

## Scope control

Before substantial work, determine the requested output, the behavior or decision it must support,
and the conditions under which it is complete. This is an execution discipline, not a requirement
to create a separate planning artifact.

Work is in scope only when it:

- directly contributes to the requested deliverable;
- is necessary to preserve an applicable product, semantic, or external contract;
- resolves uncertainty that could materially change the result; or
- checks a realistic regression introduced by the change.

An architectural redesign, cross-cutting refactor, or replacement of an existing path is in scope
when it is necessary to deliver the strongest solution for the requested outcome. Do not use scope
control as a reason to ship an inferior patch. Do not expand into unrelated audits, cleanup,
hardening, compatibility work, benchmark campaigns, or documentation projects. General engineering
preferences, possible future scenarios, and concerns outside the declared product model do not
create requirements by themselves.

Handle incidental findings proportionally:

- address them when they block the requested outcome or make it materially incorrect;
- include them when they are inseparable from a coherent implementation;
- otherwise leave them unchanged and mention them only when they are useful to the user.

For analysis, review, or design work, the requested explanation or design artifact is the
deliverable; experiments and code inspection serve only to resolve material questions. For
implementation work, implement the selected design completely across its affected boundaries,
remove the superseded project-owned path, and validate its supported observable behavior. For
diagnosis, establish the cause and supporting evidence without turning the task into an unrequested
fix or redesign.

## Evidence, provenance, and completion

Select evidence from the claim or decision it supports. The availability of a tool, test suite,
artifact, or profiler does not make its use necessary. Prefer representative evidence over
exhaustive evidence, and do not repeat an experiment unless the previous result is invalid or
inconclusive, or the new result could change a live decision.

Verification must match the semantic contract: use exact comparison for exact formats and
transformations, and numerical or behavioral criteria for floating-point and probabilistic work.
Do not substitute final-output plausibility for verification of an operator or state transition.

Record only the provenance needed to interpret a material result. By default, this is the relevant
target, hardware/toolchain, workload or command, and summarized outcome. Fixed hashes, clean
worktrees, full command transcripts, raw profiler inventories, byte-identical regeneration, and
exact probabilistic outputs are not validity requirements unless a concrete contract or the user
requires them.

Stop when:

- the requested deliverable exists;
- applicable contracts are satisfied;
- material claims have sufficient evidence;
- relevant checks pass, or their limitations are stated clearly; and
- no known in-scope issue prevents the result from being used.

Do not continue merely to eliminate all uncertainty, collect more metrics, complete a process loop,
improve descriptive provenance, investigate unrelated observations, or make working notes
exhaustive. The final result should lead with the deliverable, key decisions, relevant verification,
and material limitations. Raw logs, experiment diaries, exhaustive command histories, hashes, and
intermediate artifacts are excluded unless requested or themselves the deliverable.

## Current product contract

NInfer is a from-scratch C++/CUDA inference engine for maximum single-GPU inference performance on
a small set of explicitly registered checkpoint artifacts from four model families. The Qwen3.8
family registers `qwen3.8-27b/groupwise-int`, `qwen3.8-27b/nvfp4`, and
`qwen3.6-35b-a3b/groupwise-int`; the Inkling2 family registers `inkling-2-mini/native`; the Qwen4
family registers `qwen4-35b-a3b/groupwise-int`; the Muse Glimmer family registers
`muse-glimmer-1.5-30b/int4`. This fork
is compiled for `sm_89` and tuned and measured on NVIDIA GeForce RTX 4090; `CMakeLists.txt`
rejects any other `CMAKE_CUDA_ARCHITECTURES`. The Qwen `nvfp4` identity remains registered and its
artifact contracts remain authoritative, but its NVFP4 A4 execution requires Blackwell FP4 tensor
cores and throws on this target (`src/ops/nvfp4_sm86_stubs.cpp`); treat it as a contract to keep
coherent, not an executable route to measure here. The executable Qwen3.8 identities run Text,
image/video Vision, MTP, prefix reuse, tiered continuation reuse, CLI, OpenAI/Anthropic serving,
and measurement through the same public `.ninfer` Engine route. Both also support text-only
DFlash. The 35B-A3B target uses its six-layer companion. The 27B target offers the z-lab DFlash 2
drafter as an opt-in, carried only by an artifact converted with `--dflash`, and MTP with three
draft tokens remains its recommended speculative mode.

The Inkling 2 Mini target runs Text, image Vision (no video), DSpark speculative
decoding (`--spec dspark`, `K` in 1..7, 3 recommended), prefix reuse, tiered L1/L2/L3 continuation
reuse, CLI, OpenAI/Anthropic serving with Inkling's own tool-call and reasoning formats, and
measurement through the same public Engine route. It executes the checkpoint's native expert
numerics on `sm_89` INT8 and FP16 tensor-core MMA: W4A4 NVFP4 experts in layers 0-19 and W8A8
MXFP8 experts in layers 20-23, with the A4 activation recipe pinned to vLLM PR 69028 at
`fc144315`. Its global-visit KV is qualified and measured with BF16 and `rk4v4`. Its context limit
is 262,144 positions, set by the relative-attention Op's visible-key envelope, although the
checkpoint advertises 1,048,576. Inkling LoRA uses the pinned vLLM attention sites `wq_du`, `wr_du`,
`gate_attn`, `attn_sink_proj`, `wk_dv`, `wv_dv` and `wo_ud`, plus routed per-expert `w13` and `w2`.
On NVFP4 and MXFP8 experts, `w13` reads the BF16 input before quantization and adds its delta to
FP32 gate/up before softcapped SwiGLU. `w2` reads BF16 SiTU·γ before re-quantization and adds its
delta to the FP32 down output.
The current decision adapters are `inkling-2-mini-decision-2`, `qwen3.8-27b-decision-2`,
`qwen4-35b-a3b-decision-1` and `muse-glimmer-1.5-30b-decision-1`.
MTP and DFlash remain out of scope for Inkling.

The Qwen4-35B-A3B target runs Text, image/video Vision (`on`, `dynamic` or Auto), MTP from its own
draft layer (`--spec mtp`, `K` in 1..3, 2 recommended, full output head only), prefix reuse, tiered
L1/L2/L3 continuation reuse, CLI, OpenAI/Anthropic serving, and measurement through the same public
Engine route. Serving parses its tool calls by token id (`<tool_call>`/`</tool_call>`) and maps
reasoning effort onto its own presets: `none`/`minimal` to non-thinking, `low` to low,
`medium`/`high`/omitted to high, `xhigh` to xhigh, and rejects `max` and numeric efforts. The model
has 40 layers in ten groups of three GDN layers and one QSA layer (sparse grouped-query attention
over at most 2,048 indexer-selected positions), 256 routed experts with top-8, a 4-stream
hyper-connection residual, and an n-gram PLE table that the artifact places in mapped pinned host
memory. Its context is 262,144 positions; eight lanes at that context start on `rk4v4`. Its Text Program is
qualified on BF16, INT8, `rk8v4` and `rk4v4` KV against FP32 math on the decoded artifact; the
Engine refuses `rk2v4-e8` at startup because it fails that gate. All projections run BF16
activations; no A8 route is admitted. It serves generative, decision and embedding LoRA adapters.
Its LoRA sites are the QSA query and output gate (one shared A, `q_proj` de-interleaved), key,
value and output; GDN `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`; and
the shared expert's gate, up and down projections. The indexer and PLE projections, routed
experts, router, shared-expert gate, hyper-connection maps, `embed_tokens`, `lm_head`, the MTP
layer and Vision carry no site. The MTP draft layer runs base weights, and verify runs the
corrected main layers. The trained adapters are the generative `qwen4-35b-a3b-caveman-1`, the
decision adapter `qwen4-35b-a3b-decision-1` and the embedding adapter `qwen4-35b-a3b-embedding-1`.
DFlash is outside the Qwen4 product.

The Muse Glimmer 1.5 30B target runs Meta's INT4 QAT checkpoint as trained: 52 dense layers (39
sliding-window RoPE layers and 13 global NoPE layers), `fractional_q4` group-256 weights with an
FP16 scale and fractional offset, BF16(1+w) centered norms, and per-token symmetric INT8
activations at every projection input in every phase. That activation codec is the model's
semantics, not the group-64 `AllowA8` profile, and no `LinearPolicy` selects it. It runs Text,
image/video Vision (`on`, `dynamic` or Auto, with or without the assistant), DFlash-2 with its INT4
assistant (`--spec dflash`, `K` in 1..15, full output head; 15 recommended at one to four lanes and
7 at eight), prefix reuse, tiered L1/L2/L3 continuation reuse, CLI, OpenAI/Anthropic serving with
its recipient-framed tool calls and reasoning efforts `low` to `xhigh` (thinking cannot be turned
off), the Python module, and measurement through the same public Engine route. Its global KV is
`fq4g32` (the checkpoint's trained fractional Q4 group-32 codec) by default, or BF16; the Engine
rejects every other KV mode. Its context is 262,144 positions by default, and `--max-context`
addresses up to 1,048,576 for one session. Its Text Program is qualified on both KV storages
against the trained-profile FP32 oracle on the decoded artifact. It serves generative, decision and
embedding LoRA adapters on eight sites in every layer: `self_attn.q_proj`, `k_proj`, `v_proj`,
the attention output gate `self_attn.gate_proj` and `o_proj`, and `mlp.gate_proj`, `up_proj` and
`down_proj`. Each site reads the BF16 projection input before the per-token INT8 codec and adds
its delta before the output's BF16 rounding; the FFN gate and up deltas add to FP32 gate and up
before SwiGLU. `embed_tokens`, `lm_head`, the norms, the assistant and Vision carry no site.
DFlash-2 runs with adapters: the assistant drafts on base weights from the corrected target taps,
and verify applies each row's adapter. The trained adapters are the test adapter `caveman-1`, the
decision adapter `muse-glimmer-1.5-30b-decision-1` and the embedding adapter
`muse-glimmer-1.5-30b-embedding-1`. An in-process trainer can train on the served weights between
requests (`weight_table()` and suspend/resume, below). The training-time server runs DFlash-2 with
`K` 15, dynamic Vision and `fq4g32`. Muse has no releasable weights. MTP and DSpark are outside its
product.

`Engine::weight_table()` lends in-process callers read-only views of the frozen weights on Qwen4
and Muse Glimmer. Other packages return an empty span. Qwen4 lists its device and mapped-host
weights, including the PLE table, and with Vision and MTP off the planes match the training-base
export. Muse lists every device and mapped-host object in its stored layout: the
`affine-n8-k128-v1` projections and output head of the text and the assistant, BF16 tensors
such as the norms, and the mapped-host `affine-row-v1` token table. Vision objects are listed
only with `--vision on`, because dynamic Vision pins them in host RAM. With
`EngineOptions::releasable_weights`, Qwen4 also keeps an immutable page-locked host copy of its
routed experts (17.19 GiB) and lists it as each expert object's `host_copy`.

The opt-in `ninfer` Python module (`NINFER_BUILD_PYTHON`) runs the public Engine inside a Python
process such as a LoRA trainer. It takes the serving flags that matter for rollouts, submits
token-id or chat-message generations with seeds, adapters and token traces, reloads adapters,
lists models with fingerprints, and exposes the weight table as DLPack views. A view keeps the
Engine alive. The module links a private static CUDA runtime and shares the device's primary
context with PyTorch. With prefix reuse and the continuation cache off, its results equal the same
Chat Completions request. Qwen4 also exposes input-aligned expert ids through the Engine and
Python only. `return_routes` forces cold prefill and consumes the final draw in context.
`ninfer.serve(argv)` also runs the `ninfer-serve` HTTP server in the same process, parsed from the
same flags, on an Engine the module shares, so a trainer and the server use one copy of the
weights. `docs/python.md` owns the module interface.

Inkling 2 Mini, Qwen3.8-27B, Qwen4-35B-A3B and Muse Glimmer 1.5 30B discover externally trained
LoRA adapters at startup in `--lora-dir`. Requests select an adapter by name. The pool is
unbounded and costs no device memory of its own. `--lora-slots` fixes the number of device slabs.
Each covers the union
of the pool's sites at its highest rank; admission swaps the least recently used unpinned
occupant when needed. Adapter training, target profiles, corpora and training reports live
outside this repository.
`Engine::reload_adapter` and `POST /v1/adapters/{model}/reload` replace a startup adapter
within the original slot profile after earlier requests on it finish (at once on a suspended
Engine). The new SHA-256 scopes continuation state. Merging into base weights, discovering new
names after startup and adapters for `qwen3.6-35b-a3b` are outside the current product.

Qwen3.8-27B, Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B answer decisions through
OpenAI's `POST /v1/decisions` and TypeSafe's System One API with kev's semantics. OpenAI accepts
the GA request contract: text, `input_json`, conversation and tool history rendered with each
family's chat template (Qwen4's native encoder with effort off, Muse's after its compact system
turn),
question-instruction images, inline or public HTTP(S) images in input order (with Vision enabled
at startup), up to 400 questions, and prompt-cache breakpoints, key and options backed by
partial-state aliases. The decision adapters are qualified only on user-only states with state
images. TypeSafe retains its text-rendered state contract.
A decision adapter is a LoRA adapter
plus a pointer head (converted with `--decision-head`); it lives in the same pool and slots as
generative adapters and is selected per request by its actual pool name on both surfaces, in the
same process and weights as chat.
OpenAI model discovery advertises decision-only endpoints and startup-resolved image capability; generation
still rejects decision adapters. `jev-latest` is a TypeSafe-only alias, and there is no
`gpt-6-luna` alias. OpenAI compatibility does not promise Luna outputs, image preprocessing,
confidence calibration, or refusal policy: there is no trained refusal detector or fabricated refusal.
Inkling accepts and ignores `detail`: images keep their native resolution with padding to multiples
of 40 pixels. Muse also ignores `detail`: images go through its processor as in chat, and the
distinct question images of one decision share 4,096 visual rows. Qwen uses explicit detail
profiles: low-area resize, native high/auto resize, and original pixels with trailing
replicated-edge padding. Capacity limits reject rather than silently downgrade an image. Image
execution support does not qualify a text-trained adapter's image-task accuracy.
Both APIs reject overlong states by default. Only TypeSafe supports opt-in state truncation,
with the original and used token counts on every answer in that mode. OpenAI reports prefill-only
usage. `docs/serving.md` owns the exact wire contracts.
A decision is a prefill-only request (the state, then one branch per question, each continuing the
state alone) whose readouts feed the pointer head; it never samples, decodes or drafts. Vision is
computed only for uncached state images and once per distinct question image, not once per
question. Inkling decision qualification
compares native A4/A8 probabilities against the Inkling FP32 reference on BF16 and `rk4v4` KV.
Qwen3.8 text decisions are qualified to kev's per-question serving tolerance on BF16 KV; other
codecs serve them with the measured deviation `docs/serving.md` publishes, and nothing enforces a
codec. A Qwen4 decision state opens with `<|fim_prefix|>` and the native encoder's effort-off
system preamble, user-only states included. Its pointer head reads the final mixer's output,
since Qwen4 has no final norm. Qwen4 decisions run A16 and eagerly, never in a CUDA Graph or with
MTP, and are held to the plain-prefill BF16 floor against the Qwen4 FP32 reference, not to kev's
tolerance. A Muse decision state opens with `<|begin_of_text|>` and the template's identity line as
its system turn; the other delimiters are reserved special tokens 200009-200012. Its pointer head
reads the final norm. Muse decisions run the model's W4A8 profile eagerly, never in a CUDA Graph or
with DFlash-2, and are held to the cold-prefill floor against the Muse trained-profile FP32
reference. Decision training, its corpus and the engine-agnostic System One probe live outside
this repository; kev's `/permute` and `/separate` endpoints and decisions on `qwen3.6-35b-a3b`
are outside the product.

Qwen3.8-27B, Inkling 2 Mini, Qwen4-35B-A3B and Muse Glimmer 1.5 30B also answer OpenAI
`POST /v1/embeddings` with an
embedding adapter: a LoRA adapter plus a linear head `[D, hidden]` with bias (converted with
`--embedding-head`), in the same pool and slots as the other adapters and selected by its pool
name. An embedding is a
prefill-only request on the decision route. The state is the family's system turn holding the
instruction (the adapter's `default_instruction` when the request names none), then the user-turn
opener. Qwen4 puts its native encoder's effort-off system preamble before both, so its state opens
like the encoder's own transcript; Muse puts `<|begin_of_text|>` before both. Each text or image
item is a branch that continues the state alone and ends with end-of-turn and the pooling token
(Qwen `<|endoftext|>`, Inkling EOS 200006, Muse `<|end_of_text|>` 200001).
Every family kev-v1 escapes caller text and tokenizes it with added-token parsing. The head
reads the final-norm hidden state there (on Qwen4, which has no final norm, the final mixer's
output), and the host truncates to the requested Matryoshka width and L2-normalizes in FP64.
Qwen3.8 runs embedding passes in `TextPhase::Embedding`, which admits the INT8 activation routes
of prefill; Inkling keeps its native A4/A8 experts; Qwen4 runs A16, eagerly, without MTP, and is
held to the plain-prefill BF16 floor against the Qwen4 FP32 reference like its decisions; Muse runs
its W4A8 profile, eagerly, without DFlash-2, and is held to the cold-prefill floor like its
decisions. A head has at most the hidden width of rows: up to 6,656 on Muse, whose trained adapter
uses 4,096 with Matryoshka widths 64 to 4,096. Image
items follow the Decisions image policy. Embeddings use no prefix reuse or continuation cache, the
lane retains nothing, and limits reject rather than truncate. There is no CLI embedding command,
and `qwen3.6-35b-a3b` serves no embeddings. Embedding training lives outside this repository.

KV storage is selected at startup from BF16, INT8, the Hadamard-rotated codecs (`rk8v4`,
`rk4v4`, and `rk2v4-e8` with E8-root keys), and `fq4g32`; every packed 4-bit rotated plane uses one
midrise codec. An omitted choice selects the package default. `rk4v4` is the shipping choice for
the Qwen and Inkling targets and serves Qwen3.8-27B's full native 262,144-token context on 24 GB.
Qwen4-35B-A3B refuses `rk2v4-e8` at startup. `fq4g32` is Muse Glimmer's trained fractional Q4
group-32 codec and its default; it is never an alias of `rk4v4`, and only Muse Glimmer accepts it.
Muse Glimmer accepts `fq4g32` and BF16 only.

Vision is selected at startup with `--vision off|on|dynamic`. An unspecified mode
(`VisionMode::Auto`) resolves once at Engine startup. It is `off` with the text-only Qwen DFlash,
for a package without `supports_dynamic_vision` (Qwen3.6-35B-A3B), or for an artifact without
Vision weights. Muse Glimmer declares Vision with DFlash-2, so its Auto mode ignores the assistant. It
is `dynamic` when the lease and an image prompt fit the planned KV pool, and `on` otherwise. An
explicit mode is honored exactly. `LoadSummary` and the startup log report the mode and the
reason. `on` keeps the encoder weights and workspace on the GPU. `dynamic`, on Qwen3.8-27B,
Qwen4-35B-A3B, Inkling 2 Mini and Muse Glimmer 1.5 30B only, pins the encoder weights in host RAM and, while an uncached
image is encoded, leases the KV pool's tail pages through a second fixed VMM mapping. No captured
graph address or block-table entry moves, and text can reclaim the whole pool between leases
(`docs/maintainer/paged-kv-cache.md`).

An in-process caller can alternate inference with training on the same GPU. `Engine::suspend()`
closes admission, drains accepted work, evicts all L1 lanes and frees the Program, CUDA Graphs,
request transient and executor. The loaded weights keep their addresses, including every object in
`weight_table()`. The LoRA bank keeps its slots and occupants. L2/L3 keep their fingerprint rules.
On Muse Glimmer and Qwen4 the Engine also keeps the Program's pinned host staging, and a resumed
Program sets aside, best effort, the device memory each decode graph used at startup plus an
eighth, and captures the graph on its first round or while the executor is idle. Startup still
captures every graph and fails Engine construction if a capture fails. A failed deferred capture
leaves that profile eager until the next Program; a sticky context fault fails the Engine.
`MemorySummary::cuda_graphs_pending` counts the graphs not yet captured. Until
`Engine::resume()` rebuilds the original configuration, submissions wait in
arrival order for up to `EngineOptions::suspended_admission_timeout_ms` (default 0) and then fail
with `RequestError(Unavailable)`. An adapter reload applies at once while suspended: the pool
entry and fingerprint change and the adapter's slot is emptied, so the first request after resume,
including one already waiting, stages the new file. The Engine never resumes itself. Its owner
reads the waiting callers as `demand()` and the in-flight count and idle time from `activity()`,
and decides. `suspend(true)` also frees the device memory of the releasable weights after all
device work finishes; their addresses stay reserved, and `resume()` uploads them again from their
host copies before it rebuilds. This lets an in-process Qwen4 trainer stream the routed experts
from the host copy instead of keeping them resident. After an allocation failure, free memory and
retry `resume()`. Neither operation has an HTTP route. Under `ninfer.serve`, HTTP requests wait
like submissions, then fail with 503 and `Retry-After`, and the monitoring routes report the
Engine state (`docs/serving.md`).

The current workload is one GPU and one resident model instance with a startup-fixed one to eight
active requests. The Engine forms one compact decode batch at every round boundary and uses bounded
FIFO ingress with no request preemption. Admission merging is the one FIFO amendment: queued
embeddings with the same adapter and instruction, and queued decisions on the same state, join the
head's lane (`--merge-max-tokens`, `--merge-window-us`). Large-scale or preemptive continuous
batching, priority/QoS scheduling, additional checkpoint targets, and retargeting the implementation to another execution
platform are outside the current product. This is a local, single-owner project. Registered models,
generated artifacts, and the local workflow are trusted.
Requirements derived from a different workload, trust model, or deployment model are out of scope
until that product contract is explicitly changed.

The 27B and 35B-A3B execution packages are peer compile-time Variants of one identity-free Qwen3.8
family runtime. The family owns the shared `SequencePlan<Variant>`, `RequestPlan<Variant>`, and
`Program<Variant>` algorithms; frontend and output semantics; Text/Vision/speculative schedules;
state transactions; workspace composition; and CUDA Graph capture/replay mechanics. Each package
separately owns its registered artifact identities and bindings, immutable model view,
dimensions/storage facts, three closed execution-leaf families, graph frontier data, and Program
instance bytes. No mutable state or device allocation is shared between Engines, neither package
is defined as a delta from the other, and there is no runtime family selection or target-dependent
branch inside family scheduling. All Qwen artifacts embed the same six frontend resources, and a
prepared prompt carries no exact-target tag.

The Inkling 2 Mini package is the one compile-time Variant of the identity-free Inkling2 family
runtime, split the same way: the family owns the frontend, media preprocessing, the 48-visit
schedule, `SequencePlan`/`RequestPlan`/`Program<Variant>`, the Text, Vision, DSpark and decision schedules,
lane state transactions, the continuation image, workspace composition, and CUDA Graph
capture/replay; the package owns its identity, binder, dimensions, model view, and three leaf
families. Neither family depends on the other's types or mutable state; code both need lives in `src/core` or
`src/runtime`. The executor reads family types from each Package's aliases and compiles its
decision and LoRA paths only for packages that declare `supports_decisions` or `supports_lora`.

The Qwen4-35B-A3B package is the one compile-time Variant of the identity-free Qwen4 family
runtime, split the same way: the family owns the frontend (its native chat encoder, effort mapping
and token-id tool-call and reasoning output), `SequencePlan`/`RequestPlan`/`Program<Variant>`, the
Text, Vision, MTP and decision schedules, adapter selection, lane state transactions (GDN, PLE
convolution and n-gram history, QSA index tail, hyper-connection streams), the continuation image,
workspace composition, and CUDA Graph capture/replay; the package owns its identity, binder,
dimensions, model view, LoRA site table, and three leaf families. The Qwen4 family does not
depend on Qwen3.8 family types; both use the shared Qwen-VL code in `src/targets/qwen_vl` and
`src/media/qwen_vl`.

The Muse Glimmer 1.5 30B package is the one compile-time Variant of the identity-free Muse Glimmer
family runtime, split the same way: the family owns the frontend (its native chat encoder,
reasoning strengths and recipient-framed output), `SequencePlan`/`RequestPlan`/`Program<Variant>`,
the Text, Vision, DFlash-2 and decision schedules (embeddings included), adapter selection, lane
state transactions (sliding rings, turn checkpoint, assistant context rings and pending verify
rows), the dynamic Vision lease, the continuation image, workspace composition, and CUDA Graph
capture/replay; the package owns its identity, binder, dimensions, model view, LoRA site table,
and three leaf families. The family depends on no Qwen or Inkling family type.

The normal build enables Qwen3.8-27B, Inkling 2 Mini, Qwen4-35B-A3B
(`NINFER_BUILD_QWEN4_35B_A3B`, default ON) and Muse Glimmer 1.5 30B
(`NINFER_BUILD_MUSE_GLIMMER_1_5_30B`, default ON) and disables Qwen3.6-35B-A3B
(`NINFER_BUILD_QWEN3_6_35B_A3B`, default OFF). Explicit CMake package options compose any non-empty
subset of the five packages into the closed registry; a build with no package is invalid. A
family's sources compile only when one of its packages is enabled.

## Engineering priorities

Prioritize functional correctness, architectural quality, clear ownership, direct code, and maximum
requested inference performance. Change size, implementation difficulty, short-term simplicity,
and backward compatibility for project-owned contracts are not quality criteria. Low maintenance
cost may distinguish otherwise equivalent designs, but it never justifies worse architecture or
performance. Generality, defensive hardening, formal completeness, broad compatibility, and test
coverage are not goals by themselves.

Prefer explicit target-specific implementation over framework-like abstraction. Do not add generic
model graphs, family base classes, plugin discovery, string-driven execution, hidden device
allocation, runtime weight repacking, or placeholders for hypothetical models or hardware unless an
explicitly changed product contract requires them.

## Sources of truth

Read only current authorities relevant to a live decision in the task. The following list is a
routing map, not a mandatory reading list:

- `README.md`, `Makefile`, and executable `--help`: delivered capabilities and exact commands;
- `docs/README.md`: public documentation map;
- `docs/cli.md`: CLI input, output, sampling, MTP/DFlash/DSpark, and runtime options;
- `docs/serving.md`: OpenAI generation/Decisions/Embeddings, Anthropic and TypeSafe HTTP behavior,
  prefix-reuse paths, and slot endpoints;
- `docs/python.md`: the in-process `ninfer` Python module, its build, generation, adapter reload
  and weight views;
- `docs/continuation-cache.md`: L1/L2/L3 tier semantics, session routing, stable-prefix aliases,
  persistence formats, identity gating, sizing, and metrics;
- `docs/performance.md`: published performance methodology and results, including the `sm_89`
  long-context prefill section and its measurement hazards;
- `docs/llamacpp-comparison.md` and `docs/udp-fork-comparison.md`: cross-engine and sibling-fork
  measurement records, each valid only for the dated configuration it names;
- `docs/maintainer/concurrent-inference-architecture.md`: bounded ingress, request/slot lifecycle,
  scheduling, admission merging, batched execution, CUDA Graph, and speculative-concurrency
  semantics;
- `docs/maintainer/paged-kv-cache.md`: shared KV capacity, page ownership, retention, physical
  layouts, and paged consumer contracts;
- `docs/maintainer/artifact-container.md`, `storage-layouts.md`, and `tensor-formats.md`:
  generic `.ninfer` contracts;
- `docs/maintainer/qwen3.8-27b-artifact.md` and
  `qwen3.6-35b-a3b-artifact.md`: exact target inventories, conversion, and binding;
- `docs/maintainer/qwen3.8-27b-model.md` and `qwen3.6-35b-a3b-model.md`: exact model mathematics,
  dimensions, and state semantics;
- `docs/maintainer/inkling-2-mini-artifact.md`: the Inkling 2 Mini inventory, conversion, and
  binding;
- `docs/maintainer/inkling-2-mini-model.md`: Inkling 2 Mini mathematics, dimensions, state,
  DSpark and Vision semantics, the family runtime's realization, and Program qualification;
- `docs/maintainer/qwen3.8-27b-lora-adapters.md`, `inkling-2-mini-lora-adapters.md`,
  `qwen4-35b-a3b-lora-adapters.md` and `muse-glimmer-1.5-30b-lora-adapters.md`: adapter formats
  and sites, decision and embedding heads,
  layouts and qualification, the weights the request types share, and the training hand-off;
- `tools/reference/inkling2_mini`: the independent FP32 Inkling numerics oracle for Text, DSpark,
  Vision, decisions and embeddings;
- `docs/maintainer/qwen4-35b-a3b-artifact.md`: the Qwen4-35B-A3B inventory, conversion, binding,
  storage-choice measurement, and Text and Vision quality qualification;
- `docs/maintainer/qwen4-35b-a3b-model.md`: Qwen4-35B-A3B mathematics, dimensions, and state
  semantics (QSA and its indexer, hyper-connections, PLE, MTP);
- `tools/reference/qwen4_35b_a3b`: the independent FP32 Qwen4 numerics oracle at the pinned
  transformers commit, with `tools/parity/qwen4_35b_a3b` scoring NInfer, decoded-artifact arms
  and served decisions and embeddings against it;
- `docs/maintainer/muse-glimmer-1.5-30b-artifact.md`: the Muse Glimmer 1.5 30B inventory,
  conversion, verification and binding;
- `docs/maintainer/muse-glimmer-1.5-30b-model.md`: Muse Glimmer mathematics, dimensions, state,
  quantization semantics (per-token INT8, `fractional_q4`, `fq4g32`, BF16(1+w) norms), DFlash-2
  and Vision semantics, the family runtime's realization, and Program qualification;
- `tools/reference/muse_glimmer_1_5_30b`: the independent FP32 Muse Glimmer numerics oracle for
  Text, DFlash-2 and Vision, with `tools/parity/muse_glimmer_1_5_30b` scoring Program logits,
  Vision features, post-media text and served decisions and embeddings against it;
- `docs/maintainer/op-development.md`: Op admission, contracts, implementation ownership,
  qualification, and performance evidence rules;
- `docs/maintainer/linear-benchmark.md` and `replayssm-gdn.md`: registered linear suites, the
  measured INT8 ceiling, and GDN state semantics;
- `include/ninfer/engine.h` and `include/ninfer/types.h`: in-tree C++ product interface.

Two files under `docs/maintainer/` are not authorities and must not be read as the implementation
map: `softmax-attention.md` describes an unfinished target-state cutover, and
`prefill-throughput-plan.md` is retained supporting analysis whose stable conclusions are already
mirrored into `performance.md`, `op-development.md`, `linear-benchmark.md`, and
`softmax-attention.md`.

Do not survey unrelated references for completeness. Read additional documents only when they
govern a live decision in the current task.

## Product and ownership boundaries

These boundaries govern ordinary implementation work. An explicit architecture task may revise
them, but must update the corresponding active authorities and affected implementation together.

- `.ninfer` is the only C++ product artifact. Do not add `.qus` fallback, extension detection,
  compatibility shims, or a second product lane.
- `include/ninfer/engine.h` and `include/ninfer/types.h` are the opaque Engine interface used by
  in-tree applications. They define owning host values and the borrowed weight table. NInfer does
  not install or export a C++ SDK. `include/ninfer/ops/` contains repository-internal semantic
  Op contracts.
- `src/core` owns device primitives, tensors/views, checked layouts, arenas, graph RAII, physical
  KV-cache containers (paged pools, the layered paged caches of attention stacks, and the cyclic
  rings Inkling's sliding visits use), linear-attention state pools with their lane slot mapping,
  the `state_image` byte codec for those containers' continuation segments, raw transfer
  mechanisms, and the `l2_prefetch` cache hint.
- `src/text` owns Unicode normalization and the byte-level BPE engine over a tokenizer.json
  vocabulary, merges, optional NFC normalizer and added tokens; families own their resources,
  templates and token semantics.
- `src/artifact` owns generic `.ninfer` framing, descriptors, binding primitives, and
  materialization, including resident weight plane descriptions, complete-artifact SHA-256
  identity and its validated local fingerprint sidecars. Packages opt in and expose the table
  through `LoadedModel`. The artifact layer has no checkpoint execution semantics.
- `src/ops` owns every semantically closed Op implementation, including fused, fixed-shape, and
  device-specialized paths. Op ownership follows the mathematical or state-transition contract,
  not its first model caller or demonstrated cross-target reuse. The Inkling Ops (relative
  attention and short convolutions including their segmented forms, block attention residuals,
  loop message blend, block-scaled experts with their activation codecs, embedding RMSNorm,
  softcap, the DSpark tap mix and Markov-head readout, and the Vision spatial-grid Ops) live there
  like every other Op.
- `src/targets/qwen3_8` owns only the Qwen3.8-family invariants shared by the 27B and 35B-A3B
  targets: tokenizer resources, template and output semantics, chat and decision prompt processing
  over the shared Qwen-VL prompt, owning prepared-prompt/output-session types, semantic weight-view
  schemas, Qwen decision delimiter names and state, and the fixed
  planning/Program/Text/Vision/speculative/decision/state/workspace/CUDA-Graph algorithms. It has
  no target identity, registry entry, artifact binder, target leaf implementation, or storage for a
  live Program instance.
- `src/targets/qwen_vl` owns the identity-free Qwen-VL code the Qwen families share: the prompt
  structure (tokens and their types, Vision items, prompt boundaries and identity), Vision
  placeholder ids and MRoPE positions, and the resident prefix identity with its canonical prefix
  segment, filter digest and stable-prefix aliases; and the Vision tower: backbone geometry, weight
  plans with the binding helpers a package binder calls, per-item control, and
  `VisionEncoder<OutHidden>` with its prefill session, instantiated for each family text width; and
  the decision mechanics both families share: decision-state prefix identity, aliases and image
  metadata under each family's codec and domain, and decision image preparation, distinct
  question-image stores and branch MRoPE positions. It is not a family: it has no identity,
  binder, Program or mutable state, and each family wraps `PromptData` in its own prepared prompt.
- `src/targets/inkling2` owns the identity-free Inkling2 family: tokenizer, template and output
  semantics; image preprocessing and placeholder expansion; Inkling decision delimiters; the
  48-visit schedule; the Program with its Text, Vision, DSpark and decision schedules, lane state,
  workspace and CUDA Graphs; and the continuation image codec. Like `qwen3_8`, it has no identity,
  binder, or leaf implementation.
- `src/targets/qwen4` owns the identity-free Qwen4 family: the native chat encoder (no template
  resource), reasoning-effort mapping, sampling defaults and the output session that parses
  reasoning and tool calls by token id; decision state rendering, delimiter ids, the embedding
  framing and the `final_mixer` readout name; the semantic model-view schema; and the Program
  with its Text, Vision, MTP and decision schedules (embeddings included), adapter selectors and
  lane state, workspace,
  CUDA Graphs (with a pool, switched base and LoRA sides), and the continuation image codec with
  its decision-state kind. It uses `src/targets/qwen_vl` for prompts, decision state identity and
  media, and the Vision tower. Like `qwen3_8`, it has no identity, binder, or leaf
  implementation. Its Ops (PLE lookup and mixing, the gated hyper-connection residual, the QSA
  indexer and sparse grouped-query attention, with their segmented decision-branch forms) live in
  `src/ops`.
- `src/targets/muse_glimmer` owns the identity-free Muse Glimmer family: the native chat encoder
  (no template runtime), reasoning strengths, sampling defaults and the recipient-framed output
  session; media placeholder expansion; decision state rendering, delimiter names, the embedding
  framing and the `final_norm` readout name; the semantic model-view schema; the Program with its
  Text, Vision, DFlash-2 and decision schedules (embeddings included), adapter selectors, lane
  state, the dynamic Vision lease and session, workspace and CUDA Graphs (with switched base and
  LoRA sides); the Vision tower `VisionEncoder<Variant>`; and the continuation image codec with its
  decision-state kind. Like `qwen3_8`, it has no identity, binder, or leaf implementation. Its Ops
  (fractional Q4 affine linears with per-token INT8 activations and their LoRA epilogue and fused
  SwiGLU forms, head-128 global and sliding GQA with the `fq4g32` codec and their segmented
  decision-branch forms, the Q/K norm-RoPE prologue, matched Top64 speculative acceptance, the
  Vision window and affine group-32 linears) live in `src/ops`.
- `src/targets/<package>` owns its registered checkpoint identities, storage profiles, binder,
  `LoadedModel`, configuration, populated family model-view values and private leaf payloads,
  diagnostics, graph frontier values, and exactly three execution-leaf families. The Qwen3.8 and
  Qwen4 packages' leaves are attention projection, GDN projection/control, and post-mixer (for
  `qwen4_35b_a3b`, the router, routed experts and the sigmoid-gated shared expert).
  `inkling2_mini`'s are attention projection (including the byte ranges its decode schedule
  prefetches into L2), loop controller, and post-mixer (router plus block-scaled experts).
  `muse_glimmer_1_5_30b`'s are attention projection, dense FFN, and the DFlash-2 assistant
  projections. A package aliases and
  instantiates the family runtime types; it does not own a copied Program, Text/Vision/speculative
  schedule, workspace composition, state transaction, or graph-capture algorithm. Leaf Ops remain
  implemented under `src/ops`.
- `src/runtime` owns common contracts, generated-token transaction/publication policy, and the
  public Engine PIMPL. It does not own model mathematics or target state.
- `src/runtime/cache` owns the target-independent continuation tiers: L2 host images, session and
  stable-prefix aliases, bounded session history, L3 content-addressed persistence, and lazy
  descriptor resolution. Candidate selection, retained-lane (L1) policy, publication workers, and
  rollback handling belong to `src/runtime/engine`. The serialization, compatibility, preflight,
  and import/export of actual continuation state belong to the family (`src/targets/qwen3_8`,
  `src/targets/qwen4`, `src/targets/inkling2` or `src/targets/muse_glimmer`), which owns its image
  kinds and version; the Qwen
  families write their container segments through the core `state_image` codec and their prefix
  segment through `src/targets/qwen_vl`. The cache moves opaque images and never
  interprets model state.
- `src/runtime/lora` owns the target-independent adapter machinery: pool discovery against a
  package-supplied `PoolSpec` (site table, including per-expert sites, and optional pointer-head
  and embedding-head geometry), the union-profile `Bank` with its staging, the `BankView` a model
  view binds, and the bank's LRU `SlotResidency`. `src/runtime/decision` owns the decision prompt layout, delimiter resolution
  from package-supplied names, pass planning, readout geometry and probability storage.
  `src/runtime/branch_pack` packs branches that continue one state into segmented passes and long
  branches for both. `src/runtime/embedding` owns the embedding layout from package-supplied
  framing, its limits, Matryoshka width resolution and FP64 normalization. Packages supply data
  and bindings; none of these directories holds model mathematics.
- `src/media/qwen_vl` owns Qwen-VL host preprocessing: the processor configuration, image and
  video resize into merger-ordered patches, each item's preprocessing identity, and the Vision
  budgets. Like `src/media/decode`, it knows nothing of prompts or tokens.
- `src/media/muse_glimmer` owns Muse Glimmer host preprocessing: processor validation, Lanczos
  resize and grid selection, video frame sampling and temporal pairing, raster patch packing, and
  each temporal group's identity. It also knows nothing of prompts or tokens.
- `src/media/decode` consumes already-owned bytes. URL/path/data acquisition belongs to
  `src/product/media_acquire`, CLI, or serving and is not linked into a target.
- `src/product/prompt_input` owns the shared product-side JSON/message-to-owning-input adapter.
- `src/product/systemone` owns the System One protocol values: request validation with kev's error
  shapes, state and question rendering, answers and confidences, and CPython `json.dumps`/`round`
  parity. It holds no model semantics; the Engine receives rendered texts.
- `src/product/openai_decisions` owns OpenAI Decisions validation, typed state items, ordered
  text/image sources with their wire paths, `input_json` rendering, the prompt-cache fields, ordered
  typed answers and usage; `src/product/decision` owns the shared probability calculations. Serving
  owns protocol-specific admission and errors; both decision surfaces use the same public Engine
  route, adapter pool, bounded FIFO, slots and continuation cache.
- `src/product/openai_embeddings` owns OpenAI Embeddings validation, typed text/image items with
  their wire paths, and float/base64 responses with usage. `src/product/openai_request` owns the
  error shape, field checks, body parse and image sources shared by OpenAI Decisions and
  Embeddings. `src/serve/openai_embeddings_service` owns the route, admission, errors and
  accounting, on the same public Engine route, adapter pool, bounded FIFO and slots.
- `tools/convert/qwen3_8_27b`, `tools/convert/inkling2_mini`, `tools/convert/qwen4_35b_a3b` and
  `tools/convert/muse_glimmer_1_5_30b` each own their package's LoRA conversion and its heads;
  `tools/convert/common/decision_head.py` owns the decision-head hand-off they share.
  `src/ops/lora` owns the linear low-rank correction, `block_scaled_experts` the routed per-expert
  correction, `gdn_gating_proj` and `sparse_moe` the Qwen4 GDN control and shared-expert
  corrections, `affine_linear` the Muse projection corrections, and `src/ops/pointer_head`
  the decision readout and the embedding-head projection. The adapter pool and its device slots
  are package-owned persistent state, and serving
  owns the model-name route table. The family Program drives `runtime::lora::SlotResidency` with
  its lane facts; the executor decides only when to ask for it.
- `src/serve` owns protocol translation and transport. CLI, server, benchmark and Python module
  call only the public Engine for inference.
- `apps/python` owns the `ninfer` Python module: Python values to Engine options, prompts and
  request options, GIL release around blocking calls, DLPack views of the weight table that
  share ownership of the Engine, and the in-process `Server` over `src/serve` on that shared
  Engine. `src/product/cache_options.h` holds the KV and continuation-tier names the CLI, server
  and module parse.
- `tools/convert/<target>`, `tools/reference/<target>`, and `tools/parity/<target>` remain
  target-private conversion, correctness, and diagnostic implementations. For Inkling these are
  `tools/convert/inkling2_mini`, the FP32 oracle `tools/reference/inkling2_mini`, and the
  corpus and Vision comparisons in `tools/parity/inkling2_mini`. For Qwen4 they are
  `tools/convert/qwen4_35b_a3b` (calibration, conversion and LoRA conversion), the FP32 oracle
  `tools/reference/qwen4_35b_a3b`, and the resident weight check and quality, artifact-arm,
  Vision, decision and embedding scoring in `tools/parity/qwen4_35b_a3b`. For Muse Glimmer they
  are `tools/convert/muse_glimmer_1_5_30b` (conversion, verification and LoRA conversion), the
  FP32 Text, DFlash-2 and Vision oracles `tools/reference/muse_glimmer_1_5_30b`, and the logit,
  Vision, post-media, decision and embedding scoring and frontend fixtures in
  `tools/parity/muse_glimmer_1_5_30b`.
  `tools/convert/qwen_vl` holds the attention, draft-head and Vision conversion code both Qwen
  families share.

## Compatibility and document lifecycle

Project-owned C++ APIs, CLIs, Python tools, fixtures, reports, formats, and active documentation do
not preserve backward compatibility. When a task replaces project-owned behavior, remove the
obsolete aliases, fallbacks, transition branches, and tests in the affected contract instead of
maintaining two paths. Do not turn that rule into unrelated repository-wide cleanup.

The advertised OpenAI (including Decisions with Python SDK 3.26.0 or newer), Anthropic and
System One (TypeSafe SDK 0.6 and 0.7) protocol surfaces are
real external contracts. A change to their behavior must update the affected schema tests and
serving documentation together.

Integrate stable requirements into the existing active reference. Use a temporary dated plan only
when active work genuinely needs one; a plan is not a substitute for the requested deliverable.
Remove completed or abandoned plans instead of retaining a historical documentation tree. Do not
create parallel `final`, `v2`, or `new-design` references.

## Numerical correctness

When a task changes numerical behavior or makes a numerical claim, identify the mathematical
oracle, represented public inputs, explicit semantic cast/quantization/state boundaries, output
criterion, and real model shapes relevant to that claim. If a route's private precision or
reduction profile matters to the evidence, describe it as an implementation profile rather than a
semantic requirement. Apply exact, tolerance-based, or behavioral comparison according to the
actual semantic contract.

Every floating-point Op has one independent naive FP32/FP64 mathematical oracle; exact transforms
and codecs have one independent exact oracle. The oracle evaluates the complete logical formula
from the represented public inputs and, for packed weights, decodes the signed code with the exact
stored scale. It does not copy a production kernel's staging casts, reduction tree, workspace dtype,
or another implementation's output.

The oracle does not prescribe a production arithmetic path. Unless an intermediate value is an
observable Op output, explicit Cast/quantize/dequantize result, registered codec value, or specified
persistent state, kernels may choose the natural intermediate precision, instruction operands,
reduction association, workspace representation, and kernel decomposition for their route. A fused
kernel is neither required to reproduce an unfused BF16 materialization nor forbidden from using a
lower-precision intermediate when that is the natural qualified implementation. Every production
route is checked directly against the same oracle with a criterion appropriate to its output and
implementation profile; pairwise implementation parity is supplementary evidence only.

An activation-compute profile that is coarser than the Op's declared input precision is a semantic
boundary, not a free implementation choice. Group-64 symmetric INT8 activation quantization is
reachable only through `LinearPolicy::AllowA8` and is checked against the same independent oracle
as its A16 peer under its own A8 criterion, never a widened A16 one; `A16Only` catalogs stay
bit-identical. Two invariants constrain any such profile. It must be admitted from an explicit
phase: the Qwen A8 catalogs are admitted from `TextPhase::Prefill`, `TextPhase::DecisionState`
and `TextPhase::Embedding` only, so committed decode and speculative-verify numerics are unchanged
and CUDA Graph capture is unaffected. And it must be registered as one route over the whole token
domain, so a token's output never depends on the width of the call or the column it occupied; that
call invariance is what lets prefix reuse and continuation restore replay a cached prefix, and a
token-count threshold that broke it would not be admissible even if it were faster. Qwen3.8
decision probabilities are held to kev's serving tolerance against the BF16 evaluation path. Every
Qwen3.8 decision state chunk runs in `TextPhase::DecisionState`, which admits A8 and was qualified to that
tolerance on BF16 KV over decision-v7 and 4k-16k longdoc-v1 states (one synthetic template case
in `decision.py gates` reaches 0.033; `docs/serving.md` owns the figures). Published L2/L3
decision-state images and aliases carry that profile in their key, and an L1 lane never crosses
profiles because its Program runs one. Every branch pass and long-branch chunk runs in
`TextPhase::Decision`, which admits only A16. Every Qwen3.8 embedding state chunk and item pass
runs in `TextPhase::Embedding`, which admits A8. Its retrieval was qualified against A16, with
served development MRR@10 within 0.002 at every Matryoshka width. Inkling keeps native A4/A8
experts for state and branches; it has no A16 expert path. Qwen4 admits no A8 route, so its
decision and embedding states and branches run A16 and its leaves ignore the phase. Its served
readout is held to the BF16 floor of plain prefill: against the Qwen4 FP32 reference, each
decision or embedding route's median readout relL2 must stay within 1.15 times that of one cold
prefill of the same sequences. That
floor comes from BF16 residual rounding that flips MoE top-8 routes, so kev's 0.03 tolerance is
not a Qwen4 BF16 target, and a trained head's probability floor must be measured on its own.
Muse's per-token INT8 activations are model semantics, not `AllowA8`, so its decision and
embedding states and branches run the same W4A8 profile as chat prefill and its leaves ignore the
phase. Its served readout is held to the cold-prefill floor the same way: against the Muse
trained-profile FP32 reference, each route's median readout relL2 must stay within 1.15 times that
of one cold prefill of the same sequences. That floor comes from BF16 rounding that flips INT8
activation codes over 52 layers: one cold prefill sits 0.41-0.47 from FP32 at the decision
readouts, and two cold prefills at different chunk sizes sit 0.37-0.46 apart.

Prefix reuse and continuation restore reproduce the input semantics of full prefill, not its
arithmetic. They decompose a prompt into different prefill calls, so Qwen's FP32 GDN recurrence
accumulates over different chunk boundaries, and Inkling's chunk boundaries move BF16 roundings,
router choices and NVFP4 scales that its 48 visits amplify. Do not write a test or a claim that
asserts token-for-token equality between a restored path and a cold prefill; assert the observable
contract instead. A cold prefill remains bit-reproducible across runs.

Where relevant to the changed behavior, account for numeric-format decode, BF16 fusion order, FP32
GDN state, BF16/INT8/lattice-codec KV, the A8 activation boundary, Inkling's NVFP4/MXFP8
activation codecs, sliding rings and conv slots, MTP/DSpark accept/commit state,
continuation-image identity and serialization, arena lifetime, and CUDA Graph address stability.
This is a risk map, not a checklist for every numerical task.

## Performance work

Define a performance claim at the level where it matters: operator, schedule, request phase, or
end-to-end inference. Measure that level directly when practical. An isolated microbenchmark can
support an operator-level claim but does not establish an end-to-end improvement.

Use whole-inference profiling when end-to-end attribution remains unresolved. Use kernel profiling
only after a relevant kernel has been identified and a kernel-level answer could materially change
the current design or implementation decision. Do not collect additional profiling data once the
relevant alternatives can be distinguished and the requested claim has adequate support.

Two hazards invalidate a prefill measurement on this target if ignored: the continuation cache must
be off and prefix reuse disabled, because a repeated prompt otherwise restores state instead of
prefilling; and SM clock and power should be logged, because sustained prefill on a 24 GB RTX 4090
can throttle and be misread as a kernel regression. Read `prefill_tok_s` from the structured
request log rather than HTTP round-trip timing, which includes prepare and vision time.

Retain concise context sufficient to interpret a reported result: relevant hardware/toolchain,
artifact identity at the descriptive level, workload or command, and summarized measurements. Raw
reports and fixed repository or artifact hashes are not required by default.

## Tests and verification

Add or retain a test only when it protects supported observable behavior or a realistic regression:
numerical kernel/model correctness, `.ninfer` framing/binding, external schema/report behavior, a
small real integration route, GPU lifetime, or a reproduced bug. Do not add tests for coverage,
private file/class shape, getters/constructors, deleted compatibility, source-string scans,
hypothetical failures, or test ceremony.

Run a focused set of checks sufficient to support the changed behavior and its material claims.
The following are typical choices, not a cumulative checklist:

| Change | Relevant evidence |
|---|---|
| documentation | affected active-link/stale-reference review and `git diff --check` |
| C++ runtime/API | affected explicit targets and meaningful tests |
| Python tooling | `py_compile` and affected Python tests |
| `.ninfer` reader/converter/binder | affected contract tests and a real artifact when semantics require it |
| CUDA math | independent numerical oracle at relevant shapes |
| memory/lifetime | the affected execution; sanitizer only for a concrete lifetime risk |
| performance | measurement at the claimed scope; attribution tools only when needed |
| serving | affected OpenAI/Anthropic schema tests and observable request/stream behavior |

Do not replace weak verification with low-value tests. State clearly when a relevant check could not
run and why.

## Local environment

These are conventional project resources, not a checklist of resources every task must use:

| Purpose | Path |
|---|---|
| repository | current checkout |
| Python 3.11 | `python3` in the selected maintainer environment |
| BF16 source checkpoint | explicit local checkpoint directory |
| product artifact | `models/qwen3_8_27b.ninfer` |
| conversion report | `models/qwen3_8_27b.ninfer.conversion.json` |
| Inkling artifact and checkpoint | `NINFER_INKLING2_MINI_WEIGHTS`, `NINFER_INKLING2_CHECKPOINT` |
| normal build | `build-sm89/`, configured through `make configure` |
| prefill measurement driver | `scripts/prefill_probe.py` |
| profiler output | `profiles/ncu/`, `profiles/nsys/`, `profiles/bench/` |
| hardware/toolchain | RTX 4090, `sm_89`, CUDA 12.8 or newer (the image builds 13.2) |

Use the selected Python 3.11 interpreter explicitly. Do not install or upgrade dependencies unless
the task requires it. Never select an artifact by glob, modification time, or an unqualified
“latest” name. Large artifacts, source checkpoints, and profiler outputs are local prerequisites;
do not download or regenerate them unless that work is in scope.

The `Makefile` wraps the normal cycle (`make configure`, `make build`, `make test`) and reads
overrides from an untracked `Makefile.local`. Tests that need the real artifact read
`NINFER_WEIGHTS` and skip without it; the GPU must have enough free memory for the Op suites, which
otherwise fail with `cudaErrorMemoryAllocation` rather than a numerical error.

```bash
PYTHON=python3
MODEL=/path/to/Qwen3.8-27B
NINFER_WEIGHTS=models/qwen3_8_27b.ninfer
```

## Commits

Create a commit only when the user requests one. Use Conventional Commit-style subjects, for
example:

```text
feat(engine): cut over the registered target to native artifacts
```

Use concise lowercase types consistent with repository history (`feat`, `fix`, `perf`, `bench`,
`test`, `build`, `refactor`, `docs`, `chore`).
