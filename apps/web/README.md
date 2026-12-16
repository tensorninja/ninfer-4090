# ninfer-web

Observability dashboard for chat generation and System One decisions on a running `ninfer-serve`
instance. It shows throughput, scheduler occupancy and lane work, TTFT
decomposition, decision latency and state reuse, the shared adapter bank, continuation-cache
behaviour, VRAM budget, board telemetry, and per-request and per-decision detail, either live or
replayed from a request log. The app also has three playgrounds that run requests against the
same server:

- `/playground/chat` runs one conversation through one to four columns side by side. Each column
  sets its own model or adapter, protocol (Chat Completions or Responses), reasoning effort,
  sampling, and seed. A column shows reasoning and content as Markdown, raw text, or tokens colored
  by probability, plus tool calls, code snippets for its exact request, and what the engine did
  for the run. Seventeen templates preload a conversation.
- `/playground` builds and runs System One and OpenAI Decisions requests and shows each answer's
  distribution beside what the engine did for that decision.
- `/playground/embeddings` runs text and image batches against embedding adapters listed by
  `GET /v1/models`. It shows vectors, pairwise cosine similarity, and retrieval ranks. To compare
  Matryoshka sizes, run the same items twice with different dimensions.

Each playground keeps a local draft and can share its request by link. Opening a link does not run
it or fetch remote images.

`docs/dashboard.md` describes what each panel means and how to read it. This file covers building
and developing the app itself.

## Build and serve

The repository Dockerfile builds this in a dedicated `web` stage and copies `dist/` into the
runtime image at `/opt/ninfer/web`, which the default command serves. The steps below are for
building outside Docker.

```bash
bun install
bun run build
```

Then point the engine at the build output. The dashboard is served same-origin, so no CORS
configuration is involved:

```bash
./build-sm89/apps/ninfer-serve \
  --model models/qwen3_8_27b.ninfer \
  --web-dir apps/web/dist
```

The dashboard is then at the server's root and the playgrounds at `/playground/chat`,
`/playground`, and `/playground/embeddings`. None of them works on a server started with
`--api-key`, which gates the static files too. `--request-log-jsonl` is
optional for live use — the same records reach the browser over `/events` either way — but it is
what produces a file the dashboard can replay later.

## Development

```bash
NINFER_BASE_URL=http://127.0.0.1:8080 bun run dev
```

Vite serves on `127.0.0.1:5180` and proxies `/telemetry`, `/experts`, `/events`, `/metrics`,
`/slots`, `/health`, `/v1`, and `/typesafe` to the engine, so the development build sees the same
same-origin layout as production. `NINFER_BASE_URL` is validated rather than defaulted silently: a
malformed or path-bearing origin fails the config instead of quietly pointing at the wrong engine.
Proxy timeouts are disabled because `/events` is an open-ended stream that a long generation can
outlast.

| Script                 | Purpose                                        |
| ---------------------- | ---------------------------------------------- |
| `bun run dev`          | Vite dev server with the engine proxy          |
| `bun run build`        | Typecheck, then production bundle into `dist/` |
| `bun run typecheck`    | `tsc -b` only                                  |
| `bun test`             | Derivation and playground tests                |
| `bun run format`       | Prettier write                                 |
| `bun run format:check` | Prettier check, for CI or a pre-commit hook    |

## Where the data comes from

Two engine endpoints, added for this dashboard:

- `GET /telemetry` — a complete snapshot, not a delta: NVML board sensors, scheduler gauges and
  the execution thread's wall-clock split, the `MemorySummary` VRAM budget including the resident
  LoRA bank, per-slot state with each lane's work kind and adapter, the adapter pool with each
  adapter's kind, which adapter each bank slot holds, swap and slot-wait counters, the System One
  alias binding, and cache occupancy paired with the configured capacities. Polled at 1 Hz.
  Because it is complete, the client resynchronizes by simply fetching it again.
- `GET /events` — Server-Sent Events carrying the same records that `--request-log-jsonl` writes
  (schema 30), byte for byte, including the `decision_*` and `embedding_*` records. A late
  subscriber receives the retained `server_start` plus a bounded backlog, so a browser opened
  mid-run still knows the engine configuration.

The stream is bounded and lossy by design. A subscriber that cannot keep up drops its oldest
records and reports the count rather than applying backpressure to the execution thread; the 1 Hz
poll remains authoritative for current state.

The playgrounds call the public API. The chat playground reads `GET /v1/models` for models,
adapters, reasoning efforts, and the top-logprobs limit, then posts to `/v1/chat/completions` or
`/v1/responses` with streaming on. The decision playground posts to `/typesafe/v1/systemone` or
`/v1/decisions`, and the embeddings playground to `/v1/embeddings`. Each run keeps the request ID
the server returns in `x-request-id` (TypeSafe runs send their own `x-typesafe-request-id`). The
run's start, done, and error records on `/events` carry the same ID, which is how a playground
joins a run to what the engine did for it: `request_start`, `request_done`, and `request_error`
for chat, and the `decision_*` and `embedding_*` records for the other two.

## Replay

Loading a `--request-log-jsonl` file re-derives every record-backed panel offline, System One
included. Board telemetry, live slot occupancy, and bank residency are sampled and never written to
the log, so those panels say so instead of rendering zeros — a reading that was never taken is not
shown as a measurement.

## Layout

| Path                           | Contents                                                                  |
| ------------------------------ | ------------------------------------------------------------------------- |
| `src/lib/records.ts`           | Request-log record types (schema 30) and a tolerant line parser           |
| `src/lib/telemetry.ts`         | `/telemetry` payload types, cache view from records, Prometheus parse     |
| `src/lib/derive.ts`            | Request and decision analytics, adapter pool, cache partitioning          |
| `src/lib/engine-client.ts`     | Poll + stream + file replay, and the state they produce                   |
| `src/lib/glossary.ts`          | Definitions behind every tooltip                                          |
| `src/lib/palette.ts`           | Chart colours, mirroring the CSS custom properties                        |
| `src/lib/route.ts`             | Routes `/`, `/playground/chat`, `/playground`, `/playground/embeddings`   |
| `src/components/echart.tsx`    | ECharts registration, shared theme, React binding                         |
| `src/components/charts.tsx`    | Band, sample, line, and stacked-bar primitives                            |
| `src/components/tooltip.tsx`   | Portal-positioned tooltips                                                |
| `src/components/topbar.tsx`    | Engine identity, connection, replay, and the view switch                  |
| `src/components/request.tsx`   | A chat request's phase split, shared by the request table and chat facts  |
| `src/components/decision.tsx`  | A decision's phase split, shared by System One panel and playground       |
| `src/components/embedding.tsx` | An embedding's phase split, shared by the Embeddings panel and playground |
| `src/views/Dashboard.tsx`      | The dashboard's panel grid                                                |
| `src/panels/`                  | One file per panel                                                        |
| `src/playground/`              | Decision playground, plus drafts, share links, and record joins for all   |
| `src/playground/chat/`         | Chat playground: workspace, request bodies, SSE reader, views, templates  |
| `src/playground/embeddings/`   | Embeddings playground: request form, vectors, similarity, engine facts    |

`src/lib/route.ts` routes by path over `pushState` and leaves the hash for share links: `#c=` for
chat, `#r=` for the other two playgrounds. `?model=` selects a model in any playground. The
dashboard's adapter list uses it to open a generative adapter in the chat playground and an
embedding adapter in the embeddings playground.

Records are discriminated on `event`, never on `schema_version`, so a log written by an older
schema still replays: fields a later schema added are declared optional and read as absent.

## Model output

The chat playground renders replies with comark (`comark`, `@comark/react`) and typesets math with
its KaTeX plugin (`@comark/plugin-katex`, `katex`). Model output is untrusted text, so
`chat/Markdown.tsx` renders plain Markdown only:

- comark's default plugins are off: no component syntax, attributes, frontmatter, raw HTML, or
  linkify. HTML in a reply shows as text.
- A link is clickable only when its target is an absolute `http:`, `https:`, or `mailto:` URL. It
  opens in a new tab with `rel="noopener noreferrer"`. Any other link shows as its label.
- The playground never fetches an image from model output. An image shows as `[image: alt]`, linked
  to its URL under the same rule as links.

While a reply streams, `chat/markdown-blocks.ts` splits it into blocks so that each chunk re-parses
only the last one, and closes what the unfinished tail leaves open: a half-written link shows as its
label and a half-written image gets no source. An open code fence shows as written. Only an open
display-math block waits for its closing `$$`.

## Conventions worth preserving

**Interval averages and snapshots are drawn differently.** A throughput sample is an average over
its whole `interval_seconds`, so it is drawn as a band filling that interval. The scheduler's
running and waiting counts are read at the instant the report is emitted, so they are drawn as
points. Using a band for them would assert an occupancy that was never measured.

**Reporting intervals are irregular.** The engine suppresses intervals with no activity and folds
the skipped time into the next sample, so series are plotted against real wall-clock time. Plotting
against sample index would compress an idle gap into a straight line.

**`derive.ts` has an oracle.** Its aggregations are a port of the maintainer `cache_health.py`
script: same nearest-rank percentile rule, same denominators, same partitioning of misses and
restore failures. `derive.test.ts` pins the agreement so the dashboard and the script cannot report
different numbers for the same log.

**Terminology lives in `glossary.ts`.** Panels reference entries by key rather than inlining prose,
so a reading and its explanation cannot drift apart.

**The palette is duplicated deliberately.** ECharts renders to canvas and cannot resolve `var()`,
so `palette.ts` mirrors the CSS custom properties in `styles/foundation.css`. Changing a colour
means changing both.
