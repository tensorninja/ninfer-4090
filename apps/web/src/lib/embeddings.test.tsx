// Embedding awareness of the dashboard and playground, checked against payloads captured from a
// live ninfer-serve (schema 28, qwen3.8-27b with qwen3.8-27b-embedding-1 and decision adapters):
// fixtures/serve-schema28.jsonl holds real request-log lines, fixtures/telemetry.json one GET
// /telemetry snapshot and fixtures/models.json one GET /v1/models body.

import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { renderToStaticMarkup } from 'react-dom/server'

import { AdaptersPanel } from '../panels/AdaptersPanel'
import { embeddingDetail, EmbeddingsPanel } from '../panels/EmbeddingsPanel'
import { Headline } from '../panels/Headline'
import { SlotsPanel } from '../panels/SlotsPanel'
import { joinFacts, type EmbeddingEngineView } from '../playground/engine'
import { EmbeddingFacts } from '../playground/embeddings/EmbeddingFacts'
import { withModel } from '../playground/embeddings/EmbeddingsPlayground'
import { parseCatalog, parseEmbeddingCatalog } from '../playground/models'
import {
  adapterPool,
  decisionCounts,
  decisionPhases,
  embeddingCounts,
  embeddingPhases,
  summarizeDecisions,
  summarizeEmbeddings,
  summarizeEmbeddingsByAdapter,
  summarizeRequests,
} from './derive'
import { EngineClient, type EngineState } from './engine-client'
import models from './fixtures/models.json'
import telemetryJson from './fixtures/telemetry.json'
import {
  parseRecordLine,
  type EmbeddingDoneRecord,
  type EmbeddingErrorRecord,
  type EmbeddingStartRecord,
  type EngineRecord,
} from './records'
import type { Telemetry } from './telemetry'

const LOG = readFileSync(new URL('./fixtures/serve-schema28.jsonl', import.meta.url), 'utf8')
const telemetry = telemetryJson as unknown as Telemetry
const ADAPTER = 'qwen3.8-27b-embedding-1'

const records = LOG.split('\n')
  .map(parseRecordLine)
  .filter((record): record is EngineRecord => record !== null)
const ofEvent = <E extends EngineRecord['event']>(event: E) =>
  records.filter((record): record is Extract<EngineRecord, { event: E }> => record.event === event)
const done = ofEvent('embedding_done')
const errors = ofEvent('embedding_error')
const starts = ofEvent('embedding_start')
const textRun = done.find((record) => record.request.images === 0)!
const imageRun = done.find((record) => record.request.images > 0)!

function replay(): EngineState {
  let state: EngineState | null = null
  new EngineClient((next) => (state = next)).loadFile('serve.jsonl', LOG)
  return state!
}

test('captured embedding, chat and throughput records parse; replay keeps embeddings of the last instance', () => {
  expect(ofEvent('server_start').length).toBe(1)
  expect(starts.length).toBe(3)
  expect(done.length).toBe(2)
  expect(errors.length).toBe(1)
  expect(ofEvent('throughput').length).toBe(3)
  expect(ofEvent('request_start').length).toBe(1)
  expect(ofEvent('request_done').length).toBe(1)

  const state = replay()
  expect(state.connection).toBe('replay')
  expect(state.embeddings.map((record) => record.request.request_id)).toEqual([1, 9])
  expect(state.embeddingErrors.map((record) => record.error.status)).toEqual([499])
  // The chat lines come from an earlier server instance in the same file and are not mixed in.
  expect(state.requests.length).toBe(0)
})

test('an embedding record whose layout does not add up is rejected', () => {
  const line = (record: object) => parseRecordLine(JSON.stringify(record))
  expect(line(imageRun)).toEqual(imageRun)
  for (const malformed of [
    { ...textRun, request: { ...textRun.request, input_tokens: 1 } },
    { ...textRun, request: { ...textRun.request, vision_tokens: 64 } },
    { ...textRun, request: { ...textRun.request, encoded_images: 1 } },
    { ...textRun, request: { ...textRun.request, items: undefined } },
    { ...textRun, timings_seconds: { ...textRun.timings_seconds, vision: 0.01 } },
    { ...textRun, timings_seconds: { ...textRun.timings_seconds, item: undefined } },
  ])
    expect(line(malformed)).toBeNull()
})

test('real image decisions whose vision lies in the branch passes are kept, with phases as logged', () => {
  const lines = LOG.split('\n').filter((line) => line.includes('"event":"decision_done"'))
  expect(lines.length).toBe(4)
  const decisions = ofEvent('decision_done')
  expect(decisions.map((record) => record.request.request_id)).toEqual([13, 14, 15, 16])
  expect(replay().decisions.map((record) => record.request.request_id)).toEqual([13, 14, 15, 16])

  // A restored image state prefills nothing; its question images are encoded in the branches.
  const restored = decisions.find((record) => record.request.request_id === 14)!
  expect(restored.timings_seconds.state).toBe(0)
  expect(restored.timings_seconds.vision).toBeGreaterThan(0)
  expect(decisionPhases(restored)).toEqual({
    wait: restored.timings_seconds.queue - restored.timings_seconds.restore,
    restore: restored.timings_seconds.restore,
    state: 0,
    branch: restored.timings_seconds.branch,
    vision: restored.timings_seconds.vision ?? 0,
  })

  const summary = summarizeDecisions(decisions)
  expect(summary.images).toBe(9)
  const { vision, ...parts } = summary.phaseShare
  expect(vision).toBeGreaterThan(0)
  expect(Object.values(parts).reduce((total, value) => total + value, 0)).toBeCloseTo(1)

  const line = (record: object) => parseRecordLine(JSON.stringify(record))
  const { state, branch } = restored.timings_seconds
  const at = (seconds: number) => ({
    ...restored,
    timings_seconds: { ...restored.timings_seconds, vision: seconds },
  })
  expect(line(at(state + branch))).not.toBeNull()
  expect(line(at(state + branch + 0.01))).toBeNull()
  // An embedding's image encoding is part of its item passes and cannot exceed them.
  const embedding = {
    ...imageRun,
    timings_seconds: { ...imageRun.timings_seconds, vision: imageRun.timings_seconds.item + 0.01 },
  }
  expect(line(embedding)).toBeNull()
})

test('embedding phases carve image encoding out of item time and summaries pool real records', () => {
  const timings = imageRun.timings_seconds
  expect(embeddingPhases(imageRun)).toEqual({
    wait: timings.queue,
    state: timings.state,
    vision: timings.vision,
    item: timings.item - timings.vision,
  })
  const summary = summarizeEmbeddings(done)
  expect(summary.count).toBe(2)
  expect(summary.items).toBe(5)
  expect(summary.images).toBe(2)
  expect(summary.visionTokens).toBe(128)
  expect(summary.stateTokens).toBe(36)
  expect(summary.itemTokens).toBe(170)
  expect(summary.itemPasses).toBe(2)
  expect(summary.byDimensions).toEqual({ '256': 1, '4096': 1 })
  // Latency is execution: admission to the vectors.
  expect(summary.latency.max).toBe(imageRun.timings_seconds.execution)
  const engine = done.reduce((t, r) => t + r.timings_seconds.queue + r.timings_seconds.execution, 0)
  const vision = textRun.timings_seconds.vision + imageRun.timings_seconds.vision
  expect(summary.phaseShare.vision).toBeCloseTo(vision / engine, 12)
  expect(summary.stateTokensPerSecond).toBeCloseTo(
    36 / (textRun.timings_seconds.state + imageRun.timings_seconds.state),
    9,
  )
  expect(summary.itemTokensPerSecond).toBeCloseTo(
    170 / (textRun.timings_seconds.item + imageRun.timings_seconds.item),
    9,
  )
  expect(summarizeEmbeddingsByAdapter(done).map((entry) => entry.name)).toEqual([ADAPTER])
  expect(summarizeEmbeddings([]).itemTokensPerSecond).toBeNull()
})

test('live embedding counts come from /telemetry; a replay counts records and errors by adapter', () => {
  const live = embeddingCounts(telemetry.embeddings, done, errors)
  expect(live.count).toBe(198)
  expect(live.items).toBe(11_764)
  expect(live.errors).toBe(1)
  expect(live.window).toBe(2)
  expect(live.byAdapter.get(ADAPTER)).toEqual({ embeddings: 198, items: 11_764, errors: 1 })

  const offline = embeddingCounts(undefined, done, errors)
  expect(offline.count).toBe(2)
  expect(offline.items).toBe(5)
  expect(offline.inputTokens).toBe(206)
  expect(offline.byAdapter.get(ADAPTER)).toEqual({ embeddings: 2, items: 5, errors: 1 })
})

test('the pool reports an embedding adapter with its widths and default instruction', () => {
  const pool = adapterPool(telemetry.adapters)
  const entry = pool.find((candidate) => candidate.name === ADAPTER)!
  expect(entry.kind).toBe('embedding')
  expect(entry.modelId).toBe(ADAPTER)
  expect(entry.embedding).toEqual({
    dimensions: 4096,
    widths: [64, 128, 256, 512, 1024, 2048, 4096],
    maxItemTokens: 8192,
    defaultInstruction: 'Represent this document for retrieval.',
  })
  expect(pool.filter((candidate) => candidate.embedding !== null).length).toBe(1)
  // The server_start record carries the same pool, so a replay names the adapter too.
  expect(adapterPool(replay().serverStart?.adapters).find((e) => e.name === ADAPTER)?.kind).toBe(
    'embedding',
  )
})

test('model pickers offer embedding adapters only for embeddings and decision adapters only for decisions', () => {
  const embeddingModels = parseEmbeddingCatalog(models).map((model) => model.id)
  expect(embeddingModels).toEqual([ADAPTER])
  const decisionModels = parseCatalog(models, 'openai').map((card) => card.name)
  expect(decisionModels).toEqual(['qwen3.8-27b-decision-1', 'qwen3.8-27b-decision-2'])
})

test('the dashboard shows embeddings in the headline, their panel, the slots and the adapter bank', () => {
  const pool = adapterPool(telemetry.adapters)
  const summary = summarizeEmbeddings(done)
  const counts = embeddingCounts(telemetry.embeddings, done, errors)

  const headline = renderToStaticMarkup(
    <Headline
      telemetry={telemetry}
      records={ofEvent('throughput')}
      summary={summarizeRequests([])}
      decisions={summarizeDecisions([])}
      decisionCounts={decisionCounts(undefined, [], [])}
      systemOne
      embeddings={summary}
      embeddingCounts={counts}
      embeddingsServed
      engine={undefined}
    />,
  )
  expect(headline).toContain('embedding p50')
  expect(headline).toContain('>198<')

  const panel = renderToStaticMarkup(
    <EmbeddingsPanel
      embeddings={done}
      summary={summary}
      counts={counts}
      active={[]}
      errors={errors}
      pool={pool}
      replay={false}
    />,
  )
  expect(panel).toContain('Embeddings')
  expect(panel).toContain('1 model ·')
  expect(panel).toContain('4,096')
  expect(panel).toContain('11.8k')
  expect(panel).toContain('2 passes · widths 256 ×1, 4096 ×1')
  expect(panel).toContain('last 2')
  expect(panel).toContain('embedding was cancelled before it completed')
  const detail = embeddingDetail(imageRun)
  expect(detail).toContain(imageRun.request.x_request_id)
  expect(detail).toContain('4 items at 4,096 dimensions')
  expect(detail).toContain('2 images (2 encoded) · 128 vision tokens')
  expect(detail).toContain('items 156 tokens in 1 pass\n')

  const empty = renderToStaticMarkup(
    <EmbeddingsPanel
      embeddings={[]}
      summary={summarizeEmbeddings([])}
      counts={embeddingCounts(undefined, [], [])}
      active={[]}
      errors={[]}
      pool={pool.filter((entry) => entry.kind !== 'embedding')}
      replay={false}
    />,
  )
  expect(empty).toContain('no embedding adapter in the pool')

  const slots = renderToStaticMarkup(
    <SlotsPanel slots={telemetry.slots} maxContext={262_144} replay={false} />,
  )
  expect(slots).toContain(`embeddings · ${ADAPTER}`)
  expect(slots).toContain('1 busy of 3 · 0 chat · 0 System One · 1 embedding')

  const bank = renderToStaticMarkup(
    <AdaptersPanel
      inventory={telemetry.adapters}
      bank={telemetry.adapters}
      pool={pool}
      binding={telemetry.systemone.binding}
      requests={[]}
      decisions={[]}
      decisionCounts={decisionCounts(telemetry.decisions, [], [])}
      embeddings={done}
      embeddingCounts={counts}
      records={[]}
    />,
  )
  expect(bank).toContain('64–4096')
  expect(bank).toContain(`href="/playground/embeddings?model=${ADAPTER}"`)
})

test('an embeddings run joins its records by x-request-id, as a decision run does', () => {
  const feed: EmbeddingEngineView = {
    connection: 'live',
    source: 'live',
    done,
    errors,
    active: starts.filter((start) => start.request.request_id === 202),
  }
  const finished = (id: string, ok = true) => ({ id, finished: true, ok, net: false, doneAt: 0 })

  const answered = joinFacts(finished(imageRun.request.x_request_id), feed, 0)
  expect(answered).toEqual({ kind: 'done', record: imageRun })
  const failed = joinFacts(finished(errors[0]!.request.x_request_id, false), feed, 0)
  expect(failed.kind).toBe('error')
  // In flight before the response names the id, and while the engine still holds it.
  expect(joinFacts({ ...finished(''), finished: false }, feed, 0).kind).toBe('running')
  expect(
    joinFacts({ ...finished(errors[0]!.request.x_request_id), finished: false }, { ...feed, errors: [] }, 0),
  ).toEqual({ kind: 'running', start: feed.active[0] as EmbeddingStartRecord })
  // Answered but the record never came, or refused while it was prepared.
  expect(joinFacts(finished('req_unknown'), feed, 10_000).kind).toBe('missing')
  expect(joinFacts(finished('req_unknown', false), feed, 10_000).kind).toBe('rejected')
  expect(joinFacts(finished('req_unknown'), { ...feed, source: 'file' }, 0)).toEqual({
    kind: 'offline',
    replay: true,
  })

  const html = renderToStaticMarkup(
    <EmbeddingFacts facts={answered as { kind: 'done'; record: EmbeddingDoneRecord }} onGoLive={() => {}} />,
  )
  expect(html).toContain('lane 1')
  expect(html).toContain('4 vectors of 4,096 dimensions')
  expect(html).toContain('2 images (2 encoded)')
  const error = renderToStaticMarkup(
    <EmbeddingFacts
      facts={failed as { kind: 'error'; record: EmbeddingErrorRecord }}
      onGoLive={() => {}}
    />,
  )
  expect(error).toContain('HTTP 499')
})

test('opening the playground with a model keeps the items and resets the width', () => {
  const draft = {
    text: JSON.stringify({ model: 'other', input: ['a', 'b'], dimensions: 64 }),
    mode: 'items' as const,
    preset: '',
  }
  const switched = JSON.parse(withModel(draft, ADAPTER).text)
  expect(switched).toEqual({ model: ADAPTER, input: ['a', 'b'] })
  expect(withModel({ ...draft, text: '{' }, ADAPTER).text).toContain(ADAPTER)
})
