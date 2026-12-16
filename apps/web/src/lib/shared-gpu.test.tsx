import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { renderToStaticMarkup } from 'react-dom/server'
import { SharedGpuPanel } from '../panels/SharedGpuPanel'
import { TrainingJobPanel } from '../panels/TrainingJobPanel'
import { EngineClient, initialEngineState } from './engine-client'
import telemetryJson from './fixtures/telemetry.json'
import { parseRecordLine } from './records'
import { phaseIntervals, summarizeSharing, swapRows } from './shared-gpu'
import type { Telemetry } from './telemetry'

const log = readFileSync(new URL('./fixtures/serve-schema28.jsonl', import.meta.url), 'utf8')
const records = log.split('\n').map(parseRecordLine)
const chat = records.find((r) => r?.event === 'request_done')!
const decision = records.find((r) => r?.event === 'decision_done')!
const error = records.find((r) => r?.event === 'embedding_error')!

test('rank the admission wait, not FIFO, and keep each split from the same request', () => {
  const requests = Array.from({ length: 100 }, (_, i) => ({
    ...chat,
    schema_version: 30,
    cold: true,
    request: { ...chat.request, request_id: i },
    timings_seconds: {
      ...chat.timings_seconds,
      ttft: i + 2,
      suspended_wait: i + 1,
      suspended_wait_pass: i,
      suspended_wait_resume: 1,
      queue: 200 - 2 * i,
    },
  }))
  const summary = summarizeSharing([
    ...requests,
    requests[0]!,
    {
      ...decision,
      cold: false,
      timings_seconds: { ...decision.timings_seconds, suspended_wait: 0, queue: 500 },
    },
  ])
  expect(summary.count).toBe(101)
  expect(summary.waited).toBe(100)
  expect(summary.p50).toEqual({ wait: 51, pass: 50, resume: 1, queue: 100 })
  expect(summary.p90?.wait).toBe(91)
  expect(summary.p99?.wait).toBe(100)
  expect(summary.cold).toMatchObject({ count: 100, p50: 52, p90: 92 })
})

test('cold cache totals and mean prefill delta exclude duplicate replay', () => {
  const chats = (['l2', 'none', 'l3', 'l1'] as const).map((source, i) => ({
    ...chat,
    cold: i < 3,
    request: { ...chat.request, request_id: i },
    result: { ...chat.result, computed_prefill_tokens: i === 1 ? 8000 : 100 },
    timings_seconds: { ...chat.timings_seconds, prefill: i === 3 ? 0.1 : 0.4 },
    continuation_cache: { ...chat.continuation_cache, source, restored_tokens: i === 1 ? 0 : 500 },
  }))
  const s = summarizeSharing([...chats, ...chats])
  expect(s.cold.cache).toMatchObject({ l2: 1, none: 1, l3: 1, restored: 1000, computed: 8200 })
  expect(s.warm.cache.l1).toBe(1)
  expect(s.extraPrefill).toBeCloseTo(0.3)
  expect(summarizeSharing(chats.slice(0, 2)).extraPrefill).toBeNull()
})

test('training panel draws a snapshot without SSE and distinguishes published from loaded', () => {
  const html = renderToStaticMarkup(
    <TrainingJobPanel
      owner={{
        job: 'job-x',
        phase: 'train',
        mode: 'resident',
        step: 4,
        steps: 8,
        loss: [
          { name: 'fit', label: 'Data fit', value: 2 },
          { name: 'penalty', label: 'Weight penalty', value: 1 },
          { name: 'untracked', value: null },
        ],
        history: {
          columns: ['step', 'extra', 'penalty', 'fit', 'tokens_per_second'],
          rows: [
            [3, 0, 2, 1, 55],
            [4, 0, 1, 2, 60],
          ],
        },
        adapter: {
          name: 'job-x',
          pending: true,
          converting: true,
          published_step: 4,
          published_unix_ms: 42,
          reloaded_step: 2,
          fingerprint: 'abc123',
          last_error: null,
        },
      }}
    />,
  )
  expect(html.match(/<svg/g)).toHaveLength(2)
  expect(html.indexOf('Data fit')).toBeLessThan(html.indexOf('Weight penalty'))
  expect(html).toContain('untracked')
  expect(html).toContain('resident experts')
  for (const field of [
    'Published step 4',
    'Reloaded step 2',
    'abc123',
    'converting',
    'Waiting for reload',
  ])
    expect(html).toContain(field)
})

test('host memory warning starts strictly below 6 GiB', () => {
  function render(host: number | null) {
    const telemetry: Telemetry = {
      ...(telemetryJson as unknown as Telemetry),
      owner: {
        kind: 'trainer',
        updated_unix_ms: 1,
        memory: {
          host_available_bytes: host,
          train: { device_free_min_bytes: null, torch_reserved_bytes: null },
          serve: { device_free_min_bytes: null, torch_reserved_before_resume_bytes: null },
        },
      },
    }
    return renderToStaticMarkup(<SharedGpuPanel state={{ ...initialEngineState, telemetry }} />)
  }
  expect(render(6 * 2 ** 30 - 1)).toContain('stat--warning')
  expect(render(6 * 2 ** 30)).not.toContain('stat--warning')
  expect(render(null)).not.toContain('stat--warning')
})

test('include protocol failures in wait counts but only classified chat completions in TTFT', () => {
  const timeout = {
    ...error,
    cold: true,
    error: { ...error.error, status: 503, reason: 'suspended_timeout' },
    timings_seconds: { suspended_wait: 12, suspended_wait_pass: 12, suspended_wait_resume: 0 },
  }
  const warm = [1, 2, 3, 4].map((ttft) => ({
    ...chat,
    cold: false,
    request: { ...chat.request, request_id: ttft },
    timings_seconds: { ...chat.timings_seconds, ttft },
  }))
  const result = summarizeSharing([
    ...warm,
    timeout,
    {
      ...decision,
      cold: true,
      timings_seconds: { ...decision.timings_seconds, suspended_wait: 3 },
    },
    {
      ...timeout,
      request: { ...error.request, request_id: 9999 },
      error: { ...timeout.error, reason: 'overload' },
      timings_seconds: undefined,
    },
  ])
  expect(result).toMatchObject({
    count: 7,
    waited: 2,
    timeouts: 1,
    cold: { count: 0 },
    warm: { count: 4, p50: 3, p90: 4 },
  })
  expect(summarizeSharing([chat])).toMatchObject({
    waited: 0,
    warm: { count: 0 },
    cold: { count: 0 },
  })
})

test('slice a replayed transition history, including the leading phase and current tail', () => {
  const base = {
    schema_version: 30,
    server_instance_id: 'shared',
    waiters: 1,
    resumes: 0,
    transition_seconds: 0,
  }
  const lines = [
    {
      event: 'engine_state',
      timestamp_unix_ms: 5000,
      previous: 'suspended',
      previous_seconds: 4,
      state: 'resuming',
    },
    { event: 'request_start', timestamp_unix_ms: 5200, request: chat.request },
    { event: 'decision_start', timestamp_unix_ms: 5300, request: decision.request },
    { event: 'embedding_start', timestamp_unix_ms: 5400, request: error.request },
    {
      event: 'engine_state',
      timestamp_unix_ms: 6000,
      previous: 'resuming',
      previous_seconds: 1,
      state: 'serving',
    },
    { event: 'owner', timestamp_unix_ms: 6200, status: { kind: 'trainer', phase: 'serve' } },
  ]
    .map((r) => JSON.stringify({ ...base, ...r }))
    .join('\n')
  let state = initialEngineState
  new EngineClient((next) => (state = next)).loadFile('shared.jsonl', lines)
  expect(state.arrivals).toEqual([5200, 5300, 5400])
  expect(state.owner?.status.phase).toBe('serve')
  const drain = { ...state.transitions[0]!, state: 'suspended' as const, transition_seconds: 0.7 }
  const rows = swapRows([...state.transitions, drain, drain], {
    last: { resume: 3, restore: 0, offload: 0, yield_latency: 3 },
    recent: { resume: [1, 2, 3], restore: [], offload: [], yield_latency: [] },
  })
  expect(rows.find((r) => r.label === 'Resume')).toMatchObject({ count: 3, p50: 2, p90: 3, p99: 3 })
  expect(rows.find((r) => r.label === 'Engine drain')).toMatchObject({ count: 1, p50: 0.7 })
  expect(rows.find((r) => r.label === 'Engine rebuild')?.count).toBe(1)
  expect(renderToStaticMarkup(<SharedGpuPanel state={state} />)).toBe('')
  const telemetry: Telemetry = {
    ...(telemetryJson as unknown as Telemetry),
    server_instance_id: 'shared',
    timestamp_unix_ms: 8000,
    uptime_seconds: 8,
    owner: { kind: 'trainer', phase: 'serve', idle_left_seconds: 42, updated_unix_ms: 7900 },
  }
  const html = renderToStaticMarkup(
    <SharedGpuPanel state={{ ...state, source: 'live', telemetry }} />,
  )
  expect(html).toContain('Shared GPU')
  expect(html).toContain('42.0s')
  expect(html).toContain('resuming · 1.00s')
  expect(phaseIntervals(state.transitions, 2000, 8000)).toEqual([
    { state: 'suspended', start: 2000, end: 5000 },
    { state: 'resuming', start: 5000, end: 6000 },
    { state: 'serving', start: 6000, end: 8000 },
  ])
  const snapshot = {
    state: 'suspended' as const,
    state_since_unix_ms: 7500,
    in_flight: 0,
    pending: 0,
    resumes: 1,
    seconds_since_last_finish: null,
  }
  expect(phaseIntervals(state.transitions, 6000, 8000, snapshot)).toEqual([
    { state: 'suspended', start: 7500, end: 8000 },
  ])
  expect(phaseIntervals([], 6000, 8000, snapshot)).toEqual([
    { state: 'suspended', start: 7500, end: 8000 },
  ])
})
