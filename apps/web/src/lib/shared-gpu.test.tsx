import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { renderToStaticMarkup } from 'react-dom/server'
import { SharedGpuPanel } from '../panels/SharedGpuPanel'
import { EngineClient, initialEngineState } from './engine-client'
import telemetryJson from './fixtures/telemetry.json'
import { parseRecordLine } from './records'
import { phaseIntervals, summarizeSharing } from './shared-gpu'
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
  expect(summary.cold).toEqual({ count: 100, p50: 52, p90: 92 })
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
