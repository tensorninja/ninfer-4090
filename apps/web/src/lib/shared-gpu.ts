import { percentile } from './derive'
import type { EngineRecord, EnginePhase, EngineStateRecord } from './records'
import type { EngineTelemetry } from './telemetry'

type Result = Extract<EngineRecord, { event: `${string}_done` | `${string}_error` }>

function ttft(values: number[]) {
  return { count: values.length, p50: percentile(values, 0.5), p90: percentile(values, 0.9) }
}

export function summarizeSharing(records: readonly Result[]) {
  const cold: number[] = []
  const warm: number[] = []
  const waits: { wait: number; pass?: number; resume?: number; queue?: number }[] = []
  let timeouts = 0
  const seen = new Set<string>()
  for (const record of records) {
    // Reconnecting /events can replay the tail of the same instance.
    const key = `${record.event}:${record.request.request_id}`
    if (seen.has(key)) continue
    seen.add(key)
    if (
      'error' in record &&
      record.error.status === 503 &&
      record.error.reason === 'suspended_timeout'
    )
      timeouts++
    if (record.event === 'request_done' && record.cold !== undefined) {
      const times = record.cold ? cold : warm
      times.push(record.timings_seconds.ttft)
    }
    const t = record.timings_seconds
    if (t?.suspended_wait && t.suspended_wait > 0) {
      waits.push({
        wait: t.suspended_wait,
        pass: t.suspended_wait_pass,
        resume: t.suspended_wait_resume,
        queue: t.queue,
      })
    }
  }
  // Use the dashboard's truncating rank, keeping the parts of that actual request together.
  // Queueing is shown alongside the wait but cannot by itself make a request cold.
  waits.sort((a, b) => a.wait - b.wait)
  const rank = (q: number) => waits[Math.trunc(waits.length * q)]
  return {
    count: seen.size,
    waited: waits.length,
    timeouts,
    cold: ttft(cold),
    warm: ttft(warm),
    p50: rank(0.5),
    p90: rank(0.9),
    p99: rank(0.99),
  }
}

export interface PhaseInterval {
  state: EnginePhase
  start: number
  end: number
}

/** Each transition closes a known interval, even if its opening fell outside the replay ring.
 * Leave gaps where history was lost rather than assuming an uninterrupted phase. */
export function phaseIntervals(
  records: readonly EngineStateRecord[],
  start: number,
  end: number,
  engine?: EngineTelemetry,
) {
  const intervals: PhaseInterval[] = []
  function add(state: EnginePhase, since: number, until: number) {
    const left = Math.max(start, since, intervals.at(-1)?.end ?? start)
    const right = Math.min(end, until)
    if (right > left) intervals.push({ state, start: left, end: right })
  }
  const ordered = [...records].sort((a, b) => a.timestamp_unix_ms - b.timestamp_unix_ms)
  for (const r of ordered) {
    const at = r.timestamp_unix_ms
    add(r.previous, at - Math.round(1000 * r.previous_seconds), at)
  }
  const last = ordered.at(-1)
  // A poll can either repair a missed transition or predate a newer SSE frame.
  if (
    engine?.state_since_unix_ms != null &&
    (!last || engine.state_since_unix_ms > last.timestamp_unix_ms)
  ) {
    add(engine.state, engine.state_since_unix_ms, end)
  } else if (last) {
    add(last.state, last.timestamp_unix_ms, end)
  }
  return intervals
}
