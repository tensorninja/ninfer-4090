// What the engine did for one playground run.
//
// A TypeSafe run sends its own `x-typesafe-request-id`; a chat, OpenAI Decisions or Embeddings run
// reads the `x-request-id` the server returns. The run's `*_start` and `*_done` or `*_error`
// records on /events carry that id as `x_request_id`, so a run is joined to its records without
// guessing by time or content. The stream is lossy by design (a reconnect drops what it missed)
// and a request refused while it was being prepared is never logged, so the join says which of
// those happened rather than showing nothing.

import type { ConnectionState, EngineState } from '../lib/engine-client'
import type {
  DecisionDoneRecord,
  DecisionErrorRecord,
  DecisionStartRecord,
  EmbeddingDoneRecord,
  EmbeddingErrorRecord,
  EmbeddingStartRecord,
  RequestDoneRecord,
  RequestErrorRecord,
  RequestStartRecord,
  SystemOneSurface,
} from '../lib/records'

/** The slices of the engine state a run is joined against. */
export interface EngineView {
  connection: ConnectionState
  source: 'live' | 'file'
  decisions: DecisionDoneRecord[]
  activeDecisions: DecisionStartRecord[]
  decisionErrors: DecisionErrorRecord[]
  /** What the loaded target publishes about its decisions; fields are absent when unknown. */
  target: DecisionTarget
}

/** The System One surface fields that qualify a decision: the target, its KV codec and limit. */
export type DecisionTarget = Pick<SystemOneSurface, 'target' | 'kv_cache' | 'max_state_tokens'>

/**
 * A uuid4 as 32 hex digits, the form the server generates. crypto.randomUUID exists only in secure
 * contexts, and the playground is usually opened over plain HTTP on a LAN address.
 */
export function requestId(): string {
  const bytes = new Uint8Array(16)
  crypto.getRandomValues(bytes)
  bytes[6] = (bytes[6]! & 0x0f) | 0x40
  bytes[8] = (bytes[8]! & 0x3f) | 0x80
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

/** How long a finished run waits for its record before saying it did not arrive. */
export const RECORD_GRACE_MS = 2000

/** What a run's records say, for one request kind's done, error and start records. */
export type RunFacts<Done, Failed, Start> =
  | { kind: 'done'; record: Done }
  | { kind: 'error'; record: Failed }
  /** In flight: submitted to the engine (`start`) or not yet. */
  | { kind: 'running'; start?: Start }
  /** Answered; its record may still be on the way. */
  | { kind: 'waiting'; start?: Start }
  /** Refused with no record: the server turned it away while preparing it. */
  | { kind: 'rejected' }
  /** Answered, but its record never arrived: the stream dropped it. */
  | { kind: 'missing'; start?: Start }
  /** The dashboard is not on the live stream, so no record can arrive. */
  | { kind: 'offline'; replay: boolean }
  /** No response at all. */
  | { kind: 'unreached' }

export type Facts = RunFacts<DecisionDoneRecord, DecisionErrorRecord, DecisionStartRecord>
export type EmbeddingFacts = RunFacts<
  EmbeddingDoneRecord,
  EmbeddingErrorRecord,
  EmbeddingStartRecord
>

export interface RunRef<Final = DecisionDoneRecord | DecisionErrorRecord> {
  id: string
  finished: boolean
  /** A 2xx status. */
  ok: boolean
  net: boolean
  /** performance.now() when the response arrived. */
  doneAt: number
  /** The final record, once seen, so it outlives the dashboard's bounded record window. */
  pinned?: Final
}

interface Keyed {
  request: { x_request_id: string }
}

/** One request kind's records in the engine state, with the stream's connection. */
export interface RecordFeed<Done extends Keyed, Failed extends Keyed, Start extends Keyed> {
  connection: ConnectionState
  source: 'live' | 'file'
  done: readonly Done[]
  errors: readonly Failed[]
  active: readonly Start[]
}

/** The slices of the engine state an embeddings run is joined against. */
export type EmbeddingEngineView = RecordFeed<
  EmbeddingDoneRecord,
  EmbeddingErrorRecord,
  EmbeddingStartRecord
>

const byId = <T extends Keyed>(records: readonly T[], id: string) => {
  for (let j = records.length - 1; j >= 0; j--) {
    if (records[j]!.request.x_request_id === id) return records[j]
  }
  return undefined
}

const decisionFeed = (view: EngineView) => ({
  connection: view.connection,
  source: view.source,
  done: view.decisions,
  errors: view.decisionErrors,
  active: view.activeDecisions,
})

export type ChatEngineView = RecordFeed<RequestDoneRecord, RequestErrorRecord, RequestStartRecord>
export type ChatRunRef = RunRef<RequestDoneRecord | RequestErrorRecord>
export const chatFeed = (state: EngineState): ChatEngineView => ({
  connection: state.connection,
  source: state.source,
  done: state.requests,
  errors: state.requestErrors,
  active: state.requestStarts,
})

/** The final record for `id` in a record feed, if it has arrived. */
export function finalOf<Done extends Keyed, Failed extends Keyed, Start extends Keyed>(
  feed: RecordFeed<Done, Failed, Start>,
  id: string,
): Done | Failed | undefined {
  return byId(feed.done, id) ?? byId(feed.errors, id)
}

/** The final record for `id` in the engine state, if it has arrived. */
export function finalRecord(
  view: EngineView,
  id: string,
): DecisionDoneRecord | DecisionErrorRecord | undefined {
  return finalOf(decisionFeed(view), id)
}

/** Joins a run to its records in one request kind's feed. */
export function joinFacts<
  Done extends Keyed & { event: string },
  Failed extends Keyed & { event: string },
  Start extends Keyed,
>(
  run: RunRef<Done | Failed>,
  feed: RecordFeed<Done, Failed, Start>,
  now: number,
): RunFacts<Done, Failed, Start> {
  // An OpenAI run learns its id from the response headers, so it has none while in flight.
  const record = run.pinned ?? (run.id ? finalOf(feed, run.id) : undefined)
  if (record)
    return record.event.endsWith('_done')
      ? { kind: 'done', record: record as Done }
      : { kind: 'error', record: record as Failed }
  if (run.net) return { kind: 'unreached' }
  const live = feed.source === 'live' && feed.connection === 'live'
  const start = run.id ? byId(feed.active, run.id) : undefined
  if (!run.finished)
    return live || start
      ? { kind: 'running', start }
      : { kind: 'offline', replay: feed.source === 'file' }
  if (!live) return { kind: 'offline', replay: feed.source === 'file' }
  if (now - run.doneAt < RECORD_GRACE_MS) return { kind: 'waiting', start }
  return run.ok || start ? { kind: 'missing', start } : { kind: 'rejected' }
}

export function engineFacts(run: RunRef, view: EngineView, now: number): Facts {
  return joinFacts(run, decisionFeed(view), now)
}
