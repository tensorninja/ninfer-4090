// What the engine did for the generation a column ran: the phase split, prompt reuse, speculation,
// the sampler it resolved and how it finished, from the run's own request records. See
// ../engine.ts for how a run finds them.

import { REQUEST_PHASES, RequestWaterfall, SOURCE_HINT } from '../../components/request'
import { SOURCE_COLOR } from '../../lib/derive'
import { bytes, count, percent, rate, seconds } from '../../lib/format'
import { cssVar } from '../../lib/palette'
import type { RequestContext, RequestDoneRecord } from '../../lib/records'
import type { ChatEngineView, RunFacts } from '../engine'
import { FactsFrame, runStatus, type FactsTone } from '../EngineFacts'

export type ChatRunFacts = RunFacts<
  ChatEngineView['done'][number],
  ChatEngineView['errors'][number],
  ChatEngineView['active'][number]
>

const FINISH_HINT: Record<string, string> = {
  repetition_cycle:
    'The repetition guard stopped the output after it caught the model repeating the same cycle of tokens.',
  length: 'The output reached its token limit or the lane ran out of KV pages.',
  stop_token: 'The model emitted an end-of-turn token.',
  stop_string: 'A stop string matched; it is not part of the output.',
  tool_calls: 'The model ended its turn with tool calls.',
}

const plural = (n: number, word: string) => `${count(n)} ${word}${n === 1 ? '' : 's'}`
// The engine stores sampler values as FP32 and the record widens them (0.7 -> 0.699999988...);
// six significant digits print the value that was set.
const fp32 = (v: number) => +v.toPrecision(6)

function Sampler({
  request,
  onPinSeed,
}: {
  request: RequestContext
  /** Absent when the column cannot set a seed (Responses). */
  onPinSeed?: () => void
}) {
  const s = request.sampling
  return (
    <>
      <dt>sampler</dt>
      <dd>
        {s ? (
          <>
            temperature {fp32(s.temperature)} · top_p {fp32(s.top_p)} · top_k {s.top_k} · min_p{' '}
            {fp32(s.min_p)}
            {s.presence_penalty || s.frequency_penalty
              ? ` · presence ${fp32(s.presence_penalty)} · frequency ${fp32(s.frequency_penalty)}`
              : ''}
          </>
        ) : (
          'not in this record (schema before 28)'
        )}
      </dd>
      {s ? (
        <>
          <dt>seed</dt>
          <dd>
            <code>{String(s.seed)}</code>{' '}
            {onPinSeed ? (
              <button
                type="button"
                className="button chat-pin"
                title="Set this seed in the column so the next run repeats it"
                onClick={onPinSeed}
              >
                pin seed
              </button>
            ) : (
              <span title="Responses has no seed field">(Responses cannot pin it)</span>
            )}
          </dd>
        </>
      ) : null}
      <dt>output</dt>
      <dd>
        up to {plural(request.requested_output_tokens, 'token')}
        {request.requested_output_tokens_source === 'server_default' ? ' (server default)' : ''}
        {' · '}thinking {request.enable_thinking ? 'on' : 'off'}
        {request.preserve_thinking ? ' · preserved' : ''}
        {request.logprobs != null ? ` · logprobs top ${request.logprobs}` : ''}
        {request.tool_count ? ` · ${plural(request.tool_count, 'tool')}` : ''}
        {request.tool_choice ? ` (${request.tool_choice})` : ''}
      </dd>
      <dt>adapter</dt>
      <dd>{request.adapter || `base weights (${request.model})`}</dd>
    </>
  )
}

function Done({ record, onPinSeed }: { record: RequestDoneRecord; onPinSeed?: () => void }) {
  const { request, result, timings_seconds: t, continuation_cache: cache } = record
  const spec = record.speculative
  const source = cache.source
  return (
    <>
      <div className="pg-facts__phases">
        <RequestWaterfall record={record} height={6} />
        <div className="pg-facts__legend">
          {REQUEST_PHASES.map((phase) => (
            <span key={phase.key} title={phase.hint}>
              <i style={{ background: cssVar(phase.color) }} />
              {phase.key} {seconds(t[phase.key])}
            </span>
          ))}
          <span title="Time to first token, from receipt">ttft {seconds(t.ttft)}</span>
        </div>
      </div>
      <dl className="pg-facts__list">
        <dt>rates</dt>
        <dd>
          prefill{' '}
          {t.prefill > 0 ? `${rate(result.computed_prefill_tokens / t.prefill)} tok/s` : '—'} ·
          decode {t.decode > 0.01 ? `${rate(result.completion_tokens / t.decode)} tok/s` : '—'}
        </dd>
        <dt>prompt</dt>
        <dd>
          {plural(result.prompt_tokens, 'token')}: {count(result.prefix_cache_hit_tokens)} cached,{' '}
          {count(result.computed_prefill_tokens)} computed
        </dd>
        <dt>reuse</dt>
        <dd>
          <b
            style={{ color: cssVar(SOURCE_COLOR[source] ?? 'dim') }}
            title={SOURCE_HINT[source] ?? ''}
          >
            {source}
          </b>
          {source !== 'none'
            ? ` · restored ${count(cache.restored_tokens)} tokens (${bytes(cache.restored_bytes)})`
            : ''}
          {' · '}path {result.prefix_reuse_path}
          {cache.final_miss_reason && cache.final_miss_reason !== 'none'
            ? ` · miss ${cache.final_miss_reason}`
            : ''}
        </dd>
        <dt>output</dt>
        <dd>
          {plural(result.completion_tokens, 'token')} · finish{' '}
          <b title={FINISH_HINT[result.finish_reason]}>{result.finish_reason}</b>
          {result.tool_call_count ? ` · ${plural(result.tool_call_count, 'tool call')}` : ''}
          {result.tool_calls_incomplete ? ` (${result.tool_calls_incomplete} incomplete)` : ''}
          {result.tool_calls_invalid_arguments
            ? ` (${result.tool_calls_invalid_arguments} with invalid arguments)`
            : ''}
        </dd>
        {spec && spec.rounds > 0 ? (
          <>
            <dt>{spec.backend}</dt>
            <dd>
              {count(spec.accepted_tokens)}/{count(spec.drafted_tokens)} drafts accepted (
              {percent(spec.drafted_tokens ? spec.accepted_tokens / spec.drafted_tokens : 0)}) · per
              position {spec.accepted_per_position.map((n) => percent(n / spec.rounds)).join(' · ')}
            </dd>
          </>
        ) : null}
        <Sampler request={request} onPinSeed={onPinSeed} />
      </dl>
    </>
  )
}

export function ChatFacts({
  facts,
  onGoLive,
  onPinSeed,
  slot,
  streaming,
}: {
  facts: ChatRunFacts
  onGoLive: () => void
  onPinSeed?: () => void
  /** The lane the response named, for records that do not. */
  slot?: number
  /** Whether the run has streamed any output yet. */
  streaming?: boolean
}) {
  let body: React.ReactNode
  let tone: FactsTone
  let badge: string
  if (facts.kind === 'done') {
    const lane = facts.record.continuation_cache.admitted_lane ?? slot
    tone = facts.record.result.finish_reason === 'repetition_cycle' ? 'warning' : 'accent'
    badge = lane !== undefined && lane >= 0 ? `lane ${lane}` : 'done'
    body = <Done record={facts.record} onPinSeed={onPinSeed} />
  } else if (facts.kind === 'error') {
    tone = 'danger'
    badge = 'error'
    body = (
      <dl className="pg-facts__list">
        <dt>error</dt>
        <dd>{facts.record.error.message}</dd>
        <Sampler request={facts.record.request} onPinSeed={onPinSeed} />
      </dl>
    )
  } else if (facts.kind === 'running' && facts.start) {
    // request_start is logged when the server accepts the request, before its bounded FIFO, so
    // until output arrives the request may still be waiting for a lane.
    tone = 'warning'
    badge = streaming ? 'generating' : 'accepted'
    body = (
      <dl className="pg-facts__list">
        {streaming ? null : (
          <>
            <dt>state</dt>
            <dd>waiting for a lane or prefilling; the finished record shows the queue wait</dd>
          </>
        )}
        <Sampler request={facts.start.request} onPinSeed={onPinSeed} />
      </dl>
    )
  } else {
    const status = runStatus(facts, 'generation', onGoLive)
    tone = status.tone
    badge = status.badge
    body = status.body
  }
  return (
    <FactsFrame tone={tone} badge={badge} info="chatFacts">
      {body}
    </FactsFrame>
  )
}
