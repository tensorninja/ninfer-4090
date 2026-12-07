// What the engine did for the embedding request a run made: layout, item passes, the lane and the
// phase split, from the run's own records. See ../engine.ts for how a run finds them.

import { EMBEDDING_PHASES, EmbeddingWaterfall } from '../../components/embedding'
import { embeddingLatency, embeddingPhases } from '../../lib/derive'
import { count, rate, seconds } from '../../lib/format'
import { cssVar } from '../../lib/palette'
import type { EmbeddingContext, EmbeddingDoneRecord } from '../../lib/records'
import type { EmbeddingFacts as Facts } from '../engine'
import { FactsFrame, runStatus, type FactsTone } from '../EngineFacts'

const plural = (n: number, word: string, many = `${word}s`) =>
  `${count(n)} ${n === 1 ? word : many}`

function Layout({ request }: { request: EmbeddingContext }) {
  return (
    <>
      <dt>request</dt>
      <dd>
        {plural(request.items, 'item')} · {count(request.input_tokens)} input tokens ·{' '}
        {plural(request.images, 'image')} ({count(request.encoded_images)} encoded) ·{' '}
        {count(request.vision_tokens)} vision tokens
      </dd>
    </>
  )
}

function Phases({ record }: { record: EmbeddingDoneRecord }) {
  const phases = embeddingPhases(record)
  return (
    <div className="pg-facts__phases">
      <EmbeddingWaterfall record={record} height={6} />
      <div className="pg-facts__legend">
        {EMBEDDING_PHASES.map((phase) => (
          <span key={phase.key} title={phase.hint}>
            <i style={{ background: cssVar(phase.color) }} />
            {phase.label} {seconds(phases[phase.key])}
          </span>
        ))}
      </div>
    </div>
  )
}

export function EmbeddingFacts({ facts, onGoLive }: { facts: Facts; onGoLive: () => void }) {
  let body: React.ReactNode
  let tone: FactsTone
  let badge: string

  if (facts.kind === 'done') {
    const { request, result, timings_seconds: timings, rates } = facts.record
    tone = 'accent'
    badge = `lane ${result.slot}`
    body = (
      <>
        <Phases record={facts.record} />
        <dl className="pg-facts__list">
          <dt>state</dt>
          <dd>{plural(request.state_tokens, 'token')}, the instruction every item continues</dd>
          <dt>items</dt>
          <dd>
            {plural(request.item_tokens, 'token')} in {plural(result.item_passes, 'pass', 'passes')}
            {result.long_item_chunks > 0
              ? ` + ${plural(result.long_item_chunks, 'long-item chunk')}`
              : ''}{' '}
            · longest {count(request.longest_item)}
          </dd>
          <dt>vectors</dt>
          <dd>
            {plural(request.items, 'vector')} of {count(result.dimensions)} dimensions
          </dd>
          <dt>rates</dt>
          <dd>
            state {rates.state_tok_s === null ? '\u2014' : `${rate(rates.state_tok_s)} tok/s`} ·
            items {rates.item_tok_s === null ? '\u2014' : `${rate(rates.item_tok_s)} tok/s`}
          </dd>
          <dt>time</dt>
          <dd>
            latency {seconds(embeddingLatency(facts.record))} · total {seconds(timings.total)} with{' '}
            {seconds(timings.prepare)} preparing
          </dd>
          <dt>adapter</dt>
          <dd>{request.adapter}</dd>
          <Layout request={request} />
        </dl>
      </>
    )
  } else if (facts.kind === 'error') {
    const { request, error } = facts.record
    tone = 'danger'
    badge = `HTTP ${error.status}`
    body = (
      <dl className="pg-facts__list">
        <dt>error</dt>
        <dd>{error.message}</dd>
        <dt>items</dt>
        <dd>
          {plural(request.item_tokens, 'token')} · longest item {count(request.longest_item)}
        </dd>
        <Layout request={request} />
      </dl>
    )
  } else if (facts.kind === 'running' && facts.start) {
    tone = 'warning'
    badge = 'admitted'
    body = (
      <dl className="pg-facts__list">
        <dt>tokens</dt>
        <dd>
          {plural(facts.start.request.state_tokens, 'state token')} ·{' '}
          {plural(facts.start.request.item_tokens, 'item token')}
        </dd>
        <Layout request={facts.start.request} />
      </dl>
    )
  } else {
    const status = runStatus(facts, 'embedding', onGoLive)
    tone = status.tone
    badge = status.badge
    body = status.body
  }

  return (
    <FactsFrame tone={tone} badge={badge} info="embeddingFacts">
      {body}
    </FactsFrame>
  )
}
