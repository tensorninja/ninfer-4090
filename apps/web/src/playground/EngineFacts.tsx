// What the engine did for the decision a run made: state reuse, branch passes, the lane, and the
// phase split, from the run's own records. See engine.ts for how a run finds them.

import { DECISION_PHASES, DECISION_VISION, DecisionWaterfall } from '../components/decision'
import { Info } from '../components/tooltip'
import { Pill } from '../components/ui'
import { decisionLatency, decisionPhases, SOURCE_COLOR } from '../lib/derive'
import { count, rate, seconds, stateCutNote } from '../lib/format'
import type { GlossaryKey } from '../lib/glossary'
import { cssVar } from '../lib/palette'
import type { DecisionContext } from '../lib/records'
import type { DecisionTarget, Facts, RunFacts } from './engine'

const plural = (n: number, word: string) => `${count(n)} ${word}${n === 1 ? '' : 's'}`

function Layout({ request }: { request: DecisionContext }) {
  return (
    <>
      <dt>request</dt>
      <dd>
        {plural(request.questions, 'question')} · {plural(request.options, 'option')} ·{' '}
        {count(request.input_tokens)} input tokens
        {' · '}
        {plural(request.images ?? 0, 'image')} · {count(request.vision_tokens ?? 0)} vision tokens
      </dd>
    </>
  )
}

function Phases({ record }: { record: Extract<Facts, { kind: 'done' }>['record'] }) {
  const phases = decisionPhases(record)
  return (
    <div className="pg-facts__phases">
      <DecisionWaterfall record={record} height={6} />
      <div className="pg-facts__legend">
        {DECISION_PHASES.map((phase) => (
          <span key={phase.key} title={phase.hint}>
            <i style={{ background: cssVar(phase.color) }} />
            {phase.label} {seconds(phases[phase.key])}
          </span>
        ))}
        {phases.vision > 0 ? (
          <span title={DECISION_VISION.hint}>
            of which {DECISION_VISION.label} {seconds(phases.vision)}
          </span>
        ) : null}
      </div>
    </div>
  )
}

export function EngineFacts({
  facts,
  target,
  onGoLive,
}: {
  facts: Facts
  target: DecisionTarget
  onGoLive: () => void
}) {
  let body: React.ReactNode
  let tone: 'neutral' | 'accent' | 'warning' | 'danger' = 'neutral'
  let badge = ''

  if (facts.kind === 'done') {
    const { request, result, timings_seconds: timings, rates } = facts.record
    tone = 'accent'
    badge = `lane ${result.slot}`
    const reused = result.reused_state_tokens
    body = (
      <>
        <Phases record={facts.record} />
        <dl className="pg-facts__list">
          <dt>state</dt>
          <dd>
            {plural(request.state_tokens, 'token')}
            {request.state_truncated ? stateCutNote(target.max_state_tokens) : ''}:{' '}
            {reused > 0 ? (
              <>
                <b style={{ color: cssVar(SOURCE_COLOR[result.state_source] ?? 'dim') }}>
                  {count(reused)} reused
                </b>{' '}
                from {result.state_source}
                {result.computed_state_tokens > 0
                  ? `, ${count(result.computed_state_tokens)} computed`
                  : ''}
              </>
            ) : (
              <>{count(result.computed_state_tokens)} computed</>
            )}
            {request.allow_prefix_reuse ? '' : ' · reuse off (--no-prefix-reuse)'}
          </dd>
          <dt>branches</dt>
          <dd>
            {plural(request.branch_tokens, 'token')} in {plural(result.branch_passes, 'pass')}
            {result.long_branch_chunks > 0
              ? ` + ${plural(result.long_branch_chunks, 'long-branch chunk')}`
              : ''}{' '}
            · longest {count(request.longest_branch)}
          </dd>
          <dt>rates</dt>
          <dd>
            state {rates.state_tok_s === null ? '\u2014' : `${rate(rates.state_tok_s)} tok/s`} ·
            branches {rates.branch_tok_s === null ? '\u2014' : `${rate(rates.branch_tok_s)} tok/s`}
          </dd>
          <dt>time</dt>
          <dd>
            latency_ms {(decisionLatency(facts.record) * 1000).toFixed(1)} · total{' '}
            {seconds(timings.total)} with {seconds(timings.prepare)} preparing
          </dd>
          <dt>adapter</dt>
          <dd>
            {request.model === request.adapter
              ? request.adapter
              : `${request.model} \u2192 ${request.adapter}`}
          </dd>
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
        <dt>state</dt>
        <dd>
          {plural(request.state_tokens, 'token')}
          {request.state_truncated ? stateCutNote(target.max_state_tokens) : ''} · longest branch{' '}
          {count(request.longest_branch)}
        </dd>
        <Layout request={request} />
      </dl>
    )
  } else if (facts.kind === 'running' && facts.start) {
    tone = 'warning'
    badge = 'admitted'
    body = (
      <dl className="pg-facts__list">
        <dt>state</dt>
        <dd>
          {plural(facts.start.request.state_tokens, 'token')} ·{' '}
          {plural(facts.start.request.branch_tokens, 'branch token')}
        </dd>
        <Layout request={facts.start.request} />
      </dl>
    )
  } else {
    const status = runStatus(facts, 'decision', onGoLive)
    tone = status.tone
    badge = status.badge
    body = status.body
  }

  return (
    <FactsFrame tone={tone} badge={badge} info="engineFacts">
      {body}
    </FactsFrame>
  )
}

export type FactsTone = 'neutral' | 'accent' | 'warning' | 'danger'

/** The engine facts box: a heading with its badge, then what the records say. */
export function FactsFrame({
  tone,
  badge,
  info,
  children,
}: {
  tone: FactsTone
  badge: string
  info: GlossaryKey
  children: React.ReactNode
}) {
  return (
    <section className="pg-facts" aria-label="Engine facts">
      <header className="pg-facts__head">
        <h3>
          engine <Info k={info} />
        </h3>
        <Pill tone={tone}>{badge}</Pill>
      </header>
      {children}
    </section>
  )
}

/**
 * A run with no final record, in words. `noun` names the request kind ("decision", "embedding").
 * A running run with its start record is described by the caller, which knows its layout.
 */
export function runStatus(
  facts: Exclude<RunFacts<unknown, unknown, unknown>, { kind: 'done' | 'error' }>,
  noun: string,
  onGoLive: () => void,
): { tone: FactsTone; badge: string; body: React.ReactNode } {
  switch (facts.kind) {
    case 'running':
      return {
        tone: 'warning',
        badge: facts.start ? 'admitted' : 'submitted',
        body: <p>Waiting for the engine to take the {noun}.</p>,
      }
    case 'waiting':
      return {
        tone: 'neutral',
        badge: 'waiting',
        body: (
          <p>The response arrived; waiting for the {noun}&rsquo;s record on the event stream…</p>
        ),
      }
    case 'rejected':
      return {
        tone: 'danger',
        badge: 'no record',
        body: (
          <p>
            Rejected before submission: the server refused the request while preparing it, before
            the engine ran anything, and such a request is not logged.
          </p>
        ),
      }
    case 'missing':
      return {
        tone: 'warning',
        badge: 'no record',
        body: (
          <p>
            The {noun} was answered, but its record was not received: the event stream drops records
            under backpressure and while it reconnects.
          </p>
        ),
      }
    case 'offline':
      return {
        tone: 'warning',
        badge: facts.replay ? 'replay' : 'offline',
        body: facts.replay ? (
          <p>
            The dashboard is replaying a log, so this run&rsquo;s records cannot arrive.{' '}
            <button type="button" className="button" onClick={onGoLive}>
              go live
            </button>
          </p>
        ) : (
          <p>
            The live event stream is not connected, so this run&rsquo;s records cannot arrive. It
            reconnects on its own.
          </p>
        ),
      }
    case 'unreached':
      return {
        tone: 'danger',
        badge: 'no response',
        body: <p>The server did not answer, so there is no {noun} to describe.</p>,
      }
  }
}
