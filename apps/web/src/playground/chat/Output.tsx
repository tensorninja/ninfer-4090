// One column's run: reasoning and content as Markdown, raw text or scored tokens, tool calls, and
// the badges for how it finished.

import { useState } from 'react'

import { cx, Pill, type Tone } from '../../components/ui'
import { count, rate, seconds } from '../../lib/format'
import { ErrorBox } from '../ResponsePane'
import { Markdown } from './Markdown'
import type { ChatRun } from './store'
import type { Entry, RunOutput } from './stream'
import { TokenView, TraceView } from './TokenView'

type View = 'markdown' | 'raw' | 'tokens'
const VIEWS: readonly View[] = ['markdown', 'raw', 'tokens']

const STATUS: Record<RunOutput['status'], { tone: Tone; label: string }> = {
  running: { tone: 'warning', label: 'streaming' },
  completed: { tone: 'accent', label: 'completed' },
  incomplete: { tone: 'warning', label: 'incomplete' },
  failed: { tone: 'danger', label: 'failed' },
  stopped: { tone: 'neutral', label: 'stopped' },
}

/** Whether the run asked for logprobs, read from the exact body it sent. */
export function scored(run: ChatRun) {
  return /"logprobs":true|"message\.output_text\.logprobs"/.test(run.request.text)
}

/** Whether the run asked for the token trace, read the same way. */
const traced = (run: ChatRun) => /"return_token_ids":true/.test(run.request.text)

function TextBlock({
  title,
  text,
  entries,
  logprobs,
  running,
  onLogprobs,
}: {
  title: string
  text: string
  entries: readonly Entry[]
  logprobs: boolean
  running: boolean
  onLogprobs: () => void
}) {
  const [view, setView] = useState<View>('markdown')
  return (
    <div className="chat-text">
      <span className="seg chat-text__views" role="group" aria-label={`${title} view`}>
        {VIEWS.map((v) => (
          <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)}>
            {v}
          </button>
        ))}
      </span>
      {view === 'markdown' ? (
        <Markdown text={text} streaming={running} />
      ) : view === 'raw' ? (
        <pre className="chat-raw">{text}</pre>
      ) : logprobs ? (
        <TokenView entries={entries} label={title} />
      ) : (
        <p className="pg-empty">
          This run did not ask for logprobs.{' '}
          <button type="button" className="button" onClick={onLogprobs}>
            turn on logprobs
          </button>{' '}
          in the column&rsquo;s sampling settings and run it again to color each token by its
          probability.
        </p>
      )}
    </div>
  )
}

function prettyArgs(text: string) {
  try {
    return JSON.stringify(JSON.parse(text), null, 2)
  } catch {
    return text
  }
}

/** Tokens per second since the first streamed delta: scored tokens when logprobs are on. */
function liveRate(o: RunOutput, logprobs: boolean, now: number) {
  if (o.firstDeltaAt === undefined) return null
  const n = logprobs ? o.logprobs.content.length + o.logprobs.reasoning.length : o.deltas
  const s = (now - o.firstDeltaAt) / 1000
  return n > 1 && s > 0 ? { value: (n - 1) / s, exact: logprobs } : null
}

function Badges({ run, now }: { run: ChatRun; now: number }) {
  const o = run.output
  const status = STATUS[o.status]
  const u = o.usage
  const input = u?.prompt_tokens ?? u?.input_tokens
  const output = u?.completion_tokens ?? u?.output_tokens
  const reasoning = u?.output_tokens_details?.reasoning_tokens
  const cached = u?.input_tokens_details?.cached_tokens ?? o.timings?.cache_n
  const live = o.status === 'running' ? liveRate(o, scored(run), now) : null
  const decode = o.timings?.predicted_per_second
  return (
    <div className="chat-badges">
      <Pill tone={status.tone}>{status.label}</Pill>
      {o.finish && o.finish !== o.status ? (
        <Pill
          tone={o.finish === 'repetition_cycle' || o.finish === 'length' ? 'warning' : 'neutral'}
        >
          finish {o.finish}
        </Pill>
      ) : null}
      {live ? (
        <span
          title={
            live.exact
              ? 'Scored tokens per second since the first one'
              : 'Stream deltas per second since the first one; turn on logprobs for an exact token count'
          }
        >
          {live.exact ? '' : '≈ '}
          {rate(live.value)} tok/s
        </span>
      ) : decode ? (
        <span title="predicted_per_second from the response timings">
          {rate(decode)} tok/s decode
        </span>
      ) : null}
      {input !== undefined ? <span>{count(input)} in</span> : null}
      {output !== undefined ? (
        <span>
          {count(output)} out{reasoning ? ` (${count(reasoning)} reasoning)` : ''}
        </span>
      ) : null}
      {cached ? <span>{count(cached)} cached</span> : null}
      <span title="Since the request was sent, measured by the browser">
        {seconds(((o.status === 'running' ? now : run.doneAt || now) - run.startedAt) / 1000)}
      </span>
    </div>
  )
}

export function RunView({
  run,
  stale,
  now,
  onAppend,
  onAnswer,
  onLogprobs,
}: {
  run: ChatRun
  /** The column's request has changed since this run. */
  stale: boolean
  now: number
  onAppend: () => void
  onAnswer: (callId: string) => void
  onLogprobs: () => void
}) {
  const o = run.output
  const running = o.status === 'running'
  const logprobs = scored(run)
  const empty = !o.content && !o.reasoning && !o.toolCalls.length
  return (
    <div className={cx('chat-run', stale && 'is-stale')}>
      <Badges run={run} now={now} />
      {stale ? (
        <p className="pg-note">
          <span aria-hidden="true">i</span>
          <span>The conversation or settings changed after this run. Run it again to update.</span>
        </p>
      ) : null}
      {o.error ? <ErrorBox view={o.error} /> : null}
      {o.reasoning ? (
        <details className="chat-reasoning" open>
          <summary>
            reasoning
            <span className="pg-sec__sub">
              {' '}
              {logprobs && o.logprobs.reasoning.length
                ? `${count(o.logprobs.reasoning.length)} tokens`
                : `${count(o.reasoning.length)} characters`}
            </span>
          </summary>
          <TextBlock
            title="Reasoning"
            text={o.reasoning}
            entries={o.logprobs.reasoning}
            logprobs={logprobs}
            running={running && !o.content}
            onLogprobs={onLogprobs}
          />
        </details>
      ) : null}
      {o.content || (!o.reasoning && !o.toolCalls.length) ? (
        o.content ? (
          <TextBlock
            title="Content"
            text={o.content}
            entries={o.logprobs.content}
            logprobs={logprobs}
            running={running}
            onLogprobs={onLogprobs}
          />
        ) : running ? (
          <p className="pg-empty" role="status">
            Waiting for the first token…
          </p>
        ) : o.error ? null : (
          <p className="pg-empty">The reply was empty.</p>
        )
      ) : null}
      {o.toolCalls.length ? (
        <section className="chat-calls" aria-label="Tool calls">
          <h3>tool calls</h3>
          <ul>
            {o.toolCalls.map((call, j) => (
              <li key={call.id || j}>
                <div className="chat-calls__head">
                  <code className="chat-calls__name">{call.function.name || '(unnamed)'}</code>
                  <span className="pg-sec__sub">{call.id}</span>
                  <button
                    type="button"
                    className="button"
                    disabled={running || !call.id}
                    title="Append this reply and an empty tool result to the conversation"
                    onClick={() => onAnswer(call.id)}
                  >
                    answer with a tool result
                  </button>
                </div>
                <pre className="chat-raw">{prettyArgs(call.function.arguments)}</pre>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {running || !traced(run) ? null : o.trace ? (
        <TraceView trace={o.trace} />
      ) : o.status === 'completed' || o.status === 'incomplete' ? (
        <p className="pg-empty">
          The server returned no token ids. A server without the token trace ignores
          return_token_ids.
        </p>
      ) : null}
      {!running && !empty ? (
        <div className="chat-run__actions">
          <button
            type="button"
            className="button"
            title="Add this reply to the conversation as the next assistant turn"
            onClick={onAppend}
          >
            append reply
          </button>
        </div>
      ) : null}
    </div>
  )
}
