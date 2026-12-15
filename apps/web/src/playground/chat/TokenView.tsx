// The Tokens view: each scored token on a probability heatmap, with its score and the top
// alternatives on hover or focus.
//
// Tokens render in memoized groups, so a streamed chunk re-renders only the group it extends, and
// one shared card follows the token under the pointer or the focus rather than a tooltip per
// token. The text is one tab stop; arrow keys, Home and End move between tokens.

import {
  memo,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from 'react'
import { createPortal } from 'react-dom'

import { CodeBlock } from '../ResponsePane'
import type { Entry, TokenTrace } from './stream'
import {
  binLabel,
  inlineToken,
  invalidBytes,
  percentOf,
  PROB_BINS,
  probBin,
  scoreSummary,
  tokenSummary,
  visibleWhitespace,
} from './tokens'

const GROUP = 256
const MARGIN = 8

const TokenGroup = memo(
  function TokenGroup({
    entries,
    start,
    end,
    focus,
  }: {
    entries: readonly Entry[]
    start: number
    end: number
    /** The roving tab stop, when it is in this group; else -1. */
    focus: number
  }) {
    const spans = []
    for (let i = start; i < end; i++) {
      const e = entries[i]!
      spans.push(
        <span
          key={i}
          className="tk__t"
          data-i={i}
          data-b={probBin(e.logprob)}
          tabIndex={i === focus ? 0 : -1}
        >
          {inlineToken(e.token)}
        </span>,
      )
    }
    return <>{spans}</>
  },
  (a, b) =>
    a.start === b.start &&
    a.end === b.end &&
    a.focus === b.focus &&
    a.entries[a.start] === b.entries[b.start] &&
    a.entries[a.end - 1] === b.entries[b.end - 1],
)

function Card({ entry, anchor, id }: { entry: Entry; anchor: HTMLElement; id: string }) {
  const box = useRef<HTMLDivElement>(null)
  const [at, setAt] = useState<{ left: number; top: number } | null>(null)
  useLayoutEffect(() => {
    const a = anchor.getBoundingClientRect(),
      b = box.current!.getBoundingClientRect()
    const left = Math.min(Math.max(MARGIN, a.left), window.innerWidth - b.width - MARGIN)
    const below = a.bottom + 6
    setAt({
      left,
      top:
        below + b.height <= window.innerHeight - MARGIN
          ? below
          : Math.max(MARGIN, a.top - 6 - b.height),
    })
  }, [anchor, entry])
  const bytes = invalidBytes(entry.bytes)
  const chosen = entry.bytes.join(',')
  return createPortal(
    <div
      ref={box}
      id={id}
      role="tooltip"
      className="tk-card"
      style={at ?? { visibility: 'hidden', left: 0, top: 0 }}
    >
      <code className="tk-card__tok">{visibleWhitespace(entry.token) || '∅'}</code>
      <dl>
        <dt>logprob</dt>
        <dd>{entry.logprob.toFixed(4)}</dd>
        <dt>probability</dt>
        <dd>{percentOf(entry.logprob)}</dd>
        {bytes ? (
          <>
            <dt>bytes</dt>
            <dd title="Not valid UTF-8 on its own: part of a character split across tokens">
              {bytes}
            </dd>
          </>
        ) : null}
      </dl>
      {entry.top_logprobs.length ? (
        <table>
          <thead>
            <tr>
              <th>alternative</th>
              <th>logprob</th>
              <th>p</th>
            </tr>
          </thead>
          <tbody>
            {entry.top_logprobs.map((alt, j) => (
              <tr key={j} className={alt.bytes.join(',') === chosen ? 'is-chosen' : undefined}>
                <td>
                  <code>{visibleWhitespace(alt.token) || invalidBytes(alt.bytes) || '∅'}</code>
                </td>
                <td>{alt.logprob.toFixed(3)}</td>
                <td>{percentOf(alt.logprob)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </div>,
    document.body,
  )
}

function TraceRows({ trace }: { trace: TokenTrace }) {
  const { prompt, ids, scores } = trace
  const summary = scores ? scoreSummary(scores) : null
  const nulls = scores ? scores.length - (summary?.count ?? 0) : 0
  const json = JSON.stringify({
    prompt_token_ids: prompt,
    token_ids: ids,
    ...(scores ? { token_logprobs: scores } : {}),
  })
  return (
    <>
      <p className="tk__summary">
        Every token the model committed, including stop, control and tool-call tokens.
        {summary
          ? ` Mean logprob ${summary.meanLogprob.toFixed(3)} · perplexity ${summary.perplexity.toFixed(2)}`
          : ''}
        {nulls ? ` · ${nulls.toLocaleString('en-US')} null` : ''}
      </p>
      <div className="chat-trace__rows">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>id</th>
              {scores ? (
                <>
                  <th>logprob</th>
                  <th>p</th>
                </>
              ) : null}
            </tr>
          </thead>
          <tbody>
            {ids.map((id, i) => {
              const s = scores?.[i]
              return (
                <tr key={i}>
                  <td>{i}</td>
                  <td>{id}</td>
                  {!scores ? null : s == null ? (
                    <td colSpan={2} title="The server sent null for this score (−∞)">
                      null
                    </td>
                  ) : (
                    <>
                      <td>{s.toFixed(4)}</td>
                      <td>
                        <span className="tk__t" data-b={probBin(s)}>
                          {percentOf(s)}
                        </span>
                      </td>
                    </>
                  )}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <CodeBlock title="JSON" sub="prompt_token_ids, token_ids, token_logprobs" text={json} />
    </>
  )
}

/** Every committed token id with its score, rendered only while open: a long reply has thousands. */
export function TraceView({ trace }: { trace: TokenTrace }) {
  const [open, setOpen] = useState(false)
  const n = (value: number) => value.toLocaleString('en-US')
  return (
    <details className="chat-trace" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>
        token ids
        <span className="pg-sec__sub">
          {' '}
          {n(trace.ids.length)} committed · {n(trace.prompt.length)} prompt
        </span>
      </summary>
      {open ? <TraceRows trace={trace} /> : null}
    </details>
  )
}

export function TokenLegend() {
  return (
    <div className="tk__legend" aria-label="Probability colours">
      {PROB_BINS.map((_, bin) => (
        <span key={bin}>
          <i className="tk__t" data-b={bin} />
          {binLabel(bin)}
        </span>
      ))}
    </div>
  )
}

export function TokenView({ entries, label }: { entries: readonly Entry[]; label: string }) {
  const id = useId()
  const root = useRef<HTMLDivElement>(null)
  const [focus, setFocus] = useState(0)
  const [active, setActive] = useState<{ i: number; el: HTMLElement } | null>(null)
  // The card describes the token it is shown for, wherever focus is.
  const described = active?.el
  useLayoutEffect(() => {
    if (!described) return
    described.setAttribute('aria-describedby', id)
    return () => described.removeAttribute('aria-describedby')
  }, [described, id])
  const summary = tokenSummary(entries)
  if (!summary) return <p className="pg-empty">No scored tokens yet.</p>

  const tokenAt = (target: EventTarget) =>
    target instanceof HTMLElement ? target.closest<HTMLElement>('[data-i]') : null
  const show = (el: HTMLElement | null) => {
    const i = Number(el?.dataset.i)
    if (!el || !Number.isInteger(i) || !entries[i]) return
    setActive((prev) => (prev?.el === el ? prev : { i, el }))
  }
  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const steps: Record<string, number> = {
      ArrowRight: 1,
      ArrowLeft: -1,
      Home: -Infinity,
      End: Infinity,
    }
    if (event.key === 'Escape') {
      setActive(null)
      return
    }
    const step = steps[event.key]
    if (step === undefined) return
    event.preventDefault()
    const next = Math.max(0, Math.min(entries.length - 1, focus + step))
    setFocus(next)
    requestAnimationFrame(() =>
      root.current?.querySelector<HTMLElement>(`[data-i="${next}"]`)?.focus(),
    )
  }
  const groups = []
  for (let start = 0; start < entries.length; start += GROUP) {
    const end = Math.min(entries.length, start + GROUP)
    groups.push(
      <TokenGroup
        key={start}
        entries={entries}
        start={start}
        end={end}
        focus={focus >= start && focus < end ? focus : -1}
      />,
    )
  }
  const shown = active && entries[active.i] && active.el.isConnected ? active : null
  return (
    <div className="tk">
      <p className="tk__summary">
        {summary.count.toLocaleString('en-US')} tokens · mean logprob{' '}
        {summary.meanLogprob.toFixed(3)} · perplexity {summary.perplexity.toFixed(2)}
      </p>
      <TokenLegend />
      <div
        ref={root}
        className="tk__text"
        role="group"
        aria-label={`${label} tokens. Use the arrow keys to move between tokens.`}
        onPointerOver={(event: PointerEvent) => show(tokenAt(event.target))}
        onPointerLeave={() => {
          if (!root.current?.contains(document.activeElement)) setActive(null)
        }}
        onFocus={(event) => {
          const el = tokenAt(event.target)
          if (!el) return
          setFocus(Number(el.dataset.i))
          show(el)
        }}
        onBlur={(event) => {
          if (!root.current?.contains(event.relatedTarget as Node | null)) setActive(null)
        }}
        onKeyDown={move}
      >
        {groups}
      </div>
      {shown ? <Card entry={entries[shown.i]!} anchor={shown.el} id={id} /> : null}
    </div>
  )
}
