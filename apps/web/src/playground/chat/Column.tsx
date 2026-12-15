// One comparison column: its model, protocol, effort and sampling, then its output or the code for
// its exact request, and what the engine did for the run.

import { memo, useEffect, useMemo, useState } from 'react'

import { cx } from '../../components/ui'
import { AdapterReload } from '../AdapterReload'
import { CodeBlock } from '../ResponsePane'
import { RECORD_GRACE_MS, type ChatEngineView } from '../engine'
import { GrowArea } from '../Section'
import { EFFORT_NAMES, type ChatModel } from '../models'
import { ChatFacts } from './ChatFacts'
import { MAX_COLUMNS, validSeed, type ColumnSettings, type Conversation } from './model'
import { RunView } from './Output'
import { buildRequest, capabilities } from './request'
import { chatSnippets } from './snippets'
import type { ChatRun, ChatSnapshot, ChatStore } from './store'

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** A text input for a typed value: '' is undefined (the server default), and text that does not
 * parse is kept, marked invalid and not committed. */
function Field<T>({
  label,
  value,
  parse,
  format = String,
  onChange,
  disabled,
  title,
  placeholder = 'default',
  wide,
}: {
  label: string
  value: T | undefined
  /** null when the text is invalid. */
  parse: (text: string) => T | undefined | null
  format?: (value: T) => string
  onChange: (value: T | undefined) => void
  disabled?: boolean
  title?: string
  placeholder?: string
  wide?: boolean
}) {
  const shown = (v: T | undefined) => (v === undefined ? '' : format(v))
  const [text, setText] = useState(() => shown(value))
  const [seen, setSeen] = useState(value)
  // An edit made elsewhere (a template, a pinned seed) replaces the text unless it already says so.
  if (!Object.is(seen, value)) {
    setSeen(value)
    const parsed = parse(text)
    if (parsed === null || shown(parsed) !== shown(value)) setText(shown(value))
  }
  const invalid = parse(text) === null
  return (
    <label className={cx('chat-field', wide && 'chat-field--wide')} title={title}>
      <span>{label}</span>
      <input
        className="pg-input"
        value={text}
        disabled={disabled}
        placeholder={placeholder}
        spellCheck={false}
        autoComplete="off"
        aria-invalid={invalid || undefined}
        onChange={(event) => {
          setText(event.target.value)
          const parsed = parse(event.target.value.trim())
          if (parsed !== null) onChange(parsed)
        }}
      />
    </label>
  )
}

const number =
  (integer = false, min = -Infinity, max = Infinity) =>
  (text: string): number | undefined | null => {
    if (!text.trim()) return undefined
    const n = Number(text)
    return Number.isFinite(n) && (!integer || Number.isInteger(n)) && n >= min && n <= max
      ? n
      : null
  }
function seed(text: string): number | string | undefined | null {
  if (!text.trim()) return undefined
  const n = Number(text)
  return /^\d+$/.test(text) && Number.isSafeInteger(n) ? n : validSeed(text) ? text : null
}
function stops(text: string): string[] | undefined | null {
  if (!text.trim()) return undefined
  try {
    const v: unknown = JSON.parse(text)
    return Array.isArray(v) && v.every((s) => typeof s === 'string') ? (v as string[]) : null
  } catch {
    return null
  }
}

type Settings = Partial<Omit<ColumnSettings, 'id'>>

function Sampling({
  column,
  card,
  update,
  system,
}: {
  column: ColumnSettings
  card?: ChatModel
  update: (patch: Settings) => void
  system: string
}) {
  const responses = column.protocol === 'responses'
  const off = (key: string) =>
    responses && capabilities.responses.unavailable.includes(key)
      ? `Responses has no ${key}. Switch the column to chat to set it.`
      : undefined
  const maxTop = card?.logprobs?.max_top_logprobs ?? 20
  const set: string[] = []
  if (column.temperature !== undefined) set.push(`temp ${column.temperature}`)
  if (column.top_p !== undefined) set.push(`top_p ${column.top_p}`)
  if (column.top_k !== undefined) set.push(`top_k ${column.top_k}`)
  if (column.min_p !== undefined) set.push(`min_p ${column.min_p}`)
  if (column.presence_penalty !== undefined || column.frequency_penalty !== undefined)
    set.push('penalties')
  if (column.seed !== undefined) set.push(`seed ${column.seed}`)
  if (column.maxTokens !== undefined) set.push(`max ${column.maxTokens}`)
  if (column.stop?.length) set.push(`${column.stop.length} stop`)
  if (column.logprobs.on) set.push(`logprobs top ${column.logprobs.top}`)
  if (column.systemOverride !== undefined) set.push('own system')
  const numeric = (
    key: 'temperature' | 'top_p' | 'min_p' | 'presence_penalty' | 'frequency_penalty',
    label: string = key,
  ) => (
    <Field
      label={label}
      value={column[key]}
      parse={number()}
      onChange={(v) => update({ [key]: v })}
      disabled={Boolean(off(key))}
      title={off(key)}
    />
  )
  return (
    <details className="chat-sampling">
      <summary>
        sampling{' '}
        <span className="pg-sec__sub">{set.length ? set.join(' · ') : 'server defaults'}</span>
      </summary>
      <div className="chat-sampling__grid">
        {responses ? (
          <p className="chat-sampling__note">
            Responses has no top_k, min_p, penalties, seed or stop, so those fields are disabled.
          </p>
        ) : null}
        {numeric('temperature')}
        {numeric('top_p')}
        <Field
          label="top_k"
          value={column.top_k}
          parse={number(true, 0)}
          onChange={(v) => update({ top_k: v })}
          disabled={Boolean(off('top_k'))}
          title={off('top_k')}
        />
        {numeric('min_p')}
        {numeric('presence_penalty', 'presence')}
        {numeric('frequency_penalty', 'frequency')}
        <Field
          label="seed"
          value={column.seed}
          parse={seed}
          onChange={(v) => update({ seed: v })}
          disabled={Boolean(off('seed'))}
          title={off('seed') ?? 'An unsigned 64-bit integer. Left empty, the server draws one.'}
          placeholder="random"
        />
        <Field
          label="max tokens"
          value={column.maxTokens}
          parse={number(true, capabilities[column.protocol].minMaxTokens)}
          onChange={(v) => update({ maxTokens: v })}
          title={`At least ${capabilities[column.protocol].minMaxTokens} on ${column.protocol}`}
        />
        <Field
          label="stop"
          value={column.stop}
          parse={stops}
          format={(v) => JSON.stringify(v)}
          onChange={(v) => update({ stop: v })}
          disabled={Boolean(off('stop'))}
          title={off('stop') ?? 'A JSON array of stop strings, such as ["\\n\\nUser:"]'}
          placeholder='["…"]'
          wide
        />
        <label className="chat-field">
          <span>preserve_thinking</span>
          <select
            className="pg-select"
            value={column.preserve_thinking === undefined ? '' : String(column.preserve_thinking)}
            title="Keep earlier turns' reasoning in the prompt (NInfer extension)"
            onChange={(event) =>
              update({
                preserve_thinking:
                  event.target.value === '' ? undefined : event.target.value === 'true',
              })
            }
          >
            <option value="">default</option>
            <option value="true">on</option>
            <option value="false">off</option>
          </select>
        </label>
        <label className="chat-field chat-field--check">
          <input
            type="checkbox"
            checked={column.logprobs.on}
            onChange={(event) =>
              update({ logprobs: { ...column.logprobs, on: event.target.checked } })
            }
          />
          <span>logprobs</span>
        </label>
        <Field
          label={`top alternatives (0–${maxTop})`}
          value={column.logprobs.top}
          parse={(text) => (text.trim() ? number(true, 0, maxTop)(text) : null)}
          onChange={(v) => v !== undefined && update({ logprobs: { ...column.logprobs, top: v } })}
          disabled={!column.logprobs.on}
          placeholder="0"
        />
        <label className="chat-field chat-field--check chat-field--wide">
          <input
            type="checkbox"
            checked={column.systemOverride !== undefined}
            onChange={(event) =>
              update({ systemOverride: event.target.checked ? system : undefined })
            }
          />
          <span>own system message for this column</span>
        </label>
        {column.systemOverride !== undefined ? (
          <GrowArea
            className="pg-input chat-field--wide"
            aria-label="System message for this column"
            placeholder="Empty: no system message"
            value={column.systemOverride}
            onChange={(event) => update({ systemOverride: event.target.value })}
          />
        ) : null}
      </div>
    </details>
  )
}

function EffortPicker({
  column,
  card,
  update,
}: {
  column: ColumnSettings
  card?: ChatModel
  update: (patch: Settings) => void
}) {
  const known = card?.reasoning_efforts
  const levels: readonly string[] = known?.levels ?? EFFORT_NAMES
  const effort = column.effort
  const numeric = known?.numeric
  const value = effort === undefined ? '' : typeof effort === 'number' ? '#' : effort
  return (
    <>
      <select
        className="pg-select"
        aria-label="Reasoning effort"
        title={
          known
            ? 'The reasoning efforts this model accepts. default leaves the field out.'
            : 'This server does not list its efforts, so every OpenAI name is offered.'
        }
        value={value}
        onChange={(event) => {
          const v = event.target.value
          update({
            effort: v === '' ? undefined : v === '#' ? (numeric?.min ?? 0) : v,
          })
        }}
      >
        <option value="">effort: default{known?.default ? ` (${known.default})` : ''}</option>
        {levels.map((level) => (
          <option key={level} value={level}>
            effort: {level}
          </option>
        ))}
        {typeof effort === 'string' && !levels.includes(effort) ? (
          <option value={effort}>effort: {effort} (not accepted)</option>
        ) : null}
        {numeric || typeof effort === 'number' ? <option value="#">effort: number…</option> : null}
      </select>
      {typeof effort === 'number' ? (
        <input
          className="pg-input chat-effort-num"
          type="number"
          aria-label="Numeric reasoning effort"
          min={numeric?.min ?? 0}
          max={numeric?.max ?? 0.99}
          step={0.01}
          value={effort}
          onChange={(event) => {
            const n = Number(event.target.value)
            if (event.target.value && Number.isFinite(n)) update({ effort: n })
          }}
        />
      ) : null}
    </>
  )
}

function ModelPicker({
  column,
  catalog,
  update,
}: {
  column: ColumnSettings
  catalog: ChatSnapshot['catalog']
  update: (patch: Settings) => void
}) {
  if (catalog.state === 'error')
    return (
      <input
        className="pg-input chat-model"
        aria-label="Model"
        placeholder="Model id"
        value={column.model}
        onChange={(event) => update({ model: event.target.value })}
      />
    )
  const cards = catalog.state === 'ready' ? catalog.cards : []
  const card = cards.find((c) => c.id === column.model)
  return (
    <select
      className="pg-select chat-model"
      aria-label="Model"
      value={column.model}
      title={
        card
          ? [
              card.adapter ? 'Generative adapter' : 'Base weights',
              card.fingerprint ? `sha256 ${card.fingerprint}` : '',
              card.vision ? 'vision on' : 'no vision',
              card.context_window ? `${card.context_window.toLocaleString('en-US')} context` : '',
            ]
              .filter(Boolean)
              .join(' · ')
          : undefined
      }
      onChange={(event) => update({ model: event.target.value })}
    >
      {!card ? (
        <option value={column.model}>
          {catalog.state === 'loading'
            ? column.model || 'loading models…'
            : column.model
              ? `${column.model} (not served)`
              : 'select a model'}
        </option>
      ) : null}
      {cards.map((c) => (
        <option key={c.id} value={c.id}>
          {c.id}
          {c.adapter ? ' (adapter)' : ''}
          {c.fingerprint ? ` · ${c.fingerprint.slice(0, 8)}` : ''}
        </option>
      ))}
    </select>
  )
}

export const Column = memo(function Column({
  store,
  column,
  index,
  total,
  run,
  conversation,
  catalog,
  engine,
  replay,
  onGoLive,
  notify,
}: {
  store: ChatStore
  column: ColumnSettings
  index: number
  total: number
  run: ChatRun | undefined
  conversation: Conversation
  catalog: ChatSnapshot['catalog']
  /** The records the run is joined against; a new value re-renders the facts. */
  engine: ChatEngineView | undefined
  replay: boolean
  onGoLive: () => void
  notify: (text: string) => void
}) {
  const [tab, setTab] = useState<'output' | 'code'>('output')
  const [now, setNow] = useState(() => performance.now())
  const id = column.id
  const update = (patch: Settings) => store.updateColumn(id, patch)
  const built = useMemo(() => {
    try {
      return { request: buildRequest(conversation, column) }
    } catch (error) {
      return { problem: messageOf(error) }
    }
  }, [conversation, column])
  const card =
    catalog.state === 'ready' ? catalog.cards.find((c) => c.id === column.model) : undefined
  const running = run?.output.status === 'running'
  const facts = run && engine ? store.facts(id, now) : undefined
  const waiting = facts?.kind === 'waiting'

  // The clock behind the elapsed time and live rate, and the record's grace period.
  useEffect(() => {
    if (!running) {
      setNow(performance.now())
      return
    }
    const timer = setInterval(() => setNow(performance.now()), 500)
    return () => clearInterval(timer)
  }, [running])
  useEffect(() => {
    if (!waiting || !run) return
    const left = RECORD_GRACE_MS - (performance.now() - run.doneAt)
    const timer = setTimeout(() => setNow(performance.now()), Math.max(0, left) + 50)
    return () => clearTimeout(timer)
  }, [waiting, run])

  const attempt = (action: () => unknown) => {
    try {
      const result = action()
      if (result instanceof Promise) result.catch((error) => notify(messageOf(error)))
    } catch (error) {
      notify(messageOf(error))
    }
  }
  const hasMedia = conversation.messages.some(
    (m) => Array.isArray(m.content) && m.content.some((p) => p.type !== 'text'),
  )
  const unavailable = built.request?.unavailable ?? []
  const snippets = useMemo(
    () => (tab === 'code' && built.request ? chatSnippets(location.origin, built.request) : null),
    [tab, built.request],
  )
  const label = `Column ${index + 1}`

  return (
    <article className={cx('chat-col', running && 'is-running')} aria-label={label}>
      <header className="chat-col__head">
        <div className="chat-col__row">
          <span className="chat-col__n" aria-hidden="true">
            {index + 1}
          </span>
          <ModelPicker column={column} catalog={catalog} update={update} />
          {running ? (
            <button type="button" className="button" onClick={() => store.stop(id)}>
              stop
            </button>
          ) : (
            <button
              type="button"
              className="button button--primary"
              disabled={Boolean(built.problem) || replay}
              title={replay ? 'Go live to run' : (built.problem ?? `Run ${label.toLowerCase()}`)}
              onClick={() => attempt(() => store.run(id))}
            >
              run
            </button>
          )}
        </div>
        {card?.fingerprint ? (
          <AdapterReload
            key={card.id}
            model={card.id}
            fingerprint={card.fingerprint}
            refresh={() => store.loadCatalog()}
            notify={notify}
          />
        ) : null}
        <div className="chat-col__row">
          <span className="seg" role="group" aria-label={`${label} protocol`}>
            {(['chat', 'responses'] as const).map((p) => (
              <button
                key={p}
                type="button"
                aria-pressed={column.protocol === p}
                title={capabilities[p].endpoint}
                onClick={() => update({ protocol: p })}
              >
                {p}
              </button>
            ))}
          </span>
          <EffortPicker column={column} card={card} update={update} />
          <span className="chat-col__tools">
            <button
              type="button"
              className="pg-icon"
              aria-label={`Duplicate ${label.toLowerCase()}`}
              title="Duplicate this column"
              disabled={total >= MAX_COLUMNS}
              onClick={() => attempt(() => store.duplicateColumn(id))}
            >
              ⧉
            </button>
            <button
              type="button"
              className="pg-icon"
              aria-label={`Remove ${label.toLowerCase()}`}
              title="Remove this column"
              disabled={total <= 1}
              onClick={() => attempt(() => store.removeColumn(id))}
            >
              ✕
            </button>
          </span>
        </div>
        <Sampling column={column} card={card} update={update} system={conversation.system} />
        {unavailable.length ? (
          <p className="pg-note pg-note--warn" role="status">
            <span aria-hidden="true">!</span>
            <span>
              Not sent: Responses has no {unavailable.join(', ')}.{' '}
              <button
                type="button"
                onClick={() =>
                  update(Object.fromEntries(unavailable.map((k) => [k, undefined])) as Settings)
                }
              >
                Clear {unavailable.length === 1 ? 'it' : 'them'}
              </button>
            </span>
          </p>
        ) : null}
        {hasMedia && card && !card.vision ? (
          <p className="pg-note pg-note--warn">
            <span aria-hidden="true">!</span>
            <span>
              {card.id} has no Vision on this server, so the image and video parts will be refused.
            </span>
          </p>
        ) : null}
        {built.problem ? (
          <p className="pg-note pg-note--warn">
            <span aria-hidden="true">!</span>
            <span>{built.problem}</span>
          </p>
        ) : null}
      </header>
      <div className="pg-tabs chat-col__tabs" role="tablist" aria-label={`${label} view`}>
        {(['output', 'code'] as const).map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            className="pg-tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </div>
      <div className="chat-col__body" role="tabpanel" aria-label={`${label} ${tab}`}>
        {tab === 'code' ? (
          snippets ? (
            <div className="pg-code">
              <CodeBlock title="curl" sub={built.request!.endpoint} text={snippets.curl} />
              <CodeBlock title="Python" sub="OpenAI SDK" text={snippets.python} />
              <CodeBlock title="JavaScript" sub="fetch" text={snippets.js} />
            </div>
          ) : (
            <p className="pg-empty">{built.problem ?? 'Fix the request to see code.'}</p>
          )
        ) : run ? (
          <>
            <RunView
              run={run}
              stale={!running && built.request?.text !== run.request.text}
              now={now}
              onAppend={() => attempt(() => store.appendReply(id))}
              onAnswer={(callId) =>
                attempt(() => {
                  store.answerTool(id, callId)
                  notify('Added the reply and an empty tool result. Write the result, then run.')
                })
              }
              onLogprobs={() => update({ logprobs: { on: true, top: column.logprobs.top || 5 } })}
            />
            {facts ? (
              <ChatFacts
                facts={facts}
                onGoLive={onGoLive}
                slot={run.output.id_slot}
                streaming={Boolean(
                  run.output.reasoning || run.output.content || run.output.toolCalls.length,
                )}
                onPinSeed={
                  column.protocol === 'chat' ? () => attempt(() => store.pinSeed(id)) : undefined
                }
              />
            ) : null}
          </>
        ) : (
          <p className="pg-empty">
            {replay
              ? 'Go live to run this column.'
              : built.problem
                ? 'Fix the problem above to run this column.'
                : 'Run this column, or run every column at once.'}
          </p>
        )}
      </div>
    </article>
  )
})
