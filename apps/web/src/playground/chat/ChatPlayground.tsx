// The chat playground: one conversation run side by side through one to four columns, each with
// its own model, protocol, effort and sampling, against this server's /v1/chat/completions and
// /v1/responses.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Pill } from '../../components/ui'
import { copyText } from '../clipboard'
import { MOD } from '../CodeEditor'
import { exportJson } from '../share'
import { PaneDivider } from '../Splitter'
import type { Toast } from '../store'
import { LiveRegion, ToastView } from '../Toasts'
import { Column } from './Column'
import { ConversationEditor, type VisionGate } from './ConversationEditor'
import { MAX_COLUMNS, type Conversation } from './model'
import { capabilities } from './request'
import { useChat, type ChatSnapshot, type ChatStore } from './store'
import { TEMPLATES, type ChatTemplate } from './templates'

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** The requirements of `t` this server's catalog shows it lacks; none until the catalog loads. */
export function unmetRequirements(t: ChatTemplate, catalog: ChatSnapshot['catalog']): string[] {
  if (catalog.state !== 'ready') return []
  const cards = catalog.cards
  return t.requirements.filter((r) =>
    r === 'vision'
      ? !cards.some((c) => c.vision)
      : r === 'generative adapter'
        ? !cards.some((c) => c.adapter)
        : false,
  )
}

function visionGate(s: ChatSnapshot): VisionGate {
  if (s.catalog.state !== 'ready') return { ok: true }
  const cards = s.catalog.cards
  const blind = [
    ...new Set(
      s.workspace.columns
        .filter((c) => !cards.find((m) => m.id === c.model)?.vision)
        .map((c) => c.model || '(no model)'),
    ),
  ]
  return blind.length
    ? {
        ok: false,
        reason: `Images and video need Vision, which ${blind.join(', ')} lacks on this server. Start it with --vision on or --vision dynamic.`,
      }
    : { ok: true }
}

export function ChatPlayground({
  store,
  lanes,
  resumeLive,
}: {
  store: ChatStore
  /** How many requests the server runs at once, when known. */
  lanes: number | undefined
  resumeLive: () => void
}) {
  const s = useChat(store)
  const { workspace, catalog } = s
  const { columns, conversation } = workspace
  const replay = s.engine?.source === 'file'
  const work = useRef<HTMLDivElement>(null)
  const runAllBtn = useRef<HTMLButtonElement>(null)
  const importFile = useRef<HTMLInputElement>(null)
  const [split, setSplit] = useState(0.42)
  const [link, setLink] = useState('')
  const [notices, setNotices] = useState<string[]>([])
  const [applied, setApplied] = useState<{ t: ChatTemplate; conversation: Conversation } | null>(
    null,
  )
  const [toast, setToast] = useState<Toast | null>(null)
  const [announcement, setAnnouncement] = useState({ text: '', seq: 0 })
  const seq = useRef(0)
  const notify = useCallback((text: string) => setToast({ text, id: ++seq.current }), [])
  const toastStore = useMemo(() => ({ dismissToast: () => setToast(null) }), [])

  // `?model=`, which the dashboard's adapter list opens the playground with, is read once.
  useEffect(() => {
    const model = new URLSearchParams(location.search).get('model')
    if (model !== null) history.replaceState(history.state, '', location.pathname + location.hash)
    void store.boot().then(() => {
      if (!model) return
      const snap = store.getSnapshot()
      store.updateColumn(snap.workspace.columns[0]!.id, { model })
      if (snap.catalog.state === 'ready' && !snap.catalog.cards.some((c) => c.id === model))
        setNotices((n) => [...n, `${model} is not a chat model on this server.`])
    })
  }, [store])
  useEffect(() => {
    window.addEventListener('hashchange', store.onHashChange)
    return () => window.removeEventListener('hashchange', store.onHashChange)
  }, [store])

  const runAll = useCallback(() => {
    if (store.getSnapshot().engine?.source === 'file') {
      notify('The dashboard is replaying a log. Go live to run.')
      return
    }
    for (const c of store.getSnapshot().workspace.columns)
      store.run(c.id).catch((error) => notify(`Column ${c.model}: ${messageOf(error)}`))
  }, [store, notify])
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.key !== 'Enter') return
      // A link keeps the browser's "open in a new tab".
      if (event.target instanceof Element && event.target.closest('a[href]')) return
      event.preventDefault()
      runAll()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [runAll])

  // Say when a column finishes, for whoever cannot see it.
  const statuses = useRef(new Map<string, string>())
  useEffect(() => {
    const next = new Map<string, string>()
    for (const [id, run] of s.runs) {
      const status = run.output.status
      next.set(id, status)
      if (statuses.current.get(id) === 'running' && status !== 'running') {
        const i = columns.findIndex((c) => c.id === id)
        const out = run.output.usage?.completion_tokens ?? run.output.usage?.output_tokens
        setAnnouncement({
          text: `Column ${i + 1} ${status}${out !== undefined ? `, ${out} tokens` : ''}.`,
          seq: ++seq.current,
        })
      }
    }
    statuses.current = next
  }, [s.runs, columns])

  if (!s.booted)
    return (
      <main className="playground">
        <p>Loading the chat draft…</p>
      </main>
    )

  const running = [...s.runs.values()].some((r) => r.output.status === 'running')
  const template = applied && applied.conversation === conversation ? applied.t : null
  const unmet = template ? unmetRequirements(template, catalog) : []
  const endpoints = [...new Set(columns.map((c) => capabilities[c.protocol].endpoint))]
  const share = async () => {
    try {
      const url = store.shareLink()
      if (await copyText(url)) {
        setLink('')
        notify(
          `Link copied. It carries the conversation and columns (${Math.max(1, Math.round(url.length / 1024))} KB).`,
        )
      } else setLink(url)
    } catch (error) {
      notify(messageOf(error))
    }
  }

  return (
    <main className="playground chat" data-layout="split">
      <h1 className="sr-only">Chat playground</h1>
      <div className="pg-bar">
        <label className="pg-bar__label" htmlFor="chat-template">
          template
        </label>
        <select
          id="chat-template"
          className="pg-select"
          value={template?.name ?? ''}
          onChange={(event) => {
            const t = TEMPLATES.find((x) => x.name === event.target.value)
            if (!t) return
            // Arrow keys on a closed select change it on every press, so ask first.
            if (!window.confirm(`Replace the conversation and columns with "${t.label}"?`)) return
            store.applyTemplate(t)
            setApplied({ t, conversation: store.getSnapshot().workspace.conversation })
            setLink('')
          }}
        >
          {!template ? <option value="">custom</option> : null}
          {TEMPLATES.map((t) => {
            const missing = unmetRequirements(t, catalog)
            return (
              <option key={t.name} value={t.name} disabled={missing.length > 0}>
                {t.label}
                {t.requirements.length ? ` (${t.requirements.join(', ')})` : ''}
                {missing.length ? ' (not on this server)' : ''}
              </option>
            )
          })}
        </select>
        <button
          type="button"
          className="button"
          title="Copy a link that opens this workspace"
          onClick={() => void share()}
        >
          copy link
        </button>
        <button
          type="button"
          className="button"
          onClick={() => exportJson(store.exportJSON(), 'chat-workspace.json')}
        >
          export JSON
        </button>
        <button type="button" className="button" onClick={() => importFile.current?.click()}>
          import JSON
        </button>
        <input
          ref={importFile}
          type="file"
          accept="application/json,.json"
          hidden
          onChange={async (event) => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (!file) return
            try {
              const text = await file.text()
              if (
                !window.confirm('Replace the conversation and columns with the imported workspace?')
              )
                return
              store.importJSON(text)
              notify(`Imported ${file.name}.`)
            } catch (error) {
              notify(messageOf(error))
            }
          }}
        />
        <button
          ref={runAllBtn}
          type="button"
          className="button button--primary pg-run"
          disabled={replay}
          title={replay ? 'Go live to run' : 'Run every column'}
          onClick={runAll}
        >
          run all
          <kbd>
            {MOD}+{'\u21b5'}
          </kbd>
        </button>
        <button
          type="button"
          className="button"
          disabled={!running}
          onClick={() => store.stopAll()}
        >
          stop all
        </button>
        <span className="pg-bar__endpoint">POST {endpoints.join(' · ')}</span>
      </div>
      {link ? (
        <input
          className="pg-input"
          aria-label="Share link"
          value={link}
          readOnly
          onFocus={(event) => event.target.select()}
        />
      ) : null}
      {s.persistenceError ? (
        <p className="pg-note pg-note--warn" role="alert">
          <span aria-hidden="true">!</span>
          <span>{s.persistenceError}</span>
        </p>
      ) : null}
      {catalog.state === 'error' ? (
        <p className="pg-note pg-note--warn" role="alert">
          <span aria-hidden="true">!</span>
          <span>
            Could not load the models from /v1/models ({catalog.message}). Type a model id in each
            column, or{' '}
            <button type="button" onClick={() => void store.loadCatalog()}>
              try again
            </button>
            .
          </span>
        </p>
      ) : catalog.state === 'ready' && !catalog.cards.length ? (
        <p className="pg-note pg-note--warn" role="alert">
          <span aria-hidden="true">!</span>
          <span>This server lists no model for /v1/chat/completions.</span>
        </p>
      ) : null}
      {replay ? (
        <p className="pg-note pg-note--warn" role="status">
          <span aria-hidden="true">!</span>
          <span>
            The dashboard is replaying a log, so nothing can run.{' '}
            <button type="button" onClick={resumeLive}>
              Go live
            </button>{' '}
            to run.
          </span>
        </p>
      ) : null}
      {unmet.length ? (
        <p className="pg-note pg-note--warn" role="status">
          <span aria-hidden="true">!</span>
          <span>
            "{template!.label}" needs {unmet.join(' and ')}, which this server does not offer.
          </span>
        </p>
      ) : null}
      {lanes !== undefined && columns.length > lanes ? (
        <p className="pg-note" role="status">
          <span aria-hidden="true">i</span>
          <span>
            This server runs {lanes} request{lanes === 1 ? '' : 's'} at once, so run all queues
            column{columns.length - lanes === 1 ? '' : 's'} beyond the first {lanes}; their facts
            show the wait.
          </span>
        </p>
      ) : null}
      {notices.map((n) => (
        <p key={n} className="pg-note pg-note--warn" role="status">
          <span aria-hidden="true">!</span>
          <span>{n}</span>
        </p>
      ))}
      <div
        className="pg-work"
        ref={work}
        style={{ ['--split' as string]: `${(split * 100).toFixed(2)}%` }}
      >
        <section className="pg-pane pg-req" aria-label="Conversation">
          <ConversationEditor
            store={store}
            conversation={conversation}
            vision={visionGate(s)}
            note={template ? `${template.label}: ${template.note}` : undefined}
            notify={notify}
          />
        </section>
        <PaneDivider work={work} split={split} onCommit={setSplit} />
        <section className="pg-pane pg-res" aria-label="Columns">
          <header className="pg-res__head">
            <h2>Columns</h2>
            <span className="pg-res__hint">
              {columns.length} of {MAX_COLUMNS}
              {running ? ' · streaming' : ''}
            </span>
            {running ? <Pill tone="warning">running</Pill> : null}
            <button
              type="button"
              className="button chat-addcol"
              disabled={columns.length >= MAX_COLUMNS}
              title="Add a column on the first column's model"
              onClick={() => {
                try {
                  store.addColumn()
                } catch (error) {
                  notify(messageOf(error))
                }
              }}
            >
              + column
            </button>
          </header>
          <div className="pg-res__body">
            <div className="chat-cols" data-count={columns.length}>
              {columns.map((column, i) => (
                <Column
                  key={column.id}
                  store={store}
                  column={column}
                  index={i}
                  total={columns.length}
                  run={s.runs.get(column.id)}
                  conversation={conversation}
                  catalog={catalog}
                  engine={s.engine}
                  replay={replay}
                  onGoLive={resumeLive}
                  notify={notify}
                />
              ))}
            </div>
          </div>
        </section>
      </div>
      <ToastView store={toastStore} toast={toast} fallback={runAllBtn} />
      <LiveRegion announcement={announcement} />
    </main>
  )
}
