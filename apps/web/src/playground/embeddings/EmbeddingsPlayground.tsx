import { memo, useEffect, useMemo, useRef, useState } from 'react'
import type { EmbeddingDoneRecord, EmbeddingErrorRecord } from '../../lib/records'
import { copyText } from '../clipboard'
import { CodeEditor } from '../CodeEditor'
import { embeddingDraftStorage } from '../drafts'
import { finalOf, joinFacts, RECORD_GRACE_MS, type EmbeddingEngineView, type RunRef } from '../engine'
import type { ErrorView } from '../errors'
import {
  EMBEDDINGS,
  fetchModels,
  isRecord,
  parseEmbeddingCatalog,
  type EmbeddingModel,
} from '../models'
import { CodeBlock, ErrorBox } from '../ResponsePane'
import { EditorSection } from '../Section'
import { exportJson, readEmbeddingHash, shareUrl } from '../share'
import { embeddingSnippets } from '../snippets'
import { PaneDivider } from '../Splitter'
import type { Toast } from '../store'
import { LiveRegion, ToastView } from '../Toasts'
import { EmbeddingFacts } from './EmbeddingFacts'
import { presets } from './presets'
import { parseEmbeddingRequest, requestProblem, type EmbeddingRequest } from './request'
import { RequestForm } from './RequestForm'
import { VectorResults } from './VectorResults'
import { comparable, runEmbeddings, type Result } from './results'

type Run = RunRef<EmbeddingDoneRecord | EmbeddingErrorRecord>

type Mode = 'items' | 'json'
interface Draft {
  text: string
  mode: Mode
  preset: string
}
const pretty = (r: EmbeddingRequest) => JSON.stringify(r, null, 2)
function example(model: string, index = 0): Draft {
  const p = presets[index]!
  return { text: pretty({ model, input: p.items }), mode: 'items', preset: p.name }
}
function fromShare(text: string): Draft {
  return { text, mode: 'items', preset: '' }
}
function consumeShare() {
  const shared = readEmbeddingHash(window.location.hash)
  if (shared !== undefined)
    history.replaceState(history.state, '', location.pathname + location.search)
  return shared
}
/** The `?model=` the dashboard's adapter list opens the playground with, read once. */
function consumeModel() {
  const model = new URLSearchParams(location.search).get('model')
  if (model !== null) history.replaceState(history.state, '', location.pathname + location.hash)
  return model
}
/** `draft` asking `model` instead, or the first preset for it when the draft does not parse. */
export function withModel(draft: Draft, model: string): Draft {
  try {
    const request = parseEmbeddingRequest(draft.text)
    if (request.model === model) return draft
    return { ...draft, text: pretty({ ...request, model, dimensions: undefined }) }
  } catch {
    return example(model)
  }
}

export const EmbeddingsPlayground = memo(function EmbeddingsPlayground({
  engine,
  resumeLive,
}: {
  engine: EmbeddingEngineView
  resumeLive: () => void
}) {
  const [loaded, setLoaded] = useState<{
    models: EmbeddingModel[]
    initial: Draft
    save: boolean
  } | null>(null)
  const [notices, setNotices] = useState<string[]>([])
  useEffect(() => {
    const controller = new AbortController()
    void Promise.allSettled([
      fetchModels('openai', controller.signal).then(parseEmbeddingCatalog),
      embeddingDraftStorage.load(),
    ] as const).then(([catalog, draft]) => {
      if (controller.signal.aborted) return
      const models = catalog.status === 'fulfilled' ? catalog.value : []
      const saved = draft.status === 'fulfilled' ? draft.value : null
      const shared = consumeShare()
      const model = consumeModel()
      const notes: string[] = []
      if (catalog.status === 'rejected') notes.push(`Could not load /v1/models: ${catalog.reason}`)
      if (draft.status === 'rejected') notes.push(`Draft storage unavailable: ${draft.reason}`)
      if (shared === null) notes.push('The link does not contain a readable embeddings request.')
      if (model !== null && catalog.status === 'fulfilled' && !models.some((m) => m.id === model))
        notes.push(`${model} is not an embedding model on this server.`)
      setNotices(notes)
      const restored =
        typeof shared === 'string'
          ? fromShare(shared)
          : isRecord(saved) &&
              typeof saved.text === 'string' &&
              (saved.mode === 'json' || saved.mode === 'items') &&
              typeof saved.preset === 'string'
            ? ({ text: saved.text, mode: saved.mode, preset: saved.preset } as Draft)
            : example(models[0]?.id ?? '')
      const initial =
        model !== null && models.some((m) => m.id === model)
          ? withModel(restored, model)
          : restored
      setLoaded({ models, initial, save: draft.status === 'fulfilled' })
    })
    return () => controller.abort()
  }, [])
  if (!loaded)
    return (
      <main className="playground">
        <p>Loading embedding models and draft…</p>
      </main>
    )
  return (
    <EmbeddingWorkspace {...loaded} notices={notices} engine={engine} onGoLive={resumeLive} />
  )
})

export function EmbeddingWorkspace({
  models,
  initial,
  notices,
  engine,
  onGoLive,
  save,
}: {
  models: EmbeddingModel[]
  initial: Draft
  notices: string[]
  /** The embedding records each run is joined against. */
  engine: EmbeddingEngineView
  onGoLive: () => void
  save: boolean
}) {
  const replay = engine.source === 'file'
  const [draft, setDraft] = useState(initial)
  const [split, setSplit] = useState(0.5),
    [view, setView] = useState<'results' | 'code'>('results')
  const [pending, setPending] = useState(false),
    [result, setResult] = useState<Result | null>(null),
    [previous, setPrevious] = useState<Result | null>(null),
    [error, setError] = useState<ErrorView | null>(null),
    [run, setRun] = useState<Run | null>(null),
    [now, setNow] = useState(() => performance.now())
  const [toast, setToast] = useState<Toast | null>(null),
    [saveError, setSaveError] = useState(''),
    [link, setLink] = useState('')
  const seq = useRef(0),
    runBtn = useRef<HTMLButtonElement>(null),
    work = useRef<HTMLDivElement>(null)
  const toastStore = useMemo(() => ({ dismissToast: () => setToast(null) }), [])
  const notify = (text: string) => setToast({ text, id: ++seq.current })
  const inspected = useMemo(() => {
    try {
      return { request: parseEmbeddingRequest(draft.text) }
    } catch (err) {
      return { problem: err instanceof Error ? err.message : String(err) }
    }
  }, [draft.text])
  const request = inspected.request,
    card = models.find((c) => c.id === request?.model)
  const problem = useMemo(
    () => inspected.problem ?? (request && requestProblem(request, card)),
    [inspected, request, card],
  )
  const preset = presets.find((p) => p.name === draft.preset)
  useEffect(() => {
    if (!save) return
    // Flush the last edit when leaving the route or reloading the page.
    let dirty = true
    const flush = () => {
      if (!dirty) return
      dirty = false
      void embeddingDraftStorage
        .save(draft)
        .catch((e) => setSaveError(`Could not save draft: ${e}`))
    }
    const timer = setTimeout(flush, 300)
    window.addEventListener('pagehide', flush)
    return () => {
      clearTimeout(timer)
      window.removeEventListener('pagehide', flush)
    }
  }, [draft, save])
  const latest = useRef(draft)
  latest.current = draft
  useEffect(
    () => () => {
      if (save) void embeddingDraftStorage.save(latest.current).catch(() => {})
    },
    [save],
  )
  useEffect(() => {
    const onHash = () => {
      const text = consumeShare()
      if (text) {
        setDraft(fromShare(text))
        setLink('')
      } else if (text === null) notify('The link does not contain a readable embeddings request.')
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  function edit(next: EmbeddingRequest) {
    setDraft({ ...draft, text: pretty(next) })
    setLink('')
  }
  // Engine facts: the current run joined to its records. The final record is kept with the run,
  // so it outlives the dashboard's bounded record window.
  const facts = run && joinFacts(run, engine, now)
  useEffect(() => {
    if (!run || run.pinned || !run.id) return
    const record = finalOf(engine, run.id)
    if (record) setRun((current) => (current?.id === run.id ? { ...current, pinned: record } : current))
  }, [engine, run])
  // Once the grace for the record has passed, say whether it came.
  const waiting = facts?.kind === 'waiting'
  useEffect(() => {
    if (!waiting || !run) return
    const left = RECORD_GRACE_MS - (performance.now() - run.doneAt)
    const timer = setTimeout(() => setNow(performance.now()), Math.max(0, left) + 50)
    return () => clearTimeout(timer)
  }, [waiting, run])
  async function execute() {
    if (!request || !card || problem || pending || replay) return
    setPending(true)
    setView('results')
    setError(null)
    setRun({ id: '', finished: false, ok: false, net: false, doneAt: 0 })
    const out = await runEmbeddings(request, draft.text, request.dimensions ?? card.dimensions)
    setPending(false)
    setRun({ ...out.meta, finished: true })
    if ('error' in out) {
      setError(out.error)
      return
    }
    setPrevious(result && comparable(out.result, result) ? result : null)
    setResult(out.result)
  }
  const snippets = useMemo(
    () =>
      view === 'code' && request ? embeddingSnippets(window.location.origin, draft.text) : null,
    [view, request, draft.text],
  )
  return (
    <main className="playground" data-layout="split">
      <h1>Embeddings playground</h1>
      {notices.map((n) => (
        <p key={n} className="pg-note pg-note--warn" role="alert">
          {n}
        </p>
      ))}
      {saveError && <p role="alert">{saveError}</p>}
      {!models.length && !notices.some((n) => n.includes('/v1/models')) && (
        <p className="pg-note">
          This server has no embedding adapter. Load an embedding adapter and restart the server.
        </p>
      )}
      <div className="pg-bar">
        <label>
          Model{' '}
          <select
            className="pg-select"
            disabled={!request || !models.length}
            value={request?.model ?? ''}
            onChange={(e) =>
              request && edit({ ...request, model: e.target.value, dimensions: undefined })
            }
          >
            {!card && (
              <option value={request?.model ?? ''}>{request?.model || 'Select a model'}</option>
            )}
            {models.map((c) => (
              <option key={c.id}>{c.id}</option>
            ))}
          </select>
        </label>
        <label>
          Preset{' '}
          <select
            className="pg-select"
            value={draft.preset}
            onChange={(e) => {
              const i = presets.findIndex((p) => p.name === e.target.value)
              if (i >= 0 && window.confirm('Replace the current request with this preset?')) {
                setDraft(example(request?.model ?? models[0]?.id ?? '', i))
                setLink('')
              }
            }}
          >
            {!preset && <option value="">Custom request</option>}
            {presets.map((p) => (
              <option key={p.name} value={p.name} disabled={p.vision && !card?.vision}>
                {p.name}
                {p.vision ? ' (vision)' : ''}
              </option>
            ))}
          </select>
        </label>
        <button
          className="button"
          disabled={!request}
          onClick={async () => {
            try {
              const url = shareUrl(location.origin + location.pathname, draft.text)
              if (await copyText(url)) notify('Link copied.')
              else setLink(url)
            } catch (err) {
              notify(err instanceof Error ? err.message : String(err))
            }
          }}
        >
          copy link
        </button>
        <button className="button" onClick={() => exportJson(draft.text, 'embeddings.json')}>
          export JSON
        </button>
        <span className="pg-bar__endpoint">POST {EMBEDDINGS}</span>
      </div>
      {link && (
        <input
          className="pg-input"
          aria-label="Share link"
          value={link}
          readOnly
          onFocus={(e) => e.target.select()}
        />
      )}
      {card && (
        <p className="pg-note">
          {card.dimensions} dimensions · Matryoshka: {card.sizes.join(', ')} · Vision{' '}
          {card.vision ? 'on' : 'off'} · {card.maxTokens} tokens per item
        </p>
      )}
      <div className="pg-work" ref={work} style={{ ['--split' as string]: `${100 * split}%` }}>
        <section aria-label="Request" className="pg-pane pg-req">
          <EditorSection
            id="embedding-request"
            className="emb-editor"
            title="Request"
            sub="One instruction for all items"
            mode={draft.mode}
            modes={[
              { value: 'items', label: 'items' },
              { value: 'json', label: 'JSON' },
            ]}
            onMode={(mode) => {
              if (mode === 'items' && !request) notify(problem ?? 'Fix the request first.')
              else setDraft({ ...draft, mode })
            }}
          >
            {preset && <p className="pg-note">{preset.note}</p>}
            {draft.mode === 'json' || !request ? (
              <CodeEditor
                id="embedding-json"
                label="Embeddings request JSON"
                value={draft.text}
                onChange={(text) => {
                  setDraft({ ...draft, text, mode: 'json' })
                  setLink('')
                }}
              />
            ) : (
              <RequestForm request={request} card={card} change={edit} notify={notify} />
            )}
          </EditorSection>
          <div className="pg-runbar">
            <span className="pg-runmsg" role="status">
              {replay ? 'Go live to run requests.' : (problem ?? 'Ready')}
            </span>
            <button
              ref={runBtn}
              className="button button--primary pg-run"
              disabled={!!problem || pending || replay}
              onClick={() => void execute()}
            >
              {pending ? 'running…' : 'run request'}
            </button>
          </div>
        </section>
        <PaneDivider work={work} split={split} onCommit={setSplit} />
        <section aria-label="Response" className="pg-pane pg-res">
          <header className="pg-sec__head">
            <h2>Response</h2>
            <div className="pg-sec__tools pg-seg">
              {(['results', 'code'] as const).map((v) => (
                <button key={v} aria-pressed={view === v} onClick={() => setView(v)}>
                  {v}
                </button>
              ))}
            </div>
          </header>
          <div className="pg-res__body">
            {view === 'code' ? (
              snippets ? (
                <div className="pg-code">
                  <CodeBlock title="curl" sub="current request" text={snippets.curl} />
                  <CodeBlock title="Python" sub="OpenAI SDK" text={snippets.python} />
                  <CodeBlock title="JavaScript" sub="fetch" text={snippets.js} />
                </div>
              ) : (
                <p className="pg-empty">Fix the request to see code.</p>
              )
            ) : (
              <>
                {pending ? (
                  <p className="pg-empty" role="status">
                    Waiting for embeddings…
                  </p>
                ) : error ? (
                  <ErrorBox view={error} />
                ) : result ? (
                  <>
                    {result.text !== draft.text && (
                      <p className="pg-note">
                        Showing the last run. Run again to update the results.
                      </p>
                    )}
                    <VectorResults result={result} previous={previous} />
                  </>
                ) : (
                  <p className="pg-empty">Run the request to compare vectors and rank matches.</p>
                )}
                {facts && <EmbeddingFacts facts={facts} onGoLive={onGoLive} />}
              </>
            )}
          </div>
        </section>
      </div>
      <ToastView store={toastStore} toast={toast} fallback={runBtn} />
      <LiveRegion
        announcement={useMemo(() => ({ text: toast?.text ?? '', seq: toast?.id ?? 0 }), [toast])}
      />
    </main>
  )
}
