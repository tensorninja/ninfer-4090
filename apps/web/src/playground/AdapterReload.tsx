// An adapter's fingerprint and a button that reloads it from its file, then refreshes the catalog
// so the new fingerprint shows.

import { useState } from 'react'

import { reloadAdapter, ReloadError } from './adapters'
import type { ErrorView } from './errors'
import { ErrorBox } from './ResponsePane'

const short = (fingerprint: string) => fingerprint.slice(0, 12)

export function AdapterReload({
  model,
  fingerprint,
  refresh,
  notify,
}: {
  model: string
  fingerprint: string
  /** Reads the catalog again. */
  refresh: () => Promise<unknown>
  notify: (text: string) => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorView | null>(null)
  const reload = async () => {
    if (
      !window.confirm(
        `Reload ${model} from its file on the server? Requests for it wait for the new weights.`,
      )
    )
      return
    setBusy(true)
    setError(null)
    try {
      const r = await reloadAdapter(model)
      await refresh()
      notify(
        r.fingerprint === fingerprint
          ? `Reloaded ${model}. The file is unchanged.`
          : `Reloaded ${model}. Its fingerprint changed from ${short(fingerprint)} to ${short(r.fingerprint)}.`,
      )
    } catch (e) {
      setError(
        e instanceof ReloadError
          ? e.view
          : { title: 'Reload failed', help: e instanceof Error ? e.message : String(e), lines: [] },
      )
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="pg-adapter">
      <span className="pg-adapter__fp" title={`SHA-256 of the adapter file: ${fingerprint}`}>
        sha256 <code>{short(fingerprint)}</code>
      </span>
      <button
        type="button"
        className="button"
        disabled={busy}
        title="Reload this adapter from its .ninfer file on the server"
        onClick={() => void reload()}
      >
        {busy ? 'reloading…' : 'reload'}
      </button>
      {error ? <ErrorBox view={error} /> : null}
    </div>
  )
}
