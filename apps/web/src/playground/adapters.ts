// Reload an adapter in place from its file on the server: POST /v1/adapters/{model}/reload, with
// the id GET /v1/models lists (docs/serving.md, "Reload an adapter").

import { describeFailure, type ErrorView } from './errors'
import { ADAPTERS, isRecord } from './models'

export interface Reloaded {
  model: string
  fingerprint: string
  rank: number
  sites: string[]
}

/** A reload the server refused or never answered, explained for the picker. */
export class ReloadError extends Error {
  constructor(readonly view: ErrorView) {
    super(view.lines[0]?.msg ?? view.title)
  }
}

export const reloadPath = (model: string) => `${ADAPTERS}${encodeURIComponent(model)}/reload`

export async function reloadAdapter(
  model: string,
  send: (input: string, init: RequestInit) => Promise<Response> = fetch,
): Promise<Reloaded> {
  const endpoint = reloadPath(model)
  let response: Response
  try {
    response = await send(endpoint, { method: 'POST', headers: { accept: 'application/json' } })
  } catch (error) {
    const net = error instanceof Error ? error.message : String(error)
    throw new ReloadError(
      describeFailure({ text: '', data: null, odd: false, net }, null, endpoint, 'openai'),
    )
  }
  const text = await response.text()
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    /* plain HTTP error */
  }
  if (response.ok && isRecord(data) && typeof data.fingerprint === 'string')
    return {
      model: typeof data.model === 'string' ? data.model : model,
      fingerprint: data.fingerprint,
      rank: typeof data.rank === 'number' ? data.rank : 0,
      sites: Array.isArray(data.sites) ? data.sites.filter((s) => typeof s === 'string') : [],
    }
  throw new ReloadError(
    describeFailure(
      {
        status: response.status,
        text,
        data,
        odd: response.ok,
        retryAfter: response.headers.get('retry-after') ?? undefined,
      },
      null,
      endpoint,
      'openai',
    ),
  )
}
