import { describeFailure, type ErrorView } from '../errors'
import { EMBEDDINGS, isRecord } from '../models'
import { itemsOf, type EmbeddingRequest } from './request'

export function decodeVector(value: unknown): Float32Array {
  let vector: Float32Array
  if (typeof value === 'string') {
    const bytes = Uint8Array.from(atob(value), (c) => c.charCodeAt(0))
    if (bytes.length % 4) throw new Error('Incomplete float32 in base64 vector.')
    const view = new DataView(bytes.buffer)
    vector = Float32Array.from({ length: bytes.length / 4 }, (_, i) => view.getFloat32(i * 4, true))
  } else if (Array.isArray(value) && value.every(Number.isFinite)) vector = Float32Array.from(value)
  else throw new Error('Expected a float array or a base64 vector.')
  if (!vector.length || !vector.every(Number.isFinite))
    throw new Error('Expected a nonempty, finite vector.')
  return vector
}

export function similarity(a: Float32Array, b: Float32Array) {
  let sum = 0
  for (let i = 0; i < a.length; ++i) sum += a[i]! * b[i]!
  return Math.min(1, Math.max(-1, sum))
}
export function ranking(vectors: Float32Array[], query: number) {
  return vectors
    .flatMap((v, i) => (i === query ? [] : [{ index: i, score: similarity(vectors[query]!, v) }]))
    .sort((a, b) => b.score - a.score || a.index - b.index)
}

export function readVectors(data: unknown, count: number, dimensions: number) {
  if (
    !isRecord(data) ||
    data.object !== 'list' ||
    !Array.isArray(data.data) ||
    data.data.length !== count ||
    !isRecord(data.usage) ||
    typeof data.usage.prompt_tokens !== 'number' ||
    typeof data.usage.total_tokens !== 'number'
  )
    throw new Error('Expected one embedding per item and a token usage count.')
  const vectors = new Array<Float32Array>(count)
  for (const entry of data.data) {
    if (
      !isRecord(entry) ||
      entry.object !== 'embedding' ||
      typeof entry.index !== 'number' ||
      !Number.isInteger(entry.index) ||
      entry.index < 0 ||
      entry.index >= count ||
      vectors[entry.index]
    )
      throw new Error('Invalid embedding index.')
    const vector = decodeVector(entry.embedding)
    if (vector.length !== dimensions)
      throw new Error(`Expected ${dimensions} dimensions, received ${vector.length}.`)
    vectors[entry.index] = vector
  }
  return { vectors, promptTokens: data.usage.prompt_tokens, totalTokens: data.usage.total_tokens }
}

export interface Result extends ReturnType<typeof readVectors> {
  request: EmbeddingRequest
  ms: number
  text: string
}

/**
 * How a run reached the server, for joining it to its records: the `x-request-id` the server
 * returned (empty without a response), whether the status was 2xx, and whether it failed in the
 * network instead.
 */
export interface RunMeta {
  id: string
  ok: boolean
  net: boolean
  /** performance.now() when the response arrived. */
  doneAt: number
}

export async function runEmbeddings(
  request: EmbeddingRequest,
  text: string,
  dimensions: number,
): Promise<({ result: Result } | { error: ErrorView }) & { meta: RunMeta }> {
  const start = performance.now()
  try {
    const response = await fetch(EMBEDDINGS, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: text,
    })
    const raw = await response.text()
    const doneAt = performance.now()
    const ms = doneAt - start
    const meta = {
      id: response.headers.get('x-request-id') ?? '',
      ok: response.ok,
      net: false,
      doneAt,
    }
    let data: unknown
    try {
      data = JSON.parse(raw)
    } catch {
      /* Report the HTTP status and raw body below. */
    }
    if (response.ok) {
      try {
        return {
          meta,
          result: {
            ...readVectors(data, itemsOf(request.input).length, dimensions),
            request,
            ms,
            text,
          },
        }
      } catch (err) {
        return {
          meta,
          error: describeFailure(
            { status: response.status, text: String(err), data, odd: true },
            null,
            EMBEDDINGS,
            'openai',
          ),
        }
      }
    }
    return {
      meta,
      error: describeFailure(
        {
          status: response.status,
          text: raw,
          data,
          odd: false,
          retryAfter: response.headers.get('retry-after') ?? undefined,
        },
        null,
        EMBEDDINGS,
        'openai',
      ),
    }
  } catch (err) {
    return {
      meta: { id: '', ok: false, net: true, doneAt: performance.now() },
      error: describeFailure(
        { text: '', data: null, odd: false, net: String(err) },
        null,
        EMBEDDINGS,
        'openai',
      ),
    }
  }
}

export function comparable(a: Result, b: Result) {
  return (
    a.vectors[0]!.length !== b.vectors[0]!.length &&
    a.request.model === b.request.model &&
    a.request.instruction === b.request.instruction &&
    JSON.stringify(a.request.input) === JSON.stringify(b.request.input)
  )
}
