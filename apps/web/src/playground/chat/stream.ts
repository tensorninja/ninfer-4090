import { describeFailure, type ErrorView } from '../errors'
import { isRecord } from '../models'
import type { ToolCall } from './model'
import type { ChatRequest } from './request'

interface TokenScore {
  token: string
  logprob: number
  bytes: number[]
}
export interface Entry extends TokenScore {
  top_logprobs: TokenScore[]
}
export interface Usage {
  prompt_tokens?: number
  completion_tokens?: number
  input_tokens?: number
  output_tokens?: number
  total_tokens?: number
  output_tokens_details?: { reasoning_tokens?: number }
  input_tokens_details?: { cached_tokens?: number }
}
export interface Timings {
  prompt_n: number
  predicted_n: number
  prompt_ms: number
  predicted_ms: number
  prompt_per_second?: number
  predicted_per_second?: number
  ttft_ms?: number
  cache_n?: number
  draft_n?: number
  draft_n_accepted?: number
}
/** The ids a Chat Completions `return_token_ids` request returns. */
export interface TokenTrace {
  /** The tokenized prompt, media placeholders included; empty when the server sent none. */
  prompt: number[]
  /** Every committed token, stop, control and tool-call tokens included. */
  ids: number[]
  /** One score per id when logprobs were on; null marks a score the server sent as null (-inf). */
  scores: (number | null)[] | null
}
const isIds = (v: unknown): v is number[] =>
  Array.isArray(v) && v.every((n) => Number.isSafeInteger(n) && n >= 0)

/**
 * The trace on a Chat Completions body: the finish chunk of a stream or a whole completion. Null
 * when the body has none (no `token_ids`). Scores that do not align with the ids are dropped.
 */
export function tokenTrace(body: unknown): TokenTrace | null {
  if (!isRecord(body) || !Array.isArray(body.choices)) return null
  const choice: unknown = body.choices[0]
  if (!isRecord(choice) || !isIds(choice.token_ids)) return null
  const scores = choice.token_logprobs
  return {
    prompt: isIds(body.prompt_token_ids) ? body.prompt_token_ids : [],
    ids: choice.token_ids,
    scores:
      Array.isArray(scores) &&
      scores.length === choice.token_ids.length &&
      scores.every((s) => s === null || typeof s === 'number')
        ? scores
        : null,
  }
}

export interface RunOutput {
  reasoning: string
  content: string
  toolCalls: ToolCall[]
  logprobs: { content: Entry[]; reasoning: Entry[] }
  /** Set by the finish chunk of a Chat Completions run that asked for token ids. */
  trace?: TokenTrace
  finish: string | null
  usage: Usage | null
  timings: Timings | null
  id_slot?: number
  session_digest?: string
  /** Stream events that carried text or tool-call arguments, and when the first one arrived
   * (performance.now()). Without logprobs they are the live rate's only token measure. */
  deltas: number
  firstDeltaAt?: number
  requestId: string
  httpStatus?: number
  status: 'running' | 'completed' | 'incomplete' | 'failed' | 'stopped'
  error: ErrorView | null
}
export const emptyOutput = (): RunOutput => ({
  reasoning: '',
  content: '',
  toolCalls: [],
  logprobs: { content: [], reasoning: [] },
  finish: null,
  usage: null,
  timings: null,
  deltas: 0,
  requestId: '',
  status: 'running',
  error: null,
})

// A reader boundary is neither a Unicode, line, nor event boundary. Join multiple data lines as SSE specifies.
async function* events(body: ReadableStream<Uint8Array>) {
  const reader = body.getReader(),
    decoder = new TextDecoder()
  let pending = '',
    data: string[] = [],
    name = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      pending += decoder.decode(value, { stream: !done })
      let end: number
      while ((end = pending.indexOf('\n')) !== -1) {
        const line = pending.slice(0, end).replace(/\r$/, '')
        pending = pending.slice(end + 1)
        if (!line) {
          if (data.length) yield { name, data: data.join('\n') }
          data = []
          name = ''
        } else if (line.startsWith('event:')) name = line.slice(6).trimStart()
        else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
      }
      if (done) break
    }
  } finally {
    try {
      await reader.cancel()
    } finally {
      reader.releaseLock()
    }
  }
}
interface ChatChunk {
  choices?: {
    finish_reason?: string
    logprobs?: { content: Entry[]; reasoning_content: Entry[] }
    delta?: {
      content?: string
      reasoning_content?: string
      tool_calls?: { index: number; id?: string; function: { name?: string; arguments?: string } }[]
    }
  }[]
  usage?: Usage
  timings?: Timings
  id_slot?: number
  session_digest?: string
}
interface ResponseEvent {
  type: string
  output_index: number
  delta: string
  text: string
  logprobs?: Entry[]
  arguments: string
  item?: { type: string; name: string; call_id: string; arguments: string }
  response?: {
    status: string
    incomplete_details?: { reason?: string }
    error?: { message: string }
    usage?: Usage
  }
}
function countDelta(out: RunOutput) {
  out.deltas++
  out.firstDeltaAt ??= performance.now()
}
function chatEvent(out: RunOutput, c: ChatChunk) {
  const choice = c.choices?.[0],
    d = choice?.delta
  if (d?.content || d?.reasoning_content || d?.tool_calls?.length) countDelta(out)
  out.content += d?.content ?? ''
  out.reasoning += d?.reasoning_content ?? ''
  if (choice?.logprobs)
    out.logprobs = {
      content: out.logprobs.content.concat(choice.logprobs.content ?? []),
      reasoning: out.logprobs.reasoning.concat(choice.logprobs.reasoning_content ?? []),
    }
  for (const entry of d?.tool_calls ?? []) {
    const calls = out.toolCalls.slice(),
      prev = calls[entry.index]
    calls[entry.index] = {
      id: entry.id ?? prev?.id ?? '',
      type: 'function',
      function: {
        name: entry.function.name ?? prev?.function.name ?? '',
        arguments: (prev?.function.arguments ?? '') + (entry.function.arguments ?? ''),
      },
    }
    out.toolCalls = calls
  }
  out.finish = choice?.finish_reason ?? out.finish
  out.trace = tokenTrace(c) ?? out.trace
  out.usage = c.usage ?? out.usage
  out.timings = c.timings ?? out.timings
  if (c.id_slot !== undefined) out.id_slot = c.id_slot
  if (c.session_digest !== undefined) out.session_digest = c.session_digest
}
function responseEvent(out: RunOutput, e: ResponseEvent, callIndices: Map<number, number>) {
  switch (e.type) {
    case 'response.output_item.added':
    case 'response.output_item.done': {
      if (e.item?.type !== 'function_call') break
      const calls = out.toolCalls.slice(),
        index = callIndices.get(e.output_index) ?? calls.length
      callIndices.set(e.output_index, index)
      calls[index] = {
        type: 'function',
        id: e.item.call_id,
        function: { name: e.item.name, arguments: e.item.arguments },
      }
      out.toolCalls = calls
      break
    }
    case 'response.function_call_arguments.delta':
    case 'response.function_call_arguments.done': {
      const index = callIndices.get(e.output_index)
      if (index === undefined) throw new Error('Received arguments before a function call.')
      if (e.type.endsWith('.delta') && e.delta) countDelta(out)
      const calls = out.toolCalls.slice(),
        call = calls[index]!
      calls[index] = {
        ...call,
        function: {
          ...call.function,
          arguments: e.type.endsWith('.done') ? e.arguments : call.function.arguments + e.delta,
        },
      }
      out.toolCalls = calls
      break
    }
    case 'response.output_text.delta':
    case 'response.output_text.done':
    case 'response.reasoning_summary_text.delta':
    case 'response.reasoning_summary_text.done': {
      const ch = e.type.includes('reasoning') ? 'reasoning' : 'content',
        done = e.type.endsWith('.done')
      if (!done && e.delta) countDelta(out)
      out[ch] = done ? e.text : out[ch] + e.delta
      if (e.logprobs)
        out.logprobs = {
          ...out.logprobs,
          [ch]: done ? e.logprobs : out.logprobs[ch].concat(e.logprobs),
        }
      break
    }
    case 'response.completed':
    case 'response.incomplete':
    case 'response.failed': {
      out.status =
        e.type === 'response.completed'
          ? 'completed'
          : e.type === 'response.failed'
            ? 'failed'
            : 'incomplete'
      out.finish = e.response?.incomplete_details?.reason ?? out.status
      out.usage = e.response?.usage ?? null
      if (out.status === 'failed')
        throw new Error(e.response?.error?.message ?? 'The server failed to finish the response.')
    }
  }
}
export type FetchChat = (input: string, init: RequestInit) => Promise<Response>
export async function streamRun(
  request: ChatRequest,
  signal: AbortSignal,
  update: (value: RunOutput) => void,
  send: FetchChat = fetch,
): Promise<RunOutput> {
  const out = emptyOutput(),
    indices = new Map<number, number>()
  try {
    signal.throwIfAborted()
    const response = await send(request.endpoint, {
      method: 'POST',
      signal,
      headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
      body: request.text,
    })
    out.requestId = response.headers.get('x-request-id') ?? ''
    out.httpStatus = response.status
    update({ ...out })
    if (!response.ok) {
      const text = await response.text()
      let data: unknown
      try {
        data = JSON.parse(text)
      } catch {
        /* plain HTTP error */
      }
      out.error = describeFailure(
        {
          status: response.status,
          text,
          data,
          odd: false,
          retryAfter: response.headers.get('retry-after') ?? undefined,
        },
        null,
        request.endpoint,
        'openai',
      )
      out.status = 'failed'
    } else {
      if (!response.body) throw new Error('The server returned no event stream.')
      for await (const event of events(response.body)) {
        signal.throwIfAborted()
        if (event.data === '[DONE]' && request.protocol === 'chat') {
          out.status = 'completed'
          break
        }
        const e = JSON.parse(event.data)
        if (!isRecord(e)) throw new Error('Expected an SSE event object.')
        if (e.error || e.type === 'error' || event.name === 'error')
          throw new Error(
            String(isRecord(e.error) ? e.error.message : (e.message ?? e.error ?? 'Stream error')),
          )
        if (request.protocol === 'chat') chatEvent(out, e as ChatChunk)
        else responseEvent(out, { ...e, type: e.type ?? event.name } as ResponseEvent, indices)
        if (out.status !== 'running') break
        update({ ...out })
      }
      if (out.status === 'running') throw new Error('The stream ended before its terminal event.')
    }
  } catch (error) {
    out.status = signal.aborted ? 'stopped' : 'failed'
    if (!signal.aborted) {
      const message = error instanceof Error ? error.message : String(error)
      out.error =
        out.httpStatus === undefined
          ? describeFailure(
              { text: '', data: null, odd: false, net: message },
              null,
              request.endpoint,
              'openai',
            )
          : { title: 'Generation stream failed', help: message, lines: [] }
    }
  }
  update({ ...out })
  return out
}
