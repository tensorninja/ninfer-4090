import { CHAT, isRecord } from '../models'
import {
  FUNCTION_NAME,
  parseConversation,
  samplingFields,
  validSeed,
  type Conversation,
  type ColumnSettings,
  type Message,
  type Part,
  type Protocol,
} from './model'

export const capabilities = {
  chat: { endpoint: CHAT, unavailable: [] as readonly string[], minMaxTokens: 1 },
  responses: {
    endpoint: '/v1/responses',
    unavailable: [
      'top_k',
      'min_p',
      'presence_penalty',
      'frequency_penalty',
      'seed',
      'stop',
    ] as readonly string[],
    minMaxTokens: 16,
  },
}
export interface ChatRequest {
  protocol: Protocol
  endpoint: string
  text: string
  unavailable: string[]
}
export function chatMessages(conversation: Conversation, system = conversation.system) {
  const messages: Record<string, unknown>[] = system ? [{ role: 'system', content: system }] : []
  for (const m of conversation.messages) {
    if (m.role === 'assistant') {
      const { reasoning, ...rest } = m
      messages.push({ ...rest, reasoning_content: reasoning })
    } else if (m.role === 'tool')
      messages.push({ role: m.role, tool_call_id: m.call_id, content: m.content })
    else messages.push(m)
  }
  return messages
}

/** Accept the conversation portion of a pasted Chat Completions body. Do not lose fields inside a turn. */
export function parseChatBody(text: string): Conversation {
  const o: unknown = JSON.parse(text)
  if (!isRecord(o) || !Array.isArray(o.messages))
    throw new Error('Use an object with a messages array.')
  let system = ''
  const messages: unknown[] = []
  for (const [i, m] of o.messages.entries()) {
    if (!isRecord(m)) throw new Error(`messages[${i}] must be an object.`)
    if (m.role === 'system') {
      if (i !== 0 || typeof m.content !== 'string' || Object.keys(m).length !== 2)
        throw new Error('Use one leading system message with text content.')
      system = m.content
    } else if (m.role === 'assistant') {
      if ('reasoning' in m) throw new Error(`messages[${i}]: use reasoning_content.`)
      const { reasoning_content, ...rest } = m
      messages.push({ ...rest, reasoning: reasoning_content })
    } else if (m.role === 'tool') {
      if ('call_id' in m) throw new Error(`messages[${i}]: use tool_call_id.`)
      const { tool_call_id, ...rest } = m
      messages.push({ ...rest, call_id: tool_call_id })
    } else messages.push(m)
  }
  const conversation = parseConversation({
    system,
    messages,
    tools: o.tools === undefined ? [] : o.tools,
    tool_choice: o.tool_choice === undefined ? 'auto' : o.tool_choice,
  })
  checkHistory(conversation.messages)
  return conversation
}

/** Drafts can hold an unfinished tool call; pasted and sent requests cannot. */
function checkHistory(messages: Message[]) {
  if (!messages.length) throw new Error('Add a message before running.')
  for (const [i, m] of messages.entries()) {
    if (m.role === 'tool' && !m.call_id) throw new Error(`messages[${i}]: set the tool_call_id.`)
    if (m.role !== 'assistant') continue
    if (m.content == null && !m.tool_calls?.length)
      throw new Error(`messages[${i}]: an assistant needs content or a tool call.`)
    for (const [j, call] of (m.tool_calls ?? []).entries()) {
      const path = `messages[${i}].tool_calls[${j}]`
      if (!call.id || !FUNCTION_NAME.test(call.function.name))
        throw new Error(`${path}: set the id and a valid function name.`)
      let args: unknown
      try {
        args = JSON.parse(call.function.arguments)
      } catch {
        /* Report the call's path below. */
      }
      if (!isRecord(args)) throw new Error(`${path}.function.arguments must encode a JSON object.`)
    }
  }
}
function inputPart(p: Part, tool: boolean) {
  if (p.type === 'text') return { type: 'input_text', text: p.text }
  if (p.type === 'image_url') {
    if (p.image_url.detail && p.image_url.detail !== 'auto')
      throw new Error(
        'Responses accepts only auto image detail. Change the detail or use Chat Completions.',
      )
    return { type: 'input_image', image_url: p.image_url.url, detail: p.image_url.detail }
  }
  if (tool) throw new Error('Responses tool results cannot contain video.')
  return { type: 'input_video', video_url: p.video_url.url }
}
function responseItems(messages: Message[]) {
  const input: Record<string, unknown>[] = []
  for (const m of messages) {
    if (m.role === 'assistant') {
      if (m.reasoning)
        input.push({ type: 'reasoning', summary: [{ type: 'summary_text', text: m.reasoning }] })
      if (m.content || !m.tool_calls?.length)
        input.push({
          type: 'message',
          role: 'assistant',
          content: [{ type: 'output_text', text: m.content ?? '' }],
        })
      for (const call of m.tool_calls ?? [])
        input.push({
          type: 'function_call',
          call_id: call.id,
          name: call.function.name,
          arguments: call.function.arguments,
        })
    } else if (m.role === 'tool')
      input.push({
        type: 'function_call_output',
        call_id: m.call_id,
        output:
          typeof m.content === 'string' ? m.content : m.content.map((p) => inputPart(p, true)),
      })
    else
      input.push({
        type: 'message',
        role: 'user',
        content:
          typeof m.content === 'string'
            ? [{ type: 'input_text', text: m.content }]
            : m.content.map((p) => inputPart(p, false)),
      })
  }
  return input
}

/** `text` is authoritative, including a pinned uint64 seed that cannot pass through JSON.stringify as a number. */
export function buildRequest(conversation: Conversation, column: ColumnSettings): ChatRequest {
  const { protocol, logprobs, maxTokens, effort } = column
  const cap = capabilities[protocol]
  if (!column.model.trim()) throw new Error('Select a generation model.')
  checkHistory(conversation.messages)
  if (maxTokens !== undefined && (!Number.isSafeInteger(maxTokens) || maxTokens < cap.minMaxTokens))
    throw new Error(`Use a token limit of at least ${cap.minMaxTokens} for ${protocol}.`)
  if (!Number.isInteger(logprobs.top) || logprobs.top < 0 || logprobs.top > 20)
    throw new Error('Use 0–20 top logprobs.')
  const unavailable = cap.unavailable.filter((k) => column[k as keyof ColumnSettings] !== undefined)
  const system = column.systemOverride ?? conversation.system
  const body: Record<string, unknown> = {
    model: column.model,
    stream: true,
    tool_choice: conversation.tool_choice,
    preserve_thinking: column.preserve_thinking,
  }
  if (protocol === 'chat')
    Object.assign(body, {
      messages: chatMessages(conversation, system),
      tools: conversation.tools.length ? conversation.tools : undefined,
      reasoning_effort: effort,
      stream_options: { include_usage: true },
      max_completion_tokens: maxTokens,
      stop: column.stop,
      // The token trace is a Chat Completions extension; Responses rejects the field.
      ...(logprobs.on
        ? { logprobs: true, top_logprobs: logprobs.top, return_token_ids: true }
        : {}),
    })
  else
    Object.assign(body, {
      instructions: system || undefined,
      input: responseItems(conversation.messages),
      tools: conversation.tools.length
        ? conversation.tools.map((t) => ({ type: t.type, ...t.function }))
        : undefined,
      reasoning: effort !== undefined ? { effort } : undefined,
      store: false,
      max_output_tokens: maxTokens,
      ...(logprobs.on
        ? { include: ['message.output_text.logprobs'], top_logprobs: logprobs.top }
        : {}),
    })
  for (const k of samplingFields)
    if (k !== 'seed' && !cap.unavailable.includes(k)) body[k] = column[k]
  // Insert the numeric literal only after validating it, never by replacing text inside user content.
  let text = JSON.stringify(body)
  if (protocol === 'chat' && column.seed !== undefined) {
    if (!validSeed(column.seed)) throw new Error('Use an unsigned 64-bit integer seed.')
    text = text.slice(0, -1) + `,"seed":${column.seed}}`
  }
  return { protocol, endpoint: cap.endpoint, text, unavailable }
}
