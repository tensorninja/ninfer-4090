import type { Sampling } from '../../lib/records'
import { requestId } from '../engine'
import { EFFORT_NAMES, isRecord } from '../models'

export type Protocol = 'chat' | 'responses'
export type Part =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string; detail?: 'auto' | 'low' | 'high' | 'original' } }
  | { type: 'video_url'; video_url: { url: string } }
export interface ToolCall {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}
export interface Tool {
  type: 'function'
  function: {
    name: string
    description?: string
    parameters?: Record<string, unknown>
    strict?: false | null
  }
}
export type Message =
  | { role: 'user'; content: string | Part[] }
  | { role: 'assistant'; content?: string | null; reasoning?: string; tool_calls?: ToolCall[] }
  | { role: 'tool'; call_id: string; content: string | Part[] }
export interface Conversation {
  system: string
  messages: Message[]
  tools: Tool[]
  tool_choice: 'auto' | 'none'
}
export interface ColumnSettings extends Partial<Sampling> {
  id: string
  model: string
  protocol: Protocol
  effort?: string | number
  systemOverride?: string
  maxTokens?: number
  stop?: string[]
  preserve_thinking?: boolean
  logprobs: { on: boolean; top: number }
}
export interface ChatWorkspace {
  version: 1
  conversation: Conversation
  columns: ColumnSettings[]
}
export const MAX_COLUMNS = 4
export const FUNCTION_NAME = /^[A-Za-z0-9_-]{1,64}$/
export const samplingFields = [
  'temperature',
  'top_p',
  'top_k',
  'min_p',
  'presence_penalty',
  'frequency_penalty',
  'seed',
] as const
export const freshColumn = (preset: Partial<Omit<ColumnSettings, 'id'>> = {}): ColumnSettings => ({
  model: '',
  protocol: 'chat',
  logprobs: { on: false, top: 0 },
  ...preset,
  id: requestId(),
})
export const conversationWith = (content: string): Conversation => ({
  system: '',
  messages: [{ role: 'user', content }],
  tools: [],
  tool_choice: 'auto',
})
export const freshWorkspace = (): ChatWorkspace => ({
  version: 1,
  conversation: conversationWith(''),
  columns: [freshColumn()],
})

function only(o: Record<string, unknown>, keys: string[]) {
  return Object.keys(o).every((k) => keys.includes(k))
}
export function isPart(p: unknown): p is Part {
  if (!isRecord(p)) return false
  if (p.type === 'text') return only(p, ['type', 'text']) && typeof p.text === 'string'
  if (p.type !== 'image_url' && p.type !== 'video_url') return false
  const media = p[p.type]
  return (
    only(p, ['type', p.type]) &&
    isRecord(media) &&
    typeof media.url === 'string' &&
    only(media, p.type === 'image_url' ? ['url', 'detail'] : ['url']) &&
    (media.detail === undefined ||
      ['auto', 'low', 'high', 'original'].some((d) => d === media.detail))
  )
}
export function parseTools(value: unknown): Tool[] {
  if (!Array.isArray(value)) throw new Error('tools must be an array of function definitions.')
  return value.map((tool, i) => {
    const f = isRecord(tool) && tool.function
    if (
      !isRecord(tool) ||
      tool.type !== 'function' ||
      !only(tool, ['type', 'function']) ||
      !isRecord(f) ||
      !only(f, ['name', 'description', 'parameters', 'strict']) ||
      typeof f.name !== 'string' ||
      !FUNCTION_NAME.test(f.name) ||
      (f.parameters !== undefined && !isRecord(f.parameters)) ||
      (f.description !== undefined && typeof f.description !== 'string') ||
      (f.strict != null && f.strict !== false)
    )
      throw new Error(`tools[${i}]: use a non-strict named function with an object schema.`)
    return tool as unknown as Tool
  })
}
function isCall(c: unknown): c is ToolCall {
  return (
    isRecord(c) &&
    only(c, ['id', 'type', 'function']) &&
    typeof c.id === 'string' &&
    c.type === 'function' &&
    isRecord(c.function) &&
    only(c.function, ['name', 'arguments']) &&
    typeof c.function.name === 'string' &&
    typeof c.function.arguments === 'string'
  )
}
export function parseMessage(m: unknown, i: number): Message {
  if (isRecord(m)) {
    const parts =
      typeof m.content === 'string' || (Array.isArray(m.content) && m.content.every(isPart))
    if (m.role === 'user' && parts && only(m, ['role', 'content'])) return m as Message
    if (
      m.role === 'tool' &&
      parts &&
      typeof m.call_id === 'string' &&
      only(m, ['role', 'content', 'call_id'])
    )
      return m as Message
    if (
      m.role === 'assistant' &&
      only(m, ['role', 'content', 'reasoning', 'tool_calls']) &&
      (typeof m.content === 'string' || m.content == null) &&
      (m.reasoning === undefined || typeof m.reasoning === 'string') &&
      (m.tool_calls === undefined || (Array.isArray(m.tool_calls) && m.tool_calls.every(isCall))) &&
      (m.content != null || Array.isArray(m.tool_calls))
    )
      return m as Message
  }
  throw new Error(`messages[${i}]: check the role, content parts, reasoning and tool call fields.`)
}
export function parseConversation(c: unknown): Conversation {
  if (
    !isRecord(c) ||
    typeof c.system !== 'string' ||
    !Array.isArray(c.messages) ||
    !only(c, ['system', 'messages', 'tools', 'tool_choice'])
  )
    throw new Error('Use a conversation with system text, messages and tools.')
  if (c.tool_choice !== 'auto' && c.tool_choice !== 'none')
    throw new Error('tool_choice must be auto or none.')
  return {
    system: c.system,
    messages: c.messages.map(parseMessage),
    tools: parseTools(c.tools),
    tool_choice: c.tool_choice,
  }
}
export function validSeed(seed: unknown) {
  return typeof seed === 'number'
    ? Number.isSafeInteger(seed) && seed >= 0
    : typeof seed === 'string' &&
        /^(0|[1-9]\d{0,19})$/.test(seed) &&
        BigInt(seed) <= 0xffffffffffffffffn
}
function parseColumn(c: unknown): ColumnSettings {
  if (
    !isRecord(c) ||
    !only(c, [
      'id',
      'model',
      'protocol',
      'effort',
      'systemOverride',
      'maxTokens',
      'stop',
      'preserve_thinking',
      'logprobs',
      ...samplingFields,
    ]) ||
    typeof c.id !== 'string' ||
    !c.id ||
    typeof c.model !== 'string' ||
    (c.protocol !== 'chat' && c.protocol !== 'responses')
  )
    throw new Error('Each column needs an id, model and protocol.')
  if (
    !isRecord(c.logprobs) ||
    typeof c.logprobs.on !== 'boolean' ||
    typeof c.logprobs.top !== 'number' ||
    !Number.isInteger(c.logprobs.top) ||
    c.logprobs.top < 0 ||
    c.logprobs.top > 20
  )
    throw new Error('Set logprobs.on and use 0–20 top alternatives.')
  for (const key of samplingFields) {
    const v = c[key]
    if (
      v !== undefined &&
      !(key === 'seed' ? validSeed(v) : typeof v === 'number' && Number.isFinite(v))
    )
      throw new Error(`Invalid column ${key}.`)
  }
  if (
    c.effort !== undefined &&
    !EFFORT_NAMES.some((e) => e === c.effort) &&
    !(typeof c.effort === 'number' && c.effort >= 0 && c.effort <= 0.99)
  )
    throw new Error('Unknown reasoning effort.')
  if (
    (c.systemOverride !== undefined && typeof c.systemOverride !== 'string') ||
    (c.preserve_thinking !== undefined && typeof c.preserve_thinking !== 'boolean') ||
    (c.stop !== undefined &&
      (!Array.isArray(c.stop) || !c.stop.every((s) => typeof s === 'string'))) ||
    (c.maxTokens !== undefined && !Number.isSafeInteger(c.maxTokens))
  )
    throw new Error('Invalid column settings.')
  return c as unknown as ColumnSettings
}
export function parseWorkspace(value: unknown): ChatWorkspace {
  if (
    !isRecord(value) ||
    value.version !== 1 ||
    !Array.isArray(value.columns) ||
    !value.columns.length ||
    value.columns.length > MAX_COLUMNS
  )
    throw new Error('Use a version 1 chat workspace with 1–4 columns.')
  const columns = value.columns.map(parseColumn)
  if (new Set(columns.map((c) => c.id)).size !== columns.length)
    throw new Error('Column ids must be unique.')
  return { version: 1, columns, conversation: parseConversation(value.conversation) }
}
