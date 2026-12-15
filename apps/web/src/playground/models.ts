// The System One models this server answers, from GET /typesafe/v1/models.
//
// Each decision adapter is a model under its own name, and the SDK's default name is served as an
// alias bound to one of them. The pool is fixed when the server starts, so the catalog is read
// once per page load.

import { GLOSSARY, type Definition } from '../lib/glossary'
import type { Protocol } from './request'

export interface ModelCard {
  name: string
  description: string
  release_date: string
  /** The decision adapter that answers; differs from `name` only for the alias. */
  adapter: string
  base: string
  rank: number
  temperature: number
  kv_cache: string
  max_context: number
  prefix_reuse?: boolean
  max_state_tokens?: number
  truncate_states?: boolean
  vision?: boolean
}

export type Catalog =
  | { state: 'loading' }
  | { state: 'ready'; cards: ModelCard[] }
  | { state: 'error'; message: string }

export const modelsPath = (protocol: Protocol) =>
  protocol === 'openai' ? '/v1/models' : '/typesafe/v1/models'

export const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

export const EMBEDDINGS = '/v1/embeddings'
export const CHAT = '/v1/chat/completions'
/** POST `${ADAPTERS}{model}/reload` reloads an adapter from its file. */
export const ADAPTERS = '/v1/adapters/'
export const EFFORT_NAMES = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const

export interface ChatModel {
  id: string
  adapter: boolean
  vision: boolean
  context_window?: number
  reasoning_efforts?: {
    levels: string[]
    default: string | null
    can_disable: boolean
    numeric: { min: number; max: number } | null
  }
  logprobs?: { max_top_logprobs: number }
  /** The lowercase SHA-256 of an adapter's .ninfer file; the base model has none. */
  fingerprint?: string
}

export function parseChatCatalog(data: unknown): ChatModel[] {
  const entries = openaiModels(data, CHAT)
  return entries.map((m) => {
    const e = m.reasoning_efforts,
      l = m.logprobs
    return {
      id: m.id,
      adapter: entries.some((base) => m.id.startsWith(base.id + '-')),
      vision: isRecord(m.modalities) && m.modalities.vision === true,
      context_window: typeof m.context_window === 'number' ? m.context_window : undefined,
      reasoning_efforts:
        isRecord(e) &&
        Array.isArray(e.levels) &&
        e.levels.every((level) => typeof level === 'string')
          ? {
              levels: e.levels,
              default: typeof e.default === 'string' ? e.default : null,
              can_disable: e.can_disable === true,
              numeric:
                isRecord(e.numeric) &&
                typeof e.numeric.min === 'number' &&
                typeof e.numeric.max === 'number'
                  ? { min: e.numeric.min, max: e.numeric.max }
                  : null,
            }
          : undefined,
      logprobs:
        isRecord(l) && typeof l.max_top_logprobs === 'number'
          ? { max_top_logprobs: l.max_top_logprobs }
          : undefined,
      fingerprint: typeof m.fingerprint === 'string' ? m.fingerprint : undefined,
    }
  })
}

function openaiModels(data: unknown, endpoint: string) {
  const models = isRecord(data) && Array.isArray(data.data) ? data.data : []
  return models.filter(
    (m): m is Record<string, unknown> & { id: string } =>
      isRecord(m) &&
      typeof m.id === 'string' &&
      Array.isArray(m.supported_endpoints) &&
      m.supported_endpoints.includes(endpoint),
  )
}

export interface EmbeddingModel {
  id: string
  dimensions: number
  sizes: number[]
  vision: boolean
  maxTokens: number
  instruction: string
}

export function parseEmbeddingCatalog(data: unknown): EmbeddingModel[] {
  return openaiModels(data, EMBEDDINGS).map((m) => {
    const sizes = m.matryoshka_dimensions
    if (
      !Array.isArray(sizes) ||
      !sizes.length ||
      !sizes.every((n, i) => Number.isSafeInteger(n) && n > 0 && (!i || n > sizes[i - 1])) ||
      sizes.at(-1) !== m.embedding_dimensions ||
      typeof m.embedding_dimensions !== 'number' ||
      typeof m.max_item_tokens !== 'number' ||
      typeof m.default_instruction !== 'string'
    )
      throw new Error(`Invalid embedding metadata for ${m.id}.`)
    return {
      id: m.id,
      dimensions: m.embedding_dimensions,
      sizes,
      vision: isRecord(m.modalities) && m.modalities.vision === true,
      maxTokens: m.max_item_tokens,
      instruction: m.default_instruction,
    }
  })
}

export function parseCatalog(data: unknown, protocol: Protocol = 'typesafe'): ModelCard[] {
  if (protocol === 'openai') {
    return openaiModels(data, '/v1/decisions').map((m) => ({
      name: m.id,
      description: 'OpenAI Decisions. Uses a local decision adapter, not Luna.',
      release_date: '',
      adapter: m.id,
      base: '',
      rank: 0,
      temperature: 0,
      kv_cache: '',
      max_context: typeof m.context_window === 'number' ? m.context_window : 0,
      max_state_tokens: typeof m.max_state_tokens === 'number' ? m.max_state_tokens : undefined,
      vision: isRecord(m.modalities) ? m.modalities.vision === true : false,
    }))
  }
  const models = isRecord(data) && Array.isArray(data.models) ? data.models : []
  return models.filter(isRecord).flatMap((m) =>
    typeof m.name === 'string'
      ? [
          {
            name: m.name,
            description: typeof m.description === 'string' ? m.description : '',
            release_date: typeof m.release_date === 'string' ? m.release_date : '',
            adapter: typeof m.adapter === 'string' ? m.adapter : m.name,
            base: typeof m.base === 'string' ? m.base : '',
            rank: typeof m.rank === 'number' ? m.rank : 0,
            temperature: typeof m.temperature === 'number' ? m.temperature : 0,
            kv_cache: typeof m.kv_cache === 'string' ? m.kv_cache : '',
            max_context: typeof m.max_context === 'number' ? m.max_context : 0,
            prefix_reuse: m.prefix_reuse === true,
            max_state_tokens:
              typeof m.max_state_tokens === 'number' ? m.max_state_tokens : undefined,
            truncate_states: typeof m.truncate_states === 'boolean' ? m.truncate_states : undefined,
          },
        ]
      : [],
  )
}

export async function fetchModels(protocol: Protocol, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(modelsPath(protocol), {
    headers: { accept: 'application/json' },
    signal,
  })
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return response.json()
}

export async function fetchCatalog(protocol: Protocol, signal?: AbortSignal): Promise<ModelCard[]> {
  return parseCatalog(await fetchModels(protocol, signal), protocol)
}

/** The SDK alias's card: the one served under a name that is not its adapter's. */
export const aliasCard = (cards: readonly ModelCard[]) => cards.find((c) => c.name !== c.adapter)

/** The model a fresh request names: none when the alias exists, so the server's default answers. */
export function defaultModel(cards: readonly ModelCard[]): string {
  return aliasCard(cards) ? '' : (cards[0]?.name ?? '')
}

/** The card that answers a `model` value; '' is the alias. */
export function cardFor(cards: readonly ModelCard[], model: string): ModelCard | undefined {
  return model ? cards.find((c) => c.name === model) : aliasCard(cards)
}

export interface ModelOption {
  value: string
  label: string
  unknown: boolean
}

/** The picker's options: the alias first as "omit the model", then each adapter by name. */
export function modelOptions(
  cards: readonly ModelCard[],
  current: string,
  protocol: Protocol = 'typesafe',
): ModelOption[] {
  const alias = aliasCard(cards)
  const options: ModelOption[] = []
  if (alias)
    options.push({
      value: '',
      label: `${alias.name} \u2192 ${alias.adapter} (SDK default)`,
      unknown: false,
    })
  for (const card of cards) {
    // The alias named explicitly asks the same adapter, but it is a different request text.
    if (card !== alias || current === card.name) {
      options.push({
        value: card.name,
        label: card === alias ? `${card.name} \u2192 ${card.adapter}` : card.name,
        unknown: false,
      })
    }
  }
  if (!options.some((o) => o.value === current)) {
    options.push({
      value: current,
      label: current
        ? `${current} (unknown)`
        : protocol === 'openai'
          ? '(select a decision model)'
          : '(server default)',
      unknown: true,
    })
  }
  return options
}

/**
 * The caution a decision on KV codec `kv` carries under the fidelity docs/serving.md publishes for
 * the loaded `target`, or null on a codec that target qualifies. Each target has its own bar:
 * Qwen3.8-27B meets kev's on bf16, and Inkling 2 Mini qualifies bf16 and rk4v4 against its FP32
 * reference. An unreported target is cautioned on every codec but bf16.
 */
export function codecCaution(target: string | undefined, kv: string): Definition | null {
  if (!kv) return null
  switch (target) {
    case 'qwen3_8_27b':
      return kv === 'bf16' ? null : GLOSSARY.kvCodecCautionQwen
    case 'inkling2_mini':
      return kv === 'bf16' || kv === 'rk4v4' ? null : GLOSSARY.kvCodecCautionInkling
    default:
      return kv === 'bf16' ? null : GLOSSARY.kvCodecCaution
  }
}
