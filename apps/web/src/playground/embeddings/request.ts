import { imagePayloadError, MAX_IMAGES } from '../images'
import { isRecord, type EmbeddingModel } from '../models'

export const DETAILS = ['auto', 'low', 'high', 'original'] as const
type Detail = (typeof DETAILS)[number]
export type Part =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string; detail?: Detail } }
export type Item = string | { content: Part[] }
export interface EmbeddingRequest {
  model: string
  input: Item | Item[]
  dimensions?: number
  encoding_format?: 'float' | 'base64'
  instruction?: string
  user?: string
}

export const SDK_FIELDS = ['model', 'input', 'dimensions', 'encoding_format', 'user'] as const
export const itemsOf = (input: EmbeddingRequest['input']) =>
  Array.isArray(input) ? input : [input]
export const inputOf = (items: Item[], keepArray = false): EmbeddingRequest['input'] =>
  items.length === 1 && !keepArray ? items[0]! : items
export const partsOf = (item: Item): Part[] =>
  typeof item === 'string' ? [{ type: 'text', text: item }] : item.content
export const imagePart = (url: string): Part => ({ type: 'image_url', image_url: { url } })

function only(o: Record<string, unknown>, keys: readonly string[]) {
  return Object.keys(o).every((k) => keys.includes(k))
}
function isPart(part: unknown): part is Part {
  if (!isRecord(part)) return false
  if (part.type === 'text') return only(part, ['type', 'text']) && typeof part.text === 'string'
  const im = part.image_url
  return (
    part.type === 'image_url' &&
    only(part, ['type', 'image_url']) &&
    isRecord(im) &&
    only(im, ['url', 'detail']) &&
    typeof im.url === 'string' &&
    (im.detail === undefined || DETAILS.some((d) => d === im.detail))
  )
}
function isItem(item: unknown): item is Item {
  return (
    typeof item === 'string' ||
    (isRecord(item) &&
      only(item, ['content']) &&
      Array.isArray(item.content) &&
      item.content.every(isPart))
  )
}

/** Shape check for form mode and share links. Empty fields stay editable. */
export function parseEmbeddingRequest(text: string): EmbeddingRequest {
  const o: unknown = JSON.parse(text)
  if (!isRecord(o)) throw new Error('Use a JSON object for the request.')
  const extra = Object.keys(o).find((k) => ![...SDK_FIELDS, 'instruction'].includes(k))
  if (extra) throw new Error(`Unknown request field: ${extra}.`)
  if (typeof o.model !== 'string') throw new Error('Set model to an embedding adapter name.')
  if (!(Array.isArray(o.input) ? o.input.every(isItem) : isItem(o.input)))
    throw new Error(
      'Use text or content objects with text and image_url parts. Token IDs are not supported.',
    )
  if (o.dimensions !== undefined && !Number.isSafeInteger(o.dimensions))
    throw new Error('Dimensions must be an integer.')
  if (
    o.encoding_format !== undefined &&
    o.encoding_format !== 'float' &&
    o.encoding_format !== 'base64'
  )
    throw new Error('Use float or base64 for encoding_format.')
  for (const key of ['instruction', 'user'])
    if (o[key] !== undefined && typeof o[key] !== 'string')
      throw new Error(`${key} must be a string.`)
  return o as unknown as EmbeddingRequest
}

export function requestProblem(request: EmbeddingRequest, card?: EmbeddingModel): string | null {
  if (!card) return 'Select a listed embedding adapter.'
  const d = request.dimensions
  if (d !== undefined && (!Number.isInteger(d) || d < card.sizes[0]! || d > card.dimensions))
    return `Use ${card.sizes[0]}–${card.dimensions} dimensions.`
  const items = itemsOf(request.input)
  if (!items.length || items.length > 2048) return 'Send between 1 and 2,048 items.'
  let images = 0
  for (const [i, item] of items.entries()) {
    const parts = partsOf(item)
    if (!parts.length || parts.every((p) => p.type === 'text' && !p.text.length))
      return `Add text or an image to item ${i + 1}.`
    for (const p of parts)
      if (p.type === 'image_url') {
        if (!card.vision)
          return 'Images need vision. Use --vision on or --vision dynamic, or remove the images.'
        if (++images > MAX_IMAGES) return `Send at most ${MAX_IMAGES} images per request.`
        const url = p.image_url.url
        const problem = url.startsWith('http:')
          ? 'Use HTTPS for remote images.'
          : imagePayloadError(url)
        if (problem) return `Item ${i + 1}: ${problem}`
      }
  }
  return null
}

export function itemLabel(item: Item, index: number) {
  const text = partsOf(item)
    .filter((p) => p.type === 'text')
    .map((p) => p.text)
    .join(' ')
    .trim()
  return `${index + 1}. ${text.slice(0, 90) || 'Image'}${text.length > 90 ? '…' : ''}`
}
