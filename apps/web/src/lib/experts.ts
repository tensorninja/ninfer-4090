// MoE expert routing, from GET /experts.
//
// The engine reports cumulative counts since it started: for every routed visit (a MoE layer on
// one pass of the loop) and every expert, the number of tokens the router sent there, split into
// prefill (prompt reads, including decision and embedding states and branches) and decode (decode
// and speculative-verify columns). Every token picks `top_k` experts at every visit, so a row's
// token count is its sum divided by `top_k`.
//
// The dashboard reads the counts two ways. Since start is the cumulative matrix as reported. Live
// differences successive polls and keeps an exponentially decayed matrix, so the map shows where
// recent tokens went and fades within seconds once traffic stops.
//
// Nothing here assumes a shape. Inkling 2 Mini reports 48 visits by 128 experts, and
// Qwen3.6-35B-A3B reports 40 layers and an MTP row by 256 experts.

export interface ExpertRow {
  label: string
  layer: number
  pass: number
}

/** One cumulative snapshot. Counts are row-major: `row * experts + expert`. */
export interface ExpertCounts {
  modelId: string
  timestamp: number
  experts: number
  topK: number
  rows: ExpertRow[]
  prefill: Float64Array
  decode: Float64Array
}

export type ExpertsReply =
  /** The model is still loading; ask again. */
  | { kind: 'loading' }
  /** A dense model: there is no routing to show. */
  | { kind: 'dense' }
  | { kind: 'counts'; counts: ExpertCounts }

const isCount = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0

function countArray(value: unknown, length: number): Float64Array | null {
  if (!Array.isArray(value) || value.length !== length) return null
  const out = new Float64Array(length)
  for (let index = 0; index < length; index += 1) {
    const item: unknown = value[index]
    if (!isCount(item)) return null
    out[index] = item
  }
  return out
}

function parseRow(value: unknown): ExpertRow | null {
  if (typeof value !== 'object' || value === null) return null
  const { label, layer, pass } = value as Record<string, unknown>
  if (typeof label !== 'string' || !isCount(layer) || !isCount(pass) || pass < 1) return null
  return { label, layer, pass }
}

/** Validates a GET /experts body. Returns null for anything that breaks the contract. */
export function parseExperts(body: unknown): ExpertsReply | null {
  if (typeof body !== 'object' || body === null) return null
  const reply = body as Record<string, unknown>
  if (reply.attached !== true) return reply.attached === false ? { kind: 'loading' } : null
  if (reply.available === false) return { kind: 'dense' }
  if (reply.available !== true) return null

  const { model_id, timestamp_unix_ms, experts, top_k, rows } = reply
  if (typeof model_id !== 'string' || typeof timestamp_unix_ms !== 'number') return null
  if (!isCount(experts) || experts < 1 || !isCount(top_k) || top_k < 1 || top_k > experts)
    return null
  if (!Array.isArray(rows) || rows.length === 0) return null
  const parsedRows: ExpertRow[] = []
  for (const row of rows) {
    const parsed = parseRow(row)
    if (parsed === null) return null
    parsedRows.push(parsed)
  }
  const prefill = countArray(reply.prefill, parsedRows.length * experts)
  const decode = countArray(reply.decode, parsedRows.length * experts)
  if (prefill === null || decode === null) return null
  return {
    kind: 'counts',
    counts: {
      modelId: model_id,
      timestamp: timestamp_unix_ms,
      experts,
      topK: top_k,
      rows: parsedRows,
      prefill,
      decode,
    },
  }
}

// --- live mode ---------------------------------------------------------------------------------

/** Half-life of the live matrix and the routed-token rate. */
export const HALF_LIFE_MS = 4000

export interface PhaseCounts {
  prefill: Float64Array
  decode: Float64Array
}

export interface ExpertsFeed {
  /** The latest cumulative snapshot. */
  counts: ExpertCounts
  /** Counts that arrived between polls, halved every HALF_LIFE_MS. */
  recent: PhaseCounts
  /** Tokens per second through the routed layers, smoothed with the same half-life. */
  tokensPerSecond: { prefill: number; decode: number }
}

function sameShape(a: ExpertCounts, b: ExpertCounts): boolean {
  return (
    a.modelId === b.modelId &&
    a.experts === b.experts &&
    a.topK === b.topK &&
    a.rows.length === b.rows.length &&
    a.rows.every(
      (row, index) =>
        row.label === b.rows[index]!.label &&
        row.layer === b.rows[index]!.layer &&
        row.pass === b.rows[index]!.pass,
    )
  )
}

function delta(next: Float64Array, previous: Float64Array): Float64Array | null {
  const out = new Float64Array(next.length)
  for (let index = 0; index < next.length; index += 1) {
    const step = next[index]! - previous[index]!
    if (step < 0) return null
    out[index] = step
  }
  return out
}

/**
 * Tokens through the routed layers, counted at the busiest visit: the MTP row of a Qwen model sees
 * fewer tokens than the layers. Takes visit-ordered counts, not layer sums.
 */
export function routedTokens(counts: Float64Array, experts: number, topK: number): number {
  let best = 0
  for (let start = 0; start < counts.length; start += experts) {
    let sum = 0
    for (let expert = 0; expert < experts; expert += 1) sum += counts[start + expert]!
    if (sum > best) best = sum
  }
  return best / topK
}

function fresh(counts: ExpertCounts): ExpertsFeed {
  const size = counts.rows.length * counts.experts
  return {
    counts,
    recent: { prefill: new Float64Array(size), decode: new Float64Array(size) },
    tokensPerSecond: { prefill: 0, decode: 0 },
  }
}

/**
 * Folds one poll into the live feed.
 *
 * Counts only grow while one server runs. A count that shrinks, a timestamp that goes back, or a
 * different model or shape means the server restarted, and the feed starts over from the new
 * snapshot: its counts accumulated at unknown times, so none of them count as recent.
 */
export function advance(feed: ExpertsFeed | null, next: ExpertCounts): ExpertsFeed {
  if (feed === null || !sameShape(feed.counts, next)) return fresh(next)
  const elapsed = next.timestamp - feed.counts.timestamp
  if (elapsed < 0) return fresh(next)
  const prefill = delta(next.prefill, feed.counts.prefill)
  const decode = delta(next.decode, feed.counts.decode)
  if (prefill === null || decode === null) return fresh(next)

  const keep = 0.5 ** (elapsed / HALF_LIFE_MS)
  // The step's counts arrived at unknown times across the interval. Spread evenly, their mean
  // weight is (1 - keep) / (elapsed · ln 2 / half-life), which makes a steady rate settle at
  // rate · half-life / ln 2 whatever the poll spacing, and keeps a long gap from landing as new.
  const weight = elapsed === 0 ? 1 : (1 - keep) / ((elapsed * Math.LN2) / HALF_LIFE_MS)
  const decay = (recent: Float64Array, step: Float64Array) =>
    recent.map((value, index) => value * keep + step[index]! * weight)
  const smooth = (previous: number, step: Float64Array) =>
    elapsed === 0
      ? previous
      : previous * keep +
        (routedTokens(step, next.experts, next.topK) / (elapsed / 1000)) * (1 - keep)

  return {
    counts: next,
    recent: {
      prefill: decay(feed.recent.prefill, prefill),
      decode: decay(feed.recent.decode, decode),
    },
    tokensPerSecond: {
      prefill: smooth(feed.tokensPerSecond.prefill, prefill),
      decode: smooth(feed.tokensPerSecond.decode, decode),
    },
  }
}

// --- views -------------------------------------------------------------------------------------

export type ExpertPhase = 'all' | 'prefill' | 'decode'
export type ExpertGrouping = 'visits' | 'layers'
export type ExpertOrder = 'id' | 'use'

export function selectPhase(counts: PhaseCounts, phase: ExpertPhase): Float64Array {
  if (phase === 'prefill') return counts.prefill
  if (phase === 'decode') return counts.decode
  return counts.prefill.map((value, index) => value + counts.decode[index]!)
}

export function routedTokensPerSecond(feed: ExpertsFeed, phase: ExpertPhase): number {
  const { prefill, decode } = feed.tokensPerSecond
  return phase === 'prefill' ? prefill : phase === 'decode' ? decode : prefill + decode
}

export interface MatrixRow {
  label: string
  layer: number
  /** The loop pass; null for a layer row that sums several passes. */
  pass: number | null
  /** Passes summed into this row. */
  passes: number[]
  /** The layer runs on more than one pass of the loop. */
  looped: boolean
}

export interface ExpertMatrix {
  rows: MatrixRow[]
  experts: number
  topK: number
  /** Row-major, `row * experts + expert`. */
  counts: Float64Array
  rowTotals: Float64Array
}

/**
 * Arranges counts as visits (one row per pass of each layer, in execution order) or layers (one
 * row per layer, summing its passes, in layer order, labelled `L6`).
 */
export function buildMatrix(
  rows: readonly ExpertRow[],
  counts: Float64Array,
  experts: number,
  topK: number,
  grouping: ExpertGrouping,
): ExpertMatrix {
  const passesOf = new Map<number, number[]>()
  rows.forEach((row) => passesOf.set(row.layer, [...(passesOf.get(row.layer) ?? []), row.pass]))
  const looped = (layer: number) => passesOf.get(layer)!.length > 1

  let out: MatrixRow[]
  let sources: number[][]
  if (grouping === 'visits') {
    out = rows.map((row) => ({
      label: row.label,
      layer: row.layer,
      pass: row.pass,
      passes: [row.pass],
      looped: looped(row.layer),
    }))
    sources = rows.map((_row, index) => [index])
  } else {
    const layers = [...passesOf.keys()].sort((a, b) => a - b)
    out = layers.map((layer) => {
      const passes = [...passesOf.get(layer)!].sort((a, b) => a - b)
      return {
        label: `L${layer}`,
        layer,
        pass: passes.length === 1 ? passes[0]! : null,
        passes,
        looped: passes.length > 1,
      }
    })
    sources = layers.map((layer) =>
      rows.flatMap((row, index) => (row.layer === layer ? [index] : [])),
    )
  }

  const matrix = new Float64Array(out.length * experts)
  const rowTotals = new Float64Array(out.length)
  sources.forEach((indices, target) => {
    for (const source of indices) {
      for (let expert = 0; expert < experts; expert += 1) {
        const value = counts[source * experts + expert]!
        matrix[target * experts + expert] += value
        rowTotals[target] += value
      }
    }
  })
  return { rows: out, experts, topK, counts: matrix, rowTotals }
}

/**
 * Whether a separator belongs above each row: where the pass changes, where the loop block starts
 * or ends, or where execution jumps to a layer that is not the next one.
 */
export function rowBoundaries(rows: readonly MatrixRow[]): boolean[] {
  return rows.map((row, index) => {
    const previous = rows[index - 1]
    if (previous === undefined) return false
    return (
      row.pass !== previous.pass ||
      row.looped !== previous.looped ||
      row.layer !== previous.layer + 1
    )
  })
}

/**
 * The share of a row's tokens that went to an expert: count / (row sum / top_k). A row's shares
 * add up to top_k, uniform routing gives every expert top_k / experts, and 1 means every token at
 * that visit used the expert.
 */
export function share(matrix: ExpertMatrix, row: number, expert: number): number {
  const total = matrix.rowTotals[row]!
  return total === 0 ? 0 : (matrix.counts[row * matrix.experts + expert]! * matrix.topK) / total
}

export function uniformShare(matrix: Pick<ExpertMatrix, 'experts' | 'topK'>): number {
  return matrix.topK / matrix.experts
}

export function maxShare(matrix: ExpertMatrix): number {
  let best = 0
  for (let row = 0; row < matrix.rows.length; row += 1) {
    for (let expert = 0; expert < matrix.experts; expert += 1) {
      best = Math.max(best, share(matrix, row, expert))
    }
  }
  return best
}

/**
 * exp(entropy) of each row's distribution over experts: how many equally used experts would give
 * the same spread. It runs from top_k (every token picks the same experts) to `experts` (uniform).
 * NaN for a row that routed nothing.
 */
export function effectiveExperts(matrix: ExpertMatrix): Float64Array {
  return matrix.rowTotals.map((total, row) => {
    if (total === 0) return Number.NaN
    let entropy = 0
    for (let expert = 0; expert < matrix.experts; expert += 1) {
      const p = matrix.counts[row * matrix.experts + expert]! / total
      if (p > 0) entropy -= p * Math.log(p)
    }
    return Math.exp(entropy)
  })
}

/** Mean of the rows that routed anything; null when none did. */
export function meanEffectiveExperts(matrix: ExpertMatrix): number | null {
  const values = [...effectiveExperts(matrix)].filter((value) => !Number.isNaN(value))
  return values.length === 0 ? null : values.reduce((sum, value) => sum + value, 0) / values.length
}

/** Per-expert totals over every row. */
export function expertTotals(counts: Float64Array, experts: number): Float64Array {
  const totals = new Float64Array(experts)
  counts.forEach((value, index) => (totals[index % experts] += value))
  return totals
}

/** Experts no row ever routed to, by id. */
export function neverUsed(counts: Float64Array, experts: number): number[] {
  const totals = expertTotals(counts, experts)
  return [...totals.keys()].filter((expert) => totals[expert] === 0)
}

/** For each row, how many experts it never routed to. */
export function rowZeros(matrix: ExpertMatrix): number[] {
  return matrix.rows.map((_row, index) => {
    let zeros = 0
    for (let expert = 0; expert < matrix.experts; expert += 1)
      if (matrix.counts[index * matrix.experts + expert] === 0) zeros += 1
    return zeros
  })
}

/** Expert ids in display order: by id, or by total count descending with ties by id. */
export function expertOrder(counts: Float64Array, experts: number, order: ExpertOrder): number[] {
  const ids = Array.from({ length: experts }, (_value, index) => index)
  if (order === 'id') return ids
  const totals = expertTotals(counts, experts)
  return ids.sort((a, b) => totals[b]! - totals[a]! || a - b)
}

/**
 * Colour position of a share on the heat map's scale, from 0 to 1: the square root of the share
 * over the scale's top. The square root lifts the uniform share well clear of zero, so a map of
 * near-uniform routing still reads as evenly coloured rather than blank beside one hot expert.
 */
export function heatPosition(value: number, top: number): number {
  if (top <= 0 || value <= 0) return 0
  return Math.sqrt(Math.min(1, value / top))
}

/** Top of the colour scale: the hottest cell, but never below twice the uniform share. */
export function scaleTop(matrix: ExpertMatrix): number {
  return Math.max(maxShare(matrix), 2 * uniformShare(matrix))
}
