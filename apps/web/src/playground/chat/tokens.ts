// Token scores as the Tokens view shows them: probability bins for the heatmap, the summary line,
// and the token text with its whitespace made visible.

import type { Entry } from './stream'

/** Lower edges of the probability bins, most probable first. Bin i holds p >= PROB_BINS[i]. */
export const PROB_BINS = [0.95, 0.8, 0.6, 0.4, 0.2, 0.05, 0.01, 0] as const

export function probBin(logprob: number): number {
  const p = Math.exp(logprob)
  const bin = PROB_BINS.findIndex((edge) => p >= edge)
  return bin < 0 ? PROB_BINS.length - 1 : bin
}

export function binLabel(bin: number): string {
  const lo = PROB_BINS[bin]!
  if (bin === 0) return `≥ ${lo * 100}%`
  const hi = PROB_BINS[bin - 1]!
  return lo === 0 ? `< ${hi * 100}%` : `${lo * 100}–${hi * 100}%`
}

export interface TokenSummary {
  count: number
  /** Mean natural-log probability per token. */
  meanLogprob: number
  /** exp(-meanLogprob): the model's average branching factor over these tokens. */
  perplexity: number
}

export function tokenSummary(entries: readonly Entry[]): TokenSummary | null {
  return scoreSummary(entries.map((e) => e.logprob))
}

/** The summary over the scores that are numbers; a null score (-inf) is left out of the mean. */
export function scoreSummary(scores: readonly (number | null)[]): TokenSummary | null {
  let sum = 0,
    count = 0
  for (const s of scores)
    if (s !== null) {
      sum += s
      count++
    }
  if (!count) return null
  const meanLogprob = sum / count
  return { count, meanLogprob, perplexity: Math.exp(-meanLogprob) }
}

/** A probability as a percentage that keeps two significant digits however small it is. */
export function percentOf(logprob: number): string {
  const pct = Math.exp(logprob) * 100
  if (pct >= 10) return `${pct.toFixed(1)}%`
  if (pct >= 0.01) return `${pct.toPrecision(2)}%`
  return `${pct.toExponential(1)}%`
}

const WHITESPACE: Record<string, string> = { ' ': '·', '\n': '↵', '\t': '→', '\r': '␍' }

/** The token with each space, tab and line break drawn as a visible mark. */
export function visibleWhitespace(token: string): string {
  return token.replace(/[ \n\t\r]/g, (c) => WHITESPACE[c]!)
}

/** The token as it sits in the running text: line breaks keep a mark so the token stays visible. */
export function inlineToken(token: string): string {
  return token ? token.replace(/\r?\n/g, '↵\n') : '∅'
}

/** The token's bytes in hex when they are not valid UTF-8 on their own, else null. */
export function invalidBytes(bytes: readonly number[]): string | null {
  try {
    new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(bytes))
    return null
  } catch {
    return bytes.map((b) => b.toString(16).padStart(2, '0')).join(' ')
  }
}
