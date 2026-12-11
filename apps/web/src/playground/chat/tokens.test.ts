import { expect, test } from 'bun:test'

import type { Entry } from './stream'
import {
  binLabel,
  invalidBytes,
  percentOf,
  probBin,
  tokenSummary,
  visibleWhitespace,
} from './tokens'

const entry = (logprob: number): Entry => ({ token: 'x', logprob, bytes: [120], top_logprobs: [] })

test('summary is the mean natural-log probability and its perplexity', () => {
  expect(tokenSummary([])).toBeNull()
  const summary = tokenSummary([entry(Math.log(0.5)), entry(Math.log(0.25))])!
  expect(summary.count).toBe(2)
  expect(summary.meanLogprob).toBeCloseTo((Math.log(0.5) + Math.log(0.25)) / 2, 12)
  // The geometric mean probability is sqrt(0.125), so perplexity is its inverse.
  expect(summary.perplexity).toBeCloseTo(1 / Math.sqrt(0.125), 12)
})

test('probabilities fall into the bin whose lower edge they reach', () => {
  expect(probBin(0)).toBe(0)
  expect(probBin(Math.log(0.95))).toBe(0)
  expect(probBin(Math.log(0.9))).toBe(1)
  expect(probBin(Math.log(0.03))).toBe(6)
  expect(probBin(Math.log(0.001))).toBe(7)
  expect(probBin(-Infinity)).toBe(7)
  expect(binLabel(0)).toBe('≥ 95%')
  expect(binLabel(1)).toBe('80–95%')
  expect(binLabel(7)).toBe('< 1%')
})

test('percentages keep two significant digits when small', () => {
  expect(percentOf(Math.log(0.5))).toBe('50.0%')
  expect(percentOf(Math.log(0.0123))).toBe('1.2%')
  expect(percentOf(Math.log(1e-7))).toBe('1.0e-5%')
})

test('whitespace is drawn and partial UTF-8 shows its bytes', () => {
  expect(visibleWhitespace(' a\tb\n')).toBe('·a→b↵')
  expect(invalidBytes([0xc3, 0xa9])).toBeNull()
  expect(invalidBytes([0xe2, 0x82])).toBe('e2 82')
})
