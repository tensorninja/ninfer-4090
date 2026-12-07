import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { ExpertsPanel } from '../panels/ExpertsPanel'
import {
  advance,
  buildMatrix,
  effectiveExperts,
  expertOrder,
  HALF_LIFE_MS,
  meanEffectiveExperts,
  neverUsed,
  parseExperts,
  rowBoundaries,
  rowZeros,
  selectPhase,
  share,
  type ExpertCounts,
} from './experts'

// Four experts, top-2, one layer looped twice between two plain ones.
const ROWS = [
  { label: 'L0', layer: 0, pass: 1 },
  { label: 'L1·1', layer: 1, pass: 1 },
  { label: 'L1·2', layer: 1, pass: 2 },
  { label: 'L2', layer: 2, pass: 1 },
]

function body(timestamp: number, prefill: number[], decode = prefill.map(() => 0)) {
  return {
    attached: true,
    available: true,
    model_id: 'test-moe',
    timestamp_unix_ms: timestamp,
    experts: 4,
    top_k: 2,
    rows: ROWS,
    prefill,
    decode,
  }
}

function counts(timestamp: number, prefill: number[], decode?: number[]): ExpertCounts {
  const reply = parseExperts(body(timestamp, prefill, decode))
  if (reply?.kind !== 'counts') throw new Error('fixture did not parse')
  return reply.counts
}

// 10 tokens per row; L0 and L1·1 route evenly, L1·2 puts every token on experts 0 and 1, L2 has
// never routed anything to expert 3.
const BASE = [5, 5, 5, 5, 5, 5, 5, 5, 10, 10, 0, 0, 8, 8, 4, 0]

test('a body that breaks the contract is rejected; loading and dense replies are told apart', () => {
  expect(parseExperts({ attached: false, available: false })).toEqual({ kind: 'loading' })
  expect(parseExperts({ attached: true, available: false })).toEqual({ kind: 'dense' })
  expect(parseExperts(body(0, BASE))?.kind).toBe('counts')
  for (const broken of [
    null,
    { ...body(0, BASE), prefill: BASE.slice(1) },
    { ...body(0, BASE), decode: [...BASE.slice(1), -1] },
    { ...body(0, BASE), prefill: [...BASE.slice(1), 1.5] },
    { ...body(0, BASE), top_k: 5 },
    { ...body(0, BASE), rows: [] },
    { ...body(0, BASE), rows: [...ROWS.slice(1), { label: 'L9', layer: 9, pass: 0 }] },
    { ...body(0, BASE), timestamp_unix_ms: '0' },
  ])
    expect(parseExperts(broken)).toBeNull()
})

test('live mode decays recent counts with the half-life and adds each poll’s growth', () => {
  const first = advance(null, counts(0, BASE))
  // The first snapshot's counts are of unknown age, so none of them are recent.
  expect([...first.recent.prefill].every((value) => value === 0)).toBe(true)

  const grown = BASE.map((value, index) => value + (index === 0 ? 8 : 0))
  const second = advance(first, counts(HALF_LIFE_MS, grown))
  // Spread evenly over one half-life, new counts carry weight (1 - 1/2) / ln 2.
  const weight = 0.5 / Math.LN2
  expect(second.recent.prefill[0]).toBeCloseTo(8 * weight, 12)
  expect(second.recent.prefill[1]).toBe(0)

  const quiet = advance(second, counts(2 * HALF_LIFE_MS, grown))
  expect(quiet.recent.prefill[0]).toBeCloseTo(4 * weight, 12)
  // 8 routings at top-2 are 4 tokens over 4 s: 1 tok/s, smoothed by half.
  expect(second.tokensPerSecond.prefill).toBeCloseTo(0.5, 12)
  expect(quiet.tokensPerSecond.prefill).toBeCloseTo(0.25, 12)
})

test('a shrinking count, an earlier timestamp or a new shape resets the live feed', () => {
  const grown = BASE.map((value) => value + 2)
  const running = advance(advance(null, counts(0, BASE)), counts(1000, grown))
  expect(running.recent.prefill[0]).toBeGreaterThan(0)

  for (const restarted of [
    counts(2000, BASE),
    counts(500, grown),
    { ...counts(2000, grown), modelId: 'other' },
    { ...counts(2000, grown), rows: ROWS.map((row) => ({ ...row, label: `${row.label}x` })) },
  ]) {
    const next = advance(running, restarted)
    expect(next.counts).toBe(restarted)
    expect(next.recent.prefill.every((value) => value === 0)).toBe(true)
    expect(next.tokensPerSecond.prefill).toBe(0)
  }
})

test('phases add up; layers sum their passes and are labelled by layer', () => {
  const snapshot = counts(
    0,
    BASE,
    BASE.map((value) => value * 2),
  )
  expect([...selectPhase(snapshot, 'all')].slice(0, 2)).toEqual([15, 15])
  expect(selectPhase(snapshot, 'decode')).toBe(snapshot.decode)

  const layers = buildMatrix(snapshot.rows, snapshot.prefill, 4, 2, 'layers')
  expect(layers.rows.map((row) => row.label)).toEqual(['L0', 'L1', 'L2'])
  expect(layers.rows[1]).toMatchObject({ pass: null, passes: [1, 2], looped: true })
  expect([...layers.counts.slice(4, 8)]).toEqual([15, 15, 5, 5])
  expect([...layers.rowTotals]).toEqual([20, 40, 20])

  const visits = buildMatrix(snapshot.rows, snapshot.prefill, 4, 2, 'visits')
  // Gaps above the loop block, between its passes, and below it.
  expect(rowBoundaries(visits.rows)).toEqual([false, true, true, true])
  expect(rowBoundaries(layers.rows)).toEqual([false, true, true])
})

test('share is of the row’s tokens, so uniform is top-k over experts', () => {
  const matrix = buildMatrix(ROWS, counts(0, BASE).prefill, 4, 2, 'visits')
  // 10 tokens per row: 5 of them reach each expert of an even row, which is 2/4.
  expect(share(matrix, 0, 0)).toBe(0.5)
  expect(share(matrix, 2, 0)).toBe(1)
  expect(share(matrix, 3, 2)).toBe(0.4)

  const effective = effectiveExperts(matrix)
  expect(effective[0]).toBeCloseTo(4, 12)
  expect(effective[2]).toBeCloseTo(2, 12)
  // p = 0.4, 0.4, 0.2: exp(-(2 · 0.4 ln 0.4 + 0.2 ln 0.2)).
  const p = [0.4, 0.4, 0.2]
  expect(effective[3]).toBeCloseTo(Math.exp(-p.reduce((h, x) => h + x * Math.log(x), 0)), 12)
  expect(meanEffectiveExperts(matrix)).toBeCloseTo((4 + 4 + 2 + effective[3]!) / 4, 12)

  const idle = buildMatrix(ROWS, new Float64Array(16), 4, 2, 'visits')
  expect(Number.isNaN(effectiveExperts(idle)[0]!)).toBe(true)
  expect(meanEffectiveExperts(idle)).toBeNull()
})

test('never-used experts span every row; row zeros count within a row; order sorts by use', () => {
  const prefill = counts(0, BASE).prefill
  expect(neverUsed(prefill, 4)).toEqual([])
  const unused = BASE.map((value, index) => (index % 4 === 3 ? 0 : value))
  expect(neverUsed(Float64Array.from(unused), 4)).toEqual([3])
  expect(rowZeros(buildMatrix(ROWS, prefill, 4, 2, 'visits'))).toEqual([0, 0, 2, 1])

  // Totals by expert: 28, 28, 14, 10.
  expect(expertOrder(prefill, 4, 'id')).toEqual([0, 1, 2, 3])
  expect(expertOrder(prefill, 4, 'use')).toEqual([0, 1, 2, 3])
  const skewed = Float64Array.from([0, 1, 9, 1, ...new Array(12).fill(0)])
  expect(expertOrder(skewed, 4, 'use')).toEqual([2, 1, 3, 0])
})

test('the panel renders its controls and stats, a replay note, and nothing for a dense model', () => {
  const feed = advance(
    advance(null, counts(0, BASE)),
    counts(
      1000,
      BASE.map((v) => v + 1),
    ),
  )
  const html = renderToStaticMarkup(
    <ExpertsPanel status={{ kind: 'ready', feed }} replay={false} />,
  )
  expect(html).toContain('Expert routing')
  expect(html).toContain('4 visits × 4 experts · top-2')
  expect(html).toContain('since start')
  expect(html).toContain('by use')
  expect(html).toContain('role="img"')
  expect(html).toContain('The hottest cell is expert')
  expect(html).toContain('50.0%')

  const replayed = renderToStaticMarkup(
    <ExpertsPanel status={{ kind: 'ready', feed }} replay={true} />,
  )
  expect(replayed).toContain('expert routing is live only')
  expect(replayed).not.toContain('<canvas')

  expect(renderToStaticMarkup(<ExpertsPanel status={{ kind: 'absent' }} replay={false} />)).toBe('')
  expect(renderToStaticMarkup(<ExpertsPanel status={{ kind: 'waiting' }} replay={true} />)).toBe('')
})
