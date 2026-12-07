import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'

import { Term } from '../components/tooltip'
import { Empty, Panel, Stat } from '../components/ui'
import {
  buildMatrix,
  effectiveExperts,
  expertOrder,
  heatPosition,
  meanEffectiveExperts,
  neverUsed,
  routedTokens,
  routedTokensPerSecond,
  rowBoundaries,
  rowZeros,
  scaleTop,
  selectPhase,
  share,
  uniformShare,
  type ExpertGrouping,
  type ExpertMatrix,
  type ExpertOrder,
  type ExpertPhase,
  type ExpertsFeed,
} from '../lib/experts'
import { count, percent, rate } from '../lib/format'
import type { Palette } from '../lib/palette'
import { usePalette } from '../lib/theme'
import type { ExpertsStatus } from '../lib/use-experts'

type Range = 'live' | 'total'

const GUTTER = 46
const AXIS = 14
const ROW_HEIGHT: Record<ExpertGrouping, number> = { visits: 10, layers: 14 }
const TICK_EVERY = 16
const FONT =
  "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

// --- colour ramp: the panel colour to the accent, interpolated in OKLab -----------------------

type Lab = [number, number, number]

function toLab(hex: string): Lab {
  const [r, g, b] = [1, 3, 5].map((at) => {
    const v = parseInt(hex.slice(at, at + 2), 16) / 255
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  }) as Lab
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ]
}

function fromLab([L, A, B]: Lab): string {
  const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3
  const m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3
  const s = (L - 0.0894841775 * A - 1.291485548 * B) ** 3
  const channels = [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ].map((v) => {
    const c = Math.min(1, Math.max(0, v))
    const encoded = c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055
    return Math.round(encoded * 255)
  })
  return `rgb(${channels.join(', ')})`
}

/** 256 colours from the panel colour (t = 0) to the accent (t = 1). */
function ramp(palette: Palette): string[] {
  const from = toLab(palette.panel)
  const to = toLab(palette.accent)
  return Array.from({ length: 256 }, (_value, index) => {
    const t = index / 255
    return fromLab(from.map((value, axis) => value + (to[axis]! - value) * t) as Lab)
  })
}

// --- view ---------------------------------------------------------------------------------------

interface View {
  matrix: ExpertMatrix
  /** Since-start counts of the same phase and grouping, for row zeros and the hover. */
  total: ExpertMatrix
  order: number[]
  boundaries: boolean[]
  zeros: number[]
  effective: Float64Array
  top: number
  uniform: number
  never: number[]
  /** Tokens routed since start in the selected phase. */
  tokens: number
  live: boolean
}

function buildView(
  feed: ExpertsFeed,
  range: Range,
  phase: ExpertPhase,
  grouping: ExpertGrouping,
  order: ExpertOrder,
): View {
  const { rows, experts, topK } = feed.counts
  const cumulative = selectPhase(feed.counts, phase)
  const total = buildMatrix(rows, cumulative, experts, topK, grouping)
  const matrix =
    range === 'live'
      ? buildMatrix(rows, selectPhase(feed.recent, phase), experts, topK, grouping)
      : total
  return {
    matrix,
    total,
    order: expertOrder(cumulative, experts, order),
    boundaries: rowBoundaries(matrix.rows),
    zeros: rowZeros(total),
    effective: effectiveExperts(matrix),
    top: scaleTop(matrix),
    uniform: uniformShare(matrix),
    never: neverUsed(cumulative, experts),
    tokens: routedTokens(cumulative, experts, topK),
    live: range === 'live',
  }
}

function describe(view: View, grouping: ExpertGrouping): string {
  const { matrix } = view
  let best = { share: 0, row: 0, expert: 0 }
  matrix.rows.forEach((_row, row) => {
    for (let expert = 0; expert < matrix.experts; expert += 1) {
      const value = share(matrix, row, expert)
      if (value > best.share) best = { share: value, row, expert }
    }
  })
  const shape = `Heat map of ${matrix.rows.length} ${grouping} by ${matrix.experts} experts, coloured by each expert's share of the row's tokens.`
  const hottest =
    best.share === 0
      ? ' No tokens routed.'
      : ` The hottest cell is expert ${best.expert} at ${matrix.rows[best.row]!.label}, with ${percent(best.share, 1)} of its tokens against a uniform ${percent(view.uniform, 2)}.`
  return shape + hottest
}

// --- canvas -------------------------------------------------------------------------------------

interface Hover {
  row: number
  column: number
  /** Viewport position of the tooltip. */
  left: number
  top: number
}

function paint(
  canvas: HTMLCanvasElement,
  width: number,
  view: View,
  rowHeight: number,
  order: ExpertOrder,
  palette: Palette,
  colours: string[],
): void {
  const { matrix } = view
  const height = AXIS + matrix.rows.length * rowHeight
  const dpr = window.devicePixelRatio || 1
  canvas.width = Math.round(width * dpr)
  canvas.height = Math.round(height * dpr)
  const context = canvas.getContext('2d')
  if (context === null) return

  // Everything is placed in device pixels and rounded, so cell edges stay sharp at any ratio.
  const px = (value: number) => Math.round(value * dpr)
  const cell = (width - GUTTER) / matrix.experts
  context.fillStyle = palette.panel
  context.fillRect(0, 0, canvas.width, canvas.height)

  for (let row = 0; row < matrix.rows.length; row += 1) {
    const y0 = px(AXIS + row * rowHeight)
    const y1 = px(AXIS + (row + 1) * rowHeight)
    for (let column = 0; column < matrix.experts; column += 1) {
      const x0 = px(GUTTER + column * cell)
      const x1 = px(GUTTER + (column + 1) * cell)
      const position = heatPosition(share(matrix, row, view.order[column]!), view.top)
      context.fillStyle = colours[Math.round(position * 255)]!
      context.fillRect(x0, y0, x1 - x0, y1 - y0)
    }
  }

  // Separators are drawn in the panel colour, so they read as gaps in either theme.
  context.fillStyle = palette.panel
  const rule = Math.max(1, Math.round(dpr))
  view.boundaries.forEach((boundary, row) => {
    if (boundary) context.fillRect(px(GUTTER), px(AXIS + row * rowHeight), canvas.width, rule)
  })

  context.font = `${px(8)}px ${FONT}`
  context.fillStyle = palette.dim
  context.textBaseline = 'middle'
  context.textAlign = 'right'
  matrix.rows.forEach((entry, row) => {
    context.fillText(entry.label, px(GUTTER - 5), px(AXIS + (row + 0.5) * rowHeight))
  })
  context.textAlign = 'left'
  context.textBaseline = 'alphabetic'
  for (let column = 0; column < matrix.experts; column += TICK_EVERY) {
    const x = px(GUTTER + column * cell)
    context.fillRect(x, px(AXIS - 3), rule, px(3))
    context.fillText(order === 'id' ? String(column) : `#${column + 1}`, x + px(2), px(AXIS - 4))
  }
}

function Heatmap({
  view,
  grouping,
  order,
  description,
  palette,
  colours,
}: {
  view: View
  grouping: ExpertGrouping
  order: ExpertOrder
  description: string
  palette: Palette
  colours: string[]
}) {
  const host = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [width, setWidth] = useState(0)
  const [hover, setHover] = useState<Hover | null>(null)
  const rowHeight = ROW_HEIGHT[grouping]
  const { matrix } = view

  useEffect(() => {
    if (host.current === null) return
    const observer = new ResizeObserver((entries) => {
      setWidth(Math.floor(entries[0]!.contentRect.width))
    })
    observer.observe(host.current)
    return () => observer.disconnect()
  }, [])

  // The tooltip sits at fixed viewport coordinates, so scrolling under a still pointer hides it.
  const hovering = hover !== null
  useEffect(() => {
    if (!hovering) return
    const hide = () => setHover(null)
    window.addEventListener('scroll', hide, true)
    return () => window.removeEventListener('scroll', hide, true)
  }, [hovering])

  useEffect(() => {
    if (canvas.current !== null && width > GUTTER)
      paint(canvas.current, width, view, rowHeight, order, palette, colours)
  }, [view, width, rowHeight, order, palette, colours])

  const cell = (width - GUTTER) / matrix.experts
  const locate = (event: PointerEvent<HTMLCanvasElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    const column = Math.floor((event.clientX - bounds.left - GUTTER) / cell)
    const row = Math.floor((event.clientY - bounds.top - AXIS) / rowHeight)
    if (column < 0 || column >= matrix.experts || row < 0 || row >= matrix.rows.length) {
      setHover(null)
      return
    }
    // Beside the cursor, flipped to the other side near the viewport's right or bottom edge.
    const left = event.clientX + 300 > window.innerWidth ? event.clientX - 292 : event.clientX + 14
    const top = event.clientY + 150 > window.innerHeight ? event.clientY - 140 : event.clientY + 14
    setHover({ row, column, left, top })
  }

  const hovered = hover !== null && hover.row < matrix.rows.length ? hover : null
  return (
    <div ref={host} className="experts__map">
      <canvas
        ref={canvas}
        style={{ height: AXIS + matrix.rows.length * rowHeight }}
        role="img"
        aria-label={description}
        onPointerMove={locate}
        onPointerLeave={() => setHover(null)}
      />
      {hovered ? (
        <>
          <span
            className="experts__cursor"
            style={{
              left: GUTTER + hovered.column * cell,
              top: AXIS + hovered.row * rowHeight,
              width: cell,
              height: rowHeight,
            }}
          />
          {createPortal(
            <CellTip view={view} row={hovered.row} column={hovered.column} at={hovered} />,
            document.body,
          )}
        </>
      ) : null}
    </div>
  )
}

function CellTip({
  view,
  row,
  column,
  at,
}: {
  view: View
  row: number
  column: number
  at: { left: number; top: number }
}) {
  const { matrix, total } = view
  const entry = matrix.rows[row]!
  const expert = view.order[column]!
  const value = share(matrix, row, expert)
  const recent = matrix.counts[row * matrix.experts + expert]!
  const cumulative = total.counts[row * total.experts + expert]!
  const passes =
    entry.passes.length === 1 ? `pass ${entry.passes[0]}` : `passes ${entry.passes.join(', ')}`
  return (
    <div role="tooltip" className="tip__bubble experts__tip" style={{ left: at.left, top: at.top }}>
      <strong>
        {entry.label} · expert {expert}
      </strong>
      <span>
        layer {entry.layer} · {passes}
        <br />
        share {percent(value, 2)} · {(value / view.uniform).toFixed(2)}× uniform
        <br />
        {view.live
          ? `${recent.toFixed(1)} recent (decayed) · ${count(cumulative)} since start`
          : `${count(cumulative)} tokens since start`}
        <br />
        {view.zeros[row]} of {matrix.experts} experts never used in this row
        {Number.isNaN(view.effective[row]!)
          ? null
          : ` · ${view.effective[row]!.toFixed(1)} effective experts`}
      </span>
    </div>
  )
}

// --- panel --------------------------------------------------------------------------------------

function Choice<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string
  value: T
  options: ReadonlyArray<readonly [T, string]>
  onChange: (value: T) => void
}) {
  return (
    <span className="seg" role="group" aria-label={label}>
      {options.map(([option, text]) => (
        <button
          key={option}
          type="button"
          aria-pressed={value === option}
          onClick={() => onChange(option)}
        >
          {text}
        </button>
      ))}
    </span>
  )
}

function Legend({ view, colours }: { view: View; colours: string[] }) {
  const stops = Array.from({ length: 11 }, (_value, index) => {
    return `${colours[Math.round((index / 10) * 255)]} ${index * 10}%`
  })
  const uniformAt = heatPosition(view.uniform, view.top) * 100
  return (
    <div className="experts__legend">
      <div className="experts__scale">
        <span
          className="experts__ramp"
          style={{ background: `linear-gradient(to right, ${stops.join(', ')})` }}
        />
        <span className="experts__tick" style={{ left: 0 }}>
          0
        </span>
        <span className="experts__tick experts__tick--mark" style={{ left: `${uniformAt}%` }}>
          {percent(view.uniform, 1)}
        </span>
        <span className="experts__tick experts__tick--end" style={{ left: '100%' }}>
          {percent(view.top, 1)}
        </span>
      </div>
      <span className="experts__caption">
        Colour is the <Term k="expertShare">share of the row's tokens</Term> on a square-root scale.
        The mark is uniform routing, {view.matrix.topK} of {view.matrix.experts} experts or{' '}
        {percent(view.uniform, 2)}. The scale tops out at the hottest cell, or at twice uniform if
        that is higher.
      </span>
    </div>
  )
}

export function ExpertsPanel({ status, replay }: { status: ExpertsStatus; replay: boolean }) {
  const palette = usePalette()
  const colours = useMemo(() => ramp(palette), [palette])
  const [range, setRange] = useState<Range>('live')
  const [phase, setPhase] = useState<ExpertPhase>('all')
  const [grouping, setGrouping] = useState<ExpertGrouping>('visits')
  const [order, setOrder] = useState<ExpertOrder>('id')
  const feed = status.kind === 'ready' ? status.feed : null
  const view = useMemo(
    () => (feed === null ? null : buildView(feed, range, phase, grouping, order)),
    [feed, range, phase, grouping, order],
  )

  if (feed === null || view === null) return null
  const { counts } = feed
  const title = 'Expert routing'
  const looped = counts.rows.some((row) => row.pass > 1)
  const shape = `${counts.rows.length} ${looped ? 'visits' : 'layers'} × ${counts.experts} experts · top-${counts.topK}`

  if (replay) {
    return (
      <Panel title={title} hint="expertRouting" className="panel--full">
        <Empty>expert routing is live only, and request logs do not record it</Empty>
      </Panel>
    )
  }

  const mean = meanEffectiveExperts(view.matrix)
  const routed = view.matrix.rowTotals.some((value) => value > 0)
  const description = describe(view, grouping)

  return (
    <Panel title={title} hint="expertRouting" note={shape} className="panel--full">
      <div className="experts__controls">
        <Choice
          label="Window"
          value={range}
          options={[
            ['live', 'live'],
            ['total', 'since start'],
          ]}
          onChange={setRange}
        />
        <Choice
          label="Phase"
          value={phase}
          options={[
            ['all', 'all'],
            ['prefill', 'prefill'],
            ['decode', 'decode'],
          ]}
          onChange={setPhase}
        />
        {looped ? (
          <Choice
            label="Rows"
            value={grouping}
            options={[
              ['visits', 'visits'],
              ['layers', 'layers'],
            ]}
            onChange={setGrouping}
          />
        ) : null}
        <Choice
          label="Expert order"
          value={order}
          options={[
            ['id', 'by id'],
            ['use', 'by use'],
          ]}
          onChange={setOrder}
        />
      </div>

      <div className="stat-row">
        {view.live ? (
          <Stat
            value={rate(routedTokensPerSecond(feed, phase))}
            unit="tok/s"
            label="routed"
            hint="tokensRouted"
          />
        ) : (
          <Stat value={count(view.tokens)} unit="tokens" label="routed since start" />
        )}
        <Stat
          value={mean === null ? '—' : mean.toFixed(1)}
          unit={`of ${counts.experts}`}
          label="effective experts per row"
          hint="effectiveExperts"
        />
        <Stat
          value={String(view.never.length)}
          unit={`of ${counts.experts}`}
          label="never used"
          hint="unusedExperts"
        />
      </div>

      <div className="experts__body">
        <Heatmap
          view={view}
          grouping={grouping}
          order={order}
          description={description}
          palette={palette}
          colours={colours}
        />
        {routed ? null : (
          <div className="experts__idle">
            {view.live ? 'no tokens routed in the last few seconds' : 'nothing routed yet'}
          </div>
        )}
      </div>
      <Legend view={view} colours={colours} />
      <p className="panel__footnote">
        Rows follow execution order. A looped layer appears once per pass and uses the same weights
        on every pass. Gaps mark a change of pass and the start and end of the loop block. Live adds
        the counts between 1 s polls and halves them every 4 s. Columns are{' '}
        {order === 'id' ? 'in expert id order' : 'ordered by use since start, busiest first'}.
      </p>
    </Panel>
  )
}
