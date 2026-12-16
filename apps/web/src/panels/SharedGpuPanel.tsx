import { useMemo } from 'react'
import { Legend } from '../components/charts'
import { Term, Tooltip } from '../components/tooltip'
import { Panel, Stat } from '../components/ui'
import type { EngineState } from '../lib/engine-client'
import { bytes, clock, count, seconds } from '../lib/format'
import { cssVar } from '../lib/palette'
import { phaseIntervals, summarizeSharing, swapRows } from '../lib/shared-gpu'
import type { Telemetry } from '../lib/telemetry'

const colors = { serving: 'accent', suspended: 'violet', resuming: 'warning' } as const
const time = (value?: number | null) => (value == null ? '—' : seconds(value))

function PhaseStrip({ state, telemetry }: { state: EngineState; telemetry: Telemetry }) {
  // Match throughput's first interval, but keep advancing through a quiet training pass.
  const first = state.throughput[0]
  const end = telemetry.timestamp_unix_ms
  const start = first
    ? first.timestamp_unix_ms - first.interval_seconds * 1000
    : end - Math.min(3600, telemetry.uptime_seconds) * 1000
  if (end <= start) return null
  const bands = phaseIntervals(state.transitions, start, end, telemetry.engine)
  const position = (at: number) => `${(100 * (at - start)) / (end - start)}%`
  return (
    <figure className="chart">
      <figcaption>
        <Legend
          items={[
            { label: 'serving', color: colors.serving },
            { label: 'suspended', color: colors.suspended },
            { label: 'resuming', color: colors.resuming },
            {
              label: 'arrival',
              color: 'text',
              hint: 'A chat, decision or embedding request started.',
            },
          ]}
        />
        <span className="chart__caption">
          {clock(start)} – {clock(end)}
        </span>
      </figcaption>
      <div className="phase-strip">
        {bands.map((band) => (
          <Tooltip
            key={band.start}
            className="phase-strip__band"
            title={band.state}
            body={`${clock(band.start)} – ${clock(band.end)} · ${seconds((band.end - band.start) / 1000)} in view`}
            style={{
              left: position(band.start),
              width: `${(100 * (band.end - band.start)) / (end - start)}%`,
              background: cssVar(colors[band.state]),
            }}
          >
            <span className="sr-only">
              {band.state} · {seconds((band.end - band.start) / 1000)}
            </span>
          </Tooltip>
        ))}
        {state.arrivals.map((at, i) =>
          at >= start && at <= end ? <i key={i} style={{ left: position(at) }} /> : null,
        )}
      </div>
    </figure>
  )
}

const ms = (value?: number) => (value == null ? '—' : `${(value * 1000).toFixed(0)}ms`)
const size = (value: number | null) => (value == null ? '—' : bytes(value))

function ResumeCache({ summary }: { summary: ReturnType<typeof summarizeSharing> }) {
  const { cold, warm, extraPrefill } = summary
  const rows = [
    [
      'L1 / L2 / L3 / none',
      ...[cold, warm].map(({ cache: c }) => [c.l1, c.l2, c.l3, c.none].join(' / ')),
    ],
    ['Restored tokens', count(cold.cache.restored), count(warm.cache.restored)],
    ['Computed tokens', count(cold.cache.computed), count(warm.cache.computed)],
    ['Mean prefill', ...[cold, warm].map((r) => (r.count ? ms(r.cache.prefill / r.count) : '—'))],
  ]
  return (
    <div>
      <table className="table">
        <thead>
          <tr>
            <th>
              <Term k="resumeCache">Chat cache</Term>
            </th>
            <th className="numeric">Cold</th>
            <th className="numeric">Warm</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, a, b]) => (
            <tr key={name}>
              <td>{name}</td>
              <td className="numeric">{cold.count ? a : '—'}</td>
              <td className="numeric">{warm.count ? b : '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {cold.count > 0 && (
        <p className="panel__footnote">
          After resume: {cold.cache.l2 + cold.cache.l3} of {cold.count} chats restored from L2 or
          L3; {cold.cache.none} had no restore.
          {extraPrefill != null &&
            ` Mean prefill ${extraPrefill > 0 ? '+' : ''}${ms(extraPrefill)} vs warm.`}
        </p>
      )}
    </div>
  )
}

export function SharedGpuPanel({ state }: { state: EngineState }) {
  const {
    requests,
    requestErrors,
    decisions,
    decisionErrors,
    embeddings,
    embeddingErrors,
    telemetry,
    owner,
  } = state
  const summary = useMemo(
    () =>
      summarizeSharing([
        ...requests,
        ...requestErrors,
        ...decisions,
        ...decisionErrors,
        ...embeddings,
        ...embeddingErrors,
      ]),
    [requests, requestErrors, decisions, decisionErrors, embeddings, embeddingErrors],
  )
  if (!telemetry?.owner) return null
  const status =
    owner &&
    owner.server_instance_id === telemetry.server_instance_id &&
    owner.timestamp_unix_ms > telemetry.owner.updated_unix_ms
      ? owner.status
      : telemetry.owner
  const { memory, swap } = status
  const available = memory?.host_available_bytes
  const lowHost = available != null && available < 6 * 2 ** 30
  return (
    <Panel className="panel--full" title="Shared GPU" hint="sharedGpu" note={status.job}>
      <div className="sharing">
        <div className="stat-row">
          <Stat value={status.phase ?? '—'} label="owner phase" tone="accent" hint="sharedGpu" />
          <Stat value={time(status.idle_left_seconds)} label="idle left" hint="serveIdle" />
          <Stat
            value={`${count(summary.waited)} / ${count(summary.count)}`}
            label="waited / all"
            hint="trainingWait"
          />
          <Stat
            value={count(summary.timeouts)}
            label="503 timeouts"
            hint="suspendedTimeout"
            tone={summary.timeouts ? 'warning' : 'neutral'}
          />
        </div>
        <table className="table" aria-label="Wait for training">
          <thead>
            <tr>
              <th>
                <Term k="trainingWait">wait</Term>
              </th>
              <th className="numeric">total</th>
              <th className="numeric">pass</th>
              <th className="numeric">resume</th>
              <th className="numeric">+ queue</th>
            </tr>
          </thead>
          <tbody>
            {(['p50', 'p90', 'p99'] as const).map((rank) => {
              const row = summary[rank]
              return (
                <tr key={rank}>
                  <td>{rank}</td>
                  <td className="numeric emphasis">{time(row?.wait)}</td>
                  <td className="numeric">{time(row?.pass)}</td>
                  <td className="numeric">{time(row?.resume)}</td>
                  <td className="numeric">{ms(row?.queue)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
        <table className="table" aria-label="Chat time to first token">
          <thead>
            <tr>
              <th>
                <Term k="coldTtft">chat TTFT</Term>
              </th>
              <th className="numeric">count</th>
              <th className="numeric">p50</th>
              <th className="numeric">p90</th>
            </tr>
          </thead>
          <tbody>
            {(['cold', 'warm'] as const).map((key) => {
              const row = summary[key]
              return (
                <tr key={key}>
                  <td>{key}</td>
                  <td className="numeric">{count(row.count)}</td>
                  <td className="numeric emphasis">{row.count ? seconds(row.p50) : '—'}</td>
                  <td className="numeric">{row.count ? seconds(row.p90) : '—'}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <PhaseStrip state={state} telemetry={telemetry} />
      <div className="sharing">
        <table className="table">
          <thead>
            <tr>
              <th>
                <Term k="swapCosts">Swap</Term>
              </th>
              <th className="numeric">p50</th>
              <th className="numeric">p90</th>
              <th className="numeric">p99</th>
            </tr>
          </thead>
          <tbody>
            {swapRows(state.transitions, swap).map((row) => (
              <tr key={row.label}>
                <td>{row.label}</td>
                {[row.p50, row.p90, row.p99].map((v, i) => (
                  <td key={i} className="numeric">
                    {row.count ? ms(v) : '—'}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <ResumeCache summary={summary} />
        {memory && (
          <div>
            <Stat
              value={size(memory.host_available_bytes)}
              label={lowHost ? 'Host available · below 6 GiB' : 'Host available'}
              tone={lowHost ? 'warning' : 'neutral'}
            />
            <table className="table">
              <thead>
                <tr>
                  <th>Memory</th>
                  <th className="numeric">Train</th>
                  <th className="numeric">Serve</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Device free min</td>
                  <td className="numeric">{size(memory.train.device_free_min_bytes)}</td>
                  <td className="numeric">{size(memory.serve.device_free_min_bytes)}</td>
                </tr>
                <tr>
                  <td>Torch reserved</td>
                  <td className="numeric">{size(memory.train.torch_reserved_bytes)}</td>
                  <td className="numeric">
                    {size(memory.serve.torch_reserved_before_resume_bytes)}
                  </td>
                </tr>
              </tbody>
            </table>
            <p className="panel__footnote">Torch: training peak vs just before resume.</p>
          </div>
        )}
      </div>
    </Panel>
  )
}
