import { Legend, StackedBar } from '../components/charts'
import { EMBEDDING_PHASES as PHASES, EmbeddingWaterfall } from '../components/embedding'
import { Term, Tooltip } from '../components/tooltip'
import { Empty, Panel, Pill, Stat } from '../components/ui'
import {
  embeddingLatency,
  type EmbeddingCounts,
  type EmbeddingSummary,
  type PoolEntry,
} from '../lib/derive'
import { clock, count, percent, rate, seconds } from '../lib/format'
import type {
  EmbeddingDoneRecord,
  EmbeddingErrorRecord,
  EmbeddingStartRecord,
} from '../lib/records'

const plural = (n: number, word: string, many = `${word}s`) =>
  `${count(n)} ${n === 1 ? word : many}`

/** Everything the record knows about one embedding, shown on its timestamp. */
export function embeddingDetail(record: EmbeddingDoneRecord): string {
  const request = record.request
  const result = record.result
  const timings = record.timings_seconds
  return [
    `${request.adapter} · request ${request.request_id}`,
    `x-request-id ${request.x_request_id}`,
    `${plural(request.items, 'item')} at ${count(result.dimensions)} dimensions · longest item ${count(
      request.longest_item,
    )} tokens`,
    `${plural(request.images, 'image')} (${count(request.encoded_images)} encoded) · ${count(
      request.vision_tokens,
    )} vision tokens · ${seconds(timings.vision)} image encoding (within items)`,
    `state ${count(request.state_tokens)} tokens in ${seconds(timings.state)}`,
    `items ${count(request.item_tokens)} tokens in ${plural(result.item_passes, 'pass', 'passes')}${
      result.long_item_chunks > 0 ? ` + ${plural(result.long_item_chunks, 'long-item chunk')}` : ''
    }`,
    `lane ${result.slot} · ${count(request.input_tokens)} input tokens`,
    `latency ${seconds(embeddingLatency(record))} · total ${seconds(timings.total)} with ${seconds(
      timings.prepare,
    )} preparing`,
  ].join('\n')
}

/**
 * Embeddings: vectors answered by the same process, weights and lanes that serve chat and
 * decisions.
 *
 * Counts are lifetime totals: from `/telemetry` when live, from the records in a replay. Latency,
 * phases and the table come from the retained `embedding_*` records. Like System One, the panel
 * splits a prefill-only request into lane wait, state, image encoding and item passes.
 */
export function EmbeddingsPanel({
  embeddings,
  summary,
  counts,
  active,
  errors,
  pool,
  replay,
}: {
  embeddings: EmbeddingDoneRecord[]
  /** Latency, phases and rates over the retained embeddings. */
  summary: EmbeddingSummary
  counts: EmbeddingCounts
  active: EmbeddingStartRecord[]
  errors: EmbeddingErrorRecord[]
  pool: PoolEntry[]
  replay: boolean
}) {
  const models = pool.filter((entry) => entry.kind === 'embedding')
  const lastError = errors.length === 0 ? null : errors[errors.length - 1]!
  const note = `${models.length} model${models.length === 1 ? '' : 's'} · POST /v1/embeddings`

  if (models.length === 0 && counts.count === 0) {
    return (
      <Panel title="Embeddings" hint="embeddings" className="panel--wide" note={note}>
        <Empty>
          no embedding adapter in the pool. Convert one with --embedding-head into --lora-dir
        </Empty>
      </Panel>
    )
  }

  const recent = [...embeddings].reverse().slice(0, 12)
  const share = summary.phaseShare
  // Latency and phases cover only the retained embeddings; say so once the totals outgrow them.
  const windowed = summary.count < counts.count
  const last = windowed ? ` · last ${count(summary.count)}` : ''

  return (
    <Panel
      title="Embeddings"
      hint="embeddings"
      className="panel--wide"
      note={
        <>
          {active.length > 0 ? <Pill tone="accent">{active.length} in flight</Pill> : null} {note}
        </>
      }
    >
      <div className="stat-row">
        <Stat value={count(counts.count)} label="requests" hint="embeddings" />
        <Stat value={count(counts.items)} label="items" />
        <Stat value={count(counts.inputTokens)} label="input tokens" />
        <Stat value={count(counts.images)} label="images" />
        <Stat
          value={summary.count > 0 ? seconds(summary.latency.p50) : '—'}
          label={`latency p50${last}`}
          hint="embeddingLatency"
          tone="accent"
        />
        <Stat
          value={summary.count > 0 ? seconds(summary.latency.p90) : '—'}
          label={`latency p90${last}`}
          hint="embeddingLatency"
        />
        <Stat
          value={replay ? '—' : count(active.length)}
          label="in flight"
          hint="laneWork"
          tone={active.length > 0 ? 'accent' : 'neutral'}
        />
        <Stat
          value={count(counts.errors)}
          label="errors"
          tone={counts.errors > 0 ? 'danger' : 'neutral'}
        />
      </div>

      {summary.count === 0 ? (
        <Empty>
          {counts.count === 0
            ? 'no embeddings yet. POST /v1/embeddings'
            : 'no recent embedding on this page yet. Latency and phases appear with the next one.'}
        </Empty>
      ) : (
        <>
          <div className="latency__split">
            <div className="eyebrow">
              <Term k="embeddingPhases">engine time, decomposed</Term>
              {last}
            </div>
            <StackedBar
              height={10}
              segments={PHASES.map((phase) => ({
                label: phase.label,
                value: share[phase.key],
                color: phase.color,
                hint: phase.hint,
                display: `${percent(share[phase.key], 1)} of summed engine time`,
              }))}
            />
            <Legend
              items={PHASES.map((phase) => ({
                label: phase.label,
                color: phase.color,
                hint: phase.hint,
              }))}
            />
            <p className="panel__footnote">
              State{' '}
              {summary.stateTokensPerSecond === null
                ? '—'
                : `${rate(summary.stateTokensPerSecond)} tok/s`}{' '}
              · <Term k="itemPasses">items</Term>{' '}
              {summary.itemTokensPerSecond === null
                ? '—'
                : `${rate(summary.itemTokensPerSecond)} tok/s`}{' '}
              over {plural(summary.itemPasses, 'pass', 'passes')}
              {summary.longItemChunks > 0
                ? ` + ${plural(summary.longItemChunks, 'long-item chunk')}`
                : ''}{' '}
              · widths{' '}
              {Object.entries(summary.byDimensions)
                .sort(([a], [b]) => Number(a) - Number(b))
                .map(([width, n]) => `${width} ×${n}`)
                .join(', ')}
              .
            </p>
          </div>

          <table className="table">
            <thead>
              <tr>
                <th>at</th>
                <th>model</th>
                <th className="numeric">items</th>
                <th className="numeric">dims</th>
                <th className="numeric">state</th>
                <th className="numeric">
                  <Term k="itemPasses">item tok</Term>
                </th>
                <th className="numeric">img · vision</th>
                <th className="numeric">
                  <Term k="embeddingLatency">latency</Term>
                </th>
                <th style={{ width: '22%' }}>
                  <Term k="embeddingPhases">phases</Term>
                </th>
              </tr>
            </thead>
            <tbody>
              {recent.map((record) => {
                const request = record.request
                return (
                  <tr key={`${request.request_id}-${record.timestamp_unix_ms}`}>
                    <td>
                      <Tooltip
                        title={clock(record.timestamp_unix_ms)}
                        body={<span className="tipwrap">{embeddingDetail(record)}</span>}
                        className="tip--term"
                      >
                        {clock(record.timestamp_unix_ms)}
                      </Tooltip>
                    </td>
                    <td className="emphasis">{request.adapter}</td>
                    <td className="numeric emphasis">{count(request.items)}</td>
                    <td className="numeric">{count(record.result.dimensions)}</td>
                    <td className="numeric">{count(request.state_tokens)}</td>
                    <td className="numeric">{count(request.item_tokens)}</td>
                    <td className="numeric">
                      {count(request.images)} · {count(request.vision_tokens)}
                    </td>
                    <td className="numeric emphasis">{seconds(embeddingLatency(record))}</td>
                    <td>
                      <EmbeddingWaterfall record={record} />
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </>
      )}

      <p className="panel__footnote">
        Latency is execution, from admission to the vectors, without the wait for a lane.
        Embeddings share the weights, lanes, KV pool and adapter bank with chat and decisions, never
        decode and reuse no cached prefix. Hover a timestamp for the full request.
        {windowed
          ? ` Counts run from server start; latency, phases and the table cover the last ${count(
              summary.count,
            )} embeddings this page holds.`
          : null}
        {lastError ? (
          <>
            {' '}
            Last error: <strong>{lastError.error.status}</strong> {lastError.error.message}
          </>
        ) : null}
      </p>
    </Panel>
  )
}
