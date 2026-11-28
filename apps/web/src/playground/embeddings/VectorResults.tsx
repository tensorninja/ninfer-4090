import { useMemo, useState } from 'react'
import { fmtMs } from '../ResponsePane'
import { itemLabel, itemsOf } from './request'
import { ranking, similarity, type Result } from './results'

const PAGE = 8
function range(start: number, n: number) {
  return Array.from({ length: Math.min(PAGE, n - start) }, (_, i) => start + i)
}
function Pages({
  label,
  n,
  start,
  change,
}: {
  label: string
  n: number
  start: number
  change: (i: number) => void
}) {
  if (n <= PAGE) return null
  return (
    <label>
      {label}{' '}
      <select className="pg-select" value={start} onChange={(e) => change(+e.target.value)}>
        {Array.from({ length: Math.ceil(n / PAGE) }, (_, i) => (
          <option key={i} value={i * PAGE}>
            {i * PAGE + 1}–{Math.min((i + 1) * PAGE, n)}
          </option>
        ))}
      </select>
    </label>
  )
}

export function VectorResults({ result, previous }: { result: Result; previous: Result | null }) {
  const { vectors, request } = result
  const n = vectors.length
  const [query, setQuery] = useState(0),
    [row, setRow] = useState(0),
    [col, setCol] = useState(0),
    [rank, setRank] = useState(0)
  const labels = useMemo(() => itemsOf(request.input).map(itemLabel), [request])
  const matches = useMemo(() => ranking(vectors, query), [vectors, query])
  const prior = useMemo(
    () => new Map(previous ? ranking(previous.vectors, query).map((m, i) => [m.index, i + 1]) : []),
    [previous, query],
  )
  const rows = range(row, n),
    cols = range(col, n)
  return (
    <div className="emb-results">
      <p className="emb-summary">
        {request.model} · {n} {n === 1 ? 'item' : 'items'} · {vectors[0]!.length} dimensions ·{' '}
        {fmtMs(result.ms)} round trip
        <br />
        {result.promptTokens} prompt tokens · {result.totalTokens} total tokens
      </p>
      <section>
        <h3>Cosine similarity</h3>
        <p>Row and column numbers refer to the input items. Scores range from −1 to 1.</p>
        <div className="pg-bar">
          <Pages label="Rows" n={n} start={row} change={setRow} />
          <Pages label="Columns" n={n} start={col} change={setCol} />
        </div>
        <div className="emb-matrix">
          <table aria-label="Cosine similarity by item">
            <thead>
              <tr>
                <th>Item</th>
                {cols.map((i) => (
                  <th scope="col" key={i} title={labels[i]}>
                    {i + 1}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((i) => (
                <tr key={i}>
                  <th scope="row" title={labels[i]}>
                    {i + 1}
                  </th>
                  {cols.map((j) => {
                    const score = similarity(vectors[i]!, vectors[j]!)
                    return (
                      <td
                        key={j}
                        title={`${labels[i]} / ${labels[j]}: ${score.toFixed(5)}`}
                        style={{
                          background: `color-mix(in srgb, var(--${score < 0 ? 'warning' : 'accent'}) ${Math.abs(score) * 40}%, var(--panel))`,
                        }}
                      >
                        {score.toFixed(2)}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <section>
        <h3>Retrieval</h3>
        <label>
          Query item{' '}
          <select
            className="pg-select"
            value={query}
            onChange={(e) => {
              setQuery(+e.target.value)
              setRank(0)
            }}
          >
            {labels.map((label, i) => (
              <option key={i} value={i}>
                {label}
              </option>
            ))}
          </select>
        </label>
        {previous && (
          <p>Previous ranks are from the run at {previous.vectors[0]!.length} dimensions.</p>
        )}
        {matches.length ? (
          <ol start={rank + 1}>
            {matches.slice(rank, rank + PAGE).map((m) => (
              <li key={m.index}>
                <b>{m.score.toFixed(4)}</b> · {labels[m.index]}{' '}
                {previous && `(previously #${prior.get(m.index)})`}
              </li>
            ))}
          </ol>
        ) : (
          <p>Add another item to rank matches.</p>
        )}
        <Pages label="Ranks" n={matches.length} start={rank} change={setRank} />
      </section>
      <section>
        <h3>Vectors</h3>
        <Pages label="Items" n={n} start={row} change={setRow} />
        {rows.map((i) => {
          const v = vectors[i]!,
            sample = v.subarray(0, 32)
          const peak = Math.max(...Array.from(sample, Math.abs), 1e-12)
          return (
            <div key={i} className="emb-vector">
              <strong>{labels[i]}</strong>
              <svg aria-hidden="true" viewBox="0 0 100 24" preserveAspectRatio="none">
                <polyline
                  fill="none"
                  stroke="currentColor"
                  points={Array.from(
                    sample,
                    (x, j) =>
                      `${(j * 100) / Math.max(1, sample.length - 1)},${12 - (10 * x) / peak}`,
                  ).join(' ')}
                />
              </svg>
              <code>
                {Array.from(v.subarray(0, 5), (x) => x.toFixed(4)).join(', ')}
                {v.length > 5 ? ' …' : ''} · {v.length} dims
              </code>
            </div>
          )
        })}
      </section>
    </div>
  )
}
