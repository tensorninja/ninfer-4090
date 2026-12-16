import { Meter, Panel, Stat } from '../components/ui'
import { Tooltip } from '../components/tooltip'
import type { OwnerStatus } from '../lib/records'
import { clock, count, duration, seconds } from '../lib/format'

function Sparkline({ values }: { values: (number | null)[] }) {
  const points = values.filter((v): v is number => v != null)
  if (!points.length) return null
  const low = Math.min(...points),
    high = Math.max(...points)
  let path = ''
  values.forEach((v, i) => {
    if (v == null) return
    const x = (100 * i) / Math.max(1, values.length - 1)
    const y = high === low ? 10 : 18 - (16 * (v - low)) / (high - low)
    path += `${values[i - 1] == null ? 'M' : 'L'}${x} ${y}h0`
  })
  return (
    <Tooltip
      title="Step loss"
      body={`${points.length} samples · ${low.toPrecision(4)} to ${high.toPrecision(4)}`}
    >
      <svg
        width="100%"
        height="20"
        viewBox="0 0 100 20"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <path
          d={path}
          stroke="var(--accent)"
          strokeLinecap="round"
          strokeWidth="1.5"
          vectorEffect="non-scaling-stroke"
          fill="none"
        />
      </svg>
    </Tooltip>
  )
}

export function TrainingJobPanel({ owner }: { owner: OwnerStatus }) {
  const {
    job,
    phase,
    step = 0,
    steps = 0,
    history,
    loss,
    adapter,
    eta_seconds,
    tokens_per_second,
    step_seconds,
  } = owner
  const columns = history?.columns ?? []
  const rows = history?.rows ?? []
  const completed = rows.at(-1)?.[columns.indexOf('step')] ?? step
  return (
    <Panel
      className="panel--full"
      title="Training job"
      hint="trainingJob"
      note={[job, phase, owner.mode && `${owner.mode} experts`].filter(Boolean).join(' · ')}
    >
      <div className="sharing">
        <div>
          <div className="stat-row">
            <Stat label="step" value={`${count(step)} / ${count(steps)}`} tone="accent" />
            <Stat
              label="train ETA"
              value={eta_seconds == null ? '—' : duration(eta_seconds)}
              hint="trainingJob"
            />
            <Stat
              label="tokens/s"
              value={tokens_per_second == null ? '—' : tokens_per_second.toFixed(1)}
            />
            <Stat label="last step" value={step_seconds == null ? '—' : seconds(step_seconds)} />
          </div>
          <Meter fraction={steps ? completed / steps : 0} />
        </div>
        <table className="table">
          <thead>
            <tr>
              <th>Loss</th>
              <th>Last {rows.length} steps</th>
              <th className="numeric">Latest</th>
            </tr>
          </thead>
          <tbody>
            {Array.isArray(loss) &&
              loss.map(({ name, label, value }) => {
                const column = columns.indexOf(name)
                return (
                  <tr key={name}>
                    <td>{label ?? name}</td>
                    <td>
                      {column < 0 ? (
                        '—'
                      ) : (
                        <Sparkline values={rows.map((row) => row[column] ?? null)} />
                      )}
                    </td>
                    <td className="numeric emphasis">{value?.toPrecision(4) ?? '—'}</td>
                  </tr>
                )
              })}
          </tbody>
        </table>
        {adapter && (
          <div className="training-adapter">
            <div className="eyebrow">
              Adapter {adapter.converting && <span className="pill">converting</span>}
            </div>
            <strong>{adapter.name}</strong>
            <div>
              Published step {adapter.published_step ?? '—'}{' '}
              {adapter.published_unix_ms != null && `· ${clock(adapter.published_unix_ms)}`}
            </div>
            {adapter.pending && <div>Waiting for reload</div>}
            <div>
              {adapter.reloaded_step == null
                ? 'No reload yet'
                : `Reloaded step ${adapter.reloaded_step}`}{' '}
              {adapter.fingerprint && (
                <Tooltip title="Loaded fingerprint" body={adapter.fingerprint}>
                  <strong>{adapter.fingerprint.slice(0, 12)}</strong>
                </Tooltip>
              )}
            </div>
            {adapter.last_error && (
              <div style={{ color: 'var(--danger)' }}>{adapter.last_error}</div>
            )}
          </div>
        )}
      </div>
    </Panel>
  )
}
