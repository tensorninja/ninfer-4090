// Polls GET /experts at 1 Hz while the dashboard is shown and the source is live.
//
// The dashboard owns this poll rather than the EngineClient. The map is its only reader, and the
// playground routes have no use for a 6,144-cell body every second. The feed survives a switch to
// replay, which is how the panel knows the server reports routing.

import { useEffect, useState } from 'react'

import { advance, parseExperts, type ExpertsFeed } from './experts'

export type ExpertsStatus =
  /** No answer yet, or the model is still loading. */
  | { kind: 'waiting' }
  /** A dense model, or a server without the endpoint. Polling stops. */
  | { kind: 'absent' }
  | { kind: 'ready'; feed: ExpertsFeed }

const INTERVAL_MS = 1000

export function useExperts(live: boolean): ExpertsStatus {
  const [status, setStatus] = useState<ExpertsStatus>({ kind: 'waiting' })
  const absent = status.kind === 'absent'

  useEffect(() => {
    if (!live || absent) return
    let cancelled = false
    const poll = async () => {
      try {
        const response = await fetch('/experts', { headers: { accept: 'application/json' } })
        if (cancelled) return
        if (response.status === 404) {
          setStatus({ kind: 'absent' })
          return
        }
        if (!response.ok) return
        const reply = parseExperts(await response.json())
        if (cancelled || reply === null || reply.kind === 'loading') return
        if (reply.kind === 'dense') {
          setStatus({ kind: 'absent' })
          return
        }
        setStatus((previous) => ({
          kind: 'ready',
          feed: advance(previous.kind === 'ready' ? previous.feed : null, reply.counts),
        }))
      } catch {
        // Offline: the telemetry poll reports it; the map keeps its last reading.
      }
    }
    void poll()
    const timer = setInterval(() => void poll(), INTERVAL_MS)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [live, absent])

  return status
}
