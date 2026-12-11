// The phases of one chat request, shared by the dashboard's request table and the chat
// playground's per-run engine facts so both draw the same split in the same colours.

import type { RequestDoneRecord } from '../lib/records'
import { seconds } from '../lib/format'
import { GLOSSARY } from '../lib/glossary'
import { StackedBar } from './charts'

/** What each continuation source means for the prompt it served. */
export const SOURCE_HINT: Record<string, string> = {
  l1: GLOSSARY.tierL1.body,
  l2: GLOSSARY.tierL2.body,
  l3: GLOSSARY.tierL3.body,
  none: 'Nothing was reused: the whole prompt was prefilled from zero.',
}

export const REQUEST_PHASES = [
  {
    key: 'queue',
    color: 'warning',
    hint: 'Waiting in the FIFO before a lane was available.',
  },
  {
    key: 'restore',
    color: 'blue',
    hint: 'Importing cached continuation state into the lane.',
  },
  { key: 'prefill', color: 'violet', hint: 'Evaluating prompt tokens no prefix covered.' },
  {
    key: 'decode',
    color: 'accent',
    hint: 'Generating tokens once the first one had been emitted.',
  },
] as const

/** Per-request TTFT split, drawn on the same phase colors the latency panel uses. */
export function RequestWaterfall({
  record,
  height = 5,
}: {
  record: RequestDoneRecord
  height?: number
}) {
  const t = record.timings_seconds
  const total = t.queue + t.restore + t.prefill + t.decode
  return (
    <StackedBar
      height={height}
      segments={REQUEST_PHASES.map((phase) => ({
        label: phase.key,
        value: t[phase.key],
        color: phase.color,
        hint: phase.hint,
        display: `${seconds(t[phase.key])} of ${seconds(total)}`,
      }))}
    />
  )
}
