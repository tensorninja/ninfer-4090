// The phases of one embedding, shared by the dashboard's Embeddings panel and the embeddings
// playground's per-run engine facts so both draw the same split in the same colours.

import type { EmbeddingDoneRecord } from '../lib/records'
import { embeddingPhases } from '../lib/derive'
import { seconds } from '../lib/format'
import { StackedBar } from './charts'
import { CHART } from './echart'

export const EMBEDDING_PHASES = [
  {
    key: 'wait',
    label: 'wait',
    color: CHART.warning,
    hint: 'Waiting in the bounded FIFO for a lane, which chat, decisions and embeddings share.',
  },
  {
    key: 'state',
    label: 'state',
    color: CHART.violet,
    hint: 'Prefilling the instruction state that every item continues.',
  },
  {
    key: 'vision',
    label: 'vision',
    color: CHART.accent,
    hint: 'Encoding image items. Part of the item time, shown on its own and never counted twice.',
  },
  {
    key: 'item',
    label: 'items',
    color: CHART.embedding,
    hint: 'The item passes, each item continuing the state alone, with the embedding head.',
  },
] as const

/** Per-embedding phase split, on the same colours as the summary bar. */
export function EmbeddingWaterfall({
  record,
  height = 5,
}: {
  record: EmbeddingDoneRecord
  height?: number
}) {
  const phases = embeddingPhases(record)
  const total = phases.wait + phases.state + phases.vision + phases.item
  return (
    <StackedBar
      height={height}
      segments={EMBEDDING_PHASES.map((phase) => ({
        label: phase.label,
        value: phases[phase.key],
        color: phase.color,
        hint: phase.hint,
        display: `${seconds(phases[phase.key])} of ${seconds(total)}`,
      }))}
    />
  )
}
