import { useMemo } from 'react'

import {
  decisionCounts,
  embeddingCounts,
  summarizeDecisions,
  summarizeEmbeddings,
  summarizeRequests,
  type PoolEntry,
} from '../lib/derive'
import type { EngineState } from '../lib/engine-client'
import type { AdapterInventory, SystemOneSurface } from '../lib/records'
import { latest } from '../lib/series'
import { cacheFromRecords } from '../lib/telemetry'
import { useExperts } from '../lib/use-experts'
import { AdaptersPanel } from '../panels/AdaptersPanel'
import { CachePanel } from '../panels/CachePanel'
import { ChurnPanel } from '../panels/ChurnPanel'
import { EmbeddingsPanel } from '../panels/EmbeddingsPanel'
import { EnergyPanel } from '../panels/EnergyPanel'
import { ExpertsPanel } from '../panels/ExpertsPanel'
import { GpuPanel } from '../panels/GpuPanel'
import { Headline } from '../panels/Headline'
import { LatencyPanel } from '../panels/LatencyPanel'
import { MemoryPanel } from '../panels/MemoryPanel'
import { RequestsPanel } from '../panels/RequestsPanel'
import { SchedulerPanel } from '../panels/SchedulerPanel'
import { SharedGpuPanel } from '../panels/SharedGpuPanel'
import { SlotsPanel } from '../panels/SlotsPanel'
import { SystemOnePanel } from '../panels/SystemOnePanel'
import { ThroughputPanel } from '../panels/ThroughputPanel'
import { TrainingJobPanel } from '../panels/TrainingJobPanel'

export function Dashboard({
  state,
  adapters,
  pool,
  surface,
  systemOne,
  embeddings,
}: {
  state: EngineState
  adapters: AdapterInventory | undefined
  pool: PoolEntry[]
  surface: SystemOneSurface | undefined
  systemOne: boolean
  /** Whether this server answers embeddings or a replayed log recorded one: headline stats. */
  embeddings: boolean
}) {
  // Summaries are pure over the retained record window; recomputing them on every 1 Hz telemetry
  // poll would be wasted work on a list that only changes when a request completes.
  const summary = useMemo(() => summarizeRequests(state.requests), [state.requests])
  const decisionSummary = useMemo(() => summarizeDecisions(state.decisions), [state.decisions])
  const embeddingSummary = useMemo(() => summarizeEmbeddings(state.embeddings), [state.embeddings])

  const engine = state.serverStart?.engine
  const replay = state.source === 'file'
  const experts = useExperts(!replay)
  const decisionTotals = replay ? undefined : state.telemetry?.decisions
  const counts = useMemo(
    () => decisionCounts(decisionTotals, state.decisions, state.decisionErrors),
    [decisionTotals, state.decisions, state.decisionErrors],
  )
  const embeddingTotals = replay ? undefined : state.telemetry?.embeddings
  const embedded = useMemo(
    () => embeddingCounts(embeddingTotals, state.embeddings, state.embeddingErrors),
    [embeddingTotals, state.embeddings, state.embeddingErrors],
  )
  const lanes = state.telemetry?.scheduler.max_concurrency ?? engine?.max_concurrency

  // Live telemetry wins; a replayed log reconstructs the same cache view from its own records.
  const cache = useMemo(
    () => state.telemetry?.cache ?? cacheFromRecords(latest(state.throughput), state.serverStart),
    [state.telemetry, state.throughput, state.serverStart],
  )

  return (
    <>
      <Headline
        telemetry={state.telemetry}
        records={state.throughput}
        summary={summary}
        decisions={decisionSummary}
        decisionCounts={counts}
        systemOne={systemOne}
        embeddings={embeddingSummary}
        embeddingCounts={embedded}
        embeddingsServed={embeddings}
        engine={engine}
      />

      <main className="grid">
        {state.telemetry?.owner?.kind === 'trainer' && (
          <TrainingJobPanel owner={state.telemetry.owner} />
        )}
        {state.telemetry?.owner && <SharedGpuPanel state={state} />}
        <ThroughputPanel records={state.throughput} lanes={lanes} />
        <SchedulerPanel telemetry={state.telemetry} records={state.throughput} engine={engine} />
        <GpuPanel gpu={state.telemetry?.gpu} history={state.gpu} replay={replay} />
        <EnergyPanel records={state.throughput} gpu={state.telemetry?.gpu} replay={replay} />
        <MemoryPanel memory={state.telemetry?.memory} gpu={state.telemetry?.gpu} replay={replay} />
        <CachePanel cache={cache} summary={summary} replay={replay} />
        <ChurnPanel records={state.throughput} summary={summary} replay={replay} />
        <LatencyPanel summary={summary} />
        <SlotsPanel
          slots={state.telemetry?.slots}
          maxContext={state.telemetry?.memory.max_context ?? 0}
          replay={replay}
        />
        <RequestsPanel requests={state.requests} active={state.active} />
        <SystemOnePanel
          decisions={state.decisions}
          summary={decisionSummary}
          counts={counts}
          active={state.activeDecisions}
          errors={state.decisionErrors}
          pool={pool}
          surface={surface}
          replay={replay}
        />
        <EmbeddingsPanel
          embeddings={state.embeddings}
          summary={embeddingSummary}
          counts={embedded}
          active={state.activeEmbeddings}
          errors={state.embeddingErrors}
          pool={pool}
          replay={replay}
        />
        <AdaptersPanel
          inventory={adapters}
          bank={replay ? undefined : state.telemetry?.adapters}
          pool={pool}
          binding={surface?.binding}
          requests={state.requests}
          decisions={state.decisions}
          decisionCounts={counts}
          embeddings={state.embeddings}
          embeddingCounts={embedded}
          records={state.throughput}
        />
        <ExpertsPanel status={experts} replay={replay} />
      </main>
    </>
  )
}
