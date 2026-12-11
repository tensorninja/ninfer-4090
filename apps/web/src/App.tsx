import { useEffect, useMemo, useRef } from 'react'

import { TopBar } from './components/topbar'
import { adapterPool } from './lib/derive'
import { useRoute } from './lib/route'
import { useEngine } from './lib/use-engine'
import { ChatPlayground } from './playground/chat/ChatPlayground'
import { ChatStore } from './playground/chat/store'
import { chatFeed, type EmbeddingEngineView } from './playground/engine'
import { Playground, type EngineView } from './playground/Playground'
import { PlaygroundStore } from './playground/store'
import { EmbeddingsPlayground } from './playground/embeddings/EmbeddingsPlayground'
import { Dashboard } from './views/Dashboard'

export function App() {
  const engine = useEngine()
  const route = useRoute()
  const { state } = engine

  // One playground for the life of the page: switching to the dashboard neither loses the
  // request being edited nor abandons a decision in flight, which the engine would log as a 499.
  const playground = useRef<PlaygroundStore | null>(null)
  playground.current ??= new PlaygroundStore()
  // Likewise for chat: its streams outlive a visit to another view.
  const chat = useRef<ChatStore | null>(null)
  chat.current ??= new ChatStore()

  // Live inventory wins; a replayed log carries the same block on its own server_start, so a
  // registered-but-unused adapter is still named offline.
  const adapters = state.telemetry?.adapters ?? state.serverStart?.adapters
  const pool = useMemo(() => adapterPool(adapters), [adapters])
  const surface = state.telemetry?.systemone ?? state.serverStart?.systemone
  // System One earns its readings when this server can answer a decision or a log recorded one.
  const systemOne = pool.some((entry) => entry.kind === 'decision') || state.decisions.length > 0
  // Embeddings likewise, from an embedding adapter or a recorded embedding.
  const embeddingsServed =
    pool.some((entry) => entry.kind === 'embedding') ||
    state.embeddings.length > 0 ||
    state.embeddingErrors.length > 0

  // The slices the playgrounds join their runs against. Each keeps its identity until a record of
  // its kind arrives, so the 1 Hz telemetry poll does not re-render the editor.
  const { connection, source, decisions, activeDecisions, decisionErrors } = state
  const { embeddings, activeEmbeddings, embeddingErrors } = state
  const embeddingView = useMemo<EmbeddingEngineView>(
    () => ({
      connection,
      source,
      done: embeddings,
      errors: embeddingErrors,
      active: activeEmbeddings,
    }),
    [connection, source, embeddings, embeddingErrors, activeEmbeddings],
  )
  const { requests, requestErrors, requestStarts } = state
  // chatFeed reads only these slices, so the 1 Hz telemetry poll leaves the feed as it is.
  const chatView = useMemo(
    () => chatFeed(state),
    [connection, source, requests, requestErrors, requestStarts],
  )
  // Fed on every route, so a run that finishes while another view shows still pins its record.
  useEffect(() => chat.current!.setEngine(chatView), [chatView])
  const lanes =
    state.telemetry?.scheduler.max_concurrency ?? state.serverStart?.engine.max_concurrency

  // The telemetry poll replaces the surface object every second, so the target is rebuilt only
  // when one of its fields changes.
  const { target, kv_cache, max_state_tokens } = surface ?? {}
  const decisionTarget = useMemo(
    () => ({ target, kv_cache, max_state_tokens }),
    [target, kv_cache, max_state_tokens],
  )
  const engineView = useMemo<EngineView>(
    () => ({
      connection,
      source,
      decisions,
      activeDecisions,
      decisionErrors,
      target: decisionTarget,
    }),
    [connection, source, decisions, activeDecisions, decisionErrors, decisionTarget],
  )

  return (
    <div className="console" data-route={route}>
      <TopBar
        engine={engine}
        route={route}
        systemOne={systemOne || Boolean(surface?.supported)}
        binding={surface?.binding}
        embeddings={embeddingsServed}
      />
      {route === 'chat' ? (
        <ChatPlayground store={chat.current} lanes={lanes} resumeLive={engine.resumeLive} />
      ) : route === 'playground' ? (
        <Playground store={playground.current} engine={engineView} resumeLive={engine.resumeLive} />
      ) : route === 'embeddings' ? (
        <EmbeddingsPlayground engine={embeddingView} resumeLive={engine.resumeLive} />
      ) : (
        <Dashboard
          state={state}
          adapters={adapters}
          pool={pool}
          surface={surface}
          systemOne={systemOne}
          embeddings={embeddingsServed}
        />
      )}
    </div>
  )
}
