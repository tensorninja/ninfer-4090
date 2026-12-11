import { expect, test } from 'bun:test'
import { EngineClient, initialEngineState } from '../../lib/engine-client'
import { chatFeed, joinFacts, RECORD_GRACE_MS } from '../engine'
import { ChatStore, readChatHash } from './store'
import type { FetchChat } from './stream'
import { TEMPLATES } from './templates'

const drafts = { load: async () => null, save: async () => {} }
const request = (event: string, id: string) =>
  `{"schema_version":29,"server_instance_id":"s","event":"${event}","request":{"x_request_id":"${id}","sampling":{"seed":18446744073709551615}}}`
const result = (id: string) =>
  new Response(
    'data: ' +
      JSON.stringify({
        choices: [
          {
            delta: {
              reasoning_content: 'check',
              content: 'Done',
              tool_calls: [
                { index: 0, id: 'call_a', function: { name: 'lookup', arguments: '{}' } },
              ],
            },
          },
        ],
      }) +
      '\n\ndata: [DONE]\n\n',
    { headers: { 'x-request-id': id } },
  )
function setup(send: FetchChat = async () => result('req')) {
  const store = new ChatStore(drafts, send),
    id = store.getSnapshot().workspace.columns[0]!.id
  store.updateColumn(id, { model: 'base' })
  return { store, id }
}

test('share and JSON carry the workspace but not outputs; oversized images stay available in exports', async () => {
  const { store, id } = setup()
  store.setSystem('答え')
  store.addMessage({ role: 'user', content: 'こんにちは' })
  store.duplicateColumn(id)
  await store.run(id)
  const url = new URL(store.shareLink('http://localhost/playground/chat'))
  expect(url.hash).toStartWith('#c=')
  expect(readChatHash(url.hash)).toEqual(store.getSnapshot().workspace)
  expect(readChatHash('#r=unrelated')).toBeUndefined()
  expect(readChatHash('#c=!')).toBeNull()
  expect(store.exportJSON()).not.toContain('call_a')
  store.answerTool(id, 'call_a')
  expect(store.getSnapshot().workspace.conversation.messages.slice(-2)).toEqual([
    {
      role: 'assistant',
      content: 'Done',
      reasoning: 'check',
      tool_calls: [
        { id: 'call_a', type: 'function', function: { name: 'lookup', arguments: '{}' } },
      ],
    },
    { role: 'tool', call_id: 'call_a', content: '' },
  ])
  store.applyTemplate(TEMPLATES.find((t) => t.name === 'describe')!)
  expect(() => store.shareLink('http://localhost/playground/chat')).toThrow('Export JSON')
  const imported = setup().store
  imported.importJSON(store.exportJSON())
  expect(imported.getSnapshot().workspace).toEqual(store.getSnapshot().workspace)
  expect(imported.getSnapshot().runs.size).toBe(0)
})
test('record join uses x_request_id in replay, pins uint64 seed without rounding, and keeps terminal facts past ring eviction', async () => {
  let state = initialEngineState
  const engine = new EngineClient((next) => {
    state = next
  })
  engine.loadFile(
    'runs.jsonl',
    [
      request('request_start', 'req'),
      request('request_error', 'other'),
      request('request_done', 'req'),
    ].join('\n'),
  )
  const feed = chatFeed(state),
    { store, id } = setup()
  await store.run(id)
  store.setEngine(feed)
  expect(store.facts(id)?.kind).toBe('done')
  store.pinSeed(id)
  expect(store.getSnapshot().workspace.columns[0]?.seed).toBe('18446744073709551615')
  store.setEngine({ ...feed, done: [] })
  expect(store.facts(id)?.kind).toBe('done')
  const ref = store.getSnapshot().runs.get(id)!
  expect(joinFacts({ ...ref, pinned: undefined, id: 'other' }, feed, 0).kind).toBe('error')
  const live = { ...feed, done: [], source: 'live', connection: 'live' } as const
  expect(joinFacts({ ...ref, pinned: undefined }, live, ref.doneAt + 1)).toMatchObject({
    kind: 'waiting',
    start: { request: { x_request_id: 'req' } },
  })
  expect(
    joinFacts({ ...ref, pinned: undefined }, live, ref.doneAt + RECORD_GRACE_MS + 1).kind,
  ).toBe('missing')
  await expect(store.run(id)).rejects.toThrow('live mode')
})
test('run all snapshots the input and cancelling one column does not stop its sibling', async () => {
  const pending: { body: string; signal: AbortSignal; finish: () => void }[] = []
  const { store, id } = setup(
    async (_, init) =>
      new Promise((resolve, reject) => {
        const signal = init.signal!
        signal.addEventListener('abort', () => reject(signal.reason))
        pending.push({ body: String(init.body), signal, finish: () => resolve(result('second')) })
      }),
  )
  const second = store.duplicateColumn(id)
  store.addMessage({ role: 'user', content: 'shared' })
  store.addMessage({ role: 'assistant', content: 'discarded' })
  const done = store.runFrom(1)
  expect(pending).toHaveLength(2)
  expect(pending[0]!.body).not.toContain('discarded')
  store.setSystem('edited after posting')
  expect(pending[1]!.body).not.toContain('edited')
  store.stop(id)
  expect(pending[1]!.signal.aborted).toBe(false)
  pending[1]!.finish()
  await done
  expect(store.getSnapshot().runs.get(id)?.output.status).toBe('stopped')
  expect(store.getSnapshot().runs.get(second)?.output.content).toBe('Done')
  store.appendReply(second)
  expect(store.getSnapshot().workspace.conversation.messages.at(-1)).toMatchObject({
    role: 'assistant',
    reasoning: 'check',
  })
})
