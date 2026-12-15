import { expect, test } from 'bun:test'

import models from '../lib/fixtures/models.json'
import { reloadAdapter, ReloadError } from './adapters'
import { parseChatCatalog } from './models'

const fingerprint = 'ab'.repeat(32)

test('the chat catalog carries each adapter fingerprint and none for the base model', () => {
  const cards = parseChatCatalog(models)
  expect(cards[0]).toMatchObject({ id: 'qwen3.8-27b', adapter: false, fingerprint: undefined })
  expect(cards.filter((c) => c.adapter).every((c) => /^[0-9a-f]{64}$/.test(c.fingerprint!))).toBe(
    true,
  )
})

test('a reload posts an empty body to the escaped id and returns the new fingerprint', async () => {
  const sent: [string, RequestInit][] = []
  const r = await reloadAdapter('qwen3.8-27b-caveman-1', async (input, init) => {
    sent.push([input, init])
    return Response.json({
      model: 'qwen3.8-27b-caveman-1',
      fingerprint,
      rank: 16,
      sites: ['attention', 'mlp'],
    })
  })
  expect(sent).toEqual([
    [
      '/v1/adapters/qwen3.8-27b-caveman-1/reload',
      { method: 'POST', headers: { accept: 'application/json' } },
    ],
  ])
  expect(r).toEqual({
    model: 'qwen3.8-27b-caveman-1',
    fingerprint,
    rank: 16,
    sites: ['attention', 'mlp'],
  })
})

async function failure(response: () => Promise<Response>) {
  try {
    await reloadAdapter('a/b', response)
  } catch (e) {
    expect(e).toBeInstanceOf(ReloadError)
    return (e as ReloadError).view
  }
  throw new Error('The reload succeeded.')
}

test('reload refusals keep the server message under a title for their status', async () => {
  const refuse = (status: number, message: string, code: string) => () =>
    Promise.resolve(
      Response.json({ error: { message, type: 'invalid_request_error', code } }, { status }),
    )
  for (const [status, title, message] of [
    [404, 'Unknown adapter (HTTP 404)', 'model not found'],
    [409, 'The new file does not fit (HTTP 409)', 'rank 32 exceeds the bank rank 16'],
    [422, 'The adapter file is invalid (HTTP 422)', 'bad magic'],
  ] as const) {
    const view = await failure(refuse(status, message, 'adapter_reload_failed'))
    expect(view.title).toBe(title)
    expect(view.lines).toEqual([
      { loc: [], msg: message, code: 'adapter_reload_failed', type: 'invalid_request_error' },
    ])
  }
  const net = await failure(() => Promise.reject(new TypeError('Failed to fetch')))
  expect(net.title).toBe('The server did not answer')
  expect(net.help).toContain('/v1/adapters/a%2Fb/reload (Failed to fetch)')
  const odd = await failure(() => Promise.resolve(Response.json({ ok: true })))
  expect(odd.title).toBe('Unexpected reload response (HTTP 200)')
  const plain = await failure(() => Promise.resolve(new Response('upstream down', { status: 502 })))
  expect(plain).toMatchObject({
    title: 'Reload failed (HTTP 502)',
    lines: [{ loc: [], msg: 'upstream down' }],
  })
})
