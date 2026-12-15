import { expect, test } from 'bun:test'
import { streamRun, tokenTrace, type RunOutput } from './stream'
import { buildRequest } from './request'
import { freshColumn, conversationWith, type Protocol } from './model'

const token = (text: string) => ({
  token: text,
  logprob: -0.25,
  bytes: [...new TextEncoder().encode(text)],
  top_logprobs: [{ token: 'x', bytes: [120], logprob: -2.1 }],
})
const reasoning = token('é'),
  content = token('光')
async function read(protocol: Protocol, events: unknown[], logprobs = false) {
  const text = events
    .map((e) => 'data: ' + (typeof e === 'string' ? e : JSON.stringify(e)) + '\r\n\r\n')
    .join('')
  const bytes = new TextEncoder().encode(text),
    updates: RunOutput[] = []
  let cursor = 0
  const stream = new ReadableStream({
    pull(c) {
      if (cursor < bytes.length) c.enqueue(bytes.subarray(cursor, (cursor += 1)))
      else c.close()
    },
  })
  const body = buildRequest(
    conversationWith('Hello'),
    freshColumn({ model: 'model', protocol, logprobs: { on: logprobs, top: 0 } }),
  )
  const out = await streamRun(
    body,
    new AbortController().signal,
    (o) => updates.push(o),
    async () => new Response(stream, { headers: { 'x-request-id': 'req-9' } }),
  )
  return { out, updates }
}
test('Chat deltas survive byte-sized reads and join by call index, including the usage trailer', async () => {
  const chunk = (delta: unknown, logprobs: unknown = null) => ({ choices: [{ delta, logprobs }] })
  const timings = {
    prompt_n: 19,
    predicted_n: 7,
    prompt_ms: 30,
    predicted_ms: 58,
    ttft_ms: 40,
    prompt_per_second: 633,
    predicted_per_second: 120,
    cache_n: 2,
    draft_n: 4,
    draft_n_accepted: 3,
  }
  const { out, updates } = await read('chat', [
    chunk({ role: 'assistant' }),
    chunk({ reasoning_content: 'é' }, { reasoning_content: [reasoning], content: [] }),
    chunk({ content: '光' }, { content: [content], reasoning_content: [] }),
    chunk({
      tool_calls: [
        { index: 0, id: 'call_a', type: 'function', function: { name: 'weather', arguments: '' } },
      ],
    }),
    chunk({ tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] }),
    chunk({ tool_calls: [{ index: 0, function: { arguments: '"Nice"}' } }] }),
    { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
    { choices: [], usage: { total_tokens: 26 }, timings, id_slot: 0, session_digest: 'digest' },
    '[DONE]',
  ])
  expect(updates[2]?.content).toBe('')
  expect(updates[2]?.logprobs.reasoning).toEqual([reasoning])
  expect(out).toMatchObject({
    status: 'completed',
    content: '光',
    reasoning: 'é',
    logprobs: { content: [content], reasoning: [reasoning] },
    finish: 'tool_calls',
    timings,
    id_slot: 0,
    session_digest: 'digest',
    usage: { total_tokens: 26 },
    requestId: 'req-9',
    toolCalls: [
      {
        id: 'call_a',
        type: 'function',
        function: { name: 'weather', arguments: '{"city":"Nice"}' },
      },
    ],
  })
})
test('Responses reconciles full done events without duplicating text, scores or arguments', async () => {
  const event = (type: string, data = {}) => ({ type: 'response.' + type, ...data })
  const call = { type: 'function_call', name: 'convert', call_id: 'call2', arguments: '' }
  const { out } = await read('responses', [
    event('created'),
    event('output_item.added', { output_index: 0, item: { type: 'reasoning' } }),
    event('reasoning_summary_text.delta', { delta: 'é', logprobs: [reasoning] }),
    event('reasoning_summary_text.done', { text: 'é', logprobs: [reasoning] }),
    event('output_text.delta', { delta: '光', logprobs: [content] }),
    event('output_text.done', { text: '光', logprobs: [content] }),
    event('output_item.added', { output_index: 2, item: call }),
    event('function_call_arguments.delta', { output_index: 2, delta: '{' }),
    event('function_call_arguments.done', { output_index: 2, arguments: '{}' }),
    event('output_item.done', { output_index: 2, item: { ...call, arguments: '{}' } }),
    event('completed', {
      response: { status: 'completed', usage: { input_tokens: 3, output_tokens: 5 } },
    }),
  ])
  expect(out).toMatchObject({
    status: 'completed',
    reasoning: 'é',
    content: '光',
    logprobs: { reasoning: [reasoning], content: [content] },
    usage: { input_tokens: 3, output_tokens: 5 },
    toolCalls: [{ id: 'call2', function: { arguments: '{}', name: 'convert' } }],
  })
})
test('terminal errors and an interrupted transport retain the partial reply', async () => {
  const delta = { type: 'response.output_text.delta', delta: 'part' }
  for (const [events, status, help] of [
    [
      [delta, { type: 'response.failed', response: { error: { message: 'decode failed' } } }],
      'failed',
      'decode failed',
    ],
    [[delta], 'failed', 'terminal event'],
    [
      [
        delta,
        {
          type: 'response.incomplete',
          response: { incomplete_details: { reason: 'max_output_tokens' } },
        },
      ],
      'incomplete',
      null,
    ],
  ] as const) {
    const { out } = await read('responses', [...events])
    expect(out.content).toBe('part')
    expect(out.status).toBe(status)
    if (help) expect(out.error?.help).toContain(help)
    else expect(out.finish).toBe('max_output_tokens')
  }
  const { out } = await read('chat', [{ error: { message: 'slot fault' } }])
  expect(out.error?.help).toBe('slot fault')
})
test('HTTP errors keep OpenAI parameter paths, codes and the server request id', async () => {
  const body = buildRequest(conversationWith('Hello'), freshColumn({ model: 'absent' }))
  const out = await streamRun(
    body,
    new AbortController().signal,
    () => {},
    async () =>
      Response.json(
        { error: { message: 'unknown model', code: 'model_not_found', param: 'model' } },
        { status: 404, headers: { 'x-request-id': 'rejected' } },
      ),
  )
  expect(out.requestId).toBe('rejected')
  expect(out.error?.lines).toEqual([
    { msg: 'unknown model', code: 'model_not_found', loc: ['model'] },
  ])
  expect(out.error?.help).not.toContain('decision')
})
test('the Chat finish chunk carries the token trace, with null scores kept in place', async () => {
  const { out, updates } = await read(
    'chat',
    [
      { choices: [{ delta: { content: 'Hi' } }] },
      {
        prompt_token_ids: [151644, 872, 198],
        choices: [
          {
            delta: {},
            finish_reason: 'stop',
            token_ids: [13048, 151645],
            token_logprobs: [-0.125, null],
          },
        ],
      },
      '[DONE]',
    ],
    true,
  )
  expect(updates[0]?.trace).toBeUndefined()
  expect(out.trace).toEqual({
    prompt: [151644, 872, 198],
    ids: [13048, 151645],
    scores: [-0.125, null],
  })
  const { out: plain } = await read('chat', [{ choices: [{ finish_reason: 'stop' }] }, '[DONE]'])
  expect(plain.trace).toBeUndefined()
})
test('a non-streaming completion yields the same trace, and misaligned scores are dropped', () => {
  const completion = {
    object: 'chat.completion',
    prompt_token_ids: [1, 2],
    choices: [
      {
        index: 0,
        message: { role: 'assistant', content: 'ok' },
        finish_reason: 'stop',
        token_ids: [7, 8, 9],
        token_logprobs: [-1, null, -0.5],
      },
    ],
  }
  expect(tokenTrace(completion)).toEqual({
    prompt: [1, 2],
    ids: [7, 8, 9],
    scores: [-1, null, -0.5],
  })
  const [choice] = completion.choices
  expect(tokenTrace({ choices: [{ ...choice, token_logprobs: [-1] }] })).toEqual({
    prompt: [],
    ids: [7, 8, 9],
    scores: null,
  })
  expect(tokenTrace({ choices: [{ message: choice!.message }] })).toBeNull()
  expect(tokenTrace({ choices: [] })).toBeNull()
})
