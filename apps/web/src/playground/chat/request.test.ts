import { expect, test } from 'bun:test'
import { CHAT, parseChatCatalog } from '../models'
import { conversationWith, freshColumn } from './model'
import { buildRequest, parseChatBody, capabilities } from './request'
import { TEMPLATES, templateWorkspace } from './templates'
import { chatSnippets } from './snippets'

const entry = (id: string) => ({
  id,
  supported_endpoints: [CHAT],
  modalities: { vision: true },
  context_window: 65536,
})
const catalog = parseChatCatalog({ data: [entry('base-a'), entry('base')] })
test('catalog isolates generation entries and distinguishes absent capabilities from zero', () => {
  const effort = {
    levels: ['none', 'low'],
    default: null,
    can_disable: true,
    numeric: { min: 0, max: 0.99 },
  }
  const cards = parseChatCatalog({
    data: [
      { ...entry('base-a'), reasoning_efforts: effort, logprobs: { max_top_logprobs: 0 } },
      { id: 'judge', supported_endpoints: ['/v1/decisions'] },
      entry('base'),
    ],
  })
  expect(cards).toHaveLength(2)
  expect(cards[0]).toMatchObject({
    adapter: true,
    reasoning_efforts: effort,
    logprobs: { max_top_logprobs: 0 },
    vision: true,
    context_window: 65536,
  })
  expect(cards[1]?.reasoning_efforts).toBeUndefined()
  expect(cards[1]?.logprobs).toBeUndefined()
})
test.each(TEMPLATES)(
  '$label replays on both protocols without Chat-only fields leaking into Responses',
  (t) => {
    const { conversation, columns } = templateWorkspace(t, catalog)
    for (const column of columns) {
      const chat = buildRequest(conversation, column)
      expect(parseChatBody(chat.text)).toEqual(conversation)
      const b = JSON.parse(chat.text)
      expect(b.stream_options).toEqual({ include_usage: true })
      expect(b.model).toBeTruthy()
      const r = buildRequest(conversation, { ...column, protocol: 'responses' })
      const obj = JSON.parse(r.text)
      expect(obj).toMatchObject({ model: column.model, store: false, stream: true })
      expect(obj.input.length).toBeGreaterThan(0)
      for (const k of capabilities.responses.unavailable) expect(k in obj).toBe(false)
      if (column.seed !== undefined) expect(r.unavailable).toContain('seed')
      if (column.logprobs.on)
        expect(obj).toMatchObject({ include: ['message.output_text.logprobs'], top_logprobs: 5 })
      if (t.requirements.includes('vision'))
        expect(obj.input[0].content[0]).toMatchObject({
          type: 'input_image',
          image_url: expect.stringMatching(/^data:image\//),
        })
    }
    if (t.requirements.includes('generative adapter'))
      expect(columns.map((c) => c.model)).toEqual(['base', 'base-a'])
  },
)
test('a template keeps the current model only while the server serves it', () => {
  const blank = TEMPLATES.find((t) => t.name === 'blank')!
  expect(templateWorkspace(blank, catalog, 'base-a').columns[0]?.model).toBe('base-a')
  expect(templateWorkspace(blank, catalog, 'other-server-model').columns[0]?.model).toBe('base')
  expect(templateWorkspace(blank, [], 'offline').columns[0]?.model).toBe('offline')
})
test('ordered media, assistant reasoning, function calls and results have exact replay shapes', () => {
  const messages = [
    { role: 'system', content: 'Brief.' },
    {
      role: 'user',
      content: [
        { type: 'text', text: 'Inspect' },
        { type: 'video_url', video_url: { url: 'https://example.org/a.mp4' } },
        { type: 'image_url', image_url: { url: 'https://example.org/b.jpg', detail: 'auto' } },
      ],
    },
    {
      role: 'assistant',
      content: null,
      reasoning_content: 'Need data.',
      tool_calls: [
        { type: 'function', id: 'call7', function: { name: 'lookup', arguments: '{}' } },
      ],
    },
    { role: 'tool', tool_call_id: 'call7', content: '42' },
    { role: 'assistant', content: '42' },
    { role: 'user', content: 'Explain.' },
  ]
  const tools = [
    {
      type: 'function',
      function: { name: 'lookup', strict: false, parameters: { type: 'object' } },
    },
  ]
  const conversation = parseChatBody(JSON.stringify({ messages, tools, tool_choice: 'auto' }))
  const column = freshColumn({
    model: 'base',
    effort: 0,
    preserve_thinking: false,
    maxTokens: 16,
    logprobs: { on: true, top: 0 },
    temperature: 0,
    seed: '18446744073709551615',
  })
  const chat = buildRequest(conversation, column)
  expect(chat.text).toContain('"seed":18446744073709551615')
  expect(JSON.parse(chat.text)).toMatchObject({
    messages,
    tools,
    reasoning_effort: 0,
    preserve_thinking: false,
    logprobs: true,
    top_logprobs: 0,
    max_completion_tokens: 16,
    temperature: 0,
    return_token_ids: true,
  })
  const python = chatSnippets('http://localhost', chat).python
  expect(python).toContain('18446744073709551615')
  expect(python).toContain('"return_token_ids"]')
  expect(
    buildRequest(conversation, { ...column, logprobs: { on: false, top: 0 } }).text,
  ).not.toContain('return_token_ids')
  const r = buildRequest(conversation, {
    ...column,
    systemOverride: 'Override',
    protocol: 'responses',
  })
  expect(r.unavailable).toEqual(['seed'])
  expect(JSON.parse(r.text)).toEqual({
    model: 'base',
    instructions: 'Override',
    stream: true,
    store: false,
    input: [
      {
        type: 'message',
        role: 'user',
        content: [
          { type: 'input_text', text: 'Inspect' },
          { type: 'input_video', video_url: 'https://example.org/a.mp4' },
          { type: 'input_image', image_url: 'https://example.org/b.jpg', detail: 'auto' },
        ],
      },
      { type: 'reasoning', summary: [{ type: 'summary_text', text: 'Need data.' }] },
      { type: 'function_call', call_id: 'call7', name: 'lookup', arguments: '{}' },
      { type: 'function_call_output', call_id: 'call7', output: '42' },
      { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: '42' }] },
      { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Explain.' }] },
    ],
    tools: [{ type: 'function', ...tools[0]!.function }],
    tool_choice: 'auto',
    reasoning: { effort: 0 },
    preserve_thinking: false,
    max_output_tokens: 16,
    include: ['message.output_text.logprobs'],
    top_logprobs: 0,
    temperature: 0,
  })
})
test('invalid pasted fields and unsupported Responses settings have actionable diagnostics', () => {
  for (const [o, key] of [
    [{ messages: [{ role: 'tool', content: 'ok' }] }, 'messages[0]'],
    [
      { messages: [], tools: [{ type: 'function', function: { name: 'x', strict: true } }] },
      'tools[0]',
    ],
    [{ messages: [], tool_choice: 'required' }, 'tool_choice'],
  ] as const)
    expect(() => parseChatBody(JSON.stringify(o))).toThrow(key)
  expect(() =>
    buildRequest(
      conversationWith('q'),
      freshColumn({ protocol: 'responses', model: 'base', maxTokens: 15 }),
    ),
  ).toThrow('at least 16')
})
