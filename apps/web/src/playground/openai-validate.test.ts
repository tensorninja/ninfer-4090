import { expect, test } from 'bun:test'

import { compactJson } from './json'
import { analyzeOpenAI } from './openai-validate'
import type { EditorState } from './request'
import type { Analysis, Problem } from './validate'

const predicate = { type: 'predicate', instructions: 'Is this relevant?' }
const choice = {
  type: 'choice',
  instructions: 'Choose.',
  choices: [{ value: true }, { value: 'yes' }],
}
const score = {
  type: 'score',
  instructions: 'Rate.',
  levels: [{ label: 'low' }, { label: 'high' }],
}

const editor = (stateText = '"context"', qText = JSON.stringify([predicate])): EditorState => ({
  protocol: 'openai',
  stateMode: 'json',
  qMode: 'json',
  stateText,
  qText,
  model: 'decision-adapter',
  fields: [],
  questions: [],
})

const analyze = (input: unknown, questions: unknown = [predicate]) =>
  analyzeOpenAI(editor(JSON.stringify(input), JSON.stringify(questions)), null)

function errorAt(analysis: Analysis, where: string): Problem {
  const problem = analysis.problems.find(
    (item) => item.severity === 'error' && item.where === where,
  )
  expect(problem).toBeDefined()
  return problem!
}

function highlighted(e: EditorState, problem: Problem): string {
  const loc = problem.loc
  expect(loc && 'text' in loc).toBe(true)
  if (!loc || !('text' in loc)) return ''
  return (loc.text === 'state' ? e.stateText : e.qText).slice(...loc.at)
}

test('native questions preserve order, duplicate names, and typed duplicate choice values', () => {
  const input = [
    { role: 'user', type: 'message', content: [{ type: 'input_text', text: 'context' }] },
  ]
  const questions = [
    { ...score, name: 'same', levels: [{ label: 'same', description: '' }, { label: 'same' }] },
    { ...predicate, name: 'same' },
    {
      ...choice,
      choices: [{ value: false }, { value: 'false', description: 'text' }, { value: false }],
    },
  ]
  const result = analyze(input, questions)
  expect(result.problems).toEqual([])
  expect(result.state.blocker).toBe('')
  expect(result.questions.blocker).toBe('')
  expect(result.body?.protocol).toBe('openai')
  expect(JSON.parse(result.body!.text)).toEqual({ input, questions, model: 'decision-adapter' })
})

test.each(
  [
    '',
    [],
    [{ role: 'user', content: '' }],
    [{ role: 'user', content: [] }],
    [
      { role: 'user', content: 'one' },
      { role: 'user', content: [{ type: 'input_text', text: 'two' }] },
    ],
  ].map((input) => ({ input })),
)('accepts native empty and text-only input: $input', ({ input }) => {
  expect(analyze(input).errors).toBe(0)
})

test.each([
  [null, 'input', 'Expected an array.'],
  [{ state: 'context' }, 'input', 'Expected an array.'],
  [[null], 'input[0]', 'Expected an object.'],
  [
    [{ role: 'tool', content: 'text' }],
    'input[0].role',
    'Expected user, developer, system, or assistant.',
  ],
  [[{ content: 'text' }], 'input[0].role', 'Missing required parameter.'],
  [[{ role: 'user' }], 'input[0].content', 'Missing required parameter.'],
  [[{ role: 'user', content: null }], 'input[0].content', 'Expected a string or an array.'],
  [[{ role: 'user', content: 'text', type: null }], 'input[0].type', 'Expected a string.'],
  [[{ role: 'user', content: 'text', type: 'other' }], 'input[0].type', 'Expected message.'],
  [[{ role: 'user', content: 'text', name: 'user' }], 'input[0].name', 'Unknown parameter.'],
] as const)('rejects invalid native input at %s', (input, path, message) => {
  expect(errorAt(analyze(input), path).msg).toBe(message)
})

test.each([
  [null, 'input[0].content[0]', 'Expected an object.'],
  [{ text: 'text' }, 'input[0].content[0].type', 'Missing required parameter.'],
  [
    { type: 'input_image', image_url: 'file:///image.png' },
    'input[0].content[0].image_url',
    'Expected an inline base64 image data URI or an HTTP(S) URL.',
  ],
  [
    { type: 'output_text', text: 'text' },
    'input[0].content[0].type',
    'Expected input_text, input_image, or input_json.',
  ],
  [{ type: 'input_text' }, 'input[0].content[0].text', 'Missing required parameter.'],
  [{ type: 'input_text', text: false }, 'input[0].content[0].text', 'Expected a string.'],
  [
    { type: 'input_text', text: 'text', annotations: [] },
    'input[0].content[0].annotations',
    'Unknown parameter.',
  ],
] as const)('rejects invalid content parts: %j', (part, path, message) => {
  expect(errorAt(analyze([{ role: 'user', content: [part] }]), path).msg).toBe(message)
})

test.each([
  [{ q: predicate }, 'questions', 'Expected an array.'],
  [[null], 'questions[0]', 'Expected an object.'],
  [[{ instructions: 'text' }], 'questions[0].type', 'Missing required parameter.'],
  [[{ type: null }], 'questions[0].type', 'Expected a string.'],
  [
    [{ type: 'noul', instructions: 'text' }],
    'questions[0].type',
    'Expected predicate, choice, or score.',
  ],
  [[{ type: 'predicate' }], 'questions[0].instructions', 'Missing required parameter.'],
  [
    [{ ...predicate, instructions: null }],
    'questions[0].instructions',
    'Expected a string or an array.',
  ],
  [[{ ...predicate, name: false }], 'questions[0].name', 'Expected a string.'],
  [[{ ...predicate, criteria: null }], 'questions[0].criteria', 'Unknown parameter.'],
  [[{ ...predicate, choices: [] }], 'questions[0].choices', 'Unknown parameter.'],
  [[{ ...choice, levels: [] }], 'questions[0].levels', 'Unknown parameter.'],
  [
    [{ type: 'choice', instructions: 'text' }],
    'questions[0].choices',
    'Missing required parameter.',
  ],
  [[{ ...choice, choices: {} }], 'questions[0].choices', 'Expected an array.'],
  [[{ ...score, choices: [] }], 'questions[0].choices', 'Unknown parameter.'],
  [[{ type: 'score', instructions: 'text' }], 'questions[0].levels', 'Missing required parameter.'],
] as const)('rejects invalid native questions: %j', (questions, path, message) => {
  expect(errorAt(analyze('context', questions), path).msg).toBe(message)
})

test.each([
  ['choice', 'choices', 'value', true],
  ['score', 'levels', 'label', 'high'],
] as const)(
  'validates %s option objects without TypeSafe coercion',
  (type, key, valueKey, validValue) => {
    for (const [option, suffix, message] of [
      [null, '', 'Expected an object.'],
      [{}, `.${valueKey}`, 'Missing required parameter.'],
      [{ [valueKey]: 1 }, `.${valueKey}`, 'Expected a string.'],
      [{ [valueKey]: null }, `.${valueKey}`, 'Expected a string.'],
      [{ [valueKey]: validValue, description: null }, '.description', 'Expected a string.'],
      [{ [valueKey]: validValue, extra: '' }, '.extra', 'Unknown parameter.'],
    ] as const) {
      const result = analyze('context', [
        { type, instructions: '', [key]: [option, { [valueKey]: validValue }] },
      ])
      expect(errorAt(result, `questions[0].${key}[0]${suffix}`).msg).toBe(message)
    }
    if (type === 'score') {
      expect(
        errorAt(
          analyze('context', [{ ...score, levels: [{ label: false }, { label: 'high' }] }]),
          'questions[0].levels[0].label',
        ).msg,
      ).toBe('Expected a string.')
    }
  },
)

test.each([
  ['questions', 1, 400],
  ['choices', 2, 255],
  ['levels', 2, 10],
] as const)(
  '%s enforces native array bounds, counting duplicates as separate items',
  (key, min, max) => {
    for (const count of [min - 1, min, max, max + 1]) {
      const item =
        key === 'questions' ? predicate : key === 'choices' ? { value: true } : { label: 'same' }
      const items = Array.from({ length: count }, () => item)
      const result = analyze(
        'context',
        key === 'questions' ? items : [{ ...(key === 'choices' ? choice : score), [key]: items }],
      )
      if (count < min || count > max) {
        expect(errorAt(result, key === 'questions' ? key : `questions[0].${key}`).msg).toBe(
          `Expected between ${min} and ${max} items.`,
        )
      } else {
        expect(result.problems).toEqual([])
      }
    }
  },
)

test('schema errors highlight exact values, unknown keys, and missing-field objects', () => {
  const e = editor(
    '[{"role":"tool","content":"context"}]',
    '[{"type":"predicate","instructions":null,"extra":1},{"type":"choice","instructions":""}]',
  )
  const result = analyzeOpenAI(e, null)
  expect(highlighted(e, errorAt(result, 'input[0].role'))).toBe('"tool"')
  expect(highlighted(e, errorAt(result, 'questions[0].instructions'))).toBe('null')
  expect(highlighted(e, errorAt(result, 'questions[0].extra'))).toBe('"extra"')
  expect(highlighted(e, errorAt(result, 'questions[1].choices'))).toBe(
    '{"type":"choice","instructions":""}',
  )
})

test('duplicate keys keep their spelling and last value, including overwritten large integers', () => {
  const e = editor(
    '[{"role":"assistant","role":"user","content":"context"}]',
    '[{"type":9007199254740993,"type":"choice","instructions":null,"instructions":"","choices":[{"value":9007199254740993,"value":true},{"value":false}]}]',
  )
  const result = analyzeOpenAI(e, null)
  expect(result.errors).toBe(0)
  expect(result.warnings).toBe(4)
  expect(result.body?.text).toContain(e.stateText)
  expect(result.body?.text).toContain(e.qText)
  expect(compactJson(result.questions.node!)).toBe(e.qText)
  const typeWarning = result.problems.find((problem) => problem.where === 'questions[0].type')!
  expect(typeWarning.severity).toBe('warning')
  expect(typeWarning.loc).toEqual({
    text: 'questions',
    at: [e.qText.lastIndexOf('"type"'), e.qText.lastIndexOf('"type"') + 6],
  })
})

test.each(['state', 'questions'] as const)(
  'invalid %s JSON reports syntax position and has no body',
  (section) => {
    const e = editor()
    const broken = '[\n  ] extra'
    if (section === 'state') e.stateText = broken
    else e.qText = broken
    const result = analyzeOpenAI(e, null)
    const problem = result.problems.find((item) => item.parse)!
    expect(result.body).toBeNull()
    expect(result[section].blocker).toBe('')
    expect(problem).toMatchObject({
      sec: section,
      severity: 'error',
      where: `${section === 'state' ? 'input' : 'questions'}, line 2`,
      loc: { text: section, at: [broken.indexOf('extra'), broken.indexOf('extra')] },
    })
  },
)

test('OpenAI always reads the native JSON instead of TypeSafe form drafts', () => {
  const e = { ...editor(), stateMode: 'fields' as const, qMode: 'form' as const }
  const result = analyzeOpenAI(e, null)
  expect(result.errors).toBe(0)
  expect(JSON.parse(result.body!.text).input).toBe('context')
  expect(JSON.parse(result.body!.text).questions).toEqual([predicate])
})

test('model is required, TypeSafe aliases are blocked, and unknown pool names only warn', () => {
  for (const model of ['', ' ', 'jev-latest']) {
    const result = analyzeOpenAI({ ...editor(), model }, null)
    expect(errorAt(result, 'model').loc).toEqual({ el: 'model' })
  }
  expect(analyzeOpenAI(editor(), null).problems).toEqual([])
  expect(analyzeOpenAI(editor(), ['decision-adapter']).problems).toEqual([])
  const unknown = analyzeOpenAI(editor(), ['other-adapter'])
  expect(unknown.errors).toBe(0)
  expect(unknown.warnings).toBe(1)
  expect(unknown.problems[0]).toMatchObject({ sec: 'model', severity: 'warning', where: 'model' })
})

test('string limits count Unicode characters, with a separate larger input limit', () => {
  const limit = 1048576
  const instructions = '\u{1d11e}'.repeat(limit)
  expect(analyze('context', [{ ...predicate, instructions }]).errors).toBe(0)
  expect(
    errorAt(
      analyze('context', [{ ...predicate, instructions: instructions + 'x' }]),
      'questions[0].instructions',
    ).msg,
  ).toBe(`String exceeds the maximum of ${limit} Unicode characters.`)
  expect(analyze('x'.repeat(limit + 1)).errors).toBe(0)
  expect(errorAt(analyze('x'.repeat(10485761)), 'input').msg).toBe(
    'String exceeds the maximum of 10485760 Unicode characters.',
  )
})

test('inline image details accept the native enum, null and omission with a separate payload bound', () => {
  for (const detail of ['auto', 'low', 'high', 'original', null, undefined]) {
    const image = {
      type: 'input_image',
      image_url: 'data:image/png;base64,' + 'AAAA'.repeat(300000),
      detail,
    }
    expect(analyze([{ role: 'user', content: [image] }]).errors).toBe(0)
  }
})

test.each([
  [{ type: 'input_image' }, 'image_url', 'Missing required parameter.'],
  [{ type: 'input_image', image_url: null }, 'image_url', 'Expected a string.'],
  [
    { type: 'input_image', image_url: { url: 'data:image/png;base64,AA==' } },
    'image_url',
    'Expected a string.',
  ],
  [{ type: 'input_image', file_id: 'file-123' }, 'file_id', 'Unknown parameter.'],
  [
    { type: 'input_image', image_url: 'data:image/png;base64,AA==', detail: true },
    'detail',
    'Expected a string.',
  ],
  [
    { type: 'input_image', image_url: 'data:image/png;base64,AA==', detail: 'full' },
    'detail',
    'Expected auto, low, high, or original.',
  ],
  [{ type: 'input_video' }, 'type', 'Expected input_text, input_image, or input_json.'],
] as const)(
  'rejects unsupported image fields and types at their native path: %j',
  (part, suffix, message) => {
    expect(
      errorAt(analyze([{ role: 'user', content: [part] }]), `input[0].content[0].${suffix}`).msg,
    ).toBe(message)
  },
)

test('image count spans messages, duplicate fields use their last value, and discovered vision false blocks images', () => {
  const image = { type: 'input_image', image_url: 'data:image/png;base64,AA==' }
  const input = [
    { role: 'user', content: Array(64).fill(image) },
    { role: 'user', content: Array(64).fill(image) },
  ]
  expect(analyze(input).errors).toBe(0)
  input[1]!.content.push(image)
  expect(errorAt(analyze(input), 'input[1].content[64]').msg).toContain('128')
  const e = editor(
    '[{"role":"user","content":[{"type":"input_image","image_url":"remote","image_url":"data:image/png;base64,AA==","detail":false,"detail":null}]}]',
  )
  expect(analyzeOpenAI(e, null).errors).toBe(0)
  expect(analyzeOpenAI(e, ['decision-adapter'], true).errors).toBe(0)
  expect(errorAt(analyzeOpenAI(e, ['decision-adapter'], false), 'input').msg).toContain('--vision')
})

const remote = { type: 'input_image', image_url: 'https://example.test/image.png' }
const textPart = { type: 'input_text', text: 'x' }
const jsonPart = { type: 'input_json', data: [{}, { nested: [null, false, 1] }] }
const fn = { type: 'function_call', call_id: 'a', name: 'tools.lookup', arguments: '{}' }
const custom = { type: 'custom_tool_call', call_id: 'b', name: 'tool', input: 'lookup' }
const output = { type: 'function_call_output', call_id: 'a', output: [remote] }

test('mixed history, repeated outputs, and multimodal instructions are accepted without rewriting', () => {
  const input = [
    { role: 'developer', content: [{ ...textPart, prompt_cache_breakpoint: {} }] },
    { role: 'system', content: 'system' },
    { role: 'user', content: [jsonPart, { ...remote, prompt_cache_breakpoint: null }] },
    {
      role: 'assistant',
      phase: 'commentary',
      content: [
        { type: 'output_text', text: 'response' },
        { type: 'refusal', refusal: 'refused' },
      ],
    },
    { ...fn, namespace: 'tools', status: 'in_progress', id: null },
    custom,
    output,
    output,
    {
      type: 'custom_tool_call_output',
      call_id: 'b',
      status: 'completed',
      output: [{ ...textPart, prompt_cache_breakpoint: { mode: 'explicit' } }],
    },
  ]
  const questions = [{ ...predicate, instructions: [textPart, jsonPart, remote] }]
  const result = analyze(input, questions)
  expect(result.problems).toEqual([])
  expect(result.body!.value).toEqual({ model: 'decision-adapter', input, questions })
})

test.each([
  [[output, fn], 'input[0].call_id', 'No earlier function_call has this call_id.'],
  [
    [fn, { ...custom, call_id: 'a' }],
    'input[1].call_id',
    'Another call in input has this call_id.',
  ],
  [
    [custom, { ...output, call_id: 'b' }],
    'input[1].call_id',
    'This call_id belongs to a custom_tool_call, not a function_call.',
  ],
  [[{ ...fn, call_id: '' }], 'input[0].call_id', 'Expected 1 to 64 characters.'],
  [
    [{ ...custom, name: 'tool.name' }],
    'input[0].name',
    "Expected 1 to 64 characters of A-Z, a-z, 0-9, '_' or '-'.",
  ],
  [
    [{ ...fn, namespace: 'ns.x' }],
    'input[0].namespace',
    "Expected 1 to 128 characters of A-Z, a-z, 0-9, '_' or '-'.",
  ],
  [
    [{ ...fn, status: 'ready' }],
    'input[0].status',
    'Expected in_progress, completed, or incomplete.',
  ],
  [
    [{ role: 'assistant', phase: 'final', content: [] }],
    'input[0].phase',
    'Expected commentary or final_answer.',
  ],
  [[{ role: 'user', phase: null, content: [] }], 'input[0].phase', 'Unknown parameter.'],
  [[{ role: 'system', content: [remote] }], 'input[0].content[0].type', 'Expected input_text.'],
  [
    [{ role: 'assistant', content: [textPart] }],
    'input[0].content[0].type',
    'Expected output_text or refusal.',
  ],
  [
    [fn, { ...output, output: [jsonPart] }],
    'input[1].output[0].type',
    'Expected input_text or input_image.',
  ],
  [
    [{ role: 'user', content: [{ ...jsonPart, prompt_cache_breakpoint: null }] }],
    'input[0].content[0].prompt_cache_breakpoint',
    'Unknown parameter.',
  ],
  [
    [{ role: 'developer', content: [{ ...textPart, prompt_cache_breakpoint: { mode: null } }] }],
    'input[0].content[0].prompt_cache_breakpoint.mode',
    'Expected a string.',
  ],
  [
    [{ role: 'user', content: [{ ...remote, prompt_cache_breakpoint: { mode: 'implicit' } }] }],
    'input[0].content[0].prompt_cache_breakpoint.mode',
    'Expected explicit.',
  ],
] as const)('rejects invalid history at %s', (input, path, msg) => {
  expect(errorAt(analyze(input), path).msg).toBe(msg)
})

test('instruction arrays have their own bounds and no cache breakpoints', () => {
  const run = (instructions: unknown[]) => analyze('', [{ ...predicate, instructions }])
  expect(run(Array(16384).fill(textPart)).errors).toBe(0)
  for (const parts of [[], Array(16385).fill(textPart)])
    expect(errorAt(run(parts), 'questions[0].instructions').msg).toBe(
      'Expected between 1 and 16384 items.',
    )
  for (const part of [remote, textPart])
    expect(
      errorAt(
        run([{ ...part, prompt_cache_breakpoint: null }]),
        'questions[0].instructions[0].prompt_cache_breakpoint',
      ).msg,
    ).toBe('Unknown parameter.')
})

test('images share one budget across tool outputs and all questions, including vision checks', () => {
  const questions = [
    { ...predicate, instructions: Array(126).fill(remote) },
    { ...predicate, instructions: [remote] },
  ]
  expect(analyze([fn, output], questions).errors).toBe(0)
  questions[1]!.instructions.push(remote)
  expect(errorAt(analyze([fn, output], questions), 'questions[1].instructions[1]').msg).toContain(
    'at most 128',
  )
  expect(
    errorAt(analyzeOpenAI(editor('"text"', JSON.stringify(questions)), null, false), 'questions')
      .msg,
  ).toContain('--vision')
})

test('input_json validates shape, container depth, value count and compact UTF-8', () => {
  const run = (data: unknown) =>
    analyze('', [{ ...predicate, instructions: [{ type: 'input_json', data }] }])
  const path = 'questions[0].instructions[0].data'
  expect(run([]).errors).toBe(0)
  expect(errorAt(run(null), path).msg).toBe('Expected an object or an array of objects.')
  expect(errorAt(run([{}, []]), path + '[1]').msg).toBe('Expected an object.')
  let nested = {}
  for (let i = 1; i < 32; i++) nested = { nested }
  expect(run(nested).errors).toBe(0)
  expect(errorAt(run([nested]), path).msg).toBe('JSON exceeds 32 container levels.')
  expect(run({ a: Array(9998).fill(null) }).errors).toBe(0)
  expect(errorAt(run({ a: Array(9999).fill(null) }), path).msg).toBe('JSON exceeds 10000 values.')
  const exact = 'é'.repeat((262144 - 8) / 2)
  expect(run({ s: exact }).errors).toBe(0)
  expect(errorAt(run({ s: exact + 'x' }), path).msg).toBe(
    'JSON exceeds 262144 bytes of compact UTF-8.',
  )
})

test('JSON byte limit uses parsed keys and Python-rendered numbers, not raw number spellings', () => {
  const normalized = '{"n":[1.0,0,1e-05,1e+20,9007199254740993],"s":""}'
  const prefix =
    '[{"type":"predicate","instructions":[{"type":"input_json","data":{"n":[1.00000,-0,0.00001,1E20,9007199254740993],"s":false,"s":"'
  const suffix = '"}}]}]'
  const padding = 'x'.repeat(262144 - normalized.length)
  expect(analyzeOpenAI(editor('[]', prefix + padding + suffix), null).errors).toBe(0)
  expect(
    errorAt(
      analyzeOpenAI(editor('[]', prefix + padding + 'x' + suffix), null),
      'questions[0].instructions[0].data',
    ).msg,
  ).toContain('262144 bytes')
})

test.each(['1e400', '"\\ud800"', '{"\\udfff":true}'])(
  'rejects unrepresentable input_json data: %s',
  (value) => {
    const q = `[{"type":"predicate","instructions":[{"type":"input_json","data":{"n":${value}}}]}]`
    expect(errorAt(analyzeOpenAI(editor('[]', q), null), '').msg).toBe('Invalid JSON body.')
  },
)

test('cache envelope distinguishes null, omitted, and invalid options', () => {
  const run = (extra: object) =>
    analyzeOpenAI(
      {
        ...editor(),
        requestText: JSON.stringify({
          model: 'decision-adapter',
          input: 'context',
          questions: [predicate],
          ...extra,
        }),
      },
      null,
    )
  for (const options of [
    null,
    {},
    { mode: null },
    { mode: 'implicit' },
    { mode: 'explicit', ttl: '30m' },
  ]) {
    expect(run({ prompt_cache_options: options, prompt_cache_key: '𐐀'.repeat(64) }).errors).toBe(0)
  }
  expect(run({ prompt_cache_key: null }).errors).toBe(0)
  expect(errorAt(run({ prompt_cache_key: '𐐀'.repeat(65) }), 'prompt_cache_key').msg).toContain(
    '64 Unicode characters',
  )
  for (const [options, suffix, msg] of [
    [false, '', 'Expected an object.'],
    [{ mode: 'off' }, '.mode', 'Expected implicit or explicit.'],
    [{ ttl: null }, '.ttl', 'Expected a string.'],
    [{ ttl: '1h' }, '.ttl', 'Expected 30m.'],
    [{ extra: true }, '.extra', 'Unknown parameter.'],
  ] as const)
    expect(
      errorAt(run({ prompt_cache_options: options }), 'prompt_cache_options' + suffix).msg,
    ).toBe(msg)
})
