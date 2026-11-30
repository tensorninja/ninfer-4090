import { expect, test } from 'bun:test'
import { renderToString } from 'react-dom/server'
import type { EmbeddingEngineView } from '../engine'
import { parseEmbeddingCatalog } from '../models'
import { readEmbeddingHash, shareUrl } from '../share'
import { embeddingSnippets } from '../snippets'
import { EmbeddingWorkspace } from './EmbeddingsPlayground'
import { presets } from './presets'
import { describeFailure } from '../errors'
import { imagePart, inputOf, parseEmbeddingRequest, requestProblem, type Item } from './request'
import { decodeVector, ranking, readVectors, similarity } from './results'

const card = {
  id: 'search',
  dimensions: 8,
  sizes: [2, 4, 8],
  maxTokens: 256,
  vision: true,
  instruction: 'Find matching passages.',
}
const liveFeed = (): EmbeddingEngineView => ({
  connection: 'live',
  source: 'live',
  done: [],
  errors: [],
  active: [],
})
const remote = 'https://images.example/parcel.png'
const content = { content: [{ type: 'text' as const, text: 'Colis' }, imagePart(remote)] }

test('catalog uses endpoint membership, not the model name or vision capability', () => {
  const models = parseEmbeddingCatalog({
    data: [
      { id: 'embedding', supported_endpoints: ['/v1/decisions'] },
      {
        id: 'search',
        supported_endpoints: ['/v1/embeddings'],
        embedding_dimensions: 8,
        matryoshka_dimensions: [2, 4, 8],
        modalities: { vision: true },
        max_item_tokens: 256,
        default_instruction: card.instruction,
      },
    ],
  })
  expect(models).toEqual([card])
})

test('form emits scalar text, text batches, typed content and mixed batches in item order', () => {
  const cases: [Item[], Item | Item[]][] = [
    [['one'], 'one'],
    [
      ['one', 'two'],
      ['one', 'two'],
    ],
    [[content], content],
    [
      [content, 'two'],
      [content, 'two'],
    ],
  ]
  for (const [items, expected] of cases) {
    const body = { model: 'search', input: inputOf(items) }
    expect(body.input).toEqual(expected)
    expect(parseEmbeddingRequest(JSON.stringify(body))).toEqual(body)
    expect(requestProblem(body, card)).toBeNull()
  }
})

test('custom dimensions inside the interval pass; overflow and token IDs are never truncated', () => {
  const request = { model: 'search', input: 'book a bicycle space', dimensions: 3 }
  expect(requestProblem(request, card)).toBeNull()
  for (const dimensions of [1, 9])
    expect(requestProblem({ ...request, dimensions }, card)).toContain('2–8')
  expect(requestProblem({ ...request, input: Array(2049).fill('x') }, card)).toContain('2,048')
  expect(
    requestProblem({ ...request, input: { content: Array(129).fill(imagePart(remote)) } }, card),
  ).toContain('128')
  expect(() => parseEmbeddingRequest('{"input":[1,2],"model":"search"}')).toThrow('Token IDs')
})

test('embedding links keep input shape, remote images and optional fields; reject another envelope', () => {
  const link = (text: string) =>
    new URL(shareUrl('https://example.test/playground/embeddings', text)).hash
  for (const instruction of [undefined, '', 'Compare receipts.']) {
    const text = JSON.stringify(
      {
        model: 'search',
        input: [content],
        dimensions: 3,
        user: 'Zoë',
        encoding_format: 'base64',
        instruction,
      },
      null,
      2,
    )
    expect(readEmbeddingHash(link(text))).toBe(text)
  }
  expect(readEmbeddingHash(link('{"model":"search","input":"hi","questions":[]}'))).toBeNull()
})

test('little-endian float32 bytes match the float response, including negative zero', () => {
  const expected = new Float32Array([1, -0.5, -0])
  expect(decodeVector('AACAPwAAAL8AAACA')).toEqual(expected)
  expect(Object.is(decodeVector('AACAPwAAAL8AAACA')[2], -0)).toBe(true)
  expect(decodeVector([1, -0.5, -0])).toEqual(expected)
  expect(() => decodeVector('AQI=')).toThrow('Incomplete')
})

test('the vision preset fits in a share link with both inline images intact', () => {
  const text = JSON.stringify(
    { model: 'search', input: presets.find((p) => p.vision)!.items },
    null,
    2,
  )
  expect(
    readEmbeddingHash(new URL(shareUrl('https://example.test/playground/embeddings', text)).hash),
  ).toBe(text)
})

test('embedding validation errors keep the OpenAI field and message, including on 422', () => {
  const error = {
    message: 'Vision is disabled',
    param: 'input[1].content',
    type: 'invalid_request_error',
    code: 'vision_disabled',
  }
  const view = describeFailure(
    { status: 422, text: '', data: { error }, odd: false },
    null,
    '/v1/embeddings',
    'openai',
  )
  expect(view.lines).toEqual([
    { loc: ['input', '1', 'content'], msg: error.message, type: error.type, code: error.code },
  ])
  expect(view.help).toContain('--vision dynamic')
})

test('retrieval uses the response index, excludes the query, and orders negative scores last', () => {
  const vs = [
    [1, 0],
    [-1, 0],
    [0.6, 0.8],
    [0, 1],
    [0, 1],
  ]
  const data = {
    object: 'list',
    model: 'search',
    data: vs.map((embedding, index) => ({ object: 'embedding', embedding, index })).reverse(),
    usage: { prompt_tokens: 21, total_tokens: 21 },
  }
  const { vectors, promptTokens } = readVectors(data, 5, 2)
  expect(promptTokens).toBe(21)
  expect(similarity(vectors[2]!, vectors[3]!)).toBeCloseTo(0.8, 6)
  expect(ranking(vectors, 0).map((x) => x.index)).toEqual([2, 3, 4, 1])
  expect(ranking(vectors, 1).at(-1)?.score).toBe(-1)
  expect(() =>
    readVectors({ ...data, data: [data.data[0], ...data.data.slice(0, -1)] }, 5, 2),
  ).toThrow('index')
})

test('snippets send typed parts, empty instruction, dimensions, user and requested encoding', async () => {
  const text = JSON.stringify(
    {
      model: 'search',
      input: [content, 'box'],
      user: 'u',
      encoding_format: 'base64',
      dimensions: 4,
      instruction: '',
    },
    null,
    2,
  )
  const { curl, python, js } = embeddingSnippets('http://localhost:8080', text)
  expect(curl).toContain('/v1/embeddings')
  expect(curl).toContain(`\n${text}\nNINFER_REQUEST`)
  for (const fragment of [
    'client.embeddings.create(',
    'model="search"',
    'input=[',
    remote,
    'extra_body={"instruction": ""}',
    'dimensions=4',
    'encoding_format="base64"',
    'user="u"',
  ])
    expect(python).toContain(fragment)
  const capture = async (url: string, options: RequestInit) => {
    expect(url).toBe('http://localhost:8080/v1/embeddings')
    expect(options.method).toBe('POST')
    expect(options.body).toBe(text)
    return Response.json({})
  }
  await Function('fetch', 'console', `return (async()=>{${js}})()`)(capture, { log: () => {} })
  const omitted = embeddingSnippets(
    'http://localhost:8080',
    '{"model":"search","input":"q"}',
  ).python
  expect(omitted).not.toContain('extra_body')
  expect(omitted).toContain('encoding_format="float"')
})

test('a shared remote image is editable without loading it; an empty catalog explains why Run is unavailable', () => {
  const initial = {
    text: JSON.stringify({ model: card.id, input: content }),
    mode: 'items' as const,
    preset: '',
  }
  const render = (models: (typeof card)[]) =>
    renderToString(
      <EmbeddingWorkspace
        models={models}
        initial={initial}
        save={false}
        notices={[]}
        engine={liveFeed()}
        onGoLive={() => {}}
      />,
    )
  const html = render([card])
  expect(html).toContain(card.instruction)
  expect(html).toContain(`value="${remote}"`)
  expect(html).not.toContain(`src="${remote}"`)
  expect(html).not.toContain(`href="${remote}"`)
  expect(render([])).toContain('no embedding adapter')
})
