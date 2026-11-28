import { expect, test } from 'bun:test'

import { compactJson } from './json'
import { buildBody } from './request'
import {
  b64urlDecode,
  b64urlEncode,
  MAX_SHARE_LENGTH,
  readRequest,
  readShareHash,
  shareUrl,
} from './share'

const BODY =
  '{"state":{"id":9007199254740993,"note":"caf\u00e9 \u{1F600}"},"questions":{"q":{"type":"noul"},"q":{"type":"noul","instructions":"i"}},"model":"m"}'

test('a link carries the exact body text, big integers and repeated keys included', () => {
  const url = shareUrl('http://h:8080/playground', BODY)
  expect(url).toMatch(/^http:\/\/h:8080\/playground#r=[A-Za-z0-9_-]+$/)
  const shared = readShareHash(url.slice(url.indexOf('#')))!
  expect(compactJson(shared.state)).toBe('{"id":9007199254740993,"note":"caf\u00e9 \u{1F600}"}')
  expect(compactJson(shared.questions)).toBe(
    '{"q":{"type":"noul"},"q":{"type":"noul","instructions":"i"}}',
  )
  expect(shared.model).toBe('m')
})

test('decoding accepts the padding Python writes', () => {
  const encoded = b64urlEncode('{"a":1}')
  expect(encoded).not.toContain('=')
  expect(b64urlDecode(encoded + '=')).toBe('{"a":1}')
  // base64.urlsafe_b64encode(b'{"state":"s","questions":{}}')
  expect(readShareHash('#r=eyJzdGF0ZSI6InMiLCJxdWVzdGlvbnMiOnt9fQ==')).toMatchObject({ model: '' })
})

test('a hash that is not a readable request is told apart from no link at all', () => {
  expect(readShareHash('')).toBeUndefined()
  expect(readShareHash('#section')).toBeUndefined()
  expect(readShareHash('#r=%%%')).toBeNull()
  expect(readShareHash('#r=' + b64urlEncode('{"state": 1}'))).toBeNull()
  expect(readShareHash('#r=' + b64urlEncode('not json'))).toBeNull()
  expect(readShareHash('#r=/w')).toBeNull()
})

test('native OpenAI share links preserve ordered typed values and select their protocol', () => {
  const body =
    '{"input":[{"role":"user","content":"context"}],"questions":[{"type":"choice","name":"same","instructions":[{"type":"input_image","image_url":"https://example.test/img"}],"choices":[{"value":true},{"value":"true"},{"value":true}]},{"type":"predicate","name":"same","instructions":"Relevant?"}],"model":"decision-v7","prompt_cache_options":{"ttl":"30m"},"prompt_cache_key":null}'
  const hash = shareUrl('http://h:8080/playground', body).split('#')[1]!
  const shared = readShareHash('#' + hash)!
  expect(shared.protocol).toBe('openai')
  expect(
    buildBody(shared.state, shared.questions, shared.model, shared.protocol, shared.text).text,
  ).toBe(body)
  expect(readShareHash('#r=' + b64urlEncode('{"state":"s","input":"i","questions":[]}'))).toBeNull()
})

test('oversized links fail explicitly without omitting image bytes; JSON transfer remains exact', () => {
  const body =
    '{\n"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,' +
    'AAAA'.repeat(9000) +
    '"}]}],"questions":[{"type":"predicate","instructions":"?"}]}\n'
  expect(() => shareUrl('http://h/playground', body)).toThrow(
    'Export JSON instead; no images were omitted',
  )
  expect(readShareHash('#r=' + 'a'.repeat(MAX_SHARE_LENGTH))).toBeNull()
  const request = readRequest(body)!
  expect(
    buildBody(request.state, request.questions, request.model, request.protocol, request.text).text,
  ).toBe(body)
  expect(readRequest('{"input":"s","questions":[],"model":"m","unknown":true}')).toBeNull()
})
