import { expect, test } from 'bun:test'

import { chatWith, routeOf } from './route'

test('paths resolve to their view, unknown ones to the dashboard', () => {
  expect(routeOf('/')).toBe('dashboard')
  expect(routeOf('/playground')).toBe('playground')
  expect(routeOf('/playground/chat')).toBe('chat')
  expect(routeOf('/playground/chat/')).toBe('chat')
  expect(routeOf('/playground/embeddings')).toBe('embeddings')
  expect(routeOf('/playground/other')).toBe('dashboard')
  expect(chatWith('qwen3.8-27b:caveman 1')).toBe('?model=qwen3.8-27b%3Acaveman%201')
})
