import { expect, test } from 'bun:test'
import { prerender } from 'react-dom/static'

import { Markdown } from './Markdown'

async function html(text: string, streaming = false): Promise<string> {
  const { prelude } = await prerender(<Markdown text={text} streaming={streaming} />)
  return new Response(prelude).text()
}

test('links open in a new tab only for web and email targets', async () => {
  const out = await html(
    '[web](https://example.com/a), [rel](/v1/models) and [js](javascript:alert(1))',
  )
  expect(out).toContain(
    '<a href="https://example.com/a" target="_blank" rel="noopener noreferrer">web</a>',
  )
  expect(out).toContain('<span>rel</span>')
  expect(out).not.toContain('href="/v1')
  expect(out).not.toContain('href="javascript')
})

test('images are never fetched', async () => {
  const out = await html(
    '![a cat](https://example.com/cat.png)\n\n[![logo](https://x.test/l.png)](https://x.test)',
  )
  expect(out).not.toContain('<img')
  expect(out).toContain('title="https://example.com/cat.png">[image: <!-- -->a cat<!-- -->]</a>')
  expect(out).toContain('<span class="md-img">[image: logo]</span>')
})

test('raw HTML stays text and math renders with KaTeX', async () => {
  const out = await html('<b>bold</b>\n\n$$x^2$$')
  expect(out).not.toContain('<b>')
  expect(out).toContain('&lt;b&gt;')
  expect(out).toContain('katex')
})
