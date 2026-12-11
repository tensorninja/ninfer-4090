// Model output as Markdown, rendered with comark.
//
// Plain Markdown only: comark's default plugins (components, attributes, frontmatter, raw HTML,
// linkify) are off, so HTML in the output shows as text. Math is KaTeX. Links open in a new tab
// only for http(s) and mailto targets, and images are never fetched: each shows as a link to its
// URL. While a reply streams, the text is split into blocks and every settled block keeps its
// parse, so a chunk re-renders only the tail, which streamingText() closes the way the finished
// reply would.

import { MarkdownClient } from '@comark/react'
import math from '@comark/plugin-katex'
import { Math as MathNode } from '@comark/plugin-katex/react'
import '@comark/plugin-katex/katex.css'
import { createContext, memo, useContext, useMemo, type ReactNode } from 'react'

import { linkable, markdownBlocks, streamingText, wholeDocument } from './markdown-blocks'

// comark re-creates its parser when these change identity, so they are module constants.
const OPTIONS = { registerDefaultPlugins: false, autoClose: false, headingIds: false } as const
const PLUGINS = [math({ brackets: true })]

const InsideLink = createContext(false)

export function MarkdownLink({ href, children }: { href?: unknown; children?: ReactNode }) {
  const target = linkable(href)
  if (target === null) return <span>{children}</span>
  return (
    <a href={target} target="_blank" rel="noopener noreferrer">
      <InsideLink value>{children}</InsideLink>
    </a>
  )
}

/** An image in model output: its alt text, linked to its URL, never loaded. */
export function MarkdownImage({ src, alt }: { src?: unknown; alt?: string }) {
  const inside = useContext(InsideLink)
  const url = linkable(src)
  const label = alt || url || 'image'
  if (url === null || inside)
    return <span className="md-img">{url === null && !alt ? null : `[image: ${label}]`}</span>
  return (
    <a className="md-img" href={url} target="_blank" rel="noopener noreferrer" title={url}>
      [image: {label}]
    </a>
  )
}

const COMPONENTS = { a: MarkdownLink, img: MarkdownImage, math: MathNode }

const Block = memo(function Block({ text, streaming }: { text: string; streaming: boolean }) {
  return (
    <MarkdownClient
      value={text}
      streaming={streaming}
      options={OPTIONS}
      plugins={PLUGINS}
      components={COMPONENTS}
    />
  )
})

export function Markdown({ text, streaming }: { text: string; streaming: boolean }) {
  const blocks = useMemo(() => {
    const shown = streaming ? streamingText(text) : text
    // A link definition may serve any block, so such text parses as one document.
    return wholeDocument(shown) ? [shown] : markdownBlocks(shown)
  }, [text, streaming])
  return (
    <div className="md">
      {blocks.map((block, i) => (
        <Block key={i} text={block} streaming={streaming && i === blocks.length - 1} />
      ))}
    </div>
  )
}
