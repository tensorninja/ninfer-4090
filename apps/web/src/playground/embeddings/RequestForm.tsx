import { useEffect, useRef } from 'react'
import { fileDataUrl } from '../images'
import type { EmbeddingModel } from '../models'
import { GrowArea } from '../Section'
import {
  DETAILS,
  imagePart,
  inputOf,
  itemsOf,
  partsOf,
  type EmbeddingRequest,
  type Item,
  type Part,
} from './request'

export function RequestForm({
  request,
  card,
  change,
  notify,
}: {
  request: EmbeddingRequest
  card?: EmbeddingModel
  change: (r: EmbeddingRequest) => void
  notify: (s: string) => void
}) {
  const items = itemsOf(request.input)
  const current = useRef<EmbeddingRequest | null>(request)
  current.current = request
  useEffect(() => {
    current.current = request
    return () => {
      current.current = null
    }
  }, [request])
  const setItems = (next: Item[]) =>
    change({ ...request, input: inputOf(next, Array.isArray(request.input) && items.length === 1) })
  const edit = (i: number, item: Item) => setItems(items.map((x, j) => (j === i ? item : x)))
  const move = (i: number, d: number) => {
    const next = [...items]
    ;[next[i], next[i + d]] = [next[i + d]!, next[i]!]
    setItems(next)
  }
  return (
    <div className="emb-form">
      <label>
        <input
          type="checkbox"
          checked={request.instruction === undefined}
          onChange={(e) => change({ ...request, instruction: e.target.checked ? undefined : '' })}
        />{' '}
        Use adapter instruction
      </label>
      <GrowArea
        className="pg-input"
        aria-label="Instruction for all items"
        disabled={request.instruction === undefined}
        value={request.instruction ?? card?.instruction ?? ''}
        placeholder={
          request.instruction === undefined
            ? 'No adapter instruction'
            : 'Empty means no instruction'
        }
        onChange={(e) => change({ ...request, instruction: e.target.value })}
      />
      <div className="pg-bar">
        <label>
          Dimensions{' '}
          <input
            className="pg-input emb-dim"
            type="number"
            list="embedding-sizes"
            min={card?.sizes[0]}
            max={card?.dimensions}
            step="1"
            value={request.dimensions ?? ''}
            placeholder={String(card?.dimensions ?? '')}
            onChange={(e) =>
              change({
                ...request,
                dimensions: e.target.value === '' ? undefined : e.target.valueAsNumber,
              })
            }
          />
          <datalist id="embedding-sizes">
            {card?.sizes.map((n) => (
              <option key={n} value={n} />
            ))}
          </datalist>
        </label>
        <label>
          Encoding{' '}
          <select
            className="pg-select"
            value={request.encoding_format ?? 'float'}
            onChange={(e) =>
              change({
                ...request,
                encoding_format: e.target.value === 'base64' ? 'base64' : 'float',
              })
            }
          >
            <option>float</option>
            <option>base64</option>
          </select>
        </label>
      </div>
      {items.map((item, i) => {
        const parts = partsOf(item)
        const updateParts = (next: Part[]) =>
          edit(
            i,
            typeof item === 'string' && next.length === 1 && next[0]?.type === 'text'
              ? next[0].text
              : { content: next },
          )
        const addImages = (urls: string[]) =>
          updateParts([...(typeof item === 'string' && !item ? [] : parts), ...urls.map(imagePart)])
        const updatePart = (j: number, p: Part) =>
          updateParts(parts.map((x, k) => (k === j ? p : x)))
        return (
          <fieldset key={i} className="emb-item">
            <legend>
              Item {i + 1} · {i === 0 ? 'initial query' : 'document'}
            </legend>
            {parts.map((part, j) => (
              <div key={j} className="emb-part">
                {part.type === 'text' ? (
                  <GrowArea
                    className="pg-input"
                    aria-label={`Item ${i + 1} text ${j + 1}`}
                    placeholder="Text"
                    value={part.text}
                    onChange={(e) => updatePart(j, { ...part, text: e.target.value })}
                  />
                ) : (
                  <>
                    <div className="pg-image">
                      {part.image_url.url.startsWith('data:image/') ? (
                        <img src={part.image_url.url} alt={`Item ${i + 1}, image ${j + 1}`} />
                      ) : (
                        <label>
                          Image URL{' '}
                          <input
                            className="pg-input"
                            type="url"
                            value={part.image_url.url}
                            placeholder="https://…"
                            onChange={(e) =>
                              updatePart(j, {
                                ...part,
                                image_url: { ...part.image_url, url: e.target.value },
                              })
                            }
                          />
                        </label>
                      )}
                    </div>
                    <label>
                      Detail{' '}
                      <select
                        className="pg-select"
                        title="Inkling 2 Mini uses native resolution and ignores detail. Qwen3.8-27B uses the selected profile."
                        value={part.image_url.detail ?? ''}
                        onChange={(e) => {
                          const detail = DETAILS.find((d) => d === e.target.value)
                          updatePart(j, { ...part, image_url: { ...part.image_url, detail } })
                        }}
                      >
                        <option value="">omit</option>
                        {DETAILS.map((d) => (
                          <option key={d}>{d}</option>
                        ))}
                      </select>
                    </label>
                  </>
                )}
                {(parts.length > 1 || part.type === 'image_url') && (
                  <button
                    className="button"
                    onClick={() => updateParts(parts.filter((_, k) => k !== j))}
                  >
                    remove part
                  </button>
                )}
              </div>
            ))}
            <div className="pg-bar">
              {!parts.some((p) => p.type === 'text') && (
                <button
                  className="button"
                  onClick={() => updateParts([...parts, { type: 'text', text: '' }])}
                >
                  add text
                </button>
              )}
              <button className="button" disabled={!card?.vision} onClick={() => addImages([''])}>
                add image URL
              </button>
              <label className="button emb-upload">
                upload image
                <input
                  type="file"
                  aria-label={`Upload images to item ${i + 1}`}
                  disabled={!card?.vision}
                  accept="image/*"
                  multiple
                  onChange={async (e) => {
                    const files = Array.from(e.target.files ?? [])
                    e.target.value = ''
                    if (!files.length) return
                    try {
                      const urls = await Promise.all(files.map(fileDataUrl))
                      if (current.current !== request)
                        throw new Error('The request changed. Select the images again.')
                      addImages(urls)
                    } catch (err) {
                      notify(String(err))
                    }
                  }}
                />
              </label>
              <button
                className="button"
                aria-label={`Move item ${i + 1} up`}
                disabled={!i}
                onClick={() => move(i, -1)}
              >
                ↑
              </button>
              <button
                className="button"
                aria-label={`Move item ${i + 1} down`}
                disabled={i === items.length - 1}
                onClick={() => move(i, 1)}
              >
                ↓
              </button>
              <button className="button" onClick={() => setItems(items.filter((_, j) => j !== i))}>
                remove item
              </button>
            </div>
          </fieldset>
        )
      })}
      <button
        className="button"
        disabled={items.length >= 2048}
        onClick={() => setItems([...items, ''])}
      >
        add item
      </button>
    </div>
  )
}
