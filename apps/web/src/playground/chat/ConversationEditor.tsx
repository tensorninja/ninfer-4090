// The shared conversation every column runs: the system message, the turns with their media,
// reasoning and tool calls, and the tools, as a form or as Chat Completions JSON.

import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { cx } from '../../components/ui'
import { CodeEditor } from '../CodeEditor'
import { imagePayloadError, MAX_IMAGES } from '../images'
import { tryParse } from '../json'
import { EditorSection, GrowArea } from '../Section'
import type { Conversation, Message, Part, ToolCall } from './model'
import { chatMessages } from './request'
import type { ChatStore } from './store'

type Mode = 'form' | 'json'
const ROLES: readonly Message['role'][] = ['user', 'assistant', 'tool']
const DETAILS = ['auto', 'low', 'high', 'original'] as const

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

/** The conversation as the messages, tools and tool_choice of a Chat Completions body. */
export function conversationJSON(c: Conversation) {
  return JSON.stringify(
    {
      messages: chatMessages(c),
      ...(c.tools.length ? { tools: c.tools } : {}),
      tool_choice: c.tool_choice,
    },
    null,
    2,
  )
}

/** Text that follows a value edited elsewhere, kept as typed while it is the source of that value. */
function useMirror<T>(value: T, render: (value: T) => string) {
  const [text, setText] = useState(() => render(value))
  const own = useRef(value)
  if (own.current !== value) {
    own.current = value
    const next = render(value)
    if (next !== text) setText(next)
  }
  return [text, setText, own] as const
}

export interface VisionGate {
  ok: boolean
  /** Why media is unavailable, when it is. */
  reason?: string
}

function PartsEditor({
  store,
  index,
  message,
  vision,
  notify,
}: {
  store: ChatStore
  index: number
  message: Exclude<Message, { role: 'assistant' }>
  vision: VisionGate
  notify: (text: string) => void
}) {
  const content = message.content
  const files = useRef<HTMLInputElement>(null)
  const [reading, setReading] = useState(false)
  const parts: Part[] =
    typeof content === 'string' ? (content ? [{ type: 'text', text: content }] : []) : content
  const set = (next: Part[]) => store.setParts(index, next)
  const media = parts.some((p) => p.type !== 'text')
  return (
    <div className="chat-parts">
      {typeof content === 'string' ? (
        <GrowArea
          className="pg-input"
          aria-label={`Message ${index + 1} text`}
          data-loc={`msg-${index}`}
          placeholder="Message text"
          value={content}
          onChange={(event) =>
            store.editMessage(index, { ...message, content: event.target.value })
          }
        />
      ) : (
        content.map((part, j) => (
          <div key={j} className={cx('chat-part', `chat-part--${part.type}`)}>
            {part.type === 'text' ? (
              <GrowArea
                className="pg-input"
                aria-label={`Message ${index + 1} part ${j + 1} text`}
                data-loc={j === 0 ? `msg-${index}` : undefined}
                placeholder="Text"
                value={part.text}
                onChange={(event) =>
                  set(
                    parts.map((p, k) => (k === j ? { type: 'text', text: event.target.value } : p)),
                  )
                }
              />
            ) : part.type === 'image_url' ? (
              <>
                {part.image_url.url.startsWith('data:') &&
                !imagePayloadError(part.image_url.url) ? (
                  <img
                    className="chat-part__img"
                    src={part.image_url.url}
                    alt={`Message ${index + 1}, image part ${j + 1}`}
                  />
                ) : (
                  <input
                    className="pg-input"
                    aria-label={`Message ${index + 1} part ${j + 1} image URL`}
                    placeholder="https://… image URL"
                    value={part.image_url.url}
                    onChange={(event) =>
                      set(
                        parts.map((p, k) =>
                          k === j
                            ? { ...part, image_url: { ...part.image_url, url: event.target.value } }
                            : p,
                        ),
                      )
                    }
                  />
                )}
                <select
                  className="pg-select"
                  aria-label={`Detail for message ${index + 1} image part ${j + 1}`}
                  value={part.image_url.detail ?? ''}
                  onChange={(event) => {
                    const detail = event.target.value as (typeof DETAILS)[number] | ''
                    const { detail: _, ...rest } = part.image_url
                    set(
                      parts.map((p, k) =>
                        k === j ? { ...part, image_url: detail ? { ...rest, detail } : rest } : p,
                      ),
                    )
                  }}
                >
                  <option value="">detail: omit</option>
                  {DETAILS.map((d) => (
                    <option key={d} value={d}>
                      detail: {d}
                    </option>
                  ))}
                </select>
              </>
            ) : (
              <input
                className="pg-input"
                aria-label={`Message ${index + 1} part ${j + 1} video URL`}
                placeholder="https://… video URL"
                value={part.video_url.url}
                onChange={(event) =>
                  set(
                    parts.map((p, k) =>
                      k === j ? { type: 'video_url', video_url: { url: event.target.value } } : p,
                    ),
                  )
                }
              />
            )}
            {typeof content !== 'string' ? (
              <button
                type="button"
                className="pg-icon"
                aria-label={`Remove part ${j + 1} of message ${index + 1}`}
                title="Remove this part"
                onClick={() => set(parts.filter((_, k) => k !== j))}
              >
                ✕
              </button>
            ) : null}
          </div>
        ))
      )}
      <div className="chat-parts__tools">
        {media ? (
          <button
            type="button"
            className="button"
            onClick={() => set([...parts, { type: 'text', text: '' }])}
          >
            + text
          </button>
        ) : null}
        <button
          type="button"
          className="button"
          disabled={!vision.ok || reading}
          title={
            vision.reason ?? 'Attach image files; they are sent inline with their original bytes'
          }
          onClick={() => files.current?.click()}
        >
          {reading ? 'reading…' : '+ image'}
        </button>
        <input
          ref={files}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={async (event) => {
            const selected = Array.from(event.currentTarget.files ?? [])
            event.currentTarget.value = ''
            if (!selected.length) return
            setReading(true)
            try {
              await store.addImageFiles(index, selected)
            } catch (error) {
              notify(messageOf(error))
            } finally {
              setReading(false)
            }
          }}
        />
        <button
          type="button"
          className="button"
          disabled={!vision.ok}
          title={vision.reason ?? 'Add an image by HTTP(S) URL'}
          onClick={() => set([...parts, { type: 'image_url', image_url: { url: '' } }])}
        >
          + image URL
        </button>
        <button
          type="button"
          className="button"
          disabled={!vision.ok}
          title={vision.reason ?? 'Add a video by HTTP(S) URL (Chat Completions only)'}
          onClick={() => set([...parts, { type: 'video_url', video_url: { url: '' } }])}
        >
          + video URL
        </button>
      </div>
    </div>
  )
}

const newCallId = () => `call_${Math.random().toString(36).slice(2, 10)}`

function AssistantEditor({
  store,
  index,
  message,
}: {
  store: ChatStore
  index: number
  message: Extract<Message, { role: 'assistant' }>
}) {
  const calls = message.tool_calls ?? []
  const edit = (patch: Partial<typeof message>) => {
    const next = { ...message, ...patch }
    if (!next.reasoning) delete next.reasoning
    if (!next.tool_calls?.length) delete next.tool_calls
    // An assistant turn with tool calls and no text sends null content.
    next.content = next.content || (next.tool_calls?.length ? null : '')
    store.editMessage(index, next)
  }
  const setCall = (j: number, call: ToolCall) =>
    edit({ tool_calls: calls.map((c, k) => (k === j ? call : c)) })
  return (
    <div className="chat-parts">
      <GrowArea
        className="pg-input"
        aria-label={`Message ${index + 1} text`}
        data-loc={`msg-${index}`}
        placeholder={calls.length ? '(no text: tool calls only)' : 'Assistant reply'}
        value={message.content ?? ''}
        onChange={(event) => edit({ content: event.target.value })}
      />
      <details className="chat-sub" open={Boolean(message.reasoning)}>
        <summary>reasoning</summary>
        <GrowArea
          className="pg-input"
          aria-label={`Message ${index + 1} reasoning`}
          placeholder="Earlier reasoning, sent as reasoning_content"
          value={message.reasoning ?? ''}
          onChange={(event) => edit({ reasoning: event.target.value })}
        />
      </details>
      {calls.map((call, j) => (
        <fieldset key={j} className="chat-call">
          <legend>tool call {j + 1}</legend>
          <input
            className="pg-input"
            aria-label={`Tool call ${j + 1} id`}
            placeholder="id"
            value={call.id}
            onChange={(event) => setCall(j, { ...call, id: event.target.value })}
          />
          <input
            className="pg-input"
            aria-label={`Tool call ${j + 1} function name`}
            placeholder="function name"
            value={call.function.name}
            onChange={(event) =>
              setCall(j, { ...call, function: { ...call.function, name: event.target.value } })
            }
          />
          <button
            type="button"
            className="pg-icon"
            aria-label={`Remove tool call ${j + 1}`}
            title="Remove this tool call"
            onClick={() => edit({ tool_calls: calls.filter((_, k) => k !== j) })}
          >
            ✕
          </button>
          <GrowArea
            className="pg-input chat-call__args"
            aria-label={`Tool call ${j + 1} arguments`}
            placeholder='{"arguments": "as a JSON object"}'
            spellCheck={false}
            value={call.function.arguments}
            onChange={(event) =>
              setCall(j, { ...call, function: { ...call.function, arguments: event.target.value } })
            }
          />
        </fieldset>
      ))}
      <div className="chat-parts__tools">
        <button
          type="button"
          className="button"
          onClick={() =>
            edit({
              tool_calls: [
                ...calls,
                { id: newCallId(), type: 'function', function: { name: '', arguments: '{}' } },
              ],
            })
          }
        >
          + tool call
        </button>
      </div>
    </div>
  )
}

function MessageCard({
  store,
  index,
  message,
  last,
  callIds,
  vision,
  notify,
}: {
  store: ChatStore
  index: number
  message: Message
  last: boolean
  /** Tool call ids of the assistant turns before this message. */
  callIds: string[]
  vision: VisionGate
  notify: (text: string) => void
}) {
  const n = index + 1
  const attempt = (action: () => unknown) => {
    try {
      const result = action()
      if (result instanceof Promise) result.catch((error) => notify(messageOf(error)))
    } catch (error) {
      notify(messageOf(error))
    }
  }
  return (
    <li
      className={cx('pg-card chat-msg', `chat-msg--${message.role}`)}
      aria-label={`Message ${n}, ${message.role}`}
    >
      <div className="pg-card__head">
        <span className="chat-msg__n" aria-hidden="true">
          {n}
        </span>
        <span className="seg" role="group" aria-label={`Role of message ${n}`}>
          {ROLES.map((role) => (
            <button
              key={role}
              type="button"
              aria-pressed={message.role === role}
              onClick={() => attempt(() => store.changeRole(index, role))}
            >
              {role}
            </button>
          ))}
        </span>
        <span className="pg-card__tools">
          <button
            type="button"
            className="pg-icon"
            aria-label={`Move message ${n} up`}
            title="Move up"
            disabled={index === 0}
            onClick={() => store.moveMessage(index, index - 1)}
          >
            ↑
          </button>
          <button
            type="button"
            className="pg-icon"
            aria-label={`Move message ${n} down`}
            title="Move down"
            disabled={last}
            onClick={() => store.moveMessage(index, index + 1)}
          >
            ↓
          </button>
          <button
            type="button"
            className="pg-icon"
            aria-label={`Run every column from message ${n}`}
            title={
              last
                ? 'Run every column on the conversation'
                : 'Run every column from here; the messages after this one are removed'
            }
            onClick={() => {
              if (
                !last &&
                !window.confirm(`Run from message ${n}? The messages after it are removed.`)
              )
                return
              attempt(() => store.runFrom(index))
            }}
          >
            ▶
          </button>
          <button
            type="button"
            className="pg-icon"
            aria-label={`Delete message ${n}`}
            title="Delete this message"
            onClick={() => store.removeMessage(index)}
          >
            ✕
          </button>
        </span>
      </div>
      {message.role === 'assistant' ? (
        <AssistantEditor store={store} index={index} message={message} />
      ) : (
        <>
          {message.role === 'tool' ? (
            <label className="chat-field chat-field--row">
              <span>tool_call_id</span>
              <input
                className={cx('pg-input', !message.call_id && 'is-warn')}
                list={`chat-calls-${index}`}
                placeholder="the id of the call this answers"
                value={message.call_id}
                onChange={(event) =>
                  store.editMessage(index, { ...message, call_id: event.target.value })
                }
              />
              <datalist id={`chat-calls-${index}`}>
                {callIds.map((id) => (
                  <option key={id} value={id} />
                ))}
              </datalist>
            </label>
          ) : null}
          <PartsEditor
            store={store}
            index={index}
            message={message}
            vision={vision}
            notify={notify}
          />
        </>
      )}
    </li>
  )
}

function ToolsEditor({ store, conversation }: { store: ChatStore; conversation: Conversation }) {
  const [text, setText, own] = useMirror(conversation.tools, (tools) =>
    tools.length ? JSON.stringify(tools, null, 2) : '[]',
  )
  const [problem, setProblem] = useState('')
  const parse = tryParse(text)
  return (
    <section className="chat-tools" aria-labelledby="chat-tools-title">
      <div className="chat-tools__head">
        <h3 id="chat-tools-title">tools</h3>
        <span className="pg-sec__sub">
          {conversation.tools.length
            ? conversation.tools.map((t) => t.function.name).join(', ')
            : 'none'}
        </span>
        <span className="seg" role="group" aria-label="tool_choice">
          {(['auto', 'none'] as const).map((choice) => (
            <button
              key={choice}
              type="button"
              aria-pressed={conversation.tool_choice === choice}
              title={`tool_choice: ${choice}`}
              onClick={() => store.setToolChoice(choice)}
            >
              {choice}
            </button>
          ))}
        </span>
      </div>
      <CodeEditor
        id="chat-tools-json"
        label="Tools as JSON"
        value={text}
        placeholder='[{"type": "function", "function": {"name": "…", "parameters": {…}}}]'
        error={parse.error}
        invalid={Boolean(parse.error || problem)}
        onChange={(next) => {
          setText(next)
          try {
            store.setToolsJSON(next.trim() ? next : '[]')
            own.current = store.getSnapshot().workspace.conversation.tools
            setProblem('')
          } catch (error) {
            setProblem(messageOf(error))
          }
        }}
      />
      {problem && !parse.error ? (
        <p className="pg-note pg-note--warn" role="status">
          <span aria-hidden="true">!</span>
          <span>{problem}</span>
        </p>
      ) : null}
    </section>
  )
}

function JsonMode({ store, conversation }: { store: ChatStore; conversation: Conversation }) {
  const [text, setText, own] = useMirror(conversation, conversationJSON)
  const [problem, setProblem] = useState('')
  const parse = tryParse(text)
  return (
    <>
      <p className="pg-note">
        <span aria-hidden="true">i</span>
        <span>
          The messages, tools and tool_choice of a Chat Completions body. Paste one to load its
          conversation; other fields are ignored.
        </span>
      </p>
      {problem && !parse.error ? (
        <p className="pg-note pg-note--warn" role="status">
          <span aria-hidden="true">!</span>
          <span>{problem}</span>
        </p>
      ) : null}
      <CodeEditor
        id="chat-conversation-json"
        label="Conversation as JSON"
        value={text}
        error={parse.error}
        invalid={Boolean(parse.error || problem)}
        onChange={(next) => {
          setText(next)
          try {
            store.importConversation(next)
            own.current = store.getSnapshot().workspace.conversation
            setProblem('')
          } catch (error) {
            setProblem(messageOf(error))
          }
        }}
      />
    </>
  )
}

export function ConversationEditor({
  store,
  conversation,
  vision,
  note,
  notify,
}: {
  store: ChatStore
  conversation: Conversation
  vision: VisionGate
  /** The applied template's note, while its conversation is unedited. */
  note?: string
  notify: (text: string) => void
}) {
  const [mode, setMode] = useState<Mode>('form')
  const list = useRef<HTMLOListElement>(null)
  const { messages } = conversation
  const count = messages.length
  const images = messages.reduce(
    (n, m) =>
      n + (Array.isArray(m.content) ? m.content.filter((p) => p.type === 'image_url').length : 0),
    0,
  )

  // A turn added from a column (append reply, answer with a tool result) comes into view.
  const seen = useRef(count)
  useLayoutEffect(() => {
    if (count > seen.current) list.current?.lastElementChild?.scrollIntoView({ block: 'nearest' })
    seen.current = count
  }, [count])
  // Focus the text of a turn added from here.
  const focusNext = useRef<number | null>(null)
  useEffect(() => {
    const at = focusNext.current
    if (at === null) return
    focusNext.current = null
    list.current?.querySelector<HTMLElement>(`[data-loc="msg-${at}"]`)?.focus()
  })
  const add = (message: Message) => {
    focusNext.current = count
    store.addMessage(message)
  }
  const callIds = (index: number) =>
    messages
      .slice(0, index)
      .flatMap((m) => (m.role === 'assistant' ? (m.tool_calls ?? []).map((c) => c.id) : []))

  return (
    <EditorSection
      id="chat-conversation"
      className="chat-conv"
      title="Conversation"
      sub={`${count} message${count === 1 ? '' : 's'} · ${conversation.tools.length} tool${conversation.tools.length === 1 ? '' : 's'}${images ? ` · ${images}/${MAX_IMAGES} images` : ''}`}
      modes={[
        { value: 'form', label: 'form' },
        { value: 'json', label: 'JSON' },
      ]}
      mode={mode}
      onMode={setMode}
    >
      {note ? (
        <p className="pg-note">
          <span aria-hidden="true">i</span>
          <span>{note}</span>
        </p>
      ) : null}
      {mode === 'json' ? (
        <JsonMode store={store} conversation={conversation} />
      ) : (
        <div className="chat-form">
          <label className="chat-field">
            <span>system</span>
            <GrowArea
              className="pg-input"
              placeholder="System message (optional)"
              value={conversation.system}
              onChange={(event) => store.setSystem(event.target.value)}
            />
          </label>
          <ol ref={list} className="chat-msgs">
            {messages.map((message, i) => (
              <MessageCard
                key={i}
                store={store}
                index={i}
                message={message}
                last={i === count - 1}
                callIds={callIds(i)}
                vision={vision}
                notify={notify}
              />
            ))}
          </ol>
          <div className="chat-parts__tools">
            <span className="pg-bar__label">add</span>
            <button
              type="button"
              className="button"
              onClick={() => add({ role: 'user', content: '' })}
            >
              + user
            </button>
            <button
              type="button"
              className="button"
              onClick={() => add({ role: 'assistant', content: '' })}
            >
              + assistant
            </button>
            <button
              type="button"
              className="button"
              onClick={() =>
                add({ role: 'tool', call_id: callIds(count).at(-1) ?? '', content: '' })
              }
            >
              + tool result
            </button>
          </div>
          <ToolsEditor store={store} conversation={conversation} />
        </div>
      )}
    </EditorSection>
  )
}
