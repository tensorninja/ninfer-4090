import { useSyncExternalStore } from 'react'
import { chatDraftStorage, type DraftStorage } from '../drafts'
import { finalOf, joinFacts, type ChatEngineView, type ChatRunRef } from '../engine'
import { fileDataUrl, MAX_IMAGES } from '../images'
import { fetchModels, parseChatCatalog, type ChatModel } from '../models'
import { decodeShareHash, shareUrl } from '../share'
import {
  MAX_COLUMNS,
  freshColumn,
  freshWorkspace,
  parseTools,
  parseWorkspace,
  type ChatWorkspace,
  type ColumnSettings,
  type Conversation,
  type Message,
  type Part,
} from './model'
import { buildRequest, parseChatBody, type ChatRequest } from './request'
import { emptyOutput, streamRun, type FetchChat, type RunOutput } from './stream'
import { templateWorkspace, type ChatTemplate } from './templates'

export const readChatHash = (hash: string) =>
  decodeShareHash(
    hash,
    (text) => {
      try {
        return parseWorkspace(JSON.parse(text))
      } catch {
        return null
      }
    },
    'c',
  )
export interface ChatRun extends ChatRunRef {
  output: RunOutput
  request: ChatRequest
  startedAt: number
}
export interface ChatSnapshot {
  engine?: ChatEngineView
  workspace: ChatWorkspace
  runs: ReadonlyMap<string, ChatRun>
  booted: boolean
  persistenceError: string | null
  catalog:
    | { state: 'loading' }
    | { state: 'ready'; cards: ChatModel[] }
    | { state: 'error'; message: string }
}
const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e))

export class ChatStore {
  private state: ChatSnapshot = {
    workspace: freshWorkspace(),
    runs: new Map(),
    booted: false,
    persistenceError: null,
    catalog: { state: 'loading' },
  }
  private listeners = new Set<() => void>()
  private controllers = new Map<string, AbortController>()
  private booting?: Promise<void>
  private saving = false
  private pendingSave?: ChatWorkspace
  constructor(
    private readonly drafts: DraftStorage = chatDraftStorage,
    private readonly send: FetchChat = fetch,
  ) {}
  getSnapshot = () => this.state
  subscribe = (notify: () => void) => {
    this.listeners.add(notify)
    return () => {
      this.listeners.delete(notify)
    }
  }
  private set(patch: Partial<ChatSnapshot>) {
    this.state = { ...this.state, ...patch }
    for (const notify of this.listeners) notify()
  }
  private get ws() {
    return this.state.workspace
  }
  private edit(workspace: ChatWorkspace) {
    this.set({ workspace })
    this.pendingSave = workspace
    void this.saveDraft()
  }
  private async saveDraft() {
    if (this.saving) return
    this.saving = true
    while (this.pendingSave) {
      const next = this.pendingSave
      this.pendingSave = undefined
      try {
        await this.drafts.save(next)
      } catch (e) {
        this.set({ persistenceError: 'Could not save chat draft: ' + messageOf(e) })
      }
    }
    this.saving = false
  }
  boot(hash = globalThis.location?.hash ?? '') {
    return (this.booting ??= this.load(hash))
  }
  private async load(hash: string) {
    const initial = this.ws,
      shared = readChatHash(hash)
    try {
      if (shared) this.edit(shared)
      else {
        const draft = await this.drafts.load()
        if (draft != null && initial === this.ws) this.set({ workspace: parseWorkspace(draft) })
      }
    } catch (e) {
      this.set({ persistenceError: 'Could not open chat draft: ' + messageOf(e) })
    }
    if (shared === null) this.set({ persistenceError: 'Invalid or oversized chat share link.' })
    if (shared !== undefined && globalThis.location?.hash === hash)
      history.replaceState(history.state, '', location.pathname + location.search)
    this.set({ booted: true })
    await this.loadCatalog()
  }
  async loadCatalog() {
    try {
      const cards = parseChatCatalog(await fetchModels('openai'))
      this.set({ catalog: { state: 'ready', cards } })
      const model = cards.find((c) => !c.adapter)?.id
      if (model && this.ws.columns.some((c) => !c.model))
        this.edit({
          ...this.ws,
          columns: this.ws.columns.map((c) => (c.model ? c : { ...c, model })),
        })
    } catch (e) {
      this.set({ catalog: { state: 'error', message: messageOf(e) } })
    }
  }
  private replace(workspace: ChatWorkspace) {
    this.stopAll()
    this.controllers.clear()
    this.set({ runs: new Map() })
    this.edit(workspace)
  }
  /** A share link opened while the playground is already showing. */
  onHashChange = () => {
    const shared = readChatHash(location.hash)
    if (shared === undefined) return
    history.replaceState(history.state, '', location.pathname + location.search)
    if (shared) this.replace(shared)
    else this.set({ persistenceError: 'Invalid or oversized chat share link.' })
  }
  exportJSON() {
    return JSON.stringify(this.ws, null, 2)
  }
  importJSON(text: string) {
    this.replace(parseWorkspace(JSON.parse(text)))
  }
  shareLink(base = location.origin + '/playground/chat') {
    return shareUrl(base, JSON.stringify(this.ws), 'c')
  }
  applyTemplate(t: ChatTemplate) {
    this.replace(
      templateWorkspace(
        t,
        this.state.catalog.state === 'ready' ? this.state.catalog.cards : [],
        this.ws.columns[0]?.model,
      ),
    )
  }
  setConversation(conversation: Conversation) {
    this.edit({ ...this.ws, conversation })
  }
  importConversation(text: string) {
    this.setConversation(parseChatBody(text))
  }
  private conversation(patch: Partial<Conversation>) {
    this.setConversation({ ...this.ws.conversation, ...patch })
  }
  setSystem(system: string) {
    this.conversation({ system })
  }
  setToolsJSON(text: string) {
    this.conversation({ tools: parseTools(JSON.parse(text)) })
  }
  setToolChoice(tool_choice: Conversation['tool_choice']) {
    this.conversation({ tool_choice })
  }
  addMessage(message: Message = { role: 'user', content: '' }) {
    this.conversation({ messages: [...this.ws.conversation.messages, message] })
  }
  editMessage(index: number, message: Message) {
    this.conversation({
      messages: this.ws.conversation.messages.map((m, i) => (i === index ? message : m)),
    })
  }
  removeMessage(index: number) {
    this.conversation({ messages: this.ws.conversation.messages.filter((_, i) => i !== index) })
  }
  moveMessage(from: number, to: number) {
    const messages = this.ws.conversation.messages.slice()
    if (!messages[from] || !messages[to]) return
    messages.splice(to, 0, messages.splice(from, 1)[0]!)
    this.conversation({ messages })
  }
  changeRole(index: number, role: Message['role']) {
    const m = this.ws.conversation.messages[index]
    if (!m || m.role === role) return
    const content = m.content ?? ''
    if (role === 'assistant' && Array.isArray(content) && content.some((p) => p.type !== 'text'))
      throw new Error('Remove media before switching to assistant.')
    this.editMessage(
      index,
      role === 'assistant'
        ? {
            role,
            content:
              typeof content === 'string'
                ? content
                : content.map((p) => (p.type === 'text' ? p.text : '')).join(''),
          }
        : role === 'tool'
          ? { role, content, call_id: '' }
          : { role, content },
    )
  }
  setParts(index: number, content: Part[]) {
    const m = this.ws.conversation.messages[index]
    if (m && m.role !== 'assistant') this.editMessage(index, { ...m, content })
  }
  async addImageFiles(index: number, files: readonly File[], position?: number) {
    const m = this.ws.conversation.messages[index]
    if (!m || m.role === 'assistant')
      throw new Error('Select a user or tool message for the images.')
    const images = await Promise.all(files.map(fileDataUrl))
    if (this.ws.conversation.messages[index] !== m)
      throw new Error('The message changed before its images were ready.')
    const count = this.ws.conversation.messages.reduce(
      (n, m) =>
        n + (Array.isArray(m.content) ? m.content.filter((p) => p.type === 'image_url').length : 0),
      0,
    )
    if (count + images.length > MAX_IMAGES) throw new Error(`Use at most ${MAX_IMAGES} images.`)
    const parts: Part[] =
      typeof m.content === 'string'
        ? m.content
          ? [{ type: 'text', text: m.content }]
          : []
        : m.content.slice()
    parts.splice(
      position ?? parts.length,
      0,
      ...images.map((url) => ({ type: 'image_url' as const, image_url: { url } })),
    )
    this.setParts(index, parts)
  }
  updateColumn(id: string, patch: Partial<Omit<ColumnSettings, 'id'>>) {
    this.edit({
      ...this.ws,
      columns: this.ws.columns.map((c) => (c.id === id ? { ...c, ...patch } : c)),
    })
  }
  addColumn(preset: Partial<ColumnSettings> = { model: this.ws.columns[0]!.model }) {
    if (this.ws.columns.length >= MAX_COLUMNS) throw new Error('Use at most four columns.')
    const col = freshColumn(structuredClone(preset))
    this.edit({ ...this.ws, columns: [...this.ws.columns, col] })
    return col.id
  }
  private column(id: string) {
    const col = this.ws.columns.find((c) => c.id === id)
    if (!col) throw new Error('Column no longer exists.')
    return col
  }
  duplicateColumn(id: string) {
    return this.addColumn(this.column(id))
  }
  removeColumn(id: string) {
    if (this.ws.columns.length === 1) throw new Error('Keep at least one column.')
    this.stop(id)
    this.controllers.delete(id)
    const runs = new Map(this.state.runs)
    runs.delete(id)
    this.set({ runs })
    this.edit({ ...this.ws, columns: this.ws.columns.filter((c) => c.id !== id) })
  }
  private setRun(id: string, run: ChatRun) {
    this.set({ runs: new Map(this.state.runs).set(id, run) })
  }
  private get feed() {
    return this.state.engine
  }
  setEngine(feed: ChatEngineView) {
    if (this.feed === feed) return
    const runs = new Map(this.state.runs)
    for (const [id, run] of this.state.runs) {
      const pinned = !run.pinned && run.id && finalOf(feed, run.id)
      if (pinned) runs.set(id, { ...run, pinned })
    }
    this.set({ engine: feed, runs })
  }
  facts(id: string, now = performance.now()) {
    const run = this.state.runs.get(id)
    return run && this.feed ? joinFacts(run, this.feed, now) : undefined
  }
  pinSeed(id: string) {
    if (this.column(id).protocol !== 'chat') throw new Error('Responses cannot set a seed.')
    const facts = this.facts(id)
    const r =
      facts?.kind === 'done' ? facts.record : facts && 'start' in facts ? facts.start : undefined
    const seed = r?.request.sampling?.seed
    if (seed === undefined) throw new Error('No resolved seed in the request record.')
    this.updateColumn(id, { seed })
  }
  async run(id: string) {
    if (this.controllers.has(id)) return
    if (this.feed?.source === 'file') throw new Error('Resume live mode before running a column.')
    const request = buildRequest(this.ws.conversation, this.column(id))
    const controller = new AbortController()
    this.controllers.set(id, controller)
    const startedAt = performance.now()
    const update = (output: RunOutput) => {
      if (this.controllers.get(id) !== controller) return
      this.setRun(id, {
        request,
        output,
        startedAt,
        id: output.requestId,
        finished: output.status !== 'running',
        doneAt: output.status === 'running' ? 0 : performance.now(),
        ok: output.httpStatus !== undefined && output.httpStatus >= 200 && output.httpStatus < 300,
        net: output.status === 'failed' && output.httpStatus === undefined,
        pinned:
          this.state.runs.get(id)?.pinned ??
          (output.requestId && this.feed ? finalOf(this.feed, output.requestId) : undefined),
      })
    }
    this.setRun(id, {
      request,
      output: emptyOutput(),
      startedAt,
      id: '',
      finished: false,
      doneAt: 0,
      ok: false,
      net: false,
    })
    try {
      await streamRun(request, controller.signal, update, this.send)
    } finally {
      if (this.controllers.get(id) === controller) this.controllers.delete(id)
    }
  }
  runAll() {
    return Promise.all(this.ws.columns.map((c) => this.run(c.id)))
  }
  runFrom(index: number, id?: string) {
    if (!this.ws.conversation.messages[index]) throw new Error('Select a message to run from.')
    this.conversation({ messages: this.ws.conversation.messages.slice(0, index + 1) })
    return id ? this.run(id) : this.runAll()
  }
  stop(id: string) {
    this.controllers.get(id)?.abort()
  }
  stopAll() {
    for (const controller of this.controllers.values()) controller.abort()
  }
  private reply(id: string): Extract<Message, { role: 'assistant' }> {
    const o = this.state.runs.get(id)?.output
    if (!o || o.status === 'running' || (!o.content && !o.reasoning && !o.toolCalls.length))
      throw new Error('No finished reply to append.')
    return {
      role: 'assistant',
      content: o.content || (o.toolCalls.length ? null : ''),
      ...(o.reasoning ? { reasoning: o.reasoning } : {}),
      ...(o.toolCalls.length ? { tool_calls: o.toolCalls } : {}),
    }
  }
  appendReply(id: string) {
    this.addMessage(this.reply(id))
  }
  answerTool(id: string, callId: string) {
    const reply = this.reply(id)
    if (!reply.tool_calls?.some((c) => c.id === callId))
      throw new Error('Select a tool call in the reply.')
    this.conversation({
      messages: [
        ...this.ws.conversation.messages,
        reply,
        { role: 'tool', call_id: callId, content: '' },
      ],
    })
  }
}
export function useChat(store: ChatStore) {
  return useSyncExternalStore(store.subscribe, store.getSnapshot)
}
