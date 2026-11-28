import {
  compactJson,
  dedupe,
  lastEntry,
  lineCol,
  tryParse,
  type ArrayNode,
  type JsonNode,
  type ObjectNode,
} from './json'
import { buildBody, quote, type EditorState, type Section } from './request'
import type { Analysis, Problem, SectionResult } from './validate'
import { imagePayloadError, MAX_IMAGES } from './images'

const STRING_LIMIT = 1048576
const INPUT_LIMIT = 10485760

const expectedParts = {
  user: 'Expected input_text, input_image, or input_json.',
  instructions: 'Expected input_text, input_image, or input_json.',
  developer: 'Expected input_text.',
  assistant: 'Expected output_text or refusal.',
  output: 'Expected input_text or input_image.',
} as const
type PartContext = keyof typeof expectedParts

function present(node: ObjectNode, key: string) {
  const value = lastEntry(node, key)?.v
  return value?.t === 'lit' && value.v === null ? undefined : value
}

// The byte budget uses the server's compact Python JSON, not the raw wire spelling.
function compactData(node: JsonNode): string {
  if (node.t === 'arr') return '[' + node.items.map(compactData).join(',') + ']'
  if (node.t === 'obj')
    return (
      '{' + node.entries.map((e) => JSON.stringify(e.k) + ':' + compactData(e.v)).join(',') + '}'
    )
  if (node.t !== 'num') return compactJson(node)
  if (!/[.eE]/.test(node.raw) && node.raw.length <= 20) {
    const n = BigInt(node.raw)
    if (n >= -9223372036854775808n && n <= 18446744073709551615n) return String(n)
  }
  const n = node.v
  if (Object.is(n, -0)) return '-0.0'
  if (n !== 0 && (Math.abs(n) < 1e-4 || Math.abs(n) >= 1e16)) {
    return n.toExponential().replace(/(?<=[+-])(\d)$/, '0$1')
  }
  return Number.isInteger(n) ? `${n}.0` : String(n)
}

function exceedsLimit(value: string, limit: number): boolean {
  if (value.length <= limit) return false
  let length = 0
  for (let i = 0; i < value.length; i++) {
    if (value.codePointAt(i)! > 0xffff) i++
    if (++length > limit) return true
  }
  return false
}

class Validator {
  readonly problems: Problem[] = []
  constructor(
    readonly sec: Problem['sec'],
    public images = 0,
  ) {}

  error(where: string, node: JsonNode, msg: string) {
    this.problems.push({
      sec: this.sec,
      severity: 'error',
      msg,
      where,
      loc: this.sec === 'model' ? null : { text: this.sec, at: [node.s, node.e] },
    })
  }

  object(node: JsonNode, path: string): node is ObjectNode {
    if (node.t === 'obj') return true
    this.error(path, node, 'Expected an object.')
    return false
  }

  fields(node: JsonNode, path: string, allowed: readonly string[]): node is ObjectNode {
    if (!this.object(node, path)) return false
    const entries = new Map(node.entries.map((entry) => [entry.k, entry]))
    for (const entry of entries.values()) {
      if (!allowed.includes(entry.k)) {
        this.problems.push({
          sec: this.sec,
          severity: 'error',
          msg: 'Unknown parameter.',
          where: `${path}.${entry.k}`,
          loc: this.sec === 'model' ? null : { text: this.sec, at: [entry.ks, entry.ke] },
        })
      }
    }
    return true
  }

  required(node: ObjectNode, key: string, path: string): JsonNode | undefined {
    const entry = lastEntry(node, key)
    if (!entry) this.error(`${path}.${key}`, node, 'Missing required parameter.')
    return entry?.v
  }

  text(node: JsonNode | undefined, path: string, limit = STRING_LIMIT): string | undefined {
    if (!node) return undefined
    if (node.t !== 'str') {
      this.error(path, node, 'Expected a string.')
      return undefined
    }
    if (exceedsLimit(node.v, limit)) {
      this.error(path, node, `String exceeds the maximum of ${limit} Unicode characters.`)
    }
    return node.v
  }

  array(
    node: JsonNode | undefined,
    path: string,
    minimum: number,
    maximum: number,
  ): node is ArrayNode {
    if (!node) return false
    if (node.t !== 'arr') {
      this.error(path, node, 'Expected an array.')
      return false
    }
    if (node.items.length < minimum || node.items.length > maximum) {
      this.error(path, node, `Expected between ${minimum} and ${maximum} items.`)
      return false
    }
    return true
  }

  input(node: JsonNode) {
    if (node.t === 'str') {
      this.text(node, 'input', INPUT_LIMIT)
      return
    }
    if (!this.array(node, 'input', 0, 131072)) return
    const calls = new Map<string, string>()
    node.items.forEach((item, i) => {
      const path = `input[${i}]`
      if (!this.object(item, path)) return
      const typeNode = lastEntry(item, 'type')?.v
      if (
        lastEntry(item, 'role') ||
        !typeNode ||
        (typeNode.t === 'str' && typeNode.v === 'message')
      ) {
        this.message(item, path)
        return
      }
      const type = this.text(typeNode, `${path}.type`)
      if (type === undefined) return
      if (
        [
          'function_call',
          'custom_tool_call',
          'function_call_output',
          'custom_tool_call_output',
        ].includes(type)
      ) {
        this.toolItem(item, path, type, calls)
      } else {
        this.error(
          `${path}.type`,
          typeNode,
          'Expected message, function_call, function_call_output, custom_tool_call, or custom_tool_call_output.',
        )
      }
    })
  }

  oneOf(node: JsonNode | undefined, path: string, allowed: string[], message: string) {
    const value = this.text(node, path)
    if (value !== undefined && !allowed.includes(value)) this.error(path, node!, message)
  }

  message(item: ObjectNode, path: string) {
    const roleNode = this.required(item, 'role', path)
    const role = this.text(roleNode, `${path}.role`)
    if (role === undefined) return
    if (role !== 'user' && role !== 'developer' && role !== 'system' && role !== 'assistant') {
      this.error(`${path}.role`, roleNode!, 'Expected user, developer, system, or assistant.')
      return
    }
    const fields = ['role', 'type', 'content']
    if (role === 'assistant') fields.push('phase')
    this.fields(item, path, fields)
    if (role === 'assistant')
      this.oneOf(
        present(item, 'phase'),
        `${path}.phase`,
        ['commentary', 'final_answer'],
        'Expected commentary or final_answer.',
      )
    this.oneOf(lastEntry(item, 'type')?.v, `${path}.type`, ['message'], 'Expected message.')
    this.content(
      this.required(item, 'content', path),
      `${path}.content`,
      role === 'system' ? 'developer' : role,
    )
  }

  identifier(node: JsonNode | undefined, path: string, limit: number, dots: boolean) {
    const value = this.text(node, path, limit)
    if (
      value !== undefined &&
      (!value || (dots ? /[^A-Za-z0-9_.-]/ : /[^A-Za-z0-9_-]/).test(value))
    ) {
      this.error(
        path,
        node!,
        `Expected 1 to ${limit} characters of A-Z, a-z, 0-9, '_'${dots ? ", '.'" : ''} or '-'.`,
      )
    }
  }

  toolItem(item: ObjectNode, path: string, type: string, calls: Map<string, string>) {
    const output = type.endsWith('_output')
    const custom = type.startsWith('custom_')
    const kind = custom ? 'custom_tool_call' : 'function_call'
    const payload = custom ? 'input' : 'arguments'
    this.fields(item, path, [
      'type',
      'call_id',
      'id',
      'status',
      ...(output ? ['output'] : ['name', 'namespace', payload]),
    ])
    const idNode = this.required(item, 'call_id', path)
    const idPath = `${path}.call_id`
    const id = this.text(idNode, idPath, 64)
    if (id === '') this.error(idPath, idNode!, 'Expected 1 to 64 characters.')
    if (id) {
      const previous = calls.get(id)
      if (output && !previous) this.error(idPath, idNode!, `No earlier ${kind} has this call_id.`)
      else if (output && previous !== kind)
        this.error(idPath, idNode!, `This call_id belongs to a ${previous}, not a ${kind}.`)
      else if (!output && previous)
        this.error(idPath, idNode!, 'Another call in input has this call_id.')
      else if (!output) calls.set(id, kind)
    }
    this.text(present(item, 'id'), `${path}.id`)
    this.oneOf(
      present(item, 'status'),
      `${path}.status`,
      ['in_progress', 'completed', 'incomplete'],
      'Expected in_progress, completed, or incomplete.',
    )
    if (output) this.content(this.required(item, 'output', path), `${path}.output`, 'output')
    else {
      const limit = custom ? 64 : 128
      this.identifier(this.required(item, 'name', path), `${path}.name`, limit, !custom)
      this.text(this.required(item, payload, path), `${path}.${payload}`)
      this.identifier(present(item, 'namespace'), `${path}.namespace`, limit, false)
    }
  }

  breakpoint(part: ObjectNode, path: string) {
    const marker = present(part, 'prompt_cache_breakpoint')
    const key = `${path}.prompt_cache_breakpoint`
    if (marker && this.fields(marker, key, ['mode']))
      this.oneOf(lastEntry(marker, 'mode')?.v, `${key}.mode`, ['explicit'], 'Expected explicit.')
  }

  jsonData(node: JsonNode | undefined, path: string) {
    if (!node) return
    if (node.t === 'arr') {
      if (!node.items.every((item, i) => this.object(item, `${path}[${i}]`))) return
    } else if (node.t !== 'obj') {
      this.error(path, node, 'Expected an object or an array of objects.')
      return
    }
    const data = dedupe(node)
    let count = 0
    const visit = (n: JsonNode, depth: number): boolean => {
      if (++count > 10000) this.error(path, node, 'JSON exceeds 10000 values.')
      else if (n.t !== 'obj' && n.t !== 'arr') return true
      else if (depth > 32) this.error(path, node, 'JSON exceeds 32 container levels.')
      else
        return n.t === 'arr'
          ? n.items.every((v) => visit(v, depth + 1))
          : n.entries.every((e) => visit(e.v, depth + 1))
      return false
    }
    if (visit(data, 1) && new TextEncoder().encode(compactData(data)).length > 262144)
      this.error(path, node, 'JSON exceeds 262144 bytes of compact UTF-8.')
  }

  content(node: JsonNode | undefined, path: string, context: PartContext) {
    if (!node) return
    if (node.t === 'str') {
      this.text(node, path, context === 'instructions' ? STRING_LIMIT : INPUT_LIMIT)
      return
    }
    if (node.t !== 'arr') {
      this.error(path, node, 'Expected a string or an array.')
      return
    }
    if (!this.array(node, path, context === 'instructions' ? 1 : 0, 16384)) return
    const markers =
      context !== 'instructions' && context !== 'assistant' ? ['prompt_cache_breakpoint'] : []
    node.items.forEach((part, i) => {
      const partPath = `${path}[${i}]`
      if (!this.object(part, partPath)) return
      const typeNode = this.required(part, 'type', partPath)
      const type = this.text(typeNode, `${partPath}.type`)
      if (type === undefined) return
      if (type === 'input_image' && context !== 'assistant' && context !== 'developer') {
        if (++this.images > MAX_IMAGES)
          return this.error(
            partPath,
            part,
            `Decisions supports at most ${MAX_IMAGES} images per request.`,
          )
        this.fields(part, partPath, ['type', 'image_url', 'detail', ...markers])
        const url = this.required(part, 'image_url', partPath)
        if (url?.t !== 'str') {
          if (url) this.error(`${partPath}.image_url`, url, 'Expected a string.')
        } else {
          const error = imagePayloadError(url.v)
          if (error) this.error(`${partPath}.image_url`, url, error)
        }
        this.oneOf(
          present(part, 'detail'),
          `${partPath}.detail`,
          ['auto', 'low', 'high', 'original'],
          'Expected auto, low, high, or original.',
        )
        if (markers.length) this.breakpoint(part, partPath)
      } else if (type === 'input_json' && (context === 'user' || context === 'instructions')) {
        this.fields(part, partPath, ['type', 'data'])
        this.jsonData(this.required(part, 'data', partPath), `${partPath}.data`)
      } else if (
        (type === 'input_text' && context !== 'assistant') ||
        (context === 'assistant' && (type === 'output_text' || type === 'refusal'))
      ) {
        const key = type === 'refusal' ? 'refusal' : 'text'
        this.fields(part, partPath, ['type', key, ...markers])
        this.text(this.required(part, key, partPath), `${partPath}.${key}`, INPUT_LIMIT)
        if (markers.length) this.breakpoint(part, partPath)
      } else {
        this.error(`${partPath}.type`, typeNode!, expectedParts[context])
      }
    })
  }

  question(node: JsonNode, path: string) {
    if (!this.object(node, path)) return
    const typeNode = this.required(node, 'type', path)
    const type = this.text(typeNode, `${path}.type`)
    if (type === undefined) return
    if (type !== 'predicate' && type !== 'choice' && type !== 'score') {
      this.error(`${path}.type`, typeNode!, 'Expected predicate, choice, or score.')
      return
    }
    const optionKey = type === 'choice' ? 'choices' : 'levels'
    this.fields(
      node,
      path,
      type === 'predicate'
        ? ['type', 'name', 'instructions']
        : ['type', 'name', 'instructions', optionKey],
    )
    this.text(lastEntry(node, 'name')?.v, `${path}.name`)
    this.content(this.required(node, 'instructions', path), `${path}.instructions`, 'instructions')
    if (type === 'predicate') return
    const options = this.required(node, optionKey, path)
    const optionsPath = `${path}.${optionKey}`
    if (!this.array(options, optionsPath, 2, type === 'choice' ? 255 : 10)) return
    const valueKey = type === 'choice' ? 'value' : 'label'
    options.items.forEach((option, i) => {
      const optionPath = `${optionsPath}[${i}]`
      if (!this.fields(option, optionPath, [valueKey, 'description'])) return
      const value = this.required(option, valueKey, optionPath)
      if (!(type === 'choice' && value?.t === 'lit' && typeof value.v === 'boolean')) {
        this.text(value, `${optionPath}.${valueKey}`)
      }
      this.text(lastEntry(option, 'description')?.v, `${optionPath}.description`)
    })
  }

  checkJson(node: JsonNode, path: string) {
    // The native parser rejects overflow and unpaired surrogates, even in overwritten fields.
    const unpaired = /[\uD800-\uDFFF]/u
    if (node.t === 'arr') {
      node.items.forEach((item, i) => this.checkJson(item, `${path}[${i}]`))
    } else if (node.t === 'obj') {
      const seen = new Set<string>()
      for (const entry of node.entries) {
        const entryPath = `${path}.${entry.k}`
        if (unpaired.test(entry.k)) this.error('', node, 'Invalid JSON body.')
        if (seen.has(entry.k)) {
          this.problems.push({
            sec: this.sec,
            severity: 'warning',
            msg: `Key ${quote(entry.k)} appears twice; only the last one counts`,
            where: entryPath,
            loc: this.sec === 'model' ? null : { text: this.sec, at: [entry.ks, entry.ke] },
          })
        }
        seen.add(entry.k)
        this.checkJson(entry.v, entryPath)
      }
    } else if (
      (node.t === 'num' && !Number.isFinite(node.v)) ||
      (node.t === 'str' && unpaired.test(node.v))
    ) {
      this.error('', node, 'Invalid JSON body.')
    }
  }
}

function analyzeSection(
  sec: Section,
  text: string,
  previousImages = 0,
  vision?: boolean,
): SectionResult {
  const parsed = tryParse(text)
  const path = sec === 'state' ? 'input' : 'questions'
  if (parsed.error) {
    const error = parsed.error
    return {
      problems: [
        {
          sec,
          severity: 'error',
          msg: error.msg,
          where: `${path}, line ${lineCol(text, error.at).line}`,
          loc: { text: sec, at: [error.at, error.at] },
          parse: error,
        },
      ],
      node: null,
      blocker: '',
    }
  }
  const node = parsed.ast
  const validator = new Validator(sec, previousImages)
  if (sec === 'state') validator.input(node)
  else if (validator.array(node, path, 1, 400)) {
    node.items.forEach((question, i) => validator.question(question, `${path}[${i}]`))
  }
  validator.checkJson(node, path)
  const imageCount = validator.images - previousImages
  if (imageCount && !previousImages && vision === false) {
    validator.error(
      path,
      node,
      'This model has vision disabled; start the server with --vision on or --vision dynamic to use images.',
    )
  }
  return { problems: validator.problems, node, blocker: '', imageCount }
}

export function analyzeOpenAI(
  editor: EditorState,
  models: readonly string[] | null,
  vision?: boolean,
): Analysis {
  const state = analyzeSection('state', editor.stateText, 0, vision)
  const questions = analyzeSection('questions', editor.qText, state.imageCount, vision)
  const problems = [...state.problems, ...questions.problems]
  const envelope = editor.requestText ? tryParse(editor.requestText).ast : null
  if (envelope?.t === 'obj') {
    const validator = new Validator('model')
    validator.text(present(envelope, 'safety_identifier'), 'safety_identifier', 128)
    validator.text(present(envelope, 'prompt_cache_key'), 'prompt_cache_key', 64)
    const path = 'prompt_cache_options'
    const options = present(envelope, path)
    if (options && validator.fields(options, path, ['mode', 'ttl'])) {
      validator.oneOf(
        present(options, 'mode'),
        `${path}.mode`,
        ['implicit', 'explicit'],
        'Expected implicit or explicit.',
      )
      validator.oneOf(lastEntry(options, 'ttl')?.v, `${path}.ttl`, ['30m'], 'Expected 30m.')
    }
    problems.push(...validator.problems)
  }
  const modelProblem = (severity: Problem['severity'], msg: string) => {
    problems.push({ sec: 'model', severity, msg, where: 'model', loc: { el: 'model' } })
  }
  if (!editor.model.trim()) {
    modelProblem('error', 'Select a decision adapter by its actual pool name; model is required.')
  } else if (editor.model === 'jev-latest') {
    modelProblem(
      'error',
      'jev-latest is a TypeSafe-only alias; use the decision adapter’s actual pool name.',
    )
  } else if (exceedsLimit(editor.model, STRING_LIMIT)) {
    modelProblem('error', `String exceeds the maximum of ${STRING_LIMIT} Unicode characters.`)
  } else if (models && !models.includes(editor.model)) {
    modelProblem(
      'warning',
      `This server has no model ${quote(editor.model)}, so it would answer 404`,
    )
  }
  const errors = problems.filter((problem) => problem.severity === 'error').length
  return {
    state,
    questions,
    problems,
    errors,
    warnings: problems.length - errors,
    body:
      state.node && questions.node
        ? buildBody(state.node, questions.node, editor.model, 'openai', editor.requestText)
        : null,
  }
}
