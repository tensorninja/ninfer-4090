// A failed run, explained.
//
// System One answers errors in FastAPI's shape, `{"detail": ...}`: a list of pydantic errors for
// a 422 the schema raised, a string for everything else. The list is folded into one line per
// location, as laya's playground does (examples/server.py: detailLines; Apache-2.0), with one
// addition for kev's schema: a question is a union of Noul, Choice and Score that pydantic tries
// in turn, so a bad question fails once per branch with the branch named in `loc`:
//
//   ["body", "questions", "q", "Noul", "type"]                               Input should be 'noul'
//   ["body", "questions", "q", "function-after[_check(), Choice]", "criteria"]  Field required
//
// Only the branch the question's own `type` selects is kept, without its tag. A question whose
// type is missing or unknown folds into one line saying which types exist.

import { lastEntry, type JsonNode } from './json'
import { ADAPTERS, CHAT, EMBEDDINGS } from './models'
import { isQuestionType, orList, QUESTION_TYPES, type Protocol, type QuestionType } from './request'

export interface DetailLine {
  /** The location without its leading "body", as strings. */
  loc: string[]
  msg: string
  code?: string
  type?: string
}

/** The fields of a completed run that explain its failure. */
export interface Failure {
  status?: number
  text: string
  data: unknown
  /** A 2xx whose body is not a response for the sent protocol. */
  odd: boolean
  /** Set when there was no response at all. */
  net?: string
  retryAfter?: string
}

export interface ErrorView {
  title: string
  help: string
  lines: DetailLine[]
}

const VALID = 'Input should be a valid '
/** A union branch tag: the model's name, or a validator wrapper around it. */
const BRANCH = /^(?:function-[a-z]+\[.*,\s*)?(Noul|Choice|Score)\]?$/

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

const describe = (value: unknown) =>
  value == null || value === '' ? '' : typeof value === 'string' ? value : JSON.stringify(value)

/** The sent question under `key`, as the server read it: its last occurrence. */
function sentQuestion(questions: JsonNode | null, key: string) {
  const entry = lastEntry(questions, key)
  if (!entry) return null
  if (entry.v.t !== 'obj') return { isObj: false, type: null }
  const type = lastEntry(entry.v, 'type')?.v
  return { isObj: true, type: type?.t === 'str' && isQuestionType(type.v) ? type.v : null }
}

export function detailLines(detail: unknown, questions: JsonNode | null): DetailLine[] {
  if (!Array.isArray(detail)) return detail == null ? [] : [{ loc: [], msg: describe(detail) }]
  const errors: DetailLine[] = []
  for (const item of detail) {
    const d = isRecord(item) ? item : {}
    let loc = Array.isArray(d.loc)
      ? d.loc.filter((part, j) => !(j === 0 && part === 'body')).map(String)
      : []
    let msg = typeof d.msg === 'string' ? d.msg.replace(/^Value error, /, '') : JSON.stringify(item)
    const tag = loc[0] === 'questions' && loc.length >= 3 ? BRANCH.exec(loc[2]!) : null
    if (tag) {
      const branch = tag[1]!.toLowerCase() as QuestionType
      const sent = sentQuestion(questions, loc[1]!)
      if (sent?.isObj && sent.type) {
        if (branch !== sent.type) continue
        loc = [loc[0]!, loc[1]!, ...loc.slice(3)]
      } else if (sent?.isObj) {
        loc = ['questions', loc[1]!, 'type']
        msg = `Input should be ${orList(QUESTION_TYPES.map((t) => `'${t}'`))}`
      } else {
        loc = [loc[0]!, loc[1]!, ...loc.slice(3)]
      }
    }
    errors.push({ loc, msg })
  }

  const groups = new Map<string, { loc: string[]; msgs: string[] }>()
  for (const error of errors) {
    const id = JSON.stringify(error.loc)
    const group = groups.get(id) ?? { loc: error.loc, msgs: [] }
    if (!group.msgs.includes(error.msg)) group.msgs.push(error.msg)
    groups.set(id, group)
  }
  return Array.from(groups.values(), ({ loc, msgs }) => {
    const kinds = msgs.filter((m) => m.startsWith(VALID)).map((m) => m.slice(VALID.length))
    return {
      loc,
      msg:
        msgs.length > 1 && kinds.length === msgs.length ? VALID + orList(kinds) : msgs.join('; '),
    }
  })
}

const retryHint = (after: string | undefined) => {
  const secs = after !== undefined ? Number(after) : NaN
  return Number.isFinite(secs) && secs > 0 ? ` The server suggests retrying after ${secs} s.` : ''
}

/** Title, help and one line per problem for a run that did not answer. */
export function describeFailure(
  run: Failure,
  questions: JsonNode | null,
  endpoint: string,
  protocol: Protocol = 'typesafe',
): ErrorView {
  if (run.net !== undefined) {
    return {
      title: 'The server did not answer',
      help: `Could not reach ${endpoint} (${run.net}). Check that ninfer-serve is still running, then run the request again.`,
      lines: [],
    }
  }
  const status = run.status ?? 0
  const detail =
    !run.odd && isRecord(run.data) && 'detail' in run.data ? run.data.detail : undefined
  const error =
    !run.odd && protocol === 'openai' && isRecord(run.data) && isRecord(run.data.error)
      ? run.data.error
      : null
  let lines: DetailLine[] =
    error && typeof error.message === 'string'
      ? [
          {
            loc:
              typeof error.param === 'string' && error.param
                ? error.param.replace(/\[(\d+)\]/g, '.$1').split('.')
                : [],
            msg: error.message,
            ...(typeof error.code === 'string' ? { code: error.code } : {}),
            ...(typeof error.type === 'string' ? { type: error.type } : {}),
          },
        ]
      : run.odd
        ? []
        : detailLines(detail ?? null, questions)
  const unknownModel =
    status === 404 &&
    (protocol === 'openai'
      ? error?.code === 'model_not_found' || error?.param === 'model'
      : typeof detail === 'string' && detail.startsWith('model '))
  if (unknownModel && protocol === 'typesafe') lines = [{ loc: ['model'], msg: String(detail) }]
  if (!lines.length) lines = [{ loc: [], msg: run.text.slice(0, 600) || 'No details.' }]

  if (endpoint.startsWith(ADAPTERS) && ![401, 429, 503].includes(status)) {
    const known: Record<number, [string, string]> = {
      404: [
        'Unknown adapter',
        'The server serves no adapter under this id, and it cannot reload the base model. Refresh the model list.',
      ],
      409: [
        'The new file does not fit',
        'It changes the adapter kind or embedding width, exceeds the startup bank rank, or needs sites outside the startup union. The server kept the current weights. Restart the server to load this file.',
      ],
      422: [
        'The adapter file is invalid',
        'The server could not read or validate the file and kept the current weights. Restore a valid file, because the server checks it again before it next stages this adapter.',
      ],
    }
    const [title, help] = run.odd
      ? ['Unexpected reload response', 'The server answered without a fingerprint.']
      : (known[status] ?? ['Reload failed', 'The server log has the details.'])
    return { title: `${title} (HTTP ${status})`, help, lines }
  }

  if (endpoint === EMBEDDINGS && ![401, 429, 503].includes(status)) {
    const hints: Record<string, string> = {
      model_not_found: 'Pick an embedding adapter from /v1/models.',
      vision_disabled:
        'Remove the images or start the server with --vision on or --vision dynamic.',
      context_length_exceeded:
        'Shorten the item or its instruction. The server does not truncate items.',
      invalid_media: 'Use an inline image or a reachable HTTPS image URL.',
      media_budget_exceeded: 'Use smaller images or send fewer images per request.',
      unknown_parameter: 'Remove the unrecognized field in JSON mode.',
      invalid_value: 'Check the indicated value against the selected model’s limits.',
      invalid_type: 'Check the indicated field. Input items must be strings or content objects.',
    }
    return {
      title: `${run.odd ? 'Unexpected embeddings response' : 'Embedding request failed'} (HTTP ${status})`,
      help:
        hints[String(error?.code)] ??
        (status === 413
          ? 'Reduce the request size and try again.'
          : 'Check the response details before retrying.'),
      lines,
    }
  }

  if ((endpoint === CHAT || endpoint === '/v1/responses') && ![401, 429, 503].includes(status))
    return {
      title: `Generation request failed (HTTP ${status})`,
      help: unknownModel
        ? 'Select a generation model listed by GET /v1/models.'
        : 'Check the response details before retrying.',
      lines,
    }

  if (run.odd) {
    return {
      title: `Unexpected response (HTTP ${status})`,
      help: `The server answered, but not with ${protocol === 'openai' ? "OpenAI Decisions' answers array" : "System One's answers object"}. The JSON view shows the whole body.`,
      lines,
    }
  }
  if (status === 422 && Array.isArray(detail)) {
    return {
      title: 'The server rejected the request (HTTP 422)',
      help: 'Fix the parts above and run again; locations are clickable.',
      lines,
    }
  }
  if (status === 422) {
    return {
      title: 'The decision does not fit (HTTP 422)',
      help: "The state and each question's branch must fit the lane's context. Shorten the state or the longest question, then run again.",
      lines,
    }
  }
  if (unknownModel) {
    return {
      title: 'Unknown model (HTTP 404)',
      help:
        protocol === 'openai'
          ? 'Pick a decision adapter from GET /v1/models. jev-latest is TypeSafe-only; there is no gpt-6-luna alias.'
          : 'Pick one of the models this server lists; they come from GET /typesafe/v1/models.',
      lines,
    }
  }
  if (status === 400 && protocol === 'openai') {
    if (error?.code === 'vision_disabled') {
      return {
        title: 'Vision is disabled (HTTP 400)',
        help: 'Start the server with --vision on or --vision dynamic to use images, or remove the image parts. GET /v1/models advertises modalities.vision for each decision model.',
        lines,
      }
    }
    if (error?.code === 'context_length_exceeded') {
      return {
        title: 'The decision does not fit (HTTP 400)',
        help: "OpenAI Decisions rejects overflow instead of truncating input. Shorten the input or the longest question so the state and each question's branch fit the token budgets and lane context.",
        lines,
      }
    }
    if (error?.code === 'unsupported_modality') {
      return {
        title: 'Unsupported input modality (HTTP 400)',
        help: 'Use an inline base64 image or an HTTP(S) image URL with a vision-enabled model. File IDs and video are not supported.',
        lines,
      }
    }
    return {
      title: 'The server rejected the request (HTTP 400)',
      help: 'Fix the input or question parameter above and run again. The JSON view shows the full OpenAI error.',
      lines,
    }
  }
  if (status === 400) {
    return {
      title: 'The server could not read the body (HTTP 400)',
      help: 'It takes UTF-8 JSON without lone surrogate escapes, integers of at most 4,300 digits, and nesting at most 1,000 deep.',
      lines,
    }
  }
  if (status === 413) {
    return {
      title: 'The request is too large (HTTP 413)',
      help: `The body is over the server's --max-request-mib limit. Shorten the ${protocol === 'openai' ? 'input' : 'state'} or split the questions.`,
      lines,
    }
  }
  if (status === 429) {
    return {
      title: 'The server is busy (HTTP 429)',
      help: `Its request queue is full. Wait a moment, then run again.${retryHint(run.retryAfter)}`,
      lines,
    }
  }
  if (status === 503) {
    return {
      title: 'The server is unavailable (HTTP 503)',
      help: `The request waited too long for a lane, or the engine is not ready. Wait a moment, then run again.${retryHint(run.retryAfter)}`,
      lines,
    }
  }
  if (status === 401) {
    return {
      title: 'Authentication required (HTTP 401)',
      help: 'This server was started with --api-key, which the playground cannot send. Use the curl or Python code with your key, or run a server without --api-key.',
      lines,
    }
  }
  return {
    title:
      status >= 500
        ? `The decision failed on the server (HTTP ${status})`
        : `Request failed (HTTP ${status})`,
    help: 'Nothing was answered. The server log has the details.',
    lines,
  }
}
