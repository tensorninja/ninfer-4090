import { parseJson, formatJson } from '../json'
import { curlPost, toPy } from '../snippets'
import type { ChatRequest } from './request'

export function chatSnippets(origin: string, request: ChatRequest) {
  const url = origin + request.endpoint,
    node = parseJson(request.text),
    text = formatJson(node)
  const method = request.protocol === 'chat' ? 'chat.completions' : 'responses'
  const extensions =
    request.protocol === 'chat'
      ? ['preserve_thinking', 'top_k', 'min_p', 'return_token_ids']
      : ['preserve_thinking']
  const python = `from openai import OpenAI\n\nclient = OpenAI(base_url=${JSON.stringify(origin + '/v1')}, api_key="local")\nbody = ${toPy(node)}\nextra = {k: body.pop(k) for k in ${JSON.stringify(extensions)} if k in body}\nfor event in client.${method}.create(**body, extra_body=extra):\n    print(event.model_dump_json())`
  return {
    curl: curlPost(url, text).replace('curl -s ', 'curl -sN '),
    python,
    js: `const response = await fetch(${JSON.stringify(url)}, {\n  method: 'POST',\n  headers: { 'Content-Type': 'application/json' },\n  body: ${JSON.stringify(request.text)},\n});\nif (!response.ok) throw new Error(await response.text());\nconst reader = response.body.pipeThrough(new TextDecoderStream()).getReader();\nfor (;;) {\n  const { value, done } = await reader.read();\n  if (done) break;\n  console.log(value);\n}`,
  }
}
