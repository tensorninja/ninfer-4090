import images from '../preset-images.json'
import type { ChatModel } from '../models'
import {
  conversationWith,
  freshColumn,
  type ChatWorkspace,
  type ColumnSettings,
  type Conversation,
  type Tool,
} from './model'
import { summaryDocument } from './summary-document'

export interface ChatTemplate {
  name: string
  label: string
  note: string
  conversation: Conversation
  columns?: Partial<ColumnSettings>[]
  requirements: ('vision' | 'tools' | 'generative adapter')[]
}
function template(
  name: string,
  label: string,
  note: string,
  content: string | Conversation,
  extra: Partial<Pick<ChatTemplate, 'columns' | 'requirements'>> = {},
): ChatTemplate {
  return {
    name,
    label,
    note,
    conversation: typeof content === 'string' ? conversationWith(content) : content,
    requirements: [],
    ...extra,
  }
}
const tools: Tool[] = [
  {
    type: 'function',
    function: {
      name: 'weather',
      description: 'Look up the current air temperature in Celsius for a city.',
      parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    },
  },
  {
    type: 'function',
    function: {
      name: 'convert_temperature',
      description: 'Convert Celsius to Fahrenheit.',
      parameters: {
        type: 'object',
        properties: { celsius: { type: 'number' } },
        required: ['celsius'],
      },
    },
  },
]
const weather: Conversation = {
  ...conversationWith(
    'What is the temperature in Tromsø right now? Use the weather tool and then convert the reading to Fahrenheit with the conversion tool.',
  ),
  tools,
}
const callId = 'call_tromso_1'
const creative =
  'Write the first four sentences of a mystery set in a clock repair shop. The first clue should be a sound, not an object.'
function imagePrompt(image: string, prompt: string): Conversation {
  return {
    ...conversationWith(''),
    messages: [
      {
        role: 'user',
        content: [
          { type: 'image_url', image_url: { url: image } },
          { type: 'text', text: prompt },
        ],
      },
    ],
  }
}
export const TEMPLATES: ChatTemplate[] = [
  template('blank', 'Blank', 'Start with an empty user turn.', ''),
  template(
    'effort',
    'Thinking off vs. high effort',
    'Compare the same deduction with thinking disabled and at high effort.',
    'Four visitors arrived in a single line. Ivo was immediately before Sal. Ren was neither first nor last. Bea arrived before Ren, and Ren arrived before Sal. List them in order and show why no other order works.',
    { columns: [{ effort: 'none' }, { effort: 'xhigh' }] },
  ),
  template(
    'math',
    'Math with LaTeX',
    'Check a derivation and its display equations.',
    String.raw`Derive a closed form for $\sum_{k=1}^{n} k(k+1)$ by telescoping. Write the identity and the final formula as display equations using $$ delimiters. Check the result for $n=3$.`,
  ),
  template(
    'write-code',
    'Write code with tests',
    'Generate a small function and executable edge cases.',
    'Write a Python function gaps(intervals, end) that returns uncovered half-open ranges within [0, end). Inputs may overlap or arrive unsorted. Do not mutate the caller’s list. Include tests for touching ranges, clipping, and empty input.',
  ),
  template(
    'fix-bug',
    'Fix a bug',
    'Use the failing example to find the faulty assumption.',
    "This JavaScript function should group consecutive equal values:\n```js\nfunction runs(xs) {\n  const out = [];\n  for (const x of xs) {\n    if (out.at(-1)?.[0] === x) out.at(-1)[1]++;\n    else out.push([x, 1]);\n  }\n  return out;\n}\n```\nruns([undefined, undefined, 0]) throws TypeError: Cannot read properties of undefined (reading '1'). Expected [[undefined, 2], [0, 1]]. Explain the failure, fix it, and add a regression test.",
  ),
  template(
    'weather',
    'Tool call',
    'Inspect the tool name and streamed arguments before supplying a result.',
    weather,
    { requirements: ['tools'] },
  ),
  template(
    'tool-result',
    'Follow-up with a tool result',
    'Continue after the weather lookup. The next call should use the measured value.',
    {
      ...weather,
      messages: [
        ...weather.messages,
        {
          role: 'assistant',
          content: null,
          tool_calls: [
            {
              id: callId,
              type: 'function',
              function: { name: 'weather', arguments: '{"city":"Tromsø"}' },
            },
          ],
        },
        { role: 'tool', call_id: callId, content: '{"temperature_c":-4.5,"observed_at":"08:30"}' },
      ],
    },
    { requirements: ['tools'] },
  ),
  template(
    'extract',
    'JSON extraction from an email',
    'Distinguish confirmed quantities from a possible later order.',
    'Return JSON with keys order_id, confirmed_items, delivery_date and contact. Do not include tentative items.\n\nFrom: Asha <asha@example.org>\nSubject: Revised PO-817\n\nPlease send 12 blue binders and 3 label rolls on 2027-01-15. We might want another 6 rolls in February; please hold off on those. Use this email address for delivery questions. Thanks, Asha',
  ),
  template(
    'history',
    'Multi-turn history',
    'Resolve a reference using a correction in the previous turn.',
    {
      ...conversationWith(''),
      messages: [
        {
          role: 'user',
          content:
            'We have rooms Cedar (12 seats) and Ash (8 seats). Put the reading group of 9 in Cedar.',
        },
        { role: 'assistant', content: 'Cedar is reserved for the reading group.' },
        { role: 'user', content: 'Correction: two members will join online instead.' },
        { role: 'assistant', content: 'That leaves seven people attending in person.' },
        {
          role: 'user',
          content: 'Move them to the smallest room that fits. Which room is now free?',
        },
      ],
    },
  ),
  template(
    'translate',
    'Translation',
    'Keep a time, an instruction and the tone intact.',
    'Translate this station notice into Japanese, for a sign beside a ticket machine. Then give a literal English back-translation: “After 18:40, please use the machine by the east door. Your ticket is still valid on the replacement bus.”',
  ),
  template(
    'summary',
    'Long-document summary',
    'Separate the requested vote from proposals still being priced.',
    `Write a 150-word briefing for a trustee. Include the two decisions, their separate costs, what the counts cannot establish, and one unresolved access issue.\n\n${summaryDocument}`,
  ),
  template(
    'temperatures',
    'Temperature sweep',
    'Compare three temperatures at seed 317.',
    creative,
    { columns: [0.3, 0.8, 1.2].map((temperature) => ({ temperature, seed: 317 })) },
  ),
  template(
    'seeds',
    'Seed sweep',
    'Decode is not batch-width invariant: a column run concurrently may differ from the same seed run alone.',
    creative,
    { columns: [17, 41, 97].map((seed) => ({ seed, temperature: 1 })) },
  ),
  template(
    'confidence',
    'Confident vs. uncertain tokens',
    'Compare the top five alternatives for a fact and a creative choice.',
    'Answer each question in a single word, on separate lines. What is the capital of France? What would be a good name for a small boat painted the colour of tea?',
    { columns: [{ logprobs: { on: true, top: 5 } }] },
  ),
  template(
    'describe',
    'Describe an image',
    'Ground each observation in visible evidence.',
    imagePrompt(
      images.productDamage,
      'Describe the condition of the product. Distinguish damage you can see from damage you would need another view to confirm.',
    ),
    { requirements: ['vision'] },
  ),
  template(
    'sign',
    'Read a sign',
    'Check that the reading rests on what the sign shows.',
    imagePrompt(
      images.trainSign,
      'What does this sign tell a passenger? Quote any text on it exactly, or say that it has none, and name the visual details your reading rests on.',
    ),
    { requirements: ['vision'] },
  ),
  template(
    'adapter',
    'Base model vs. adapter',
    'Use the base model and the first generative adapter in this server’s catalog.',
    'Explain how a siphon works to a curious twelve-year-old using a kitchen sink as your example.',
    { columns: [{}, {}], requirements: ['generative adapter'] },
  ),
]
export function templateWorkspace(
  t: ChatTemplate,
  catalog: readonly ChatModel[],
  model = '',
): ChatWorkspace {
  const base = catalog.find((c) => !c.adapter)?.id ?? model,
    compare = t.requirements.includes('generative adapter')
  // Keep the current model only while this server serves it: a draft saved against another
  // server would otherwise carry its model into every template column.
  if (catalog.length && !catalog.some((c) => c.id === model)) model = ''
  return {
    version: 1,
    conversation: structuredClone(t.conversation),
    columns: (t.columns ?? [{}]).map((preset, i) =>
      freshColumn({
        ...structuredClone(preset),
        model: compare
          ? i === 0
            ? base
            : (catalog.find((c) => c.adapter)?.id ?? '')
          : model || base,
      }),
    ),
  }
}
