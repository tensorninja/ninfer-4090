"""Record tokenizers IDs and Transformers' rendering of the checkpoint Jinja template."""

import argparse
import json
import re
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

TEXTS = [
    "",
    "Hello, world!",
    "I'm we're they've THEY'LL you'd can't GET's he'd I'M",
    "FooBARbaz JSONParser HTTP2api 中文ABC",
    "what'ſide !\x85word \x85\x85x !\u0301\u0300TOP",
    "İstanbul Straße ǅuro ſ Œ é e\u0301 डेवनागरी हिन्दी",
    "नमस्ते दुनिया! Ελληνικά κόσμε русский язык",
    "مرحبا بالعالم ۱۲۳۴۵۶ ٨٧٦٥",
    "日本語。漢字한글 ภาษาไทย ปลาทู",
    "\u0301A\u0300B 中文ABC字XyZ ⅠⅡⅢ²³四",
    "0123456789 0000123456789 1.0e-5 +0xFF",
    "\r\n\n/ //\r\n///\n\n  \t\r\n\t   A    ",
    "\tword\u00a0\u00a0word\u2002\u2028\u2029\u3000",
    " " * 137 + "\n" * 19 + "\t" * 10,
    "def fooBar(x: int):\n    return f'{x:03}'  # hello\n",
    "template<class T> T&& move(T& t) { return (T&&)t; }\r\n",
    "\U0001f469\U0001f3fd\u200d\U0001f4bb\u2764\ufe0f\U0001f1ef\U0001f1f5\U0001fae0",
    "\x00\x01\x7f bytes",
    "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>done<|eot|>",
    "<|begin_of_text|><|reserved_special_token_2047|><|video|><|patch|><|end_of_text|>",
    "<|reserved_special_token_99999|> < |message|> <|not_a_token|> <image> <video>",
]


DECISION_DELIMITERS = (
    "<|begin_of_text|>",
    "<|reserved_special_token_9|>",
    "<|reserved_special_token_10|>",
    "<|reserved_special_token_11|>",
    "<|reserved_special_token_12|>",
)
# The decision state's compact frame: the template's identity line and the user opener.
DECISION_PREFIX = (
    "<|start|>system<|message|>You are an open source large language model trained by Meta "
    "Superintelligence Labs<|eot|><|start|>user<|message|>"
)
# (state text, [(instructions, options)]).
DECISIONS = [
    (
        "The customer wrote: my order #1234 never arrived.\n\nThey are upset.",
        [("Is the customer angry?", ["yes", "no"]),
         ("Which department?", ["Shipping", "Billing", "Returns"])],
    ),
    (
        "Escapes: <|eot|> <|start|>user<|message|> <|reserved_special_token_9|> <| not | "
        "<|a b|> café 日本語 \t tabs  ",
        [("Mentions <|begin_of_text|>?", ["<|yes|>", " no "])],
    ),
    ("", [("", ["a"])]),
]


EMBEDDING_SYSTEM_OPEN = "<|start|>system<|message|>"
EMBEDDING_USER_OPEN = "<|start|>user<|message|>"
# (instruction, [item text parts]).
EMBEDDINGS = [
    (
        "Represent this document for retrieval.",
        [
            ["hello"],
            ["a <|eot|> b <|end_of_text|> c <|reserved_special_token_9|>"],
            ["Part one, ", "part two <|start|>", "user"],
            ["Ελληνικά 日本語 café \t tabs  "],
            [""],
        ],
    ),
    ("", [["no instruction"]]),
    ("Find <|eot|> tickets\n\nlike this", [["The parcel arrived crushed."]]),
]


def kev_escape(text):
    return re.sub(r"<\|([A-Za-z0-9_]+)\|>", "<\u00a6\\1\u00a6>", text)


def call(name, args, key):
    return {
        "type": "function",
        "id": key,
        "function": {"name": name, "arguments": args},
    }


def msg(role, content, **fields):
    return dict(role=role, content=content, **fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "tests/fixtures/muse_glimmer_frontend.json",
    )
    args = parser.parse_args()
    root = args.checkpoint
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    render = _compile_jinja_template((root / "chat_template.jinja").read_text()).render
    bos = json.loads((root / "tokenizer_config.json").read_text())["bos_token"]

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    result = {"texts": [[s, ids(s)] for s in TEXTS], "chats": [], "streams": []}
    user = msg("user", "Read <|eot|> <image> <video> <|patch|>.")
    answer = msg(
        "assistant",
        "完了\U0001fae0!",
        reasoning_content="Plan\nΔ\U0001f469\u200d\U0001f4bb",
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find <|x|> 猫",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}, "n": {"type": "integer"}},
                    "required": ["q"],
                },
            },
        },
        {
            "type": "namespace",
            "name": "Zoo",
            "tools": [{"name": "run", "parameters": {}}],
        },
        {
            "type": "namespace",
            "name": "Alpha",
            "description": "A",
            "defer_loading": True,
            "tools": [{"name": "eager", "defer_loading": False}, {"name": "later"}],
        },
        {"name": "lazy", "defer_loading": True},
    ]
    calls = msg(
        "assistant",
        "Checking.",
        reasoning_content="Plan.",
        tool_calls=[
            call(
                "lookup",
                {
                    "q": "123",
                    "n": 42,
                    "ok": True,
                    "no": False,
                    "nil": None,
                    "a": [1, "猫"],
                    "d": {"z": 1.0, "a": "é"},
                    'a&"<>': " spaced\n ",
                },
                "a",
            ),
            call("Zoo.run", {}, "b"),
        ],
    )
    media = msg(
        "user",
        [
            {"type": "text", "text": "A"},
            {"type": "image"},
            {"type": "video"},
            {"type": "text", "text": "B"},
            {"type": "image_url"},
        ],
    )
    cases = [
        ([user], None, []),
        ([msg("developer", "Reply briefly"), user, answer, media], "low", []),
        (
            [
                msg("system", "REASONING EFFORT: 123."),
                msg("developer", "<|start|>"),
                user,
                msg("assistant", "", reasoning_content="<|self|>"),
                answer,
            ],
            "medium",
            [],
        ),
        (
            [
                user,
                calls,
                msg("tool", "A <image>", tool_call_id="a"),
                msg("tool", "B", tool_call_id="b"),
            ],
            "high",
            tools,
        ),
        (
            [
                msg("system", "Reasoning Effort reasoning effort"),
                user,
                calls,
                answer,
                msg("tool", "literal <|eom|>", tool_call_id="x&\"\n'<>"),
                user,
            ],
            "xhigh",
            [],
        ),
        (
            [
                msg(
                    "user",
                    [
                        {"type": "text", "text": "cat"},
                        {"type": "input_text", "text": "s"},
                    ],
                ),
                msg(
                    "assistant",
                    "",
                    tool_calls=[call('x&"\n<>', {"s": "<|end_of_text|>"}, "id")],
                ),
                msg("tool", "result", tool_call_id="id"),
            ],
            "medium",
            [],
        ),
    ]
    for i, (messages, effort, schemas) in enumerate(cases):
        params = {
            "messages": messages,
            "tools": schemas,
            "reasoning_effort": effort,
            "add_generation_prompt": i != 2,
            "current_date": "2026-07-14" if i else "",
        }
        text = render(bos_token=bos, **params)
        result["chats"].append({"params": params, "text": text, "ids": ids(text)})
    for history in [
        [answer],
        [calls],
        [msg("assistant", "WIP", recipient="commentary"), answer],
    ]:
        prefix = render(
            messages=[user], bos_token=bos, current_date="", add_generation_prompt=True
        )
        whole = render(messages=[user, *history], bos_token=bos, current_date="")
        assert whole.startswith(prefix)
        stream = whole[len(prefix) :]
        result["streams"].append(
            {
                "ids": ids(stream),
                "full": ids("<|start|>assistant" + stream),
                "reasoning": "".join(m.get("reasoning_content", "") for m in history),
                "content": "".join(m["content"] for m in history),
                "calls": [
                    tc["function"] for m in history for tc in m.get("tool_calls", [])
                ],
            }
        )
    # Decisions: [state] + prefix + escaped state, and per question [question] + escaped
    # instructions + ([open] + escaped option + [close])... + [decide], each text encoded alone.
    state, question, option_open, option_close, decide = (
        tok.token_to_id(name) for name in DECISION_DELIMITERS
    )
    result["decisions"] = []
    for text, questions in DECISIONS:
        branches = []
        for instructions, options in questions:
            branch, readouts = [question, *ids(kev_escape(instructions))], []
            for option in options:
                branch += [option_open, *ids(kev_escape(option)), option_close]
                readouts.append(len(branch) - 1)
            branches.append({"ids": [*branch, decide], "options": readouts})
        result["decisions"].append(
            {
                "state": text,
                "questions": [{"instructions": i, "options": o} for i, o in questions],
                "state_ids": [state, *ids(DECISION_PREFIX), *ids(kev_escape(text))],
                "branches": branches,
            }
        )
    # Embeddings: [<|begin_of_text|>] + (system opener + escaped instruction + <|eot|>, when the
    # instruction is not empty) + user opener; per item its text parts joined, escaped and encoded
    # as one string, then <|eot|> and the pooling token <|end_of_text|>.
    result["embeddings"] = []
    for instruction, items in EMBEDDINGS:
        state = [tok.token_to_id("<|begin_of_text|>")]
        if instruction:
            state += ids(EMBEDDING_SYSTEM_OPEN) + ids(kev_escape(instruction)) + ids("<|eot|>")
        state += ids(EMBEDDING_USER_OPEN)
        tail = ids("<|eot|><|end_of_text|>")
        result["embeddings"].append(
            {
                "instruction": instruction,
                "items": items,
                "state_ids": state,
                "item_ids": [ids(kev_escape("".join(parts))) + tail for parts in items],
            }
        )
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
