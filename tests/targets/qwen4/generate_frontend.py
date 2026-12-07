"""Usage: python generate_frontend.py CHECKPOINT. Requires the reference transformers + tiktoken."""

import codecs
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from tokenizers import AddedToken

root = Path(sys.argv[1])
# Load as a package for tokenization_qwen4's relative imports, without AutoTokenizer.
pkg = ModuleType("q4ref")
pkg.__path__ = [str(root)]
sys.modules[pkg.__name__] = pkg
ref = importlib.import_module("q4ref.encoding_qwen4")
config = json.loads((root / "tokenizer_config.json").read_text())
tok = importlib.import_module("q4ref.tokenization_qwen4").Qwen4Tokenizer(
    vocab_file=str(root / "tiktoken.model"), eos_token=config["eos_token"],
    pad_token=config["pad_token"], additional_special_tokens=config["additional_special_tokens"],
    added_tokens_decoder={int(k): AddedToken(**v) for k, v in config["added_tokens_decoder"].items()},
)
enc = ref.Qwen4ChatEncoder(tok)

# qwen4_detector imports two SGLang data containers and initializes four base-class fields.
# Supply just that ABI when generating on a CPU-only host. All parsing is the shipped detector.
class Base:
    def __init__(self):
        self._buffer = ""
        self.current_tool_id = -1
        self.prev_tool_call_arr = []
        self.streamed_args_for_tool = []


@dataclass
class Result:
    normal_text: str = ""
    calls: list = field(default_factory=list)


base = ModuleType("sglang.srt.function_call.base_format_detector")
base.BaseFormatDetector = Base
core = ModuleType("sglang.srt.function_call.core_types")
core.StreamingParseResult = Result
core.ToolCallItem = SimpleNamespace
sys.modules[base.__name__] = base
sys.modules[core.__name__] = core
Detector = importlib.import_module("q4ref.qwen4_detector").Qwen4Detector

fixture = {"encoder": [], "parser": []}


def encode(name, messages, tools=None, effort="high", generation=True, preserve=True):
    opts = dict(reasoning_effort=effort, add_generation_prompt=generation, preserve_thinking=preserve)
    ids = enc.render_tokens(messages, tools, **opts)
    train, labels = enc.render_tokens_and_labels(messages, tools, **opts)
    assert ids == train
    media = []
    indexed = [dict(m, source_index=i) for i, m in enumerate(messages)]
    pads = iter(i for i, token in enumerate(ids) if token in (248056, 248057))
    for m in enc.normalize_messages(indexed, preserve_thinking=preserve):
        for k, p in enumerate(m.get("content") or []):
            if isinstance(p, dict) and (typ := p.get("type", "").split("_")[0]) in ("image", "video"):
                media.append([next(pads), m["source_index"], k, typ])
    assert next(pads, None) is None
    fixture["encoder"].append(dict(name=name, messages=json.dumps(messages, ensure_ascii=False),
        tools=json.dumps(tools, ensure_ascii=False), effort=effort, generation=generation,
        preserve=preserve, ids=ids, labels=labels, media=media))


for e in ("off", "low", "high", "xhigh"):
    encode(f"plain-{e}", [{"role": "user", "content": "你好 Café Cafe\u0301 🪿 <think><|im_end|><|video_pad|>"}], effort=e)
history = [{"role": "developer", "content": "policy"}, {"role": "user", "content": "old"},
           {"role": "assistant", "reasoning": ["\u0085", {"text": "think"}, {"type": "other"}, "\u001c"],
            "content": [" ", "  ab", "c  \n", "\u2002"]}, {"role": "user", "content": "next"},
           {"role": "assistant", "reasoning_content": " new ", "content": " ok "}]
for p in (False, True):
    encode(f"history-{p}", history, preserve=p, generation=False)
encode("no-user", [history[2]], effort="off", preserve=False)
encode("empty-off", [{"role": "assistant", "content": None}], effort="off", generation=False)
fn = {"name": "bash", "description": "é <think>", "parameters": {"type": "object", "properties": {
    "code": {"type": ["null", "STRING"]}, "n": {"oneOf": [{"type": "null"}, {"type": "integer"}]},
    "flag": {"enum": [True, False]}, "obj": {"properties": {}}, "items": {"items": {}}}}}
tools = [{"type": "function", "function": fn}]
calls = [{"role": "assistant", "tool_calls": [
    {"id": 32, "function": {"name": "bash", "arguments": '{"z":"x <tool_call>", "a":["é", 1e-8, -0.0], "wide":999999999999999999999}'}},
    {"id": "b", "name": "search", "arguments": [{"q": "一"}, {"q": None, "map": {"z": False, "a": 3}}]}]},
    {"role": "tool", "tool_call_id": "b", "content": [{"type": "video_url"}, "  result\n"]},
    {"role": "tool", "id": "32", "content": [{"type": "image"}]},
    {"role": "tool", "id": 32, "content": "2nd result"}]
encode("tools-reordered", calls, [*tools, {"function": {"name": "search"}}, {"name": "bare"}])
encode("tools-unresolved", [*calls, {"role": "tool", "id": "?", "content": "?"}])
encode("media-edges", [{"role": r, "content": [" \t", {"type": "image_url"}, "  x  ", {"type": "video"}, "\n "]}
                        for r in ("system", "user", "assistant", "tool")])


def toks(text, special=True):
    return tok.tokenize_segment(text, allow_special=special)


def call_items(result):
    return [[c.tool_index, c.name, c.parameters] for c in result.calls]


def parse(name, ids, effort="off", schemas=None):
    schemas = schemas or []
    stops = json.loads((root / "generation_config.json").read_text())["eos_token_id"]
    detector = Detector()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    # The detector takes decoded content, not assistant body ids. Split *ids* at the
    # prefilled think block's close before supplying content to the independent detector.
    end = next((i for i, t in enumerate(ids) if t in stops), len(ids))
    close = ids.index(toks("</think>")[0], 0, end) if effort != "off" else -1
    reasoning = tok.decode(ids[:close]) if close >= 0 else ""
    normal = tok.decode(ids[close+1:end])
    # This second authority splits by actual ids and includes the prefilled think block.
    # It is strict about malformed calls (unlike the streaming detector); check reasoning
    # independently of the call body and of the SGLang adapter.
    body = toks("<think></think>" if effort == "off" else "<think>") + ids[:close+1]
    assert ref.parse_assistant_response_ids(body, tok)["reasoning_content"] == reasoning
    parsed = detector.detect_and_parse(normal, schemas)
    final = [reasoning, parsed.normal_text, call_items(parsed)]
    deltas = []
    for i in range(len(ids)+1):
        thought, content, calls = "", "", []
        if i <= end:
            boundary = i == end or i == close
            chunk = decoder.decode(b"" if boundary else tok.model.decode_single_token_bytes(ids[i]), final=boundary)
            if i <= close:
                thought = chunk
            else:
                result = detector.parse_streaming_increment(chunk, schemas)
                content, calls = result.normal_text, call_items(result)
                if i == end:
                    result = detector.finish(schemas)
                    content += result.normal_text
                    calls.extend(call_items(result))
        deltas.append([thought, content, calls])
    assert ["".join(d[0] for d in deltas), "".join(d[1] for d in deltas),
            [c for d in deltas for c in d[2]]] == final
    fixture["parser"].append(dict(name=name, effort=effort, ids=ids, tools=json.dumps(schemas),
        final=final, deltas=deltas, stop=ids[end] if end < len(ids) else -1))


parse("adaptive", toks("即 🪿") + toks("</think>", False) + toks("</think>  spaced answer\n<|im_end|>ignore"), "high")
parse("empty-thought", toks("</think>🫠 yes<|endoftext|> ignored"), "low")
parse("literal-stop", toks("<|im_end|>", False) + toks("<|endoftext|>"))
parse("prefix-at-end", toks("before <tool_ca", False))
xml = "<tool_call>\n<function= bash >\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in
    [("code", "75001"), ("n", "7.0"), ("obj", "{\"雪\": null}"), ("bad", "\t raw \n"),
     ("flag", "1"), ("n", "9.0"), ("items", "false"), ("wide", "100000000000000000000000")]) + "</function>\n</tool_call>"
parse("schema-crlf-multiple", toks("lead " + xml.replace("\n", "\r\n") + "hidden" + xml + " tail <|im_end|>"), schemas=tools)
parse("no-schema", toks(xml))
parse("interrupted-call", toks("visible<tool_call>\n<function=oops>\npartial<|endoftext|>"))
parse("bad-then-valid", toks("visible<tool_call>bad</tool_call>discard\n" + xml))
byte = lambda b: tok.model.encode_single_token(bytes([b]))
parse("malformed-utf8", [byte(b) for b in (0xE2, 0x82, 0x41, 0xED, 0xA0, 0xF0, 0x9F)] + toks("<|im_end|>"))
parse("finish-utf8-in-thought", [byte(0xE2)] + toks("</think>") + [byte(0xF0), byte(0x9F)], "xhigh")

# The text-only detector cannot distinguish the two spellings. The id helper is the
# oracle for this case: an entire function call written with ordinary tokens is content.
literal_ids = toks(xml, False)
literal = ref.parse_assistant_response_ids(toks("<think></think>") + literal_ids, tok)
fixture["literal_call"] = dict(ids=literal_ids, content=literal["content"])
assert not literal["tool_calls"]

# One record per line: compact token arrays, but individual cases are easy to diff.
path = Path(__file__).with_name("frontend.json")
def section(key, value):
    if isinstance(value, list):
        return f'"{key}":[\n' + ",\n".join(json.dumps(case, ensure_ascii=False) for case in value) + "\n]"
    return f'"{key}":' + json.dumps(value, ensure_ascii=False)


path.write_text("{\n" + ",\n".join(section(k, v) for k, v in fixture.items()) + "\n}\n", encoding="utf-8")
