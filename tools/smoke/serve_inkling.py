"""Start ninfer-serve on Inkling 2 Mini with a LoRA pool and exercise every product surface.

The pool holds one decision adapter and one generative adapter, each linked into a temporary
`--lora-dir` under its file name. For each Vision mode the script starts its own server on a free
loopback port, waits for it to become healthy, and checks:

- discovery: `/v1/models` lists the base, `inkling-2-mini-<generative>` and the decision adapter;
  `/typesafe/v1/models` lists the decision adapter and `jev-latest` bound to it; the `/telemetry`
  System One surface names the target and its decision limits;
- chat: tool calls and reasoning through the OpenAI and Anthropic SDKs on the base weights, and a
  greedy Chat Completions reply through the generative adapter;
- System One: the decision adapter by pool name, by `jev-latest` and with `model` omitted;
- OpenAI Decisions: text, and an inline image when Vision is on (`vision_disabled` when off);
- the shared decision suite of `serve_systemone_sdk.py`: wire errors, cross-surface parity,
  overflow, image budgets, chat beside decisions, and the TypeSafe and OpenAI SDK clients.

Run it under a Python 3.11 interpreter with openai>=3.26.0, anthropic and httpx installed. Each
`--sdk-python` names a Python 3.11 interpreter with one typesafe-sdk version; no package is
installed. Servers already running are left alone.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import anthropic  # noqa: E402
import httpx  # noqa: E402
import openai  # noqa: E402

from tools.smoke.serve_systemone_sdk import (  # noqa: E402
    API_KEY,
    DEFAULT_MODEL,
    STATE,
    ManagedServer,
    authorized,
    check_openai_answer,
    http,
    image_input,
    openai_questions,
    require,
    run_decision_suite,
    sdk_interpreters,
)

MODEL = "inkling-2-mini"
TARGET = "inkling2_mini"
GENERATION_ENDPOINTS = {"/v1/chat/completions", "/v1/messages", "/v1/responses"}
PROMPT = "Call get_badge for the city Paris. Then tell me the badge code it returns."
USER = {"role": "user", "content": PROMPT}
RESULT = "The badge code is ZEBRA-817."
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
FUNCTION = {"name": "get_badge", "description": "Look up the badge code for a city."}
SYSTEMONE_QUESTIONS = {
    "billing": {"type": "noul", "instructions": "Is this message about billing?"},
    "tone": {
        "type": "choice",
        "instructions": "What is the tone of this message?",
        "criteria": {"calm": None, "angry": "An upset or hostile message"},
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent is this message?",
        "criteria": ["Can wait", "This week", "Today"],
    },
}


def pool_name(path: Path) -> str:
    """The served name: the file name without `.ninfer` and a trailing `.lora`."""
    name = path.name.removesuffix(".ninfer")
    return name.removesuffix(".lora")


def check_discovery(base: str, decision: str, generative: str, vision: bool) -> dict[str, Any]:
    status, _, body = http(base, "GET", "/v1/models", headers=authorized())
    require(status == 200, f"/v1/models: {status} {body!r}")
    cards = {card["id"]: card for card in body["data"]}
    chat_id = f"{MODEL}-{generative}"
    require(
        [card["id"] for card in body["data"]] == [MODEL, chat_id, decision],
        f"/v1/models ids: {list(cards)}",
    )
    for model in (MODEL, chat_id):
        card = cards[model]
        require(
            set(card["supported_endpoints"]) == GENERATION_ENDPOINTS
            and card["modalities"]["vision"] is vision
            and "max_state_tokens" not in card,
            f"generation card {model}: {card!r}",
        )
    card = cards[decision]
    require(
        card["supported_endpoints"] == ["/v1/decisions"]
        and card["modalities"]["vision"] is vision,
        f"decision card: {card!r}",
    )

    status, _, telemetry = http(base, "GET", "/telemetry", headers=authorized())
    require(status == 200, f"/telemetry: {status}")
    surface = telemetry["systemone"]
    require(
        surface["supported"] is True
        and surface["target"] == TARGET
        and surface["alias"] == DEFAULT_MODEL
        and surface["binding"] == decision
        and surface["max_state_tokens"] == 65536
        and surface["max_row_tokens"] == 73728,
        f"System One surface: {surface!r}",
    )
    max_context = telemetry["memory"]["max_context"]
    require(
        card["context_window"] == min(max_context, surface["max_row_tokens"])
        and card["max_state_tokens"] == min(max_context, surface["max_state_tokens"]),
        f"decision card limits against a {max_context}-token lane: {card!r}",
    )
    pool = {entry["name"]: entry for entry in telemetry["adapters"]["pool"]}
    require(
        pool[decision]["kind"] == "decision"
        and pool[decision]["pointer_dim"] == 256
        and pool[generative]["kind"] == "generative"
        and pool[generative]["model_id"] == chat_id,
        f"adapter pool: {pool!r}",
    )

    status, _, body = http(base, "GET", "/typesafe/v1/models", headers=authorized())
    require(status == 200, f"/typesafe/v1/models: {status} {body!r}")
    names = [card["name"] for card in body["models"]]
    require(names == [decision, DEFAULT_MODEL], f"System One models: {names}")
    for card in body["models"]:
        require(
            card["adapter"] == decision and card["base"] == MODEL,
            f"System One card: {card!r}",
        )
    return {"openai": list(cards), "typesafe": names, "systemone": surface}


def check_vision_gate(base: str, vision: bool) -> None:
    """Without Vision, chat and token counting refuse an image before decoding it."""
    if vision:
        return
    with httpx.Client(base_url=base, headers=authorized()) as client:
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        response = client.post(
            "/v1/chat/completions",
            json={"model": MODEL, "messages": [{"role": "user", "content": [image]}]},
        )
        require(
            response.status_code == 400
            and response.json()["error"]["code"] == "vision_disabled",
            response.text,
        )
        image = {"type": "input_image", "image_url": image["image_url"]["url"]}
        response = client.post(
            "/v1/responses/input_tokens",
            json={"model": MODEL, "input": [{"role": "user", "content": [image]}]},
        )
        require(
            response.status_code == 400
            and response.json()["error"]["code"] == "vision_disabled",
            response.text,
        )


def chat(client: openai.OpenAI, stream: bool) -> None:
    options = {
        "model": MODEL,
        "max_tokens": 128,
        "temperature": 0,
        "reasoning_effort": "none",
        "tools": [{"type": "function", "function": {**FUNCTION, "parameters": SCHEMA}}],
    }
    result = client.chat.completions.create(messages=[USER], stream=stream, **options)
    if stream:
        call_id = name = args = ""
        for chunk in result:
            choice = chunk.choices[0]
            for call in choice.delta.tool_calls or []:
                require(call.index == 0, f"tool call index {call.index}")
                call_id += call.id or ""
                name += call.function.name or ""
                args += call.function.arguments or ""
        require(choice.finish_reason == "tool_calls", f"finish {choice.finish_reason}")
    else:
        choice = result.choices[0]
        require(choice.finish_reason == "tool_calls", f"{choice!r}")
        (call,) = choice.message.tool_calls
        call_id, name, args = call.id, call.function.name, call.function.arguments
    require(
        bool(call_id) and name == "get_badge" and json.loads(args) == {"city": "Paris"},
        f"tool call {call_id!r} {name!r} {args!r}",
    )
    history = [
        USER,
        {
            "role": "assistant",
            "tool_calls": [
                {"type": "function", "id": call_id, "function": {"name": name, "arguments": args}}
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": RESULT},
    ]
    answer = client.chat.completions.create(messages=history, **options).choices[0].message.content
    require("ZEBRA-817" in answer, answer)


def messages(client: anthropic.Anthropic, stream: bool) -> None:
    options = {
        "model": MODEL,
        "max_tokens": 128,
        "extra_body": {"temperature": 0},
        "thinking": {"type": "disabled"},
        "tools": [{**FUNCTION, "input_schema": SCHEMA}],
    }
    if stream:
        with client.messages.stream(messages=[USER], **options) as events:
            require(any(event.type == "input_json" for event in events), "no input_json event")
            result = events.get_final_message()
    else:
        result = client.messages.create(messages=[USER], **options)
    (call,) = [part for part in result.content if part.type == "tool_use"]
    require(
        result.stop_reason == "tool_use"
        and call.name == "get_badge"
        and call.input == {"city": "Paris"},
        f"{result!r}",
    )
    history = [
        USER,
        {"role": "assistant", "content": result.content},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": call.id, "content": RESULT}],
        },
    ]
    answer = client.messages.create(messages=history, **options)
    require(
        any(part.type == "text" and "ZEBRA-817" in part.text for part in answer.content),
        f"{answer!r}",
    )


def responses(client: openai.OpenAI, stream: bool) -> None:
    options = {
        "model": MODEL,
        "input": PROMPT,
        "max_output_tokens": 128,
        "temperature": 0,
        "reasoning": {"effort": "none"},
        "tools": [{"type": "function", **FUNCTION, "parameters": SCHEMA}],
    }
    result = client.responses.create(stream=stream, **options)
    if stream:
        events = list(result)
        require(
            any(event.type == "response.function_call_arguments.delta" for event in events),
            "no function_call_arguments.delta event",
        )
        result = events[-1].response
    (call,) = [item for item in result.output if item.type == "function_call"]
    require(
        call.name == "get_badge" and json.loads(call.arguments) == {"city": "Paris"},
        f"{call!r}",
    )
    options["input"] = [{"type": "function_call_output", "call_id": call.call_id, "output": RESULT}]
    answer = client.responses.create(previous_response_id=result.id, **options)
    require("ZEBRA-817" in answer.output_text, f"{answer!r}")


def check_base_chat(base: str) -> dict[str, Any]:
    oa = openai.OpenAI(api_key=API_KEY, base_url=base + "/v1", max_retries=0, timeout=600.0)
    an = anthropic.Anthropic(api_key=API_KEY, base_url=base, max_retries=0, timeout=600.0)
    chunks = list(
        oa.chat.completions.create(
            model=MODEL,
            temperature=0,
            stream=True,
            max_tokens=160,
            messages=[{"role": "user", "content": "What is 17 times 19?"}],
            extra_body={"reasoning_effort": 0.7},
        )
    )
    require(
        any(getattr(chunk.choices[0].delta, "reasoning_content", None) for chunk in chunks),
        "a numeric reasoning effort produced no reasoning",
    )
    require(
        "323" in "".join(chunk.choices[0].delta.content or "" for chunk in chunks),
        "17 times 19 is not 323",
    )
    passed = []
    for check, client in [(chat, oa), (messages, an), (responses, oa)]:
        for stream in [True, False]:
            check(client, stream)
            passed.append(f"{check.__name__}(stream={stream})")
    return {"round_trips": passed}


def check_generative_adapter(base: str, generative: str) -> dict[str, Any]:
    """A greedy reply through the generative adapter is a well-formed completion under its id."""
    chat_id = f"{MODEL}-{generative}"
    request = {
        "model": chat_id,
        "max_tokens": 32,
        "temperature": 0,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Name three primary colors."}],
    }
    status, _, body = http(base, "POST", "/v1/chat/completions", request, authorized())
    require(status == 200, f"generative adapter chat: {status} {body!r}")
    choice = body["choices"][0]
    require(
        body["model"] == chat_id
        and choice["finish_reason"] in {"stop", "length"}
        and isinstance(choice["message"]["content"], str)
        and 0 < body["usage"]["completion_tokens"] <= 32,
        f"generative adapter reply: {body!r}",
    )
    status, _, again = http(base, "POST", "/v1/chat/completions", request, authorized())
    require(
        status == 200 and again["choices"][0] == choice,
        "a repeated greedy adapter reply changed",
    )
    status, _, base_reply = http(
        base, "POST", "/v1/chat/completions", {**request, "model": MODEL}, authorized()
    )
    require(status == 200, f"base chat: {status} {base_reply!r}")
    return {
        "model": chat_id,
        "completion_tokens": body["usage"]["completion_tokens"],
        "differs_from_base": base_reply["choices"][0]["message"] != choice["message"],
    }


def check_systemone(base: str, decision: str) -> dict[str, Any]:
    """The same decision by pool name, by the SDK alias and with `model` omitted. Prefix reuse is
    off, so each computes the state cold and the three repeat exactly."""
    results = []
    for model in (decision, DEFAULT_MODEL, None):
        request = {"state": STATE, "questions": SYSTEMONE_QUESTIONS}
        if model is not None:
            request["model"] = model
        status, headers, body = http(base, "POST", "/typesafe/v1/systemone", request, authorized())
        require(status == 200, f"System One model={model}: {status} {body!r}")
        require(
            list(body) == ["model", "answers", "usage", "latency_ms"] and body["model"] == decision,
            f"System One body: {body!r}",
        )
        require(bool(headers.get("x-typesafe-request-id")), "no x-typesafe-request-id")
        answers = body["answers"]
        require(
            set(answers["billing"]) == {"type", "noul"} and 0 <= answers["billing"]["noul"] <= 1,
            f"noul answer: {answers['billing']!r}",
        )
        require(
            set(answers["tone"]) == {"type", "choice", "confidence", "probabilities"}
            and set(answers["tone"]["probabilities"]) == {"calm", "angry"},
            f"choice answer: {answers['tone']!r}",
        )
        require(
            set(answers["urgency"]) == {"type", "score", "legend", "probabilities", "confidence"}
            and answers["urgency"]["legend"]["2"] == "Today",
            f"score answer: {answers['urgency']!r}",
        )
        require(
            body["usage"]["input_tokens"] > 0 and body["usage"]["output_tokens"] > 0,
            f"System One usage: {body['usage']!r}",
        )
        results.append(answers)
    require(results[0] == results[1] == results[2], "alias or default model changed the answers")
    return {"answers": results[0]}


def check_openai_decisions(base: str, decision: str, vision: bool) -> dict[str, Any]:
    questions = openai_questions()
    status, _, body = http(
        base,
        "POST",
        "/v1/decisions",
        {"model": decision, "input": STATE, "questions": questions},
        authorized(),
    )
    require(status == 200, f"text decision: {status} {body!r}")
    check_openai_answer(body, decision, questions)
    report: dict[str, Any] = {"text_usage": body["usage"]}
    status, _, image = http(
        base,
        "POST",
        "/v1/decisions",
        {"model": decision, "input": image_input(detail="original"), "questions": questions},
        authorized(),
    )
    if vision:
        require(status == 200, f"image decision: {status} {image!r}")
        check_openai_answer(image, decision, questions)
        require(
            image["usage"]["input_tokens"] > body["usage"]["input_tokens"] // 2,
            f"image decision usage: {image['usage']!r}",
        )
        report["image_usage"] = image["usage"]
    else:
        require(
            status == 400 and image["error"]["code"] == "vision_disabled",
            f"image decision without Vision: {status} {image!r}",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--server-bin", type=Path, default=Path("build/apps/ninfer-serve"))
    parser.add_argument("--decision-adapter", type=Path, required=True,
                        help="an Inkling decision .lora.ninfer")
    parser.add_argument("--generative-adapter", type=Path, required=True,
                        help="an Inkling generative .lora.ninfer")
    parser.add_argument("--sdk-python", type=Path, action="append", default=[],
                        help="a Python 3.11 interpreter with typesafe-sdk installed; repeatable")
    parser.add_argument("--openai-sdk-python", type=Path,
                        help="a Python 3.11 interpreter with openai>=3.26.0 installed")
    parser.add_argument("--server-arg", action="append", default=[],
                        help="an extra ninfer-serve argument; repeatable")
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--vision-mode", choices=("off", "on", "dynamic", "both"), default="both")
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 11), "select a Python 3.11 interpreter for this smoke")
    require(args.startup_timeout >= 120, "the startup timeout must be at least 120 s")
    if any(argument.startswith("--vision") for argument in args.server_arg):
        parser.error("use --vision-mode instead of vision flags in --server-arg")
    artifact = args.artifact.resolve()
    server_bin = args.server_bin.resolve()
    adapters = [args.decision_adapter.resolve(), args.generative_adapter.resolve()]
    for path in (artifact, server_bin, *adapters):
        require(path.is_file(), f"file does not exist: {path}")
    decision, generative = (pool_name(path) for path in adapters)
    interpreters = sdk_interpreters(args.sdk_python, args.openai_sdk_python)

    def run_mode(mode: str, temporary: Path) -> dict[str, Any]:
        vision = mode != "off"
        request_log = temporary / f"requests-vision-{vision}.jsonl"
        launch = [
            str(artifact),
            "--api-key", API_KEY,
            "--lora-dir", str(temporary / "pool"),
            "--systemone-default", decision,
            *( ["--max-context", "32768", "--kv-capacity", "65536", "--kv-dtype", "bf16"]
               if mode == "dynamic" else ["--max-context", "4096", "--kv-capacity", "8192"] ),
            "--max-concurrency", "2", "--max-pending-requests", "1",
            "--log-stats-interval-ms", "0", "--no-prefix-reuse",
            "--request-log-jsonl", str(request_log),
            "--vision", mode,
            *args.server_arg,
        ]
        log = temporary / f"server-vision-{vision}.log"
        with ManagedServer(server_bin, launch, log, args.startup_timeout) as server:
            base = server.base_url
            report = {
                "discovery": check_discovery(base, decision, generative, vision),
                "base_chat": check_base_chat(base),
                "generative_adapter": check_generative_adapter(base, generative),
                "systemone": check_systemone(base, decision),
                "openai_decisions": check_openai_decisions(base, decision, vision),
            }
            check_vision_gate(base, vision)
            report["decision_suite"] = run_decision_suite(
                base, decision, generative, vision, request_log, interpreters
            )
            print(f"vision={vision}: passed", file=sys.stderr, flush=True)
            return report

    modes = ("off", "on") if args.vision_mode == "both" else (args.vision_mode,)
    with tempfile.TemporaryDirectory(prefix="ninfer-inkling-smoke-") as name:
        temporary = Path(name)
        (temporary / "pool").mkdir()
        for path in adapters:
            (temporary / "pool" / path.name).symlink_to(path)
        reports = {mode: run_mode(mode, temporary) for mode in modes}
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
