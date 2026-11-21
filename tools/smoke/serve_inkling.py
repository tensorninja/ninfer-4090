"""Exercise a running text-only Inkling server with the OpenAI and Anthropic SDKs."""

import argparse
import json

import anthropic
import httpx
import openai

MODEL = "inkling-2-mini"
PROMPT = "Call get_badge for the city Paris. Then tell me the badge code it returns."
USER = {"role": "user", "content": PROMPT}
RESULT = "The badge code is ZEBRA-817."
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
FUNCTION = {"name": "get_badge", "description": "Look up the badge code for a city."}


def discovery_and_rejections(base):
    with httpx.Client(base_url=base) as client:
        (card,) = client.get("/v1/models").raise_for_status().json()["data"]
        assert card["id"] == MODEL and not card["modalities"]["vision"], card
        assert set(card["supported_endpoints"]) == {
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/responses",
        }
        assert client.get("/typesafe/v1/models").json()["models"] == []
        decision = client.post(
            "/v1/decisions",
            json={
                "model": MODEL,
                "input": "test",
                "questions": [{"type": "predicate", "instructions": "True?"}],
            },
        )
        assert (
            decision.status_code == 404
            and decision.json()["error"]["code"] == "model_not_found"
        ), decision.text
        systemone = client.post(
            "/typesafe/v1/systemone",
            json={
                "model": MODEL,
                "state": "test",
                "questions": {"test": {"type": "noul", "instructions": "True?"}},
            },
        )
        assert systemone.status_code == 404, systemone.text
        image = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AA=="},
        }
        response = client.post(
            "/v1/chat/completions",
            json={"model": MODEL, "messages": [{"role": "user", "content": [image]}]},
        )
        assert (
            response.status_code == 400
            and response.json()["error"]["code"] == "vision_disabled"
        ), response.text
        image = {"type": "input_image", "image_url": image["image_url"]["url"]}
        response = client.post(
            "/v1/responses/input_tokens",
            json={"model": MODEL, "input": [{"role": "user", "content": [image]}]},
        )
        assert (
            response.status_code == 400
            and response.json()["error"]["code"] == "vision_disabled"
        ), response.text


def chat(client, stream):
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
                assert call.index == 0
                call_id += call.id or ""
                name += call.function.name or ""
                args += call.function.arguments or ""
        assert choice.finish_reason == "tool_calls"
    else:
        choice = result.choices[0]
        assert choice.finish_reason == "tool_calls", choice
        (call,) = choice.message.tool_calls
        call_id, name, args = call.id, call.function.name, call.function.arguments
    assert call_id and name == "get_badge" and json.loads(args) == {"city": "Paris"}, (
        call_id,
        name,
        args,
    )
    history = [
        USER,
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "id": call_id,
                    "function": {"name": name, "arguments": args},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": RESULT},
    ]
    answer = (
        client.chat.completions.create(messages=history, **options)
        .choices[0]
        .message.content
    )
    assert "ZEBRA-817" in answer, answer


def messages(client, stream):
    options = {
        "model": MODEL,
        "max_tokens": 128,
        "extra_body": {"temperature": 0},
        "thinking": {"type": "disabled"},
        "tools": [{**FUNCTION, "input_schema": SCHEMA}],
    }
    if stream:
        with client.messages.stream(messages=[USER], **options) as events:
            assert any(event.type == "input_json" for event in events)
            result = events.get_final_message()
    else:
        result = client.messages.create(messages=[USER], **options)
    (call,) = [part for part in result.content if part.type == "tool_use"]
    assert (
        result.stop_reason == "tool_use"
        and call.name == "get_badge"
        and call.input == {"city": "Paris"}
    ), result
    history = [
        USER,
        {"role": "assistant", "content": result.content},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": call.id, "content": RESULT}
            ],
        },
    ]
    answer = client.messages.create(messages=history, **options)
    assert any(
        part.type == "text" and "ZEBRA-817" in part.text for part in answer.content
    ), answer


def responses(client, stream):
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
        assert any(
            event.type == "response.function_call_arguments.delta" for event in events
        )
        result = events[-1].response
    (call,) = [item for item in result.output if item.type == "function_call"]
    assert call.name == "get_badge" and json.loads(call.arguments) == {
        "city": "Paris"
    }, call
    options["input"] = [
        {"type": "function_call_output", "call_id": call.call_id, "output": RESULT}
    ]
    answer = client.responses.create(previous_response_id=result.id, **options)
    assert "ZEBRA-817" in answer.output_text, answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    base = parser.parse_args().base_url.rstrip("/")
    discovery_and_rejections(base)
    oa = openai.OpenAI(api_key="local", base_url=base + "/v1", max_retries=0)
    an = anthropic.Anthropic(api_key="local", base_url=base, max_retries=0)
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
    assert any(
        getattr(chunk.choices[0].delta, "reasoning_content", None) for chunk in chunks
    ), chunks
    assert "323" in "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    for check, client in [(chat, oa), (messages, an), (responses, oa)]:
        for stream in [True, False]:
            check(client, stream)
            print(f"{check.__name__} round trip (stream={stream}) passed", flush=True)


if __name__ == "__main__":
    main()
