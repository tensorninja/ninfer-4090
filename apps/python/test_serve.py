"""Real-artifact check of ninfer.serve on Qwen4-35B-A3B: one Engine serves HTTP while Python
suspends and resumes it, and /events and /telemetry report the states, waits and owner status.

Needs NINFER_QWEN4_35B_A3B_WEIGHTS. NINFER_CONTINUATION_CACHE_DIR reuses the artifact fingerprint
records.
"""

import concurrent.futures
import json
import os
import socket
import time
import urllib.error
import urllib.request

import pytest

ARTIFACT = os.environ.get("NINFER_QWEN4_35B_A3B_WEIGHTS")
CACHE_DIR = os.environ.get("NINFER_CONTINUATION_CACHE_DIR")
WAIT_MS = 8000

pytestmark = pytest.mark.skipif(not ARTIFACT, reason="needs the Qwen4 artifact")


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def call(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def chat(url):
    return call(
        url,
        "/v1/chat/completions",
        {
            "model": "test",
            "messages": [{"role": "user", "content": "Name three rivers in Europe."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )


def message(url):
    return call(
        url,
        "/v1/messages",
        {
            "model": "test",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Name three rivers in Europe."}],
        },
    )


def content(reply):
    status, _, body = reply
    assert status == 200, body
    return json.loads(body)["choices"][0]["message"]["content"]


def state(url):
    status, _, body = call(url, "/health")
    assert status == 200
    return json.loads(body)["state"]


def events(url, seconds=1.0):
    """The records a new /events reader receives in its first `seconds`: the replay, in order,
    then any live ones."""
    records = []
    deadline = time.monotonic() + seconds
    with urllib.request.urlopen(url + "/events", timeout=seconds) as response:
        try:
            for line in response:
                if line.startswith(b"data: "):
                    records.append(json.loads(line[len(b"data: "):]))
                if time.monotonic() > deadline:
                    break
        except TimeoutError:
            pass
    return records


def test_serve_suspended_admission():
    import ninfer

    argv = [
        ARTIFACT, "--host", "127.0.0.1", "--port", str(free_port()), "--model-id", "test",
        "--max-context", "4096", "--max-concurrency", "2", "--kv-dtype", "bf16",
        "--vision", "off", "--continuation-cache", "off", "--no-prefix-reuse",
        "--releasable-weights", "--suspended-admission-timeout-ms", str(WAIT_MS),
        "--log-stats-interval-ms", "1000",
    ]
    if CACHE_DIR:
        argv += ["--continuation-cache-dir", CACHE_DIR]
    with ninfer.serve(argv, releasable_weights=True) as server, \
            concurrent.futures.ThreadPoolExecutor(4) as pool:
        url = server.url
        engine = server.engine
        assert state(url) == "serving" and not engine.suspended
        expected = content(chat(url))
        idle = engine.activity()
        assert set(idle) == {"in_flight", "pending", "seconds_since_last_finish"}
        assert idle["in_flight"] == 0 and idle["pending"] == 0
        assert idle["seconds_since_last_finish"] is not None

        # Owner status passes through unchanged, stamped with the time NInfer received it.
        telemetry = json.loads(call(url, "/telemetry")[2])
        assert "owner" not in telemetry
        assert isinstance(telemetry["engine"]["state_since_unix_ms"], int)
        engine.set_owner_status({"phase": "serve", "step": 1})
        engine.set_owner_status({"phase": "train", "step": 2, "idle_s": 1.5})
        owner = json.loads(call(url, "/telemetry")[2])["owner"]
        assert owner.pop("updated_unix_ms") > 0
        assert owner == {"phase": "train", "step": 2, "idle_s": 1.5}
        with pytest.raises(TypeError):
            engine.set_owner_status("not a dict")

        engine.suspend(release_weights=True)
        assert engine.suspended and state(url) == "suspended"
        assert not engine.wait_demand(0.05)
        for path in ("/metrics", "/telemetry", "/slots", "/experts", "/v1/models"):
            status, _, body = call(url, path)
            assert status == 200, (path, body)
        telemetry = json.loads(call(url, "/telemetry")[2])
        assert telemetry["engine"]["state"] == "suspended"
        assert b"ninfer:engine_suspended 1" in call(url, "/metrics")[2]

        # A request that arrives while suspended waits as demand and completes after resume.
        waiting = pool.submit(chat, url)
        assert engine.wait_demand(10.0)
        assert engine.demand() == 1 and engine.activity()["pending"] == 1
        started = time.monotonic()
        engine.resume()
        assert content(waiting.result()) == expected
        print(f"\nresume and waiting request: {time.monotonic() - started:.2f} s")
        assert engine.demand() == 0 and state(url) == "serving"
        assert engine.activity()["in_flight"] == 0
        done = [r for r in events(url) if r["event"] == "request_done"]
        assert [r["cold"] for r in done] == [False, True]
        waited = done[1]["timings_seconds"]
        assert waited["suspended_wait_pass"] > 0 and waited["suspended_wait_resume"] > 0
        assert waited["suspended_wait"] == pytest.approx(
            waited["suspended_wait_pass"] + waited["suspended_wait_resume"])
        assert done[0]["timings_seconds"]["suspended_wait"] == 0

        # Unanswered waits fail at the deadline with 503 in each protocol's shape.
        engine.suspend()
        started = time.monotonic()
        replies = [pool.submit(chat, url), pool.submit(message, url)]
        (openai_status, openai_headers, openai_body), (anthropic_status, anthropic_headers,
                                                       anthropic_body) = [
            reply.result() for reply in replies
        ]
        assert time.monotonic() - started >= WAIT_MS / 1000 - 0.1
        assert openai_status == anthropic_status == 503
        assert "Retry-After" in openai_headers and "Retry-After" in anthropic_headers
        assert json.loads(openai_body)["error"]["code"] == "service_unavailable"
        assert json.loads(anthropic_body)["type"] == "error"
        assert engine.demand() == 0

        records = events(url)
        assert records[0]["event"] == "server_start"
        assert records[1]["event"] == "owner" and records[1]["status"]["step"] == 2
        assert [r["event"] for r in records].count("owner") == 1
        timeouts = [r for r in records if r["event"] == "request_error"]
        assert {r["request"]["protocol"] for r in timeouts} == {
            "openai_chat_completions", "anthropic_messages"}
        for record in timeouts:
            assert record["error"]["status"] == 503
            assert record["error"]["reason"] == "suspended_timeout"
            assert record["cold"] is True
            assert record["timings_seconds"]["suspended_wait_pass"] >= WAIT_MS / 1000 - 0.1
            assert record["timings_seconds"]["suspended_wait_resume"] == 0
        transitions = [r for r in records if r["event"] == "engine_state"]
        assert [(r["previous"], r["state"]) for r in transitions] == [
            ("serving", "suspended"), ("suspended", "resuming"), ("resuming", "serving"),
            ("serving", "suspended")]
        released, resuming, serving, suspended = transitions
        assert released["release_weights"] is True and suspended["release_weights"] is False
        assert resuming["waiters"] == 1 and resuming["transition_seconds"] == 0
        assert serving["resumes"] == 1
        assert serving["transition_seconds"] == serving["previous_seconds"] > 0
        assert resuming["previous_seconds"] == pytest.approx(
            (resuming["timestamp_unix_ms"] - released["timestamp_unix_ms"]) / 1000, abs=0.01)

        # Stopping fails a waiting request at once rather than at its deadline.
        waiting = pool.submit(chat, url)
        assert engine.wait_demand(10.0)
        started = time.monotonic()
        server.stop()
        assert waiting.result()[0] == 503
        assert time.monotonic() - started < WAIT_MS / 1000
        server.stop()
        with pytest.raises(RuntimeError):
            server.engine
        with pytest.raises(RuntimeError):
            engine.set_owner_status({"phase": "serve"})

        # The Engine outlives the server while Python holds it.
        engine.resume()
        assert engine.submit([1, 2, 3], max_tokens=2).wait().token_ids
        engine.close()
