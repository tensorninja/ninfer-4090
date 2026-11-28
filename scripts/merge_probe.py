#!/usr/bin/env python3
"""Measure admission merging on a running ninfer-serve under many concurrent small requests.

Three phases run against one server, each with a concurrent streaming chat request:
  embeddings  `--clients` workers send `--requests` single-item `/v1/embeddings` requests, each
              item a distinct short text, through one embedding adapter.
  decisions   the same load as `/v1/decisions`: one shared state and one distinct predicate per
              request, through one decision adapter, so every request is a same-state candidate.
  idle        the chat request alone, the inter-token baseline.
With `--no-chat` the load runs on an otherwise idle server.

Latency is the HTTP round trip, because the queue wait that merging trades against is part of
what a client sees. Chat runs back-to-back streaming requests through the load and reports its
output rate and the p50/p99 gap between streamed chunks inside the load window; with speculative
decoding a chunk can hold several tokens.

Merging is a server startup setting (`--merge-max-tokens`, `--merge-window-us`); run the probe
once per server configuration and compare the JSON reports.
"""
import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

WORDS = ("account balance billing card charge claim contract customer delivery deposit device "
         "discount email error fee invoice issue item loan login order package password payment "
         "plan policy price product receipt refund renewal report request return screen service "
         "shipment signal storage subscription support tariff ticket transfer update upgrade "
         "warranty window").split()


def text(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words)).capitalize() + "."


def post(base_url: str, path: str, payload: dict, timeout: float) -> tuple[int, dict]:
    request = urllib.request.Request(base_url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def load(base_url: str, path: str, payloads: list[dict], clients: int,
         timeout: float) -> dict:
    latencies: list[float] = []
    failures: dict[int, int] = {}
    lock = threading.Lock()
    cursor = iter(payloads)

    def worker() -> None:
        while True:
            with lock:
                payload = next(cursor, None)
            if payload is None:
                return
            started = time.perf_counter()
            status, _ = post(base_url, path, payload, timeout)
            elapsed = time.perf_counter() - started
            with lock:
                if status == 200:
                    latencies.append(elapsed)
                else:
                    failures[status] = failures.get(status, 0) + 1

    started = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    return {"requests": len(payloads), "ok": len(latencies), "failures": failures,
            "wall_s": wall, "requests_per_s": len(latencies) / wall,
            "p50_ms": 1e3 * percentile(latencies, 0.50) if latencies else None,
            "p99_ms": 1e3 * percentile(latencies, 0.99) if latencies else None,
            "mean_ms": 1e3 * statistics.fmean(latencies) if latencies else None}


class Chat(threading.Thread):
    """Streaming chat completions back to back until stopped, timing every content chunk."""

    def __init__(self, base_url: str, model: str, max_tokens: int):
        super().__init__()
        self.payload = {"model": model, "stream": True, "max_tokens": max_tokens,
                        "temperature": 0, "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content":
                                      "Write a long, detailed history of the printing press."}]}
        self.url = base_url + "/v1/chat/completions"
        self.stop = threading.Event()
        self.first_done = threading.Event()
        # One (arrival times, completion tokens) entry per finished request.
        self.streams: list[tuple[list[float], int]] = []

    def run(self) -> None:
        while not self.stop.is_set():
            request = urllib.request.Request(self.url, data=json.dumps(self.payload).encode(),
                                             headers={"Content-Type": "application/json"})
            arrivals: list[float] = []
            tokens = 0
            with urllib.request.urlopen(request, timeout=600) as response:
                for raw in response:
                    line = raw.decode().strip()
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if event.get("usage"):
                        tokens = event["usage"]["completion_tokens"]
                    choices = event.get("choices") or []
                    delta = (choices[0].get("delta") or {}) if choices else {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        arrivals.append(time.perf_counter())
            self.streams.append((arrivals, tokens))
            self.first_done.set()

    def report(self, begin: float, end: float) -> dict:
        """Chunk gaps and the output rate inside [begin, end], spreading each request's tokens
        evenly over its chunks (a speculative round can stream several tokens as one chunk)."""
        gaps: list[float] = []
        tokens = 0.0
        for arrivals, count in self.streams:
            inside = [t for t in arrivals if begin <= t <= end]
            gaps += [b - a for a, b in zip(inside, inside[1:])]
            tokens += len(inside) * count / max(1, len(arrivals))
        return {"gaps": len(gaps),
                "tokens_per_s": tokens / (end - begin),
                "gap_p50_ms": 1e3 * percentile(gaps, 0.50) if gaps else None,
                "gap_p99_ms": 1e3 * percentile(gaps, 0.99) if gaps else None}


def with_chat(args: argparse.Namespace, phase) -> dict:
    """Runs `phase` while chat streams; without a phase, measures one idle chat request."""
    if args.no_chat:
        return phase() if phase else {}
    chat = Chat(args.base_url, args.chat_model, args.chat_tokens)
    chat.start()
    time.sleep(args.chat_lead_s)
    begin = time.perf_counter()
    if phase is None:
        chat.first_done.wait()
        result = {}
    else:
        result = phase()
    end = time.perf_counter()
    chat.stop.set()
    chat.join()
    result["chat"] = chat.report(begin, end)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--label", required=True, help="the server configuration, for the report")
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--decision-model", required=True)
    parser.add_argument("--chat-model", required=True)
    parser.add_argument("--clients", type=int, default=32)
    parser.add_argument("--requests", type=int, default=512)
    parser.add_argument("--item-words", type=int, default=40)
    parser.add_argument("--state-words", type=int, default=600)
    parser.add_argument("--chat-tokens", type=int, default=768)
    parser.add_argument("--chat-lead-s", type=float, default=1.0,
                        help="seconds the chat request streams before the load starts")
    parser.add_argument("--no-chat", action="store_true",
                        help="run the load on an otherwise idle server")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    rng = random.Random(0)
    items = [text(rng, args.item_words) for _ in range(args.requests)]
    state = text(rng, args.state_words)
    embeddings = [{"model": args.embedding_model, "input": item, "encoding_format": "base64"}
                  for item in items]
    decisions = [{"model": args.decision_model,
                  "input": state,
                  "questions": [{"type": "predicate",
                                 "instructions": f"Does the text mention '{WORDS[i % len(WORDS)]}' "
                                                 f"at least {1 + i // len(WORDS)} times?"}]}
                 for i in range(args.requests)]

    # Warm both routes so the first measured requests do not pay adapter staging or graph setup.
    load(args.base_url, "/v1/embeddings", embeddings[:8], 4, args.timeout)
    load(args.base_url, "/v1/decisions", decisions[:8], 4, args.timeout)

    report = {"label": args.label, "clients": args.clients, "requests": args.requests,
              "item_words": args.item_words, "state_words": args.state_words,
              "idle": with_chat(args, None),
              "embeddings": with_chat(args, lambda: load(args.base_url, "/v1/embeddings",
                                                         embeddings, args.clients, args.timeout)),
              "decisions": with_chat(args, lambda: load(args.base_url, "/v1/decisions",
                                                        decisions, args.clients, args.timeout))}
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
