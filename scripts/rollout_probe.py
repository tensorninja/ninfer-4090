#!/usr/bin/env python3
"""Run one batch of RL rollouts with token traces and check and time it.

Builds N chat prompts of distinct lengths from repository source text, then
submits them together with distinct seeds, scores (`logprobs`) and token ids,
through either the in-process `ninfer` module or a running `ninfer-serve`
(`/v1/chat/completions` with `seed`, `logprobs` and `return_token_ids`).

Every rollout is checked:

- the committed token ids decode, with the checkpoint tokenizer, to text that
  contains the published content and reasoning;
- there is one score per token id, and each is finite and <= 0;
- the same batch submitted again with the same seeds, every second batch in
  reverse order, commits the same token ids and scores (run it with prefix
  reuse and the continuation cache off).

Throughput is committed tokens over wall time from the first submission to the
last result, plus the per-request decode and prefill rates the Engine reports
(module: GenerationResult.timings; server: the `request_done` records of
`--request-log-jsonl`). With --compare, the token ids and scores of each seed
must equal those of an earlier run's report (module vs server).
"""
import argparse
import concurrent.futures
import fnmatch
import functools
import json
import math
import os
import subprocess
import sys
import time
import urllib.request


def corpus_text(root, revision):
    # Read from a commit, not the work tree, so edits between runs cannot change the prompts.
    git = ["git", "-C", root]
    names = subprocess.run(git + ["ls-tree", "-r", "--name-only", revision], check=True,
                           capture_output=True, text=True).stdout.split()
    patterns = ("src/*.h", "src/*.cpp", "src/*.cu", "docs/*.md")
    parts = []
    for name in sorted(n for n in names if any(fnmatch.fnmatch(n, p) for p in patterns)):
        body = subprocess.run(git + ["show", f"{revision}:{name}"], check=True,
                              capture_output=True).stdout.decode("utf-8", errors="replace")
        parts.append(f"// file: {name}\n{body}\n")
    return "".join(parts)


def make_prompts(tokenizer, text, count, min_tokens, max_tokens):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    step = (max_tokens - min_tokens) // max(1, count - 1)
    prompts = []
    for i in range(count):
        length = min_tokens + i * step
        # Disjoint slices of the corpus, so no two prompts share a prefix.
        start = (i * len(ids)) // count
        body = tokenizer.decode(ids[start:start + length], skip_special_tokens=False)
        prompts.append([{
            "role": "user",
            "content": "Review the following source excerpt. Explain what each part does, "
                       "point out defects, and propose concrete fixes.\n\n```\n" + body + "\n```",
        }])
    return prompts


def check_trace(tokenizer, trace):
    ids, scores = trace["token_ids"], trace["token_logprobs"]
    problems = []
    if len(scores) != len(ids):
        problems.append(f"{len(scores)} scores for {len(ids)} tokens")
    bad = [s for s in scores if not (math.isfinite(s) and s <= 0.0)]
    if bad:
        problems.append(f"{len(bad)} scores not finite or > 0 (first {bad[0]})")
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    for field in ("content", "reasoning"):
        value = (trace.get(field) or "").strip()
        if value and value not in decoded:
            problems.append(f"{field} is not a substring of the decoded token ids")
    if trace["prompt_token_ids"] is not None and len(trace["prompt_token_ids"]) != trace["prompt_tokens"]:
        problems.append("prompt_token_ids length differs from prompt_tokens")
    return problems


def run_module(engine, args, prompts, seeds, order):
    handles = {}
    start = time.perf_counter()
    for i in order:
        handles[i] = engine.submit(
            prompts[i], max_tokens=args.max_tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, seed=seeds[i], logprobs=True,
            return_token_ids=True)
    traces = []
    for handle in (handles[i] for i in range(len(prompts))):
        result = handle.wait()
        timings = result.timings
        traces.append({
            "seed": handle.sampling["seed"],
            "prompt_tokens": result.prompt_tokens,
            "prompt_token_ids": list(result.prompt_token_ids),
            "token_ids": list(result.token_ids),
            "token_logprobs": list(result.token_logprobs),
            "content": result.content,
            "reasoning": result.reasoning,
            "finish_reason": result.finish_reason,
            "prefill_seconds": timings["prefill_seconds"],
            "decode_seconds": timings["decode_seconds"],
            "queue_seconds": timings["queue_seconds"],
        })
    return traces, time.perf_counter() - start


def post(url, payload, timeout):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def read_done_records(path, offset):
    with open(path, encoding="utf-8") as f:
        f.seek(offset)
        records = [json.loads(line) for line in f if line.strip()]
    return [r for r in records if r.get("event") == "request_done"]


def run_openai(args, prompts, seeds, order):
    log_offset = os.path.getsize(args.request_log) if os.path.exists(args.request_log) else 0

    def one(i):
        messages, seed = prompts[i], seeds[i]
        body = post(args.url + "/v1/chat/completions", {
            "model": args.model, "messages": messages, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p,
            "seed": seed, "logprobs": True, "return_token_ids": True,
        }, timeout=3600)
        choice = body["choices"][0]
        return {
            "seed": seed,
            "prompt_tokens": body["usage"]["prompt_tokens"],
            "prompt_token_ids": body["prompt_token_ids"],
            "token_ids": choice["token_ids"],
            "token_logprobs": choice["token_logprobs"],
            "content": choice["message"].get("content"),
            "reasoning": choice["message"].get("reasoning_content"),
            "finish_reason": choice["finish_reason"],
        }

    start = time.perf_counter()
    futures = {}
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        for i in order:
            futures[i] = pool.submit(one, i)
            # Space the requests so that they reach the server's FIFO in submission order.
            time.sleep(args.stagger)
        traces = [futures[i].result() for i in range(len(prompts))]
    wall = time.perf_counter() - start
    time.sleep(0.5)
    done = read_done_records(args.request_log, log_offset)
    by_tokens = {}
    for record in done:
        by_tokens.setdefault(record["result"]["prompt_tokens"], []).append(record)
    for trace in traces:
        record = by_tokens.get(trace["prompt_tokens"], [None]).pop(0)
        if record is None:
            continue
        timings = record["timings_seconds"]
        trace.update(prefill_seconds=timings["prefill"], decode_seconds=timings["decode"],
                     queue_seconds=timings["queue"], speculative=record.get("speculative"))
    return traces, wall


def first_difference(a, b):
    pairs = zip(zip(a["token_ids"], a["token_logprobs"]), zip(b["token_ids"], b["token_logprobs"]))
    for index, (x, y) in enumerate(pairs):
        if x != y:
            return index
    return None if len(a["token_ids"]) == len(b["token_ids"]) else min(len(a["token_ids"]),
                                                                       len(b["token_ids"]))


def summarize(traces, wall):
    generated = sum(len(t["token_ids"]) for t in traces)
    rows = []
    for t in traces:
        decode = t.get("decode_seconds") or 0.0
        prefill = t.get("prefill_seconds") or 0.0
        rows.append({
            "seed": t["seed"], "prompt_tokens": t["prompt_tokens"],
            "tokens": len(t["token_ids"]), "finish": t["finish_reason"],
            "prefill_tok_s": t["prompt_tokens"] / prefill if prefill else None,
            # The first token comes from prefill; decode commits the rest.
            "decode_tok_s": (len(t["token_ids"]) - 1) / decode if decode else None,
            "queue_s": t.get("queue_seconds"),
            "tokens_per_round": (1.0 + t["speculative"]["accepted_tokens"] /
                                 t["speculative"]["rounds"])
            if t.get("speculative") and t["speculative"]["rounds"] else None,
        })
    return {"wall_seconds": wall, "generated_tokens": generated,
            "prompt_tokens": sum(t["prompt_tokens"] for t in traces),
            "aggregate_committed_tok_s": generated / wall, "requests": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("route", choices=("module", "openai"))
    parser.add_argument("--artifact", help="module route: the .ninfer artifact")
    parser.add_argument("--tokenizer", required=True, help="checkpoint tokenizer.json")
    parser.add_argument("--corpus-root", default=os.path.join(os.path.dirname(__file__), ".."))
    parser.add_argument("--corpus-rev", default="HEAD", help="commit the corpus is read from")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--min-prompt-tokens", type=int, default=16384)
    parser.add_argument("--max-prompt-tokens", type=int, default=24576)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1000, help="seed of the first request")
    parser.add_argument("--repeats", type=int, default=2,
                        help="batches with the same seeds, every second one submitted in reverse "
                             "order; the first is timed, later ones must match")
    parser.add_argument("--stagger", type=float, default=0.05,
                        help="openai route: seconds between submissions")
    parser.add_argument("--engine-json", default="{}",
                        help="module route: extra ninfer.Engine keywords as JSON")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="muse-glimmer-1.5-30b")
    parser.add_argument("--request-log", help="openai route: the server's --request-log-jsonl")
    parser.add_argument("--compare", help="report of another route to compare token ids with")
    parser.add_argument("--out", required=True, help="JSON report")
    args = parser.parse_args()

    if args.compare and not os.path.exists(args.compare):
        parser.error(f"--compare {args.compare} does not exist")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(args.tokenizer)
    prompts = make_prompts(tokenizer, corpus_text(args.corpus_root, args.corpus_rev), args.requests,
                           args.min_prompt_tokens, args.max_prompt_tokens)
    seeds = [args.seed + i for i in range(args.requests)]
    report = {"route": args.route, "argv": sys.argv}

    if args.route == "module":
        import ninfer
        options = dict(max_context=32768, kv_capacity="auto", max_concurrency=args.requests,
                       spec="dflash", draft_tokens=7, prefill_chunk=8192,
                       continuation_cache="off", prefix_reuse=False)
        options.update(json.loads(args.engine_json))
        engine = ninfer.Engine(args.artifact, **options)
        report["engine_options"] = options
        report["load_summary"] = engine.load_summary()
        report["memory_summary"] = engine.memory_summary()
        print(json.dumps({"load": report["load_summary"], "memory": report["memory_summary"]},
                         indent=1), flush=True)
        runner = functools.partial(run_module, engine)
    else:
        if not args.request_log:
            parser.error("the openai route needs --request-log")
        runner = run_openai

    batches = []
    for repeat in range(args.repeats):
        order = range(args.requests) if repeat % 2 == 0 else reversed(range(args.requests))
        traces, wall = runner(args, prompts, seeds, list(order))
        batches.append((traces, wall))
        print(f"batch {repeat}: {json.dumps(summarize(traces, wall))}", flush=True)

    traces, wall = batches[0]
    report["summary"] = summarize(traces, wall)
    report["repeat_summaries"] = [summarize(t, w) for t, w in batches[1:]]
    report["trace_problems"] = {
        str(t["seed"]): p for batch, _ in batches for t in batch if (p := check_trace(tokenizer, t))}
    # Per repeat and seed: the index of the first token or score that differs, or None.
    report["first_difference"] = [
        {str(a["seed"]): first_difference(a, b) for a, b in zip(traces, batch)}
        for batch, _ in batches[1:]]
    report["reproduced"] = [all(d is None for d in r.values()) for r in report["first_difference"]]
    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            other = {t["seed"]: t for t in json.load(f)["traces"]}
        report["compare"] = {
            str(t["seed"]): {"token_ids_equal": other[t["seed"]]["token_ids"] == t["token_ids"],
                             "logprobs_equal":
                                 other[t["seed"]]["token_logprobs"] == t["token_logprobs"],
                             "prompt_ids_equal":
                                 other[t["seed"]]["prompt_token_ids"] == t["prompt_token_ids"]}
            for t in traces if t["seed"] in other}
    report["traces"] = traces
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f)
    print(json.dumps({k: report[k] for k in ("trace_problems", "reproduced", "first_difference")}
                     | ({"compare": report["compare"]} if args.compare else {})), flush=True)


if __name__ == "__main__":
    main()
