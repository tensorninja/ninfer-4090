"""Build the frozen Muse Glimmer 1.5 evaluation corpus (token ids plus provenance).

    PYTHONPATH=/volume/venvs/muse-tf:. /volume/venvs/qwen4-ref/bin/python \
        -m tools.reference.muse_glimmer_1_5_30b.corpus --out /volume/work/muse-glimmer/fixtures

Writes `corpus.json`: `{"cases": [{"name", "kind", "length", "source", "licence", "ids"}]}`.
Every case is one teacher-forced sequence starting with `<|begin_of_text|>`.

- `prose_*` / `code_*` / `doc_*`: an excerpt of a public-domain Project Gutenberg text
  (`sources/pg<id>.txt`, fetched by `--fetch`) or of this repository at commit
  `REPO_COMMIT` (project-owned), tokenized without special tokens and cut to a fixed
  length after `<|begin_of_text|>`.
- `chat_*`: self-written conversations (reasoning, multilingual, code, tool history)
  rendered with the checkpoint's `chat_template.jinja` through Transformers
  `apply_chat_template` at a fixed `current_date`; tool outputs quote this repository.
- `ckpt_*`: two short prompts that also get per-layer hidden-state checkpoints.

The renderer and tokenizer run here only; the oracle itself reads the stored ids.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

from .config import CFG, DEFAULT_CHECKPOINT

REPO_COMMIT = "fadbbb4c"
CURRENT_DATE = "2026-12-01"
GUTENBERG = "Project Gutenberg eBook #{id}, public domain in the USA (Project Gutenberg License)"
REPO = f"NInfer repository @{REPO_COMMIT}: {{path}} (project-owned)"
SELF = "self-written for this corpus (no licence restriction)"

# name, Gutenberg id or repository path, character offset into the body, tokens after BOS.
EXCERPTS = [
    ("prose_en_austen", 1342, 60000, 511),
    ("prose_en_doyle", 1661, 120000, 511),
    ("prose_de_kafka", 22367, 30000, 511),
    ("prose_fr_hugo", 17489, 200000, 511),
    ("prose_es_cervantes", 2000, 400000, 511),
    ("prose_zh_xiyouji", 23962, 50000, 511),
    ("prose_ja_akutagawa", 1982, 2000, 511),
    ("code_cuda_gqa_decode", "src/ops/launcher/gqa_attention_decode.cu", 4000, 511),
    ("code_py_qwen3_8_reference", "tools/reference/qwen3_8_27b/model.py", 6000, 511),
    ("code_cpp_engine_header", "include/ninfer/engine.h", 3000, 511),
    ("doc_md_qwen4_model", "docs/maintainer/qwen4-35b-a3b-model.md", 9000, 511),
    ("long_prose_en_melville", 2701, 300000, 8191),
    ("long_prose_zh_xiyouji", 23962, 400000, 4095),
    ("long_code_cuda_sparse_moe", "src/ops/sparse_moe/decode/sparse_moe_decode_kernels.cu", 0, 6143),
]

READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace root."},
                "max_lines": {"type": "integer", "description": "Maximum number of lines to return."},
            },
            "required": ["path"],
        },
    },
}
CALCULATOR = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression exactly.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


def call(cid: str, name: str, **arguments) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def repo_text(path: str) -> str:
    return subprocess.run(["git", "show", f"{REPO_COMMIT}:{path}"], check=True, capture_output=True,
                          text=True).stdout


def head_lines(path: str, n: int) -> str:
    return "\n".join(repo_text(path).splitlines()[:n])


def chats() -> list[tuple[str, list[dict], list[dict] | None]]:
    """`(name, messages, tools)` of the self-written conversations."""
    engine = head_lines("include/ninfer/engine.h", 120)
    serving = head_lines("docs/serving.md", 160)
    perf = head_lines("docs/performance.md", 140)
    return [
        ("chat_reasoning_trains", [
            {"role": "user", "content": "A train leaves Lyon at 09:40 and travels at 120 km/h. A second train leaves "
             "the same station at 10:10 on the same track at 150 km/h. When and how far from Lyon does the second "
             "train catch the first?"},
            {"role": "assistant", "reasoning_content":
             "Let t be hours after 10:10. By 10:10 the first train has run 30 minutes, so it is 60 km ahead. "
             "Positions: first 60 + 120t, second 150t. Equal when 30t = 60, so t = 2 hours. That is 12:10, "
             "and the distance is 150 * 2 = 300 km. Check: first train at 12:10 has run 2.5 h * 120 = 300 km. Good.",
             "content": "The second train catches the first at **12:10**, **300 km** from Lyon.\n\n"
             "At 10:10 the first train is already 0.5 h × 120 km/h = 60 km ahead, and the gap closes at "
             "150 − 120 = 30 km/h, so it takes 60 / 30 = 2 hours."},
        ], None),
        ("chat_reasoning_logic", [
            {"role": "system", "content": "Answer carefully and show the key steps."},
            {"role": "user", "content": "Three boxes are labelled 'apples', 'oranges' and 'mixed', and every label "
             "is wrong. You may draw one fruit from one box without looking inside. Which box do you pick, and "
             "how do you then fix all three labels?"},
            {"role": "assistant", "reasoning_content":
             "Every label is wrong. The box labelled 'mixed' cannot be mixed, so it holds only apples or only "
             "oranges. Drawing from it reveals which. Suppose it is an apple: that box is apples. The box labelled "
             "'oranges' is not oranges and not apples now, so it is mixed. The last box, labelled 'apples', must be "
             "oranges. Symmetric if the fruit is an orange.",
             "content": "Draw from the box labelled **mixed**. Because its label is wrong, it holds a single kind "
             "of fruit, and the fruit you draw tells you which.\n\n- If you draw an apple, that box is *apples*. "
             "The box labelled 'oranges' cannot be oranges or apples, so it is *mixed*, and the box labelled "
             "'apples' is *oranges*.\n- If you draw an orange, swap the roles: that box is *oranges*, the box "
             "labelled 'apples' is *mixed*, and the box labelled 'oranges' is *apples*."},
            {"role": "user", "content": "Would drawing from the box labelled 'apples' also work?"},
            {"role": "assistant", "reasoning_content":
             "The 'apples' box is either oranges or mixed. If I draw an orange it could be either, so one draw "
             "does not settle it.",
             "content": "No. That box is either oranges or mixed, and an orange is consistent with both, so a "
             "single draw can leave you unsure."},
        ], None),
        ("chat_multilingual_fr", [
            {"role": "user", "content": "Peux-tu m'expliquer simplement pourquoi le ciel est bleu, en trois phrases ?"},
            {"role": "assistant", "content": "La lumière du Soleil contient toutes les couleurs. En traversant "
             "l'atmosphère, elle rencontre des molécules d'air qui diffusent beaucoup plus fortement les courtes "
             "longueurs d'onde, comme le bleu, que les grandes, comme le rouge : c'est la diffusion de Rayleigh. "
             "Cette lumière bleue diffusée nous arrive de toutes les directions du ciel, qui nous paraît donc bleu."},
            {"role": "user", "content": "Et pourquoi est-il rouge au coucher du soleil ?"},
            {"role": "assistant", "content": "Au coucher du soleil, la lumière traverse une épaisseur d'atmosphère "
             "bien plus grande avant de nous atteindre. Presque tout le bleu est diffusé hors du trajet en chemin, "
             "et il reste surtout l'orange et le rouge."},
        ], None),
        ("chat_multilingual_zh", [
            {"role": "user", "content": "请用简单的话解释一下什么是哈希表，以及它为什么查找很快。"},
            {"role": "assistant", "reasoning_content": "用户要中文的通俗解释。讲清楚：键通过哈希函数映射到数组下标；"
             "平均 O(1)；冲突处理；负载因子。",
             "content": "哈希表是一种按“键”存取“值”的数据结构。\n\n1. **哈希函数**：把键（比如一个字符串）计算成一个整数，"
             "再对数组长度取模，得到存放位置。\n2. **直接定位**：查找时用同一个函数算出位置，直接去那个格子取值，不需要逐个比较，"
             "所以平均只要常数时间 O(1)。\n3. **冲突**：不同的键可能算出同一个位置，常见做法是在格子里挂一个链表，"
             "或者继续探测下一个空位。\n\n只要表不太满（负载因子较低），冲突就很少，查找就一直很快。"},
            {"role": "user", "content": "那它和二叉搜索树相比有什么缺点？"},
            {"role": "assistant", "content": "主要有三点：哈希表里的元素没有顺序，无法高效地按范围查询或按大小遍历；"
             "最坏情况下（大量冲突）查找会退化到 O(n)；扩容时需要重新计算所有元素的位置。"
             "平衡二叉搜索树始终保持有序，查找、插入都稳定在 O(log n)。"},
        ], None),
        ("chat_multilingual_ru", [
            {"role": "user", "content": "Объясни, пожалуйста, чем отличается погода от климата, и приведи пример."},
            {"role": "assistant", "content": "Погода — это состояние атмосферы в конкретном месте в конкретный "
             "момент: температура, осадки, ветер, облачность сегодня или завтра. Климат — это многолетний режим "
             "погоды, то есть средние значения и типичные колебания за десятилетия, обычно за тридцать лет.\n\n"
             "Пример: в Москве может выдаться тёплый январский день с плюсовой температурой — это погода. "
             "Но то, что январь в Москве в среднем морозный и снежный, — это климат."},
            {"role": "user", "content": "А почему тогда говорят, что один холодный год не опровергает "
             "глобальное потепление?"},
            {"role": "assistant", "content": "Потому что глобальное потепление — утверждение о климате, а не о "
             "погоде. Отдельный год, даже очень холодный, укладывается в естественные колебания. О потеплении "
             "судят по тренду средней температуры всей планеты за много лет, и этот тренд растёт, хотя отдельные "
             "годы и регионы могут быть холоднее обычного."},
        ], None),
        ("chat_code_python", [
            {"role": "user", "content": "Write a Python function that merges overlapping intervals. Input is a list "
             "of [start, end] pairs."},
            {"role": "assistant", "content": "```python\ndef merge_intervals(intervals):\n    \"\"\"Merge overlapping "
             "[start, end] intervals; returns a new sorted list.\"\"\"\n    merged = []\n    for start, end in "
             "sorted(intervals):\n        if merged and start <= merged[-1][1]:\n            merged[-1][1] = "
             "max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n"
             "```\n\nSorting by start makes every overlap adjacent, so one pass suffices: O(n log n) time."},
            {"role": "user", "content": "Should [1, 2] and [3, 4] merge?"},
            {"role": "assistant", "content": "Not with this version: it merges only when the next start is at most "
             "the current end, and 3 > 2. To merge touching integer intervals as well, test "
             "`start <= merged[-1][1] + 1`."},
        ], None),
        ("chat_tools_weather", [
            {"role": "user", "content": "Is it warmer in Oslo or in Lisbon right now? Answer in Fahrenheit."},
            {"role": "assistant", "reasoning_content": "I need both cities' weather.",
             "tool_calls": [call("w1", "get_weather", city="Oslo", unit="fahrenheit")]},
            {"role": "tool", "tool_call_id": "w1", "content": json.dumps(
                {"city": "Oslo", "temperature": 28, "unit": "fahrenheit", "conditions": "light snow"})},
            {"role": "assistant", "tool_calls": [call("w2", "get_weather", city="Lisbon", unit="fahrenheit")]},
            {"role": "tool", "tool_call_id": "w2", "content": json.dumps(
                {"city": "Lisbon", "temperature": 59, "unit": "fahrenheit", "conditions": "partly cloudy"})},
            {"role": "assistant", "content": "Lisbon is warmer: 59 °F and partly cloudy, against 28 °F with light "
             "snow in Oslo, a difference of 31 °F."},
        ], [WEATHER]),
        ("chat_tools_calculator", [
            {"role": "system", "content": "Use the calculator for any arithmetic."},
            {"role": "user", "content": "I invest 2,500 euros at 3.4% interest compounded monthly. How much do I "
             "have after 7 years?"},
            {"role": "assistant", "reasoning_content": "Monthly rate 0.034/12, 84 months. Compute with the tool.",
             "content": "I'll compute the compound interest.",
             "tool_calls": [call("c1", "calculator", expression="2500 * (1 + 0.034/12) ** 84")]},
            {"role": "tool", "tool_call_id": "c1", "content": "3168.6538"},
            {"role": "assistant", "content": "After 7 years you would have about **€3,168.65**, that is "
             "€668.65 of interest on the €2,500 you put in."},
        ], [CALCULATOR]),
        ("long_chat_tools_repo", [
            {"role": "system", "content": "You are a coding assistant working in the NInfer repository. Read files "
             "before you answer questions about them."},
            {"role": "user", "content": "What does the public Engine interface look like, how does serving expose "
             "it, and what performance does the project publish? Summarize briefly."},
            {"role": "assistant", "reasoning_content": "Start with the engine header.",
             "content": "Let me look at the Engine header first.",
             "tool_calls": [call("r1", "read_file", path="include/ninfer/engine.h", max_lines=120)]},
            {"role": "tool", "tool_call_id": "r1", "content": engine},
            {"role": "assistant", "reasoning_content": "Now the serving document.",
             "tool_calls": [call("r2", "read_file", path="docs/serving.md", max_lines=160)]},
            {"role": "tool", "tool_call_id": "r2", "content": serving},
            {"role": "assistant", "reasoning_content": "Finally the performance document.",
             "tool_calls": [call("r3", "read_file", path="docs/performance.md", max_lines=140)]},
            {"role": "tool", "tool_call_id": "r3", "content": perf},
            {"role": "assistant", "content": "In short: `include/ninfer/engine.h` declares an opaque `Engine` that "
             "loads one `.ninfer` artifact, accepts generation requests and returns owning host values. The server "
             "translates OpenAI and Anthropic requests onto that same Engine route, and `docs/performance.md` "
             "publishes the measured prefill and decode throughput on the RTX 4090 together with the method used "
             "to measure it."},
        ], [READ_FILE]),
    ]


CHECKPOINT_PROMPTS = [
    ("ckpt_chat", [{"role": "user", "content": "Name three prime numbers greater than 100."}], None),
]


def gutenberg_body(sources: Path, book: int) -> str:
    text = (sources / f"pg{book}.txt").read_text(encoding="utf-8")
    start = text.index("\n", text.index("*** START OF TH")) + 1
    end = text.index("*** END OF TH")
    return text[start:end]


def fetch(sources: Path) -> None:
    sources.mkdir(parents=True, exist_ok=True)
    for book in sorted({src for _, src, _, _ in EXCERPTS if isinstance(src, int)}):
        path = sources / f"pg{book}.txt"
        if not path.exists():
            urllib.request.urlretrieve(f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt", path)


def build(checkpoint: Path, out: Path) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(checkpoint))
    if tok.convert_tokens_to_ids("<|begin_of_text|>") != CFG.bos:
        raise ValueError("tokenizer BOS differs from the config")
    cases = []
    for name, src, offset, n in EXCERPTS:
        if isinstance(src, int):
            body, source, licence = gutenberg_body(out / "sources", src), f"gutenberg:{src}", GUTENBERG.format(id=src)
        else:
            body, source, licence = repo_text(src), f"repo:{REPO_COMMIT}:{src}", REPO.format(path=src)
        # Start the excerpt at a line boundary so it opens on a whole word.
        offset = body.index("\n", offset) + 1 if offset else 0
        ids = tok.encode(body[offset:], add_special_tokens=False)[:n]
        if len(ids) != n:
            raise ValueError(f"{name}: only {len(ids)} tokens from offset {offset}")
        cases.append({"name": name, "kind": name.split("_")[0] if not name.startswith("long_") else name.split("_")[1],
                      "source": source, "char_offset": offset, "licence": licence, "ids": [CFG.bos] + ids})
    for name, messages, tools in chats() + CHECKPOINT_PROMPTS:
        text = tok.apply_chat_template(messages, tools=tools, tokenize=False, current_date=CURRENT_DATE,
                                       add_generation_prompt=name.startswith("ckpt_"))
        ids = tok(text, add_special_tokens=False).input_ids
        if ids[0] != CFG.bos:
            raise ValueError(f"{name}: rendered chat does not start with <|begin_of_text|>")
        cases.append({"name": name, "kind": "chat", "source": "self-written conversation" +
                      (", tool outputs quote repo files" if name == "long_chat_tools_repo" else ""),
                      "licence": SELF, "ids": ids, "text": text})
    cases.append({**{k: v for k, v in cases[0].items() if k != "ids"}, "name": "ckpt_prose",
                  "ids": cases[0]["ids"][:128]})
    for c in cases:
        c["length"] = len(c["ids"])
    return {"checkpoint": str(checkpoint), "chat_template_date": CURRENT_DATE, "cases": cases}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="download missing Gutenberg sources")
    args = parser.parse_args(argv)
    if args.fetch:
        fetch(args.out / "sources")
    corpus = build(args.checkpoint, args.out)
    path = args.out / "corpus.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; the corpus is frozen")
    path.write_text(json.dumps(corpus, ensure_ascii=False, indent=1))
    for c in corpus["cases"]:
        print(f"{c['name']:30s} {c['length']:6d}  {c['source']}")


if __name__ == "__main__":
    main()
