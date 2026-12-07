"""Generate tests/text/fixtures/qwen4_tokenize_segment.json from the Qwen4 reference tokenizer.

Usage: python qwen4_tokenize_segment.py <Qwen4 checkpoint dir> <Qwen3.8 tokenizer dir> <out.json>

Needs tiktoken, tokenizers and transformers. The checkpoint directory supplies
tokenization_qwen4.py, encoding_qwen4.py, tokenizer_config.json and tiktoken.model.

Also checks that the tiktoken ranks equal the Qwen3.8 tokenizer.json byte-level vocab, which is
what lets the C++ test drive the hoisted BPE with that vocab and a null normalizer.
"""
import importlib
import json
import pathlib
import shutil
import sys
import tempfile
import unicodedata

from tiktoken.load import load_tiktoken_bpe
from tokenizers import AddedToken

q4_dir, q38_dir, out_path = sys.argv[1:4]

# Import the reference module as a package (it imports .encoding_qwen4) without AutoTokenizer,
# whose remote-code import check also demands xgrammar.
package_root = pathlib.Path(tempfile.mkdtemp())
(package_root / "q4ref").mkdir()
(package_root / "q4ref" / "__init__.py").write_text("")
for name in ("tokenization_qwen4.py", "encoding_qwen4.py"):
    shutil.copy(f"{q4_dir}/{name}", package_root / "q4ref" / name)
sys.path.insert(0, str(package_root))
reference = importlib.import_module("q4ref.tokenization_qwen4")
config = json.load(open(f"{q4_dir}/tokenizer_config.json", encoding="utf-8"))
tok = reference.Qwen4Tokenizer(
    vocab_file=f"{q4_dir}/tiktoken.model",
    eos_token=config["eos_token"],
    pad_token=config["pad_token"],
    additional_special_tokens=config["additional_special_tokens"],
    added_tokens_decoder={int(k): AddedToken(**v) for k, v in config["added_tokens_decoder"].items()},
)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(
        range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


b2u = bytes_to_unicode()
ranks = load_tiktoken_bpe(f"{q4_dir}/tiktoken.model")
vocab = json.load(open(f"{q38_dir}/tokenizer.json", encoding="utf-8"))["model"]["vocab"]
mapped = {"".join(b2u[b] for b in token): rank for token, rank in ranks.items()}
if mapped != vocab:
    missing = sum(1 for k in mapped if vocab.get(k) != mapped[k])
    sys.exit(f"tiktoken ranks differ from the Qwen3.8 vocab ({missing} entries)")

corpus = [
    "<|im_start|>user\nHello, world!<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nLet me think about this.\n</think>\n\nThe answer is 42.",
    "a<|im_end|>b<|endoftext|>c<think>d</think>e",
    "<|im_start<|im_end|>|>",
    "<thinking><think></think></thinking>",
    "<|vision_start|><|image_pad|><|image_pad|><|vision_end|> describe it",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "你好，世界！今天天气很好。我们去公园散步吧。",
    "日本語のテキストとカタカナ、ひらがな、漢字が混在しています。",
    "한국어 문장입니다. 띄어쓰기도 포함됩니다.",
    "مرحبا بالعالم، هذا نص عربي.",
    "नमस्ते दुनिया, यह हिंदी पाठ है।",
    "Привет, мир! Это русский текст с числами 1234567.",
    "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ",
    "Emoji 👩‍👩‍👧‍👦 and flags 🇫🇷🇯🇵 and ZWJ 🧑🏽‍💻.",
    "Cafe\u0301 vs Café, nai\u0308ve vs naïve, A\u030a vs Å.",
    "Tie\u0302\u0301ng Vie\u0323\u0302t co\u0301 da\u0302\u0301u.",
    "\u1100\u1161\u11a8 decomposed hangul and \u0915\u093c\u093f devanagari nukta.",
    "Z\u0351\u0352\u0353a\u0354\u0355l\u0356\u0357g\u0358o\u0359 stacked marks",
    "I'LL SAY IT'S FINE, we'RE ok, they'd've gone.",
    "  leading spaces\ttabs\t\tand trailing   \n\n\nmultiple newlines\r\nCRLF\r\n",
    "numbers 3.14159 1,000,000 0x1F 2026-12-07 12345678901234567890",
    "def f(x):\n    return x ** 2  # comment\n\n\nclass A:\n\tpass\n",
    "",
    " ",
    "\n",
    "\u00a0non-breaking\u2003em-space\u200bzero-width",
]
cases = []
for text in corpus:
    cases.append({
        "text": text,
        "plain": tok.tokenize_segment(text, allow_special=False),
        "special": tok.tokenize_segment(text, allow_special=True),
    })
nfc_changed = sum(1 for t in corpus if unicodedata.normalize("NFC", t) != t)
json.dump({"source": "tokenization_qwen4.py tokenize_segment", "cases": cases}, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(cases)} cases ({nfc_changed} change under NFC), vocab matches Qwen3.8")
