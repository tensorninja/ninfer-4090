// Inkling 2 family frontend against its reference implementations: the tokenizer against HF
// `tokenizers`, the chat template against transformers' Jinja rendering, and the output
// semantics against vLLM's Inkling parser behaviour. The golden fixtures come from
// tools/parity/inkling2_mini/frontend_fixtures.py. The checkpoint's tokenizer resources are
// read from NINFER_INKLING2_CHECKPOINT; without it the test skips.
#include "serve/inkling_tool_call_parser.h"
#include "targets/inkling2/impl/frontend/chat_template.h"
#include "targets/inkling2/impl/frontend/output_session.h"
#include "text/python_json.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"
#include <ninfer/targets/inkling2/frontend.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fi = ninfer::targets::inkling2::frontend_internal;
using Json   = nlohmann::json;
using ninfer::TokenId;

int g_failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK(" #condition ") failed\n";        \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

Json read_fixture(std::string_view name) {
    return Json::parse(read_file(std::filesystem::path(NINFER_SOURCE_DIR) /
                                 "tests/targets/inkling2/fixtures" / name));
}

std::string fnv64(const std::vector<TokenId>& ids) {
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (const TokenId id : ids) {
        const auto value = static_cast<std::uint32_t>(id);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (value >> static_cast<unsigned>(shift)) & 0xFFU;
            hash *= 0x100000001B3ULL;
        }
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

std::string codepoint(std::uint32_t cp) {
    std::string out;
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
}

// frontend_fixtures.unicode_sweep_text
std::string unicode_sweep_text(std::uint32_t begin, std::uint32_t end) {
    std::string out;
    for (std::uint32_t cp = begin; cp < end; ++cp) {
        if (cp >= 0xD800U && cp < 0xE000U) { continue; }
        const std::string c = codepoint(cp);
        out += c + "a" + c + "A" + c + " " + c + "'s" + c + "\n" + c + "1";
    }
    return out;
}

// frontend_fixtures.long_document
std::string long_document(const std::vector<std::string>& corpus) {
    std::string body;
    for (std::size_t i = 0; i < corpus.size(); ++i) {
        if (i != 0) { body += "\n\n"; }
        body += corpus[i];
    }
    std::string cjk;
    for (std::uint32_t i = 0; i < 20000; ++i) { cjk += codepoint(0x4E00U + (i * 7919U) % 20000U); }
    std::string doc;
    for (int i = 0; i < 4; ++i) { doc += body; }
    doc += cjk + std::string(10000, 'a') + std::string(5000, ' ') + "x" + std::string(3000, '!') +
           body;
    return doc;
}

std::vector<TokenId> ids_of(const Json& value) { return value.get<std::vector<TokenId>>(); }

void test_tokenizer(const fi::Tokenizer& tokenizer) {
    const Json fixture = read_fixture("tokenizer_cases.json");
    CHECK(tokenizer.vocab_size() == 200058);
    CHECK(tokenizer.eos_token_ids() == std::vector<TokenId>{200006});
    CHECK(tokenizer.token_id("<|content_model_end_sampling|>") == 200006);
    CHECK(tokenizer.is_special(200054) && !tokenizer.is_special(199997));
    CHECK(!tokenizer.is_valid(200058) && !tokenizer.is_valid(201023));

    std::vector<std::string> corpus;
    for (const Json& item : fixture.at("cases")) {
        const std::string text = item.at("text").get<std::string>();
        corpus.push_back(text);
        const std::vector<TokenId> expected = ids_of(item.at("ids"));
        const std::vector<TokenId> parsed   = tokenizer.encode(text, fi::AddedTokens::Parse);
        if (parsed != expected) {
            std::cerr << "encode mismatch for " << Json(text).dump() << '\n';
            ++g_failures;
        }
        const std::vector<TokenId> literal_expected =
            item.contains("literal_ids") ? ids_of(item.at("literal_ids")) : expected;
        if (tokenizer.encode(text, fi::AddedTokens::Literal) != literal_expected) {
            std::cerr << "literal encode mismatch for " << Json(text).dump() << '\n';
            ++g_failures;
        }
        CHECK(tokenizer.decode(expected) == item.at("decoded").get<std::string>());
        CHECK(tokenizer.decode(expected, true) ==
              item.at("decoded_skip_special").get<std::string>());
    }
    for (const Json& item : fixture.at("decode_cases")) {
        CHECK(tokenizer.decode(ids_of(item.at("ids")), item.at("skip_special").get<bool>()) ==
              item.at("text").get<std::string>());
    }
    for (const Json& chunk : fixture.at("unicode_sweep")) {
        const auto begin               = chunk.at("begin").get<std::uint32_t>();
        const auto end                 = chunk.at("end").get<std::uint32_t>();
        const std::vector<TokenId> ids = tokenizer.encode(unicode_sweep_text(begin, end));
        if (ids.size() != chunk.at("count").get<std::size_t>() ||
            fnv64(ids) != chunk.at("fnv64").get<std::string>()) {
            std::cerr << "unicode sweep mismatch in [" << std::hex << begin << ", " << end
                      << std::dec << ")\n";
            ++g_failures;
        }
    }
    const std::string doc              = long_document(corpus);
    const auto started                 = std::chrono::steady_clock::now();
    const std::vector<TokenId> doc_ids = tokenizer.encode(doc);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    CHECK(doc_ids.size() == fixture.at("long_document").at("count").get<std::size_t>());
    CHECK(fnv64(doc_ids) == fixture.at("long_document").at("fnv64").get<std::string>());
    CHECK(tokenizer.decode(doc_ids) == doc);
    std::cout << "long document: " << doc.size() << " bytes, " << doc_ids.size() << " tokens, "
              << seconds * 1e3 << " ms\n";
}

// json.dumps(json.loads(input), ensure_ascii=False), recorded from CPython.
void test_python_json() {
    const std::pair<std::string_view, std::string_view> cases[] = {
        {R"({"a":1,"b":2,"a":3})", R"({"a": 3, "b": 2})"},
        {"NaN", "NaN"},
        {"-Infinity", "-Infinity"},
        {"-0", "0"},
        {R"("\ud83d\ude00")", "\"\xF0\x9F\x98\x80\""},
        {"1E400", "Infinity"},
        {"1e-400", "0.0"},
        {"-1e-400", "-0.0"},
        {"123456789012345678901234567890", "123456789012345678901234567890"},
        {"1.0", "1.0"},
        {"1e22", "1e+22"},
        {"123456789.123456789", "123456789.12345679"},
        {"5e-324", "5e-324"},
        {"0.0001", "0.0001"},
        {"0.00001", "1e-05"},
        {"1e16", "1e+16"},
        {"999999999999999.9", "999999999999999.9"},
        {R"([1,{"z":[],"a":{}}])", R"([1, {"z": [], "a": {}}])"},
        {R"("\u00e9\/\t\u001f\u007f")", "\"\xC3\xA9/\\t\\u001f\x7F\""},
    };
    for (const auto& [input, expected] : cases) {
        if (ninfer::text::pyjson::dumps(ninfer::text::pyjson::parse(input)) != expected) {
            std::cerr << "python json mismatch for " << input << '\n';
            ++g_failures;
        }
    }
    for (const std::string_view invalid :
         {"", "01", "1.", "[1,]", "{\"a\" 1}", "\"\x01\"", "\"\\ud800\"", "[1] x", "tru"}) {
        bool threw = false;
        try {
            (void)ninfer::text::pyjson::parse(invalid);
        } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
}

fi::ChatMessage chat_message(const Json& item) {
    fi::ChatMessage message;
    message.role = item.at("role").get<std::string>();
    if (item.contains("name")) { message.name = item.at("name").get<std::string>(); }
    if (item.contains("reasoning_content")) {
        message.reasoning_content = item.at("reasoning_content").get<std::string>();
    }
    if (item.contains("tool_call_id")) {
        message.tool_call_id = item.at("tool_call_id").get<std::string>();
    }
    const Json content = item.value("content", Json());
    if (content.is_string()) {
        message.form    = fi::ContentForm::String;
        message.content = content.get<std::string>();
    } else if (content.is_array()) {
        message.form = fi::ContentForm::Parts;
        for (const Json& part : content) {
            if (part.is_string()) {
                message.parts.push_back({.kind = fi::ChatPartKind::Text, .text = part});
                continue;
            }
            const std::string type = part.value("type", std::string("text"));
            if (type == "text" || type == "input_text") {
                const Json text = part.value("text", Json());
                message.parts.push_back({.kind = fi::ChatPartKind::Text,
                                         .text = text.is_string() ? text.get<std::string>() : ""});
            } else {
                message.parts.push_back({.kind = fi::ChatPartKind::Image, .text = {}});
            }
        }
    }
    for (const Json& call : item.value("tool_calls", Json::array())) {
        message.tool_calls.push_back(
            {.id             = call.value("id", std::string()),
             .name           = call.at("function").at("name").get<std::string>(),
             .arguments_json = call.at("function").at("arguments_json").get<std::string>()});
    }
    return message;
}

fi::RenderedChat render_case(const fi::ChatTemplate& chat_template, const Json& item) {
    std::vector<fi::ChatMessage> messages;
    for (const Json& message : item.at("messages")) { messages.push_back(chat_message(message)); }
    fi::ChatRenderOptions options;
    options.tool_jsons = item.at("tools").get<std::vector<std::string>>();
    if (item.contains("reasoning_effort")) {
        const Json& effort       = item.at("reasoning_effort");
        options.reasoning_effort = effort.is_string()
                                       ? fi::named_reasoning_effort(effort.get<std::string>())
                                       : effort.get<double>();
    }
    const auto counts = item.at("image_token_counts").get<std::vector<std::uint32_t>>();
    return chat_template.render(messages, options, counts);
}

void test_chat_template(const fi::ChatTemplate& chat_template) {
    const Json fixture = read_fixture("chat_template_cases.json");
    for (const Json& item : fixture.at("cases")) {
        const std::string name = item.at("name").get<std::string>();
        fi::RenderedChat rendered;
        try {
            rendered = render_case(chat_template, item);
        } catch (const std::exception& error) {
            std::cerr << "chat case " << name << " threw: " << error.what() << '\n';
            ++g_failures;
            continue;
        }
        if (rendered.text != item.at("text").get<std::string>()) {
            std::cerr << "chat case " << name << " text differs:\n  got  "
                      << Json(rendered.text).dump() << "\n  want " << item.at("text").dump()
                      << '\n';
            ++g_failures;
        }
        if (rendered.token_ids != ids_of(item.at("ids"))) {
            std::cerr << "chat case " << name << " token ids differ\n";
            ++g_failures;
        }
        // Boundaries are increasing, and each one cuts the text and the tokens consistently.
        std::size_t last_byte = 0;
        for (const fi::ChatBoundary& boundary : rendered.boundaries) {
            CHECK(boundary.byte_offset >= last_byte);
            last_byte = boundary.byte_offset;
        }
        CHECK(!rendered.boundaries.empty() &&
              rendered.boundaries.back().byte_offset == rendered.text.size() &&
              rendered.boundaries.back().token_offset == rendered.token_ids.size());
        const auto counts = item.at("image_token_counts").get<std::vector<std::uint32_t>>();
        CHECK(rendered.images.size() == counts.size());
        for (std::size_t index = 0; index < rendered.images.size(); ++index) {
            const fi::RenderedImage& image = rendered.images[index];
            CHECK(rendered.token_ids[image.marker] == 200005);
            CHECK(image.first_pad == image.marker + 1 && image.pad_tokens == counts[index]);
        }
    }
    for (const Json& item : fixture.at("errors")) {
        const std::string name = item.at("name").get<std::string>();
        std::string message;
        try {
            (void)render_case(chat_template, item);
        } catch (const std::invalid_argument& error) { message = error.what(); }
        if (message != item.at("error").get<std::string>()) {
            std::cerr << "chat error case " << name << ": got '" << message << "'\n";
            ++g_failures;
        }
    }
    std::cout << "chat template: " << fixture.at("cases").size() << " cases, "
              << fixture.at("errors").size() << " error cases\n";
}

struct Collected {
    std::string reasoning;
    std::string content;
    ninfer::FinishReason finish = ninfer::FinishReason::None;
    std::uint32_t accepted      = 0;
    // Index of the round in which each byte of content was published.
    std::vector<std::size_t> content_round;
    // With scored rounds, every released entry in delta order, the round that released it, and
    // whether every entry rode a delta of its own channel.
    std::vector<ninfer::TokenLogprob> entries;
    std::vector<std::size_t> entry_round;
    bool entry_channels = true;
};

void collect(Collected& into, const fi::PublishedOutput& published, std::size_t round) {
    for (const ninfer::OutputDelta& delta : published) {
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            into.reasoning += delta.text;
        } else {
            into.content += delta.text;
            into.content_round.insert(into.content_round.end(), delta.text.size(), round);
        }
        for (const ninfer::TokenLogprob& entry : delta.logprobs) {
            into.entry_channels = into.entry_channels && entry.channel == delta.channel;
            into.entries.push_back(entry);
            into.entry_round.push_back(round);
        }
    }
}

// The scores of output token `index`: its log probability is -(index + 1), so an entry names the
// token it scores, and its one alternative is EOS.
constexpr TokenId kEos = 200006;

ninfer::ops::LogprobRecord score_of(std::size_t index) {
    ninfer::ops::LogprobRecord record{};
    record.lp  = -static_cast<float>(index + 1);
    record.lse = 0.0F;
    std::fill(std::begin(record.top_id), std::end(record.top_id), -1);
    std::fill(std::begin(record.top_lp), std::end(record.top_lp),
              -std::numeric_limits<float>::infinity());
    record.top_id[0] = kEos;
    record.top_lp[0] = -0.5F;
    return record;
}

std::size_t scored_index(const ninfer::TokenLogprob& entry) {
    return static_cast<std::size_t>(-entry.logprob) - 1;
}

// Feeds `ids` in rounds of the given sizes; the remaining budget is exactly the input, so the
// last round ends with OutputLimit unless a stop decides first. `scored` previews each round with
// its tokens' records.
Collected run_session(const std::shared_ptr<const fi::Tokenizer>& tokenizer,
                      const std::vector<TokenId>& ids, const std::vector<std::size_t>& rounds,
                      ninfer::StopPolicy caller = {}, ninfer::OutputOptions output = {},
                      bool scored = false) {
    fi::OutputSession session(tokenizer, fi::merge_stop_policy(*tokenizer, caller), output);
    std::vector<ninfer::ops::LogprobRecord> records;
    for (std::size_t index = 0; scored && index < ids.size(); ++index) {
        records.push_back(score_of(index));
    }
    Collected collected;
    std::size_t at = 0;
    for (std::size_t round = 0; round < rounds.size() && at < ids.size(); ++round) {
        const std::size_t size = std::min(rounds[round], ids.size() - at);
        const auto decision    = session.preview(
            std::span<const TokenId>(ids).subspan(at, size),
            scored ? std::span<const ninfer::ops::LogprobRecord>(records).subspan(at, size)
                   : std::span<const ninfer::ops::LogprobRecord>(),
            static_cast<std::uint32_t>(ids.size() - at), ninfer::FinishReason::OutputLimit);
        collect(collected, session.commit_preview(), round);
        collected.accepted += decision.accepted_tokens;
        at += size;
        if (decision.finish_reason != ninfer::FinishReason::None) {
            collected.finish = decision.finish_reason;
            break;
        }
    }
    return collected;
}

Collected run_tokenwise(const std::shared_ptr<const fi::Tokenizer>& tokenizer,
                        const std::vector<TokenId>& ids, ninfer::StopPolicy caller = {},
                        ninfer::OutputOptions output = {}, bool scored = false) {
    return run_session(tokenizer, ids, std::vector<std::size_t>(ids.size(), 1), std::move(caller),
                       output, scored);
}

// The entries of a scored run: in token order, each on a delta of its channel, scoring its own
// token with its bytes and alternative, released no earlier than the round that published the end
// of its text. Per channel their non-empty ranges tile the published text in order: no gaps, and
// overlap only where tokens share a code point.
bool entries_valid(const fi::Tokenizer& tokenizer, const std::vector<TokenId>& ids,
                   const Collected& got) {
    if (!got.entry_channels) { return false; }
    std::array<std::uint64_t, 2> covered{};
    std::array<std::uint64_t, 2> last_begin{};
    std::size_t next = 0;
    for (std::size_t at = 0; at < got.entries.size(); ++at) {
        const ninfer::TokenLogprob& entry = got.entries[at];
        const std::size_t index           = scored_index(entry);
        if (index < next || index >= ids.size() || entry.id != ids[index] ||
            entry.bytes != tokenizer.token_bytes(entry.id) || entry.top.size() != 1 ||
            entry.top[0].id != kEos || entry.top[0].bytes != tokenizer.token_bytes(kEos) ||
            entry.top[0].logprob != -0.5F) {
            return false;
        }
        next                 = index + 1;
        const bool reasoning = entry.channel == ninfer::OutputChannel::Reasoning;
        const std::size_t c  = reasoning ? 0 : 1;
        const std::size_t text = reasoning ? got.reasoning.size() : got.content.size();
        if (entry.text_end <= entry.text_begin || entry.text_end > text ||
            entry.text_begin > covered[c] ||
            entry.text_begin < last_begin[c] || entry.text_end < covered[c]) {
            return false;
        }
        if (!reasoning && got.entry_round[at] < got.content_round[entry.text_end - 1]) {
            return false;
        }
        last_begin[c] = entry.text_begin;
        covered[c]    = entry.text_end;
    }
    return covered[0] == got.reasoning.size() && covered[1] == got.content.size();
}

bool same_entries(const Collected& a, const Collected& b) {
    if (a.entries.size() != b.entries.size()) { return false; }
    for (std::size_t index = 0; index < a.entries.size(); ++index) {
        const ninfer::TokenLogprob& x = a.entries[index];
        const ninfer::TokenLogprob& y = b.entries[index];
        if (x.id != y.id || x.logprob != y.logprob || x.channel != y.channel ||
            x.text_begin != y.text_begin || x.text_end != y.text_end) {
            return false;
        }
    }
    return true;
}

TokenId byte_token(const fi::Tokenizer& tokenizer, unsigned char byte) {
    const std::string wanted(1, static_cast<char>(byte));
    for (TokenId id = 0; id < 199998; ++id) {
        if (tokenizer.token_bytes(id) == wanted) { return id; }
    }
    throw std::runtime_error("no single-byte token");
}

void test_output_session(const std::shared_ptr<const fi::Tokenizer>& tokenizer,
                         std::string_view generation_json) {
    using ninfer::FinishReason;
    const auto encode = [&](std::string_view text) { return tokenizer->encode(text); };
    std::size_t cases = 0;
    const auto expect = [&](std::string_view name, const Collected& got, std::string_view reasoning,
                            std::string_view content, FinishReason finish) {
        ++cases;
        if (got.reasoning != reasoning || got.content != content || got.finish != finish) {
            std::cerr << "output case " << name << ": reasoning " << Json(got.reasoning).dump()
                      << " content " << Json(got.content).dump() << " finish "
                      << static_cast<int>(got.finish) << '\n';
            ++g_failures;
        }
    };
    // Every way of splitting the output into two rounds, and one token per round, publishes the
    // same channels as a single round.
    // Scored, every split also publishes the same text and valid entries, the same in every split.
    const auto expect_scored = [&](std::string_view name, const std::vector<TokenId>& ids,
                                   const Collected& got, const Collected& whole,
                                   std::string_view reasoning, std::string_view content,
                                   FinishReason finish) {
        expect(name, got, reasoning, content, finish);
        if (!entries_valid(*tokenizer, ids, got) || !same_entries(got, whole)) {
            std::cerr << "output case " << name << ": invalid or split-dependent logprobs\n";
            ++g_failures;
        }
    };
    const auto expect_all_splits = [&](std::string_view name, const std::vector<TokenId>& ids,
                                       std::string_view reasoning, std::string_view content,
                                       FinishReason finish, ninfer::StopPolicy caller = {}) {
        expect(name, run_session(tokenizer, ids, {ids.size()}, caller), reasoning, content, finish);
        expect(name, run_tokenwise(tokenizer, ids, caller), reasoning, content, finish);
        for (std::size_t split = 1; split < ids.size(); ++split) {
            expect(name, run_session(tokenizer, ids, {split, ids.size() - split}, caller),
                   reasoning, content, finish);
        }
        const Collected whole = run_session(tokenizer, ids, {ids.size()}, caller, {}, true);
        expect_scored(name, ids, whole, whole, reasoning, content, finish);
        expect_scored(name, ids, run_tokenwise(tokenizer, ids, caller, {}, true), whole, reasoning,
                      content, finish);
        for (std::size_t split = 1; split < ids.size(); ++split) {
            expect_scored(name, ids,
                          run_session(tokenizer, ids, {split, ids.size() - split}, caller, {},
                                      true),
                          whole, reasoning, content, finish);
        }
    };

    const std::string call = R"({"name":"get_weather","args":{"city":"SF"}})";
    expect_all_splits("reasoning then text",
                      encode("<|message_model|><|content_thinking|>Let me think 🤔 about it"
                             "<|end_message|><|message_model|><|content_text|>Hello 世界!"
                             "<|end_message|><|content_model_end_sampling|>"),
                      "Let me think 🤔 about it", "Hello 世界!", FinishReason::StopToken);
    expect_all_splits("tool call drops the author header",
                      encode("<|message_model|><|content_thinking|>need weather<|end_message|>"
                             "<|message_model|>get_weather<|content_invoke_tool_json|>" +
                             call + "<|end_message|><|content_model_end_sampling|>"),
                      "need weather",
                      std::string(fi::kToolCallOpen) + call + std::string(fi::kToolCallClose),
                      FinishReason::StopToken);
    expect_all_splits("bare header closed by a block end",
                      encode("<|message_model|>bare words<|end_message|>tail"), "",
                      "bare wordstail", FinishReason::OutputLimit);
    expect_all_splits("header held to the end of output",
                      encode("<|message_model|>unfinished header"), "", "unfinished header",
                      FinishReason::OutputLimit);
    expect_all_splits("tool text and tool error are visible text",
                      encode("<|message_model|><|content_invoke_tool_text|>raw call"
                             "<|end_message|><|message_model|><|content_tool_error|>oops"
                             "<|end_message|>"),
                      "", "raw calloops", FinishReason::OutputLimit);
    expect_all_splits("content kinds without a message start",
                      encode("<|content_thinking|>r<|end_message|><|content_text|>c"
                             "<|content_model_end_sampling|>"),
                      "r", "c", FinishReason::StopToken);
    expect_all_splits("non-framing added tokens are text",
                      encode("<|message_model|><|content_text|>a<|content_xml|>b"
                             "<|message_model|>c<|end_message|>"),
                      "", "a<|content_xml|>b<|message_model|>c", FinishReason::OutputLimit);
    expect_all_splits("reasoning cut by the budget",
                      encode("<|message_model|><|content_thinking|>still thinking"),
                      "still thinking", "", FinishReason::OutputLimit);

    // EOS is the model's default stop token and is never published unless asked for.
    {
        const std::vector<TokenId> ids =
            encode("<|message_model|><|content_text|>done<|content_model_end_sampling|>more");
        const Collected stopped = run_tokenwise(tokenizer, ids);
        expect("eos stop", stopped, "", "done", FinishReason::StopToken);
        CHECK(stopped.accepted ==
              std::find(ids.begin(), ids.end(), TokenId{200006}) - ids.begin() + 1);
        ninfer::StopPolicy no_defaults;
        no_defaults.include_model_defaults = false;
        expect("eos without model defaults", run_tokenwise(tokenizer, ids, no_defaults), "",
               "donemore", FinishReason::OutputLimit);
        ninfer::StopPolicy published;
        published.publish_stop_token = true;
        expect("published eos is a block end", run_tokenwise(tokenizer, ids, published), "", "done",
               FinishReason::StopToken);
        expect("raw", run_tokenwise(tokenizer, ids, {}, {.raw = true}), "",
               "<|message_model|><|content_text|>done<|content_model_end_sampling|>",
               FinishReason::StopToken);
        CHECK(fi::merge_stop_policy(*tokenizer, {}).token_ids == std::vector<TokenId>{200006});
    }

    // A code point split across byte tokens is published only once complete; a framing token
    // inside it ends the run with one U+FFFD.
    {
        const TokenId text                  = tokenizer->token_id("<|content_text|>");
        const TokenId end                   = tokenizer->token_id("<|end_message|>");
        const std::vector<TokenId> flamingo = {text,
                                               byte_token(*tokenizer, 0xF0),
                                               byte_token(*tokenizer, 0x9F),
                                               byte_token(*tokenizer, 0xA6),
                                               byte_token(*tokenizer, 0xA9),
                                               end};
        const Collected whole               = run_tokenwise(tokenizer, flamingo);
        expect("utf8 split", whole, "", "🦩", FinishReason::OutputLimit);
        CHECK(whole.content_round == std::vector<std::size_t>(4, 4));
        const std::vector<TokenId> cut = {text, flamingo[1], flamingo[2], end};
        expect("utf8 cut by a block end", run_tokenwise(tokenizer, cut), "", "\xEF\xBF\xBD",
               FinishReason::OutputLimit);
        const std::vector<TokenId> tail = {text, flamingo[1], flamingo[2]};
        expect("utf8 cut by the end of output", run_tokenwise(tokenizer, tail), "", "\xEF\xBF\xBD",
               FinishReason::OutputLimit);
    }

    // Stop strings match within their channel's published text, across token boundaries.
    {
        ninfer::StopPolicy stop;
        stop.strings.push_back({.text = "STOP"});
        const std::vector<TokenId> ids = encode(
            "<|content_thinking|>no STOP here<|end_message|><|content_text|>keep ST then STOP!");
        expect_all_splits("content stop string", ids, "no STOP here", "keep ST then ",
                          FinishReason::StopString, stop);
        stop.strings.front().include_in_output = true;
        expect_all_splits("included stop string", ids, "no STOP here", "keep ST then STOP",
                          FinishReason::StopString, stop);
        ninfer::StopPolicy reasoning_stop;
        reasoning_stop.strings.push_back(
            {.text = "STOP", .channel = ninfer::OutputChannel::Reasoning});
        expect_all_splits("reasoning stop string", ids, "no ", "", FinishReason::StopString,
                          reasoning_stop);
        ninfer::StopPolicy partial;
        partial.strings.push_back({.text = "ST!"});
        expect_all_splits("partial stop string released", ids, "no STOP here", "keep ST then STOP!",
                          FinishReason::OutputLimit, partial);
    }

    // A stop that lands mid-round accepts only the tokens through it.
    {
        const std::vector<TokenId> ids =
            encode("<|content_text|>a<|content_model_end_sampling|>b c d");
        fi::OutputSession session(tokenizer, fi::merge_stop_policy(*tokenizer, {}), {});
        const auto decision = session.preview(ids, static_cast<std::uint32_t>(ids.size() + 8),
                                              FinishReason::OutputLimit);
        CHECK(decision.accepted_tokens == 3 && decision.finish_reason == FinishReason::StopToken);
        (void)session.commit_preview();
        bool threw = false;
        try {
            (void)session.preview(ids, 100, FinishReason::OutputLimit);
        } catch (const std::logic_error&) { threw = true; }
        CHECK(threw);
    }

    // Reasoning tokens cover <|content_thinking|> through its <|end_message|>.
    {
        const std::vector<TokenId> ids =
            encode("<|message_model|><|content_thinking|>abc<|end_message|><|content_text|>x");
        fi::OutputSession session(tokenizer, fi::merge_stop_policy(*tokenizer, {}), {});
        (void)session.preview(ids, static_cast<std::uint32_t>(ids.size() + 1),
                              FinishReason::OutputLimit);
        (void)session.commit_preview();
        CHECK(session.reasoning_tokens() == ids.size() - 3);
        const auto terminal = session.preview_terminal(FinishReason::Cancelled);
        CHECK(terminal.accepted_tokens == 0 && terminal.finish_reason == FinishReason::Cancelled);
        Collected tail;
        collect(tail, session.commit_preview(), 0);
        CHECK(tail.content.empty() && tail.reasoning.empty());
    }

    // Content deltas published token by token parse into the calls the model wrote.
    {
        const std::vector<TokenId> ids =
            encode("<|message_model|><|content_thinking|>weather?<|end_message|>"
                   "<|message_model|><|content_text|>Checking 🦩.<|end_message|>"
                   "<|message_model|>get_weather<|content_invoke_tool_json|>"
                   R"({"name":"get_weather","args":{"city":"Zürich","days":2}})"
                   "<|end_message|><|message_model|>t<|content_invoke_tool_json|>"
                   R"({"name":"t","args":{}})"
                   "<|end_message|><|content_model_end_sampling|>");
        fi::OutputSession session(tokenizer, fi::merge_stop_policy(*tokenizer, {}), {});
        ninfer::serve::InklingToolCallStream stream(64);
        std::string reasoning;
        for (std::size_t index = 0; index < ids.size(); ++index) {
            const auto decision = session.preview(std::span<const TokenId>(ids).subspan(index, 1),
                                                  static_cast<std::uint32_t>(ids.size() - index),
                                                  FinishReason::OutputLimit);
            for (const ninfer::OutputDelta& delta : session.commit_preview()) {
                if (delta.channel == ninfer::OutputChannel::Content) {
                    stream.feed(delta.text);
                } else {
                    reasoning += delta.text;
                }
            }
            if (decision.finish_reason != FinishReason::None) { break; }
        }
        const ninfer::serve::ToolCallStreamResult result = stream.finish();
        ++cases;
        CHECK(reasoning == "weather?" && result.content == "Checking 🦩." &&
              result.discarded_bytes == 0);
        CHECK(result.tool_calls.size() == 2 &&
              ninfer::serve::tool_calls_completed(result.tool_calls));
        if (result.tool_calls.size() == 2) {
            CHECK(result.tool_calls[0].name == "get_weather" &&
                  result.tool_calls[0].arguments_json == R"({"city":"Zürich","days":2})");
            CHECK(result.tool_calls[1].name == "t" && result.tool_calls[1].arguments_json == "{}");
        }
    }

    // Scored: framing tokens, a dropped author header and an unpublished stop token have no entry;
    // a tool block's tokens score the content text serving's tool parser moves into the call.
    {
        const std::vector<TokenId> ids =
            encode("<|message_model|><|content_thinking|>need weather<|end_message|>"
                   "<|message_model|>get_weather<|content_invoke_tool_json|>" +
                   call + "<|end_message|><|content_model_end_sampling|>");
        const Collected got = run_tokenwise(tokenizer, ids, {}, {}, true);
        std::vector<const ninfer::TokenLogprob*> entry(ids.size(), nullptr);
        for (const ninfer::TokenLogprob& value : got.entries) { entry[scored_index(value)] = &value; }
        const TokenId model_start = tokenizer->token_id("<|message_model|>");
        const TokenId end_message = tokenizer->token_id(fi::kToolCallClose);
        const auto open = static_cast<std::size_t>(
            std::find(ids.begin(), ids.end(), tokenizer->token_id(fi::kToolCallOpen)) -
            ids.begin());
        const auto header = static_cast<std::size_t>(
            std::find(ids.rbegin(), ids.rend(), model_start).base() - ids.begin());
        ++cases;
        CHECK(entries_valid(*tokenizer, ids, got) && open < ids.size() && header < open);
        for (std::size_t index = 0; index + 2 < ids.size() && open < ids.size(); ++index) {
            const bool framing = tokenizer->is_added(ids[index]) && index != open &&
                                 !(ids[index] == end_message && index > open);
            const bool dropped = index >= header && index < open;
            CHECK((entry[index] == nullptr) == (framing || dropped));
        }
        CHECK(entry.back() == nullptr); // the unpublished EOS
        if (open < ids.size() && entry[open] != nullptr) {
            CHECK(entry[open]->channel == ninfer::OutputChannel::Content &&
                  entry[open]->text_begin == 0 && entry[open]->text_end == fi::kToolCallOpen.size());
        }
        const ninfer::TokenLogprob* close = entry[ids.size() - 2];
        CHECK(close != nullptr && close->text_end == got.content.size() &&
              close->text_begin == got.content.size() - fi::kToolCallClose.size());
    }

    // Scored byte tokens of one code point are released together with the code point as their
    // shared range; a framing token that cuts one leaves the U+FFFD to the tokens it replaced.
    {
        const TokenId text                  = tokenizer->token_id("<|content_text|>");
        const TokenId end                   = tokenizer->token_id("<|end_message|>");
        const std::vector<TokenId> flamingo = {text,
                                               byte_token(*tokenizer, 0xF0),
                                               byte_token(*tokenizer, 0x9F),
                                               byte_token(*tokenizer, 0xA6),
                                               byte_token(*tokenizer, 0xA9),
                                               end};
        const Collected whole = run_tokenwise(tokenizer, flamingo, {}, {}, true);
        ++cases;
        CHECK(whole.entries.size() == 4 && whole.entry_round == std::vector<std::size_t>(4, 4));
        for (std::size_t index = 0; index < whole.entries.size(); ++index) {
            CHECK(scored_index(whole.entries[index]) == index + 1 &&
                  whole.entries[index].text_begin == 0 && whole.entries[index].text_end == 4);
        }
        const std::vector<TokenId> cut = {text, flamingo[1], flamingo[2], end};
        const Collected replaced       = run_tokenwise(tokenizer, cut, {}, {}, true);
        CHECK(replaced.entries.size() == 2 && entries_valid(*tokenizer, cut, replaced));
    }

    const ninfer::ModelSamplingDefaults defaults = fi::sampling_defaults(generation_json);
    for (const ninfer::SamplingPreset& preset : {defaults.thinking, defaults.non_thinking}) {
        CHECK(preset.temperature == 1.0F && preset.top_k == 0 && preset.top_p == 1.0F &&
              preset.min_p == 0.0F);
    }
    CHECK(fi::sampling_defaults(R"({"do_sample":false,"temperature":0.6})").thinking.temperature ==
          0.0F);
    std::cout << "output session: " << cases << " checks\n";
}

} // namespace

int main() {
    test_python_json();
    const char* dir = std::getenv("NINFER_INKLING2_CHECKPOINT");
    if (dir == nullptr) {
        std::cout << "skip: NINFER_INKLING2_CHECKPOINT is not set\n";
        return g_failures == 0 ? 77 : 1;
    }
    const std::filesystem::path root(dir);
    const std::string tokenizer_json  = read_file(root / "tokenizer.json");
    const std::string tokenizer_cfg   = read_file(root / "tokenizer_config.json");
    const std::string generation_json = read_file(root / "generation_config.json");
    const auto started                = std::chrono::steady_clock::now();
    const auto tokenizer              = std::make_shared<const fi::Tokenizer>(
        fi::TokenizerResources{tokenizer_json, tokenizer_cfg, generation_json});
    std::cout << "tokenizer load: "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
              << " s\n";

    test_tokenizer(*tokenizer);
    const fi::ChatTemplate chat_template =
        fi::ChatTemplate::resolve(read_file(root / "chat_template.jinja"), tokenizer);
    test_chat_template(chat_template);
    // A single media-only turn, with transparent pixels spanning several checker tiles and a
    // partial trailing cell. Re-encoding the same visible pixels must preserve identity.
    using namespace ninfer::targets::inkling2;
    FrontendResources resources{.chat_template_jinja = read_file(root / "chat_template.jinja")};
    auto frontend = make_frontend(resources, tokenizer, {.vision = true, .vision_max_tokens = 2});
    ninfer::PromptInput input;
    input.messages.push_back({.role = "user", .parts = {{.kind = ninfer::MessagePartKind::Media}}});
    auto& bytes = input.messages.front().parts.front().media.bytes;
    // PNG for 41 x 1 transparent RGBA pixels.
    bytes = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0,    0,    0,    0x0d, 0x49, 0x48,
             0x44, 0x52, 0,    0,    0,    0x29, 0,    0,    0,    1,    8,    6,    0,    0,
             0,    0x43, 0x9f, 0x87, 0xad, 0,    0,    0,    0x0c, 0x49, 0x44, 0x41, 0x54, 0x78,
             0x9c, 0x63, 0x60, 0x18, 2,    0,    0,    0,    0xa5, 0,    1,    0x4d, 0x31, 0xd8,
             0xeb, 0,    0,    0,    0,    0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
    const auto transparent = frontend.prepare(input);
    CHECK(frontend.prompt_capabilities().media_input);
    CHECK(!make_frontend(resources, tokenizer).prompt_capabilities().media_input);
    CHECK(transparent.media.size() == 1 && transparent.summary().has_media);
    const auto first = transparent.media.at(0).first_pad;
    CHECK(transparent.token_ids.at(first - 1) == 200005 &&
          transparent.token_ids.at(first) == 200054 &&
          transparent.token_ids.at(first + 1) == 200054 &&
          transparent.token_ids.at(first + 2) != 200054);
    CHECK(frontend.count_tokens(input) == transparent.token_ids.size());
    const std::string ppm = "P6\n41 1\n255\n";
    bytes.assign(ppm.begin(), ppm.end());
    for (int x = 0; x < 41; ++x) { bytes.insert(bytes.end(), 3, x / 8 % 2 == 0 ? 204 : 153); }
    CHECK(frontend.prepare(input).media == transparent.media);
    --bytes.back();
    CHECK(frontend.prepare(input).media != transparent.media);
    test_output_session(tokenizer, generation_json);

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
