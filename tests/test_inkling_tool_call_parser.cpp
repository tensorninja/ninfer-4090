// InklingToolCallStream against the block grammar of vLLM's Inkling parser. Every case is fed
// whole, split once at every byte, one byte at a time, and at random byte cuts; every split must
// reproduce the whole-feed result and emit only UTF-8 deltas.
#include "serve/inkling_tool_call_parser.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using ninfer::serve::InklingToolCallStream;
using ninfer::serve::ToolCall;
using ninfer::serve::ToolCallEvents;
using ninfer::serve::ToolCallState;
using ninfer::serve::ToolCallStreamResult;

int g_failures = 0;
int g_cases    = 0;

void fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    ++g_failures;
}

void check(bool condition, const std::string& message) {
    if (!condition) { fail(message); }
}

bool valid_utf8(std::string_view text) {
    std::size_t index = 0;
    while (index < text.size()) {
        const auto lead        = static_cast<unsigned char>(text[index]);
        const std::size_t size = lead < 0x80U            ? 1
                                 : (lead >> 5U) == 0x6U  ? 2
                                 : (lead >> 4U) == 0xEU  ? 3
                                 : (lead >> 3U) == 0x1EU ? 4
                                                         : 0;
        if (size == 0 || index + size > text.size()) { return false; }
        for (std::size_t offset = 1; offset < size; ++offset) {
            if ((static_cast<unsigned char>(text[index + offset]) & 0xC0U) != 0x80U) {
                return false;
            }
        }
        index += size;
    }
    return true;
}

struct RecordedCall {
    std::string id;
    std::string name;
    std::string arguments;
    bool ended = false;
};

struct Recorder final : ToolCallEvents {
    std::string text;
    std::vector<RecordedCall> calls;
    std::vector<std::string> violations;

    void content(std::string_view delta, std::span<const ninfer::TokenLogprob>) override {
        if (delta.empty()) { violations.emplace_back("empty content delta"); }
        if (!valid_utf8(delta)) { violations.emplace_back("content delta is not UTF-8"); }
        text.append(delta);
    }

    void tool_call_begin(std::size_t index, const ToolCall& call) override {
        if (index != calls.size()) { violations.emplace_back("begin index is not the next call"); }
        if (!call.arguments_json.empty() || call.state != ToolCallState::Incomplete) {
            violations.emplace_back("begin of a call that already has arguments");
        }
        calls.push_back(RecordedCall{call.id, call.name, {}, false});
    }

    void tool_call_arguments(std::size_t index, std::string_view delta) override {
        if (index + 1 != calls.size() || calls[index].ended) {
            violations.emplace_back("arguments outside the open call");
            return;
        }
        if (delta.empty()) { violations.emplace_back("empty argument delta"); }
        if (!valid_utf8(delta)) { violations.emplace_back("argument delta is not UTF-8"); }
        calls[index].arguments.append(delta);
    }

    void tool_call_end(std::size_t index, const ToolCall& call) override {
        if (index + 1 != calls.size() || calls[index].ended) {
            violations.emplace_back("end outside the open call");
            return;
        }
        if (call.arguments_json != calls[index].arguments) {
            violations.emplace_back("end arguments differ from the deltas");
        }
        if (call.state != ToolCallState::Complete) {
            violations.emplace_back("end of an incomplete call");
        }
        calls[index].ended = true;
    }
};

struct Parsed {
    ToolCallStreamResult result;
    Recorder events;
};

Parsed parse(std::string_view text, const std::vector<std::size_t>& cuts,
             std::size_t max_name_length) {
    Parsed parsed;
    InklingToolCallStream stream(max_name_length, &parsed.events);
    std::size_t begin = 0;
    for (const std::size_t cut : cuts) {
        stream.feed(text.substr(begin, cut - begin));
        begin = cut;
    }
    stream.feed(text.substr(begin));
    parsed.result = stream.finish();
    return parsed;
}

std::vector<std::vector<std::size_t>> split_policies(std::string_view text) {
    std::vector<std::vector<std::size_t>> policies;
    std::vector<std::size_t> every_byte;
    for (std::size_t cut = 1; cut < text.size(); ++cut) {
        policies.push_back({cut});
        every_byte.push_back(cut);
    }
    policies.push_back(std::move(every_byte));
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        std::mt19937_64 rng(seed);
        std::vector<std::size_t> cuts;
        for (std::size_t cut = 1; cut < text.size(); ++cut) {
            if (rng() % 4 == 0) { cuts.push_back(cut); }
        }
        policies.push_back(std::move(cuts));
    }
    return policies;
}

// The events must replay the result: same content, same calls, same arguments.
void check_events(const Parsed& parsed, const std::string& label) {
    for (const std::string& violation : parsed.events.violations) {
        fail(label + ": " + violation);
    }
    check(parsed.events.text == parsed.result.content, label + ": content events");
    if (parsed.events.calls.size() != parsed.result.tool_calls.size()) {
        fail(label + ": call events");
        return;
    }
    for (std::size_t index = 0; index < parsed.events.calls.size(); ++index) {
        const RecordedCall& recorded = parsed.events.calls[index];
        const ToolCall& call         = parsed.result.tool_calls[index];
        check(recorded.id == call.id && call.id.rfind("call_", 0) == 0 &&
                  recorded.name == call.name && recorded.arguments == call.arguments_json &&
                  recorded.ended == (call.state == ToolCallState::Complete),
              label + ": call " + std::to_string(index) + " events");
    }
}

bool same_result(const ToolCallStreamResult& lhs, const ToolCallStreamResult& rhs) {
    if (lhs.content != rhs.content || lhs.discarded_bytes != rhs.discarded_bytes ||
        lhs.tool_calls.size() != rhs.tool_calls.size()) {
        return false;
    }
    for (std::size_t index = 0; index < lhs.tool_calls.size(); ++index) {
        const ToolCall& left  = lhs.tool_calls[index];
        const ToolCall& right = rhs.tool_calls[index];
        if (left.name != right.name || left.arguments_json != right.arguments_json ||
            left.state != right.state) {
            return false;
        }
    }
    return true;
}

struct ExpectedCall {
    std::string name;
    std::string arguments;
    ToolCallState state = ToolCallState::Complete;
};

void expect(std::string_view label, std::string_view text, std::string_view content,
            const std::vector<ExpectedCall>& calls, std::size_t discarded = 0,
            std::size_t max_name_length = 64) {
    const std::string name(label);
    ++g_cases;
    const Parsed whole = parse(text, {}, max_name_length);
    check_events(whole, name + " whole");
    for (const std::vector<std::size_t>& cuts : split_policies(text)) {
        const Parsed split = parse(text, cuts, max_name_length);
        check_events(split, name + " split");
        check(same_result(whole.result, split.result),
              name + ": result depends on the split (" + std::to_string(cuts.size()) + " cuts)");
    }
    const ToolCallStreamResult& result = whole.result;
    check(result.content == content, name + ": content '" + result.content + "'");
    check(result.discarded_bytes == discarded,
          name + ": discarded " + std::to_string(result.discarded_bytes));
    if (result.tool_calls.size() != calls.size()) {
        fail(name + ": " + std::to_string(result.tool_calls.size()) + " calls");
        return;
    }
    for (std::size_t index = 0; index < calls.size(); ++index) {
        const ToolCall& call = result.tool_calls[index];
        check(call.name == calls[index].name && call.arguments_json == calls[index].arguments &&
                  call.state == calls[index].state,
              name + ": call " + std::to_string(index) + " is " + call.name + " " +
                  call.arguments_json);
    }
}

constexpr std::string_view kOpen  = "<|content_invoke_tool_json|>";
constexpr std::string_view kClose = "<|end_message|>";

std::string block(std::string_view body) {
    return std::string(kOpen) + std::string(body) + std::string(kClose);
}

void check_scored_content_after_call() {
    const std::string raw = "A" + block(R"({"name":"t","args":{}})") + "B";
    InklingToolCallStream parser(64);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const ninfer::TokenLogprob score{
            .bytes = raw.substr(i, 1), .text_begin = i, .text_end = i + 1};
        parser.feed(score.bytes, std::span(&score, 1));
    }
    const auto parsed = parser.finish();
    check(parsed.content == "AB" && parsed.logprobs.size() == 2 &&
              parsed.logprobs.front().bytes == "A" && parsed.logprobs.back().bytes == "B",
          "scores after a tool call use engine byte offsets");
}

} // namespace

int main() {
    check_scored_content_after_call();
    using State = ToolCallState;
    expect("plain text", "Grüße, 世界 🦩 <|content_xml|> < | >",
           "Grüße, 世界 🦩 <|content_xml|> < | >", {});
    expect("one call", block(R"({"name":"get_weather","args":{"city":"Zürich","days":2}})"), "",
           {{"get_weather", R"({"city":"Zürich","days":2})"}});
    expect("text around calls with whitespace",
           "Sure.\n" + block(R"( { "name" : "a" , "args" : { "x" : [1, {"y": "}\"]"}] } } )") +
               "between " + block(R"({"name":"b","args":{}})") + "after 🦩",
           "Sure.\nbetween after 🦩", {{"a", R"({ "x" : [1, {"y": "}\"]"}] })"}, {"b", "{}"}});
    expect("escaped name and key",
           block(R"({"name":"get\u005fweather","\u0061rgs":{"q":"\u00e9"}})"), "",
           {{"get_weather", R"({"q":"\u00e9"})"}});
    expect("nested multibyte args",
           block(R"({"name":"t","args":{"k":{"emoji":"🦩🦩","cjk":["世","界"]}}})"), "",
           {{"t", R"({"k":{"emoji":"🦩🦩","cjk":["世","界"]}})"}});

    // A malformed header is text, byte for byte.
    for (const std::string& text :
         {block("not json"), block(R"({"name":"a","arguments":{}})"), block(R"({"args":{}})"),
          block(R"({"name":"","args":{}})"), block(R"({"name":7,"args":{}})"),
          "x" + std::string(kOpen) + R"({"name":"ab)", std::string("abc<|content_invoke"),
          std::string(kOpen)}) {
        expect("malformed header: " + text, text, text, {});
    }
    expect("name too long", block(R"({"name":"toolong","args":{}})"),
           block(R"({"name":"toolong","args":{}})"), {}, 0, 6);
    expect("name at the limit", block(R"({"name":"exact6","args":{}})"), "", {{"exact6", "{}"}}, 0,
           6);
    expect("repeated open marker", std::string(kOpen) + block(R"({"name":"a","args":{}})"),
           std::string(kOpen), {{"a", "{}"}});

    // Inside an announced call a broken frame leaves the call Incomplete.
    expect("non-object args", block(R"({"name":"a","args":42 })") + "after", "after",
           {{"a", "", State::Incomplete}}, 3);
    expect("invalid args json", block(R"({"name":"a","args":{"x":}})"), "",
           {{"a", R"({"x":})", State::Incomplete}});
    expect("missing outer brace", block(R"({"name":"a","args":{"x":1}  )") + "tail", "tail",
           {{"a", R"({"x":1})", State::Incomplete}});
    expect("junk before the close", block(R"({"name":"a","args":{}} junk)"), "",
           {{"a", "{}", State::Incomplete}}, 4);
    expect("cut inside args", std::string(kOpen) + R"({"name":"a","args":{"city":"Pa)", "",
           {{"a", R"({"city":"Pa)", State::Incomplete}});
    expect("cut before the close", std::string(kOpen) + R"({"name":"a","args":{}}<|end_mes)", "",
           {{"a", "{}", State::Incomplete}}, 9);
    expect("cut after the header", std::string(kOpen) + R"({"name":"a","args": )", "",
           {{"a", "", State::Incomplete}});

    {
        InklingToolCallStream stream(64);
        stream.feed("x");
        (void)stream.finish();
        bool threw = false;
        try {
            stream.feed("y");
        } catch (const std::logic_error&) { threw = true; }
        check(threw, "feed after finish throws");
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << g_cases << " cases ok\n";
    return 0;
}
