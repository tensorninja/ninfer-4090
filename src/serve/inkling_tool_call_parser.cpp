#include "serve/inkling_tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>

namespace ninfer::serve {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kBlockOpen  = "<|content_invoke_tool_json|>";
constexpr std::string_view kBlockClose = "<|end_message|>";

// winnow's multispace0, which vLLM's Inkling grammar uses between tokens.
bool is_space(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::size_t leading_space(std::string_view text) noexcept {
    std::size_t size = 0;
    while (size < text.size() && is_space(text[size])) { ++size; }
    return size;
}

// Longest suffix of `text` that is a proper prefix of `marker`.
std::size_t partial_suffix(std::string_view text, std::string_view marker) noexcept {
    for (std::size_t size = std::min(text.size(), marker.size() - 1); size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

// Length of `text` without a trailing code point whose remaining bytes have not arrived.
std::size_t complete_utf8_prefix(std::string_view text) noexcept {
    const std::size_t floor = text.size() < 4 ? 0 : text.size() - 4;
    for (std::size_t index = text.size(); index > floor; --index) {
        const auto byte = static_cast<unsigned char>(text[index - 1]);
        if ((byte & 0xC0U) == 0x80U) { continue; }
        const std::size_t size = byte < 0x80U            ? 1
                                 : (byte >> 5U) == 0x6U  ? 2
                                 : (byte >> 4U) == 0xEU  ? 3
                                 : (byte >> 3U) == 0x1EU ? 4
                                                         : 1;
        return index - 1 + size > text.size() ? index - 1 : text.size();
    }
    return text.size();
}

std::string new_tool_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<std::uint64_t> dist;
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "call_%016llx",
                  static_cast<unsigned long long>(dist(rng)));
    return std::string(buf.data());
}

enum class Scan : std::uint8_t { Need, Fail, Done };

// The block header `{"name":NAME,"args":` with vLLM's optional whitespace, read from the bytes
// after the open marker. `at_end` turns every Need into Fail.
class HeaderReader {
public:
    HeaderReader(std::string_view text, bool at_end, std::size_t max_name_length) noexcept
        : text_(text), at_end_(at_end), max_name_length_(max_name_length) {}

    [[nodiscard]] Scan read(std::string& name) {
        Scan scan = Scan::Done;
        if ((scan = literal("{")) != Scan::Done || (scan = literal("\"name\"")) != Scan::Done ||
            (scan = literal(":")) != Scan::Done) {
            return scan;
        }
        if ((scan = string(name, 2 + 6 * max_name_length_)) != Scan::Done) { return scan; }
        if (name.empty() || name.size() > max_name_length_) { return Scan::Fail; }
        std::string key;
        if ((scan = literal(",")) != Scan::Done || (scan = string(key, 64)) != Scan::Done) {
            return scan;
        }
        if (key != "args") { return Scan::Fail; }
        return literal(":");
    }

    [[nodiscard]] std::size_t consumed() const noexcept { return position_; }

private:
    [[nodiscard]] Scan need() const noexcept { return at_end_ ? Scan::Fail : Scan::Need; }

    // Whitespace, then `token`.
    [[nodiscard]] Scan literal(std::string_view token) noexcept {
        position_ += leading_space(text_.substr(position_));
        const std::string_view rest = text_.substr(position_);
        if (rest.size() < token.size()) {
            return token.substr(0, rest.size()) == rest ? need() : Scan::Fail;
        }
        if (rest.substr(0, token.size()) != token) { return Scan::Fail; }
        position_ += token.size();
        return Scan::Done;
    }

    // Whitespace, then a JSON string of at most `max_size` encoded bytes, decoded into `out`.
    [[nodiscard]] Scan string(std::string& out, std::size_t max_size) {
        if (const Scan scan = literal("\""); scan != Scan::Done) { return scan; }
        const std::size_t begin = position_ - 1;
        bool escaped            = false;
        for (std::size_t index = position_; index < text_.size(); ++index) {
            if (index - begin >= max_size) { return Scan::Fail; }
            const char c = text_[index];
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                const Json parsed =
                    Json::parse(text_.substr(begin, index + 1 - begin), nullptr, false);
                if (!parsed.is_string()) { return Scan::Fail; }
                out       = parsed.get<std::string>();
                position_ = index + 1;
                return Scan::Done;
            }
        }
        return text_.size() - begin >= max_size ? Scan::Fail : need();
    }

    std::string_view text_;
    bool at_end_                 = false;
    std::size_t max_name_length_ = 0;
    std::size_t position_        = 0;
};

} // namespace

InklingToolCallStream::InklingToolCallStream(std::size_t max_name_length, ToolCallEvents* events)
    : max_name_length_(max_name_length), events_(events) {
    if (max_name_length_ == 0) {
        throw std::invalid_argument("tool-call stream needs a positive name length");
    }
}

void InklingToolCallStream::feed(std::string_view text, std::span<const TokenLogprob> scores) {
    if (finished_) { throw std::logic_error("tool-call stream is already finished"); }
    content_.queue(scores, result_, events_);
    received_ += text.size();
    buffer_.append(text);
    while (step()) {}
}

ToolCallStreamResult InklingToolCallStream::finish() {
    if (finished_) { throw std::logic_error("tool-call stream is already finished"); }
    at_end_ = true;
    while (step()) {}
    finished_ = true;
    return std::move(result_);
}

// Each step either makes a decision and returns true, or consumes what it can and returns false
// when the remaining bytes cannot be decided yet.
bool InklingToolCallStream::step() {
    switch (state_) {
    case State::Text:
        return step_text();
    case State::Header:
        return step_header();
    case State::ArgsStart:
        return step_args_start();
    case State::Args:
        return step_args();
    case State::Close:
        return step_close();
    case State::Discard:
        return step_discard();
    }
    return false;
}

bool InklingToolCallStream::step_text() {
    const std::size_t found = buffer_.find(kBlockOpen);
    if (found != std::string::npos) {
        emit_content(std::string_view(buffer_).substr(0, found), received_ - buffer_.size());
        buffer_.erase(0, found + kBlockOpen.size());
        state_ = State::Header;
        return true;
    }
    std::size_t ready = buffer_.size();
    if (!at_end_) {
        ready = std::min(buffer_.size() - partial_suffix(buffer_, kBlockOpen),
                         complete_utf8_prefix(buffer_));
    }
    emit_content(std::string_view(buffer_).substr(0, ready), received_ - buffer_.size());
    buffer_.erase(0, ready);
    return false;
}

bool InklingToolCallStream::step_header() {
    std::string name;
    HeaderReader reader(buffer_, at_end_, max_name_length_);
    switch (reader.read(name)) {
    case Scan::Need:
        return false;
    case Scan::Fail:
        // Not a call: the marker and every byte after it are text again.
        emit_content(kBlockOpen, received_ - buffer_.size() - kBlockOpen.size());
        state_ = State::Text;
        return true;
    case Scan::Done:
        buffer_.erase(0, reader.consumed());
        begin_call(std::move(name));
        state_ = State::ArgsStart;
        return true;
    }
    return false;
}

bool InklingToolCallStream::step_args_start() {
    buffer_.erase(0, leading_space(buffer_));
    if (buffer_.empty()) { return false; }
    if (buffer_.front() != '{') {
        state_ = State::Discard;
        return true;
    }
    depth_     = 0;
    in_string_ = false;
    escaped_   = false;
    state_     = State::Args;
    return true;
}

bool InklingToolCallStream::step_args() {
    const std::size_t limit = at_end_ ? buffer_.size() : complete_utf8_prefix(buffer_);
    for (std::size_t index = 0; index < limit; ++index) {
        const char c = buffer_[index];
        if (in_string_) {
            if (escaped_) {
                escaped_ = false;
            } else if (c == '\\') {
                escaped_ = true;
            } else if (c == '"') {
                in_string_ = false;
            }
            continue;
        }
        if (c == '"') {
            in_string_ = true;
        } else if (c == '{' || c == '[') {
            ++depth_;
        } else if ((c == '}' || c == ']') && --depth_ == 0) {
            emit_arguments(std::string_view(buffer_).substr(0, index + 1));
            buffer_.erase(0, index + 1);
            outer_closed_ = false;
            state_        = State::Close;
            return true;
        }
    }
    emit_arguments(std::string_view(buffer_).substr(0, limit));
    buffer_.erase(0, limit);
    return false;
}

bool InklingToolCallStream::step_close() {
    buffer_.erase(0, leading_space(buffer_));
    if (!outer_closed_) {
        if (buffer_.empty()) {
            if (!at_end_) { return false; }
        } else if (buffer_.front() == '}') {
            buffer_.erase(0, 1);
            outer_closed_ = true;
            return true;
        }
        state_ = State::Discard;
        return true;
    }
    const std::size_t prefix = std::min(buffer_.size(), kBlockClose.size());
    if (kBlockClose.substr(0, prefix) != std::string_view(buffer_).substr(0, prefix) ||
        (prefix < kBlockClose.size() && at_end_)) {
        state_ = State::Discard;
        return true;
    }
    if (prefix < kBlockClose.size()) { return false; }
    buffer_.erase(0, kBlockClose.size());
    ToolCall& call = result_.tool_calls.back();
    if (Json::parse(call.arguments_json, nullptr, false).is_object()) {
        call.state = ToolCallState::Complete;
        if (events_ != nullptr) { events_->tool_call_end(result_.tool_calls.size() - 1, call); }
    }
    state_ = State::Text;
    return true;
}

bool InklingToolCallStream::step_discard() {
    const std::size_t found = buffer_.find(kBlockClose);
    if (found != std::string::npos) {
        discard(std::string_view(buffer_).substr(0, found));
        buffer_.erase(0, found + kBlockClose.size());
        state_ = State::Text;
        return true;
    }
    const std::size_t ready =
        at_end_ ? buffer_.size() : buffer_.size() - partial_suffix(buffer_, kBlockClose);
    discard(std::string_view(buffer_).substr(0, ready));
    buffer_.erase(0, ready);
    return false;
}

void InklingToolCallStream::begin_call(std::string name) {
    ToolCall call;
    call.id    = new_tool_call_id();
    call.name  = std::move(name);
    call.state = ToolCallState::Incomplete;
    result_.tool_calls.push_back(std::move(call));
    if (events_ != nullptr) {
        events_->tool_call_begin(result_.tool_calls.size() - 1, result_.tool_calls.back());
    }
}

void InklingToolCallStream::emit_content(std::string_view text, std::size_t begin) {
    if (text.empty()) { return; }
    content_.emit(text, begin, result_, events_);
}

void InklingToolCallStream::emit_arguments(std::string_view delta) {
    if (delta.empty()) { return; }
    result_.tool_calls.back().arguments_json.append(delta);
    if (events_ != nullptr) { events_->tool_call_arguments(result_.tool_calls.size() - 1, delta); }
}

void InklingToolCallStream::discard(std::string_view text) noexcept {
    result_.discarded_bytes += static_cast<std::size_t>(
        std::count_if(text.begin(), text.end(), [](char c) { return !is_space(c); }));
}

} // namespace ninfer::serve
