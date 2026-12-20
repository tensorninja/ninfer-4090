#include "ninfer/targets/muse_glimmer/frontend.h"

#include "runtime/generation/output_stream.h"
#include "targets/muse_glimmer/impl/frontend/tools.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <deque>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::muse_glimmer {
namespace {
using namespace tools;
using Json = nlohmann::ordered_json;
using namespace std::string_view_literals;

std::string_view trim(std::string_view text) {
    constexpr auto space = " \t\r\n"sv;
    const auto start     = text.find_first_not_of(space);
    if (start == text.npos) { return {}; }
    return text.substr(start, text.find_last_not_of(space) - start + 1);
}

std::string unescape_name(std::string name) {
    for (const auto& [entity, ch] : {std::pair{"&quot;"sv, '"'},
                                     {"&#39;"sv, '\''},
                                     {"&lt;"sv, '<'},
                                     {"&gt;"sv, '>'},
                                     {"&amp;"sv, '&'}}) {
        for (std::size_t i = 0; (i = name.find(entity, i)) != name.npos; ++i) {
            name.replace(i, entity.size(), 1, ch);
        }
    }
    return name;
}

const Value& properties(const std::vector<Value>& schemas, std::string_view name) {
    for (const auto& schema : schemas) {
        if (field(schema, "type").text() == "namespace") {
            const auto prefix = field(schema, "name").text() + '.';
            if (!name.starts_with(prefix)) { continue; }
            for (const auto& member : field(schema, "tools").items()) {
                const auto& fn = function(member);
                if (field(fn, "name").text() == name.substr(prefix.size())) {
                    return field(field(fn, "parameters"), "properties");
                }
            }
        } else {
            const auto& fn = function(schema);
            if (field(fn, "name").text() == name) {
                return field(field(fn, "parameters"), "properties");
            }
        }
    }
    static const Value empty;
    return empty;
}

// ATEM is not XML: the parameter body is verbatim, including leading and trailing spaces.
// A type from the offered schema disambiguates strings such as "42" from JSON scalars.
std::optional<ToolCall> parse_call(const std::vector<Value>& schemas, std::string_view name,
                                   std::string_view body) {
    body      = trim(body);
    Json args = Json::object();
    if (body.starts_with('{')) {
        args = Json::parse(body, nullptr, false);
        if (!args.is_object()) { return std::nullopt; }
    } else {
        const auto consume = [&](std::string_view marker) {
            body = trim(body);
            if (!body.starts_with(marker)) { return false; }
            body.remove_prefix(marker.size());
            return true;
        };
        const auto attribute = [&]() -> std::string {
            const auto end = body.find("\">");
            if (end == body.npos) { return {}; }
            auto value = unescape_name(std::string(body.substr(0, end)));
            body.remove_prefix(end + 2);
            return value;
        };
        if (!consume("<atem:function_calls>") || !consume("<atem:invoke name=\"") ||
            attribute() != name) {
            return std::nullopt;
        }
        const auto& props = properties(schemas, name);
        while (consume("<atem:parameter name=\"")) {
            const auto key       = attribute();
            constexpr auto close = "</atem:parameter>"sv;
            const auto end       = body.find(close);
            if (key.empty() || end == body.npos) { return std::nullopt; }
            const auto raw = body.substr(0, end);
            if (field(field(props, key), "type").text() == "string") {
                args[key] = std::string(raw);
            } else {
                auto value = Json::parse(raw, nullptr, false);
                args[key]  = value.is_discarded() ? Json(std::string(raw)) : std::move(value);
            }
            body.remove_prefix(end + close.size());
        }
        if (!consume("</atem:invoke>") || !consume("</atem:function_calls>") ||
            !trim(body).empty()) {
            return std::nullopt;
        }
    }
    return ToolCall{.name = std::string(name), .arguments_json = args.dump()};
}
} // namespace

// A preview must be committed before the next preview. Keep the unbounded ATEM body in the
// decoder, not a per-round snapshot; only deltas and the committed reasoning count are observable.
struct OutputSession::Impl {
    enum class Phase { Header, Text, Call, Between };
    std::shared_ptr<const text::BytePairTokenizer> tokenizer;
    std::vector<Value> schemas;
    StopPolicy policy;
    bool raw    = false;
    bool chat   = true;
    Phase phase = Phase::Header;
    std::string header, body, utf8, held;
    OutputChannel channel = OutputChannel::Content;
    std::array<std::uint64_t, 2> published{};
    std::deque<TokenLogprob> pending;
    PublishedOutput output;
    std::uint32_t reasoning = 0, committed_reasoning = 0;
    bool ready = false, terminal = false;

    void publish(std::size_t size, bool final) {
        auto& offset     = published[static_cast<std::size_t>(channel)];
        const auto delta = [&]() -> OutputDelta& {
            if (output.empty() || output.back().channel != channel) {
                output.push_back({.channel = channel});
            }
            return output.back();
        };
        if (size != 0) {
            delta().text.append(held, 0, size);
            held.erase(0, size);
            offset += size;
        }
        while (!pending.empty()) {
            auto& score = pending.front();
            if (!final && (score.text_end == 0 || score.text_end > offset)) { break; }
            if (score.text_begin < offset) {
                if (score.text_end == 0 || score.text_end > offset) { score.text_end = offset; }
                delta().logprobs.push_back(std::move(score));
            }
            pending.pop_front();
        }
    }

    bool flush(bool final) {
        std::string decoded;
        const auto consumed = runtime::generation::append_lossy_utf8(utf8, final, decoded);
        utf8.erase(0, consumed);
        held += decoded;
        if (utf8.empty()) {
            const auto end = published[static_cast<std::size_t>(channel)] + held.size();
            for (auto it = pending.rbegin(); it != pending.rend() && !it->text_end; ++it) {
                it->text_end = end;
            }
        }
        std::size_t cut = held.npos, keep = 0;
        const StopString* match = nullptr;
        for (const auto& stop : policy.strings) {
            if (stop.channel != channel) { continue; }
            const auto pos = held.find(stop.text);
            if (pos < cut) {
                cut   = pos;
                match = &stop;
            }
            if (!final) {
                keep = std::max(keep, runtime::generation::longest_suffix_prefix(held, stop.text));
            }
        }
        if (match) {
            publish(cut + (match->include_in_output ? match->text.size() : 0), true);
            return true;
        }
        publish(held.size() - keep, final);
        return false;
    }

    void open_message() {
        auto recipient = trim(header);
        if (recipient.starts_with("assistant")) { recipient = trim(recipient.substr(9)); }
        if (recipient.starts_with("to=")) {
            recipient = trim(recipient.substr(3));
        } else if (!recipient.empty()) {
            phase = Phase::Between;
            return;
        }
        if (recipient.empty() || recipient == "user" || recipient == "commentary" ||
            recipient == "self") {
            channel = recipient == "self" ? OutputChannel::Reasoning : OutputChannel::Content;
            phase   = Phase::Text;
        } else {
            phase  = Phase::Call;
            header = std::string(recipient);
        }
    }

    bool control(TokenId id) {
        if (id == kMessage && phase == Phase::Header) {
            open_message();
            return false;
        }
        if (id != kStart && id != kEom && id != kEot && id != kEos) { return false; }
        if (phase == Phase::Text && flush(true)) { return true; }
        if (phase == Phase::Call && id != kStart) {
            std::string decoded;
            runtime::generation::append_lossy_utf8(body, true, decoded);
            if (auto call = parse_call(schemas, header, decoded)) {
                output.push_back(
                    {.channel = OutputChannel::ToolCall, .tool_call = std::move(*call)});
            }
        }
        header.clear();
        body.clear();
        phase = id == kStart ? Phase::Header : Phase::Between;
        return false;
    }

    bool feed(TokenId id, const ops::LogprobRecord* record) {
        if (chat && tokenizer->is_special_token(id)) { return control(id); }
        const auto bytes = tokenizer->decode_token_bytes(id, !raw);
        switch (phase) {
        case Phase::Header:
            header += bytes;
            return false;
        case Phase::Call:
            body += bytes;
            return false;
        case Phase::Between:
            return false;
        case Phase::Text:
            break;
        }
        if (bytes.empty()) { return false; }
        if (channel == OutputChannel::Reasoning) { ++reasoning; }
        if (record) {
            auto& score      = pending.emplace_back();
            score.id         = id;
            score.channel    = channel;
            score.logprob    = record->lp;
            score.bytes      = bytes;
            score.text_begin = published[static_cast<std::size_t>(channel)] + held.size();
            for (int i = 0; i < ops::kTokenLogprobsMaxTop && record->top_id[i] >= 0; ++i) {
                const auto top = record->top_id[i];
                score.top.push_back({.id      = top,
                                     .logprob = record->top_lp[i],
                                     .bytes   = tokenizer->is_valid_token(top)
                                                    ? tokenizer->decode_token_bytes(top)
                                                    : ""});
            }
        }
        utf8 += bytes;
        return flush(false);
    }

    runtime::OutputDecision finish(std::uint32_t count, FinishReason reason) {
        if (reason != FinishReason::None) {
            terminal = true;
            if (phase == Phase::Text && reason != FinishReason::StopString && flush(true)) {
                reason = FinishReason::StopString;
            }
        }
        ready = true;
        return {.accepted_tokens = count, .finish_reason = reason};
    }

    runtime::OutputDecision round(std::span<const TokenId> ids,
                                  std::span<const ops::LogprobRecord> scores, std::uint32_t budget,
                                  FinishReason limit) {
        if (ready || terminal) {
            throw std::logic_error("output session cannot preview another round");
        }
        if (ids.empty() || ids.size() > budget) {
            throw std::invalid_argument("invalid output round size");
        }
        for (std::uint32_t i = 0; i < ids.size(); ++i) {
            const auto id   = ids[i];
            const bool stop = std::find(policy.token_ids.begin(), policy.token_ids.end(), id) !=
                              policy.token_ids.end();
            // An unpublished EOT still closes a pending call.
            if (!stop || policy.publish_stop_token ||
                (chat && (id == kEot || id == kEom || id == kEos))) {
                if (feed(id, scores.empty() ? nullptr : &scores[i])) {
                    return finish(i + 1, FinishReason::StopString);
                }
            }
            if (stop) { return finish(i + 1, FinishReason::StopToken); }
        }
        return finish(static_cast<std::uint32_t>(ids.size()),
                      ids.size() == budget ? limit : FinishReason::None);
    }
};

OutputSession::OutputSession()                                    = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::uint32_t budget, FinishReason limit) {
    return impl_->round(tokens, {}, budget, limit);
}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::span<const ops::LogprobRecord> scores,
                                               std::uint32_t budget, FinishReason limit) {
    if (tokens.size() != scores.size()) {
        throw std::invalid_argument("expected one score per token");
    }
    return impl_->round(tokens, scores, budget, limit);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_->ready || impl_->terminal || reason == FinishReason::None ||
        reason == FinishReason::StopToken || reason == FinishReason::StopString) {
        throw std::logic_error("invalid terminal output preview");
    }
    return impl_->finish(0, reason);
}

PublishedOutput OutputSession::commit_preview() noexcept {
    if (!impl_->ready) { std::terminate(); }
    impl_->ready               = false;
    impl_->committed_reasoning = impl_->reasoning;
    return std::exchange(impl_->output, {});
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ ? impl_->committed_reasoning : 0;
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller,
                                            const OutputOptions& options) const {
    OutputSession session;
    session.impl_   = std::make_unique<OutputSession::Impl>();
    auto& state     = *session.impl_;
    state.tokenizer = tokenizer_;
    state.schemas   = prompt.tools;
    state.policy    = caller;
    state.raw       = options.raw || (!prompt.chat && options.preserve_special_tokens);
    state.chat      = prompt.chat && !options.raw;
    if (!state.chat) { state.phase = OutputSession::Impl::Phase::Text; }
    if (options.raw) { state.policy.publish_stop_token = true; }
    for (const auto id : caller.token_ids) {
        if (!tokenizer_->is_valid_token(id)) { throw std::invalid_argument("invalid stop token"); }
    }
    if (caller.include_model_defaults) {
        for (const auto id : tokenizer_->default_stop_token_ids()) {
            state.policy.token_ids.push_back(id);
        }
    }
    for (const auto& stop : caller.strings) {
        if (stop.text.empty() || stop.channel == OutputChannel::ToolCall) {
            throw std::invalid_argument("stop strings require nonempty content or reasoning text");
        }
        (void)text::unicode_internal::utf8_codepoints(stop.text, "stop string");
    }
    return session;
}
} // namespace ninfer::targets::muse_glimmer
