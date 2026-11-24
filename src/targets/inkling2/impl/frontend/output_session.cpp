#include "targets/inkling2/impl/frontend/output_session.h"

#include "targets/inkling2/impl/frontend/utf8.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::inkling2::frontend_internal {
namespace {

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

OutputChannel other_channel(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? OutputChannel::Content : OutputChannel::Reasoning;
}

// Longest proper prefix of `marker` that `text` ends with.
std::size_t partial_suffix(std::string_view text, std::string_view marker) noexcept {
    for (std::size_t size = std::min(text.size(), marker.size() - 1); size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

} // namespace

struct OutputSession::StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;

    [[nodiscard]] bool preceded_by(std::uint32_t tokens, std::uint64_t cut,
                                   std::uint32_t order) const noexcept {
        if (!found) { return true; }
        if (tokens != committed_tokens) { return tokens < committed_tokens; }
        if (cut != byte_cut) { return cut < byte_cut; }
        return order < declaration_order;
    }
};

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!deltas_.empty() && deltas_.back().channel == channel) {
        deltas_.back().text.append(text);
        return;
    }
    deltas_.push_back(OutputDelta{.channel = channel, .text = std::string(text)});
}

ModelSamplingDefaults sampling_defaults(std::string_view generation_config_json) {
    const auto config = nlohmann::json::parse(generation_config_json, nullptr, false);
    if (!config.is_object()) {
        throw std::invalid_argument("generation_config.json must be a JSON object");
    }
    const auto number = [&](const char* key, double fallback) {
        const auto found = config.find(key);
        if (found == config.end() || found->is_null()) { return fallback; }
        if (!found->is_number()) {
            throw std::invalid_argument(std::string("generation_config.json ") + key +
                                        " must be a number");
        }
        return found->get<double>();
    };
    SamplingPreset preset;
    preset.temperature = static_cast<float>(number("temperature", 1.0));
    preset.top_k       = static_cast<std::int32_t>(number("top_k", 0.0));
    preset.top_p       = static_cast<float>(number("top_p", 1.0));
    preset.min_p       = static_cast<float>(number("min_p", 0.0));
    if (const auto sample = config.find("do_sample");
        sample != config.end() && sample->is_boolean() && !sample->get<bool>()) {
        preset.temperature = 0.0F;
    }
    return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset};
}

StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.include_model_defaults = caller.include_model_defaults;
    result.publish_stop_token     = caller.publish_stop_token;
    const auto append_token       = [&](TokenId token) {
        if (!tokenizer.is_valid(token)) {
            throw std::invalid_argument("stop token id is outside the Inkling vocabulary: " +
                                              std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const TokenId token : tokenizer.eos_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }
    std::vector<Codepoint> scratch;
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        decode_utf8(stop.text, "stop string", scratch);
        const bool duplicate = std::any_of(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (!duplicate) { result.strings.push_back(stop); }
    }
    return result;
}

OutputSession::OutputSession(std::shared_ptr<const Tokenizer> tokenizer, StopPolicy policy,
                             OutputOptions output)
    : tokenizer_(std::move(tokenizer)), policy_(std::move(policy)), raw_(output.raw) {
    if (tokenizer_ == nullptr) { throw std::invalid_argument("output session needs a tokenizer"); }
    message_model_ = tokenizer_->token_id("<|message_model|>");
    content_text_  = tokenizer_->token_id("<|content_text|>");
    invoke_text_   = tokenizer_->token_id("<|content_invoke_tool_text|>");
    tool_error_    = tokenizer_->token_id("<|content_tool_error|>");
    thinking_      = tokenizer_->token_id("<|content_thinking|>");
    invoke_json_   = tokenizer_->token_id(kToolCallOpen);
    end_message_   = tokenizer_->token_id(kToolCallClose);
    end_sampling_  = tokenizer_->token_id("<|content_model_end_sampling|>");
    if (raw_) { policy_.publish_stop_token = true; }
}

OutputSession::TokenRole OutputSession::role(TokenId token) const noexcept {
    if (!tokenizer_->is_added(token)) { return TokenRole::Ordinary; }
    if (token == message_model_) { return TokenRole::MessageStart; }
    if (token == content_text_ || token == invoke_text_ || token == tool_error_) {
        return TokenRole::TextKind;
    }
    if (token == thinking_) { return TokenRole::ThinkingKind; }
    if (token == invoke_json_) { return TokenRole::ToolCallKind; }
    if (token == end_message_ || token == end_sampling_) { return TokenRole::BlockEnd; }
    return TokenRole::OtherAdded;
}

void OutputSession::emit(State& state, PublishedOutput& out, OutputChannel channel,
                         std::string_view text, std::uint32_t count, StopMatch* match) const {
    if (text.empty()) { return; }
    if (channel != state.channel) {
        std::string& held = state.stop_pending[channel_index(state.channel)];
        out.append(state.channel, held);
        held.clear();
        state.channel = channel;
    }
    std::string& pending = state.stop_pending[channel_index(channel)];
    std::string combined = pending;
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - pending.size();

    std::size_t hold = 0;
    for (std::size_t order = 0; order < policy_.strings.size(); ++order) {
        const StopString& stop = policy_.strings[order];
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, partial_suffix(combined, stop.text));
        if (match == nullptr) { continue; }
        const std::size_t found = combined.find(stop.text);
        if (found == std::string::npos) { continue; }
        const std::uint64_t cut = combined_start + found;
        if (!match->preceded_by(count, cut, static_cast<std::uint32_t>(order))) { continue; }
        PublishedOutput candidate = out;
        candidate.append(channel, std::string_view(combined).substr(0, found));
        if (stop.include_in_output) { candidate.append(channel, stop.text); }
        *match = StopMatch{.found             = true,
                           .committed_tokens  = count,
                           .byte_cut          = cut,
                           .declaration_order = static_cast<std::uint32_t>(order),
                           .output            = std::move(candidate)};
    }
    out.append(channel, std::string_view(combined).substr(0, combined.size() - hold));
    pending = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
}

void OutputSession::route_text(State& state, PublishedOutput& out, std::string_view text,
                               std::uint32_t count, StopMatch* match) const {
    switch (state.block) {
    case Block::Header:
        state.header.append(text);
        return;
    case Block::Reasoning:
        emit(state, out, OutputChannel::Reasoning, text, count, match);
        return;
    case Block::Idle:
    case Block::Text:
    case Block::ToolCall:
        emit(state, out, OutputChannel::Content, text, count, match);
        return;
    }
}

void OutputSession::flush_utf8(State& state, PublishedOutput& out, bool final, std::uint32_t count,
                               StopMatch* match) const {
    if (state.utf8_pending.empty()) { return; }
    std::string decoded;
    const std::size_t consumed = append_lossy_utf8(state.utf8_pending, final, decoded);
    state.utf8_pending.erase(0, consumed);
    route_text(state, out, decoded, count, match);
}

void OutputSession::feed_token(State& state, PublishedOutput& out, TokenId token,
                               std::uint32_t count, StopMatch* match) const {
    if (raw_) {
        state.utf8_pending.append(tokenizer_->token_bytes(token));
        flush_utf8(state, out, false, count, match);
        return;
    }
    const TokenRole token_role = role(token);
    const Block before         = state.block;
    if (token_role == TokenRole::Ordinary) {
        state.utf8_pending.append(tokenizer_->token_bytes(token));
        flush_utf8(state, out, false, count, match);
        if (before == Block::Reasoning) { ++state.reasoning_tokens; }
        return;
    }
    // An added token ends the current text run, so a code point it cuts is final.
    flush_utf8(state, out, true, count, match);
    const auto publish_header = [&] {
        std::string header = std::move(state.header);
        state.header.clear();
        state.block = Block::Idle;
        emit(state, out, OutputChannel::Content, header, count, match);
    };
    const auto other_added = [&] {
        route_text(state, out, tokenizer_->token_bytes(token), count, match);
    };
    if (state.block == Block::Text || state.block == Block::Reasoning ||
        state.block == Block::ToolCall) {
        if (token_role == TokenRole::BlockEnd) {
            if (state.block == Block::ToolCall) {
                emit(state, out, OutputChannel::Content, kToolCallClose, count, match);
            }
            state.block = Block::Idle;
        } else {
            other_added();
        }
    } else {
        switch (token_role) {
        case TokenRole::MessageStart:
            if (state.block == Block::Header) { publish_header(); }
            state.block = Block::Header;
            break;
        case TokenRole::TextKind:
            state.header.clear();
            state.block = Block::Text;
            break;
        case TokenRole::ThinkingKind:
            state.header.clear();
            state.block = Block::Reasoning;
            break;
        case TokenRole::ToolCallKind:
            state.header.clear();
            state.block = Block::ToolCall;
            emit(state, out, OutputChannel::Content, kToolCallOpen, count, match);
            break;
        case TokenRole::BlockEnd:
            if (state.block == Block::Header) { publish_header(); }
            state.block = Block::Idle;
            break;
        case TokenRole::Ordinary:
        case TokenRole::OtherAdded:
            other_added();
            break;
        }
    }
    if (before == Block::Reasoning || state.block == Block::Reasoning) { ++state.reasoning_tokens; }
}

void OutputSession::terminalize(State& state, PublishedOutput& out, std::uint32_t count) const {
    flush_utf8(state, out, true, count, nullptr);
    if (state.block == Block::Header) {
        std::string header = std::move(state.header);
        state.header.clear();
        state.block = Block::Idle;
        emit(state, out, OutputChannel::Content, header, count, nullptr);
    }
    for (const OutputChannel channel : {state.channel, other_channel(state.channel)}) {
        std::string& held = state.stop_pending[channel_index(channel)];
        out.append(channel, held);
        held.clear();
    }
    state.terminal = true;
}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::uint32_t budget_remaining,
                                               FinishReason limit_reason) {
    if (state_.terminal) { throw std::logic_error("output session is already terminal"); }
    if (preview_ready_) { throw std::logic_error("output session already has a preview"); }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity &&
        limit_reason != FinishReason::RepetitionCycle) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }
    preview_state_ = state_;
    preview_output_.clear();
    const auto complete = [&](std::uint32_t count, FinishReason reason) {
        preview_ready_ = true;
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = reason};
    };
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count    = static_cast<std::uint32_t>(index + 1);
        const TokenId token = tokens[index];
        if (!tokenizer_->is_valid(token)) {
            throw std::out_of_range("generated token is outside the Inkling vocabulary: " +
                                    std::to_string(token));
        }
        const bool stop_token = std::find(policy_.token_ids.begin(), policy_.token_ids.end(),
                                          token) != policy_.token_ids.end();
        if (stop_token && !policy_.publish_stop_token) {
            terminalize(preview_state_, preview_output_, count);
            return complete(count, FinishReason::StopToken);
        }
        StopMatch match;
        feed_token(preview_state_, preview_output_, token, count, &match);
        if (match.found) {
            preview_state_.utf8_pending.clear();
            preview_state_.header.clear();
            preview_state_.stop_pending = {};
            preview_state_.terminal     = true;
            preview_output_             = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }
        if (stop_token) {
            terminalize(preview_state_, preview_output_, count);
            return complete(count, FinishReason::StopToken);
        }
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == budget_remaining) {
        terminalize(preview_state_, preview_output_, count);
        return complete(count, limit_reason);
    }
    return complete(count, FinishReason::None);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (state_.terminal) { throw std::logic_error("output session is already terminal"); }
    if (preview_ready_) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    preview_state_ = state_;
    preview_output_.clear();
    terminalize(preview_state_, preview_output_, 0);
    preview_ready_ = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() noexcept {
    if (!preview_ready_) { std::terminate(); }
    std::swap(state_, preview_state_);
    PublishedOutput output = std::move(preview_output_);
    preview_output_.clear();
    preview_ready_ = false;
    return output;
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept { return state_.reasoning_tokens; }

} // namespace ninfer::targets::inkling2::frontend_internal
