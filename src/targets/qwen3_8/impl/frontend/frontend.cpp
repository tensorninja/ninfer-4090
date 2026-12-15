#include <ninfer/targets/qwen3_8/frontend.h>

#include <ninfer/targets/qwen3_8/embedding.h>
#include <ninfer/targets/qwen3_8/frontend_resources.h>
#include <ninfer/targets/qwen3_8/prepared_prompt.h>

#include "runtime/embedding/embedding.h"
#include "runtime/generation/output_stream.h"
#include "targets/qwen3_8/impl/frontend/chat_template.h"
#include "targets/qwen3_8/impl/frontend/processor.h"
#include "targets/qwen_vl/decision_media.h"
#include "targets/qwen3_8/impl/frontend/test_access.h"
#include "text/byte_level_bpe.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_8 {
namespace {

using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;
namespace fi = frontend_internal;

constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kToolOpen   = "<tool_call>";

constexpr std::array<std::pair<std::string_view, TokenId>, 4> kVisionSpecialTokens = {{
    {"<|vision_start|>", qwen_vl::kVisionTokenIds.vision_start},
    {"<|vision_end|>", qwen_vl::kVisionTokenIds.vision_end},
    {"<|image_pad|>", qwen_vl::kVisionTokenIds.image_pad},
    {"<|video_pad|>", qwen_vl::kVisionTokenIds.video_pad},
}};

constexpr std::array<std::pair<std::string_view, TokenId>, 7> kConfigOnlyTokens = {{
    {"<|audio_start|>", 248070},
    {"<|audio_end|>", 248071},
    {"<tts_pad>", 248072},
    {"<tts_text_bos>", 248073},
    {"<tts_text_eod>", 248074},
    {"<tts_text_bos_single>", 248075},
    {"<|audio_pad|>", 248076},
}};

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

void validate_tokenizer_config(const FrontendResources& resources) {
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    if (tokenizer_config.value("add_bos_token", true) ||
        tokenizer_config.value("add_prefix_space", true)) {
        throw std::invalid_argument(
            "tokenizer_config.json does not match Qwen3.8 tokenizer prefix semantics");
    }
    if (!tokenizer_config.contains("pad_token") || !tokenizer_config.at("pad_token").is_string() ||
        tokenizer_config.at("pad_token").get<std::string>() != "<|endoftext|>") {
        throw std::invalid_argument(
            "tokenizer_config.json does not use the official <|endoftext|> pad token");
    }
    if (!tokenizer_config.contains("chat_template") ||
        !tokenizer_config.at("chat_template").is_string()) {
        throw std::invalid_argument(
            "tokenizer_config.json.chat_template must contain the loaded chat template");
    }
    if (tokenizer_config.at("chat_template").get_ref<const std::string&>() !=
        resources.chat_template_jinja) {
        throw std::invalid_argument(
            "tokenizer_config.json.chat_template does not match frontend/chat_template.jinja");
    }
}

fi::CompiledChatTemplate compile_chat_template(const FrontendResources& resources) {
    validate_tokenizer_config(resources);
    return fi::CompiledChatTemplate::resolve(resources.chat_template_jinja);
}

[[noreturn]] void throw_processor_error(const media::qwen_vl::PreprocessError& error) {
    switch (error.kind()) {
    case media::qwen_vl::PreprocessErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    }
    throw std::logic_error("unknown Qwen3.8 processor error kind");
}

void validate_registered_tokenizer(const text::BytePairTokenizer& tokenizer) {
    if (!tokenizer.has_exact_token_domain(kTokenDomain)) {
        throw std::invalid_argument(
            "artifact tokenizer does not expose the registered 248077-token domain");
    }
    for (const auto& [text, expected] : kVisionSpecialTokens) {
        const std::vector<int> encoded = tokenizer.encode(text);
        if (encoded.size() != 1 || encoded.front() != expected) {
            throw std::invalid_argument("artifact tokenizer does not match registered Vision token "
                                        "IDs");
        }
    }
    for (const auto& [text, expected] : kConfigOnlyTokens) {
        const std::vector<int> encoded = tokenizer.encode(text);
        if (encoded.size() != 1 || encoded.front() != expected ||
            !tokenizer.is_special_token(expected)) {
            throw std::invalid_argument(
                "artifact tokenizer does not merge official tokenizer_config.json tokens");
        }
    }
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = std::move(source.role);
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(
                fi::ToolCall{.id             = std::move(call.id),
                             .name           = std::move(call.name),
                             .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        for (MessagePart& part : source.parts) {
            if (part.kind == MessagePartKind::Text) {
                fi::ChatPart text = fi::ChatPart::text_part(std::move(part.text));
                text.cache_breakpoint = part.cache_breakpoint;
                target.parts.push_back(std::move(text));
                continue;
            }
            if (part.media.bytes.empty()) {
                throw std::invalid_argument("frontend media input contains no owning bytes");
            }
            fi::MediaData media;
            media.source_name = std::move(part.media.source_name);
            media.media_type  = std::move(part.media.media_type);
            media.bytes       = std::move(part.media.bytes);
            fi::ChatPart media_part = part.media.kind == MediaKind::Image
                                          ? fi::ChatPart::image(std::move(media))
                                          : fi::ChatPart::video(std::move(media));
            media_part.cache_breakpoint = part.cache_breakpoint;
            target.parts.push_back(std::move(media_part));
        }
        result.push_back(std::move(target));
    }
    return result;
}

fi::ChatRenderOptions render_options(const PromptOptions& options,
                                     PrefixCheckpointPolicy prefix_checkpoint_policy) {
    return fi::ChatRenderOptions{.add_generation_prompt    = options.add_generation_prompt,
                                 .enable_thinking          = options.enable_thinking,
                                 .reasoning_effort         = options.reasoning_effort,
                                 .preserve_thinking        = options.preserve_thinking,
                                 .prefix_checkpoint_policy = prefix_checkpoint_policy,
                                 .add_vision_id            = options.add_vision_id,
                                 .prompt_cache_mode        = options.prompt_cache_mode,
                                 .tool_jsons               = options.tool_jsons};
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

PreparedPromptData convert_processed(qwen_vl::PromptData processed) {
    PreparedPromptData result;
    static_cast<qwen_vl::PromptData&>(result) = std::move(processed);
    return result;
}

StopPolicy merge_stop_policy(const text::BytePairTokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                          std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)ninfer::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

void append_delta(PublishedOutput& output, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!output.empty() && output.back().channel == channel) {
        output.back().text += text;
    } else {
        output.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

// Follows scored tokens from their bytes to the published text of their channel. The decoder
// turns token bytes into a decoded UTF-8 stream; the router consumes that stream in order and
// either feeds each byte to a channel's text (whose published text is always a prefix of what
// was fed) or drops it (a </think> marker, whitespace stripped after it). A token owns the
// decoded bytes from where it began to where the decoder last settled a code point that holds
// its bytes, so tokens that split a code point share one range. Its entry takes the channel and
// fed offsets its bytes landed on, and is released once that channel has published them.
class LogprobLedger {
public:
    void begin_token(TokenLogprob value) {
        pending_.push_back(Entry{.value = std::move(value), .decoded_begin = decoded_});
    }

    // `bytes` more decoded bytes; `settled` when the decoder holds no partial code point.
    void decoded(std::size_t bytes, bool settled) {
        decoded_ += bytes;
        if (!settled) { return; }
        for (Entry& entry : pending_) {
            if (entry.decoded_end == kOpen) { entry.decoded_end = decoded_; }
        }
    }

    void route(OutputChannel channel, std::size_t bytes) {
        const std::size_t index    = channel_index(channel);
        const std::uint64_t first  = routed_;
        const std::uint64_t last   = routed_ + bytes;
        const std::uint64_t offset = fed_[index];
        for (Entry& entry : pending_) {
            const std::uint64_t begin = std::max(entry.decoded_begin, first);
            const std::uint64_t end   = std::min(entry.decoded_end, last);
            if (begin >= end) { continue; }
            if (!entry.routed) {
                entry.routed           = true;
                entry.value.channel    = channel;
                entry.value.text_begin = offset + (begin - first);
            } else if (entry.value.channel != channel) {
                continue;
            }
            entry.value.text_end = offset + (end - first);
        }
        fed_[index] += bytes;
        routed_ = last;
    }

    void drop(std::size_t bytes) { routed_ += bytes; }

    // Moves every entry whose published text `output` completes onto the delta of its channel.
    // Entries are released in token order; one that routed to no channel is dropped.
    void release(PublishedOutput& output) {
        std::size_t released = 0;
        for (; released < pending_.size(); ++released) {
            Entry& entry = pending_[released];
            if (entry.decoded_end == kOpen || routed_ < entry.decoded_end) { break; }
            if (!entry.routed) { continue; }
            if (published_bytes(output, entry.value.channel) < entry.value.text_end) { break; }
            attach(output, std::move(entry.value));
        }
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(released));
    }

    // At the end of output: releases every entry with published text, its range cut at what was
    // published, and drops the rest (text a stop string stripped).
    void release_terminal(PublishedOutput& output) {
        for (Entry& entry : pending_) {
            if (!entry.routed) { continue; }
            const std::uint64_t published = published_bytes(output, entry.value.channel);
            if (entry.value.text_begin >= published) { continue; }
            entry.value.text_end = std::min(entry.value.text_end, published);
            attach(output, std::move(entry.value));
        }
        pending_.clear();
    }

    // Records that `output` was published.
    void commit(const PublishedOutput& output) noexcept {
        for (const OutputDelta& delta : output) {
            published_[channel_index(delta.channel)] += delta.text.size();
        }
    }

private:
    static constexpr std::uint64_t kOpen = std::numeric_limits<std::uint64_t>::max();

    struct Entry {
        TokenLogprob value;
        std::uint64_t decoded_begin = 0;
        std::uint64_t decoded_end   = kOpen;
        bool routed                 = false;
    };

    [[nodiscard]] std::uint64_t published_bytes(const PublishedOutput& output,
                                                OutputChannel channel) const noexcept {
        std::uint64_t bytes = published_[channel_index(channel)];
        for (const OutputDelta& delta : output) {
            if (delta.channel == channel) { bytes += delta.text.size(); }
        }
        return bytes;
    }

    static void attach(PublishedOutput& output, TokenLogprob value) {
        for (auto delta = output.end(); delta != output.begin();) {
            --delta;
            if (delta->channel == value.channel) {
                delta->logprobs.push_back(std::move(value));
                return;
            }
        }
        // The channel's text was published in an earlier round. Reasoning precedes content in
        // token order, so a reasoning entry goes in front of a content delta.
        const OutputChannel channel = value.channel;
        OutputDelta delta{.channel = channel};
        delta.logprobs.push_back(std::move(value));
        if (channel == OutputChannel::Reasoning && !output.empty()) {
            PublishedOutput ordered;
            ordered.push_back(std::move(delta));
            for (OutputDelta& existing : output) { ordered.push_back(std::move(existing)); }
            output = std::move(ordered);
            return;
        }
        output.push_back(std::move(delta));
    }

    std::vector<Entry> pending_;
    std::uint64_t decoded_ = 0;
    std::uint64_t routed_  = 0;
    std::array<std::uint64_t, 2> fed_{};
    std::array<std::uint64_t, 2> published_{};
};

struct DecoderState {
    std::string utf8_pending;
    std::string think_marker_pending;
    std::array<std::string, 2> stop_pending;
    bool in_reasoning              = false;
    bool strip_content_leading     = false;
    bool terminal                  = false;
    std::uint64_t decoded_bytes    = 0;
    std::uint32_t reasoning_tokens = 0;
    LogprobLedger logprobs;
};

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy) {
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel != channel) { continue; }
        hold = std::max(hold, runtime::generation::longest_suffix_prefix(text, stop.text));
    }
    return hold;
}

void feed_channel(DecoderState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match) {
    if (text.empty()) { return; }
    std::string combined          = state.stop_pending[channel_index(channel)];
    const std::size_t old_pending = combined.size();
    combined.append(text);
    const std::uint64_t combined_start = state.decoded_bytes - old_pending;

    if (best_match != nullptr) {
        for (std::size_t declaration = 0; declaration < policy.strings.size(); ++declaration) {
            const StopString& stop = policy.strings[declaration];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found == std::string::npos) { continue; }
            const std::uint64_t byte_cut = combined_start + found;
            const auto order             = static_cast<std::uint32_t>(declaration);
            if (!stop_match_precedes(committed_tokens, byte_cut, order, *best_match)) { continue; }

            PublishedOutput candidate = emitted;
            append_delta(candidate, channel, combined.substr(0, found));
            if (stop.include_in_output) { append_delta(candidate, channel, stop.text); }
            *best_match = StopMatch{.found             = true,
                                    .committed_tokens  = committed_tokens,
                                    .byte_cut          = byte_cut,
                                    .declaration_order = order,
                                    .output            = std::move(candidate)};
        }
    }

    const std::size_t hold = stop_hold_size(combined, channel, policy);
    append_delta(emitted, channel, combined.substr(0, combined.size() - hold));
    state.stop_pending[channel_index(channel)] = combined.substr(combined.size() - hold);
    state.decoded_bytes += text.size();
    state.logprobs.route(channel, text.size());
}

void close_channel(DecoderState& state, OutputChannel channel, PublishedOutput& emitted) {
    std::string& pending = state.stop_pending[channel_index(channel)];
    append_delta(emitted, channel, std::move(pending));
    pending.clear();
}

void feed_content(DecoderState& state, std::string text, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    if (state.strip_content_leading) {
        std::size_t begin = 0;
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        text.erase(0, begin);
        state.logprobs.drop(begin);
        if (!text.empty()) { state.strip_content_leading = false; }
    }
    feed_channel(state, OutputChannel::Content, text, policy, emitted, committed_tokens,
                 best_match);
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       PublishedOutput& emitted, std::uint32_t committed_tokens,
                       StopMatch* best_match) {
    if (!state.in_reasoning) {
        feed_content(state, std::string(text), policy, emitted, committed_tokens, best_match);
        return;
    }

    state.think_marker_pending.append(text);
    const std::size_t marker = state.think_marker_pending.find(kThinkClose);
    if (marker != std::string::npos) {
        feed_channel(state, OutputChannel::Reasoning,
                     std::string_view(state.think_marker_pending).substr(0, marker), policy,
                     emitted, committed_tokens, best_match);
        close_channel(state, OutputChannel::Reasoning, emitted);
        state.logprobs.drop(kThinkClose.size());
        std::string content = state.think_marker_pending.substr(marker + kThinkClose.size());
        state.think_marker_pending.clear();
        state.in_reasoning          = false;
        state.strip_content_leading = true;
        feed_content(state, std::move(content), policy, emitted, committed_tokens, best_match);
        return;
    }

    // A tool call opened inside reasoning is withheld rather than published.
    // Only the end of the generation says which it was: if </think> still
    // arrives, the branch above flushes this region as the reasoning it always
    // was, and if it never does, `terminalize` hands it to content where the
    // tool parser can see it. Publishing eagerly would forfeit that choice,
    // because a reasoning delta is on the wire the moment it is appended.
    const std::size_t tool = state.think_marker_pending.find(kToolOpen);
    if (tool != std::string::npos) {
        feed_channel(state, OutputChannel::Reasoning,
                     std::string_view(state.think_marker_pending).substr(0, tool), policy, emitted,
                     committed_tokens, best_match);
        state.think_marker_pending.erase(0, tool);
        return;
    }

    const std::size_t hold =
        std::max(runtime::generation::longest_suffix_prefix(state.think_marker_pending, kThinkClose, true),
                 runtime::generation::longest_suffix_prefix(state.think_marker_pending, kToolOpen, true));
    const std::size_t safe = state.think_marker_pending.size() - hold;
    feed_channel(state, OutputChannel::Reasoning,
                 std::string_view(state.think_marker_pending).substr(0, safe), policy, emitted,
                 committed_tokens, best_match);
    state.think_marker_pending.erase(0, safe);
}

void feed_token_bytes(DecoderState& state, std::string bytes, const StopPolicy& policy,
                      PublishedOutput& emitted, std::uint32_t committed_tokens,
                      StopMatch* best_match) {
    state.utf8_pending += bytes;
    std::string decoded;
    const auto consumed = runtime::generation::append_lossy_utf8(state.utf8_pending, false, decoded);
    state.utf8_pending.erase(0, consumed);
    state.logprobs.decoded(decoded.size(), state.utf8_pending.empty());
    if (decoded.empty()) { return; }
    feed_decoded_text(state, decoded, policy, emitted, committed_tokens, best_match);
}

void terminalize(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                 std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // Generation can end between byte-level tokens of one code point. The held bytes are one
        // maximal subpart, so they become the one U+FFFD a breaking byte would have produced; the
        // logical token prefix remains exact.
        state.utf8_pending.clear();
        state.logprobs.decoded(runtime::generation::kReplacementCharacter.size(), true);
        feed_decoded_text(state, runtime::generation::kReplacementCharacter, policy, emitted, committed_tokens, nullptr);
    }
    if (state.in_reasoning) {
        // The block never closed. A withheld tool region is then a call the
        // model made without terminating its thought, not a thought about a
        // call, so it belongs on the content channel where it can be parsed;
        // anything else is reasoning that simply ran out of generation.
        std::string held = std::move(state.think_marker_pending);
        state.think_marker_pending.clear();
        if (held.rfind(kToolOpen, 0) == 0) {
            close_channel(state, OutputChannel::Reasoning, emitted);
            state.in_reasoning = false;
            feed_content(state, std::move(held), policy, emitted, committed_tokens, nullptr);
            close_channel(state, OutputChannel::Content, emitted);
        } else {
            feed_channel(state, OutputChannel::Reasoning, held, policy, emitted, committed_tokens,
                         nullptr);
            close_channel(state, OutputChannel::Reasoning, emitted);
        }
    } else {
        close_channel(state, OutputChannel::Content, emitted);
    }
    state.stop_pending = {};
    state.terminal     = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.think_marker_pending.clear();
    state.stop_pending = {};
    state.terminal     = true;
    return state;
}

} // namespace

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, bool registered_checkpoint, bool vision_enabled_,
         std::uint32_t vision_max_tokens_, PrefixCheckpointPolicy prefix_checkpoint_policy_)
        : chat_template(compile_chat_template(resources)),
          tokenizer(std::make_shared<const text::BytePairTokenizer>(text::TokenizerResources{
              .tokenizer_json         = resources.tokenizer_json,
              .tokenizer_config_json  = resources.tokenizer_config_json,
              .generation_config_json = resources.generation_config_json})),
          processor(media::qwen_vl::parse_preprocess_options(
              resources.preprocessor_config_json, resources.video_preprocessor_config_json)),
          vision_enabled(vision_enabled_), prefix_checkpoint_policy(prefix_checkpoint_policy_) {
        // The vision encode workspace is sized to vision_max_tokens; keep the processor
        // budget in lockstep so oversized media fails as MediaBudgetExceeded before it
        // reaches the encoder.
        if (vision_max_tokens_ > 0) { processor.max_vision_tokens = vision_max_tokens_; }
        if (registered_checkpoint) { validate_registered_tokenizer(*tokenizer); }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        // Every registered family tokenizer carries the decision delimiters; a component test
        // tokenizer may not, and then only decisions are unavailable.
        try {
            decision_delimiters = runtime::decision::resolve_delimiters(
                kDecisionDelimiterNames,
                [&](std::string_view name) { return tokenizer->token_id(name); });
        } catch (const std::out_of_range&) {
            if (registered_checkpoint) { throw; }
        }
        try {
            embedding_framing = runtime::embedding::Framing{
                .system_open  = tokenizer->encode(kEmbeddingSystemOpen),
                .system_close = tokenizer->encode(kEmbeddingSystemClose),
                .user_open    = tokenizer->encode(kEmbeddingUserOpen),
                .item_close   = tokenizer->encode(kEmbeddingItemClose),
                .pooling      = tokenizer->token_id(kEmbeddingPoolingToken)};
        } catch (const std::out_of_range&) {
            if (registered_checkpoint) { throw; }
        }
    }

    fi::CompiledChatTemplate chat_template;
    std::shared_ptr<const text::BytePairTokenizer> tokenizer;
    media::qwen_vl::PreprocessOptions processor;
    StopPolicy defaults;
    std::optional<runtime::decision::Delimiters> decision_delimiters;
    std::optional<runtime::embedding::Framing> embedding_framing;
    bool vision_enabled                             = true;
    PrefixCheckpointPolicy prefix_checkpoint_policy = PrefixCheckpointPolicy::RollingTool;
};

class OutputSession::Impl {
public:
    Impl(std::shared_ptr<const text::BytePairTokenizer> tokenizer_, StopPolicy policy_,
         OutputOptions output, bool starts_in_reasoning)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)),
          preserve_special(output.raw || output.preserve_special_tokens) {
        state.in_reasoning = starts_in_reasoning && !output.raw;
    }

    [[nodiscard]] runtime::OutputDecision preview(std::span<const TokenId> tokens,
                                                  std::span<const ops::LogprobRecord> logprobs,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason);

    // The entry of `token` scored by `record`, before the ledger places it in published text.
    [[nodiscard]] TokenLogprob scored_token(TokenId token, const ops::LogprobRecord& record) const {
        TokenLogprob value{.id = token, .logprob = record.lp, .bytes = token_bytes(token)};
        const auto end   = std::find(std::begin(record.top_id), std::end(record.top_id), -1);
        const auto count = static_cast<std::size_t>(end - std::begin(record.top_id));
        value.top.reserve(count);
        for (std::size_t rank = 0; rank < count; ++rank) {
            value.top.push_back(TopLogprob{.id      = record.top_id[rank],
                                           .logprob = record.top_lp[rank],
                                           .bytes   = token_bytes(record.top_id[rank])});
        }
        return value;
    }

    [[nodiscard]] std::string token_bytes(TokenId token) const {
        return tokenizer->is_valid_token(token) ? tokenizer->decode_token_bytes(token, false)
                                                : std::string();
    }

    std::shared_ptr<const text::BytePairTokenizer> tokenizer;
    StopPolicy policy;
    bool preserve_special = false;
    DecoderState state;
    DecoderState preview_state;
    PublishedOutput preview_output;
    bool preview_ready = false;
};

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    return PromptSummary{.prompt_tokens = checked_token_count(data_->token_ids.size()),
                         .has_media     = data_->has_media()};
}

std::span<const TokenId> PreparedPrompt::token_ids() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    return data_->token_ids;
}

double PreparedPrompt::prepare_seconds() const noexcept {
    return data_ != nullptr ? data_->prepare.seconds : 0.0;
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_ = std::move(other.values_);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (std::size_t index = 0; index < size_; ++index) { values_[index] = {}; }
    size_ = 0;
}

void PublishedOutput::push_back(OutputDelta value) {
    if (size_ == values_.size()) {
        throw std::logic_error("output decoder produced more than two channel transitions");
    }
    values_[size_++] = std::move(value);
}

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

runtime::OutputDecision OutputSession::Impl::preview(std::span<const TokenId> tokens,
                                                     std::span<const ops::LogprobRecord> logprobs,
                                                     std::uint32_t budget_remaining,
                                                     FinishReason limit_reason) {
    if (state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (!logprobs.empty() && logprobs.size() != tokens.size()) {
        throw std::invalid_argument("log probability records do not match the round's tokens");
    }
    // The round is licensed against a budget the caller chose: the remaining output or context
    // budget, or the round's own extent when a tripped repetition guard ends the request here.
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity &&
        limit_reason != FinishReason::RepetitionCycle) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    preview_state = state;
    preview_output.clear();

    const auto complete = [&](std::uint32_t count, FinishReason reason) {
        preview_ready = true;
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = reason};
    };
    const auto terminate = [&](std::uint32_t count) {
        terminalize(preview_state, policy, preview_output, count);
        preview_state.logprobs.release_terminal(preview_output);
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count = static_cast<std::uint32_t>(index + 1);
        const TokenId token       = tokens[index];
        if (!tokenizer->is_valid_token(token)) {
            throw std::out_of_range("generated token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }

        if (preview_state.in_reasoning) { ++preview_state.reasoning_tokens; }

        const bool stop_token = std::find(policy.token_ids.begin(), policy.token_ids.end(),
                                          token) != policy.token_ids.end();
        DecoderState before_state;
        PublishedOutput before_output;
        if (stop_token && !policy.publish_stop_token) {
            before_state  = preview_state;
            before_output = preview_output;
        }

        // An unpublished stop token's entry leaves with the state it is restored from.
        if (!logprobs.empty()) {
            preview_state.logprobs.begin_token(scored_token(token, logprobs[index]));
        }
        StopMatch match;
        const std::string bytes = tokenizer->decode_token_bytes(token, !preserve_special);
        feed_token_bytes(preview_state, bytes, policy, preview_output, count, &match);

        if (match.found) {
            preview_state  = terminal_state(std::move(preview_state));
            preview_output = std::move(match.output);
            preview_state.logprobs.release_terminal(preview_output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            if (!policy.publish_stop_token) {
                preview_state  = std::move(before_state);
                preview_output = std::move(before_output);
            }
            terminate(count);
            return complete(count, FinishReason::StopToken);
        }
        preview_state.logprobs.release(preview_output);
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == budget_remaining) {
        terminate(count);
        return complete(count, limit_reason);
    }
    return complete(count, FinishReason::None);
}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::uint32_t budget_remaining,
                                               FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    return impl_->preview(tokens, {}, budget_remaining, limit_reason);
}

runtime::OutputDecision OutputSession::preview(std::span<const TokenId> tokens,
                                               std::span<const ops::LogprobRecord> logprobs,
                                               std::uint32_t budget_remaining,
                                               FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    return impl_->preview(tokens, logprobs, budget_remaining, limit_reason);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (impl_->preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->preview_state = impl_->state;
    impl_->preview_output.clear();
    terminalize(impl_->preview_state, impl_->policy, impl_->preview_output, 0);
    impl_->preview_state.logprobs.release_terminal(impl_->preview_output);
    impl_->preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() noexcept {
    if (impl_ == nullptr || !impl_->preview_ready) { std::terminate(); }
    using std::swap;
    swap(impl_->state, impl_->preview_state);
    impl_->state.logprobs.commit(impl_->preview_output);
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    impl_->preview_ready = false;
    return output;
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

Frontend make_frontend(const FrontendResources& resources, bool vision_enabled,
                       std::uint32_t vision_max_tokens,
                       PrefixCheckpointPolicy prefix_checkpoint_policy) {
    return Frontend(std::make_shared<const Frontend::Impl>(
        resources, true, vision_enabled, vision_max_tokens, prefix_checkpoint_policy));
}

Frontend FrontendTestAccess::create_component(const FrontendResources& resources,
                                              bool vision_enabled,
                                              std::uint32_t vision_max_tokens) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, false, vision_enabled,
                                                           vision_max_tokens,
                                                           PrefixCheckpointPolicy::RollingTool));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

const PreparedPromptData& FrontendTestAccess::inspect(const PreparedPrompt& prompt) {
    return PreparedPromptAccess::view(prompt);
}

PreparedPrompt Frontend::prepare(PromptInput input) const {
    const auto start                      = Clock::now();
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }

    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    if (has_media) {
        // The processor's max_prompt_tokens default (32k) is not wired to the
        // engine's context limit, so leaving it in place rejects any media
        // request whose conversation is deeper than 32k tokens even when the
        // context has room. The engine enforces the real context limit later
        // (ContextLengthExceeded); lift the cap here like count_tokens does.
        media::qwen_vl::PreprocessOptions processor_options = impl_->processor;
        processor_options.max_prompt_tokens    = std::numeric_limits<std::size_t>::max();
        fi::Processor processor(*impl_->tokenizer, impl_->chat_template, processor_options);
        qwen_vl::PromptData processed;
        try {
            processed = processor.process(messages,
                                          render_options(options, impl_->prefix_checkpoint_policy));
        } catch (const media::qwen_vl::PreprocessError& error) { throw_processor_error(error); }
        result = convert_processed(std::move(processed));
    } else {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, impl_->prefix_checkpoint_policy));
        fi::EncodedChat encoded = fi::encode_rendered_chat(*impl_->tokenizer, rendered);
        result.token_ids                      = std::move(encoded.input_ids);
        result.identity.turn_rewrite_boundary = encoded.turn_rewrite_boundary;
        result.identity.user_turn_boundary    = encoded.user_turn_boundary;
        result.identity.boundaries            = std::move(encoded.boundaries);
        qwen_vl::assign_text_positions(result);
    }
    (void)checked_token_count(result.token_ids.size());
    result.identity.reusable   = true;
    result.starts_in_reasoning = options.add_generation_prompt && options.enable_thinking;
    result.prepare.seconds     = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input) const {
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!has_media) {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, impl_->prefix_checkpoint_policy));
        return checked_token_count(impl_->tokenizer->encode(rendered.text).size());
    }

    media::qwen_vl::PreprocessOptions processor_options = impl_->processor;
    processor_options.max_prompt_tokens    = std::numeric_limits<std::size_t>::max();
    fi::Processor processor(*impl_->tokenizer, impl_->chat_template, processor_options);
    try {
        return checked_token_count(
            processor.process(messages, render_options(options, impl_->prefix_checkpoint_policy))
                .token_ids.size());
    } catch (const media::qwen_vl::PreprocessError& error) { throw_processor_error(error); }
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    if (!impl_) { return {}; }
    PromptCapabilities capabilities = impl_->chat_template.capabilities();
    capabilities.media_input        = true;
    return capabilities;
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.token_ids           = std::move(token_ids);
    qwen_vl::assign_text_positions(result);
    result.identity.reusable = allow_prefix_identity;
    result.prepare.seconds   = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

DecisionPrompt Frontend::prepare_decision(const DecisionInput& input) const {
    const auto start = Clock::now();
    if (!impl_->decision_delimiters.has_value()) {
        throw std::logic_error("this tokenizer has no System One decision delimiters");
    }
    if (input.questions.empty()) {
        throw std::invalid_argument("a decision needs at least one question");
    }
    const std::size_t images = runtime::decision::count_images(input);
    if (images != 0 && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (images > runtime::decision::kMaxImages) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "a decision holds at most 128 images");
    }
    media::qwen_vl::PreprocessOptions options = impl_->processor;
    options.max_media_items      = runtime::decision::kMaxImages;
    options.max_prompt_tokens    = runtime::decision::kMaxStateTokens;
    fi::ProcessedDecisionState processed;
    try {
        processed = fi::process_decision_state(*impl_->tokenizer, impl_->chat_template,
                                               impl_->decision_delimiters->state, input, options);
    } catch (const media::qwen_vl::PreprocessError& error) { throw_processor_error(error); }
    DecisionPrompt prompt;
    prompt.cache_breakpoints              = std::move(processed.cache_breakpoints);
    prompt.cache_key                      = input.cache_key;
    prompt.cache_mode                     = input.cache_mode;
    prompt.summary.discarded_state_tokens = processed.discarded_state_tokens;
    prompt.summary.images = static_cast<std::uint32_t>(processed.input.prepare.media_items);
    prompt.summary.vision_tokens =
        static_cast<std::uint32_t>(processed.input.prepare.vision_tokens);
    const std::size_t state_images = processed.input.vision_items.size();
    qwen_vl::DecisionBranchImages branch_images(options, processed.input);
    prompt.state                   = convert_processed(std::move(processed.input));
    const text::BytePairTokenizer& tokenizer = *impl_->tokenizer;
    runtime::decision::layout_decision_branches(
        [&](std::string_view text) { return tokenizer.encode(text); },
        [&](const ContentPart& part, std::size_t index) { return branch_images.add(part, index); },
        *impl_->decision_delimiters, input, prompt.state.token_ids.size(), state_images, prompt);
    if (runtime::decision::has_branch_images(prompt)) {
        qwen_vl::PromptData store     = std::move(branch_images).finish();
        prompt.branch_media.positions = qwen_vl::decision_branch_positions(
            prompt, store,
            static_cast<std::int32_t>(prompt.state.token_ids.size()) + prompt.state.rope_delta);
        prompt.branch_media.store = convert_processed(std::move(store));
    }
    prompt.prepare_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    prompt.state.prepare.seconds = prompt.prepare_seconds;
    return prompt;
}

DecisionPrompt Frontend::prepare_embedding(const EmbeddingInput& input) const {
    const auto start = Clock::now();
    if (!impl_->embedding_framing.has_value()) {
        throw std::logic_error("this tokenizer has no embedding framing tokens");
    }
    const std::size_t images = runtime::embedding::count_images(input);
    if (images != 0 && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (images > runtime::embedding::kMaxImages) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "an embedding request holds at most 128 images");
    }
    const text::BytePairTokenizer& tokenizer    = *impl_->tokenizer;
    const runtime::decision::TextEncoder encode = [&](std::string_view text) {
        return tokenizer.encode(text);
    };
    const runtime::embedding::Framing& framing = *impl_->embedding_framing;
    DecisionPrompt prompt;
    prompt.state.token_ids = runtime::embedding::layout_state(encode, framing, input.instruction);
    qwen_vl::assign_text_positions(prompt.state);
    media::qwen_vl::PreprocessOptions options = impl_->processor;
    options.max_media_items      = runtime::embedding::kMaxImages;
    qwen_vl::PromptData text_state;
    qwen_vl::DecisionBranchImages item_images(options, text_state);
    runtime::embedding::layout_items(
        encode,
        [&](const ContentPart& part, std::size_t index) { return item_images.add(part, index); },
        framing, input, prompt.state.token_ids.size(), prompt);
    if (runtime::decision::has_branch_images(prompt)) {
        qwen_vl::PromptData store     = std::move(item_images).finish();
        prompt.branch_media.positions = qwen_vl::decision_branch_positions(
            prompt, store, static_cast<std::int32_t>(prompt.state.token_ids.size()));
        prompt.branch_media.store = convert_processed(std::move(store));
    }
    prompt.prepare_seconds       = std::chrono::duration<double>(Clock::now() - start).count();
    prompt.state.prepare.seconds = prompt.prepare_seconds;
    return prompt;
}

std::uint32_t Frontend::count_text_tokens(std::string_view text) const {
    const std::size_t count = impl_->tokenizer->encode(text).size();
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("text exceeds 4294967295 tokens");
    }
    return static_cast<std::uint32_t>(count);
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    return OutputSession(std::make_unique<OutputSession::Impl>(
        impl_->tokenizer, std::move(policy), output, prompt.data_->starts_in_reasoning));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

} // namespace ninfer::targets::qwen3_8
