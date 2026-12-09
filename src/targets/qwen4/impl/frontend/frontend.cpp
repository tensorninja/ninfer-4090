#include <ninfer/targets/qwen4/frontend.h>

#include "artifact/materializer.h"
#include "artifact/typed_binding.h"
#include "media/decode/decode.h"
#include "media/qwen_vl/preprocess.h"
#include "runtime/generation/output_stream.h"
#include "targets/qwen4/impl/frontend/encoder.h"
#include "targets/qwen4/impl/frontend/output_session.h"
#include "text/unicode.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4 {
namespace {

constexpr TokenId kEndThink = 248069;
constexpr TokenId kOpenCall = 248058;

namespace mq = media::qwen_vl;

[[noreturn]] void throw_processor_error(const mq::PreprocessError& error) {
    switch (error.kind()) {
    case mq::PreprocessErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    }
    throw std::logic_error("unknown Qwen4 processor error kind");
}

void validate_vision_token(const text::BytePairTokenizer& tokenizer, std::string_view text,
                           TokenId expected) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1 || ids.front() != expected) {
        throw std::invalid_argument("Qwen4 tokenizer Vision token ids do not match the model");
    }
}

std::string bytes_text(std::vector<std::byte> bytes) {
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::string tools_array(const std::vector<std::string>& schemas) {
    std::string out = "[";
    for (std::size_t i = 0; i < schemas.size(); ++i) {
        if (i != 0) { out += ", "; }
        out += schemas[i];
    }
    return out + "]";
}

// The prefix-reuse identity of a rendered chat. The prompt end of a generation prompt is the
// rewrite frontier: the lane keeps its turn checkpoint there, every later turn renders it again
// as an assistant opener, and its image is the completed lane's. Implicit mode adds the system
// block (published by whoever builds it first) and the history openers (looked up only).
// Client breakpoints always publish; one on the final message's close moves to the prompt end,
// which is the same prefix the next turn reproduces.
qwen_vl::PromptIdentity chat_identity(const EncodedBoundaries& marks, std::uint32_t size,
                                      PromptCacheMode mode) {
    using qwen_vl::PromptBoundaryKind;
    const std::uint32_t frontier = marks.generation_prompt ? size : 0;
    struct Mark {
        std::uint32_t depth;
        PromptBoundaryKind kind;
        bool publish;
    };
    std::vector<Mark> all;
    if (mode == PromptCacheMode::Implicit) {
        all.push_back({static_cast<std::uint32_t>(marks.system_end),
                       PromptBoundaryKind::SystemTools, true});
        for (const std::size_t depth : marks.openers) {
            all.push_back({static_cast<std::uint32_t>(depth), PromptBoundaryKind::TurnOpener,
                           false});
        }
        if (frontier != 0) { all.push_back({frontier, PromptBoundaryKind::TurnOpener, true}); }
    }
    for (std::size_t index = 0; index < marks.breakpoints.size(); ++index) {
        auto depth = static_cast<std::uint32_t>(marks.breakpoints[index]);
        if (frontier != 0 && depth == marks.final_close) { depth = frontier; }
        all.push_back({depth, PromptBoundaryKind::Explicit, true});
    }
    std::stable_sort(all.begin(), all.end(),
                     [](const Mark& a, const Mark& b) { return a.depth < b.depth; });
    qwen_vl::PromptIdentity identity;
    identity.reusable = true;
    if (frontier != 0) { identity.turn_rewrite_boundary = frontier; }
    for (const Mark& mark : all) {
        if (mark.depth == 0 || mark.depth > size) { continue; }
        if (!identity.boundaries.empty() && identity.boundaries.back().depth == mark.depth) {
            qwen_vl::PromptBoundary& last = identity.boundaries.back();
            last.publish                  = last.publish || mark.publish;
            if (mark.kind == PromptBoundaryKind::Explicit) { last.kind = mark.kind; }
            continue;
        }
        identity.boundaries.push_back({.depth = mark.depth, .kind = mark.kind, .publish = mark.publish});
    }
    return identity;
}

} // namespace

FrontendResourcePlan bind_frontend_resources(artifact::Binder& binder) {
    const auto bind = [&](std::string_view name) {
        return artifact::bind_raw_resource(binder, name).index;
    };
    return FrontendResourcePlan{
        .tokenizer_json                 = bind("frontend/tokenizer.json"),
        .tokenizer_config_json          = bind("frontend/tokenizer_config.json"),
        .generation_config_json         = bind("frontend/generation_config.json"),
        .preprocessor_config_json       = bind("frontend/preprocessor_config.json"),
        .video_preprocessor_config_json = bind("frontend/video_preprocessor_config.json"),
    };
}

FrontendResources take_frontend_resources(artifact::MaterializedArtifact& backing,
                                          const FrontendResourcePlan& plan) {
    const auto take = [&](std::size_t index) {
        return bytes_text(backing.take_resource_bytes(artifact::ObjectHandle{.index = index}));
    };
    return FrontendResources{
        .tokenizer_json                 = take(plan.tokenizer_json),
        .tokenizer_config_json          = take(plan.tokenizer_config_json),
        .generation_config_json         = take(plan.generation_config_json),
        .preprocessor_config_json       = take(plan.preprocessor_config_json),
        .video_preprocessor_config_json = take(plan.video_preprocessor_config_json),
    };
}

void PublishedOutput::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!deltas_.empty() && deltas_.back().channel == channel) {
        deltas_.back().text.append(text);
        return;
    }
    deltas_.push_back(OutputDelta{.channel = channel, .text = std::string(text)});
}

void PublishedOutput::append_call(std::string name, std::string arguments_json) {
    deltas_.push_back(
        OutputDelta{.channel   = OutputChannel::ToolCall,
                    .tool_call = ToolCall{.name           = std::move(name),
                                          .arguments_json = std::move(arguments_json)}});
}

// ------------------------------------------------------------------------- generation output

namespace {

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

OutputChannel other_channel(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? OutputChannel::Content : OutputChannel::Reasoning;
}

} // namespace

// The earliest stop-string match of a round: fewest committed tokens, then the earliest byte,
// then the first declared string. `output` is the round's publication up to the match.
struct GenerationOutput::StopMatch {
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

GenerationOutput::GenerationOutput(std::shared_ptr<const text::BytePairTokenizer> tokenizer,
                                   std::optional<ReasoningMode> reasoning,
                                   text::pyjson::Value tools, StopPolicy policy,
                                   OutputOptions output)
    : tokenizer_(std::move(tokenizer)), policy_(std::move(policy)), raw_(output.raw),
      state_(std::make_unique<State>()) {
    if (tokenizer_ == nullptr) { throw std::invalid_argument("output session needs a tokenizer"); }
    if (raw_) { policy_.publish_stop_token = true; }
    if (reasoning && !raw_) {
        state_->parser.emplace(*tokenizer_, *reasoning, std::move(tools));
        state_->reasoning = *reasoning != ReasoningMode::Off;
    }
}

void GenerationOutput::emit(State& state, PublishedOutput& out, OutputChannel channel,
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
        hold = std::max(hold, runtime::generation::longest_suffix_prefix(combined, stop.text));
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

// Publishes the text held for a partial stop-string match, the last routed channel first.
void GenerationOutput::release(State& state, PublishedOutput& out) const {
    for (const OutputChannel channel : {state.channel, other_channel(state.channel)}) {
        std::string& held = state.stop_pending[channel_index(channel)];
        out.append(channel, held);
        held.clear();
    }
}

void GenerationOutput::feed(State& state, PublishedOutput& out, TokenId token, std::uint32_t count,
                            StopMatch* match) const {
    if (state.reasoning) {
        // A call opened inside the think block ends the reasoning (OutputSession::push).
        if (token == kOpenCall) {
            state.reasoning = false;
        } else {
            state.reasoning_tokens += 1;
            if (token == kEndThink) { state.reasoning = false; }
        }
    }
    if (state.parser) {
        ParsedDelta delta = state.parser->push(std::span<const TokenId>(&token, 1));
        emit(state, out, OutputChannel::Reasoning, delta.reasoning, count, match);
        emit(state, out, OutputChannel::Content, delta.content, count, match);
        if (!delta.calls.empty()) { release(state, out); }
        for (ParsedToolCall& call : delta.calls) {
            out.append_call(std::move(call.name), std::move(call.arguments_json));
        }
        return;
    }
    state.utf8_pending.append(tokenizer_->decode_token_bytes(token));
    std::string text;
    const std::size_t consumed =
        runtime::generation::append_lossy_utf8(state.utf8_pending, false, text);
    state.utf8_pending.erase(0, consumed);
    emit(state, out, OutputChannel::Content, text, count, match);
}

void GenerationOutput::finish(State& state, PublishedOutput& out, std::uint32_t count) const {
    if (state.parser) {
        const ParsedDelta delta = state.parser->finish();
        emit(state, out, OutputChannel::Reasoning, delta.reasoning, count, nullptr);
        emit(state, out, OutputChannel::Content, delta.content, count, nullptr);
    } else if (!state.utf8_pending.empty()) {
        std::string text;
        (void)runtime::generation::append_lossy_utf8(state.utf8_pending, true, text);
        state.utf8_pending.clear();
        emit(state, out, OutputChannel::Content, text, count, nullptr);
    }
    release(state, out);
    state.terminal = true;
}

runtime::OutputDecision GenerationOutput::preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason) {
    if (state_ == nullptr || state_->terminal) {
        throw std::logic_error("output session is already terminal");
    }
    if (preview_state_) { throw std::logic_error("output session already has a preview"); }
    if (tokens.empty()) { throw std::invalid_argument("cannot preview an empty generated-token round"); }
    if (tokens.size() > budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    preview_state_ = std::make_unique<State>(*state_);
    preview_output_.clear();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count    = static_cast<std::uint32_t>(index + 1);
        const TokenId token = tokens[index];
        if (!tokenizer_->is_valid_token(token)) {
            throw std::out_of_range("generated token is outside the Qwen4 vocabulary: " +
                                    std::to_string(token));
        }
        const bool stop = std::find(policy_.token_ids.begin(), policy_.token_ids.end(), token) !=
                          policy_.token_ids.end();
        if (stop && !policy_.publish_stop_token) {
            finish(*preview_state_, preview_output_, count);
            return runtime::OutputDecision{.accepted_tokens = count,
                                           .finish_reason   = FinishReason::StopToken};
        }
        StopMatch match;
        feed(*preview_state_, preview_output_, token, count, &match);
        if (match.found) {
            preview_state_->stop_pending = {};
            preview_state_->utf8_pending.clear();
            preview_state_->terminal = true;
            preview_output_          = std::move(match.output);
            return runtime::OutputDecision{.accepted_tokens = match.committed_tokens,
                                           .finish_reason   = FinishReason::StopString};
        }
        if (stop) {
            finish(*preview_state_, preview_output_, count);
            return runtime::OutputDecision{.accepted_tokens = count,
                                           .finish_reason   = FinishReason::StopToken};
        }
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == budget_remaining) {
        finish(*preview_state_, preview_output_, count);
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = limit_reason};
    }
    return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = FinishReason::None};
}

runtime::OutputDecision GenerationOutput::preview_terminal(FinishReason reason) {
    if (state_ == nullptr || state_->terminal) {
        throw std::logic_error("output session is already terminal");
    }
    if (preview_state_) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    preview_state_ = std::make_unique<State>(*state_);
    preview_output_.clear();
    finish(*preview_state_, preview_output_, 0);
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput GenerationOutput::commit_preview() noexcept {
    if (!preview_state_) { std::terminate(); }
    state_                 = std::move(preview_state_);
    PublishedOutput output = std::move(preview_output_);
    preview_output_.clear();
    return output;
}

// ---------------------------------------------------------------------------------- frontend

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, bool vision_enabled_, std::uint32_t vision_max_tokens)
        : tokenizer(std::make_shared<const text::BytePairTokenizer>(text::TokenizerResources{
              .tokenizer_json         = resources.tokenizer_json,
              .tokenizer_config_json  = resources.tokenizer_config_json,
              .generation_config_json = resources.generation_config_json})),
          processor(mq::parse_preprocess_options(resources.preprocessor_config_json,
                                                 resources.video_preprocessor_config_json)),
          vision_enabled(vision_enabled_) {
        if (!tokenizer->has_exact_token_domain(kTokenDomain)) {
            throw std::invalid_argument("Qwen4 tokenizer does not have the registered token domain");
        }
        const qwen_vl::VisionTokenIds& ids = qwen_vl::kVisionTokenIds;
        validate_vision_token(*tokenizer, "<|vision_start|>", ids.vision_start);
        validate_vision_token(*tokenizer, "<|vision_end|>", ids.vision_end);
        validate_vision_token(*tokenizer, "<|image_pad|>", ids.image_pad);
        validate_vision_token(*tokenizer, "<|video_pad|>", ids.video_pad);
        // The encoder workspace holds one item of at most this many merged tokens; the processor
        // rejects a larger one before it reaches the Program.
        if (vision_max_tokens > 0) { processor.max_vision_tokens = vision_max_tokens; }
        // The Engine enforces the context capacity; the processor's own prompt cap does not apply.
        processor.max_prompt_tokens = std::numeric_limits<std::size_t>::max();
        mq::validate_options(processor);
    }

    std::shared_ptr<const text::BytePairTokenizer> tokenizer;
    mq::PreprocessOptions processor;
    bool vision_enabled = false;
};

Frontend make_frontend(const FrontendResources& resources, bool vision_enabled,
                       std::uint32_t vision_max_tokens) {
    return Frontend(
        std::make_shared<const Frontend::Impl>(resources, vision_enabled, vision_max_tokens));
}

namespace {

// The reference processor's token-space expansion: each media item is preprocessed in rendered
// order, its single pad id becomes qwen_vl::placeholder_ids (an image's merged-token run of
// <|image_pad|>, a video's per-frame `<t seconds>` and <|video_pad|> runs), and every boundary
// after a pad moves by the run's growth. The placeholder ids stay in the prompt: the PLE n-gram
// hash reads them like any other token, as the reference forward does.
void expand_media(PreparedPrompt& prompt, EncodedChat& chat, std::span<const ChatMessage> messages,
                  const text::BytePairTokenizer& tokenizer, const mq::PreprocessOptions& options) {
    if (chat.media.size() > options.max_media_items) {
        throw mq::PreprocessError(mq::PreprocessErrorKind::BudgetExceeded,
                                  "media item count exceeds processor budget");
    }
    const media::decode::Policy policy = mq::decode_policy(options);
    mq::PreprocessStats stats;
    stats.media_items = chat.media.size();
    std::vector<std::size_t> pads;
    std::vector<std::vector<TokenId>> runs;
    pads.reserve(chat.media.size());
    runs.reserve(chat.media.size());
    for (const MediaPlaceholder& placeholder : chat.media) {
        const MessagePart& part = messages[placeholder.message_index].parts[placeholder.part_index];
        if (part.kind == MessagePartKind::Text || part.media.kind != placeholder.kind) {
            throw std::logic_error("Qwen4 media placeholder does not name its message part");
        }
        const TokenId pad = placeholder.kind == MediaKind::Image ? qwen_vl::kVisionTokenIds.image_pad
                                                                 : qwen_vl::kVisionTokenIds.video_pad;
        if (placeholder.pad_offset >= chat.ids.size() || chat.ids[placeholder.pad_offset] != pad ||
            (!pads.empty() && placeholder.pad_offset <= pads.back())) {
            throw std::logic_error("Qwen4 media placeholder is not its rendered pad");
        }
        mq::PreparedMedia media;
        try {
            media = placeholder.kind == MediaKind::Image
                        ? mq::prepare_image(media::decode::decode_image(part.media.bytes, policy),
                                            ImageDetail::High, options, stats)
                        : mq::prepare_video(part.media.bytes, options, policy, stats);
        } catch (const media::decode::Error& error) {
            if (error.kind() == media::decode::ErrorKind::BudgetExceeded) {
                throw mq::PreprocessError(mq::PreprocessErrorKind::BudgetExceeded, error.what());
            }
            throw;
        }
        qwen_vl::append_media(prompt, std::move(media), part.media.bytes);
        pads.push_back(placeholder.pad_offset);
        runs.push_back(qwen_vl::placeholder_ids(prompt.vision_items.back(), tokenizer));
    }

    std::vector<TokenId> ids;
    std::size_t growth = 0;
    for (const auto& run : runs) { growth += run.size() - 1U; }
    ids.reserve(chat.ids.size() + growth);
    std::size_t cursor = 0;
    for (std::size_t item = 0; item < pads.size(); ++item) {
        ids.insert(ids.end(), chat.ids.begin() + static_cast<std::ptrdiff_t>(cursor),
                   chat.ids.begin() + static_cast<std::ptrdiff_t>(pads[item]));
        ids.insert(ids.end(), runs[item].begin(), runs[item].end());
        cursor = pads[item] + 1U;
    }
    ids.insert(ids.end(), chat.ids.begin() + static_cast<std::ptrdiff_t>(cursor), chat.ids.end());

    const auto moved = [&](std::size_t depth) {
        std::size_t out = depth;
        for (std::size_t item = 0; item < pads.size() && pads[item] < depth; ++item) {
            out += runs[item].size() - 1U;
        }
        return out;
    };
    EncodedBoundaries& marks = chat.boundaries;
    marks.system_end         = moved(marks.system_end);
    marks.final_close        = moved(marks.final_close);
    for (std::size_t& depth : marks.openers) { depth = moved(depth); }
    for (std::size_t& depth : marks.breakpoints) { depth = moved(depth); }
    prompt.token_ids = std::move(ids);
    qwen_vl::finish_prompt(prompt, stats, options);
}

} // namespace

PreparedPrompt Frontend::prepare(PromptInput input) const {
    const auto started = std::chrono::steady_clock::now();
    const Qwen4ChatEncoder encoder(*impl_->tokenizer);
    EncodedChat chat = encoder.render_tokens(input.messages, input.options);
    PreparedPrompt prompt;
    if (chat.media.empty()) {
        prompt = text_prompt(std::move(chat.ids), true);
    } else {
        if (!impl_->vision_enabled) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        try {
            expand_media(prompt, chat, input.messages, *impl_->tokenizer, impl_->processor);
        } catch (const mq::PreprocessError& error) { throw_processor_error(error); }
        prompt.identity.reusable = true;
    }
    const EncodedBoundaries marks = chat.boundaries;
    const auto size               = static_cast<std::uint32_t>(prompt.token_ids.size());
    prompt.reasoning  = reasoning_mode(input.options.reasoning_effort, input.options.enable_thinking);
    prompt.tools_json = tools_array(input.options.tool_jsons);
    prompt.identity   = chat_identity(marks, size, input.options.prompt_cache_mode);
    prompt.prepare_seconds_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return prompt;
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    for (const TokenId id : token_ids) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= kTokenDomain) {
            throw std::invalid_argument("prompt contains a token outside the Qwen4 vocabulary");
        }
    }
    return text_prompt(std::move(token_ids), allow_prefix_identity);
}

PreparedPrompt text_prompt(std::vector<TokenId> ids, bool reusable) {
    PreparedPrompt prompt;
    prompt.token_ids         = std::move(ids);
    prompt.identity.reusable = reusable;
    qwen_vl::assign_text_positions(prompt);
    return prompt;
}

std::uint32_t Frontend::count_tokens(PromptInput input) const {
    return static_cast<std::uint32_t>(prepare(std::move(input)).token_ids.size());
}

std::uint32_t Frontend::count_text_tokens(std::string_view text) const {
    return static_cast<std::uint32_t>(impl_->tokenizer->encode(text).size());
}

PromptCapabilities prompt_capabilities(bool vision_enabled) noexcept {
    PromptCapabilities out;
    out.enable_thinking         = true;
    out.reasoning_effort.low    = true;
    out.reasoning_effort.medium = true;
    out.reasoning_effort.high   = true;
    out.reasoning_effort.xhigh  = true;
    // The encoder has off, low, high and xhigh: minimal renders off, medium renders high.
    out.reasoning_effort.minimal_disables_thinking = true;
    out.reasoning_effort.default_effort            = ReasoningEffort{ReasoningEffort::High};
    out.tool_call_format                           = ToolCallFormat::Native;
    out.media_input                                = vision_enabled;
    return out;
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    return qwen4::prompt_capabilities(impl_->vision_enabled);
}

GenerationOutput Frontend::make_output_session(const PreparedPrompt& prompt,
                                               const StopPolicy& caller_stop,
                                               const OutputOptions& output) const {
    StopPolicy policy;
    policy.include_model_defaults = caller_stop.include_model_defaults;
    policy.publish_stop_token     = caller_stop.publish_stop_token;
    for (const StopString& stop : caller_stop.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        if (stop.channel == OutputChannel::ToolCall) {
            throw std::invalid_argument("stop strings match content or reasoning, not tool calls");
        }
        (void)text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const bool duplicate = std::any_of(
            policy.strings.begin(), policy.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (!duplicate) { policy.strings.push_back(stop); }
    }
    const auto add = [&](TokenId token) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the Qwen4 vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(policy.token_ids.begin(), policy.token_ids.end(), token) ==
            policy.token_ids.end()) {
            policy.token_ids.push_back(token);
        }
    };
    if (caller_stop.include_model_defaults) {
        for (const TokenId token : kStopIds) { add(token); }
    }
    for (const TokenId token : caller_stop.token_ids) { add(token); }
    text::pyjson::Value tools;
    if (!prompt.tools_json.empty()) { tools = text::pyjson::parse(prompt.tools_json); }
    return GenerationOutput(impl_->tokenizer, prompt.reasoning, std::move(tools),
                            std::move(policy), output);
}

} // namespace ninfer::targets::qwen4
