#include <ninfer/targets/qwen4/frontend.h>

#include "artifact/materializer.h"
#include "artifact/typed_binding.h"
#include "media/decode/decode.h"
#include "media/qwen_vl/preprocess.h"
#include "runtime/decision/decision.h"
#include "runtime/embedding/embedding.h"
#include "runtime/generation/output_stream.h"
#include "targets/qwen4/impl/frontend/encoder.h"
#include "targets/qwen4/impl/frontend/output_session.h"
#include "targets/qwen_vl/decision_media.h"
#include "text/unicode.h"
#include <ninfer/targets/qwen4/embedding.h>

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

// The native encoder's system block with effort off, no tools and no messages: the preamble every
// Qwen4 chat opens with, and the opening of every decision and embedding state.
std::vector<TokenId> effort_off_preamble(const text::BytePairTokenizer& tokenizer) {
    return Qwen4ChatEncoder(tokenizer)
        .render_tokens(text::pyjson::Value::array(), text::pyjson::Value::array(),
                       EncodeOptions{.reasoning = ReasoningMode::Off, .add_generation_prompt = false})
        .ids;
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

void PublishedOutput::attach(TokenLogprob entry) {
    for (auto delta = deltas_.rbegin(); delta != deltas_.rend(); ++delta) {
        if (delta->channel == entry.channel) {
            delta->logprobs.push_back(std::move(entry));
            return;
        }
    }
    OutputDelta delta{.channel = entry.channel};
    delta.logprobs.push_back(std::move(entry));
    deltas_.insert(delta.channel == OutputChannel::Reasoning ? deltas_.begin() : deltas_.end(),
                   std::move(delta));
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

void LogprobLedger::token() {
    if (!next_) { throw std::logic_error("a decoded token has no prepared log probability"); }
    pending_.push_back(Entry{.value = std::move(*next_), .decoded_begin = decoded_});
    next_.reset();
}

void LogprobLedger::decoded(OutputChannel destination, std::size_t bytes, bool settled) {
    const std::uint64_t first = decoded_;
    const std::uint64_t last  = decoded_ + bytes;
    if (destination != OutputChannel::ToolCall && bytes != 0) {
        const std::uint64_t offset = fed_[channel_index(destination)];
        for (Entry& entry : pending_) {
            const std::uint64_t begin = std::max(entry.decoded_begin, first);
            const std::uint64_t end   = std::min(entry.decoded_end, last);
            if (begin >= end) { continue; }
            if (!entry.routed) {
                entry.routed           = true;
                entry.value.channel    = destination;
                entry.value.text_begin = offset + (begin - first);
            } else if (entry.value.channel != destination) {
                continue;
            }
            entry.value.text_end = offset + (end - first);
        }
        fed_[channel_index(destination)] += bytes;
    }
    decoded_ = last;
    if (!settled) { return; }
    for (Entry& entry : pending_) {
        if (entry.decoded_end == kOpen) { entry.decoded_end = decoded_; }
    }
}

std::uint64_t LogprobLedger::published_bytes(const PublishedOutput& output,
                                             OutputChannel channel) const noexcept {
    std::uint64_t bytes = published_[channel_index(channel)];
    for (const OutputDelta& delta : output) {
        if (delta.channel == channel) { bytes += delta.text.size(); }
    }
    return bytes;
}

void LogprobLedger::release(PublishedOutput& output) {
    std::size_t released = 0;
    for (; released < pending_.size(); ++released) {
        Entry& entry = pending_[released];
        if (entry.decoded_end == kOpen) { break; }
        if (!entry.routed) { continue; }
        if (published_bytes(output, entry.value.channel) < entry.value.text_end) { break; }
        output.attach(std::move(entry.value));
    }
    pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(released));
}

void LogprobLedger::release_terminal(PublishedOutput& output) {
    for (Entry& entry : pending_) {
        if (!entry.routed) { continue; }
        const std::uint64_t published = published_bytes(output, entry.value.channel);
        if (entry.value.text_begin >= published) { continue; }
        entry.value.text_end = std::min(entry.value.text_end, published);
        output.attach(std::move(entry.value));
    }
    pending_.clear();
}

void LogprobLedger::commit(const PublishedOutput& output) noexcept {
    for (const OutputDelta& delta : output) {
        if (delta.channel != OutputChannel::ToolCall) {
            published_[channel_index(delta.channel)] += delta.text.size();
        }
    }
}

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
                            StopMatch* match, LogprobLedger* ledger) const {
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
        ParsedDelta delta = state.parser->push(std::span<const TokenId>(&token, 1), ledger);
        emit(state, out, OutputChannel::Reasoning, delta.reasoning, count, match);
        emit(state, out, OutputChannel::Content, delta.content, count, match);
        if (!delta.calls.empty()) { release(state, out); }
        for (ParsedToolCall& call : delta.calls) {
            out.append_call(std::move(call.name), std::move(call.arguments_json));
        }
        return;
    }
    const std::string bytes = tokenizer_->decode_token_bytes(token);
    if (ledger != nullptr && !bytes.empty()) { ledger->token(); }
    state.utf8_pending.append(bytes);
    std::string text;
    const std::size_t consumed =
        runtime::generation::append_lossy_utf8(state.utf8_pending, false, text);
    state.utf8_pending.erase(0, consumed);
    if (ledger != nullptr) {
        ledger->decoded(OutputChannel::Content, text.size(), state.utf8_pending.empty());
    }
    emit(state, out, OutputChannel::Content, text, count, match);
}

void GenerationOutput::finish(State& state, PublishedOutput& out, std::uint32_t count,
                              LogprobLedger* ledger) const {
    if (state.parser) {
        const ParsedDelta delta = state.parser->finish(ledger);
        emit(state, out, OutputChannel::Reasoning, delta.reasoning, count, nullptr);
        emit(state, out, OutputChannel::Content, delta.content, count, nullptr);
    } else if (!state.utf8_pending.empty()) {
        std::string text;
        (void)runtime::generation::append_lossy_utf8(state.utf8_pending, true, text);
        state.utf8_pending.clear();
        if (ledger != nullptr) { ledger->decoded(OutputChannel::Content, text.size(), true); }
        emit(state, out, OutputChannel::Content, text, count, nullptr);
    }
    release(state, out);
    if (ledger != nullptr) { ledger->release_terminal(out); }
    state.terminal = true;
}

TokenLogprob GenerationOutput::scored_token(TokenId token, const ops::LogprobRecord& record) const {
    const auto bytes = [&](TokenId id) {
        return tokenizer_->is_valid_token(id) ? tokenizer_->decode_token_bytes(id, false)
                                              : std::string();
    };
    TokenLogprob value{.id = token, .logprob = record.lp, .bytes = bytes(token)};
    for (std::int32_t rank = 0; rank < ops::kTokenLogprobsMaxTop && record.top_id[rank] >= 0;
         ++rank) {
        value.top.push_back(TopLogprob{.id      = record.top_id[rank],
                                       .logprob = record.top_lp[rank],
                                       .bytes   = bytes(record.top_id[rank])});
    }
    return value;
}

runtime::OutputDecision GenerationOutput::preview(std::span<const TokenId> tokens,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason) {
    return preview_round(tokens, {}, budget_remaining, limit_reason);
}

runtime::OutputDecision GenerationOutput::preview(std::span<const TokenId> tokens,
                                                  std::span<const ops::LogprobRecord> logprobs,
                                                  std::uint32_t budget_remaining,
                                                  FinishReason limit_reason) {
    if (logprobs.size() != tokens.size()) {
        throw std::invalid_argument("log probability records do not match the round's tokens");
    }
    return preview_round(tokens, logprobs, budget_remaining, limit_reason);
}

runtime::OutputDecision GenerationOutput::preview_round(std::span<const TokenId> tokens,
                                                        std::span<const ops::LogprobRecord> logprobs,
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
    // The ledger follows the decoded text from the first token on, so a session scores every
    // round or none.
    const bool scoring = !logprobs.empty();
    if (previewed_ && scoring != scored_) {
        throw std::logic_error("an output session scores every round or none");
    }
    previewed_ = true;
    scored_    = scoring;
    preview_state_ = std::make_unique<State>(*state_);
    preview_output_.clear();
    LogprobLedger* const ledger = scoring ? &preview_state_->logprobs : nullptr;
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
            finish(*preview_state_, preview_output_, count, ledger);
            return runtime::OutputDecision{.accepted_tokens = count,
                                           .finish_reason   = FinishReason::StopToken};
        }
        if (ledger != nullptr) { ledger->prepare(scored_token(token, logprobs[index])); }
        StopMatch match;
        feed(*preview_state_, preview_output_, token, count, &match, ledger);
        if (ledger != nullptr) { ledger->discard(); }
        if (match.found) {
            preview_state_->stop_pending = {};
            preview_state_->utf8_pending.clear();
            preview_state_->terminal = true;
            preview_output_          = std::move(match.output);
            if (ledger != nullptr) { ledger->release_terminal(preview_output_); }
            return runtime::OutputDecision{.accepted_tokens = match.committed_tokens,
                                           .finish_reason   = FinishReason::StopString};
        }
        if (stop) {
            finish(*preview_state_, preview_output_, count, ledger);
            return runtime::OutputDecision{.accepted_tokens = count,
                                           .finish_reason   = FinishReason::StopToken};
        }
        if (ledger != nullptr) { ledger->release(preview_output_); }
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == budget_remaining) {
        finish(*preview_state_, preview_output_, count, ledger);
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
    finish(*preview_state_, preview_output_, 0, scored_ ? &preview_state_->logprobs : nullptr);
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput GenerationOutput::commit_preview() noexcept {
    if (!preview_state_) { std::terminate(); }
    state_ = std::move(preview_state_);
    if (scored_) { state_->logprobs.commit(preview_output_); }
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
        decision_delimiters = runtime::decision::resolve_delimiters(
            kDecisionDelimiterNames,
            [&](std::string_view name) { return tokenizer->token_id(name); });
        const std::array<TokenId, 5> resolved = {
            decision_delimiters.state, decision_delimiters.question,
            decision_delimiters.option_open, decision_delimiters.option_close,
            decision_delimiters.decide};
        if (resolved != kDecisionDelimiterIds) {
            throw std::invalid_argument("Qwen4 tokenizer decision delimiter ids do not match the model");
        }
        embedding_framing = runtime::embedding::Framing{
            .preamble     = effort_off_preamble(*tokenizer),
            .system_open  = tokenizer->encode(kEmbeddingSystemOpen),
            .system_close = tokenizer->encode(kEmbeddingSystemClose),
            .user_open    = tokenizer->encode(kEmbeddingUserOpen),
            .item_close   = tokenizer->encode(kEmbeddingItemClose),
            .pooling      = tokenizer->token_id(kEmbeddingPoolingToken)};
    }

    std::shared_ptr<const text::BytePairTokenizer> tokenizer;
    mq::PreprocessOptions processor;
    bool vision_enabled = false;
    runtime::decision::Delimiters decision_delimiters;
    runtime::embedding::Framing embedding_framing;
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

// ---------------------------------------------------------------------------------- decisions

namespace {

constexpr std::string_view kImagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>";

// A decision state as rendered ids before media expansion: one <|image_pad|> per image at `pads`,
// the image parts in the same order, and the client breakpoints as ascending token depths.
struct RenderedState {
    std::vector<TokenId> ids;
    std::vector<std::size_t> pads;
    std::vector<const ContentPart*> images;
    std::vector<std::size_t> breakpoints;
};

void push_breakpoint(std::vector<std::size_t>& points, std::size_t depth) {
    if (depth != 0 && (points.empty() || points.back() < depth)) { points.push_back(depth); }
}

// A state of only user items (kev's TypeSafe state): the native encoder's system block with effort
// off (the preamble every Qwen4 chat opens with), then each run of adjacent text escaped as one
// string and each image as the single-pad placeholder, encoded as one text with added tokens
// parsed, as kev's tokenizer does. A marked text part's breakpoint snaps back to the deepest
// exact token prefix at or before its end; an image part's follows its <|vision_end|>.
RenderedState render_user_state(const text::BytePairTokenizer& tokenizer,
                                std::span<const ContentPart* const> parts) {
    RenderedState out;
    const std::vector<TokenId> preamble = effort_off_preamble(tokenizer);
    std::string text;
    std::vector<std::size_t> marks;
    std::vector<std::string_view> run;
    std::vector<bool> run_marks;
    const auto flush_run = [&] {
        const runtime::decision::EscapedTexts escaped = runtime::decision::escape_decision_texts(run);
        for (std::size_t i = 0; i < run.size(); ++i) {
            if (run_marks[i]) { marks.push_back(text.size() + escaped.ends[i]); }
        }
        text += escaped.text;
        run.clear();
        run_marks.clear();
    };
    for (const ContentPart* part : parts) {
        if (part->kind == ContentPartKind::Text) {
            run.push_back(part->text);
            run_marks.push_back(part->cache_breakpoint);
            continue;
        }
        flush_run();
        text += kImagePlaceholder;
        out.images.push_back(part);
        if (part->cache_breakpoint) { marks.push_back(text.size()); }
    }
    flush_run();
    text::SegmentedEncoding encoding = tokenizer.encode_segmented(text);
    for (const std::size_t cut : marks) {
        std::size_t depth = 0;
        try {
            depth = encoding.prefix(cut).common_tokens;
        } catch (const std::invalid_argument&) { continue; }
        if (depth != 0) { push_breakpoint(out.breakpoints, preamble.size() + depth); }
    }
    out.ids = preamble;
    const std::vector<TokenId> body = encoding.release_ids();
    out.ids.insert(out.ids.end(), body.begin(), body.end());
    for (std::size_t i = preamble.size(); i < out.ids.size(); ++i) {
        if (out.ids[i] == qwen_vl::kVisionTokenIds.image_pad) { out.pads.push_back(i); }
    }
    if (out.pads.size() != out.images.size()) {
        throw std::logic_error("decision state image placeholders do not match its images");
    }
    return out;
}

text::pyjson::Value escaped_string(std::string_view text) {
    return text::pyjson::Value::string(runtime::decision::escape_decision_text(text));
}

// A call's arguments as the encoder's parameter object: a function call's JSON object (escaped
// before parsing, which keeps valid JSON valid), a custom call's {"input": its input}, and {} for
// arguments that are not a JSON object.
text::pyjson::Value call_arguments(const DecisionItem& item) {
    using text::pyjson::Value;
    if (item.kind == DecisionItemKind::CustomToolCall) {
        return Value::object({{"input", escaped_string(item.arguments)}});
    }
    try {
        Value parsed = text::pyjson::parse(runtime::decision::escape_decision_text(item.arguments));
        if (parsed.is_object()) { return parsed; }
    } catch (const std::exception&) {}
    return Value::object();
}

// A state holding a non-user item: the native encoder's chat of the whole state with effort off,
// no tools and no generation prompt (its system block is the one the encoder always writes).
// Developer items are system turns, calls join the assistant turn they follow (or open one with
// no content), outputs are tool turns. Every text, name and argument is escaped.
RenderedState render_transcript(const text::BytePairTokenizer& tokenizer,
                                std::span<const DecisionItem> state) {
    using text::pyjson::Value;
    std::vector<Value> messages;
    std::vector<const DecisionItem*> sources;
    bool calls_attach = false;
    for (const DecisionItem& item : state) {
        if (item.kind == DecisionItemKind::FunctionCall ||
            item.kind == DecisionItemKind::CustomToolCall) {
            if (!calls_attach) {
                messages.push_back(Value::object({{"role", Value::string("assistant")},
                                                  {"content", Value::array()},
                                                  {"tool_calls", Value::array()}}));
                sources.push_back(nullptr);
            }
            calls_attach = true;
            Value call = Value::object({{"name", escaped_string(item.name)},
                                        {"arguments", call_arguments(item)}});
            if (!item.call_id.empty()) { call.set("id", Value::string(item.call_id)); }
            std::vector<Value> calls = messages.back().find("tool_calls")->items();
            calls.push_back(std::move(call));
            messages.back().set("tool_calls", Value::array(std::move(calls)));
            continue;
        }
        std::string role;
        switch (item.kind) {
        case DecisionItemKind::User:
            role = "user";
            break;
        case DecisionItemKind::Developer:
            role = "system";
            break;
        case DecisionItemKind::Assistant:
            role = "assistant";
            break;
        default:
            role = "tool";
            break;
        }
        std::vector<Value> parts;
        parts.reserve(item.parts.size());
        for (const ContentPart& part : item.parts) {
            if (part.kind == ContentPartKind::Text) {
                Value text = Value::object(
                    {{"type", Value::string("text")}, {"text", escaped_string(part.text)}});
                if (part.cache_breakpoint) { text.set("cache_breakpoint", Value::boolean(true)); }
                parts.push_back(std::move(text));
            } else if (role == "system") {
                throw std::invalid_argument("system message cannot contain images or videos");
            } else {
                parts.push_back(Value::object({{"type", Value::string("image")}}));
            }
        }
        Value message = Value::object(
            {{"role", Value::string(role)}, {"content", Value::array(std::move(parts))}});
        if (role == "tool") { message.set("tool_call_id", Value::string(item.call_id)); }
        if (role == "assistant") { message.set("tool_calls", Value::array()); }
        messages.push_back(std::move(message));
        sources.push_back(&item);
        calls_attach = item.kind == DecisionItemKind::Assistant;
    }
    const Qwen4ChatEncoder encoder(tokenizer);
    EncodedChat chat = encoder.render_tokens(
        Value::array(std::move(messages)), Value::array(),
        EncodeOptions{.reasoning = ReasoningMode::Off, .add_generation_prompt = false});
    RenderedState out;
    out.ids = std::move(chat.ids);
    for (const MediaPlaceholder& placeholder : chat.media) {
        const DecisionItem* item = sources.at(placeholder.message_index);
        if (item == nullptr || placeholder.part_index >= item->parts.size() ||
            item->parts[placeholder.part_index].kind != ContentPartKind::Image) {
            throw std::logic_error("decision media placeholder does not name its state part");
        }
        out.pads.push_back(placeholder.pad_offset);
        out.images.push_back(&item->parts[placeholder.part_index]);
    }
    for (const std::size_t depth : chat.boundaries.breakpoints) {
        push_breakpoint(out.breakpoints, depth);
    }
    return out;
}

} // namespace

DecisionPrompt Frontend::prepare_decision(const DecisionInput& input) const {
    const auto started = std::chrono::steady_clock::now();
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
    const text::BytePairTokenizer& tokenizer = *impl_->tokenizer;
    mq::PreprocessOptions options            = impl_->processor;
    options.max_media_items                  = runtime::decision::kMaxImages;
    options.max_prompt_tokens                = runtime::decision::kMaxStateTokens;

    const std::optional<std::vector<const ContentPart*>> user_parts =
        runtime::decision::user_state_parts(input.state);
    RenderedState rendered =
        user_parts ? render_user_state(tokenizer, *user_parts) : render_transcript(tokenizer, input.state);

    DecisionPrompt prompt;
    PreparedPrompt& state = prompt.state;
    try {
        mq::PreprocessStats stats;
        stats.media_items = rendered.images.size();
        mq::enforce_budget(stats, options);
        const media::decode::Policy policy = mq::decode_policy(options);
        std::vector<std::vector<TokenId>> runs;
        runs.reserve(rendered.images.size());
        for (std::size_t index = 0; index < rendered.images.size(); ++index) {
            const ContentPart& part = *rendered.images[index];
            qwen_vl::append_media(
                state, qwen_vl::prepare_decision_image(part, index, options, policy, stats),
                part.image.bytes);
            runs.push_back(qwen_vl::placeholder_ids(state.vision_items.back(), tokenizer));
        }
        // The row [<|fim_prefix|>, state...], each single pad expanded to its item's run.
        std::size_t growth = 0;
        for (const auto& run : runs) { growth += run.size() - 1U; }
        state.token_ids.reserve(rendered.ids.size() + growth + 1);
        state.token_ids.push_back(impl_->decision_delimiters.state);
        std::size_t cursor = 0;
        for (std::size_t item = 0; item < runs.size(); ++item) {
            const std::size_t pad = rendered.pads[item];
            state.token_ids.insert(state.token_ids.end(),
                                   rendered.ids.begin() + static_cast<std::ptrdiff_t>(cursor),
                                   rendered.ids.begin() + static_cast<std::ptrdiff_t>(pad));
            state.token_ids.insert(state.token_ids.end(), runs[item].begin(), runs[item].end());
            cursor = pad + 1U;
        }
        state.token_ids.insert(state.token_ids.end(),
                               rendered.ids.begin() + static_cast<std::ptrdiff_t>(cursor),
                               rendered.ids.end());
        // Only a user-only (TypeSafe) state may be truncated; a transcript keeps its framing whole.
        prompt.summary.discarded_state_tokens = runtime::decision::admit_state(
            state.token_ids, user_parts ? input.overflow : DecisionStateOverflow::Reject,
            !rendered.images.empty());
        for (const std::size_t depth : rendered.breakpoints) {
            std::size_t moved = depth + 1U; // past the state delimiter
            for (std::size_t item = 0; item < runs.size() && rendered.pads[item] < depth; ++item) {
                moved += runs[item].size() - 1U;
            }
            if (moved > state.token_ids.size()) { break; }
            prompt.cache_breakpoints.push_back(static_cast<std::uint32_t>(moved));
        }
        qwen_vl::finish_prompt(state, stats, options);
    } catch (const mq::PreprocessError& error) { throw_processor_error(error); }
    prompt.cache_key                = input.cache_key;
    prompt.cache_mode               = input.cache_mode;
    prompt.summary.images           = static_cast<std::uint32_t>(state.prepare.media_items);
    prompt.summary.vision_tokens    = static_cast<std::uint32_t>(state.prepare.vision_tokens);

    qwen_vl::DecisionBranchImages branch_images(options, state);
    runtime::decision::layout_decision_branches(
        [&](std::string_view text) { return tokenizer.encode(text); },
        [&](const ContentPart& part, std::size_t index) { return branch_images.add(part, index); },
        impl_->decision_delimiters, input, state.token_ids.size(), state.vision_items.size(),
        prompt);
    if (runtime::decision::has_branch_images(prompt)) {
        qwen_vl::PromptData store     = std::move(branch_images).finish();
        prompt.branch_media.positions = qwen_vl::decision_branch_positions(
            prompt, store, static_cast<std::int32_t>(state.token_ids.size()) + state.rope_delta);
        prompt.branch_media.store = std::move(store);
    }
    prompt.prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    state.prepare_seconds_ = prompt.prepare_seconds;
    return prompt;
}

DecisionPrompt Frontend::prepare_embedding(const EmbeddingInput& input) const {
    const auto started = std::chrono::steady_clock::now();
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
    const runtime::embedding::Framing& framing = impl_->embedding_framing;
    DecisionPrompt prompt;
    prompt.state.token_ids = runtime::embedding::layout_state(encode, framing, input.instruction);
    qwen_vl::assign_text_positions(prompt.state);
    mq::PreprocessOptions options = impl_->processor;
    options.max_media_items       = runtime::embedding::kMaxImages;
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
        prompt.branch_media.store = std::move(store);
    }
    prompt.prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    prompt.state.prepare_seconds_ = prompt.prepare_seconds;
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
