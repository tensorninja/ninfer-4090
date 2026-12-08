#include <ninfer/targets/qwen4/frontend.h>

#include "artifact/materializer.h"
#include "artifact/typed_binding.h"
#include "runtime/generation/output_stream.h"
#include "targets/qwen4/impl/frontend/encoder.h"
#include "targets/qwen4/impl/frontend/output_session.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4 {
namespace {

constexpr TokenId kEndThink = 248069;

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

// ------------------------------------------------------------------------- generation output

GenerationOutput::GenerationOutput(std::shared_ptr<const text::BytePairTokenizer> tokenizer,
                                   std::optional<ReasoningMode> reasoning,
                                   text::pyjson::Value tools, StopPolicy policy,
                                   OutputOptions output)
    : tokenizer_(std::move(tokenizer)), policy_(std::move(policy)), raw_(output.raw),
      state_(std::make_unique<State>()) {
    if (tokenizer_ == nullptr) { throw std::invalid_argument("output session needs a tokenizer"); }
    if (!policy_.strings.empty()) {
        throw std::invalid_argument("Qwen4 stop strings are not available yet");
    }
    if (raw_) { policy_.publish_stop_token = true; }
    if (reasoning && !raw_) {
        state_->parser.emplace(*tokenizer_, *reasoning, std::move(tools));
        state_->reasoning = *reasoning != ReasoningMode::Off;
    }
}

void GenerationOutput::feed(State& state, PublishedOutput& out, TokenId token) const {
    if (state.reasoning) {
        state.reasoning_tokens += 1;
        if (token == kEndThink) { state.reasoning = false; }
    }
    if (state.parser) {
        const ParsedDelta delta = state.parser->push(std::span<const TokenId>(&token, 1));
        out.append(OutputChannel::Reasoning, delta.reasoning);
        out.append(OutputChannel::Content, delta.content);
        for (const ParsedToolCall& call : delta.calls) {
            out.append(OutputChannel::Content, "<tool_call>\n{\"name\": " +
                                                   text::pyjson::dumps(text::pyjson::Value::string(
                                                       call.name)) +
                                                   ", \"arguments\": " + call.arguments_json +
                                                   "}\n</tool_call>");
        }
        return;
    }
    const std::string bytes = tokenizer_->decode_token_bytes(token);
    state.utf8_pending.append(bytes);
    std::string text;
    const std::size_t consumed =
        runtime::generation::append_lossy_utf8(state.utf8_pending, false, text);
    state.utf8_pending.erase(0, consumed);
    out.append(OutputChannel::Content, text);
}

void GenerationOutput::finish(State& state, PublishedOutput& out) const {
    if (state.parser) {
        const ParsedDelta delta = state.parser->finish();
        out.append(OutputChannel::Reasoning, delta.reasoning);
        out.append(OutputChannel::Content, delta.content);
    } else if (!state.utf8_pending.empty()) {
        std::string text;
        (void)runtime::generation::append_lossy_utf8(state.utf8_pending, true, text);
        state.utf8_pending.clear();
        out.append(OutputChannel::Content, text);
    }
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
        if (!stop || policy_.publish_stop_token) { feed(*preview_state_, preview_output_, token); }
        if (stop) {
            finish(*preview_state_, preview_output_);
            return runtime::OutputDecision{.accepted_tokens = count,
                                           .finish_reason   = FinishReason::StopToken};
        }
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == budget_remaining) {
        finish(*preview_state_, preview_output_);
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
    finish(*preview_state_, preview_output_);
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
    explicit Impl(const FrontendResources& resources)
        : tokenizer(std::make_shared<const text::BytePairTokenizer>(text::TokenizerResources{
              .tokenizer_json         = resources.tokenizer_json,
              .tokenizer_config_json  = resources.tokenizer_config_json,
              .generation_config_json = resources.generation_config_json})) {
        if (!tokenizer->has_exact_token_domain(kTokenDomain)) {
            throw std::invalid_argument("Qwen4 tokenizer does not have the registered token domain");
        }
    }

    std::shared_ptr<const text::BytePairTokenizer> tokenizer;
};

Frontend make_frontend(const FrontendResources& resources) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources));
}

PreparedPrompt Frontend::prepare(PromptInput input) const {
    const auto started = std::chrono::steady_clock::now();
    const Qwen4ChatEncoder encoder(*impl_->tokenizer);
    EncodedChat chat = encoder.render_tokens(input.messages, input.options);
    if (!chat.media.empty()) {
        throw RequestError(RequestErrorKind::Unavailable, "Qwen4 media input is not available yet");
    }
    const EncodedBoundaries marks = chat.boundaries;
    const auto size               = static_cast<std::uint32_t>(chat.ids.size());
    PreparedPrompt prompt         = text_prompt(std::move(chat.ids), true);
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

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    PromptCapabilities out;
    out.enable_thinking                 = true;
    out.reasoning_effort.low            = true;
    out.reasoning_effort.medium         = true;
    out.reasoning_effort.high           = true;
    out.reasoning_effort.xhigh          = true;
    out.reasoning_effort.minimal        = true;
    out.reasoning_effort.default_effort = ReasoningEffort{ReasoningEffort::High};
    out.tool_call_format                = ToolCallFormat::Qwen;
    out.media_input                     = false;
    return out;
}

GenerationOutput Frontend::make_output_session(const PreparedPrompt& prompt,
                                               const StopPolicy& caller_stop,
                                               const OutputOptions& output) const {
    StopPolicy policy;
    policy.include_model_defaults = caller_stop.include_model_defaults;
    policy.publish_stop_token     = caller_stop.publish_stop_token;
    policy.strings                = caller_stop.strings;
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
