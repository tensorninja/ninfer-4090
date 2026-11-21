#include <ninfer/targets/inkling2/frontend.h>

#include "targets/inkling2/impl/frontend/chat_template.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::inkling2 {

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources,
         std::shared_ptr<const frontend_internal::Tokenizer> tokenizer_in)
        : tokenizer(std::move(tokenizer_in)),
          chat(frontend_internal::ChatTemplate::resolve(resources.chat_template_jinja, tokenizer)) {
    }

    std::shared_ptr<const frontend_internal::Tokenizer> tokenizer;
    frontend_internal::ChatTemplate chat;
};

namespace {

using Clock = std::chrono::steady_clock;

// The template's reasoning effort for the public options: `none` without thinking, the
// template's named level for an explicit effort, and the template default otherwise.
std::optional<double> reasoning_effort(const PromptOptions& options) {
    if (!options.enable_thinking) { return frontend_internal::named_reasoning_effort("none"); }
    if (!options.reasoning_effort) { return std::nullopt; }
    if (const auto* number = std::get_if<double>(&options.reasoning_effort->value)) {
        return *number;
    }
    switch (std::get<ReasoningEffort::Level>(options.reasoning_effort->value)) {
    case ReasoningEffort::None:
        return frontend_internal::named_reasoning_effort("none");
    case ReasoningEffort::Minimal:
        return frontend_internal::named_reasoning_effort("minimal");
    case ReasoningEffort::High:
        return frontend_internal::named_reasoning_effort("high");
    case ReasoningEffort::Max:
        return frontend_internal::named_reasoning_effort("max");
    case ReasoningEffort::Low:
        return frontend_internal::named_reasoning_effort("low");
    case ReasoningEffort::Medium:
        return frontend_internal::named_reasoning_effort("medium");
    case ReasoningEffort::XHigh:
        return frontend_internal::named_reasoning_effort("xhigh");
    }
    return std::nullopt;
}

std::vector<frontend_internal::ChatMessage> chat_messages(const std::vector<ChatMessage>& input,
                                                          bool preserve_thinking) {
    std::vector<frontend_internal::ChatMessage> out;
    out.reserve(input.size());
    const auto open_turn =
        std::find_if(input.rbegin(), input.rend(), [](const ChatMessage& message) {
            return message.role == "user";
        }).base();
    for (const ChatMessage& message : input) {
        frontend_internal::ChatMessage converted;
        converted.role              = message.role;
        if (preserve_thinking ||
            out.size() >= static_cast<std::size_t>(open_turn - input.begin())) {
            converted.reasoning_content = message.reasoning_content;
        }
        converted.tool_call_id      = message.tool_call_id;
        for (const ToolCall& call : message.tool_calls) {
            converted.tool_calls.push_back(frontend_internal::ChatToolCall{
                .id = call.id, .name = call.name, .arguments_json = call.arguments_json});
        }
        for (const MessagePart& part : message.parts) {
            if (part.kind == MessagePartKind::Media) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "Inkling 2 Mini image input is not available in this build");
            }
        }
        if (message.parts.empty()) {
            converted.form = frontend_internal::ContentForm::Absent;
        } else if (message.parts.size() == 1) {
            converted.form    = frontend_internal::ContentForm::String;
            converted.content = message.parts.front().text;
        } else {
            converted.form = frontend_internal::ContentForm::Parts;
            for (const MessagePart& part : message.parts) {
                converted.parts.push_back(frontend_internal::ChatPart{
                    .kind = frontend_internal::ChatPartKind::Text, .text = part.text});
            }
        }
        out.push_back(std::move(converted));
    }
    return out;
}

frontend_internal::RenderedChat render(const Frontend::Impl& impl, const PromptInput& input) {
    if (input.messages.empty()) { throw std::invalid_argument("prompt has no messages"); }
    frontend_internal::ChatRenderOptions options;
    options.tool_jsons       = input.options.tool_jsons;
    options.reasoning_effort = reasoning_effort(input.options);
    return impl.chat.render(chat_messages(input.messages, input.options.preserve_thinking),
                            options);
}

} // namespace

PreparedPrompt Frontend::prepare(PromptInput input) const {
    const auto start                         = Clock::now();
    frontend_internal::RenderedChat rendered = render(*impl_, input);
    PreparedPrompt prompt;
    prompt.token_ids = std::move(rendered.token_ids);
    if (prompt.token_ids.empty()) { throw std::invalid_argument("prompt rendered no tokens"); }
    if (prompt.token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32");
    }
    std::uint32_t previous = 0;
    for (const frontend_internal::ChatBoundary& boundary : rendered.boundaries) {
        const auto depth = static_cast<std::uint32_t>(boundary.token_offset);
        if (depth <= previous || depth > prompt.token_ids.size()) { continue; }
        prompt.boundaries.push_back(PromptBoundary{
            .depth   = depth,
            .publish = boundary.kind == frontend_internal::ChatBoundaryKind::ReasoningEffort});
        previous = depth;
    }
    prompt.prepare_seconds_ = std::chrono::duration<double>(Clock::now() - start).count();
    return prompt;
}

std::uint32_t Frontend::count_tokens(PromptInput input) const {
    return static_cast<std::uint32_t>(render(*impl_, input).token_ids.size());
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    if (token_ids.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    for (const TokenId id : token_ids) {
        if (!impl_->tokenizer->is_valid(id)) {
            throw std::invalid_argument("prompt token " + std::to_string(id) +
                                        " is outside the Inkling2 vocabulary");
        }
    }
    PreparedPrompt prompt;
    prompt.token_ids = std::move(token_ids);
    prompt.reusable  = allow_prefix_identity;
    return prompt;
}

PromptCapabilities Frontend::prompt_capabilities() const noexcept {
    return PromptCapabilities{
        .enable_thinking  = true,
        .reasoning_effort = {.low     = true,
                             .medium  = true,
                             .xhigh   = true,
                             .minimal = true,
                             .high    = true,
                             .max     = true,
                             .numeric = true},
        .tool_call_format = ToolCallFormat::Inkling,
    };
}

std::uint32_t Frontend::count_text_tokens(std::string_view text) const {
    return static_cast<std::uint32_t>(
        impl_->tokenizer->encode(text, frontend_internal::AddedTokens::Literal).size());
}

OutputSession Frontend::make_output_session(const PreparedPrompt&, const StopPolicy& caller_stop,
                                            const OutputOptions& output) const {
    return OutputSession(impl_->tokenizer,
                         frontend_internal::merge_stop_policy(*impl_->tokenizer, caller_stop),
                         output);
}

Frontend make_frontend(const FrontendResources& resources,
                       std::shared_ptr<const frontend_internal::Tokenizer> tokenizer) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, std::move(tokenizer)));
}

} // namespace ninfer::targets::inkling2
