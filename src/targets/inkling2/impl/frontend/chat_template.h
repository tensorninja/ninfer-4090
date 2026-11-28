#pragma once

#include "ninfer/types.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::inkling2::frontend_internal {

struct ChatToolCall {
    std::string id;
    std::string name;
    // The call's arguments as JSON text; the template renders the parsed object. Empty means
    // absent.
    std::string arguments_json;
};

// The template distinguishes a string content, a list of parts, and no content at all.
enum class ContentForm : std::uint8_t { Absent, String, Parts };

enum class ChatPartKind : std::uint8_t { Text, Image };

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    // Decision transcripts: a Breakpoint boundary follows this part's tokens.
    bool cache_breakpoint = false;
};

struct ChatMessage {
    std::string role; // system, user, assistant or tool
    // Author name: a tool result's tool, or an assistant message's single tool call.
    std::optional<std::string> name;
    ContentForm form = ContentForm::Absent;
    std::string content;         // ContentForm::String
    std::vector<ChatPart> parts; // ContentForm::Parts
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
    std::string tool_call_id;
};

// The template's default when reasoning_effort is absent or none.
inline constexpr double kDefaultReasoningEffort = 0.9;

// The template's named levels, matched after Python str.strip(): none 0, minimal 0.1, low 0.2,
// medium 0.7, high 0.9, xhigh and max 0.99. Throws std::invalid_argument for any other name.
[[nodiscard]] double named_reasoning_effort(std::string_view name);

struct ChatRenderOptions {
    // Each element is one entry of the template's `tools` list as JSON text: an OpenAI
    // function tool ({"type", "function": {...}}) or a bare function object.
    std::vector<std::string> tool_jsons;
    // A value in [0, 0.99]; absent renders kDefaultReasoningEffort.
    std::optional<double> reasoning_effort;
    // A decision state: the messages framed as the template frames them, with every payload
    // (contents, names, tool-call JSON) escaped by runtime::decision::escape_decision_text and
    // arguments that are not a JSON object rendered as none. Whatever the other options say, it
    // has no tool declaration or reasoning-effort block.
    bool decision_transcript = false;
};

// One image's tokens: `<|content_image|>` at `marker` followed by `pad_tokens` image pads, which
// the vision embeddings replace.
struct RenderedImage {
    std::size_t marker       = 0;
    std::size_t first_pad    = 0;
    std::uint32_t pad_tokens = 0;
};

enum class ChatBoundaryKind : std::uint8_t {
    ToolDeclaration, // after the tool_declare system block
    ReasoningEffort, // after the "Thinking effort level" system block
    Message,         // after every block of messages[message]
    Breakpoint,      // decision transcripts: after a part marked as a cache breakpoint
};

struct ChatBoundary {
    ChatBoundaryKind kind    = ChatBoundaryKind::Message;
    std::size_t message      = 0;
    std::size_t byte_offset  = 0;
    std::size_t token_offset = 0;
};

struct RenderedChat {
    // Byte-identical to transformers' apply_chat_template on chat_template.jinja.
    std::string text;
    // `text` tokenized with every template framing token as itself and every payload (message
    // contents, reasoning, names, tool JSON) encoded literally, so text that spells a special
    // token never becomes framing; each image's single placeholder expands to its pad tokens.
    // Equal to HF's tokenization of `text` whenever no payload spells an added token.
    std::vector<TokenId> token_ids;
    std::vector<RenderedImage> images;
    // In increasing offset order.
    std::vector<ChatBoundary> boundaries;
};

// Inkling's chat template, implemented natively. The prompt ends after the last message (or the
// reasoning-effort block): there is no generation prompt, the model opens its own
// `<|message_model|>`.
class ChatTemplate {
public:
    // Throws std::invalid_argument unless `source` is the checkpoint's chat_template.jinja.
    [[nodiscard]] static ChatTemplate resolve(std::string_view source,
                                              std::shared_ptr<const Tokenizer> tokenizer);

    [[nodiscard]] static std::size_t image_count(const std::vector<ChatMessage>& messages);

    // `image_token_counts` holds the pad-token count of every image part in message order (the
    // processor's grid size). Throws std::invalid_argument with the template's error message
    // for input the template rejects.
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      const ChatRenderOptions& options,
                                      std::span<const std::uint32_t> image_token_counts = {}) const;

private:
    explicit ChatTemplate(std::shared_ptr<const Tokenizer> tokenizer);

    std::shared_ptr<const Tokenizer> tokenizer_;
};

} // namespace ninfer::targets::inkling2::frontend_internal
