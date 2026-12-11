#pragma once

#include "serve/tool_call_parser.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer::serve {

// Incremental parser for Inkling tool calls in the content channel. The Inkling output session
// publishes each tool-call block framed by its markers:
//
//   <|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>
//
// with optional whitespace between tokens, as vLLM's Inkling parser accepts. A call is announced
// once its header, through the `:` after "args", has arrived and NAME is a non-empty JSON string
// of at most `max_name_length` bytes. The args object then streams as written, its closing `}`
// included, and the call completes when the outer `}` and <|end_message|> follow and the args
// parse as a JSON object. A block whose header is malformed is emitted as content with no byte
// lost. Inside an announced call, bytes that break the frame are dropped and counted up to the
// next <|end_message|>, and the call stays Incomplete. Text outside blocks, including text
// after a call, is content. Content and each call's argument concatenation do not depend on how
// the output is split into feeds, and every delta ends on a UTF-8 code-point boundary.
class InklingToolCallStream {
public:
    explicit InklingToolCallStream(std::size_t max_name_length, ToolCallEvents* events = nullptr);

    void feed(std::string_view text, std::span<const TokenLogprob> scores = {});
    // Resolves every pending decision as end of output and returns the accumulated result. A
    // call the output ended inside stays Incomplete with exactly the arguments already emitted.
    [[nodiscard]] ToolCallStreamResult finish();

private:
    enum class State : std::uint8_t {
        Text,      // outside a block
        Header,    // after the open marker, before the args value
        ArgsStart, // before the args object's `{`
        Args,      // streaming the args object
        Close,     // after the args object, expecting `}` and the close marker
        Discard,   // a broken frame, dropped through the close marker
    };

    bool step();
    bool step_text();
    bool step_header();
    bool step_args_start();
    bool step_args();
    bool step_close();
    bool step_discard();

    void begin_call(std::string name);
    void emit_content(std::string_view text, std::size_t begin);
    void emit_arguments(std::string_view delta);
    void discard(std::string_view text) noexcept;

    std::size_t max_name_length_ = 0;
    ToolCallEvents* events_      = nullptr;
    State state_                 = State::Text;
    std::string buffer_; // input not yet decided
    // Args object scan: nesting depth, inside a string, after a backslash in a string.
    std::uint32_t depth_ = 0;
    bool in_string_      = false;
    bool escaped_        = false;
    bool outer_closed_   = false; // Close: the outer `}` has arrived
    bool at_end_         = false;
    bool finished_       = false;
    ToolCallStreamResult result_;
    ParsedContent content_;
    std::size_t received_ = 0;
};

} // namespace ninfer::serve
