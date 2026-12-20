#include "ninfer/targets/muse_glimmer/frontend.h"

#include "media/decode/decode.h"
#include "targets/muse_glimmer/impl/frontend/tools.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <format>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::targets::muse_glimmer {
namespace {
using namespace tools;
using text::pyjson::dumps;
using text::pyjson::Kind;

void replace(std::string& value, std::string_view from, std::string_view to) {
    for (std::size_t i = 0; (i = value.find(from, i)) != std::string::npos; i += to.size()) {
        value.replace(i, from.size(), to);
    }
}

std::string escape(std::string value) {
    replace(value, "<|", "< |");
    replace(value, "<image>", "< image>");
    replace(value, "<video>", "< video>");
    return value;
}

std::string header(const std::string& name) {
    auto result = escape(name);
    replace(result, "\r", " ");
    replace(result, "\n", " ");
    return result;
}

std::string attribute(const std::string& name) {
    auto result = header(name);
    replace(result, "&", "&amp;");
    replace(result, "\"", "&quot;");
    replace(result, "'", "&#39;");
    replace(result, "<", "&lt;");
    replace(result, ">", "&gt;");
    return result;
}

std::string json_string(const std::string& name) { return escape(dumps(Value::string(name))); }

const std::string& tool_name(const Value& fn) {
    const auto& name = field(fn, "name");
    if (!name.is_string() || name.text().empty()) {
        throw std::invalid_argument("missing tool name");
    }
    return name.text();
}

std::string function_line(const std::string& name, const Value& fn, bool deferred) {
    std::string line = "\n{\"name\": " + json_string(name) + ", \"description\": ";
    auto description = field(fn, "description").text();
    if (deferred) {
        return line +
               json_string(description + " [deferred: use tool_search to load full schema]") +
               ", \"defer_loading\": true}";
    }
    auto parameters = field(fn, "parameters");
    if (!parameters.truthy()) {
        parameters =
            Value::object({{"type", Value::string("object")}, {"properties", Value::object()}});
    }
    if (parameters.is_object() && !parameters.find("additionalProperties")) {
        parameters.set("additionalProperties", Value::boolean(false));
    }
    return line + json_string(description) + ", \"parameters\": " + escape(dumps(parameters)) + "}";
}

std::string tool_definitions(const std::vector<Value>& schemas, std::set<std::string>& recipients) {
    std::string metadata, functions;
    bool loose = false;
    for (const auto& tool : schemas) {
        if (field(tool, "type").text() != "namespace") {
            const auto& fn = function(tool);
            if (!loose) {
                metadata += "\n{\"name\": \"\", \"description\": \"\"}";
                recipients.insert("[func_name] (e.g., " + tool_name(fn) + ")");
                loose = true;
            }
            functions += function_line(tool_name(fn), fn, field(fn, "defer_loading").truthy());
            continue;
        }
        const auto& name = tool_name(tool);
        recipients.insert(name + ".*");
        const bool deferred = field(tool, "defer_loading").truthy();
        auto description    = field(tool, "description").text();
        if (deferred) {
            if (!description.empty()) { description += ' '; }
            description += "[deferred: use tool_search to discover functions]";
        }
        metadata += "\n{\"name\": " + json_string(name) +
                    ", \"description\": " + json_string(description) +
                    (deferred ? ", \"has_deferred_functions\": true}" : "}");
        const auto& members         = field(tool, "tools").items();
        const auto explicitly_eager = [](const Value& member) {
            const auto& flag = field(function(member), "defer_loading");
            return flag.kind() == Kind::Bool && !flag.as_bool();
        };
        const bool mixed = std::any_of(members.begin(), members.end(), explicitly_eager) &&
                           !std::all_of(members.begin(), members.end(), explicitly_eager);
        for (const auto& member : members) {
            if (deferred && !(mixed && explicitly_eager(member))) { continue; }
            const auto& fn = function(member);
            functions +=
                function_line(name + "." + tool_name(fn), fn, field(fn, "defer_loading").truthy());
        }
    }
    return R"(In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata)" +
           metadata + "\n// Function schemas" + functions + R"(

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.)";
}

std::string recipients(const std::set<std::string>& names) {
    std::string text = R"(Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
)";
    if (!names.empty()) {
        text += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    text +=
        R"(- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary")";
    for (const auto& name : names) { text += ", \"" + header(name) + "\""; }
    return text + ", \"user\".";
}

int strength(const PromptOptions& options) {
    const auto effort = options.reasoning_effort.value_or(ReasoningEffort::XHigh);
    if (options.enable_thinking && prompt_capabilities().reasoning_effort.supports(effort)) {
        switch (std::get<ReasoningEffort::Level>(effort.value)) {
        case ReasoningEffort::Low:
            return 8;
        case ReasoningEffort::Medium:
            return 32;
        case ReasoningEffort::High:
            return 256;
        case ReasoningEffort::XHigh:
            return 512;
        default:
            break;
        }
    }
    throw std::invalid_argument(
        "Muse Glimmer requires reasoning effort low, medium, high or xhigh");
}

std::string today() {
    const auto now = std::time(nullptr);
    std::tm local{};
    char date[11];
    if (!localtime_r(&now, &local) || !std::strftime(date, sizeof(date), "%Y-%m-%d", &local)) {
        throw std::runtime_error("cannot format current date");
    }
    return date;
}

void append_call(std::string& text, const ToolCall& call) {
    const auto args = text::pyjson::parse(call.arguments_json);
    if (!args.is_object()) { throw std::invalid_argument("tool arguments must be a JSON object"); }
    text += "<|start|>assistant to=" + header(call.name) +
            "<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"" +
            attribute(call.name) + "\">\n";
    for (const auto& [key, value] : args.members()) {
        text += "<atem:parameter name=\"" + attribute(key) + "\">" +
                escape(value.is_string() ? value.text() : dumps(value)) + "</atem:parameter>\n";
    }
    text += "</atem:invoke>\n</atem:function_calls>";
}

struct Content {
    std::string body;
    std::vector<std::size_t> breaks;

    void rename(std::string_view from, std::string_view to) {
        for (std::size_t i = 0; (i = body.find(from, i)) != std::string::npos; i += to.size()) {
            body.replace(i, from.size(), to);
            for (auto& cut : breaks) {
                if (cut >= i + from.size()) { cut += to.size() - from.size(); }
            }
        }
    }
};

struct Renderer {
    std::string text;
    std::vector<std::pair<std::size_t, bool>> marks;
    bool implicit;

    void append(const Content& content) {
        for (const auto cut : content.breaks) { marks.emplace_back(text.size() + cut, true); }
        text += content.body;
    }

    void system(Content instructions, std::string_view date, int effort,
                const std::vector<Value>& schemas) {
        text = "<|begin_of_text|><|start|>system<|message|>You are an open source large language "
               "model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";
        if (!date.empty()) {
            text += "\n\nCurrent date: ";
            text += date;
            text += '.';
        }
        if (!instructions.body.empty()) {
            instructions.rename("Reasoning effort", "Reasoning strength");
            instructions.rename("Reasoning Effort", "Reasoning Strength");
            instructions.rename("reasoning effort", "reasoning strength");
            instructions.rename("REASONING EFFORT", "REASONING STRENGTH");
            text += "\n\n";
            append(instructions);
        }
        std::set<std::string> names;
        if (!schemas.empty()) { text += "\n\n" + tool_definitions(schemas, names); }
        for (char& ch : instructions.body) {
            if (ch >= 'A' && ch <= 'Z') { ch += 'a' - 'A'; }
        }
        if (instructions.body.find("reasoning strength:") == std::string::npos) {
            text += "\n\nReasoning strength: " + std::to_string(effort) + ".";
        }
        text += "\n\n" + recipients(names) + "<|eot|>";
        if (implicit) { marks.emplace_back(text.size(), true); }
    }

    void assistant(const ChatMessage& message, const Content& content, bool next_assistant) {
        if (implicit) {
            marks.emplace_back(text.size() + std::string_view("<|start|>assistant").size(), false);
        }
        if (!message.reasoning_content.empty()) {
            text += "<|start|>assistant to=self<|message|>" + escape(message.reasoning_content) +
                    "<|eom|>";
        }
        if (message.tool_calls.empty()) {
            if (!content.body.empty() || message.reasoning_content.empty()) {
                text += "<|start|>assistant to=user<|message|>";
                append(content);
                text += "<|eot|>";
            }
            return;
        }
        if (!content.body.empty()) {
            text += "<|start|>assistant to=commentary<|message|>";
            append(content);
            text += "<|eom|>";
        }
        for (const auto& call : message.tool_calls) {
            append_call(text, call);
            text += next_assistant || &call != &message.tool_calls.back() ? "<|eom|>" : "<|eot|>";
        }
    }
};

constexpr TokenId kImageStart = 200080, kImageEnd = 200081, kVideoStart = 200082,
                  kVideoEnd = 200083, kFrameSeparator = 200087;

// Expands the index-th `<|patch|>` or `<|video|>` placeholder of `ids` into the media tokens of
// `preprocess(index, video)`: the start token, then per temporal group (after the timestamp of a
// video group) one placeholder per row, then the end token. Boundary depths move with the tokens.
template <class Preprocess>
void expand_media(const text::BytePairTokenizer& tokenizer, std::vector<int> ids, std::size_t count,
                  PreparedPrompt& result, Preprocess&& preprocess) {
    if (count == 0) {
        result.token_ids = std::move(ids);
        return;
    }
    auto& tokens  = result.token_ids;
    auto boundary = result.boundaries.begin();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        while (boundary != result.boundaries.end() && boundary->depth == i) {
            boundary++->depth = static_cast<std::uint32_t>(tokens.size());
        }
        const auto token = ids[i];
        if (token != kPatch && token != kVideo) {
            tokens.push_back(token);
            continue;
        }
        if (result.media.size() == count) {
            throw std::invalid_argument("unexpected media placeholder in rendered prompt");
        }
        const bool video = token == kVideo;
        auto item        = preprocess(result.media.size(), video);
        auto& span       = result.media.emplace_back();
        span.kind        = video ? MediaKind::Video : MediaKind::Image;
        span.first_token = static_cast<std::uint32_t>(tokens.size());
        span.item        = std::move(item);
        const auto rows  = static_cast<std::uint32_t>(span.item.rows());
        tokens.push_back(video ? kVideoStart : kImageStart);
        for (std::uint32_t g = 0; g < span.item.groups.size(); ++g) {
            if (video) {
                if (g) { tokens.push_back(kFrameSeparator); }
                const auto time =
                    tokenizer.encode(std::format("Time: {:.1f}s", span.item.groups[g].timestamp));
                tokens.insert(tokens.end(), time.begin(), time.end());
            }
            span.runs.push_back({static_cast<std::uint32_t>(tokens.size()), rows, rows * g, g});
            tokens.insert(tokens.end(), rows, token);
        }
        tokens.push_back(video ? kVideoEnd : kImageEnd);
        span.token_count = static_cast<std::uint32_t>(tokens.size()) - span.first_token;
    }
    if (result.media.size() != count) { throw std::logic_error("missing media placeholder"); }
    if (boundary != result.boundaries.end()) {
        boundary->depth = static_cast<std::uint32_t>(tokens.size());
    }
}

// One decision image (request-wide index `index`), preprocessed at its native resolution and,
// when `charge` is set, charged against the remaining Vision budget.
media::muse_glimmer::Item decision_image(const OwnedMedia& image, std::size_t index,
                                         std::uint32_t& remaining, bool charge = true) {
    media::muse_glimmer::Item item;
    try {
        item = media::muse_glimmer::preprocess(image.bytes, false,
                                               std::numeric_limits<std::uint32_t>::max());
    } catch (const media::decode::Error& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::BudgetExceeded, error.what());
    } catch (const std::exception& error) {
        throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia, error.what());
    }
    const auto rows = static_cast<std::uint32_t>(item.rows());
    if (charge) {
        if (rows > remaining) {
            throw DecisionMediaError(index, DecisionMediaErrorKind::BudgetExceeded,
                                     "images exceed the Muse Glimmer Vision token budget");
        }
        remaining -= rows;
    }
    return item;
}

// Branch images (decision questions, embedding items) by content: each distinct image is
// preprocessed at its native resolution, charged once against `remaining` and appended to
// `media`; a repeat names the first. A video is rejected with `video`.
struct BranchImages {
    std::uint32_t& remaining;
    DecisionBranchMedia& media;
    std::string_view video;
    std::vector<artifact::Sha256Digest> digests{};

    runtime::decision::BranchImage add(const ContentPart& part, std::size_t index) {
        if (part.image.kind != MediaKind::Image || part.image.media_type.starts_with("video/")) {
            throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia,
                                     std::string(video));
        }
        auto item            = decision_image(part.image, index, remaining, false);
        const auto& identity = item.groups.front().identity;
        const auto known     = std::ranges::find(digests, identity);
        const auto rows      = static_cast<std::uint32_t>(item.rows());
        runtime::decision::BranchImage out;
        out.item = static_cast<std::uint32_t>(known - digests.begin());
        if (known == digests.end()) {
            if (rows > remaining) {
                throw DecisionMediaError(index, DecisionMediaErrorKind::BudgetExceeded,
                                         "images exceed the Muse Glimmer Vision token budget");
            }
            remaining -= rows;
            digests.push_back(identity);
            media.images.push_back(std::move(item));
        }
        out.tokens.reserve(rows + 2U);
        out.tokens.push_back(kImageStart);
        out.tokens.insert(out.tokens.end(), rows, kPatch);
        out.tokens.push_back(kImageEnd);
        out.first = 1;
        out.count = rows;
        return out;
    }
};

// Decision state content: each run of adjacent text parts kev-escaped as one string, each image
// as `<|patch|>`. A text breakpoint marks the end of its part's escape; an image's follows it.
Content escaped_content(std::span<const ContentPart* const> parts,
                        std::vector<const ContentPart*>& images) {
    Content out;
    std::vector<std::string_view> run;
    std::vector<bool> breakpoints;
    const auto flush = [&] {
        const runtime::decision::EscapedTexts escaped =
            runtime::decision::escape_decision_texts(run);
        for (std::size_t i = 0; i < run.size(); ++i) {
            if (breakpoints[i]) { out.breaks.push_back(out.body.size() + escaped.ends[i]); }
        }
        out.body += escaped.text;
        run.clear();
        breakpoints.clear();
    };
    for (const ContentPart* part : parts) {
        if (part->kind == ContentPartKind::Text) {
            run.push_back(part->text);
            breakpoints.push_back(part->cache_breakpoint);
            continue;
        }
        flush();
        out.body += "<|patch|>";
        images.push_back(part);
        if (part->cache_breakpoint) { out.breaks.push_back(out.body.size()); }
    }
    flush();
    return out;
}

// A call's arguments, kev-escaped: a function call's JSON object ({} for arguments that are not
// one) or a custom call's {"input": its input}.
std::string transcript_arguments(const DecisionItem& call) {
    const std::string escaped = runtime::decision::escape_decision_text(call.arguments);
    if (call.kind == DecisionItemKind::CustomToolCall) {
        std::string arguments = "{\"input\":";
        text::pyjson::dump_string(escaped, arguments);
        return arguments + '}';
    }
    try {
        if (text::pyjson::parse(escaped).is_object()) { return escaped; }
    } catch (const std::exception&) {}
    return "{}";
}

// A state holding a non-user item: a leading developer item joins the system turn as the
// template's instructions do; every other item renders as the template renders its message, with
// calls joining the assistant turn they follow (or one of their own) and outputs as tool turns.
void append_transcript(std::span<const DecisionItem> items, Renderer& render,
                       std::vector<const ContentPart*>& images) {
    const auto content = [&](const DecisionItem& item) {
        std::vector<const ContentPart*> parts;
        for (const ContentPart& part : item.parts) { parts.push_back(&part); }
        return escaped_content(parts, images);
    };
    const auto is_call = [](const DecisionItem& item) {
        return item.kind == DecisionItemKind::FunctionCall ||
               item.kind == DecisionItemKind::CustomToolCall;
    };
    std::size_t index = 0;
    if (!items.empty() && items.front().kind == DecisionItemKind::Developer) {
        const Content instructions = content(items[index++]);
        if (!instructions.body.empty()) {
            render.text += "\n\n";
            render.append(instructions);
        }
    }
    render.text += "<|eot|>";
    while (index < items.size()) {
        const DecisionItem& item = items[index];
        if (item.kind == DecisionItemKind::User || item.kind == DecisionItemKind::Developer) {
            render.text += item.kind == DecisionItemKind::User ? "<|start|>user<|message|>"
                                                               : "<|start|>developer<|message|>";
            render.append(content(item));
            render.text += "<|eot|>";
            ++index;
            continue;
        }
        if (item.kind == DecisionItemKind::FunctionCallOutput ||
            item.kind == DecisionItemKind::CustomToolCallOutput) {
            const std::string& name = item.name.empty() ? item.call_id : item.name;
            if (name.empty()) {
                throw std::invalid_argument("tool output needs a name or call_id");
            }
            render.text += "<|start|>tool " + header(name) + "<|message|><tool_output name=\"" +
                           attribute(name) + "\">\n";
            render.append(content(item));
            render.text += "\n</tool_output><|eot|>";
            ++index;
            continue;
        }
        ChatMessage message;
        message.role = "assistant";
        Content body;
        if (item.kind == DecisionItemKind::Assistant) { body = content(items[index++]); }
        for (; index < items.size() && is_call(items[index]); ++index) {
            const DecisionItem& call = items[index];
            message.tool_calls.push_back(ToolCall{.id             = call.call_id,
                                                  .name           = call.name,
                                                  .arguments_json = transcript_arguments(call)});
        }
        render.assistant(message, body,
                         index < items.size() && items[index].kind == DecisionItemKind::Assistant);
    }
}
} // namespace

PreparedPrompt Frontend::prepare(PromptInput input,
                                 std::optional<std::string_view> current_date) const {
    using Clock      = std::chrono::steady_clock;
    const auto start = Clock::now();
    const int effort = strength(input.options);
    PreparedPrompt result;
    std::vector<OwnedMedia> inputs;
    result.chat = true;
    for (const auto& schema : input.options.tool_jsons) {
        result.tools.push_back(text::pyjson::parse(schema));
    }
    const auto content = [&](ChatMessage& message) {
        Content out;
        for (auto& part : message.parts) {
            if (part.kind == MessagePartKind::Media) {
                if (!vision_enabled_) { throw std::invalid_argument("media requires Vision"); }
                out.body += part.media.kind == MediaKind::Image ? "<|patch|>" : "<|video|>";
                inputs.push_back(std::move(part.media));
            } else {
                out.body += escape(std::move(part.text));
            }
            if (part.cache_breakpoint) { out.breaks.push_back(out.body.size()); }
        }
        return out;
    };
    auto& messages = input.messages;
    std::unordered_map<std::string, std::string> call_names;
    for (const auto& message : messages) {
        for (const auto& call : message.tool_calls) {
            if (!call.id.empty()) { call_names[call.id] = call.name; }
        }
    }
    Renderer render{.implicit = input.options.prompt_cache_mode == PromptCacheMode::Implicit};
    std::size_t index = 0;
    Content instructions;
    if (!messages.empty() &&
        (messages.front().role == "system" || messages.front().role == "developer")) {
        instructions = content(messages[index++]);
    }
    render.system(std::move(instructions), current_date ? *current_date : today(), effort,
                  result.tools);
    for (; index < messages.size(); ++index) {
        auto& message    = messages[index];
        const auto& role = message.role;
        if (role == "assistant") {
            render.assistant(message, content(message),
                             index + 1 < messages.size() && messages[index + 1].role == role);
        } else if (role == "tool") {
            const auto found = call_names.find(message.tool_call_id);
            const auto& name = found == call_names.end() ? message.tool_call_id : found->second;
            if (name.empty()) {
                throw std::invalid_argument("tool message needs a name or tool_call_id");
            }
            render.text += "<|start|>tool " + header(name) + "<|message|><tool_output name=\"" +
                           attribute(name) + "\">\n";
            render.append(content(message));
            render.text += "\n</tool_output><|eot|>";
        } else if (role == "user" || role == "system" || role == "developer") {
            render.text += "<|start|>" + role + "<|message|>";
            render.append(content(message));
            render.text += "<|eot|>";
        } else {
            throw std::invalid_argument("unsupported Muse Glimmer role: " + role);
        }
    }
    if (input.options.add_generation_prompt) {
        render.text += "<|start|>assistant";
        if (render.implicit) { render.marks.emplace_back(render.text.size(), true); }
    }
    auto encoded = tokenizer_->encode_segmented(render.text);
    for (const auto& [cut, publish] : render.marks) {
        const auto depth = static_cast<std::uint32_t>(encoded.prefix(cut).common_tokens);
        if (!result.boundaries.empty() && result.boundaries.back().depth == depth) {
            result.boundaries.back().publish |= publish;
        } else if (depth != 0) {
            result.boundaries.push_back({depth, publish});
        }
    }
    auto remaining = vision_max_tokens_;
    expand_media(*tokenizer_, encoded.release_ids(), inputs.size(), result,
                 [&](std::size_t index, bool video) {
                     const auto& source = inputs[index];
                     if (video != (source.kind == MediaKind::Video)) {
                         throw std::invalid_argument(
                             "unexpected media placeholder in rendered prompt");
                     }
                     auto item = media::muse_glimmer::preprocess(source.bytes, video, remaining);
                     remaining -= static_cast<std::uint32_t>(item.rows() * item.groups.size());
                     return item;
                 });
    result.prepare_seconds_ = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

DecisionPrompt Frontend::prepare_decision(const DecisionInput& input) const {
    using Clock                  = std::chrono::steady_clock;
    const auto start             = Clock::now();
    const std::size_t all_images = runtime::decision::count_images(input);
    if (all_images != 0 && !vision_enabled_) {
        throw RequestError(RequestErrorKind::Unavailable, "Vision is disabled for this Engine");
    }
    if (all_images > runtime::decision::kMaxImages) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "a decision holds at most 128 images");
    }
    DecisionPrompt prompt;
    prompt.cache_key      = input.cache_key;
    prompt.cache_mode     = input.cache_mode;
    PreparedPrompt& state = prompt.state;

    // The state text with `<|patch|>` standing for each image, and the byte offsets of its cache
    // breakpoints. Caller text cannot spell a control token: each run of adjacent text parts is
    // kev-escaped as one string.
    std::vector<const ContentPart*> images;
    Renderer render{.implicit = false};
    render.text = "<|begin_of_text|>";
    render.text += kDecisionSystemTurn;
    const auto user_parts = runtime::decision::user_state_parts(input.state);
    if (user_parts) {
        render.text += "<|eot|><|start|>user<|message|>";
        render.append(escaped_content(*user_parts, images));
    } else {
        append_transcript(input.state, render, images);
    }
    auto encoded = tokenizer_->encode_segmented(render.text);
    for (const auto& [cut, publish] : render.marks) {
        const auto depth = static_cast<std::uint32_t>(encoded.prefix(cut).common_tokens);
        if (depth > 1 && (state.boundaries.empty() || depth > state.boundaries.back().depth)) {
            state.boundaries.push_back({depth, false});
        }
    }
    std::uint32_t remaining = vision_max_tokens_;
    expand_media(*tokenizer_, encoded.release_ids(), images.size(), state,
                 [&](std::size_t index, bool video) {
                     const ContentPart& part = *images[index];
                     if (video || part.image.kind != MediaKind::Image ||
                         part.image.media_type.starts_with("video/")) {
                         throw DecisionMediaError(index, DecisionMediaErrorKind::InvalidMedia,
                                                  "decision state supports images, not video");
                     }
                     return decision_image(part.image, index, remaining);
                 });
    for (const PromptBoundary& boundary : state.boundaries) {
        prompt.cache_breakpoints.push_back(boundary.depth);
    }
    state.boundaries.clear();
    state.reusable = true;
    // Only a user-only (TypeSafe) state may be truncated; a transcript keeps its framing whole.
    prompt.summary.discarded_state_tokens = runtime::decision::admit_state(
        state.token_ids, user_parts ? input.overflow : DecisionStateOverflow::Reject,
        !images.empty());
    std::erase_if(prompt.cache_breakpoints,
                  [&](std::uint32_t depth) { return depth > state.token_ids.size(); });
    prompt.summary.images        = static_cast<std::uint32_t>(images.size());
    prompt.summary.vision_tokens = vision_max_tokens_ - remaining;

    BranchImages question_images{.remaining = remaining,
                                 .media     = prompt.branch_media,
                                 .video     = "decision questions support images, not video"};
    runtime::decision::layout_decision_branches(
        [&](std::string_view run) { return tokenizer_->encode(run); },
        [&](const ContentPart& part, std::size_t index) {
            return question_images.add(part, index);
        },
        delimiters_, input, state.token_ids.size(), images.size(), prompt);
    prompt.prepare_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    state.prepare_seconds_ = prompt.prepare_seconds;
    return prompt;
}

DecisionPrompt Frontend::prepare_embedding(const EmbeddingInput& input) const {
    using Clock              = std::chrono::steady_clock;
    const auto start         = Clock::now();
    const std::size_t images = runtime::embedding::count_images(input);
    if (images != 0 && !vision_enabled_) {
        throw RequestError(RequestErrorKind::Unavailable, "Vision is disabled for this Engine");
    }
    if (images > runtime::embedding::kMaxImages) {
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                           "an embedding request holds at most 128 images");
    }
    const runtime::decision::TextEncoder encode = [&](std::string_view text) {
        return tokenizer_->encode(text);
    };
    DecisionPrompt prompt;
    prompt.state.token_ids =
        runtime::embedding::layout_state(encode, embedding_framing_, input.instruction);
    std::uint32_t remaining = vision_max_tokens_;
    BranchImages item_images{.remaining = remaining,
                             .media     = prompt.branch_media,
                             .video     = "embedding items support images, not video"};
    runtime::embedding::layout_items(
        encode,
        [&](const ContentPart& part, std::size_t index) { return item_images.add(part, index); },
        embedding_framing_, input, prompt.state.token_ids.size(), prompt);
    prompt.prepare_seconds        = std::chrono::duration<double>(Clock::now() - start).count();
    prompt.state.prepare_seconds_ = prompt.prepare_seconds;
    return prompt;
}
} // namespace ninfer::targets::muse_glimmer
