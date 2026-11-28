#include "product/openai_decisions/request.h"

#include "product/systemone/answers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::product::openai_decisions {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::size_t kStringLimit    = 1048576;
constexpr std::size_t kInputLimit     = 10485760;
constexpr std::size_t kPartLimit      = 16384;
constexpr std::size_t kImageLimit     = 128;
constexpr std::size_t kQuestionLimit  = 400;
constexpr std::size_t kJsonDepthLimit = 32;
constexpr std::size_t kJsonValueLimit = 10000;
constexpr std::size_t kJsonByteLimit  = 256 * 1024;

// json.dumps(data, separators=(",", ":"), ensure_ascii=False).
constexpr systemone::DumpStyle kCompactJson{
    .ensure_ascii = false, .allow_nan = false, .item_separator = ",", .key_separator = ":"};

[[noreturn]] void invalid(std::string_view param, std::string_view message,
                          std::string_view code = "invalid_value") {
    throw RequestValidationError(400, std::string(message), std::string(param), std::string(code));
}

// Builds the request as Json::parse does, a repeated key keeping its first position and last
// value, but stops at an integer outside the 64-bit range. nlohmann would keep that integer as a
// rounded double, so input_json would no longer spell the client's number as json.dumps does.
class RequestDom final : public nlohmann::json_sax<Json> {
public:
    explicit RequestDom(Json& root) : root_(root) {}

    bool null() override { return value(nullptr); }

    bool boolean(bool v) override { return value(v); }

    bool number_integer(number_integer_t v) override { return value(v); }

    bool number_unsigned(number_unsigned_t v) override { return value(v); }

    bool number_float(number_float_t v, const string_t& lexeme) override {
        if (lexeme.find_first_of(".eE") == string_t::npos) {
            integer_overflow_ = true;
            return false;
        }
        return value(v);
    }

    bool string(string_t& v) override { return value(std::move(v)); }

    bool binary(binary_t& v) override { return value(std::move(v)); }

    bool start_object(std::size_t) override { return open(Json::object()); }

    bool key(string_t& v) override {
        key_ = std::move(v);
        return true;
    }

    bool end_object() override { return close(); }

    bool start_array(std::size_t) override { return open(Json::array()); }

    bool end_array() override { return close(); }

    bool parse_error(std::size_t, const std::string&, const Json::exception&) override {
        return false;
    }

    [[nodiscard]] bool integer_overflow() const noexcept { return integer_overflow_; }

private:
    // Open containers are ancestors of the next value, so adding to the innermost one never
    // moves another entry of `open_`.
    Json& place(Json v) {
        if (open_.empty()) { return root_ = std::move(v); }
        Json& parent = *open_.back();
        if (parent.is_object()) { return parent[key_] = std::move(v); }
        parent.push_back(std::move(v));
        return parent.back();
    }

    bool value(Json v) {
        place(std::move(v));
        return true;
    }

    bool open(Json v) {
        open_.push_back(&place(std::move(v)));
        return true;
    }

    bool close() {
        open_.pop_back();
        return true;
    }

    Json& root_;
    std::vector<Json*> open_;
    string_t key_;
    bool integer_overflow_ = false;
};

std::string field(std::string_view parent, std::string_view key) {
    return parent.empty() ? std::string(key) : std::string(parent) + "." + std::string(key);
}

std::string index(std::string_view parent, std::size_t i) {
    return std::string(parent) + "[" + std::to_string(i) + "]";
}

// Rejects any key outside `allowed` and `extra` (when not empty).
void fields(const Json& object, std::string_view param,
            std::initializer_list<std::string_view> allowed, std::string_view extra = {}) {
    if (!object.is_object()) { invalid(param, "Expected an object.", "invalid_type"); }
    for (const auto& [key, value] : object.items()) {
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end() &&
            (extra.empty() || key != extra)) {
            invalid(field(param, key), "Unknown parameter.", "unknown_parameter");
        }
    }
}

const Json& required(const Json& object, std::string_view key, std::string_view parent) {
    const auto value = object.find(key);
    if (value == object.end()) {
        invalid(field(parent, key), "Missing required parameter.", "missing_required_parameter");
    }
    return *value;
}

// The member `key`, or nullptr when it is absent or null.
const Json* present(const Json& object, std::string_view key) {
    const auto value = object.find(key);
    return value == object.end() || value->is_null() ? nullptr : &*value;
}

const std::string& text(const Json& value, std::string_view param,
                        std::size_t limit = kStringLimit) {
    if (!value.is_string()) { invalid(param, "Expected a string.", "invalid_type"); }
    const std::string& string = value.get_ref<const std::string&>();
    std::size_t length        = 0;
    for (const unsigned char byte : string) {
        if ((byte & 0xC0U) != 0x80U && ++length > limit) {
            invalid(param, "String exceeds the maximum of " + std::to_string(limit) +
                               " Unicode characters.");
        }
    }
    return string;
}

void array(const Json& value, std::string_view param, std::size_t minimum, std::size_t maximum) {
    if (!value.is_array()) { invalid(param, "Expected an array.", "invalid_type"); }
    if (value.size() < minimum || value.size() > maximum) {
        invalid(param, "Expected between " + std::to_string(minimum) + " and " +
                           std::to_string(maximum) + " items.");
    }
}

// A tool or namespace name: 1 to `maximum` characters of [A-Za-z0-9_-], plus '.' when allowed.
const std::string& identifier(const Json& value, std::string_view param, std::size_t maximum,
                              bool dots) {
    const std::string& name = text(value, param, maximum);
    const bool valid        = !name.empty() && std::ranges::all_of(name, [&](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-' || (dots && c == '.');
    });
    if (!valid) {
        invalid(param, "Expected 1 to " + std::to_string(maximum) + " characters of A-Z, a-z, " +
                           "0-9, '_'" + (dots ? ", '.'" : "") + " or '-'.");
    }
    return name;
}

void one_of(const Json& value, std::string_view param,
            std::initializer_list<std::string_view> allowed, std::string_view message) {
    if (std::find(allowed.begin(), allowed.end(), text(value, param)) == allowed.end()) {
        invalid(param, message);
    }
}

// Counts every JSON value node, containers included; object keys are not values. The root is
// container level 1. Recursion stops at the first container beyond the depth limit.
void check_json_limits(const Json& value, std::size_t depth, std::size_t& values,
                       std::string_view param) {
    if (++values > kJsonValueLimit) {
        invalid(param, "JSON exceeds " + std::to_string(kJsonValueLimit) + " values.");
    }
    if (!value.is_structured()) { return; }
    if (depth > kJsonDepthLimit) {
        invalid(param, "JSON exceeds " + std::to_string(kJsonDepthLimit) + " container levels.");
    }
    for (const Json& child : value) { check_json_limits(child, depth + 1, values, param); }
}

std::string json_text(const Json& part, std::string_view path) {
    fields(part, path, {"type", "data"});
    const std::string param = field(path, "data");
    const Json& data        = required(part, "data", path);
    if (data.is_array()) {
        for (std::size_t i = 0; i < data.size(); ++i) {
            if (!data[i].is_object()) {
                invalid(index(param, i), "Expected an object.", "invalid_type");
            }
        }
    } else if (!data.is_object()) {
        invalid(param, "Expected an object or an array of objects.", "invalid_type");
    }
    std::size_t values = 0;
    check_json_limits(data, 1, values, param);
    std::string rendered = systemone::python_json_dumps(data, kCompactJson);
    if (rendered.size() > kJsonByteLimit) {
        invalid(param,
                "JSON exceeds " + std::to_string(kJsonByteLimit) + " bytes of compact UTF-8.");
    }
    return rendered;
}

// `prompt_cache_breakpoint: {mode?: "explicit"} | null`.
bool breakpoint(const Json& part, std::string_view path) {
    const Json* marker = present(part, "prompt_cache_breakpoint");
    if (marker == nullptr) { return false; }
    const std::string param = field(path, "prompt_cache_breakpoint");
    fields(*marker, param, {"mode"});
    if (marker->contains("mode")) {
        one_of((*marker)["mode"], field(param, "mode"), {"explicit"}, "Expected explicit.");
    }
    return true;
}

DecisionPart image_part(Input& input, const Json& part, std::string_view path) {
    ImageSource image;
    image.param     = field(path, "image_url");
    const Json& url = required(part, "image_url", path);
    if (!url.is_string()) { invalid(image.param, "Expected a string.", "invalid_type"); }
    const auto& source = url.get_ref<const std::string&>();
    if (source.starts_with("data:")) {
        const std::size_t separator = source.find(";base64,");
        if (!source.starts_with("data:image/") || separator == std::string::npos ||
            separator <= 11 || source.find_first_of(";, \t\r\n", 5) != separator) {
            invalid(image.param, "Expected an inline base64 image data URI.", "invalid_media");
        }
        const std::string_view encoded = std::string_view(source).substr(separator + 8);
        const std::size_t padding = encoded.ends_with("==") ? 2 : encoded.ends_with('=') ? 1 : 0;
        if (encoded.empty() || encoded.size() % 4 != 0) {
            invalid(image.param, "Invalid base64 image data.", "invalid_media");
        }
        for (std::size_t i = 0; i < encoded.size() - padding; ++i) {
            const char c = encoded[i];
            if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                  c == '+' || c == '/')) {
                invalid(image.param, "Invalid base64 image data.", "invalid_media");
            }
        }
        image.source.kind       = media_acquire::SourceKind::Data;
        image.source.media_type = source.substr(5, separator - 5);
    } else if (source.starts_with("http://") || source.starts_with("https://")) {
        image.source.kind = media_acquire::SourceKind::Url;
    } else {
        invalid(image.param, "Expected an inline base64 image data URI or an HTTP(S) URL.",
                "invalid_media");
    }
    image.source.value = source;
    DecisionPart result{.kind = DecisionPartKind::Image};
    if (const Json* detail = present(part, "detail")) {
        const std::string param    = field(path, "detail");
        const std::string& setting = text(*detail, param);
        if (setting == "auto") {
            result.detail = ImageDetail::Auto;
        } else if (setting == "low") {
            result.detail = ImageDetail::Low;
        } else if (setting == "high") {
            result.detail = ImageDetail::High;
        } else if (setting == "original") {
            result.detail = ImageDetail::Original;
        } else {
            invalid(param, "Expected auto, low, high, or original.");
        }
    }
    input.images.push_back(std::move(image));
    return result;
}

// Where a part list appears; it decides the part types, breakpoints and text merging.
enum class Parts : std::uint8_t { User, Developer, Assistant, ToolOutput, Instructions };

std::string_view expected_parts(Parts context) {
    switch (context) {
    case Parts::User:
    case Parts::Instructions:
        return "Expected input_text, input_image, or input_json.";
    case Parts::Developer:
        return "Expected input_text.";
    case Parts::Assistant:
        return "Expected output_text or refusal.";
    case Parts::ToolOutput:
        return "Expected input_text or input_image.";
    }
    return {};
}

// A content, output or instructions value: a string or an array of parts. State parts stay one
// per wire part so a breakpoint keeps its boundary; instruction texts merge when adjacent.
std::vector<DecisionPart> parse_parts(Input& input, const Json& content, std::string_view param,
                                      Parts context) {
    const bool instructions = context == Parts::Instructions;
    std::vector<DecisionPart> parts;
    if (content.is_string()) {
        parts.push_back({.text = text(content, param, instructions ? kStringLimit : kInputLimit)});
        return parts;
    }
    if (!content.is_array()) { invalid(param, "Expected a string or an array.", "invalid_type"); }
    array(content, param, instructions ? 1 : 0, kPartLimit);
    const bool markers                = context != Parts::Assistant && !instructions;
    const std::string_view marker_key = markers ? "prompt_cache_breakpoint" : "";
    const auto push_text              = [&](std::string value, bool marker) {
        if (instructions && !parts.empty() && parts.back().kind == DecisionPartKind::Text) {
            parts.back().text += value;
            return;
        }
        parts.push_back({.text = std::move(value), .cache_breakpoint = marker});
    };
    for (std::size_t i = 0; i < content.size(); ++i) {
        const Json& part       = content[i];
        const std::string path = index(param, i);
        if (!part.is_object()) { invalid(path, "Expected an object.", "invalid_type"); }
        const std::string& type = text(required(part, "type", path), field(path, "type"));
        if (type == "input_text" && context != Parts::Assistant) {
            fields(part, path, {"type", "text"}, marker_key);
            std::string value =
                text(required(part, "text", path), field(path, "text"), kInputLimit);
            push_text(std::move(value), markers && breakpoint(part, path));
        } else if (type == "input_image" && context != Parts::Assistant &&
                   context != Parts::Developer) {
            if (input.images.size() == kImageLimit) {
                invalid(path, "Decisions supports at most 128 images per request.");
            }
            fields(part, path, {"type", "image_url", "detail"}, marker_key);
            DecisionPart image     = image_part(input, part, path);
            image.cache_breakpoint = markers && breakpoint(part, path);
            parts.push_back(std::move(image));
        } else if (type == "input_json" && (context == Parts::User || instructions)) {
            push_text(json_text(part, path), false);
        } else if (type == "output_text" && context == Parts::Assistant) {
            fields(part, path, {"type", "text"});
            push_text(text(required(part, "text", path), field(path, "text"), kInputLimit), false);
        } else if (type == "refusal" && context == Parts::Assistant) {
            fields(part, path, {"type", "refusal"});
            push_text(text(required(part, "refusal", path), field(path, "refusal"), kInputLimit),
                      false);
        } else {
            invalid(field(path, "type"), expected_parts(context));
        }
    }
    return parts;
}

DecisionItem parse_message(Input& input, const Json& message, std::string_view path) {
    const std::string role_path = field(path, "role");
    const std::string& role     = text(required(message, "role", path), role_path);
    DecisionItem item;
    Parts context = Parts::User;
    if (role == "user") {
        fields(message, path, {"role", "content", "type"});
    } else if (role == "developer" || role == "system") {
        fields(message, path, {"role", "content", "type"});
        item.kind = DecisionItemKind::Developer;
        context   = Parts::Developer;
    } else if (role == "assistant") {
        fields(message, path, {"role", "content", "type", "phase"});
        if (const Json* phase = present(message, "phase")) {
            one_of(*phase, field(path, "phase"), {"commentary", "final_answer"},
                   "Expected commentary or final_answer.");
        }
        item.kind = DecisionItemKind::Assistant;
        context   = Parts::Assistant;
    } else {
        invalid(role_path, "Expected user, developer, system, or assistant.");
    }
    if (message.contains("type") && text(message["type"], field(path, "type")) != "message") {
        invalid(field(path, "type"), "Expected message.");
    }
    item.parts =
        parse_parts(input, required(message, "content", path), field(path, "content"), context);
    return item;
}

struct Call {
    bool custom = false;
    std::string name;
};

// The tool call history seen so far: call_id to its kind and display name.
using Calls = std::unordered_map<std::string, Call>;

std::string call_id(const Json& item, std::string_view path) {
    const std::string param = field(path, "call_id");
    const std::string& id   = text(required(item, "call_id", path), param, 64);
    if (id.empty()) { invalid(param, "Expected 1 to 64 characters."); }
    return id;
}

void tool_item_metadata(const Json& item, std::string_view path) {
    if (const Json* id = present(item, "id")) { static_cast<void>(text(*id, field(path, "id"))); }
    if (const Json* status = present(item, "status")) {
        one_of(*status, field(path, "status"), {"in_progress", "completed", "incomplete"},
               "Expected in_progress, completed, or incomplete.");
    }
}

DecisionItem parse_call(const Json& item, std::string_view path, bool custom, Calls& calls) {
    if (custom) {
        fields(item, path, {"type", "call_id", "input", "name", "id", "namespace", "status"});
    } else {
        fields(item, path, {"type", "call_id", "arguments", "name", "id", "namespace", "status"});
    }
    DecisionItem result;
    result.kind    = custom ? DecisionItemKind::CustomToolCall : DecisionItemKind::FunctionCall;
    result.call_id = call_id(item, path);
    const std::size_t name_limit = custom ? 64 : 128;
    result.name =
        identifier(required(item, "name", path), field(path, "name"), name_limit, !custom);
    const std::string_view payload = custom ? "input" : "arguments";
    result.arguments = text(required(item, payload, path), field(path, payload), kStringLimit);
    tool_item_metadata(item, path);
    if (const Json* space = present(item, "namespace")) {
        result.name =
            identifier(*space, field(path, "namespace"), name_limit, false) + "." + result.name;
    }
    if (!calls.emplace(result.call_id, Call{.custom = custom, .name = result.name}).second) {
        invalid(field(path, "call_id"), "Another call in input has this call_id.");
    }
    return result;
}

DecisionItem parse_output(Input& input, const Json& item, std::string_view path, bool custom,
                          const Calls& calls) {
    fields(item, path, {"type", "call_id", "output", "id", "status"});
    DecisionItem result;
    result.kind =
        custom ? DecisionItemKind::CustomToolCallOutput : DecisionItemKind::FunctionCallOutput;
    result.call_id   = call_id(item, path);
    const auto call  = calls.find(result.call_id);
    const auto* kind = custom ? "custom_tool_call" : "function_call";
    if (call == calls.end()) {
        invalid(field(path, "call_id"), std::string("No earlier ") + kind + " has this call_id.");
    }
    if (call->second.custom != custom) {
        invalid(field(path, "call_id"), std::string("This call_id belongs to a ") +
                                            (custom ? "function_call" : "custom_tool_call") +
                                            ", not a " + kind + ".");
    }
    result.name = call->second.name;
    tool_item_metadata(item, path);
    result.parts = parse_parts(input, required(item, "output", path), field(path, "output"),
                               Parts::ToolOutput);
    return result;
}

void parse_input(Input& input, const Json& value) {
    std::vector<DecisionItem>& state = input.decision.state;
    if (value.is_string()) {
        state.push_back({.parts = {{.text = text(value, "input", kInputLimit)}}});
        return;
    }
    array(value, "input", 0, 131072);
    state.reserve(value.size());
    Calls calls;
    for (std::size_t i = 0; i < value.size(); ++i) {
        const Json& item       = value[i];
        const std::string path = index("input", i);
        if (!item.is_object()) { invalid(path, "Expected an object.", "invalid_type"); }
        if (item.contains("role") || !item.contains("type")) {
            state.push_back(parse_message(input, item, path));
            continue;
        }
        const std::string& type = text(item["type"], field(path, "type"));
        if (type == "message") {
            state.push_back(parse_message(input, item, path));
        } else if (type == "function_call" || type == "custom_tool_call") {
            state.push_back(parse_call(item, path, type == "custom_tool_call", calls));
        } else if (type == "function_call_output" || type == "custom_tool_call_output") {
            state.push_back(
                parse_output(input, item, path, type == "custom_tool_call_output", calls));
        } else {
            invalid(field(path, "type"), "Expected message, function_call, function_call_output, "
                                         "custom_tool_call, or custom_tool_call_output.");
        }
    }
}

void parse_cache_options(DecisionInput& input, const Json& root) {
    if (const Json* key = present(root, "prompt_cache_key")) {
        input.cache_key = text(*key, "prompt_cache_key", 64);
    }
    const Json* options = present(root, "prompt_cache_options");
    if (options == nullptr) { return; }
    fields(*options, "prompt_cache_options", {"mode", "ttl"});
    if (const Json* mode = present(*options, "mode")) {
        one_of(*mode, "prompt_cache_options.mode", {"implicit", "explicit"},
               "Expected implicit or explicit.");
        input.cache_mode = text(*mode, "prompt_cache_options.mode") == "explicit"
                               ? PromptCacheMode::Explicit
                               : PromptCacheMode::Implicit;
    }
    if (options->contains("ttl")) {
        one_of((*options)["ttl"], "prompt_cache_options.ttl", {"30m"}, "Expected 30m.");
    }
}

std::string option_text(std::string label, const Json& option, std::string_view path) {
    if (option.contains("description")) {
        const std::string& description = text(option["description"], field(path, "description"));
        if (!description.empty()) { label += ": " + description; }
    }
    return label;
}

void append_question(Request& request, const Json& question, std::size_t q) {
    const std::string path = index("questions", q);
    if (!question.is_object()) { invalid(path, "Expected an object.", "invalid_type"); }
    const std::string& type = text(required(question, "type", path), field(path, "type"));
    QuestionMeta meta;
    if (type == "predicate") {
        fields(question, path, {"type", "name", "instructions"});
        meta.type = QuestionType::Predicate;
    } else if (type == "choice") {
        fields(question, path, {"type", "name", "instructions", "choices"});
        meta.type = QuestionType::Choice;
    } else if (type == "score") {
        fields(question, path, {"type", "name", "instructions", "levels"});
        meta.type = QuestionType::Score;
    } else {
        invalid(field(path, "type"), "Expected predicate, choice, or score.");
    }
    if (question.contains("name")) { meta.name = text(question["name"], field(path, "name")); }
    DecisionQuestion rendered;
    rendered.instructions = parse_parts(request.input, required(question, "instructions", path),
                                        field(path, "instructions"), Parts::Instructions);
    if (meta.type == QuestionType::Predicate) {
        rendered.options = {"no", "yes"};
    } else if (meta.type == QuestionType::Choice) {
        const std::string choices_path = field(path, "choices");
        const Json& choices            = required(question, "choices", path);
        array(choices, choices_path, 2, kMaximumDecisionOptions);
        bool has_boolean = false;
        for (std::size_t i = 0; i < choices.size(); ++i) {
            const std::string choice_path = index(choices_path, i);
            fields(choices[i], choice_path, {"value", "description"});
            const Json& value = required(choices[i], "value", choice_path);
            if (value.is_boolean()) {
                has_boolean = true;
            } else {
                static_cast<void>(text(value, field(choice_path, "value")));
            }
            meta.choices.push_back(value);
        }
        for (std::size_t i = 0; i < choices.size(); ++i) {
            std::string label =
                has_boolean ? meta.choices[i].dump() : meta.choices[i].get<std::string>();
            rendered.options.push_back(
                option_text(std::move(label), choices[i], index(choices_path, i)));
        }
    } else {
        const std::string levels_path = field(path, "levels");
        const Json& levels            = required(question, "levels", path);
        array(levels, levels_path, 2, 10);
        for (std::size_t i = 0; i < levels.size(); ++i) {
            const std::string level_path = index(levels_path, i);
            fields(levels[i], level_path, {"label", "description"});
            const std::string& label =
                text(required(levels[i], "label", level_path), field(level_path, "label"));
            meta.labels.push_back(label);
            rendered.options.push_back(option_text(label, levels[i], level_path));
        }
    }
    request.input.decision.questions.push_back(std::move(rendered));
    request.questions.push_back(std::move(meta));
}

}

RequestValidationError::RequestValidationError(int status, std::string message, std::string param,
                                               std::string code)
    : std::runtime_error(std::move(message)), status_(status), param_(std::move(param)),
      code_(std::move(code)) {}

Request parse_request(std::string_view body) {
    Json root;
    RequestDom dom(root);
    bool parsed = false;
    try {
        parsed = Json::sax_parse(body.begin(), body.end(), &dom);
    } catch (const Json::exception&) {}
    if (dom.integer_overflow()) { invalid("", "Integers must fit in 64 bits."); }
    if (!parsed) { invalid("", "Invalid JSON body.", "invalid_json"); }
    fields(root, "",
           {"model", "input", "questions", "safety_identifier", "prompt_cache_key",
            "prompt_cache_options"});
    Request request;
    request.model = text(required(root, "model", ""), "model");
    if (const Json* safety = present(root, "safety_identifier")) {
        static_cast<void>(text(*safety, "safety_identifier", 128));
    }
    parse_cache_options(request.input.decision, root);
    parse_input(request.input, required(root, "input", ""));
    const Json& questions = required(root, "questions", "");
    array(questions, "questions", 1, kQuestionLimit);
    request.input.decision.questions.reserve(questions.size());
    request.questions.reserve(questions.size());
    for (std::size_t q = 0; q < questions.size(); ++q) {
        append_question(request, questions[q], q);
    }
    return request;
}

DecisionInput to_decision_input(Input input,
                                const std::function<OwnedMedia(const ImageSource&)>& acquire) {
    std::size_t next  = 0;
    const auto attach = [&](std::vector<DecisionPart>& parts) {
        for (DecisionPart& part : parts) {
            if (part.kind == DecisionPartKind::Image) {
                part.image = acquire(input.images.at(next++));
            }
        }
    };
    for (DecisionItem& item : input.decision.state) { attach(item.parts); }
    for (DecisionQuestion& question : input.decision.questions) { attach(question.instructions); }
    if (next != input.images.size()) {
        throw std::logic_error("OpenAI decision image sources do not match its image parts");
    }
    input.decision.overflow = DecisionStateOverflow::Reject;
    return std::move(input.decision);
}
}
