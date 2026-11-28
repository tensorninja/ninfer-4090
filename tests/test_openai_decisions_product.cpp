#include "product/decision/probability.h"
#include "product/openai_decisions/answers.h"
#include "product/openai_decisions/request.h"
#include "runtime/decision/decision.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace api  = ninfer::product::openai_decisions;
namespace math = ninfer::product::decision;
using Json     = nlohmann::ordered_json;

int failures = 0;
int checks   = 0;

void check(bool condition, const std::string& message) {
    ++checks;
    if (condition) { return; }
    ++failures;
    std::cerr << message << '\n';
}

// A user-only state as both families read it: adjacent texts concatenated, images as "<image>".
std::string flattened(const ninfer::DecisionInput& input) {
    const auto parts = ninfer::runtime::decision::user_state_parts(input.state);
    if (!parts) { return "<conversation>"; }
    std::string text;
    for (const ninfer::ContentPart* part : *parts) {
        text += part->kind == ninfer::ContentPartKind::Text ? part->text : std::string("<image>");
    }
    return text;
}

std::string flattened(const std::vector<ninfer::ContentPart>& parts) {
    std::string text;
    for (const ninfer::ContentPart& part : parts) {
        text += part.kind == ninfer::ContentPartKind::Text ? part.text : std::string("<image>");
    }
    return text;
}

Json request_body() {
    return {{"model", "decision-adapter"},
            {"input", "evidence"},
            {"questions", Json::array({{{"type", "predicate"}, {"instructions", "Classify."}}})}};
}

Json question_set() {
    Json body                    = request_body();
    body["questions"][0]["name"] = "name";
    body["questions"].push_back(
        {{"type", "choice"},
         {"instructions", "Select."},
         {"choices", {{{"value", "a"}, {"description", "first"}}, {{"value", "b"}}}}});
    body["questions"].push_back(
        {{"type", "score"},
         {"instructions", "Rate."},
         {"levels", {{{"label", "low"}, {"description", "bottom"}}, {{"label", "high"}}}}});
    return body;
}

void rejected_body(std::string_view body, std::string_view param, std::string_view code) {
    try {
        static_cast<void>(api::parse_request(body));
        check(false, "accepted invalid request at " + std::string(param));
    } catch (const ninfer::product::openai_request::RequestValidationError& error) {
        check(error.status() == 400 && error.param() == param && error.code() == code,
              "wrong validation error at " + std::string(param) + ": " + error.param() + " / " +
                  error.code());
        check(!std::string_view(error.what()).empty(), "validation error needs a message");
    }
}

void rejected(const Json& body, std::string_view param, std::string_view code = "invalid_value") {
    rejected_body(body.dump(), param, code);
}

void test_rendering() {
    Json body                            = question_set();
    body["input"]                        = " \nCafé 雪 \U00010437\t";
    body["safety_identifier"]            = "DO_NOT_RENDER_OR_LOG";
    body["questions"][0]["name"]         = "duplicate";
    body["questions"][0]["instructions"] = " \nIs it true?\t";
    body["questions"][1]["name"]         = "duplicate";
    body["questions"][1]["choices"]      = {{{"value", "true"}},
                                            {{"value", "false"}, {"description", ""}},
                                            {{"value", "a\n\"b"}, {"description", "  spaced\n"}}};
    body["questions"][2]["levels"]       = {{{"label", "low"}, {"description", "bottom"}},
                                            {{"label", "low"}, {"description", ""}},
                                            {{"label", "high"}}};
    const api::Request strings           = api::parse_request(body.dump());
    const auto& state                    = strings.input.decision.state;
    check(strings.model == "decision-adapter" && state.size() == 1 &&
              state[0].kind == ninfer::DecisionItemKind::User && state[0].parts.size() == 1 &&
              state[0].parts[0].text == body["input"].get<std::string>() &&
              !state[0].parts[0].cache_breakpoint && strings.input.images.empty(),
          "model and evidence must be verbatim, without safety identifier");
    check(strings.input.decision.questions[0].instructions.size() == 1 &&
              strings.input.decision.questions[0].instructions[0].text == " \nIs it true?\t" &&
              strings.input.decision.questions[0].options == std::vector<std::string>{"no", "yes"},
          "predicate instructions and no/yes option order");
    check(strings.input.decision.questions[1].options ==
              std::vector<std::string>{"true", "false", "a\n\"b:   spaced\n"},
          "string-only choices must retain TypeSafe rendering");
    check(strings.input.decision.questions[2].options ==
                  std::vector<std::string>{"low: bottom", "low", "high"} &&
              strings.questions[2].labels == std::vector<std::string>{"low", "low", "high"},
          "score descriptions render but metadata keeps original repeated labels");
    check(strings.questions[0].name == strings.questions[1].name &&
              !strings.questions[2].name.has_value(),
          "duplicate and missing names");
    body["questions"][1]["choices"].push_back({{"value", true}, {"description", "boolean"}});
    body["questions"][1]["choices"].push_back({{"value", false}});
    body["questions"][1]["choices"].push_back({{"value", true}});
    const api::Request mixed = api::parse_request(body.dump());
    check(mixed.input.decision.questions[1].options ==
              std::vector<std::string>{"\"true\"", "\"false\"", "\"a\\n\\\"b\":   spaced\n",
                                       "true: boolean", "false", "true"},
          "mixed choices must use JSON scalar spelling for every value");
    check(mixed.questions[1].choices[0].is_string() && mixed.questions[1].choices[3].is_boolean() &&
              mixed.questions[1].choices[3] == mixed.questions[1].choices[5],
          "typed and repeated choices retain ordinal identity");

    const std::string evidence = body["input"].get<std::string>();
    body["input"]              = {{{"role", "user"}, {"content", evidence}}};
    check(flattened(api::parse_request(body.dump()).input.decision) == evidence,
          "single message equals string");
    body["input"] = {{{"role", "user"},
                      {"type", "message"},
                      {"content",
                       {{{"type", "input_text"}, {"text", "ab "}},
                        {{"type", "input_text"}, {"text", ""}},
                        {{"type", "input_text"}, {"text", " c\n"}}}}},
                     {{"role", "user"}, {"content", "next"}},
                     {{"role", "user"}, {"content", Json::array()}}};
    check(flattened(api::parse_request(body.dump()).input.decision) == "ab  c\n\n\nnext\n\n",
          "text parts concatenate without separators; messages join with two newlines");
    const api::Request messages = api::parse_request(body.dump());
    check(messages.input.decision.state.size() == 3 &&
              std::ranges::all_of(messages.input.decision.state,
                                  [](const ninfer::DecisionItem& item) {
                                      return item.kind == ninfer::DecisionItemKind::User;
                                  }) &&
              messages.input.decision.state[0].parts.size() == 3,
          "each message is its own user item and keeps its wire parts");
    for (const Json& empty :
         {Json(""), Json::array(), Json::array({{{"role", "user"}, {"content", Json::array()}}})}) {
        body["input"] = empty;
        check(flattened(api::parse_request(body.dump()).input.decision).empty(),
              "empty supported evidence");
    }
    body["input"] = std::string("a\0b", 3);
    check(flattened(api::parse_request(body.dump()).input.decision) == std::string("a\0b", 3),
          "escaped NUL is valid text");
    body["safety_identifier"] = nullptr;
    check(flattened(api::parse_request(body.dump()).input.decision) == std::string("a\0b", 3),
          "null safety identifier is discarded");
}

void test_validation() {
    for (const std::string key : {"model", "input", "questions"}) {
        Json body = request_body();
        body.erase(key);
        rejected(body, key, "missing_required_parameter");
    }
    for (const Json& value : {Json(nullptr), Json(false), Json(1), Json::array(), Json::object()}) {
        Json body     = request_body();
        body["model"] = value;
        rejected(body, "model", "invalid_type");
        body                         = request_body();
        body["questions"][0]["name"] = value;
        rejected(body, "questions[0].name", "invalid_type");
        body["questions"][0].erase("name");
        body["questions"][0]["instructions"] = value;
        rejected(body, "questions[0].instructions",
                 value.is_array() ? "invalid_value" : "invalid_type");
    }
    for (const std::string key : {"type", "instructions"}) {
        Json body = request_body();
        body["questions"][0].erase(key);
        rejected(body, "questions[0]." + key, "missing_required_parameter");
    }
    Json body                    = request_body();
    body["questions"][0]["type"] = "noul";
    rejected(body, "questions[0].type");
    body["questions"][0]["type"] = nullptr;
    rejected(body, "questions[0].type", "invalid_type");
    body["questions"][0] = "predicate";
    rejected(body, "questions[0]", "invalid_type");
    body["questions"] = Json::object();
    rejected(body, "questions", "invalid_type");
    for (const auto& [pointer, param] : std::vector<std::pair<std::string, std::string>>{
             {"/extra", "extra"},
             {"/questions/0/criteria", "questions[0].criteria"},
             {"/questions/1/levels", "questions[1].levels"},
             {"/questions/2/choices", "questions[2].choices"},
             {"/questions/1/choices/0/extra", "questions[1].choices[0].extra"},
             {"/questions/2/levels/0/extra", "questions[2].levels[0].extra"}}) {
        body                              = question_set();
        body[Json::json_pointer(pointer)] = nullptr;
        rejected(body, param, "unknown_parameter");
    }
    for (const auto& [pointer, param] : std::vector<std::pair<std::string, std::string>>{
             {"/questions/1/choices", "questions[1].choices"},
             {"/questions/1/choices/0/value", "questions[1].choices[0].value"},
             {"/questions/2/levels", "questions[2].levels"},
             {"/questions/2/levels/0/label", "questions[2].levels[0].label"}}) {
        body = question_set();
        const Json::json_pointer path(pointer);
        body[path.parent_pointer()].erase(path.back());
        rejected(body, param, "missing_required_parameter");
    }
    for (const Json& value : {Json(nullptr), Json(1), Json(1.5), Json::array(), Json::object()}) {
        body                                        = question_set();
        body["questions"][1]["choices"][0]["value"] = value;
        rejected(body, "questions[1].choices[0].value", "invalid_type");
    }
    for (const auto& [pointer, param] : std::vector<std::pair<std::string, std::string>>{
             {"/questions/1/choices", "questions[1].choices"},
             {"/questions/1/choices/0", "questions[1].choices[0]"},
             {"/questions/1/choices/0/description", "questions[1].choices[0].description"},
             {"/questions/2/levels", "questions[2].levels"},
             {"/questions/2/levels/0", "questions[2].levels[0]"},
             {"/questions/2/levels/0/label", "questions[2].levels[0].label"},
             {"/questions/2/levels/0/description", "questions[2].levels[0].description"}}) {
        body                              = question_set();
        body[Json::json_pointer(pointer)] = nullptr;
        rejected(body, param, "invalid_type");
    }
    body                      = request_body();
    body["safety_identifier"] = 1;
    rejected(body, "safety_identifier", "invalid_type");
    for (const Json& input : {Json(nullptr), Json(3), Json::object(), Json(false)}) {
        body          = request_body();
        body["input"] = input;
        rejected(body, "input", "invalid_type");
    }
    body          = request_body();
    body["input"] = {{{"role", "user"}, {"content", {{{"type", "input_text"}, {"text", "abc"}}}}}};
    const Json message_body = body;
    for (const std::string role : {"tool", "User", ""}) {
        body["input"][0]["role"] = role;
        rejected(body, "input[0].role");
    }
    for (const std::string key : {"role", "content"}) {
        body = message_body;
        body["input"][0].erase(key);
        rejected(body, "input[0]." + key, "missing_required_parameter");
    }
    for (const std::string key : {"type", "text"}) {
        body = message_body;
        body["input"][0]["content"][0].erase(key);
        rejected(body, "input[0].content[0]." + key, "missing_required_parameter");
    }
    for (const auto& [pointer, param] : std::vector<std::pair<std::string, std::string>>{
             {"/input/0/extra", "input[0].extra"},
             {"/input/0/content/0/extra", "input[0].content[0].extra"}}) {
        body                              = message_body;
        body[Json::json_pointer(pointer)] = nullptr;
        rejected(body, param, "unknown_parameter");
    }
    for (const auto& [pointer, param] : std::vector<std::pair<std::string, std::string>>{
             {"/input/0", "input[0]"},
             {"/input/0/role", "input[0].role"},
             {"/input/0/type", "input[0].type"},
             {"/input/0/content", "input[0].content"},
             {"/input/0/content/0", "input[0].content[0]"},
             {"/input/0/content/0/type", "input[0].content[0].type"},
             {"/input/0/content/0/text", "input[0].content[0].text"}}) {
        body                              = message_body;
        body[Json::json_pointer(pointer)] = nullptr;
        rejected(body, param, "invalid_type");
    }
    body                     = message_body;
    body["input"][0]["type"] = "function_call";
    rejected(body, "input[0].type");
    for (const std::string type : {"text", "input_audio", "input_file", "item_reference"}) {
        body                                   = message_body;
        body["input"][0]["content"][0]["type"] = type;
        rejected(body, "input[0].content[0].type");
    }
    for (const std::string url :
         {"data:image/png;base64,ignored", "file:///not-read.png", "ftp://example.com/a.png",
          "/tmp/a.png", "a.png", "HTTPS://example.com/a.png"}) {
        body                           = message_body;
        body["input"][0]["content"][0] = {{"type", "input_image"}, {"image_url", url}};
        rejected(body, "input[0].content[0].image_url", "invalid_media");
    }
    rejected(Json::array(), "", "invalid_type");
    for (const std::string_view malformed :
         {"", "{", "null true", "{\"input\":NaN}", "{\"input\":\"\\ud800\"}",
          "{\"input\":\"\\udfff\"}"}) {
        rejected_body(malformed, "", "invalid_json");
    }
    for (const std::string& bytes :
         {std::string("\x80"), std::string("\xC0\xAF"), std::string("\xE2\x82"),
          std::string("\xED\xA0\x80"), std::string("\xF4\x90\x80\x80")}) {
        rejected_body("{\"model\":\"" + bytes + "\"}", "", "invalid_json");
    }
}

void string_limit(Json body, const std::string& pointer, const std::string& param,
                  std::size_t maximum) {
    const Json::json_pointer path(pointer);
    body[path] = std::string(maximum - 1, 'a') + "\U00010437";
    static_cast<void>(api::parse_request(body.dump()));
    check(true, param + " allows its maximum Unicode character count");
    body[path].get_ref<std::string&>() += "b";
    rejected(body, param);
    body[path] = "";
    static_cast<void>(api::parse_request(body.dump()));
    check(true, param + " allows zero Unicode characters");
}

void array_limit(Json body, const std::string& pointer, const std::string& param,
                 const Json& element, std::size_t minimum, std::size_t maximum) {
    const Json::json_pointer path(pointer);
    for (const std::size_t count : {minimum, maximum}) {
        body[path] = std::vector<Json>(count, element);
        static_cast<void>(api::parse_request(body.dump()));
        check(true, param + " allows boundary count " + std::to_string(count));
    }
    body[path].push_back(element);
    rejected(body, param);
    if (minimum != 0) {
        body[path] = std::vector<Json>(minimum - 1, element);
        rejected(body, param);
    }
}

void test_limits() {
    for (const auto& [pointer, param] : std::vector<std::pair<std::string, std::string>>{
             {"/model", "model"},
             {"/questions/0/name", "questions[0].name"},
             {"/questions/0/instructions", "questions[0].instructions"},
             {"/questions/1/choices/0/value", "questions[1].choices[0].value"},
             {"/questions/1/choices/0/description", "questions[1].choices[0].description"},
             {"/questions/2/levels/0/label", "questions[2].levels[0].label"},
             {"/questions/2/levels/0/description", "questions[2].levels[0].description"}}) {
        string_limit(question_set(), pointer, param, 1048576);
    }
    string_limit(request_body(), "/safety_identifier", "safety_identifier", 128);
    string_limit(request_body(), "/input", "input", 10485760);
    Json body     = request_body();
    body["input"] = {{{"role", "user"}, {"content", ""}}};
    string_limit(body, "/input/0/content", "input[0].content", 10485760);
    body["input"][0]["content"] = {{{"type", "input_text"}, {"text", ""}}};
    string_limit(body, "/input/0/content/0/text", "input[0].content[0].text", 10485760);
    array_limit(body, "/input/0/content", "input[0].content",
                {{"type", "input_text"}, {"text", ""}}, 0, 16384);
    array_limit(request_body(), "/input", "input", {{"role", "user"}, {"content", ""}}, 0, 131072);
    array_limit(request_body(), "/questions", "questions",
                {{"type", "predicate"}, {"instructions", ""}}, 1, 400);
    array_limit(request_body(), "/questions/0/instructions", "questions[0].instructions",
                {{"type", "input_text"}, {"text", ""}}, 1, 16384);
    Json tools                            = request_body();
    tools["questions"][0]["instructions"] = Json::array({{{"type", "input_text"}, {"text", ""}}});
    string_limit(tools, "/questions/0/instructions/0/text", "questions[0].instructions[0].text",
                 10485760);
    string_limit(request_body(), "/prompt_cache_key", "prompt_cache_key", 64);
    tools          = request_body();
    tools["input"] = {{{"type", "function_call"},
                       {"call_id", "c"},
                       {"name", "f"},
                       {"arguments", ""},
                       {"id", ""}}};
    string_limit(tools, "/input/0/arguments", "input[0].arguments", 1048576);
    string_limit(tools, "/input/0/id", "input[0].id", 1048576);
    tools["input"][0]["type"] = "custom_tool_call";
    tools["input"][0].erase("arguments");
    tools["input"][0]["input"] = "";
    string_limit(tools, "/input/0/input", "input[0].input", 1048576);
    tools["input"] = {
        {{"type", "custom_tool_call"}, {"call_id", "c"}, {"name", "f"}, {"input", ""}},
        {{"type", "custom_tool_call_output"}, {"call_id", "c"}, {"output", ""}}};
    string_limit(tools, "/input/1/output", "input[1].output", 10485760);
    array_limit(question_set(), "/questions/1/choices", "questions[1].choices",
                {{"value", "repeated"}}, 2, 255);
    array_limit(question_set(), "/questions/2/levels", "questions[2].levels",
                {{"label", "repeated"}}, 2, 10);
    body["input"][0]["content"] = {{{"type", "input_text"}, {"text", std::string(10485760, 'a')}},
                                   {{"type", "input_text"}, {"text", "b"}}};
    check(flattened(api::parse_request(body.dump()).input.decision).size() == 10485761,
          "input text limit applies to each part, not concatenated evidence");
}

void test_images() {
    using ninfer::ContentPartKind;
    using ninfer::ImageDetail;
    namespace acquire   = ninfer::product::media_acquire;
    const Json image    = {{"type", "input_image"}, {"image_url", "data:image/png;base64,AA=="}};
    const Json remote   = {{"type", "input_image"}, {"image_url", "https://example.com/a.png"}};
    Json body           = request_body();
    body["input"]       = {{{"role", "user"},
                            {"content",
                             {{{"type", "input_text"}, {"text", "before"}},
                              image,
                              {{"type", "input_text"}, {"text", "after"}}}}},
                           {{"role", "user"}, {"content", {remote}}}};
    body["questions"][0]["instructions"] = {{{"type", "input_text"}, {"text", "Is "}},
                                            image,
                                            {{"type", "input_text"}, {"text", "it?"}}};
    api::Request parsed = api::parse_request(body.dump());
    const auto& images                   = parsed.input.images;
    check(images.size() == 3 &&
              flattened(parsed.input.decision) == "before<image>after\n\n<image>" &&
              images[0].param == "input[0].content[1].image_url" &&
              images[1].param == "input[1].content[0].image_url" &&
              images[2].param == "questions[0].instructions[1].image_url",
          "image order, adjacent text, message separators and source paths are preserved");
    check(images[0].source.kind == acquire::SourceKind::Data &&
              images[0].source.media_type == "image/png" &&
              images[0].source.value == image["image_url"].get<std::string>() &&
              images[1].source.kind == acquire::SourceKind::Url &&
              images[1].source.value == "https://example.com/a.png" &&
              images[1].source.media_type.empty() && images[0].source.bytes.empty(),
          "parsing classifies data and HTTP(S) sources without acquiring bytes");
    const auto& instructions = parsed.input.decision.questions[0].instructions;
    check(instructions.size() == 3 && instructions[0].text == "Is " &&
              instructions[1].kind == ContentPartKind::Image && instructions[2].text == "it?",
          "question images keep their place between instruction texts");
    std::vector<std::string> order;
    const auto owned =
        api::to_decision_input(std::move(parsed.input), [&](const api::ImageSource& source) {
            order.push_back(source.param);
            return ninfer::OwnedMedia{.kind  = ninfer::MediaKind::Image,
                                      .bytes = {static_cast<std::uint8_t>(order.size())}};
        });
    check(order == std::vector<std::string>{"input[0].content[1].image_url",
                                            "input[1].content[0].image_url",
                                            "questions[0].instructions[1].image_url"} &&
              owned.state[0].parts[1].image.bytes == std::vector<std::uint8_t>{1} &&
              owned.state[1].parts[0].image.bytes == std::vector<std::uint8_t>{2} &&
              owned.questions[0].instructions[1].image.bytes == std::vector<std::uint8_t>{3} &&
              owned.questions[0].options.size() == 2 &&
              owned.overflow == ninfer::DecisionStateOverflow::Reject,
          "acquisition fills state then question images in order and rejects state truncation");
    const auto text_only =
        api::to_decision_input(api::parse_request(request_body().dump()).input, {});
    check(flattened(text_only) == "evidence" &&
              text_only.overflow == ninfer::DecisionStateOverflow::Reject,
          "OpenAI text also rejects overflow before Engine preparation");
    body          = request_body();
    body["input"] = {{{"role", "user"}, {"content", {image}}}};
    for (const auto& [detail, expected] :
         std::vector<std::pair<Json, ImageDetail>>{{nullptr, ImageDetail::Auto},
                                                   {"auto", ImageDetail::Auto},
                                                   {"low", ImageDetail::Low},
                                                   {"high", ImageDetail::High},
                                                   {"original", ImageDetail::Original}}) {
        body["input"][0]["content"][0]["detail"] = detail;
        const auto input = api::to_decision_input(api::parse_request(body.dump()).input,
                                                  [](const auto&) { return ninfer::OwnedMedia{}; });
        check(input.state.back().parts.back().detail == expected,
              "detail survives source acquisition");
    }
    for (const Json& detail :
         {Json("invalid"), Json(false), Json(4), Json::array(), Json::object()}) {
        body["input"][0]["content"][0]["detail"] = detail;
        rejected(body, "input[0].content[0].detail",
                 detail.is_string() ? "invalid_value" : "invalid_type");
    }
    for (const std::string& source :
         {"", "data:image/png,AA==", "data:video/mp4;base64,AA==", "data:image/;base64,AA==",
          "data:image/png;base64,", "data:image/png;base64,AA", "data:image/png;base64,=AAA",
          "data:image/png;base64,A===", "data:image/png;base64,!!!!"}) {
        body["input"][0]["content"][0]              = image;
        body["input"][0]["content"][0]["image_url"] = source;
        rejected(body, "input[0].content[0].image_url", "invalid_media");
    }
    for (const Json& source : {Json(nullptr), Json(false), Json(3), Json::object()}) {
        body["input"][0]["content"][0]["image_url"] = source;
        rejected(body, "input[0].content[0].image_url", "invalid_type");
    }
    body["input"][0]["content"][0] = {{"type", "input_image"}};
    rejected(body, "input[0].content[0].image_url", "missing_required_parameter");
    body["input"][0]["content"][0]            = image;
    body["input"][0]["content"][0]["file_id"] = "file-not-supported";
    rejected(body, "input[0].content[0].file_id", "unknown_parameter");
    body["input"][0]["content"][0] = {{"type", "input_video"},
                                      {"video_url", "data:video/mp4;base64,AA=="}};
    rejected(body, "input[0].content[0].type");
    body["input"][0]["content"] = std::vector<Json>(128, image);
    check(api::parse_request(body.dump()).input.images.size() == 128,
          "128 image sources are accepted");
    body["input"].push_back({{"role", "user"}, {"content", {image}}});
    rejected(body, "input[1].content[0]");
    // The limit spans input messages, tool outputs and every question's instructions.
    body["input"] = {
        {{"role", "user"}, {"content", std::vector<Json>(100, image)}},
        {{"type", "function_call"}, {"call_id", "c"}, {"name", "f"}, {"arguments", ""}},
        {{"type", "function_call_output"},
         {"call_id", "c"},
         {"output", std::vector<Json>(20, remote)}}};
    body["questions"] = {{{"type", "predicate"}, {"instructions", std::vector<Json>(4, image)}},
                         {{"type", "predicate"}, {"instructions", std::vector<Json>(4, remote)}}};
    const api::Request limit = api::parse_request(body.dump());
    check(limit.input.images.size() == 128 &&
              limit.input.images[100].param == "input[2].output[0].image_url" &&
              limit.input.images[127].param == "questions[1].instructions[3].image_url",
          "128 images across input, tool outputs and instructions are accepted");
    body["questions"][1]["instructions"].push_back(image);
    rejected(body, "questions[1].instructions[4]");
    body["questions"][1]["instructions"] = {{{"type", "input_text"}, {"text", "x"}}};
    body["input"][2]["output"].push_back(image);
    body["input"][2]["output"].push_back(image);
    body["input"][2]["output"].push_back(image);
    body["input"][2]["output"].push_back(image);
    body["input"][2]["output"].push_back(image);
    rejected(body, "questions[0].instructions[3]");
    body          = request_body();
    body["input"] = {{{"role", "user"}, {"content", {image}}}};
    body["input"][0]["content"][0]["image_url"] =
        "data:image/png;base64," + std::string(1048580, 'A');
    check(api::parse_request(body.dump()).input.images.size() == 1,
          "image source strings are not capped by the default text string limit");
    body["questions"][0]["instructions"] = {
        {{"type", "input_image"}, {"image_url", "http://example.com/q.png"}, {"detail", "low"}}};
    const api::Request question = api::parse_request(body.dump());
    check(question.input.images.size() == 2 &&
              question.input.images[1].source.kind == acquire::SourceKind::Url &&
              question.input.decision.questions[0].instructions[0].detail == ImageDetail::Low,
          "question images accept HTTP URLs and detail");
    for (const std::string url : {"ftp://example.com/q.png", "file:///q.png", "q.png"}) {
        body["questions"][0]["instructions"][0]["image_url"] = url;
        rejected(body, "questions[0].instructions[0].image_url", "invalid_media");
    }
    body["questions"][0]["instructions"][0]["image_url"] = "https://example.com/q.png";
    body["questions"][0]["instructions"][0]["file_id"]   = "file-x";
    rejected(body, "questions[0].instructions[0].file_id", "unknown_parameter");
}

Json call(std::string_view type, std::string_view id) {
    Json item = {{"type", type}, {"call_id", id}};
    if (type == "function_call") {
        item["name"]      = "f";
        item["arguments"] = "{}";
    } else if (type == "custom_tool_call") {
        item["name"]  = "f";
        item["input"] = "";
    } else {
        item["output"] = "done";
    }
    return item;
}

void test_items() {
    using ninfer::DecisionItemKind;
    using ninfer::ContentPartKind;
    Json body     = request_body();
    body["input"] = Json::array(
        {{{"role", "developer"}, {"content", "Be strict."}},
         {{"role", "system"},
          {"type", "message"},
          {"content",
           {{{"type", "input_text"},
             {"text", "sys"},
             {"prompt_cache_breakpoint", {{"mode", "explicit"}}}}}}},
         {{"role", "user"},
          {"content",
           {{{"type", "input_text"}, {"text", "hi"}, {"prompt_cache_breakpoint", nullptr}},
            {{"type", "input_json"}, {"data", Json::parse(R"({"b":1,"a":[true,null]})")}},
            {{"type", "input_image"},
             {"image_url", "https://example.com/u.png"},
             {"prompt_cache_breakpoint", Json::object()}}}}},
         {{"role", "assistant"},
          {"phase", "final_answer"},
          {"content",
           {{{"type", "output_text"}, {"text", "ok"}}, {{"type", "refusal"}, {"refusal", "no"}}}}},
         {{"role", "assistant"}, {"phase", nullptr}, {"content", "plain"}},
         {{"type", "function_call"},
          {"call_id", "c1"},
          {"name", "lookup.v2"},
          {"arguments", "{\"q\": 1}"},
          {"namespace", "tools"},
          {"id", "fc_1"},
          {"status", "completed"}},
         {{"type", "function_call_output"},
          {"call_id", "c1"},
          {"output",
           {{{"type", "input_text"}, {"text", "result"}},
            {{"type", "input_image"},
             {"image_url", "data:image/png;base64,AA=="},
             {"prompt_cache_breakpoint", {{"mode", "explicit"}}}}}},
          {"status", nullptr}},
         {{"type", "custom_tool_call"},
          {"call_id", "c2"},
          {"name", "patch"},
          {"input", "*** diff"},
          {"id", nullptr},
          {"namespace", nullptr}},
         {{"type", "custom_tool_call_output"}, {"call_id", "c2"}, {"output", "applied"}},
         {{"type", "function_call"}, {"call_id", "c3"}, {"name", "never"}, {"arguments", ""}}});
    const api::Request parsed = api::parse_request(body.dump());
    const auto& state         = parsed.input.decision.state;
    std::vector<DecisionItemKind> kinds;
    for (const auto& item : state) { kinds.push_back(item.kind); }
    check(kinds ==
              std::vector<DecisionItemKind>{
                  DecisionItemKind::Developer, DecisionItemKind::Developer, DecisionItemKind::User,
                  DecisionItemKind::Assistant, DecisionItemKind::Assistant,
                  DecisionItemKind::FunctionCall, DecisionItemKind::FunctionCallOutput,
                  DecisionItemKind::CustomToolCall, DecisionItemKind::CustomToolCallOutput,
                  DecisionItemKind::FunctionCall},
          "every input item variant maps to its kind; system is a developer item");
    check(state[0].parts.size() == 1 && state[0].parts[0].text == "Be strict." &&
              state[1].parts[0].text == "sys" && state[1].parts[0].cache_breakpoint &&
              !state[2].parts[0].cache_breakpoint &&
              state[2].parts[1].text == R"({"b":1,"a":[true,null]})" &&
              state[2].parts[2].kind == ContentPartKind::Image &&
              state[2].parts[2].cache_breakpoint,
          "message parts, rendered JSON and explicit breakpoints are kept in place");
    check(state[3].parts.size() == 2 && state[3].parts[0].text == "ok" &&
              state[3].parts[1].text == "no" && state[4].parts[0].text == "plain",
          "assistant output text and refusal text are text parts");
    check(state[5].call_id == "c1" && state[5].name == "tools.lookup.v2" &&
              state[5].arguments == "{\"q\": 1}" && state[5].parts.empty() &&
              state[6].call_id == "c1" && state[6].name == "tools.lookup.v2" &&
              state[6].parts.size() == 2 && state[6].parts[0].text == "result" &&
              state[6].parts[1].kind == ContentPartKind::Image &&
              state[6].parts[1].cache_breakpoint,
          "function calls carry namespaced names and verbatim arguments; outputs copy the name");
    check(state[7].name == "patch" && state[7].arguments == "*** diff" &&
              state[8].name == "patch" && state[8].parts[0].text == "applied" &&
              state[9].name == "never",
          "custom calls carry their input; outputs copy the name; calls need no output");
    check(parsed.input.images.size() == 2 &&
              parsed.input.images[0].param == "input[2].content[2].image_url" &&
              parsed.input.images[1].param == "input[6].output[1].image_url",
          "tool output images carry their output path");
    check(flattened(parsed.input.decision) == "<conversation>",
          "a non-user item leaves the user-only rendering");

    const auto with_input = [](Json input) {
        Json result     = request_body();
        result["input"] = std::move(input);
        return result;
    };
    const auto message = [&](std::string_view role, const Json& part) {
        return with_input(Json::array({{{"role", role}, {"content", Json::array({part})}}}));
    };
    const Json text_part  = {{"type", "input_text"}, {"text", "x"}};
    const Json image_part = {{"type", "input_image"}, {"image_url", "data:image/png;base64,AA=="}};
    const Json json_part  = {{"type", "input_json"}, {"data", Json::object()}};
    const Json output     = {{"type", "output_text"}, {"text", "x"}};
    const Json refusal    = {{"type", "refusal"}, {"refusal", "x"}};
    for (const std::string role : {"developer", "system"}) {
        for (const Json& part : {image_part, json_part, output, refusal}) {
            rejected(message(role, part), "input[0].content[0].type");
        }
    }
    for (const Json& part : {text_part, image_part, json_part}) {
        rejected(message("assistant", part), "input[0].content[0].type");
    }
    for (const Json& part : {output, refusal}) {
        rejected(message("user", part), "input[0].content[0].type");
    }
    Json marked                       = output;
    marked["prompt_cache_breakpoint"] = nullptr;
    rejected(message("assistant", marked), "input[0].content[0].prompt_cache_breakpoint",
             "unknown_parameter");
    marked                            = json_part;
    marked["prompt_cache_breakpoint"] = nullptr;
    rejected(message("user", marked), "input[0].content[0].prompt_cache_breakpoint",
             "unknown_parameter");
    body                      = message("assistant", output);
    body["input"][0]["phase"] = "draft";
    rejected(body, "input[0].phase");
    body                      = message("user", text_part);
    body["input"][0]["phase"] = "commentary";
    rejected(body, "input[0].phase", "unknown_parameter");
    rejected(with_input({{{"type", "reasoning"}, {"summary", Json::array()}}}), "input[0].type");
    rejected(with_input({{{"type", "message"}, {"content", "x"}}}), "input[0].role",
             "missing_required_parameter");
    rejected(with_input({{{"content", "x"}}}), "input[0].role", "missing_required_parameter");

    // Tool output parts: text and images only, with breakpoints.
    for (const Json& part : {json_part, output, refusal}) {
        Json item      = call("function_call_output", "c");
        item["output"] = Json::array({part});
        rejected(with_input({call("function_call", "c"), item}), "input[1].output[0].type");
    }

    // Call fields.
    const auto call_body = [&](const Json& item) { return with_input(Json::array({item})); };
    Json item            = call("function_call", "c");
    item["output"]       = "x";
    rejected(call_body(item), "input[0].output", "unknown_parameter");
    for (const std::string key : {"call_id", "name", "arguments"}) {
        item = call("function_call", "c");
        item.erase(key);
        rejected(call_body(item), "input[0]." + key, "missing_required_parameter");
    }
    for (const auto& [type, limit] : std::vector<std::pair<std::string, std::size_t>>{
             {"function_call", 128}, {"custom_tool_call", 64}}) {
        item         = call(type, "c");
        item["name"] = std::string(limit, 'a');
        static_cast<void>(api::parse_request(call_body(item).dump()));
        item["name"] = std::string(limit + 1, 'a');
        rejected(call_body(item), "input[0].name");
        item["name"]      = "ok";
        item["namespace"] = std::string(limit, 'n');
        check(api::parse_request(call_body(item).dump()).input.decision.state[0].name ==
                  std::string(limit, 'n') + ".ok",
              type + " namespace at its length limit");
        item["namespace"] = std::string(limit + 1, 'n');
        rejected(call_body(item), "input[0].namespace");
        for (const std::string bad : {"", "a b", "a.b", "a/b", "é"}) {
            item["namespace"] = bad;
            rejected(call_body(item), "input[0].namespace");
        }
        item.erase("namespace");
        for (const std::string bad : {"", "a b", "a/b", "é"}) {
            item["name"] = bad;
            rejected(call_body(item), "input[0].name");
        }
        item["name"] = "a.b";
        if (type == "function_call") {
            static_cast<void>(api::parse_request(call_body(item).dump()));
        } else {
            rejected(call_body(item), "input[0].name");
        }
        item["name"]    = "ok";
        item["call_id"] = std::string(64, 'i');
        static_cast<void>(api::parse_request(call_body(item).dump()));
        for (const std::string bad : {std::string(65, 'i'), std::string()}) {
            item["call_id"] = bad;
            rejected(call_body(item), "input[0].call_id");
        }
        item["call_id"] = "c";
        for (const std::string status : {"in_progress", "completed", "incomplete"}) {
            item["status"] = status;
            static_cast<void>(api::parse_request(call_body(item).dump()));
        }
        item["status"] = "done";
        rejected(call_body(item), "input[0].status");
        item["status"] = 1;
        rejected(call_body(item), "input[0].status", "invalid_type");
        item.erase("status");
        item["id"] = 1;
        rejected(call_body(item), "input[0].id", "invalid_type");
    }

    // Outputs follow an earlier call with the same id and kind; call ids are unique.
    rejected(with_input({call("function_call_output", "c")}), "input[0].call_id");
    rejected(with_input({call("function_call_output", "c"), call("function_call", "c")}),
             "input[0].call_id");
    rejected(with_input({call("function_call", "c"), call("function_call_output", "d")}),
             "input[1].call_id");
    rejected(with_input({call("function_call", "c"), call("custom_tool_call_output", "c")}),
             "input[1].call_id");
    rejected(with_input({call("custom_tool_call", "c"), call("function_call_output", "c")}),
             "input[1].call_id");
    rejected(with_input({call("function_call", "c"), call("function_call", "c")}),
             "input[1].call_id");
    rejected(with_input({call("function_call", "c"), call("custom_tool_call", "c")}),
             "input[1].call_id");
    static_cast<void>(api::parse_request(
        with_input({call("function_call", "c"), call("custom_tool_call", "d"),
                    call("custom_tool_call_output", "d"), call("function_call_output", "c"),
                    call("function_call_output", "c")})
            .dump()));
    check(true, "interleaved outputs and repeated outputs for one call are accepted");
}

struct Case {
    Json value;
    std::string param;
    std::string code;
};

void test_breakpoints_and_cache_options() {
    Json body     = request_body();
    body["input"] = {{{"role", "user"},
                      {"content",
                       {{{"type", "input_text"},
                         {"text", "x"},
                         {"prompt_cache_breakpoint", {{"mode", "explicit"}}}}}}}};
    check(api::parse_request(body.dump()).input.decision.state[0].parts[0].cache_breakpoint,
          "explicit breakpoint is accepted");
    for (const auto& [marker, param, code] :
         std::vector<Case>{{{{"mode", "implicit"}}, ".mode", "invalid_value"},
                           {{{"mode", nullptr}}, ".mode", "invalid_type"},
                           {{{"ttl", "30m"}}, ".ttl", "unknown_parameter"},
                           {Json("explicit"), "", "invalid_type"},
                           {Json(true), "", "invalid_type"}}) {
        body["input"][0]["content"][0]["prompt_cache_breakpoint"] = marker;
        rejected(body, "input[0].content[0].prompt_cache_breakpoint" + param, code);
    }
    body                                 = request_body();
    body["questions"][0]["instructions"] = {
        {{"type", "input_text"}, {"text", "x"}, {"prompt_cache_breakpoint", nullptr}}};
    rejected(body, "questions[0].instructions[0].prompt_cache_breakpoint", "unknown_parameter");
    body["questions"][0]["instructions"] = {{{"type", "input_image"},
                                             {"image_url", "data:image/png;base64,AA=="},
                                             {"prompt_cache_breakpoint", nullptr}}};
    rejected(body, "questions[0].instructions[0].prompt_cache_breakpoint", "unknown_parameter");

    body                        = request_body();
    const api::Request defaults = api::parse_request(body.dump());
    check(defaults.input.decision.cache_key.empty() &&
              defaults.input.decision.cache_mode == ninfer::PromptCacheMode::Implicit,
          "absent cache fields are the shared partition in implicit mode");
    body["prompt_cache_key"]     = "tenant-7";
    body["prompt_cache_options"] = {{"mode", "explicit"}, {"ttl", "30m"}};
    const api::Request keyed     = api::parse_request(body.dump());
    check(keyed.input.decision.cache_key == "tenant-7" &&
              keyed.input.decision.cache_mode == ninfer::PromptCacheMode::Explicit,
          "prompt_cache_key and explicit mode reach the decision input");
    for (const Json& options : {Json(nullptr), Json::object(), Json{{"mode", nullptr}},
                                Json{{"mode", "implicit"}}, Json{{"ttl", "30m"}}}) {
        body["prompt_cache_options"] = options;
        check(api::parse_request(body.dump()).input.decision.cache_mode ==
                  ninfer::PromptCacheMode::Implicit,
              "implicit cache options: " + options.dump());
    }
    body["prompt_cache_key"] = nullptr;
    check(api::parse_request(body.dump()).input.decision.cache_key.empty(),
          "null prompt_cache_key is the shared partition");
    body["prompt_cache_key"] = 7;
    rejected(body, "prompt_cache_key", "invalid_type");
    body.erase("prompt_cache_key");
    for (const auto& [options, param, code] :
         std::vector<Case>{{Json{{"mode", "auto"}}, "prompt_cache_options.mode", "invalid_value"},
                           {Json{{"mode", 1}}, "prompt_cache_options.mode", "invalid_type"},
                           {Json{{"ttl", "1h"}}, "prompt_cache_options.ttl", "invalid_value"},
                           {Json{{"ttl", nullptr}}, "prompt_cache_options.ttl", "invalid_type"},
                           {Json{{"extra", 1}}, "prompt_cache_options.extra", "unknown_parameter"},
                           {Json("explicit"), "prompt_cache_options", "invalid_type"}}) {
        body["prompt_cache_options"] = options;
        rejected(body, param, code);
    }
}

Json nested(std::size_t levels) {
    Json value = Json::object();
    for (std::size_t level = 1; level < levels; ++level) {
        Json outer = Json::object();
        outer["a"] = std::move(value);
        value      = std::move(outer);
    }
    return value;
}

void test_input_json() {
    Json data                  = Json::object();
    data["z"]                  = 1;
    data["a"]                  = Json::object();
    data["a"]["\xC3\xA9"]      = "\xE9\x9B\xAA\n\x01";
    data["a"]["n"]             = Json::array({1.5, 1e20, -3, true, nullptr, Json::array()});
    data["s"]                  = "\"q\"/";
    Json body                  = request_body();
    body["input"]              = {{{"role", "user"},
                                   {"content",
                                    {{{"type", "input_text"}, {"text", "A "}},
                                     {{"type", "input_json"}, {"data", data}},
                                     {{"type", "input_text"}, {"text", " B"}}}}}};
    const std::string expected = "{\"z\":1,\"a\":{\"\xC3\xA9\":\"\xE9\x9B\xAA\\n\\u0001\",\"n\":[1."
                                 "5,1e+20,-3,true,null,[]]},"
                                 "\"s\":\"\\\"q\\\"/\"}";
    // The request text escapes non-ASCII; the rendering must not.
    const api::Request parsed = api::parse_request(body.dump(2, ' ', true));
    check(parsed.input.decision.state[0].parts.size() == 3 &&
              parsed.input.decision.state[0].parts[1].text == expected &&
              flattened(parsed.input.decision) == "A " + expected + " B",
          "input_json renders compact, in key order, with non-ASCII verbatim, in place: " +
              parsed.input.decision.state[0].parts[1].text);
    body["input"][0]["content"][1]["data"] = Json::parse(R"([{"a":1},{}])");
    check(api::parse_request(body.dump()).input.decision.state[0].parts[1].text ==
              R"([{"a":1},{}])",
          "an array of objects renders as an array");
    body["input"][0]["content"][1]["data"] = Json::array();
    check(api::parse_request(body.dump()).input.decision.state[0].parts[1].text == "[]",
          "an empty array of objects is accepted");
    for (const Json& bad : {Json(nullptr), Json("x"), Json(1), Json(true)}) {
        body["input"][0]["content"][1]["data"] = bad;
        rejected(body, "input[0].content[1].data", "invalid_type");
    }
    body["input"][0]["content"][1]["data"] = Json::parse(R"([{}, 1])");
    rejected(body, "input[0].content[1].data[1]", "invalid_type");
    body["input"][0]["content"][1].erase("data");
    rejected(body, "input[0].content[1].data", "missing_required_parameter");

    // Python keeps any integer exactly; one outside 64 bits is rejected, never rounded.
    body["input"][0]["content"][1]["data"] = {{"id", "ID"}};
    const std::string text                 = body.dump();
    const auto with_id                     = [&](std::string_view id) {
        std::string out = text;
        out.replace(out.find("\"ID\""), 4, id);
        return out;
    };
    for (const std::string_view id : {"18446744073709551615", "-9223372036854775808"}) {
        check(api::parse_request(with_id(id)).input.decision.state[0].parts[1].text ==
                  "{\"id\":" + std::string(id) + "}",
              "a 64-bit integer renders exactly: " + std::string(id));
    }
    check(api::parse_request(with_id("18446744073709551616.0"))
                  .input.decision.state[0]
                  .parts[1]
                  .text == R"({"id":1.8446744073709552e+19})",
          "a float beyond 64 bits renders as Python's float repr");
    for (const std::string_view id : {"18446744073709551616", "-9223372036854775809"}) {
        rejected_body(with_id(id), "", "invalid_value");
    }
    rejected_body(text.substr(0, text.size() - 1), "", "invalid_json");

    // Container levels: the root is level 1.
    body["input"][0]["content"][1]["data"] = nested(32);
    static_cast<void>(api::parse_request(body.dump()));
    check(true, "32 container levels are accepted");
    body["input"][0]["content"][1]["data"] = nested(33);
    rejected(body, "input[0].content[1].data");
    Json array_root                        = Json::array({nested(31)});
    body["input"][0]["content"][1]["data"] = array_root;
    static_cast<void>(api::parse_request(body.dump()));
    array_root[0]                          = nested(32);
    body["input"][0]["content"][1]["data"] = array_root;
    rejected(body, "input[0].content[1].data");

    // Values: the root object plus one scalar per key.
    Json wide = Json::object();
    for (int key = 0; key < 9999; ++key) { wide["k" + std::to_string(key)] = 0; }
    body["input"][0]["content"][1]["data"] = wide;
    static_cast<void>(api::parse_request(body.dump()));
    check(true, "10,000 values are accepted");
    wide["k9999"]                          = 0;
    body["input"][0]["content"][1]["data"] = wide;
    rejected(body, "input[0].content[1].data");
    Json containers = Json::object();
    containers["a"] = Json::array();
    for (int value = 0; value < 9998; ++value) { containers["a"].push_back(Json::object()); }
    body["input"][0]["content"][1]["data"] = containers;
    static_cast<void>(api::parse_request(body.dump()));
    containers["a"].push_back(Json::object());
    body["input"][0]["content"][1]["data"] = containers;
    rejected(body, "input[0].content[1].data");

    // Bytes: {"s":"<n bytes>"} is n + 8 compact bytes, measured after rendering.
    Json sized                             = Json::object();
    sized["s"]                             = std::string(262144 - 8, 'x');
    body["input"][0]["content"][1]["data"] = sized;
    static_cast<void>(api::parse_request(body.dump(4)));
    check(true, "256 KiB of compact JSON is accepted despite a larger request text");
    sized["s"] = std::string((262144 - 8) / 2, 'x') + std::string((262144 - 8) / 2, '\n');
    body["input"][0]["content"][1]["data"] = sized;
    rejected(body, "input[0].content[1].data");
    std::string accents;
    for (int i = 0; i < (262144 - 8) / 2; ++i) { accents += "\xC3\xA9"; }
    sized["s"]                             = accents;
    body["input"][0]["content"][1]["data"] = sized;
    static_cast<void>(api::parse_request(body.dump(-1, ' ', true)));
    check(true, "non-ASCII counts its UTF-8 bytes, not its escaped request text");
    sized["s"]                             = accents + "x";
    body["input"][0]["content"][1]["data"] = sized;
    rejected(body, "input[0].content[1].data");

    // Question instructions: text and JSON parts merge into one text part.
    body                                 = request_body();
    body["questions"][0]["instructions"] = {{{"type", "input_text"}, {"text", "Does "}},
                                            {{"type", "input_json"}, {"data", {{"k", "v"}}}},
                                            {{"type", "input_text"}, {"text", " match?"}}};
    const api::Request merged            = api::parse_request(body.dump());
    const auto& instructions             = merged.input.decision.questions[0].instructions;
    check(instructions.size() == 1 && instructions[0].text == R"(Does {"k":"v"} match?)",
          "instruction texts and JSON merge into one text part");
    body["questions"][0]["instructions"] = {{{"type", "output_text"}, {"text", "x"}}};
    rejected(body, "questions[0].instructions[0].type");
    body["questions"][0]["instructions"] = {{{"type", "input_json"}, {"data", nested(33)}}};
    rejected(body, "questions[0].instructions[0].data");
}

struct Oracle {
    std::size_t best;
    double score;
    double choice_confidence;
    double score_confidence;
};

Oracle oracle(std::span<const float> row) {
    const std::size_t best =
        static_cast<std::size_t>(std::max_element(row.begin(), row.end()) - row.begin());
    double total    = 0.0;
    double score    = 0.0;
    double distance = 0.0;
    for (std::size_t i = 0; i < row.size(); ++i) {
        const double probability = static_cast<double>(row[i]);
        total += probability;
        score += static_cast<double>(i) * probability;
        distance += std::abs(static_cast<double>(i) - static_cast<double>(best)) * probability;
    }
    if (row.size() == 1) { return {best, score, 1.0, 1.0}; }
    const double count   = static_cast<double>(row.size());
    const double uniform = 1.0 / count;
    const double maximum = total == 0.0 ? uniform : static_cast<double>(row[best]) / total;
    if (total == 0.0) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            distance += std::abs(static_cast<double>(i) - static_cast<double>(best)) / count;
        }
    } else {
        distance /= total;
    }
    const double spread = static_cast<double>(row.size() * row.size() / 4) / count;
    return {best, score, (maximum - uniform) / (1.0 - uniform),
            std::max(0.0, 1.0 - distance / spread)};
}

void near(double actual, double expected, const std::string& label) {
    check(std::abs(actual - expected) <= 2e-14 * std::max(1.0, std::abs(expected)), label);
}

void test_probability_math() {
    const std::vector<double> cancellation{1e16, 1.0, -1e16};
    check(math::sum(cancellation) == 1.0, "sum must retain compensation");
    for (const std::size_t count : {1, 2, 3, 4, 9, 10, 64, 255}) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            std::vector<float> row(count);
            for (std::size_t i = 0; i < count; ++i) {
                switch (pattern) {
                case 0:
                    row[i] = 0.0F;
                    break;
                case 1:
                    row[i] = 1.0F / static_cast<float>(count);
                    break;
                case 2:
                    row[i] = i == count / 2 ? 1.0F : 0.0F;
                    break;
                case 3:
                    row[i] = i == 0 || i == count - 1 ? 0.5F : 0.0F;
                    break;
                case 4:
                    row[i] = static_cast<float>((i * 37 + 11) % 101) / 100.0F;
                    break;
                case 5:
                    row[i] = i == count / 2 ? 1.0F : 1e-15F;
                    break;
                }
            }
            const Oracle expected = oracle(row);
            const std::vector<double> widened(row.begin(), row.end());
            check(math::first_argmax(widened) == expected.best, "first maximum option wins");
            near(math::weighted_score(widened), expected.score, "independent FP64 weighted score");
            near(math::choice_confidence(widened), expected.choice_confidence,
                 "independent FP64 choice confidence");
            near(math::score_confidence(widened), expected.score_confidence,
                 "independent FP64 score confidence");
            if (count < 2) { continue; }
            Json body         = request_body();
            body["questions"] = Json::array();
            Json choices      = Json::array();
            Json levels       = Json::array();
            for (std::size_t i = 0; i < count; ++i) {
                choices.push_back({{"value", std::to_string(i)}});
                levels.push_back({{"label", std::to_string(i)}});
            }
            body["questions"].push_back(
                {{"type", "choice"}, {"instructions", ""}, {"choices", choices}});
            if (count <= 10) {
                body["questions"].push_back(
                    {{"type", "score"}, {"instructions", ""}, {"levels", levels}});
            }
            const api::Request request = api::parse_request(body.dump());
            ninfer::DecisionResult result;
            result.probabilities = std::vector<std::vector<float>>(request.questions.size(), row);
            const Json answers   = Json::parse(
                api::response_body(request.model, result, request.questions))["answers"];
            check(answers[0]["choice"] == std::to_string(expected.best), "choice from FP32 row");
            near(answers[0]["confidence"], expected.choice_confidence,
                 "choice confidence wire math");
            for (std::size_t i = 0; i < count; ++i) {
                check(answers[0]["probabilities"][i]["probability"].get<double>() ==
                          static_cast<double>(row[i]),
                      "choice FP32 probability loses no precision");
            }
            if (count <= 10) {
                near(answers[1]["score"], expected.score, "score wire math");
                near(answers[1]["confidence"], expected.score_confidence,
                     "score confidence wire math");
                for (std::size_t i = 0; i < count; ++i) {
                    check(answers[1]["probabilities"][i]["probability"].get<double>() ==
                              static_cast<double>(row[i]),
                          "score FP32 probability loses no precision");
                }
            }
        }
    }
}

void test_answers() {
    const api::Request request = api::parse_request(R"({
        "model":"decision-adapter", "input":"evidence", "questions":[
            {"type":"predicate","instructions":""},
            {"type":"choice","name":"same","instructions":"","choices":[
                {"value":true},{"value":"true"},{"value":true},{"value":"false"}]},
            {"type":"choice","name":"same","instructions":"","choices":[
                {"value":true},{"value":"true"}]},
            {"type":"score","name":"","instructions":"","levels":[
                {"label":"low","description":"bottom"},{"label":"mid"},{"label":"low"}]}
        ]})");
    ninfer::DecisionResult result;
    result.probabilities = {
        {0.75F, 0.25F}, {0.25F, 0.5F, 0.125F, 0.125F}, {0.5F, 0.5F}, {0.25F, 0.5F, 0.25F}};
    result.summary.state_tokens  = 71;
    result.summary.branch_tokens = 29;
    result.reused_state_tokens   = 71;
    const Json expected          = Json::parse(R"({"model":"served-name","answers":[
        {"type":"predicate","name":null,"probability":0.25},
        {"type":"choice","name":"same","choice":"true","probabilities":[
            {"value":true,"probability":0.25},{"value":"true","probability":0.5},
            {"value":true,"probability":0.125},{"value":"false","probability":0.125}],
            "confidence":0.3333333333333333},
        {"type":"choice","name":"same","choice":true,"probabilities":[
            {"value":true,"probability":0.5},{"value":"true","probability":0.5}],"confidence":0.0},
        {"type":"score","name":"","score":1.0,"probabilities":[
            {"value":0,"label":"low","probability":0.25},
            {"value":1,"label":"mid","probability":0.5},
            {"value":2,"label":"low","probability":0.25}],"confidence":0.25}
        ],"usage":{"input_tokens":100,"input_tokens_details":{"cached_tokens":71,"cache_write_tokens":0},
        "output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":100}})");
    check(api::response_body("served-name", result, request.questions) == expected.dump(),
          "exact ordered schema, typed values, names, labels, and cached usage");
    result.reused_state_tokens = 0;
    const Json cold = Json::parse(api::response_body("served-name", result, request.questions));
    check(cold["usage"]["input_tokens_details"]["cached_tokens"] == 0 &&
              cold["usage"]["input_tokens"] == 100 && cold["usage"]["total_tokens"] == 100,
          "cold usage counts prefill only");
    result.reused_state_tokens = 40;
    result.cache_write_tokens  = 31;
    const Json written = Json::parse(api::response_body("served-name", result, request.questions));
    check(written["usage"]["input_tokens_details"] ==
                  Json{{"cached_tokens", 40}, {"cache_write_tokens", 31}} &&
              written["usage"]["input_tokens"] == 100,
          "cache writes are reported beside the reused tokens, both inside input_tokens");
    result.reused_state_tokens   = 0;
    result.cache_write_tokens    = 0;
    result.summary.images        = 2;
    result.summary.vision_tokens = 512;
    result.summary.state_tokens += 516;
    const Json visual = Json::parse(api::response_body("served-name", result, request.questions));
    check(visual["usage"]["input_tokens"] == 616 && visual["usage"]["total_tokens"] == 616 &&
              visual["usage"]["output_tokens"] == 0,
          "expanded state already includes vision tokens and delimiters without double counting");
    result.probabilities[0][1] = 0.123456789F;
    const Json precise = Json::parse(api::response_body("served-name", result, request.questions));
    check(precise["answers"][0]["probability"].get<double>() == static_cast<double>(0.123456789F),
          "predicate has no TypeSafe decimal rounding");
    for (const bool wrong_count : {false, true}) {
        ninfer::DecisionResult invalid = result;
        if (wrong_count) {
            invalid.probabilities.pop_back();
        } else {
            invalid.probabilities[0].pop_back();
        }
        bool threw = false;
        try {
            static_cast<void>(api::response_body("m", invalid, request.questions));
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "inconsistent Engine probability shape must not produce an answer");
    }
    result.probabilities[0][1] = std::numeric_limits<float>::quiet_NaN();
    bool threw                 = false;
    try {
        static_cast<void>(api::response_body("m", result, request.questions));
    } catch (const std::domain_error&) { threw = true; }
    check(threw, "non-finite probability must not become a null probability or fake refusal");
}

}

int main() {
    try {
        test_rendering();
        test_validation();
        test_limits();
        test_images();
        test_items();
        test_breakpoints_and_cache_options();
        test_input_json();
        test_probability_math();
        test_answers();
    } catch (const std::exception& error) {
        std::cerr << "OpenAI Decisions product test aborted: " << error.what() << '\n';
        return 1;
    }
    std::cout << checks << " OpenAI Decisions checks, " << failures << " failed\n";
    return failures == 0 ? 0 : 1;
}
