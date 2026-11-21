// Inkling 2 family frontend against its reference implementations: the tokenizer against HF
// `tokenizers`, the chat template against transformers' Jinja rendering, and the output
// semantics against vLLM's Inkling parser behaviour. The golden fixtures come from
// tools/parity/inkling2_mini/frontend_fixtures.py. The checkpoint's tokenizer resources are
// read from NINFER_INKLING2_CHECKPOINT; without it the test skips.
#include "targets/inkling2/impl/frontend/chat_template.h"
#include "targets/inkling2/impl/frontend/python_json.h"
#include "targets/inkling2/impl/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fi = ninfer::targets::inkling2::frontend_internal;
using Json   = nlohmann::json;
using ninfer::TokenId;

int g_failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK(" #condition ") failed\n";        \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

Json read_fixture(std::string_view name) {
    return Json::parse(read_file(std::filesystem::path(NINFER_SOURCE_DIR) /
                                 "tests/targets/inkling2/fixtures" / name));
}

std::string fnv64(const std::vector<TokenId>& ids) {
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (const TokenId id : ids) {
        const auto value = static_cast<std::uint32_t>(id);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (value >> static_cast<unsigned>(shift)) & 0xFFU;
            hash *= 0x100000001B3ULL;
        }
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

std::string codepoint(std::uint32_t cp) {
    std::string out;
    if (cp < 0x80U) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return out;
}

// frontend_fixtures.unicode_sweep_text
std::string unicode_sweep_text(std::uint32_t begin, std::uint32_t end) {
    std::string out;
    for (std::uint32_t cp = begin; cp < end; ++cp) {
        if (cp >= 0xD800U && cp < 0xE000U) { continue; }
        const std::string c = codepoint(cp);
        out += c + "a" + c + "A" + c + " " + c + "'s" + c + "\n" + c + "1";
    }
    return out;
}

// frontend_fixtures.long_document
std::string long_document(const std::vector<std::string>& corpus) {
    std::string body;
    for (std::size_t i = 0; i < corpus.size(); ++i) {
        if (i != 0) { body += "\n\n"; }
        body += corpus[i];
    }
    std::string cjk;
    for (std::uint32_t i = 0; i < 20000; ++i) { cjk += codepoint(0x4E00U + (i * 7919U) % 20000U); }
    std::string doc;
    for (int i = 0; i < 4; ++i) { doc += body; }
    doc += cjk + std::string(10000, 'a') + std::string(5000, ' ') + "x" + std::string(3000, '!') +
           body;
    return doc;
}

std::vector<TokenId> ids_of(const Json& value) { return value.get<std::vector<TokenId>>(); }

void test_tokenizer(const fi::Tokenizer& tokenizer) {
    const Json fixture = read_fixture("tokenizer_cases.json");
    CHECK(tokenizer.vocab_size() == 200058);
    CHECK(tokenizer.eos_token_ids() == std::vector<TokenId>{200006});
    CHECK(tokenizer.token_id("<|content_model_end_sampling|>") == 200006);
    CHECK(tokenizer.is_special(200054) && !tokenizer.is_special(199997));
    CHECK(!tokenizer.is_valid(200058) && !tokenizer.is_valid(201023));

    std::vector<std::string> corpus;
    for (const Json& item : fixture.at("cases")) {
        const std::string text = item.at("text").get<std::string>();
        corpus.push_back(text);
        const std::vector<TokenId> expected = ids_of(item.at("ids"));
        const std::vector<TokenId> parsed   = tokenizer.encode(text, fi::AddedTokens::Parse);
        if (parsed != expected) {
            std::cerr << "encode mismatch for " << Json(text).dump() << '\n';
            ++g_failures;
        }
        const std::vector<TokenId> literal_expected =
            item.contains("literal_ids") ? ids_of(item.at("literal_ids")) : expected;
        if (tokenizer.encode(text, fi::AddedTokens::Literal) != literal_expected) {
            std::cerr << "literal encode mismatch for " << Json(text).dump() << '\n';
            ++g_failures;
        }
        CHECK(tokenizer.decode(expected) == item.at("decoded").get<std::string>());
        CHECK(tokenizer.decode(expected, true) ==
              item.at("decoded_skip_special").get<std::string>());
    }
    for (const Json& item : fixture.at("decode_cases")) {
        CHECK(tokenizer.decode(ids_of(item.at("ids")), item.at("skip_special").get<bool>()) ==
              item.at("text").get<std::string>());
    }
    for (const Json& chunk : fixture.at("unicode_sweep")) {
        const auto begin               = chunk.at("begin").get<std::uint32_t>();
        const auto end                 = chunk.at("end").get<std::uint32_t>();
        const std::vector<TokenId> ids = tokenizer.encode(unicode_sweep_text(begin, end));
        if (ids.size() != chunk.at("count").get<std::size_t>() ||
            fnv64(ids) != chunk.at("fnv64").get<std::string>()) {
            std::cerr << "unicode sweep mismatch in [" << std::hex << begin << ", " << end
                      << std::dec << ")\n";
            ++g_failures;
        }
    }
    const std::string doc              = long_document(corpus);
    const auto started                 = std::chrono::steady_clock::now();
    const std::vector<TokenId> doc_ids = tokenizer.encode(doc);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    CHECK(doc_ids.size() == fixture.at("long_document").at("count").get<std::size_t>());
    CHECK(fnv64(doc_ids) == fixture.at("long_document").at("fnv64").get<std::string>());
    CHECK(tokenizer.decode(doc_ids) == doc);
    std::cout << "long document: " << doc.size() << " bytes, " << doc_ids.size() << " tokens, "
              << seconds * 1e3 << " ms\n";
}

// json.dumps(json.loads(input), ensure_ascii=False), recorded from CPython.
void test_python_json() {
    const std::pair<std::string_view, std::string_view> cases[] = {
        {R"({"a":1,"b":2,"a":3})", R"({"a": 3, "b": 2})"},
        {"NaN", "NaN"},
        {"-Infinity", "-Infinity"},
        {"-0", "0"},
        {R"("\ud83d\ude00")", "\"\xF0\x9F\x98\x80\""},
        {"1E400", "Infinity"},
        {"1e-400", "0.0"},
        {"-1e-400", "-0.0"},
        {"123456789012345678901234567890", "123456789012345678901234567890"},
        {"1.0", "1.0"},
        {"1e22", "1e+22"},
        {"123456789.123456789", "123456789.12345679"},
        {"5e-324", "5e-324"},
        {"0.0001", "0.0001"},
        {"0.00001", "1e-05"},
        {"1e16", "1e+16"},
        {"999999999999999.9", "999999999999999.9"},
        {R"([1,{"z":[],"a":{}}])", R"([1, {"z": [], "a": {}}])"},
        {R"("\u00e9\/\t\u001f\u007f")", "\"\xC3\xA9/\\t\\u001f\x7F\""},
    };
    for (const auto& [input, expected] : cases) {
        if (fi::pyjson::dumps(fi::pyjson::parse(input)) != expected) {
            std::cerr << "python json mismatch for " << input << '\n';
            ++g_failures;
        }
    }
    for (const std::string_view invalid :
         {"", "01", "1.", "[1,]", "{\"a\" 1}", "\"\x01\"", "\"\\ud800\"", "[1] x", "tru"}) {
        bool threw = false;
        try {
            (void)fi::pyjson::parse(invalid);
        } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
}

fi::ChatMessage chat_message(const Json& item) {
    fi::ChatMessage message;
    message.role = item.at("role").get<std::string>();
    if (item.contains("name")) { message.name = item.at("name").get<std::string>(); }
    if (item.contains("reasoning_content")) {
        message.reasoning_content = item.at("reasoning_content").get<std::string>();
    }
    if (item.contains("tool_call_id")) {
        message.tool_call_id = item.at("tool_call_id").get<std::string>();
    }
    const Json content = item.value("content", Json());
    if (content.is_string()) {
        message.form    = fi::ContentForm::String;
        message.content = content.get<std::string>();
    } else if (content.is_array()) {
        message.form = fi::ContentForm::Parts;
        for (const Json& part : content) {
            if (part.is_string()) {
                message.parts.push_back({.kind = fi::ChatPartKind::Text, .text = part});
                continue;
            }
            const std::string type = part.value("type", std::string("text"));
            if (type == "text" || type == "input_text") {
                const Json text = part.value("text", Json());
                message.parts.push_back({.kind = fi::ChatPartKind::Text,
                                         .text = text.is_string() ? text.get<std::string>() : ""});
            } else {
                message.parts.push_back({.kind = fi::ChatPartKind::Image, .text = {}});
            }
        }
    }
    for (const Json& call : item.value("tool_calls", Json::array())) {
        message.tool_calls.push_back(
            {.id             = call.value("id", std::string()),
             .name           = call.at("function").at("name").get<std::string>(),
             .arguments_json = call.at("function").at("arguments_json").get<std::string>()});
    }
    return message;
}

fi::RenderedChat render_case(const fi::ChatTemplate& chat_template, const Json& item) {
    std::vector<fi::ChatMessage> messages;
    for (const Json& message : item.at("messages")) { messages.push_back(chat_message(message)); }
    fi::ChatRenderOptions options;
    options.tool_jsons = item.at("tools").get<std::vector<std::string>>();
    if (item.contains("reasoning_effort")) {
        const Json& effort       = item.at("reasoning_effort");
        options.reasoning_effort = effort.is_string()
                                       ? fi::named_reasoning_effort(effort.get<std::string>())
                                       : effort.get<double>();
    }
    const auto counts = item.at("image_token_counts").get<std::vector<std::uint32_t>>();
    return chat_template.render(messages, options, counts);
}

void test_chat_template(const fi::ChatTemplate& chat_template) {
    const Json fixture = read_fixture("chat_template_cases.json");
    for (const Json& item : fixture.at("cases")) {
        const std::string name = item.at("name").get<std::string>();
        fi::RenderedChat rendered;
        try {
            rendered = render_case(chat_template, item);
        } catch (const std::exception& error) {
            std::cerr << "chat case " << name << " threw: " << error.what() << '\n';
            ++g_failures;
            continue;
        }
        if (rendered.text != item.at("text").get<std::string>()) {
            std::cerr << "chat case " << name << " text differs:\n  got  "
                      << Json(rendered.text).dump() << "\n  want " << item.at("text").dump()
                      << '\n';
            ++g_failures;
        }
        if (rendered.token_ids != ids_of(item.at("ids"))) {
            std::cerr << "chat case " << name << " token ids differ\n";
            ++g_failures;
        }
        // Boundaries are increasing, and each one cuts the text and the tokens consistently.
        std::size_t last_byte = 0;
        for (const fi::ChatBoundary& boundary : rendered.boundaries) {
            CHECK(boundary.byte_offset >= last_byte);
            last_byte = boundary.byte_offset;
        }
        CHECK(!rendered.boundaries.empty() &&
              rendered.boundaries.back().byte_offset == rendered.text.size() &&
              rendered.boundaries.back().token_offset == rendered.token_ids.size());
        const auto counts = item.at("image_token_counts").get<std::vector<std::uint32_t>>();
        CHECK(rendered.images.size() == counts.size());
        for (std::size_t index = 0; index < rendered.images.size(); ++index) {
            const fi::RenderedImage& image = rendered.images[index];
            CHECK(rendered.token_ids[image.marker] == 200005);
            CHECK(image.first_pad == image.marker + 1 && image.pad_tokens == counts[index]);
        }
    }
    for (const Json& item : fixture.at("errors")) {
        const std::string name = item.at("name").get<std::string>();
        std::string message;
        try {
            (void)render_case(chat_template, item);
        } catch (const std::invalid_argument& error) { message = error.what(); }
        if (message != item.at("error").get<std::string>()) {
            std::cerr << "chat error case " << name << ": got '" << message << "'\n";
            ++g_failures;
        }
    }
    std::cout << "chat template: " << fixture.at("cases").size() << " cases, "
              << fixture.at("errors").size() << " error cases\n";
}

} // namespace

int main() {
    test_python_json();
    const char* dir = std::getenv("NINFER_INKLING2_CHECKPOINT");
    if (dir == nullptr) {
        std::cout << "skip: NINFER_INKLING2_CHECKPOINT is not set\n";
        return g_failures == 0 ? 77 : 1;
    }
    const std::filesystem::path root(dir);
    const std::string tokenizer_json  = read_file(root / "tokenizer.json");
    const std::string tokenizer_cfg   = read_file(root / "tokenizer_config.json");
    const std::string generation_json = read_file(root / "generation_config.json");
    const auto started                = std::chrono::steady_clock::now();
    const auto tokenizer              = std::make_shared<const fi::Tokenizer>(
        fi::TokenizerResources{tokenizer_json, tokenizer_cfg, generation_json});
    std::cout << "tokenizer load: "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
              << " s\n";

    test_tokenizer(*tokenizer);
    const fi::ChatTemplate chat_template =
        fi::ChatTemplate::resolve(read_file(root / "chat_template.jinja"), tokenizer);
    test_chat_template(chat_template);

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
