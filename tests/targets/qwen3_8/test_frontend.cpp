#include <ninfer/targets/qwen3_8/decision.h>
#include <ninfer/targets/qwen3_8/frontend.h>
#include <ninfer/targets/qwen3_8/frontend_resources.h>

#include "targets/qwen3_8/impl/frontend/chat_template.h"
#include "targets/qwen3_8/impl/frontend/processor.h"
#include "targets/qwen3_8/impl/frontend/test_access.h"
#include "text/byte_level_bpe.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using Frontend          = ninfer::targets::qwen3_8::Frontend;
using FrontendFactory   = ninfer::targets::qwen3_8::FrontendTestAccess;
using FrontendResources = ninfer::targets::qwen3_8::FrontendResources;
using PublishedOutput   = ninfer::targets::qwen3_8::PublishedOutput;
namespace fi            = ninfer::targets::qwen3_8::frontend_internal;
namespace text          = ninfer::text;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string read_template_fixture(const char* path) {
    std::string source = read_file(path);
    if (!source.empty() && source.back() == '\n') { source.pop_back(); }
    return source;
}

const std::string& thinking_toggle_template_source() {
    static const std::string source = read_template_fixture(
        NINFER_SOURCE_DIR "/tests/fixtures/frontend/thinking_toggle_chat_template.jinja");
    return source;
}

const std::string& reasoning_effort_template_source() {
    static const std::string source = read_template_fixture(
        NINFER_SOURCE_DIR "/tests/fixtures/frontend/reasoning_effort_chat_template.jinja");
    return source;
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    return value;
}

const fi::CompiledChatTemplate& reasoning_effort_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(reasoning_effort_template_source());
    return value;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

FrontendResources resources(const std::string& chat_template = thinking_toggle_template_source()) {
    FrontendResources result;
    result.chat_template_jinja  = chat_template;
    const nlohmann::json tokens =
        nlohmann::json::array({added(1, "helloST"),
                               added(2, "OPtail"),
                               added(3, "thought</thi"),
                               added(4, "nk>\n\nanswer"),
                               added(6, "<eos>", true),
                               added(7, "<0.0 seconds>"),
                               added(30, "user\n"),
                               added(31, "assistant\n"),
                               added(32, "\n"),
                               added(33, "system\n"),
                               added(40, "plan<tool_"),
                               added(41, "call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>"),
                               added(42, "</think>\n\ndone"),
                               added(248045, "<|im_start|>", true),
                               added(248046, "<|im_end|>", true),
                               added(248053, "<|vision_start|>", true),
                               added(248054, "<|vision_end|>", true),
                               added(248056, "<|image_pad|>", true),
                               added(248057, "<|video_pad|>", true),
                               added(248068, "<think>"),
                               added(248069, "</think>")});
    result.tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"x", 0}, {"ä", 10}, {"¸", 11}, {"Ń", 12}}},
          {"merges", nlohmann::json::array()}}},
        {"added_tokens",
         tokens}}.dump();

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{
        {"add_bos_token", false},
        {"add_prefix_space", false},
        {"pad_token", "<|endoftext|>"},
        {"chat_template", result.chat_template_jinja},
        {"added_tokens_decoder",
         std::move(decoder)}}.dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

std::vector<std::uint8_t> gradient_ppm(int width = 64, int height = 64) {
    std::vector<std::uint8_t> ppm;
    const std::string header =
        "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    for (int index = 0; index < width * height; ++index) {
        ppm.push_back(static_cast<std::uint8_t>(index & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

ninfer::PromptInput image_input() {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(std::move(image));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

bool near(float actual, float expected) { return std::abs(actual - expected) < 1.0e-6F; }

constexpr std::array<std::uint8_t, 32> kGradientDigest{
    0x1e, 0x8c, 0xd9, 0x22, 0x40, 0xfa, 0x10, 0x62, 0x7b, 0x60, 0x86, 0x8e, 0xe9, 0x66, 0x41, 0xa2,
    0x4d, 0x21, 0xff, 0xc7, 0xe9, 0xa2, 0x2b, 0x34, 0xc0, 0xec, 0x99, 0x84, 0x6c, 0xa9, 0xa4, 0x8a,
};

std::string channel_text(const PublishedOutput& output, ninfer::OutputChannel channel) {
    std::string result;
    for (const ninfer::OutputDelta& delta : output) {
        if (delta.channel == channel) { result += delta.text; }
    }
    return result;
}

fi::ChatMessage chat_message(std::string role, std::string content) {
    fi::ChatMessage message;
    message.role = std::move(role);
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::RenderedChat render_chat(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return thinking_toggle_template().render(messages, std::move(options));
}

std::string render_chat_text(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return render_chat(std::move(messages), std::move(options)).text;
}

template <class Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

template <class Callable>
bool throws_logic_error(Callable&& callable) {
    try {
        callable();
    } catch (const std::logic_error&) { return true; }
    return false;
}

int test_official_tokenizer_merge() {
    const char* configured_root = std::getenv("NINFER_QWEN3_8_27B_HF_DIR");
    if (configured_root == nullptr || *configured_root == '\0') {
        std::cout << "skip: NINFER_QWEN3_8_27B_HF_DIR is not set\n";
        return 0;
    }
    const std::filesystem::path root(configured_root);
    const std::string tokenizer_json =
        read_file((root / "tokenizer.json").string().c_str());
    const std::string tokenizer_config_json =
        read_file((root / "tokenizer_config.json").string().c_str());
    const std::string generation_config_json =
        read_file((root / "generation_config.json").string().c_str());
    const text::BytePairTokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                             .tokenizer_config_json  = tokenizer_config_json,
                                             .generation_config_json = generation_config_json});

    constexpr std::array<std::pair<const char*, int>, 7> appended = {{
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    }};
    int failures = check(tokenizer.has_exact_token_domain(248077),
                         "official tokenizer merge left a hole in the token domain");
    for (const auto& [text, id] : appended) {
        const std::vector<int> encoded = tokenizer.encode(text);
        failures += check(encoded == std::vector<int>{id} && tokenizer.is_special_token(id) &&
                              tokenizer.decode_token_bytes(id) == text,
                          "official tokenizer_config.json token did not merge exactly");
    }

    // A client breakpoint inside a merged token snaps back to the last exact token prefix.
    fi::ChatMessage glued = chat_message("user", "hel");
    glued.parts.back().cache_breakpoint = true;
    glued.parts.push_back(fi::ChatPart::text_part("lo world"));
    fi::ChatRenderOptions explicit_options;
    explicit_options.prompt_cache_mode  = ninfer::PromptCacheMode::Explicit;
    const fi::RenderedChat glued_chat   = render_chat({glued}, explicit_options);
    const fi::EncodedChat glued_encoded = fi::encode_rendered_chat(tokenizer, glued_chat);
    const std::size_t cut               = glued_chat.boundaries.front().byte_offset;
    const std::vector<int> cut_prefix =
        tokenizer.encode(std::string_view(glued_chat.text).substr(0, cut));
    const std::vector<int> opener_prefix = tokenizer.encode("<|im_start|>user\n");
    failures += check(glued_chat.boundaries.size() == 1 && glued_encoded.boundaries.size() == 1 &&
                          glued_encoded.boundaries.front().depth == opener_prefix.size() &&
                          glued_encoded.boundaries.front().depth < cut_prefix.size() &&
                          std::equal(opener_prefix.begin(), opener_prefix.end(),
                                     glued_encoded.input_ids.begin()),
                      "explicit cut inside a merged token did not snap to the exact prefix");

    FrontendResources conflicting = resources();
    nlohmann::json config         = nlohmann::json::parse(conflicting.tokenizer_config_json);
    config["added_tokens_decoder"]["248045"]["special"] = false;
    conflicting.tokenizer_config_json                   = config.dump();
    failures +=
        check(throws_invalid_argument([&] {
                  text::BytePairTokenizer invalid(
                      {.tokenizer_json         = conflicting.tokenizer_json,
                       .tokenizer_config_json  = conflicting.tokenizer_config_json,
                       .generation_config_json = conflicting.generation_config_json});
              }),
              "conflicting tokenizer/tokenizer_config added-token definitions were accepted");
    return failures;
}

int test_official_chat_template() {
    int failures = 0;
    failures += check(render_chat_text({chat_message("user", "hello")}) ==
                          "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n",
                      "ordinary user prompt differs from the official template");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    failures += check(
        render_chat_text({chat_message("system", "  be concise  "), chat_message("user", "hello")},
                         no_generation) == "<|im_start|>system\nbe concise<|im_end|>\n"
                                           "<|im_start|>user\nhello<|im_end|>\n",
        "leading system prompt differs from the official template");
    failures += check(
        render_chat_text({chat_message("system", "first"), chat_message("system", "second"),
                          chat_message("user", "hello")},
                         no_generation) == "<|im_start|>system\nfirst\n\nsecond<|im_end|>\n"
                                           "<|im_start|>user\nhello<|im_end|>\n",
        "contiguous leading system prompts were not merged in order");
    failures += check(render_chat_text({chat_message("system", ""), chat_message("user", "hello")},
                                        no_generation) ==
                          "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n",
                      "empty leading system prompt differs from the official template");

    fi::ChatMessage tool_assistant = chat_message("assistant", "");
    tool_assistant.tool_calls.push_back(
        {.id = "", .name = "f", .arguments_json = R"({"flag":true,"nested":{"x":[1,2]}})"});
    failures +=
        check(render_chat_text({chat_message("user", "hi"), tool_assistant}, no_generation) ==
                  "<|im_start|>user\nhi<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                  "<tool_call>\n<function=f>\n<parameter=flag>\ntrue\n</parameter>\n"
                  "<parameter=nested>\n{\"x\": [1, 2]}\n</parameter>\n"
                  "</function>\n</tool_call><|im_end|>\n",
              "nested or boolean tool arguments differ from official JSON rendering");

    fi::ChatRenderOptions no_thinking;
    no_thinking.enable_thinking = false;
    failures += check(
        render_chat_text({chat_message("user", "q1"),
                          chat_message("assistant", "<think>\nold thought\n</think>\n\nold answer"),
                          chat_message("user", "q2")},
                         no_thinking) == "<|im_start|>user\nq1<|im_end|>\n"
                                         "<|im_start|>assistant\nold answer<|im_end|>\n"
                                         "<|im_start|>user\nq2<|im_end|>\n"
                                         "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "thinking history differs from the official template");

    fi::ChatMessage lookup = chat_message("assistant", "");
    lookup.tool_calls.push_back(
        {.id = "", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
    failures += check(
        render_chat_text({chat_message("user", "weather?"), lookup, chat_message("tool", "sunny"),
                          chat_message("tool", "20C"), chat_message("user", "thanks")},
                         no_generation) ==
            "<|im_start|>user\nweather?<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n<function=lookup>\n"
            "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n"
            "<tool_response>\n20C\n</tool_response><|im_end|>\n"
            "<|im_start|>user\nthanks<|im_end|>\n",
        "tool-response grouping differs from the official template");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"flag":{"type":"boolean"}}}}})");
    const std::string tools_rendered =
        render_chat_text({chat_message("system", "be exact"), chat_message("user", "hi")}, tools);
    failures += check(
        tools_rendered.find("\n{\"type\": \"function\", \"function\": {\"name\": \"f\", "
                            "\"description\": \"d\", \"parameters\": {\"type\": \"object\", "
                            "\"properties\": {\"flag\": {\"type\": \"boolean\"}}}}}\n</tools>") !=
                std::string::npos &&
            tools_rendered.ends_with(
                "</IMPORTANT>\n\nbe exact<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"),
        "tools system block differs from official tojson rendering");

    failures += check(throws_invalid_argument([&] {
                          (void)render_chat(
                              {chat_message("developer", "policy"), chat_message("user", "hi")},
                              no_generation);
                      }),
                      "direct developer role was accepted by the model frontend");
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message("user", "hi"), chat_message("system", "late")},
                                    no_generation);
              }),
              "late system role was accepted by the model frontend");
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message("system", "only")}, no_generation);
                      }),
                      "message history without a user query was accepted");
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message("user", "hi"), chat_message("unexpected", "bad")},
                                    no_generation);
              }),
              "unexpected chat role was accepted");
    return failures;
}

int test_reasoning_effort_chat_template() {
    constexpr std::string_view low_instructions =
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
        "to the conclusion without unnecessary elaboration.";
    constexpr std::string_view xhigh_instructions =
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
        "and clarity in the final answer.";

    const ninfer::PromptCapabilities toggle_capabilities =
        thinking_toggle_template().capabilities();
    const ninfer::PromptCapabilities effort_capabilities =
        reasoning_effort_template().capabilities();
    int failures = check(toggle_capabilities.enable_thinking &&
                             !toggle_capabilities.reasoning_effort.default_effort &&
                             !toggle_capabilities.reasoning_effort.low &&
                             !toggle_capabilities.reasoning_effort.medium &&
                             !toggle_capabilities.reasoning_effort.xhigh,
                         "thinking-toggle template advertised reasoning effort");
    failures += check(
        effort_capabilities.enable_thinking && effort_capabilities.reasoning_effort.low &&
            effort_capabilities.reasoning_effort.medium &&
            effort_capabilities.reasoning_effort.xhigh &&
            effort_capabilities.reasoning_effort.default_effort == ninfer::ReasoningEffort::XHigh,
        "reasoning-effort template did not advertise its complete capability set");

    const auto render_effort = [](ninfer::ReasoningEffort effort) {
        fi::ChatRenderOptions options;
        options.reasoning_effort = effort;
        return reasoning_effort_template().render({chat_message("user", "hello")}, options).text;
    };
    const std::string tail = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n";
    failures +=
        check(reasoning_effort_template().render({chat_message("user", "hello")}).text ==
                  "<|im_start|>system\n" + std::string(xhigh_instructions) + "<|im_end|>\n" + tail,
              "reasoning-effort template did not apply its xhigh default");
    failures +=
        check(render_effort(ninfer::ReasoningEffort::Low) ==
                  "<|im_start|>system\n" + std::string(low_instructions) + "<|im_end|>\n" + tail,
              "low reasoning effort did not render the official instruction");
    failures += check(render_effort(ninfer::ReasoningEffort::Medium) == tail,
                      "medium reasoning effort injected an instruction");

    fi::ChatRenderOptions disabled;
    disabled.enable_thinking = false;
    failures +=
        check(reasoning_effort_template()
                      .render({chat_message("system", ""), chat_message("user", "hello")}, disabled)
                      .text == "<|im_start|>user\nhello<|im_end|>\n"
                               "<|im_start|>assistant\n<think>\n\n</think>\n\n",
              "disabled thinking did not suppress effort and an empty system turn");
    disabled.reasoning_effort = ninfer::ReasoningEffort::Low;
    failures += check(throws_invalid_argument([&] {
                          (void)reasoning_effort_template().render({chat_message("user", "hello")},
                                                                   disabled);
                      }),
                      "reasoning effort and disabled thinking were accepted together");

    fi::ChatRenderOptions unsupported;
    unsupported.reasoning_effort = ninfer::ReasoningEffort::Low;
    failures += check(throws_invalid_argument([&] {
                          (void)thinking_toggle_template().render({chat_message("user", "hello")},
                                                                  unsupported);
                      }),
                      "thinking-toggle template accepted reasoning effort");

    fi::ChatMessage previous   = chat_message("assistant", "old answer");
    previous.reasoning_content = "old thought";
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    no_generation.reasoning_effort      = ninfer::ReasoningEffort::Medium;
    const std::string preserved =
        reasoning_effort_template()
            .render({chat_message("user", "q1"), previous, chat_message("user", "q2")},
                    no_generation)
            .text;
    failures += check(
        preserved.find("<|im_start|>assistant\n<think>\nold thought\n</think>\n\nold answer") !=
            std::string::npos,
        "reasoning-effort template did not preserve prior thinking by default");
    no_generation.preserve_thinking = false;
    failures +=
        check(reasoning_effort_template()
                      .render({chat_message("user", "q1"), previous, chat_message("user", "q2")},
                              no_generation)
                      .text.find("old thought") == std::string::npos,
              "explicit preserve_thinking=false did not remove prior thinking");

    fi::ChatMessage empty_arguments = chat_message("assistant", "");
    empty_arguments.tool_calls.push_back({.id = "", .name = "f", .arguments_json = ""});
    failures += check(reasoning_effort_template()
                          .render({chat_message("user", "call"), empty_arguments}, no_generation)
                          .text.ends_with("<tool_call>\n<function=f>\n</function>\n"
                                          "</tool_call><|im_end|>\n"),
                      "empty tool arguments did not follow the reasoning-effort template");
    return failures;
}

int test_turn_rewrite_trace() {
    const std::string assistant_header = "<|im_start|>assistant\n";
    fi::ChatMessage first              = chat_message("assistant", "");
    first.reasoning_content            = "first thought";
    first.parts.front().text           = "first answer";
    fi::ChatMessage second             = chat_message("assistant", "");
    second.reasoning_content           = "second thought";
    second.parts.front().text          = "second answer";

    const std::vector<fi::ChatMessage> tool_loop{chat_message("user", "question"), first,
                                                 chat_message("tool", "result one"), second,
                                                 chat_message("tool", "result two")};
    fi::ChatRenderOptions stable;
    stable.prefix_checkpoint_policy = ninfer::PrefixCheckpointPolicy::StableTurn;
    const fi::RenderedChat open     = render_chat(tool_loop, stable);
    const std::size_t first_header  = open.text.find(assistant_header);
    int failures =
        check(first_header != std::string::npos && open.turn_rewrite_byte_offset &&
                  *open.turn_rewrite_byte_offset == first_header + assistant_header.size(),
              "tool loop did not retain its first assistant rewrite boundary");

    fi::ChatRenderOptions preserve;
    preserve.preserve_thinking        = true;
    preserve.prefix_checkpoint_policy = ninfer::PrefixCheckpointPolicy::StableTurn;
    const fi::RenderedChat preserved  = render_chat(tool_loop, preserve);
    failures += check(preserved.turn_rewrite_byte_offset == open.turn_rewrite_byte_offset,
                      "preserve_thinking changed the turn rewrite boundary");

    fi::ChatRenderOptions rolling;
    rolling.prefix_checkpoint_policy = ninfer::PrefixCheckpointPolicy::RollingTool;
    const fi::RenderedChat rolled    = render_chat(tool_loop, rolling);
    const std::size_t rolling_header = rolled.text.rfind(assistant_header);
    failures +=
        check(rolling_header != std::string::npos && rolled.turn_rewrite_byte_offset &&
                  *rolled.turn_rewrite_byte_offset == rolling_header + assistant_header.size() &&
                  *rolled.turn_rewrite_byte_offset > *open.turn_rewrite_byte_offset,
              "rolling tool checkpoint did not advance to the generation opener");
    // Every assistant opener is a lookup boundary; only the one at the rewrite frontier publishes.
    failures += check(
        rolled.boundaries.size() == 3 &&
            std::all_of(rolled.boundaries.begin(), rolled.boundaries.end(),
                        [](const fi::PromptBoundaryByteHint& hint) {
                            return hint.kind == ninfer::targets::qwen3_8::PromptBoundaryKind::TurnOpener;
                        }) &&
            rolled.boundaries[0].byte_offset < rolled.boundaries[1].byte_offset &&
            rolled.boundaries[1].byte_offset < rolled.boundaries[2].byte_offset &&
            !rolled.boundaries[0].publish && !rolled.boundaries[1].publish &&
            rolled.boundaries[2].publish &&
            rolled.boundaries[2].byte_offset == *rolled.turn_rewrite_byte_offset,
        "rolling tool loop did not expose every turn opener with the frontier publishing");
    failures += check(open.boundaries.size() == 1 &&
                          open.boundaries.front().byte_offset == *open.turn_rewrite_byte_offset &&
                          open.boundaries.front().publish,
                      "stable-turn policy retained boundaries past its rewrite frontier");

    const fi::RenderedChat first_roll = render_chat(
        {chat_message("user", "question"), first, chat_message("tool", "result one")}, rolling);
    failures += check(first_roll.turn_rewrite_byte_offset &&
                          *first_roll.turn_rewrite_byte_offset < *rolled.turn_rewrite_byte_offset,
                      "rolling tool checkpoint did not advance with completed tool history");

    std::vector<fi::ChatMessage> next_turn = tool_loop;
    next_turn.push_back(chat_message("user", "next question"));
    const fi::RenderedChat next    = render_chat(next_turn);
    const std::size_t final_header = next.text.rfind(assistant_header);
    failures += check(final_header != std::string::npos && next.turn_rewrite_byte_offset &&
                          *next.turn_rewrite_byte_offset == final_header + assistant_header.size(),
                      "new user turn did not move the rewrite boundary to its generation opener");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat no_assistant =
        render_chat({chat_message("user", "question")}, no_generation);
    failures += check(!no_assistant.turn_rewrite_byte_offset,
                      "boundary-less prompt unexpectedly published a rewrite boundary");

    const fi::RenderedChat wrapped =
        render_chat({chat_message("user", "question"), first,
                     chat_message("user", "<tool_response>compat result</tool_response>"), second},
                    no_generation);
    const std::size_t wrapped_first = wrapped.text.find(assistant_header);
    failures +=
        check(wrapped.turn_rewrite_byte_offset &&
                  *wrapped.turn_rewrite_byte_offset == wrapped_first + assistant_header.size(),
              "bare tool-response wrapper incorrectly advanced the real user turn");
    return failures;
}

int test_official_resource_guards() {
    FrontendResources stale_pad     = resources();
    nlohmann::json tokenizer_config = nlohmann::json::parse(stale_pad.tokenizer_config_json);
    tokenizer_config["pad_token"]   = "<|vision_pad|>";
    stale_pad.tokenizer_config_json = tokenizer_config.dump();
    int failures =
        check(throws_invalid_argument([&] { (void)FrontendFactory::create_component(stale_pad); }),
              "stale Unsloth pad-token policy was accepted");

    FrontendResources mismatched       = resources();
    nlohmann::json mismatched_config   = nlohmann::json::parse(mismatched.tokenizer_config_json);
    mismatched_config["chat_template"] = reasoning_effort_template_source();
    mismatched.tokenizer_config_json   = mismatched_config.dump();
    failures +=
        check(throws_invalid_argument([&] { (void)FrontendFactory::create_component(mismatched); }),
              "different standalone and tokenizer-config chat templates were accepted");

    FrontendResources unknown = resources("{{ messages }}");
    failures +=
        check(throws_invalid_argument([&] { (void)FrontendFactory::create_component(unknown); }),
              "unknown chat template was accepted");

    const Frontend effort_frontend =
        FrontendFactory::create_component(resources(reasoning_effort_template_source()), false);
    const ninfer::PromptCapabilities capabilities = effort_frontend.prompt_capabilities();
    failures +=
        check(capabilities.reasoning_effort.low && capabilities.reasoning_effort.medium &&
                  capabilities.reasoning_effort.xhigh &&
                  capabilities.reasoning_effort.default_effort == ninfer::ReasoningEffort::XHigh,
              "Frontend did not expose capabilities from its loaded chat template");

    return failures;
}

int test_text_and_image_prepare(const Frontend& frontend) {
    ninfer::ChatMessage text_message;
    text_message.role = "user";
    text_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput text_input;
    text_input.messages.push_back(std::move(text_message));
    auto text             = frontend.prepare(std::move(text_input));
    const auto& text_data = FrontendFactory::inspect(text);
    const std::vector<ninfer::TokenId> expected{248045, 30, 0, 248046, 32, 248045, 31, 248068, 32};
    int failures =
        check(text_data.token_ids == expected, "text frontend did not render/tokenize chat");
    failures += check(text_data.identity.turn_rewrite_boundary == 7 &&
                          text_data.starts_in_reasoning && !text_data.has_media(),
                      "text frontend did not preserve prefix/thinking identity");
    failures +=
        check(text_data.position_axis(0).back() == 8 && text_data.position_axis(1).back() == 8 &&
                  text_data.position_axis(2).back() == 8,
              "text frontend did not construct axis-major positions");

    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage image_message;
    image_message.role = "user";
    image_message.parts.push_back(std::move(image));
    ninfer::PromptInput image_input;
    image_input.messages.push_back(std::move(image_message));
    auto prepared             = frontend.prepare(std::move(image_input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    failures += check(prepared_data.has_media() && prepared_data.vision_items.size() == 1,
                      "image frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "image frontend grid/patch/placeholder geometry is incorrect");
        if (!item.token_spans.empty()) {
            const std::size_t span = item.token_spans.front().begin;
            failures += check(
                prepared_data.position_axis(0)[span] == prepared_data.position_axis(1)[span] &&
                    prepared_data.position_axis(1)[span] == prepared_data.position_axis(2)[span] &&
                    prepared_data.position_axis(1)[span + 2] ==
                        prepared_data.position_axis(1)[span] + 1 &&
                    prepared_data.position_axis(2)[span + 1] ==
                        prepared_data.position_axis(2)[span] + 1,
                "image frontend MRoPE positions are incorrect");
        }
    }
    failures += check(
        prepared_data.patches.size() == 16 * 1536 && prepared_data.prepare.raw_patches == 16 &&
            prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable &&
            prepared_data.identity.turn_rewrite_boundary &&
            *prepared_data.identity.turn_rewrite_boundary < prepared_data.token_ids.size(),
        "image frontend did not own the expected patch payload and identity");
    if (prepared_data.patches.size() == 16 * 1536) {
        failures += check(near(prepared_data.patches[0], -1.0F) &&
                              near(prepared_data.patches[1], 1.0F / 127.5F - 1.0F) &&
                              near(prepared_data.patches[256], -1.0F) &&
                              near(prepared_data.patches[1536], 16.0F / 127.5F - 1.0F),
                          "image frontend patch normalization/order is incorrect");
    }
    return failures;
}

int test_stable_prefix_identity(const Frontend& frontend) {
    using ninfer::targets::qwen3_8::PromptBoundary;
    using ninfer::targets::qwen3_8::PromptBoundaryKind;
    const auto make_input = [](std::string user, std::vector<std::string> tools = {}) {
        ninfer::PromptInput input;
        ninfer::ChatMessage system;
        system.role = "system";
        system.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                .text = "x",
                                .media = {}});
        input.messages.push_back(std::move(system));
        ninfer::ChatMessage message;
        message.role = "user";
        message.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                                    .text = std::move(user),
                                                    .media = {}});
        input.messages.push_back(std::move(message));
        input.options.tool_jsons = std::move(tools);
        return input;
    };
    const auto system_tools_boundary = [](const auto& data) -> std::optional<PromptBoundary> {
        for (const PromptBoundary& boundary : data.identity.boundaries) {
            if (boundary.kind == PromptBoundaryKind::SystemTools) { return boundary; }
        }
        return std::nullopt;
    };

    const auto first = frontend.prepare(make_input("x"));
    const auto second = frontend.prepare(make_input("xx"));
    const auto& first_data = FrontendFactory::inspect(first);
    const auto& second_data = FrontendFactory::inspect(second);
    const auto first_stable  = system_tools_boundary(first_data);
    const auto second_stable = system_tools_boundary(second_data);
    int failures = check(first_stable && second_stable && first_stable->publish &&
                             first_stable->depth == second_stable->depth,
                         "same system block did not produce a stable prefix boundary");
    if (first_stable) {
        const std::size_t boundary = first_stable->depth;
        failures += check(boundary < first_data.token_ids.size() &&
                              boundary < second_data.token_ids.size() &&
                              std::equal(first_data.token_ids.begin(),
                                         first_data.token_ids.begin() + boundary,
                                         second_data.token_ids.begin()),
                          "varying user messages changed stable prefix tokens");
        failures += check(first_data.identity.boundaries.front().depth == boundary &&
                              first_data.identity.boundaries.size() == 2 &&
                              first_data.identity.boundaries.back().kind ==
                                  PromptBoundaryKind::TurnOpener &&
                              first_data.identity.boundaries.back().publish &&
                              first_data.identity.boundaries.back().depth ==
                                  first_data.identity.turn_rewrite_boundary &&
                              std::is_sorted(first_data.identity.boundaries.begin(),
                                             first_data.identity.boundaries.end(),
                                             [](const auto& lhs, const auto& rhs) {
                                                 return lhs.depth < rhs.depth;
                                             }),
                          "prompt boundaries omitted the stable prefix or the generation opener");
    }

    ninfer::PromptInput bare;
    ninfer::ChatMessage bare_user;
    bare_user.role = "user";
    bare_user.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                                   .text = "x",
                                                  .media = {}});
    bare.messages.push_back(std::move(bare_user));
    const auto no_stable = frontend.prepare(std::move(bare));
    failures += check(!system_tools_boundary(FrontendFactory::inspect(no_stable)),
                      "prompt without a leading block published a stable prefix");

    const std::vector<std::string> tool_a = {
        R"({"type":"function","function":{"name":"alpha","parameters":{"type":"object"}}})"};
    const std::vector<std::string> tool_b = {
        R"({"type":"function","function":{"name":"beta","parameters":{"type":"object"}}})"};
    fi::ChatRenderOptions tool_a_options;
    tool_a_options.tool_jsons = tool_a;
    fi::ChatRenderOptions tool_b_options;
    tool_b_options.tool_jsons = tool_b;
    const fi::RenderedChat with_tool_a = render_chat(
        {chat_message("system", "x"), chat_message("user", "x")}, tool_a_options);
    const fi::RenderedChat with_tool_b = render_chat(
        {chat_message("system", "x"), chat_message("user", "x")}, tool_b_options);
    const auto stable_bytes = [](const fi::RenderedChat& chat) -> std::optional<std::size_t> {
        if (chat.boundaries.empty() ||
            chat.boundaries.front().kind != PromptBoundaryKind::SystemTools) {
            return std::nullopt;
        }
        return chat.boundaries.front().byte_offset;
    };
    failures += check(stable_bytes(with_tool_a) && stable_bytes(with_tool_b) &&
                          with_tool_a.text.substr(0, *stable_bytes(with_tool_a)) !=
                              with_tool_b.text.substr(0, *stable_bytes(with_tool_b)),
                      "tool definition change did not change stable prefix tokens");

    const fi::RenderedChat rendered = render_chat(
        {chat_message("system", "x"), chat_message("user", "x")});
    const text::BytePairTokenizer tokenizer(
        {.tokenizer_json         = resources().tokenizer_json,
         .tokenizer_config_json  = resources().tokenizer_config_json,
         .generation_config_json = resources().generation_config_json});
    const fi::EncodedChat encoded = fi::encode_rendered_chat(tokenizer, rendered);
    failures += check(stable_bytes(rendered).has_value() &&
                          encoded.boundaries.size() == rendered.boundaries.size() &&
                          std::equal(encoded.boundaries.begin(), encoded.boundaries.end(),
                                     rendered.boundaries.begin(),
                                     [&](const PromptBoundary& token_hint,
                                         const fi::PromptBoundaryByteHint& byte_hint) {
                                         const std::vector<int> prefix = tokenizer.encode(
                                             std::string_view(rendered.text)
                                                 .substr(0, byte_hint.byte_offset));
                                         return token_hint.kind == byte_hint.kind &&
                                                token_hint.publish == byte_hint.publish &&
                                                token_hint.depth == prefix.size() &&
                                                std::equal(prefix.begin(), prefix.end(),
                                                           encoded.input_ids.begin());
                                     }),
                      "template byte boundaries were not independently exact-prefix validated");

    fi::RenderedChat unstable = rendered;
    unstable.boundaries.front().byte_offset = 1;
    failures += check(throws_logic_error(
                          [&] { (void)fi::encode_rendered_chat(tokenizer, unstable); }),
                      "tokenizer-unstable template byte boundary was accepted");

    fi::RenderedChat media_boundary;
    media_boundary.text = "<|image_pad|>suffix";
    media_boundary.turn_rewrite_byte_offset = std::string_view("<|image_pad|>").size();
    media_boundary.boundaries.push_back(
        {PromptBoundaryKind::TurnOpener, *media_boundary.turn_rewrite_byte_offset, true});
    const std::size_t old_boundary = *media_boundary.turn_rewrite_byte_offset;
    fi::adjust_rendered_boundaries_for_replacement(media_boundary, 0, old_boundary,
                                                   old_boundary * 2);
    failures += check(media_boundary.turn_rewrite_byte_offset == old_boundary * 2 &&
                          media_boundary.boundaries.front().byte_offset == old_boundary * 2,
                      "media expansion did not adjust every boundary");
    media_boundary.boundaries.front().byte_offset = 1;
    failures += check(throws_logic_error([&] {
                          fi::adjust_rendered_boundaries_for_replacement(media_boundary, 0,
                                                                         old_boundary,
                                                                         old_boundary * 2);
                      }),
                      "boundary intersecting a media placeholder was accepted");

    fi::ChatRenderOptions low_options;
    low_options.reasoning_effort = ninfer::ReasoningEffort::Low;
    fi::ChatRenderOptions xhigh_options;
    xhigh_options.reasoning_effort = ninfer::ReasoningEffort::XHigh;
    const fi::RenderedChat low = reasoning_effort_template().render(
        {chat_message("user", "hello")}, low_options);
    const fi::RenderedChat xhigh = reasoning_effort_template().render(
        {chat_message("user", "hello")}, xhigh_options);
    failures += check(stable_bytes(low) && stable_bytes(xhigh) &&
                          low.text.substr(0, *stable_bytes(low)) !=
                              xhigh.text.substr(0, *stable_bytes(xhigh)),
                      "reasoning instruction change did not change stable block identity");
    return failures;
}

int test_explicit_breakpoints() {
    using ninfer::targets::qwen3_8::PromptBoundary;
    using ninfer::targets::qwen3_8::PromptBoundaryKind;
    const auto marked = [](fi::ChatMessage message, std::size_t part) {
        message.parts.at(part).cache_breakpoint = true;
        return message;
    };
    // Built from the fixture vocabulary so the rendering also encodes.
    fi::ChatMessage split = chat_message("user", "x");
    split.parts.push_back(fi::ChatPart::text_part("OPtail"));
    const std::vector<fi::ChatMessage> conversation{
        chat_message("system", "x"), marked(split, 0), chat_message("assistant", "helloST"),
        marked(chat_message("user", "OPtail"), 0)};

    const fi::RenderedChat implicit = render_chat(conversation);
    const std::string first_user    = "user\nxOPtail";
    const std::size_t x_end = implicit.text.find(first_user) + std::string_view("user\nx").size();
    // A breakpoint on the final message sits at the generation opener, merging with the
    // implicit turn-opener boundary there.
    const std::size_t next_end = *implicit.turn_rewrite_byte_offset;
    const auto kinds = [](const fi::RenderedChat& chat) {
        std::vector<PromptBoundaryKind> out;
        for (const auto& hint : chat.boundaries) { out.push_back(hint.kind); }
        return out;
    };
    int failures = check(
        kinds(implicit) == std::vector<PromptBoundaryKind>{
                               PromptBoundaryKind::SystemTools, PromptBoundaryKind::Explicit,
                               PromptBoundaryKind::TurnOpener, PromptBoundaryKind::Explicit} &&
            implicit.boundaries[1].byte_offset == x_end && implicit.boundaries[1].publish &&
            implicit.boundaries[3].byte_offset == next_end && implicit.boundaries[3].publish &&
            !implicit.boundaries[2].publish &&
            implicit.text.compare(next_end - std::string_view("<|im_start|>assistant\n").size(),
                                  std::string_view("<|im_start|>assistant\n").size(),
                                  "<|im_start|>assistant\n") == 0,
        "implicit mode did not interleave client breakpoints with template boundaries");
    // Without a generation prompt the final message's breakpoint sits after its close.
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat closed       = render_chat(conversation, no_generation);
    failures += check(!closed.boundaries.empty() &&
                          closed.boundaries.back().kind == PromptBoundaryKind::Explicit &&
                          closed.boundaries.back().byte_offset == closed.text.size() &&
                          closed.text.ends_with("OPtail<|im_end|>\n"),
                      "final-message breakpoint without a generation prompt left the close");

    fi::ChatRenderOptions explicit_options;
    explicit_options.prompt_cache_mode = ninfer::PromptCacheMode::Explicit;
    const fi::RenderedChat explicit_only = render_chat(conversation, explicit_options);
    failures += check(kinds(explicit_only) == std::vector<PromptBoundaryKind>{
                                                  PromptBoundaryKind::Explicit,
                                                  PromptBoundaryKind::Explicit} &&
                          explicit_only.boundaries[0].byte_offset == x_end &&
                          explicit_only.boundaries[1].byte_offset == next_end &&
                          explicit_only.text == implicit.text,
                      "explicit mode emitted template boundaries or changed the rendering");

    // A breakpoint on a system message reaches the system/tools prefix in explicit mode.
    const fi::RenderedChat system_marked = render_chat(
        {marked(chat_message("system", "x"), 0), chat_message("user", "x")}, explicit_options);
    failures += check(system_marked.boundaries.size() == 1 &&
                          system_marked.boundaries.front().kind == PromptBoundaryKind::Explicit &&
                          system_marked.boundaries.front().byte_offset ==
                              implicit.boundaries.front().byte_offset,
                      "system breakpoint did not land on the system/tools boundary");

    // A breakpoint past the rewrite frontier would leave the lane nothing to rewind to.
    fi::ChatRenderOptions stable;
    stable.prefix_checkpoint_policy = ninfer::PrefixCheckpointPolicy::StableTurn;
    fi::ChatMessage call            = chat_message("assistant", "");
    call.tool_calls.push_back({.id = "c", .name = "f", .arguments_json = "{}"});
    const fi::RenderedChat clipped = render_chat(
        {chat_message("user", "q"), call, marked(chat_message("tool", "result"), 0)}, stable);
    failures += check(std::none_of(clipped.boundaries.begin(), clipped.boundaries.end(),
                                   [&](const fi::PromptBoundaryByteHint& hint) {
                                       return hint.byte_offset > *clipped.turn_rewrite_byte_offset;
                                   }) &&
                          std::none_of(clipped.boundaries.begin(), clipped.boundaries.end(),
                                       [](const fi::PromptBoundaryByteHint& hint) {
                                           return hint.kind == PromptBoundaryKind::Explicit;
                                       }),
                      "breakpoint past the stable-turn rewrite frontier was retained");
    fi::ChatRenderOptions rolling;
    rolling.prefix_checkpoint_policy = ninfer::PrefixCheckpointPolicy::RollingTool;
    const fi::RenderedChat rolled = render_chat(
        {chat_message("user", "q"), call, marked(chat_message("tool", "result"), 0)}, rolling);
    failures += check(!rolled.boundaries.empty() &&
                          rolled.boundaries.back().kind == PromptBoundaryKind::Explicit &&
                          rolled.boundaries.back().publish &&
                          rolled.boundaries.back().byte_offset ==
                              *rolled.turn_rewrite_byte_offset &&
                          std::count_if(rolled.boundaries.begin(), rolled.boundaries.end(),
                                        [](const fi::PromptBoundaryByteHint& hint) {
                                            return hint.kind == PromptBoundaryKind::Explicit;
                                        }) == 1,
                      "final tool result breakpoint did not merge into the rolling frontier");

    const text::BytePairTokenizer tokenizer(
        {.tokenizer_json         = resources().tokenizer_json,
         .tokenizer_config_json  = resources().tokenizer_config_json,
         .generation_config_json = resources().generation_config_json});
    const fi::EncodedChat encoded = fi::encode_rendered_chat(tokenizer, explicit_only);
    const std::vector<int> x_prefix =
        tokenizer.encode(std::string_view(explicit_only.text).substr(0, x_end));
    const std::vector<int> next_prefix =
        tokenizer.encode(std::string_view(explicit_only.text).substr(0, next_end));
    failures += check(encoded.boundaries.size() == 2 &&
                          encoded.boundaries[0].kind == PromptBoundaryKind::Explicit &&
                          encoded.boundaries[0].publish &&
                          encoded.boundaries[0].depth == x_prefix.size() &&
                          encoded.boundaries[1].depth == next_prefix.size() &&
                          std::equal(next_prefix.begin(), next_prefix.end(),
                                     encoded.input_ids.begin()),
                      "token-aligned explicit cuts did not encode as exact prefixes");

    // A cut inside a token has no exact prefix at all with this vocabulary: the boundary is
    // dropped rather than reported at a depth the tokens do not support.
    fi::ChatMessage glued = chat_message("user", "hello");
    glued.parts.push_back(fi::ChatPart::text_part("ST"));
    const fi::RenderedChat glued_chat = render_chat({marked(glued, 0)}, explicit_options);
    const fi::EncodedChat glued_encoded = fi::encode_rendered_chat(tokenizer, glued_chat);
    failures += check(glued_chat.boundaries.size() == 1 && glued_encoded.boundaries.empty() &&
                          glued_encoded.input_ids.size() > 2,
                      "unencodable explicit cut was not dropped");
    return failures;
}

int test_video_prepare(const Frontend& frontend) {
    ninfer::MessagePart video;
    video.kind              = ninfer::MessagePartKind::Media;
    video.media.kind        = ninfer::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(std::move(video));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));

    auto prepared             = frontend.prepare(std::move(input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    int failures = check(prepared_data.vision_items.size() == 1 && prepared_data.has_media(),
                         "video frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.modality == ninfer::targets::qwen3_8::PromptModality::Video &&
                      item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.timestamps.size() == 1 && item.timestamps.front() == 0.0 &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "video frontend temporal/grid/placeholder metadata is incorrect");
    }
    failures +=
        check(prepared_data.patches.size() == 16 * 1536 &&
                  near(prepared_data.patches[0], prepared_data.patches[256]) &&
                  prepared_data.prepare.raw_patches == 16 &&
                  prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable,
              "video frontend did not duplicate the odd temporal frame correctly");
    return failures;
}

int test_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision =
        session.preview(std::array<ninfer::TokenId, 1>{1}, 2, ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "cross-round stop ended before the stop string was complete");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "cross-round stop did not retain the ambiguous suffix");

    const auto second_decision =
        session.preview(std::array<ninfer::TokenId, 1>{2}, 1, ninfer::FinishReason::OutputLimit);
    failures += check(second_decision.accepted_tokens == 1 &&
                          second_decision.finish_reason == ninfer::FinishReason::StopString,
                      "cross-round stop did not select the exact terminal token prefix");
    const auto second = session.commit_preview();
    failures += check(second.empty(), "stop marker or same-token suffix leaked to output");
    return failures;
}

int test_same_token_stop_priority(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings = {
        ninfer::StopString{.text = "tail", .include_in_output = true},
        ninfer::StopString{.text = "OPtail"},
        ninfer::StopString{.text = "OP", .include_in_output = true},
    };
    auto session = frontend.make_output_session(prompt, stop);
    const auto decision =
        session.preview(std::array<ninfer::TokenId, 1>{2}, 2, ninfer::FinishReason::OutputLimit);
    int failures      = check(decision.accepted_tokens == 1 &&
                                  decision.finish_reason == ninfer::FinishReason::StopString,
                              "same-token stop strings did not select a terminal prefix");
    const auto output = session.commit_preview();
    failures += check(output.empty(),
                      "same-token stops did not prefer the earliest byte and declaration order");
    return failures;
}

int test_terminal_flush(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision =
        session.preview(std::array<ninfer::TokenId, 1>{1}, 2, ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "terminal flush setup unexpectedly finished");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "terminal flush setup did not retain the possible stop suffix");

    const auto terminal = session.preview_terminal(ninfer::FinishReason::Cancelled);
    failures += check(terminal.accepted_tokens == 0 &&
                          terminal.finish_reason == ninfer::FinishReason::Cancelled,
                      "between-round terminal preview returned the wrong decision");
    const auto flushed = session.commit_preview();
    failures += check(channel_text(flushed, ninfer::OutputChannel::Content) == "ST",
                      "between-round terminal preview lost the pending stop suffix");
    return failures;
}

int test_reasoning_split(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = true;
    auto prompt                         = frontend.prepare(std::move(input));
    auto session                        = frontend.make_output_session(prompt, {});
    const std::array<ninfer::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview(tokens, 2, ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 2 &&
                                    decision.finish_reason == ninfer::FinishReason::OutputLimit,
                                "reasoning output did not finish at the requested token limit");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "thought",
                      "reasoning channel did not remove the close marker");
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "answer",
                      "content channel did not strip the post-thinking separator");
    failures += check(session.reasoning_tokens() == 2,
                      "reasoning token usage did not count accepted reasoning tokens exactly");
    return failures;
}

// A tripped repetition guard licenses the round against its own extent with RepetitionCycle, the
// executor route that first retired a live engine when the decoder rejected that reason.
int test_repetition_cycle_limit(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = true;
    auto prompt                         = frontend.prepare(std::move(input));
    auto session                        = frontend.make_output_session(prompt, {});
    const std::array<ninfer::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview(tokens, 2, ninfer::FinishReason::RepetitionCycle);
    int failures        = check(decision.accepted_tokens == 2 && decision.finished() &&
                                    decision.finish_reason == ninfer::FinishReason::RepetitionCycle,
                                "repetition-cycle round did not terminalize at its own extent");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "thought" &&
                          channel_text(output, ninfer::OutputChannel::Content) == "answer",
                      "repetition-cycle terminal did not flush the decoder channels");
    return failures;
}

ninfer::PromptInput thinking_prompt_input() {
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.add_generation_prompt = true;
    input.options.enable_thinking       = true;
    return input;
}

constexpr std::string_view kToolRegion =
    "<tool_call>\n{\"name\":\"go\",\"arguments\":{}}\n</tool_call>";

// A reasoning delta is on the wire as soon as it is appended, so the tool
// region has to be withheld until the end of the generation decides what it
// was. Publishing it as reasoning would make the call unrecoverable.
int test_unclosed_thinking_tool_call_becomes_content(const Frontend& frontend) {
    auto prompt  = frontend.prepare(thinking_prompt_input());
    auto session = frontend.make_output_session(prompt, {});

    const auto opened =
        session.preview(std::array<ninfer::TokenId, 1>{40}, 2, ninfer::FinishReason::OutputLimit);
    int failures    = check(opened.accepted_tokens == 1 && !opened.finished(),
                            "opening the tool region ended generation early");
    const auto held = session.commit_preview();
    failures += check(channel_text(held, ninfer::OutputChannel::Reasoning) == "plan",
                      "reasoning before the tool marker was not published");
    failures += check(channel_text(held, ninfer::OutputChannel::Content).empty(),
                      "a partial tool marker was published before its outcome was known");

    const auto closed =
        session.preview(std::array<ninfer::TokenId, 1>{41}, 1, ninfer::FinishReason::OutputLimit);
    failures += check(closed.accepted_tokens == 1 && closed.finished(),
                      "the tool region did not finish at the token limit");
    const auto output = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning).empty(),
                      "the withheld tool region leaked onto the reasoning channel");
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == kToolRegion,
                      "an unclosed thought did not hand its tool call to the content channel");
    return failures;
}

// The mirror case, and the reason the region is held rather than promoted on
// sight: a model that merely writes about a call and then closes its thought
// must keep every byte of it as reasoning.
int test_closed_thinking_keeps_tool_call_as_reasoning(const Frontend& frontend) {
    auto prompt  = frontend.prepare(thinking_prompt_input());
    auto session = frontend.make_output_session(prompt, {});

    const std::array<ninfer::TokenId, 3> tokens{40, 41, 42};
    const auto decision = session.preview(tokens, 3, ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 3 && decision.finished(),
                                "closed thinking did not finish at the token limit");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) ==
                          std::string("plan") + std::string(kToolRegion),
                      "a closed thought did not keep its tool region as reasoning");
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "done",
                      "content after a closed thought was lost");
    return failures;
}

int test_utf8_and_hidden_eos(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    for (const ninfer::TokenId token : {10, 11}) {
        const auto decision = session.preview(std::array<ninfer::TokenId, 1>{token}, remaining,
                                              ninfer::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                          "partial UTF-8 token unexpectedly ended generation");
        const auto output = session.commit_preview();
        remaining -= decision.accepted_tokens;
        failures += check(output.empty(), "partial UTF-8 codepoint was published");
    }
    const auto complete_decision = session.preview(std::array<ninfer::TokenId, 1>{12}, remaining,
                                                   ninfer::FinishReason::OutputLimit);
    failures += check(complete_decision.accepted_tokens == 1 && !complete_decision.finished(),
                      "complete UTF-8 token unexpectedly ended generation");
    const auto complete = session.commit_preview();
    failures += check(channel_text(complete, ninfer::OutputChannel::Content) == "中",
                      "UTF-8 codepoint was not published when complete");

    auto eos_prompt         = frontend.prepare_tokens({0});
    auto eos_session        = frontend.make_output_session(eos_prompt, {});
    const auto eos_decision = eos_session.preview(std::array<ninfer::TokenId, 1>{6}, 2,
                                                  ninfer::FinishReason::OutputLimit);
    failures += check(eos_decision.accepted_tokens == 1 &&
                          eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "default EOS token did not end generation");
    const auto eos = eos_session.commit_preview();
    failures += check(eos.empty(), "default EOS token was published");

    auto raw_prompt  = frontend.prepare_tokens({0});
    auto raw_session = frontend.make_output_session(
        raw_prompt, {}, ninfer::OutputOptions{.raw = true, .preserve_special_tokens = false});
    const auto raw_eos_decision = raw_session.preview(std::array<ninfer::TokenId, 1>{6}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    failures += check(raw_eos_decision.accepted_tokens == 1 &&
                          raw_eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "raw EOS token did not end generation");
    const auto raw_eos = raw_session.commit_preview();
    failures += check(channel_text(raw_eos, ninfer::OutputChannel::Content) == "<eos>",
                      "raw output did not preserve the terminal special token");
    return failures;
}

ninfer::ops::LogprobRecord scored(float lp, std::initializer_list<std::pair<int, float>> top = {}) {
    ninfer::ops::LogprobRecord record{};
    record.lp  = lp;
    record.lse = 0.0F;
    std::fill(std::begin(record.top_id), std::end(record.top_id), -1);
    std::fill(std::begin(record.top_lp), std::end(record.top_lp),
              -std::numeric_limits<float>::infinity());
    int rank = 0;
    for (const auto& [id, value] : top) {
        record.top_id[rank] = id;
        record.top_lp[rank] = value;
        ++rank;
    }
    return record;
}

std::vector<ninfer::TokenLogprob> channel_logprobs(const PublishedOutput& output,
                                                   ninfer::OutputChannel channel) {
    std::vector<ninfer::TokenLogprob> result;
    for (const ninfer::OutputDelta& delta : output) {
        if (delta.channel != channel) { continue; }
        result.insert(result.end(), delta.logprobs.begin(), delta.logprobs.end());
    }
    return result;
}

bool entry_is(const ninfer::TokenLogprob& entry, ninfer::TokenId id, ninfer::OutputChannel channel,
              std::uint64_t begin, std::uint64_t end) {
    return entry.id == id && entry.channel == channel && entry.text_begin == begin &&
           entry.text_end == end;
}

// A stop string that completes in a later round cuts the earlier token's entry to the text that
// was published, and that entry rides an empty-text delta because its text left in round one.
int test_logprobs_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const std::array<ninfer::ops::LogprobRecord, 1> first_record{
        scored(-0.5F, {{1, -0.5F}, {2, -1.25F}})};
    const auto first_decision = session.preview(std::array<ninfer::TokenId, 1>{1}, first_record, 2,
                                                ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "logprob cross-round stop ended early");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello" &&
                          channel_logprobs(first, ninfer::OutputChannel::Content).empty(),
                      "an entry was released before its held text was published");

    const std::array<ninfer::ops::LogprobRecord, 1> second_record{scored(-2.0F)};
    const auto second_decision = session.preview(std::array<ninfer::TokenId, 1>{2}, second_record,
                                                 1, ninfer::FinishReason::OutputLimit);
    failures += check(second_decision.finish_reason == ninfer::FinishReason::StopString,
                      "logprob cross-round stop did not match");
    const auto second  = session.commit_preview();
    const auto entries = channel_logprobs(second, ninfer::OutputChannel::Content);
    failures += check(channel_text(second, ninfer::OutputChannel::Content).empty() &&
                          entries.size() == 1 &&
                          entry_is(entries.front(), 1, ninfer::OutputChannel::Content, 0, 5),
                      "the straddling entry was not cut at the stop string");
    if (entries.size() == 1) {
        const ninfer::TokenLogprob& entry = entries.front();
        failures += check(entry.logprob == -0.5F && entry.bytes == "helloST" &&
                              entry.top.size() == 2 && entry.top[0].id == 1 &&
                              entry.top[0].bytes == "helloST" && entry.top[1].id == 2 &&
                              entry.top[1].logprob == -1.25F && entry.top[1].bytes == "OPtail",
                          "entry score, bytes or alternatives are wrong");
    }
    return failures;
}

// The </think> marker and the whitespace after it publish nothing; the tokens that carry them keep
// the text they did publish, each on its own channel.
int test_logprobs_reasoning_split(const Frontend& frontend) {
    auto prompt  = frontend.prepare(thinking_prompt_input());
    auto session = frontend.make_output_session(prompt, {});
    const std::array<ninfer::TokenId, 2> tokens{3, 4};
    const std::array<ninfer::ops::LogprobRecord, 2> records{scored(-0.1F), scored(-0.2F)};
    (void)session.preview(tokens, records, 2, ninfer::FinishReason::OutputLimit);
    const auto output    = session.commit_preview();
    const auto reasoning = channel_logprobs(output, ninfer::OutputChannel::Reasoning);
    const auto content   = channel_logprobs(output, ninfer::OutputChannel::Content);
    return check(reasoning.size() == 1 && content.size() == 1 &&
                     entry_is(reasoning.front(), 3, ninfer::OutputChannel::Reasoning, 0, 7) &&
                     entry_is(content.front(), 4, ninfer::OutputChannel::Content, 0, 6),
                 "reasoning/content entries do not cover the published text");
}

// Byte tokens of one code point are released together, with the code point as their shared range.
int test_logprobs_split_utf8(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    PublishedOutput last;
    for (const ninfer::TokenId token : {10, 11, 12}) {
        const std::array<ninfer::ops::LogprobRecord, 1> record{scored(-1.0F)};
        const auto decision = session.preview(std::array<ninfer::TokenId, 1>{token}, record,
                                              remaining, ninfer::FinishReason::OutputLimit);
        remaining -= decision.accepted_tokens;
        last = session.commit_preview();
        if (token != 12) {
            failures += check(last.empty(), "a partial code point released an entry");
        }
    }
    const auto entries = channel_logprobs(last, ninfer::OutputChannel::Content);
    failures += check(entries.size() == 3, "split code point did not release three entries");
    if (entries.size() == 3) {
        const std::string expected = "中";
        for (std::size_t index = 0; index < 3; ++index) {
            failures += check(entry_is(entries[index], static_cast<ninfer::TokenId>(10 + index),
                                       ninfer::OutputChannel::Content, 0, 3) &&
                                  entries[index].bytes == expected.substr(index, 1),
                              "split code point entries have the wrong range or raw bytes");
        }
    }

    auto eos_prompt  = frontend.prepare_tokens({0});
    auto eos_session = frontend.make_output_session(eos_prompt, {});
    const std::array<ninfer::ops::LogprobRecord, 1> eos_record{scored(-0.01F)};
    (void)eos_session.preview(std::array<ninfer::TokenId, 1>{6}, eos_record, 2,
                              ninfer::FinishReason::OutputLimit);
    failures += check(eos_session.commit_preview().empty(), "an unpublished stop token has an entry");
    return failures;
}

// A tool region withheld in reasoning moves to content at the end of an unclosed thought. The token
// that opened it keeps the reasoning it published, and its entry is ordered before the content's.
int test_logprobs_withheld_tool_region(const Frontend& frontend) {
    auto prompt  = frontend.prepare(thinking_prompt_input());
    auto session = frontend.make_output_session(prompt, {});
    const std::array<ninfer::ops::LogprobRecord, 1> open_record{scored(-0.3F)};
    (void)session.preview(std::array<ninfer::TokenId, 1>{40}, open_record, 2,
                          ninfer::FinishReason::OutputLimit);
    const auto held = session.commit_preview();
    int failures    = check(channel_text(held, ninfer::OutputChannel::Reasoning) == "plan" &&
                                channel_logprobs(held, ninfer::OutputChannel::Reasoning).empty(),
                            "the token holding a tool marker was released early");

    const std::array<ninfer::ops::LogprobRecord, 1> close_record{scored(-0.4F)};
    (void)session.preview(std::array<ninfer::TokenId, 1>{41}, close_record, 1,
                          ninfer::FinishReason::OutputLimit);
    const auto output = session.commit_preview();
    failures += check(output.size() == 2 &&
                          output.begin()->channel == ninfer::OutputChannel::Reasoning &&
                          output.begin()->text.empty(),
                      "the reasoning entry did not precede the content delta");
    const auto reasoning = channel_logprobs(output, ninfer::OutputChannel::Reasoning);
    const auto content   = channel_logprobs(output, ninfer::OutputChannel::Content);
    failures += check(reasoning.size() == 1 && content.size() == 1 &&
                          entry_is(reasoning.front(), 40, ninfer::OutputChannel::Reasoning, 0, 4) &&
                          entry_is(content.front(), 41, ninfer::OutputChannel::Content, 6,
                                   kToolRegion.size()),
                      "withheld tool-region entries have the wrong channel or range");
    return failures;
}

// GPT-2's byte-level alphabet, which the checkpoint tokenizer uses: printable Latin-1 bytes stand
// for themselves, and every other byte for the next code point from U+0100 on.
std::string byte_level_symbol(unsigned char byte) {
    std::uint32_t codepoint = 0;
    std::uint32_t shifted   = 0x100;
    for (std::uint32_t value = 0; value <= byte; ++value) {
        const bool printable =
            (value >= 0x21 && value <= 0x7e) || (value >= 0xa1 && value <= 0xac) || value >= 0xae;
        codepoint = printable ? value : shifted++;
    }
    if (codepoint < 0x80) { return std::string(1, static_cast<char>(codepoint)); }
    return {static_cast<char>(0xc0 | (codepoint >> 6)),
            static_cast<char>(0x80 | (codepoint & 0x3f))};
}

struct GeneratedBytesCase {
    const char* name;
    std::vector<unsigned char> bytes;
    std::string expected;
};

constexpr ninfer::TokenId kByteToken = 1000; // + the byte
constexpr ninfer::TokenId kCaseToken = 2000; // + the case index: all of its bytes in one token

std::string replacements(std::size_t count) {
    std::string text;
    for (std::size_t index = 0; index < count; ++index) { text += "\xef\xbf\xbd"; }
    return text;
}

// The fixture tokenizer with a vocabulary of one token per byte and one token per case.
FrontendResources generated_bytes_resources(const std::vector<GeneratedBytesCase>& cases) {
    FrontendResources result = resources();
    nlohmann::json tokenizer = nlohmann::json::parse(result.tokenizer_json);
    nlohmann::json vocab     = nlohmann::json::object();
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        vocab[byte_level_symbol(static_cast<unsigned char>(byte))] =
            kByteToken + static_cast<ninfer::TokenId>(byte);
    }
    for (std::size_t index = 0; index < cases.size(); ++index) {
        std::string symbols;
        for (const unsigned char byte : cases[index].bytes) { symbols += byte_level_symbol(byte); }
        vocab[symbols] = kCaseToken + static_cast<ninfer::TokenId>(index);
    }
    tokenizer["model"]["vocab"] = std::move(vocab);
    result.tokenizer_json       = tokenizer.dump();
    return result;
}

// Content published for `tokens` in rounds of `round_size`, under a budget that outlasts them so
// that termination flushes nothing; nullopt when a round is not accepted whole or throws.
std::optional<std::string> streamed_content(const Frontend& frontend,
                                            const std::vector<ninfer::TokenId>& tokens,
                                            std::size_t round_size) {
    try {
        const auto prompt = frontend.prepare_tokens({kByteToken + 'x'});
        auto session      = frontend.make_output_session(prompt, {});
        auto remaining    = static_cast<std::uint32_t>(tokens.size() + 1);
        std::string content;
        for (std::size_t begin = 0; begin < tokens.size(); begin += round_size) {
            const std::size_t count = std::min(round_size, tokens.size() - begin);
            const auto decision =
                session.preview(std::span<const ninfer::TokenId>(tokens).subspan(begin, count),
                                remaining, ninfer::FinishReason::OutputLimit);
            if (decision.accepted_tokens != count || decision.finished()) { return std::nullopt; }
            content += channel_text(session.commit_preview(), ninfer::OutputChannel::Content);
            remaining -= static_cast<std::uint32_t>(count);
        }
        return content;
    } catch (const std::exception& error) {
        std::cerr << "generated bytes threw: " << error.what() << '\n';
        return std::nullopt;
    }
}

// The model may emit any byte-level tokens, so the generated bytes need not be well-formed UTF-8.
// Every maximal subpart of an ill-formed sequence is published as one U+FFFD. The cases are the
// examples of the Unicode Standard, section 3.9; their expected text is CPython's
// bytes.decode("utf-8", "replace"). The text must not depend on whether the bytes arrive one per
// round, one per token of a single round, or all in one token.
int test_ill_formed_utf8_is_replaced() {
    const std::vector<GeneratedBytesCase> cases{
        {"non-shortest forms",
         {0xc0, 0xaf, 0xe0, 0x80, 0xbf, 0xf0, 0x81, 0x82, 0x41},
         replacements(8) + "A"},
        {"surrogates",
         {0xed, 0xa0, 0x80, 0xed, 0xbf, 0xbf, 0xed, 0xaf, 0x41},
         replacements(8) + "A"},
        {"other ill-formed sequences",
         {0xf4, 0x91, 0x92, 0x93, 0xff, 0x41, 0x80, 0xbf, 0x42},
         replacements(5) + "A" + replacements(2) + "B"},
        {"truncated sequences",
         {0xe1, 0x80, 0xe2, 0xf0, 0x91, 0x92, 0xf1, 0xbf, 0x41},
         replacements(4) + "A"},
        {"ill-formed between ASCII",
         {0x61, 0xf1, 0x80, 0x80, 0xe1, 0x80, 0xc2, 0x62, 0x80, 0x63, 0x80, 0xbf, 0x64},
         "a" + replacements(3) + "b" + replacements(1) + "c" + replacements(2) + "d"},
        {"well-formed around ill-formed",
         {0xe4, 0xb8, 0xad, 0x80, 0xf0, 0x9f, 0x98, 0x80, 0xe4, 0xe4, 0xb8, 0xad},
         "\xe4\xb8\xad" + replacements(1) + "\xf0\x9f\x98\x80" + replacements(1) + "\xe4\xb8\xad"},
    };
    const Frontend frontend = FrontendFactory::create_component(generated_bytes_resources(cases));
    int failures            = 0;
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const GeneratedBytesCase& item = cases[index];
        std::vector<ninfer::TokenId> byte_tokens;
        for (const unsigned char byte : item.bytes) { byte_tokens.push_back(kByteToken + byte); }
        const std::vector<ninfer::TokenId> case_token{kCaseToken +
                                                      static_cast<ninfer::TokenId>(index)};
        const std::array<std::pair<const char*, std::optional<std::string>>, 3> splits{{
            {"one byte per round", streamed_content(frontend, byte_tokens, 1)},
            {"one round", streamed_content(frontend, byte_tokens, byte_tokens.size())},
            {"one token", streamed_content(frontend, case_token, 1)},
        }};
        for (const auto& [split, content] : splits) {
            if (content != item.expected) {
                std::cerr << item.name << ", " << split
                          << ": the published text is not the U+FFFD substitution\n";
                ++failures;
            }
        }
    }

    // A budget that ends inside a code point: 41 E1 80 decodes to "A" and one U+FFFD.
    const auto prompt       = frontend.prepare_tokens({kByteToken + 'x'});
    auto session            = frontend.make_output_session(prompt, {});
    std::uint32_t remaining = 3;
    std::string content;
    ninfer::FinishReason reason = ninfer::FinishReason::None;
    for (const int byte : {0x41, 0xe1, 0x80}) {
        const auto decision = session.preview(std::array<ninfer::TokenId, 1>{kByteToken + byte},
                                              remaining, ninfer::FinishReason::OutputLimit);
        content += channel_text(session.commit_preview(), ninfer::OutputChannel::Content);
        remaining -= decision.accepted_tokens;
        reason = decision.finish_reason;
    }
    failures +=
        check(reason == ninfer::FinishReason::OutputLimit && content == "A" + replacements(1),
              "a code point cut off by the budget was not published as one U+FFFD");
    return failures;
}

FrontendResources decision_resources() {
    FrontendResources result = generated_bytes_resources({});
    auto tokenizer           = nlohmann::json::parse(result.tokenizer_json);
    for (const auto& token :
         {added(248060, "<|fim_prefix|>", true), added(248061, "<|fim_middle|>", true),
          added(248049, "<|box_start|>", true), added(248050, "<|box_end|>", true),
          added(248062, "<|fim_suffix|>", true)}) {
        tokenizer["added_tokens"].push_back(token);
    }
    tokenizer["model"]["vocab"]["ab"] = 3000;
    tokenizer["model"]["merges"]      = nlohmann::json::array({"a b"});
    result.tokenizer_json             = tokenizer.dump();
    return result;
}

ninfer::ContentPart decision_image(int width, int height, ninfer::ImageDetail detail) {
    ninfer::ContentPart part;
    part.kind             = ninfer::ContentPartKind::Image;
    part.detail           = detail;
    part.image.kind       = ninfer::MediaKind::Image;
    part.image.bytes      = gradient_ppm(width, height);
    part.image.media_type = "image/x-portable-pixmap";
    return part;
}

ninfer::DecisionInput decision_input(std::vector<ninfer::ContentPart> parts) {
    ninfer::DecisionInput input;
    input.state     = {{.parts = std::move(parts)}};
    input.questions = {{.instructions = {{.text = ""}}, .options = {"x", ""}},
                       {.instructions = {{.text = "x"}}, .options = {"x"}}};
    return input;
}

template <class Callable>
bool throws_media_budget(Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::MediaBudgetExceeded;
    }
    return false;
}

template <class Callable>
bool throws_decision_media(std::size_t index, ninfer::DecisionMediaErrorKind kind,
                           Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::DecisionMediaError& error) {
        return error.image_index() == index && error.kind() == kind && *error.what() != '\0';
    }
    return false;
}

int test_decision_layout() {
    const auto owned        = decision_resources();
    const Frontend frontend = FrontendFactory::create_component(owned);
    auto input              = decision_input({decision_image(64, 64, ninfer::ImageDetail::High)});
    const auto image        = frontend.prepare_decision(input);
    const auto& state       = image.state;
    int failures =
        check(state.token_ids == std::vector<ninfer::TokenId>{248060, 248053, 248056, 248056,
                                                              248056, 248056, 248054} &&
                  state.token_types == std::vector<std::uint8_t>{0, 0, 1, 1, 1, 1, 0},
              "image-only decision must use the state delimiter, not the chat template");
    failures += check(state.positions == std::vector<std::int32_t>{0, 1, 2, 2, 2, 2, 4, 0, 1, 2, 2,
                                                                   3, 3, 4, 0, 1, 2, 3, 2, 3, 4} &&
                          state.rope_delta == -2,
                      "decision state MRoPE positions/rope delta differ from exact image layout");
    const std::vector<ninfer::TokenId> branches{
        248061, 248049,           kByteToken + 'x', 248050,           248049, 248050, 248062,
        248061, kByteToken + 'x', 248049,           kByteToken + 'x', 248050, 248062};
    failures += check(image.branch_tokens == branches && image.branches.size() == 2 &&
                          image.branches[0].begin == 0 && image.branches[0].length == 7 &&
                          image.branches[0].option_readouts == std::vector<std::uint32_t>{3, 5} &&
                          image.branches[1].begin == 7 && image.branches[1].length == 6 &&
                          image.branches[1].option_readouts == std::vector<std::uint32_t>{4},
                      "decision branches must use a separate tape and relative readouts");
    failures += check(image.summary.state_tokens == 7 && image.summary.branch_tokens == 13 &&
                          image.summary.longest_branch == 7 && image.summary.questions == 2 &&
                          image.summary.options == 3 && image.summary.images == 1 &&
                          image.summary.vision_tokens == 4 && !image.summary.state_truncated() &&
                          image.summary.input_tokens() == 20 &&
                          ninfer::runtime::decision::decision_context_tokens(image) == 14 &&
                          state.prepare.raw_patches == 16 && state.prepare.attention_pairs == 256 &&
                          state.prepare.patch_bytes == 16 * 1536 * sizeof(float) &&
                          state.identity.reusable && !state.starts_in_reasoning,
                      "decision accounting must include state media but not concatenate branches");
    failures += check(state.vision_items.size() == 1 &&
                          state.vision_items[0].content_digest == kGradientDigest &&
                          state.vision_items[0].token_spans.size() == 1 &&
                          state.vision_items[0].token_spans[0].begin == 2 &&
                          state.vision_items[0].token_spans[0].count == 4,
                      "decision media spans/source digest are incorrect");
    auto chat              = frontend.prepare(image_input());
    const auto& chat_state = FrontendFactory::inspect(chat);
    failures += check(state.patches == chat_state.patches &&
                          state.vision_items[0].preprocessing_digest ==
                              chat_state.vision_items[0].preprocessing_digest,
                      "decision high must retain native chat image processing");

    input.state[0].parts      = {{.text = "a"},           {.text = "b<|image_"}, {.text = "pad|>"},
                                 input.state[0].parts[0], {.text = "a"},         {.text = "b"}};
    const auto mixed          = frontend.prepare_decision(input);
    const std::string escaped = "<\xC2\xA6image_pad\xC2\xA6>";
    std::vector<ninfer::TokenId> expected{248060, 3000};
    for (const unsigned char byte : escaped) { expected.push_back(kByteToken + byte); }
    expected.insert(expected.end(), state.token_ids.begin() + 1, state.token_ids.end());
    expected.push_back(3000);
    failures += check(mixed.state.token_ids == expected && mixed.branch_tokens == branches &&
                          mixed.summary.images == 1 && mixed.summary.vision_tokens == 4 &&
                          mixed.state.patches == state.patches,
                      "mixed state must coalesce adjacent text before escaping and BPE");
    input.state[0].parts = {{.text = "a"}, {.text = "b"}};
    const auto text = frontend.prepare_decision(input);
    failures += check(text.state.token_ids == std::vector<ninfer::TokenId>{248060, 3000} &&
                          text.state.positions == std::vector<std::int32_t>{0, 1, 0, 1, 0, 1} &&
                          text.state.token_types == std::vector<std::uint8_t>{0, 0} &&
                          text.state.rope_delta == 0 && !text.state.has_media(),
                      "text-only decision must preserve merged tokenization and linear positions");
    input.state.clear();
    failures += check(frontend.prepare_decision(input).state.token_ids ==
                          std::vector<ninfer::TokenId>{248060},
                      "empty text state must retain its delimiter");
    return failures;
}

bool original_pixels_match(const ninfer::targets::qwen3_8::PreparedPromptData& state, int width,
                           int height) {
    const int padded_width  = ((width + 31) / 32) * 32;
    const int padded_height = ((height + 31) / 32) * 32;
    if (state.patches.size() != static_cast<std::size_t>(padded_width) * padded_height * 6) {
        return false;
    }
    for (int y = 0; y < padded_height; ++y) {
        for (int x = 0; x < padded_width; ++x) {
            const int source = std::min(y, height - 1) * width + std::min(x, width - 1);
            const std::size_t row =
                ((y / 32) * (padded_width / 32) + x / 32) * 4 + (y % 32 / 16) * 2 + x % 32 / 16;
            for (int c = 0; c < 3; ++c) {
                const int multiplier = c == 0 ? 1 : c == 1 ? 3 : 7;
                const float expected =
                    static_cast<float>((source * multiplier) & 255) / 127.5F - 1.0F;
                for (int t = 0; t < 2; ++t) {
                    const std::size_t feature = c * 512 + t * 256 + (y % 16) * 16 + x % 16;
                    if (state.patches[row * 1536 + feature] != expected) { return false; }
                }
            }
        }
    }
    return true;
}

int test_decision_image_profiles() {
    const Frontend frontend = FrontendFactory::create_component(decision_resources());
    using Detail            = ninfer::ImageDetail;

    struct Case {
        int width;
        int height;
        Detail detail;
        int out_width;
        int out_height;
    };

    const std::vector<Case> cases{
        {1000, 400, Detail::Low, 800, 320},  {1000, 400, Detail::High, 992, 384},
        {1000, 400, Detail::Auto, 992, 384}, {1000, 400, Detail::Original, 1024, 416},
        {1024, 256, Detail::Low, 1024, 256}, {33, 17, Detail::Original, 64, 32},
        {1, 1, Detail::Original, 32, 32},    {1, 1, Detail::High, 64, 64},
        {1, 1, Detail::Low, 64, 64},         {201, 1, Detail::Original, 224, 32}};
    int failures = 0;
    for (const Case& value : cases) {
        const auto prompt = frontend.prepare_decision(
            decision_input({decision_image(value.width, value.height, value.detail)}));
        const auto& grid = prompt.state.vision_items[0].grid;
        failures +=
            check(grid.width == value.out_width / 16 && grid.height == value.out_height / 16 &&
                      grid.temporal == 1 &&
                      prompt.summary.vision_tokens == value.out_width * value.out_height / 1024,
                  "decision profile smartresize/pad geometry differs from exact expected grid");
        if (value.detail == Detail::Original) {
            failures +=
                check(original_pixels_match(prompt.state, value.width, value.height),
                      "original must preserve every pixel and replicate only right/bottom edges");
        }
    }
    failures += check(throws_invalid_argument([&] {
                          (void)frontend.prepare_decision(
                              decision_input({decision_image(201, 1, Detail::High)}));
                      }),
                      "native high aspect limit must not be applied to original");
    const auto low =
        frontend.prepare_decision(decision_input({decision_image(500, 500, Detail::Low)}));
    const auto high =
        frontend.prepare_decision(decision_input({decision_image(500, 500, Detail::High)}));
    const auto automatic =
        frontend.prepare_decision(decision_input({decision_image(500, 500, Detail::Auto)}));
    const auto original =
        frontend.prepare_decision(decision_input({decision_image(500, 500, Detail::Original)}));
    failures += check(low.state.token_ids == high.state.token_ids &&
                          high.state.token_ids == original.state.token_ids &&
                          high.state.vision_items[0].grid.width == 32 &&
                          high.state.vision_items[0].grid.height == 32 &&
                          high.state.patches == automatic.state.patches &&
                          high.state.patches == low.state.patches &&
                          high.state.patches != original.state.patches &&
                          original_pixels_match(original.state, 500, 500),
                      "500x500 same-grid resize/pad regression");
    const auto& high_item = high.state.vision_items[0];
    failures += check(
        high_item.content_digest == original.state.vision_items[0].content_digest &&
            high_item.preprocessing_digest ==
                automatic.state.vision_items[0].preprocessing_digest &&
            high_item.preprocessing_digest != original.state.vision_items[0].preprocessing_digest &&
            high_item.preprocessing_digest != std::array<std::uint8_t, 32>{},
        "effective preprocessing identity must unify auto/high and distinguish resize/pad");
    auto capped_resources = decision_resources();
    auto config           = nlohmann::json::parse(capped_resources.preprocessor_config_json);
    config["size"]["longest_edge"]            = 262144;
    capped_resources.preprocessor_config_json = config.dump();
    const Frontend capped                     = FrontendFactory::create_component(capped_resources);
    const auto native =
        capped.prepare_decision(decision_input({decision_image(1000, 400, Detail::High)}));
    failures += check(native.state.vision_items[0].grid.width == 50 &&
                          native.state.vision_items[0].grid.height == 20,
                      "high must obey embedded native max area rather than a hardcoded limit");
    const auto equivalent =
        capped.prepare_decision(decision_input({decision_image(500, 500, Detail::High)}));
    failures += check(equivalent.state.vision_items[0].preprocessing_digest ==
                          low.state.vision_items[0].preprocessing_digest,
                      "preprocessing identity must use effective parameters, not the profile name");
    return failures;
}

int test_decision_budgets() {
    const auto owned        = decision_resources();
    const Frontend frontend = FrontendFactory::create_component(owned);
    using Detail            = ninfer::ImageDetail;
    auto small              = decision_image(1, 1, Detail::Original);
    auto many               = decision_input(std::vector<ninfer::ContentPart>(128, small));
    const auto full         = frontend.prepare_decision(many);
    int failures =
        check(full.summary.images == 128 && full.summary.vision_tokens == 128 &&
                  full.summary.state_tokens == 385 && full.state.prepare.raw_patches == 512 &&
                  full.state.prepare.attention_pairs == 2048 &&
                  full.state.vision_items.back().patch_begin == 508 &&
                  full.state.vision_items.back().token_spans[0].begin == 383,
              "decision-specific image limit/counts must allow 128 small images");
    const auto native_many = frontend.prepare_decision(
        decision_input(std::vector<ninfer::ContentPart>(128, decision_image(1, 1, Detail::Auto))));
    failures +=
        check(native_many.summary.images == 128 && native_many.summary.vision_tokens == 512 &&
                  native_many.summary.state_tokens == 769,
              "128 default-profile images must count native-minimum vision tokens");
    many.state[0].parts.push_back(small);
    failures += check(throws_media_budget([&] { (void)frontend.prepare_decision(many); }),
                      "decision must reject 129 images");
    auto chat = image_input();
    chat.messages[0].parts.resize(17, chat.messages[0].parts[0]);
    failures += check(throws_media_budget([&] { (void)frontend.prepare(chat); }),
                      "chat image limit must remain 16");
    const Frontend disabled = FrontendFactory::create_component(owned, false);
    auto image              = decision_input({small});
    failures += check(throws_invalid_argument([&] { (void)disabled.prepare_decision(image); }),
                      "Vision-disabled frontend must reject decision images");
    failures +=
        check(disabled.prepare_decision(decision_input({{.text = "x"}})).summary.state_tokens == 2,
              "Vision-disabled frontend must accept text decisions");
    image.state[0].parts[0].image.kind = ninfer::MediaKind::Video;
    failures += check(throws_decision_media(0, ninfer::DecisionMediaErrorKind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(image); }),
                      "decisions must reject video media");
    image.state[0].parts[0].image.kind       = ninfer::MediaKind::Image;
    image.state[0].parts[0].image.media_type = "video/mp4";
    failures += check(throws_decision_media(0, ninfer::DecisionMediaErrorKind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(image); }),
                      "decisions must reject video media types");
    const Frontend limited = FrontendFactory::create_component(owned, true, 3);
    image                  = decision_input({decision_image(64, 64, Detail::Original)});
    failures += check(throws_decision_media(0, ninfer::DecisionMediaErrorKind::BudgetExceeded,
                                            [&] { (void)limited.prepare_decision(image); }),
                      "decision must honor resident vision token capacity without downscaling");
    const text::BytePairTokenizer tokenizer(
        {.tokenizer_json         = owned.tokenizer_json,
         .tokenizer_config_json  = owned.tokenizer_config_json,
         .generation_config_json = owned.generation_config_json});
    const auto check_budget = [&](ninfer::media::qwen_vl::PreprocessOptions options) {
        return throws_decision_media(0, ninfer::DecisionMediaErrorKind::BudgetExceeded, [&] {
            (void)fi::process_decision_state(tokenizer, reasoning_effort_template(), 248060, image,
                                             options);
        });
    };
    ninfer::media::qwen_vl::PreprocessOptions options;
    options.max_media_bytes = image.state[0].parts[0].image.bytes.size() - 1;
    failures += check(check_budget(options), "decision encoded byte limit was not enforced");
    options                    = {};
    options.max_decoded_pixels = 4095;
    failures += check(check_budget(options), "decision decoded pixel limit was not enforced");
    options                 = {};
    options.max_raw_patches = 15;
    failures += check(check_budget(options), "decision patch limit was not enforced");
    options                     = {};
    options.max_attention_pairs = 255;
    failures += check(check_budget(options), "decision attention-pair limit was not enforced");
    options                   = {};
    options.max_prompt_tokens = 6;
    bool prompt_budget        = false;
    try {
        (void)fi::process_decision_state(tokenizer, reasoning_effort_template(), 248060, image,
                                         options);
    } catch (const ninfer::media::qwen_vl::PreprocessError& error) {
        prompt_budget = error.kind() == ninfer::media::qwen_vl::PreprocessErrorKind::BudgetExceeded;
    }
    failures += check(prompt_budget, "decision prompt-token limit was not enforced");

    auto text            = decision_input({{.text = std::string(65536, 'x')}});
    failures += check(throws_invalid_argument([&] { (void)frontend.prepare_decision(text); }),
                      "default policy must reject an oversized state");
    text.overflow        = ninfer::DecisionStateOverflow::TruncateText;
    const auto truncated = frontend.prepare_decision(text);
    failures += check(
        truncated.summary.discarded_state_tokens == 1 && truncated.summary.state_tokens == 65536 &&
            truncated.state.token_ids.front() == 248060 &&
            std::all_of(truncated.state.token_ids.begin() + 1, truncated.state.token_ids.end(),
                        [](auto id) { return id == kByteToken + 'x'; }),
        "opt-in text truncation must retain the exact TypeSafe head");
    text.overflow = ninfer::DecisionStateOverflow::Reject;
    failures += check(throws_invalid_argument([&] { (void)frontend.prepare_decision(text); }),
                      "explicit Reject must not truncate text states");
    text.state[0].parts[0].text.resize(65535);
    failures += check(!frontend.prepare_decision(text).summary.state_truncated(),
                      "state limit includes exactly one delimiter token");
    text.overflow = ninfer::DecisionStateOverflow::TruncateText;
    text.state[0].parts.push_back(small);
    failures += check(throws_invalid_argument([&] { (void)frontend.prepare_decision(text); }),
                      "multimodal state must reject rather than clip text or images");
    text.state[0].parts[0].text.resize(65532);
    failures += check(frontend.prepare_decision(text).summary.state_tokens == 65536,
                      "multimodal state at the exact token limit must fit");
    text.questions = {{.instructions = {{.text = std::string(8188, 'x')}}, .options = {""}}};
    failures += check(ninfer::runtime::decision::decision_context_tokens(
                          frontend.prepare_decision(text)) == 73728,
                      "decision row limit must count state and longest branch, not total branches");
    text.questions[0].instructions[0].text.push_back('x');
    failures += check(throws_invalid_argument([&] { (void)frontend.prepare_decision(text); }),
                      "multimodal decision must reject an overbudget branch");
    return failures;
}

int test_decision_media_errors() {
    const auto owned        = decision_resources();
    const Frontend frontend = FrontendFactory::create_component(owned);
    using Kind              = ninfer::DecisionMediaErrorKind;
    using Detail            = ninfer::ImageDetail;
    const auto first        = decision_image(32, 32, Detail::Original);
    auto invalid            = first;
    invalid.image.bytes     = {0x00, 0x01, 0x02, 0x03};
    auto input              = decision_input({{.text = "x"}, first, {.text = "x"}, invalid});
    int failures            = check(throws_decision_media(1, Kind::InvalidMedia,
                                                          [&] { (void)frontend.prepare_decision(input); }),
                                    "corrupt second image must report image index 1, not state-part index 3");
    input.state[0].parts.back().image.bytes.clear();
    failures += check(throws_decision_media(1, Kind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(input); }),
                      "empty second image must retain its image index");
    input.state[0].parts.back() = first;
    input.state[0].parts.back().image.bytes.resize(14);
    failures += check(throws_decision_media(1, Kind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(input); }),
                      "truncated decoded image must retain its image index");
    input.state[0].parts.back()            = first;
    input.state[0].parts.back().image.kind = ninfer::MediaKind::Video;
    failures += check(throws_decision_media(1, Kind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(input); }),
                      "second image source validation must retain its image index");
    input.state[0].parts.back()        = first;
    input.state[0].parts.back().detail = static_cast<Detail>(255);
    failures += check(throws_decision_media(1, Kind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(input); }),
                      "invalid second image detail must retain its image index");
    input.state[0].parts.back() = decision_image(201, 1, Detail::High);
    failures += check(throws_decision_media(1, Kind::InvalidMedia,
                                            [&] { (void)frontend.prepare_decision(input); }),
                      "image resize validation must retain its image index");
    input.state[0].parts.back() = decision_image(64, 64, Detail::Original);
    const Frontend limited = FrontendFactory::create_component(owned, true, 4);
    failures += check(throws_decision_media(1, Kind::BudgetExceeded,
                                            [&] { (void)limited.prepare_decision(input); }),
                      "cumulative vision capacity must attribute the image that exceeds it");
    const text::BytePairTokenizer tokenizer(
        {.tokenizer_json         = owned.tokenizer_json,
         .tokenizer_config_json  = owned.tokenizer_config_json,
         .generation_config_json = owned.generation_config_json});
    ninfer::media::qwen_vl::PreprocessOptions options;
    options.max_decoded_pixels = 1024;
    failures += check(throws_decision_media(1, Kind::BudgetExceeded,
                                            [&] {
                                                (void)fi::process_decision_state(
                                                    tokenizer, reasoning_effort_template(), 248060,
                                                    input, options);
                                            }),
                      "decoder pixel resource limits must retain the second image index");
    options                 = {};
    options.max_media_bytes = first.image.bytes.size();
    failures += check(throws_decision_media(1, Kind::BudgetExceeded,
                                            [&] {
                                                (void)fi::process_decision_state(
                                                    tokenizer, reasoning_effort_template(), 248060,
                                                    input, options);
                                            }),
                      "decoder encoded-byte resource limits must retain the second image index");
    return failures;
}

int test_disabled_vision() {
    const Frontend frontend = FrontendFactory::create_component(resources(), false);
    int failures = check(throws_invalid_argument([&] { (void)frontend.prepare(image_input()); }),
                         "Vision-disabled frontend accepted media during prepare");
    failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(image_input()); }),
                      "Vision-disabled frontend accepted media during token counting");

    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    failures += check(frontend.prepare(std::move(input)).summary().prompt_tokens != 0,
                      "Vision-disabled frontend rejected a text prompt");
    return failures;
}

} // namespace

int main() {
    const FrontendResources owned = resources();
    const Frontend frontend       = FrontendFactory::create_component(owned);
    int failures                  = 0;
    failures += test_official_tokenizer_merge();
    failures += test_official_chat_template();
    failures += test_reasoning_effort_chat_template();
    failures += test_turn_rewrite_trace();
    failures += test_official_resource_guards();
    failures += test_text_and_image_prepare(frontend);
    failures += test_stable_prefix_identity(frontend);
    failures += test_explicit_breakpoints();
    failures += test_video_prepare(frontend);
    failures += test_cross_round_stop(frontend);
    failures += test_same_token_stop_priority(frontend);
    failures += test_terminal_flush(frontend);
    failures += test_reasoning_split(frontend);
    failures += test_repetition_cycle_limit(frontend);
    failures += test_unclosed_thinking_tool_call_becomes_content(frontend);
    failures += test_closed_thinking_keeps_tool_call_as_reasoning(frontend);
    failures += test_utf8_and_hidden_eos(frontend);
    failures += test_logprobs_cross_round_stop(frontend);
    failures += test_logprobs_reasoning_split(frontend);
    failures += test_logprobs_split_utf8(frontend);
    failures += test_logprobs_withheld_tool_region(frontend);
    failures += test_ill_formed_utf8_is_replaced();
    failures += test_disabled_vision();
    failures += test_decision_layout();
    failures += test_decision_image_profiles();
    failures += test_decision_budgets();
    failures += test_decision_media_errors();
    return failures == 0 ? 0 : 1;
}
