// Decisions against the real Muse Glimmer 1.5 30B artifact and synthetic decision adapters.
//
// Engine-level gates for the Muse decision schedule: a repeated cold decision is bit-identical;
// every question asked alone matches its packed pass within the behavioural bar, and so does a
// long branch against its packed pass; question images are encoded once per distinct image and
// never reach the state; a state published to L2 restores bit-identically once L1 lost it, and a
// retained state continues whole or as a prefix within the bar; a user-only state opens with BOS
// and the fixed system turn, and an explicit breakpoint after it is imported by a sibling state;
// queued decisions on one state merge into the head's lane, each bit-identical to its question in
// one decision asking all of them; on a DFlash-2 Engine, chat greedy output is bit-identical while
// decisions prefill beside it, and so are those decisions; adapter kinds do not cross, and neither
// L1 nor L2 hands one decision adapter's state to another; distinct question images beyond the
// shared Vision output are rejected. The pass width is 256 tokens, so a modest state spans several
// chunks and a question of many options takes the long-branch path.
//
// Needs NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_DECISION_POOL, a directory holding
// decision and decision-zero (decision adapters: a dense random rank-16 LoRA of sigma 0.003 and a
// zero one, each with a seeded pointer head) and strong (a generative adapter), all from
// tools.convert.muse_glimmer_1_5_30b.make_synthetic_lora and convert_lora; skips otherwise.
#include "ninfer/engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

constexpr const char* kDeciderName    = "decider";
constexpr const char* kOtherName      = "decider-zero";
constexpr const char* kChatName       = "strong";
constexpr std::uint32_t kPrefillChunk = 256;
constexpr std::uint32_t kMaxContext   = 4096;
constexpr std::uint32_t kConcurrency  = 4;
constexpr std::uint32_t kChatTokens   = 16;
constexpr ninfer::TokenId kBos        = 200000;
constexpr ninfer::TokenId kEot        = 200008;
// The bar for comparisons whose arithmetic legitimately differs (packed vs alone, long vs packed,
// restored prefix vs cold): max |dp| of any option of any question. Muse's
// per-token INT8 activations amplify a BF16 rounding difference into flipped codes layer after
// layer: two cold prefills of one sequence at chunk 256 and 2048 already sit 0.37-0.46 relL2
// apart at the decision readouts, as far as either sits from the FP32 oracle
// (tools/parity/muse_glimmer_1_5_30b/decision.py, which gates the route on that floor). Through
// the untrained head of the synthetic decision fixture a cold prefill already sits up to 0.61
// max |dp| from the FP32 oracle and a question alone up to 0.73, and this test's comparisons
// reached 0.61; the bar only catches gross failures. The bitwise checks hold for every head.
constexpr float kBehaviouralBar = 0.75F;

class PoolDirectory {
public:
    explicit PoolDirectory(const char* label) {
        root_ =
            std::filesystem::temp_directory_path() /
            ("ninfer_muse_decision_pool_" + std::string(label) + "_" + std::to_string(::getpid()));
        std::error_code error;
        std::filesystem::remove_all(root_, error);
        std::filesystem::create_directories(root_);
    }

    ~PoolDirectory() {
        std::error_code error;
        std::filesystem::remove_all(root_, error);
    }

    PoolDirectory(const PoolDirectory&)            = delete;
    PoolDirectory& operator=(const PoolDirectory&) = delete;

    PoolDirectory& add(const char* name, const std::filesystem::path& path) {
        std::filesystem::create_symlink(std::filesystem::absolute(path),
                                        root_ / (std::string(name) + ".lora.ninfer"));
        return *this;
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return root_; }

private:
    std::filesystem::path root_;
};

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

std::string ticket_text(std::uint32_t sentences, std::uint32_t seed) {
    static constexpr const char* kSubjects[] = {"The customer", "Our courier", "The warehouse",
                                                "Support", "The card issuer"};
    static constexpr const char* kVerbs[]    = {"reported", "confirmed", "disputed", "escalated",
                                                "closed"};
    static constexpr const char* kObjects[]  = {"a late delivery", "two charges on one card",
                                                "a crushed box", "the wrong shoe size",
                                                "a missing invoice"};
    std::string text;
    for (std::uint32_t index = 0; index < sentences; ++index) {
        const std::uint32_t key = index * 7U + seed * 13U;
        if (index != 0) { text += ' '; }
        text += std::string(kSubjects[key % 5U]) + ' ' + kVerbs[(key / 5U) % 5U] + ' ' +
                kObjects[(key / 25U) % 5U] + " on day " + std::to_string(index + 1U) + '.';
    }
    return text;
}

std::vector<ninfer::DecisionQuestion> triage_questions() {
    return {
        {.instructions = {{.text = "Which team should handle this?"}},
         .options      = {"returns: Exchanges, refunds, wrong or damaged items",
                          "shipping: Delivery status, delays, lost packages",
                          "billing: Charges, invoices, payment problems"}},
        {.instructions = {{.text = "Does this message require urgent human attention?"}},
         .options      = {"false", "true"}},
        {.instructions = {{.text = "How frustrated is the customer?"}},
         .options      = {"Calm", "Frustrated", "Very angry"}},
    };
}

// A question whose branch is several pass widths long.
ninfer::DecisionQuestion catalogue_question() {
    ninfer::DecisionQuestion question{
        .instructions = {{.text = "Which catalogue entry matches the ticket?"}}, .options = {}};
    for (int entry = 0; entry < 48; ++entry) {
        question.options.push_back("entry_" + std::to_string(entry) +
                                   ": Issue concerning catalogue entry number " +
                                   std::to_string(entry) + " and its follow-up");
    }
    return question;
}

ninfer::DecisionInput mixed_decision(std::uint32_t sentences = 40, std::uint32_t seed = 1) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(sentences, seed)}}}},
                                .questions = triage_questions()};
    input.questions.push_back(catalogue_question());
    return input;
}

ninfer::OwnedMedia picture(std::uint8_t color, std::uint32_t side = 56) {
    ninfer::OwnedMedia media;
    media.media_type  = "image/bmp";
    media.source_name = "decision-fixture.bmp";
    media.bytes.resize(54 + side * side * 3);
    auto& bytes    = media.bytes;
    const auto u32 = [&](std::size_t at, std::uint32_t value) {
        for (unsigned shift = 0; shift < 4; ++shift) { bytes[at + shift] = value >> (8 * shift); }
    };
    bytes[0] = 'B';
    bytes[1] = 'M';
    u32(2, static_cast<std::uint32_t>(bytes.size()));
    u32(10, 54);
    u32(14, 40);
    u32(18, side);
    u32(22, side);
    bytes[26] = 1;
    bytes[28] = 24;
    u32(34, side * side * 3);
    for (std::uint32_t y = 0; y < side; ++y) {
        for (std::uint32_t x = 0; x < side; ++x) {
            const std::size_t at = 54 + 3 * (y * side + x);
            bytes[at]            = color;
            bytes[at + 1]        = ((x / 7 + y / 7) % 2) ? 230 : 20;
            bytes[at + 2]        = 255 - color;
        }
    }
    return media;
}

ninfer::ContentPart image_part(ninfer::OwnedMedia media) {
    return {.kind   = ninfer::ContentPartKind::Image,
            .image  = std::move(media),
            .detail = ninfer::ImageDetail::High};
}

ninfer::DecisionInput with_images(ninfer::DecisionInput input, std::uint8_t color = 45) {
    input.state[0].parts.insert(
        input.state[0].parts.begin(),
        {image_part(picture(color)), image_part(picture(255 - color, 112))});
    return input;
}

// Two questions showing the same 336x336 picture (144 Vision rows) around a text-only state.
ninfer::DecisionInput question_image_decision(std::uint8_t color = 70) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(15, 31)}}}},
                                .questions = triage_questions()};
    input.questions.insert(input.questions.begin(),
                           {{.instructions = {{.text = "Which colour dominates this picture? "},
                                              image_part(picture(color, 336)),
                                              {.text = " Answer with one option."}},
                             .options      = {"red", "green", "blue"}},
                            {.instructions = {image_part(picture(color, 336)),
                                              {.text = "Is this picture a checkerboard?"}},
                             .options      = {"false", "true"}}});
    return input;
}

ninfer::DecisionOptions decider(bool reuse, const char* adapter = kDeciderName) {
    return {.adapter = adapter, .allow_prefix_reuse = reuse};
}

ninfer::DecisionResult decide(ninfer::Engine& engine, const ninfer::DecisionInput& input,
                              bool reuse, const char* adapter = kDeciderName) {
    return engine.decide(engine.prepare_decision(input), decider(reuse, adapter));
}

bool well_formed(const ninfer::DecisionResult& result, const ninfer::DecisionInput& input) {
    if (result.probabilities.size() != input.questions.size()) { return false; }
    for (std::size_t question = 0; question < input.questions.size(); ++question) {
        const std::vector<float>& row = result.probabilities[question];
        if (row.size() != input.questions[question].options.size()) { return false; }
        double sum = 0.0;
        for (const float probability : row) {
            if (!std::isfinite(probability) || probability < 0.0F || probability > 1.0F) {
                return false;
            }
            sum += probability;
        }
        if (std::fabs(sum - 1.0) > 1e-4) { return false; }
    }
    return true;
}

float row_difference(const std::vector<float>& left, const std::vector<float>& right) {
    float worst = 0.0F;
    for (std::size_t option = 0; option < left.size(); ++option) {
        worst = std::max(worst, std::fabs(left[option] - right[option]));
    }
    return worst;
}

float max_difference(const ninfer::DecisionResult& left, const ninfer::DecisionResult& right) {
    float worst = 0.0F;
    for (std::size_t question = 0; question < left.probabilities.size(); ++question) {
        worst = std::max(
            worst, row_difference(left.probabilities[question], right.probabilities[question]));
    }
    return worst;
}

// Probabilities far enough from uniform that agreement within the bar means something.
float spread(const ninfer::DecisionResult& result) {
    float widest = 0.0F;
    for (const std::vector<float>& row : result.probabilities) {
        const auto [low, high] = std::ranges::minmax(row);
        widest                 = std::max(widest, high - low);
    }
    return widest;
}

void wait_for_publication(ninfer::Engine& engine, std::uint64_t before) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (engine.runtime_stats().continuation_publication_successes == before) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("the decision state was not published to L2");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void release_retained_lanes(ninfer::Engine& engine) {
    const std::vector<ninfer::SlotState> lanes = engine.slot_states();
    for (std::uint32_t lane = 0; lane < lanes.size(); ++lane) {
        if (lanes[lane].retained) { static_cast<void>(engine.erase_slot(lane)); }
    }
}

ninfer::PromptInput chat_prompt() {
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(ninfer::MessagePart{
        .kind  = ninfer::MessagePartKind::Text,
        .text  = ticket_text(60, 5) + "\n\nIn one sentence, what went wrong for the customer?",
        .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

ninfer::RequestOptions greedy(std::uint32_t output_tokens, std::optional<std::string> adapter) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = output_tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.adapter                 = std::move(adapter);
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    return options;
}

int verify_registration(const ninfer::Engine& engine) {
    const ninfer::LoadSummary load = engine.load_summary();
    if (!load.decisions_supported || !load.decision_images_supported) {
        return fail("Muse Glimmer with Vision does not report text and image decisions");
    }
    std::uint32_t deciders = 0;
    for (const ninfer::LoraAdapterInfo& adapter : load.lora_adapters) {
        if (adapter.name == kChatName) {
            if (adapter.kind != ninfer::LoraAdapterKind::Generative) {
                return fail("the generative adapter is not registered as one");
            }
            continue;
        }
        if (adapter.kind != ninfer::LoraAdapterKind::Decision || adapter.pointer_dim != 256 ||
            !std::isfinite(adapter.temperature) || adapter.temperature <= 0.0F) {
            return fail("adapter " + adapter.name + " is not registered as a decision adapter");
        }
        ++deciders;
    }
    return deciders == 2 ? 0 : fail("the decision adapters were not discovered");
}

int verify_cold_repeat_is_bit_identical(ninfer::Engine& engine, bool images) {
    const ninfer::DecisionInput input   = images ? with_images(mixed_decision()) : mixed_decision();
    const auto before                   = engine.runtime_stats().decision_prefill_tokens;
    const ninfer::DecisionResult first  = decide(engine, input, false);
    const ninfer::DecisionResult second = decide(engine, input, false);
    if (!well_formed(first, input) || !well_formed(second, input)) {
        return fail("a cold decision returned malformed probabilities");
    }
    if (first.summary.state_tokens <= kPrefillChunk || first.long_branch_chunks < 2 ||
        first.branch_passes < 1) {
        return fail("the mixed decision does not span several state chunks and a long branch");
    }
    if (first.reused_state_tokens != 0 || second.reused_state_tokens != 0) {
        return fail("a cold decision reused a state");
    }
    if (first.probabilities != second.probabilities) {
        return fail("a repeated cold decision is not bit-identical");
    }
    if (engine.runtime_stats().decision_prefill_tokens - before !=
        2 * first.summary.input_tokens()) {
        return fail("decision prefill accounting does not match the decision's input tokens");
    }
    if (images && (first.summary.images != 2 || first.summary.vision_tokens == 0 ||
                   first.timings.vision_seconds <= 0)) {
        return fail("an image decision did not encode its state images");
    }
    std::cout << (images ? "image" : "text") << " decision: state " << first.summary.state_tokens
              << ", passes " << first.branch_passes << ", long chunks " << first.long_branch_chunks
              << ", spread " << spread(first) << '\n';
    return 0;
}

// Packed passes and one-question-at-a-time decisions read the same state and continue it with
// the same branch tokens; only the pass layout differs.
int verify_packed_matches_alone(ninfer::Engine& engine) {
    const ninfer::DecisionInput input   = mixed_decision(40, 2);
    const ninfer::DecisionResult packed = decide(engine, input, false);
    float worst                         = 0.0F;
    for (std::size_t question = 0; question < input.questions.size(); ++question) {
        ninfer::DecisionInput alone         = input;
        alone.questions                     = {input.questions[question]};
        const ninfer::DecisionResult single = decide(engine, alone, false);
        if (!well_formed(single, alone)) { return fail("a single-question decision is malformed"); }
        worst = std::max(worst,
                         row_difference(single.probabilities[0], packed.probabilities[question]));
    }
    std::cout << "packed vs alone max |dp| " << worst << '\n';
    if (worst > kBehaviouralBar) { return fail("a question alone moved beyond the bar"); }
    return 0;
}

int verify_state_restores_from_l2(ninfer::Engine& engine, bool images) {
    const ninfer::DecisionInput input =
        images ? with_images(mixed_decision(40, 9)) : mixed_decision(40, 9);
    const std::uint64_t published     = engine.runtime_stats().continuation_publication_successes;
    const ninfer::DecisionResult cold = decide(engine, input, true);
    if (!well_formed(cold, input) || cold.state_source != ninfer::ContinuationSource::None ||
        cold.reused_state_tokens != 0 || cold.slot < 0) {
        return fail("the first decision on a state did not compute and retain it cold");
    }
    wait_for_publication(engine, published);
    if (engine.erase_slot(static_cast<std::uint32_t>(cold.slot)) != cold.summary.state_tokens) {
        return fail("the retained decision state was not evicted from L1");
    }
    const ninfer::DecisionResult restored = decide(engine, input, true);
    if (restored.state_source != ninfer::ContinuationSource::L2 ||
        restored.reused_state_tokens != restored.summary.state_tokens) {
        return fail("a decision whose state left L1 did not restore it from L2");
    }
    if (restored.probabilities != cold.probabilities) {
        return fail("a decision on a state restored from L2 is not bit-identical to its cold run");
    }
    if (restored.timings.vision_seconds != 0 || restored.timings.state_seconds != 0) {
        return fail("an exact decision state restore recomputed its state or images");
    }
    return 0;
}

int verify_restored_state_is_equivalent(ninfer::Engine& engine) {
    const ninfer::DecisionInput shorter = mixed_decision(40, 1);
    ninfer::DecisionInput longer        = shorter;
    longer.state.back().parts.back().text += ' ' + ticket_text(30, 2);

    const ninfer::DecisionResult cold_shorter = decide(engine, shorter, false);
    const ninfer::DecisionResult cold_longer  = decide(engine, longer, false);
    static_cast<void>(decide(engine, shorter, true));

    const ninfer::DecisionResult whole = decide(engine, shorter, true);
    if (whole.state_source != ninfer::ContinuationSource::L1 ||
        whole.reused_state_tokens != whole.summary.state_tokens) {
        return fail("a repeated state did not continue the retained one whole");
    }
    if (whole.probabilities != cold_shorter.probabilities) {
        return fail("a decision on a whole retained state differs from its cold run");
    }
    const ninfer::DecisionResult prefix = decide(engine, longer, true);
    if (prefix.state_source != ninfer::ContinuationSource::L1 ||
        prefix.reused_state_tokens != cold_shorter.summary.state_tokens ||
        prefix.reused_state_tokens >= prefix.summary.state_tokens) {
        return fail("a longer state did not continue the retained shorter one");
    }
    std::cout << "retained prefix vs cold max |dp| " << max_difference(prefix, cold_longer) << '\n';
    if (!well_formed(prefix, longer) || max_difference(prefix, cold_longer) > kBehaviouralBar) {
        return fail("a decision continuing a retained prefix moved beyond the bar");
    }
    return 0;
}

// A user-only state opens with BOS and the fixed system turn, the same one a transcript state
// renders. An explicit prompt-cache breakpoint on the first text counts that preamble: its depth
// reaches the first text's end, the published prefix is imported by a sibling state, and the
// decision on it stays within the bar of its cold run.
int verify_preamble_and_breakpoint(ninfer::Engine& engine) {
    const std::string head = ticket_text(12, 3);
    const auto marked      = [&](std::uint32_t tail) {
        ninfer::DecisionInput input{.questions  = triage_questions(),
                                         .cache_mode = ninfer::PromptCacheMode::Explicit};
        input.state.push_back({.parts = {{.text = head, .cache_breakpoint = true}}});
        input.state.push_back({.parts = {{.text = ticket_text(8, tail)}}});
        return input;
    };
    const ninfer::PreparedDecision alone = engine.prepare_decision(
        {.state = {{.parts = {{.text = head}}}}, .questions = triage_questions()});
    const ninfer::PreparedDecision transcript = engine.prepare_decision(
        {.state     = {{.kind = ninfer::DecisionItemKind::Assistant, .parts = {{.text = head}}}},
         .questions = triage_questions()});
    const std::span<const ninfer::TokenId> user = alone.state_token_ids();
    const auto end                              = std::ranges::find(user, kEot);
    if (user.empty() || user.front() != kBos || end == user.end() || end - user.begin() < 4) {
        return fail("a user-only decision state does not open with BOS and the system turn");
    }
    const std::size_t preamble = static_cast<std::size_t>(end - user.begin()) + 1U;
    if (transcript.state_token_ids().size() < preamble ||
        !std::ranges::equal(user.first(preamble), transcript.state_token_ids().first(preamble))) {
        return fail("user-only and transcript decision states open with different preambles");
    }

    release_retained_lanes(engine);
    const ninfer::RuntimeStats before   = engine.runtime_stats();
    const ninfer::DecisionInput first   = marked(1);
    const ninfer::DecisionResult writer = decide(engine, first, true);
    const std::uint32_t depth           = writer.cache_write_tokens;
    if (depth + 1U < user.size() || depth > user.size() ||
        !std::ranges::equal(engine.prepare_decision(first).state_token_ids().first(depth),
                            user.first(depth))) {
        return fail(
            "an explicit breakpoint did not land at the end of its text after the preamble");
    }
    wait_for_publication(engine, before.continuation_publication_successes);
    release_retained_lanes(engine);
    const ninfer::DecisionInput sibling = marked(2);
    const ninfer::DecisionResult cold   = decide(engine, sibling, false);
    release_retained_lanes(engine);
    const ninfer::DecisionResult reused = decide(engine, sibling, true);
    if (reused.state_source != ninfer::ContinuationSource::L2 ||
        reused.reused_state_tokens != depth) {
        return fail("a sibling state did not import the published breakpoint");
    }
    std::cout << "breakpoint at " << depth << " of " << reused.summary.state_tokens << " (preamble "
              << preamble << "), imported max |dp| vs cold " << max_difference(reused, cold)
              << '\n';
    if (!well_formed(reused, sibling) || max_difference(reused, cold) > kBehaviouralBar) {
        return fail("a decision on an imported breakpoint moved beyond the bar");
    }
    release_retained_lanes(engine);
    return 0;
}

// Two small state images and a short question fit one nominal chunk, but the state prefill ends
// a step at the second image's batch. The request's step budget must cover that step, or the
// executor fails it and stops serving; the next request proves it still serves.
int verify_vision_batch_steps(ninfer::Engine& engine) {
    ninfer::DecisionInput input{
        .state     = {{.parts = {image_part(picture(30)),
                                 image_part(picture(220, 112)),
                                 {.text = "Two pictures."}}}},
        .questions = {{.instructions = {{.text = "Are both pictures the same?"}},
                       .options      = {"false", "true"}}}};
    const ninfer::DecisionResult small = decide(engine, input, false);
    if (!well_formed(small, input) || small.summary.state_tokens >= kPrefillChunk ||
        small.summary.images != 2) {
        return fail("the two-image decision is malformed or does not fit one nominal chunk");
    }
    const ninfer::DecisionInput next = mixed_decision(20, 11);
    if (!well_formed(decide(engine, next, false), next)) {
        return fail("a decision after the two-image decision is malformed");
    }
    return 0;
}

int verify_question_images(ninfer::Engine& engine) {
    const ninfer::DecisionInput input   = question_image_decision();
    const ninfer::DecisionResult first  = decide(engine, input, false);
    const ninfer::DecisionResult second = decide(engine, input, false);
    if (!well_formed(first, input) || first.probabilities != second.probabilities) {
        return fail("a cold question-image decision is malformed or not bit-identical");
    }
    if (first.summary.images != 2 || first.summary.encoded_images != 1 ||
        first.summary.vision_tokens != 2 * first.summary.encoded_vision_tokens ||
        first.summary.encoded_vision_tokens == 0 || first.timings.vision_seconds <= 0) {
        return fail("question-image telemetry does not count one encoded image");
    }
    ninfer::DecisionInput text_only = input;
    text_only.questions             = triage_questions();
    if (!std::ranges::equal(engine.prepare_decision(input).state_token_ids(),
                            engine.prepare_decision(text_only).state_token_ids())) {
        return fail("a question image changed the state");
    }
    // The same image question twice in one pass: each segment reads its own image rows at its
    // own positions, so the twins agree exactly.
    ninfer::DecisionInput twins          = input;
    twins.questions                      = {input.questions[0], input.questions[0]};
    const ninfer::DecisionResult twinned = decide(engine, twins, false);
    if (!well_formed(twinned, twins) || twinned.probabilities[0] != twinned.probabilities[1] ||
        twinned.summary.encoded_images != 1) {
        return fail("twin question images in one pass differ");
    }
    const ninfer::DecisionResult recoloured = decide(engine, question_image_decision(200), false);
    if (!well_formed(recoloured, input) || recoloured.probabilities[0] == first.probabilities[0]) {
        return fail("a question image does not reach its question");
    }
    for (std::size_t question = 0; question < 2; ++question) {
        ninfer::DecisionInput alone         = input;
        alone.questions                     = {input.questions[question]};
        const ninfer::DecisionResult single = decide(engine, alone, false);
        const float worst =
            row_difference(single.probabilities.at(0), first.probabilities[question]);
        std::cout << "question image " << question << " alone max |dp| " << worst << '\n';
        if (!well_formed(single, alone) || worst > kBehaviouralBar) {
            return fail("a question image asked alone moved beyond the bar");
        }
    }
    static_cast<void>(decide(engine, input, true));
    const ninfer::DecisionResult resident = decide(engine, input, true);
    if (resident.reused_state_tokens != first.summary.state_tokens ||
        resident.probabilities != first.probabilities) {
        return fail("question images over a resident state differ from the cold decision");
    }
    return 0;
}

// Adapter kinds do not cross, and a decision state belongs to the adapter that computed it: a
// second decision adapter on the same state recomputes it from L1 and from L2.
int verify_adapter_scoping(ninfer::Engine& engine) {
    try {
        static_cast<void>(engine.submit(engine.prepare(chat_prompt()), greedy(4, kDeciderName)));
        return fail("chat accepted a decision adapter");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::UnknownAdapter) {
            return fail(std::string("chat rejected a decision adapter with: ") + error.what());
        }
    }
    for (const char* adapter : {kChatName, "missing"}) {
        try {
            static_cast<void>(engine.submit_decision(engine.prepare_decision(mixed_decision()),
                                                     decider(true, adapter)));
            return fail(std::string("a decision accepted adapter ") + adapter);
        } catch (const ninfer::RequestError& error) {
            if (error.kind() != ninfer::RequestErrorKind::UnknownAdapter) {
                return fail(std::string("decision adapter ") + adapter +
                            " failed with: " + error.what());
            }
        }
    }

    release_retained_lanes(engine);
    const ninfer::DecisionInput input       = mixed_decision(30, 23);
    const ninfer::DecisionResult other_cold = decide(engine, input, false, kOtherName);
    const std::uint64_t published      = engine.runtime_stats().continuation_publication_successes;
    const ninfer::DecisionResult first = decide(engine, input, true);
    wait_for_publication(engine, published);
    if (max_difference(other_cold, first) == 0.0F) {
        return fail("two decision adapters answered identically; the scoping check is inert");
    }
    // Only the first adapter's state is published; the other must recompute it.
    release_retained_lanes(engine);
    const ninfer::DecisionResult other = decide(engine, input, true, kOtherName);
    if (other.reused_state_tokens != 0 || other.probabilities != other_cold.probabilities) {
        return fail("a decision adapter imported another decision adapter's published state");
    }
    // L1 now holds the other adapter's state: the first restores its own from L2 instead.
    const ninfer::DecisionResult again = decide(engine, input, true);
    if (again.state_source != ninfer::ContinuationSource::L2 ||
        again.probabilities != first.probabilities) {
        return fail("a decision adapter did not restore its own state past another's in L1");
    }
    release_retained_lanes(engine);
    return 0;
}

// Queued decisions on one state join the head's lane: one state prefill and packed passes over the
// union of their questions in queue order, so each answer is bit-identical to its question in one
// decision asking all of them.
int verify_admission_merging(ninfer::Engine& engine) {
    ninfer::DecisionInput all = mixed_decision(30, 17);
    all.questions.resize(3);
    std::vector<ninfer::DecisionInput> inputs;
    for (const ninfer::DecisionQuestion& question : all.questions) {
        ninfer::DecisionInput input = all;
        input.questions             = {question};
        inputs.push_back(std::move(input));
    }
    const ninfer::DecisionResult together = decide(engine, all, false);

    const ninfer::RuntimeStats before = engine.runtime_stats();
    std::vector<ninfer::DecisionHandle> handles;
    for (const ninfer::DecisionInput& input : inputs) {
        handles.push_back(engine.submit_decision(engine.prepare_decision(input), decider(false)));
    }
    for (std::size_t index = 0; index < handles.size(); ++index) {
        const ninfer::DecisionResult merged = handles[index].wait();
        if (!well_formed(merged, inputs[index])) { return fail("a merged decision is malformed"); }
        if (merged.probabilities.front() != together.probabilities[index]) {
            return fail("a merged decision differs from its question decided together");
        }
    }
    const ninfer::RuntimeStats after = engine.runtime_stats();
    if (after.merged_requests - before.merged_requests != 2 ||
        after.merge_batches - before.merge_batches != 1) {
        return fail("queued decisions on one state did not merge into the head's lane");
    }
    return 0;
}

// Decisions are prefill-only lanes: they never join a decode round, a captured graph or a DFlash
// draft, so a chat decoding under DFlash-2 beside them keeps its greedy tokens and they keep their
// bits.
int verify_chat_and_decisions_are_independent(ninfer::Engine& engine) {
    const std::vector<ninfer::DecisionInput> inputs{mixed_decision(120, 4), mixed_decision(40, 3),
                                                    mixed_decision(24, 6)};
    const std::vector<ninfer::TokenId> chat_alone =
        engine.generate(engine.prepare(chat_prompt()), greedy(kChatTokens, std::nullopt))
            .generated_token_ids;
    if (chat_alone.size() != kChatTokens) { return fail("the chat reference stopped early"); }
    std::vector<ninfer::DecisionResult> alone;
    for (const ninfer::DecisionInput& input : inputs) {
        alone.push_back(decide(engine, input, false));
    }

    std::vector<ninfer::DecisionHandle> handles;
    handles.push_back(engine.submit_decision(engine.prepare_decision(inputs[0]), decider(false)));
    ninfer::GenerationHandle chat =
        engine.submit(engine.prepare(chat_prompt()), greedy(kChatTokens, std::nullopt));
    for (std::size_t index = 1; index < inputs.size(); ++index) {
        handles.push_back(
            engine.submit_decision(engine.prepare_decision(inputs[index]), decider(false)));
    }
    if (chat.wait().generated_token_ids != chat_alone) {
        return fail("chat greedy output changed while decisions ran beside it");
    }
    for (std::size_t index = 0; index < handles.size(); ++index) {
        if (handles[index].wait().probabilities != alone[index].probabilities) {
            return fail("decision " + std::to_string(index) +
                        " changed while it ran beside chat and other decisions");
        }
    }
    return 0;
}

int exercise_engine(ninfer::Engine& engine) {
    if (const int result = verify_registration(engine); result != 0) { return result; }
    if (const int result = verify_vision_batch_steps(engine); result != 0) { return result; }
    if (const int result = verify_cold_repeat_is_bit_identical(engine, false); result != 0) {
        return result;
    }
    if (const int result = verify_packed_matches_alone(engine); result != 0) { return result; }
    if (const int result = verify_state_restores_from_l2(engine, false); result != 0) {
        return result;
    }
    if (const int result = verify_state_restores_from_l2(engine, true); result != 0) {
        return result;
    }
    if (const int result = verify_restored_state_is_equivalent(engine); result != 0) {
        return result;
    }
    if (const int result = verify_preamble_and_breakpoint(engine); result != 0) { return result; }
    if (const int result = verify_cold_repeat_is_bit_identical(engine, true); result != 0) {
        return result;
    }
    if (const int result = verify_question_images(engine); result != 0) { return result; }
    return verify_adapter_scoping(engine);
}

// Distinct question images share one Vision output of 4096 rows, while the frontend's image
// budget is wider. Two 1344x1344 pictures (2304 rows each) fit the budget but not the output: the
// decision is rejected as over its media budget, and the next one is served.
int verify_question_image_envelope(ninfer::Engine& engine) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(15, 31)}}}},
                                .questions = {}};
    for (const std::uint8_t color : {std::uint8_t{40}, std::uint8_t{200}}) {
        input.questions.push_back({.instructions = {image_part(picture(color, 1344)),
                                                    {.text = "Is this picture a checkerboard?"}},
                                   .options      = {"false", "true"}});
    }
    try {
        static_cast<void>(decide(engine, input, false));
        return fail("question images beyond the Vision output were accepted");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::MediaBudgetExceeded) {
            return fail(std::string("over-envelope question images failed with: ") + error.what());
        }
    }
    input.questions.pop_back();
    if (!well_formed(decide(engine, input, false), input)) {
        return fail("a decision after an over-envelope rejection is malformed");
    }
    return 0;
}

int exercise(const char* artifact, const std::filesystem::path& adapters) {
    PoolDirectory pool("exercise");
    pool.add(kDeciderName, adapters / "decision.lora.ninfer")
        .add(kOtherName, adapters / "decision-zero.lora.ninfer")
        .add(kChatName, adapters / "strong.lora.ninfer");

    ninfer::EngineOptions options;
    options.artifact_path            = artifact;
    options.max_context              = kMaxContext;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.kv_cache                 = ninfer::KvCacheStorage::BFloat16;
    options.prefill_chunk            = kPrefillChunk;
    options.max_concurrency          = kConcurrency;
    options.merging.max_tokens       = 0; // Concurrent decisions compare bitwise with each alone.
    options.lora.directory           = pool.path();
    options.lora.slots               = 2;
    options.vision_mode              = ninfer::VisionMode::On;
    options.vision_max_tokens        = 1024;
    options.continuation_cache.tiers = ninfer::ContinuationCacheTiers::L1L2;

    ninfer::DecisionInput packed_probe = question_image_decision();
    packed_probe.state                 = {{.parts = {{.text = ticket_text(6, 31)}}}};
    packed_probe.questions             = {packed_probe.questions.front()};
    ninfer::DecisionResult packed;
    {
        ninfer::Engine engine(options);
        if (const int result = exercise_engine(engine); result != 0) { return result; }
        packed = decide(engine, packed_probe, false);
    }
    {
        // At 128 columns the image question no longer fits one pass: it runs as a long branch
        // whose image rows straddle a chunk boundary, its rings saved in pinned host memory.
        // The frontend's default image budget also lets this Engine show the over-envelope case.
        auto narrow              = options;
        narrow.prefill_chunk     = 128;
        narrow.vision_max_tokens = 8192;
        ninfer::Engine engine(narrow);
        const ninfer::DecisionResult chunked = decide(engine, packed_probe, false);
        const float worst                    = max_difference(chunked, packed);
        std::cout << "question image long vs packed max |dp| " << worst << '\n';
        if (packed.branch_passes != 1 || chunked.long_branch_chunks < 2 ||
            worst > kBehaviouralBar) {
            return fail("a long image branch moved beyond the bar from its packed pass");
        }
        if (const int result = verify_question_image_envelope(engine); result != 0) {
            return result;
        }
    }
    {
        auto merging               = options;
        merging.vision_mode        = ninfer::VisionMode::Off;
        merging.merging.max_tokens = 16384;
        merging.merging.window_us  = 200000;
        ninfer::Engine engine(merging);
        if (const int result = verify_admission_merging(engine); result != 0) { return result; }
    }
    {
        auto dflash                     = options;
        dflash.vision_mode              = ninfer::VisionMode::Off;
        dflash.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
        dflash.speculative.draft_tokens = 3;
        ninfer::Engine engine(dflash);
        if (const int result = verify_chat_and_decisions_are_independent(engine); result != 0) {
            return result;
        }
    }
    return 0;
}

} // namespace

int main() {
    const char* artifact = env_or_null("NINFER_MUSE_GLIMMER_WEIGHTS");
    const char* adapters = env_or_null("NINFER_MUSE_GLIMMER_LORA_DECISION_POOL");
    if (artifact == nullptr || adapters == nullptr) {
        std::cout << "skip: NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_DECISION_POOL "
                     "are required\n";
        return 77;
    }
    try {
        if (const int result = exercise(artifact, adapters); result != 0) { return result; }
    } catch (const std::exception& error) { return fail(error.what()); }
    std::cout << "ok\n";
    return 0;
}
