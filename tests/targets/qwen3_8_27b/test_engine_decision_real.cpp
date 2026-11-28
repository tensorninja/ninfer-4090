// System One decisions against the real 27B artifact and a trained decision adapter.
//
// These are the engine-level P3 gates that tools/parity/qwen3_8_27b/decision.py cannot reach
// through the CLI: a repeated cold decision is bit-identical; a state published to L2 at completion
// restores bit-identically once L1 lost it; a decision that continues a retained
// state, whole or as a prefix of a longer one, took the restore path and is behaviourally
// equivalent to computing it cold; lanes, the LoRA bank and the prefill counters tell a decision
// from a chat; chat greedy output is bit-identical while decisions prefill
// beside it, and so are those decisions; a cancelled or abandoned decision releases its lane;
// adapter kinds do not cross; a state that cannot fit a lane is rejected before submission.
//
// The pass width is 256 tokens, so a modest state spans several chunks, a question of many options
// takes the long-branch path, and a chat prompt's chunks interleave with a decision's.
#include "ninfer/engine.h"

#include <unistd.h> // getpid, for a per-process temporary pool directory

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr const char* kDeciderName     = "decider";
constexpr std::uint32_t kPrefillChunk  = 256;
constexpr std::uint32_t kMaxContext    = 4096;
constexpr std::uint32_t kConcurrency   = 4;
constexpr std::uint32_t kChatTokens    = 16;
// The plan's served-vs-reference bar (kev's): max |dp| of any option of any question.
constexpr float kBehaviouralBar = 0.03F;

class PoolDirectory {
public:
    explicit PoolDirectory(const char* label) {
        root_ = std::filesystem::temp_directory_path() /
                ("ninfer_decision_pool_" + std::string(label) + "_" + std::to_string(::getpid()));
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

    PoolDirectory& add(const char* name, const char* path) {
        std::filesystem::create_symlink(std::filesystem::absolute(path),
                                        root_ / (std::string(name) + ".lora.ninfer"));
        return *this;
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return root_; }

private:
    std::filesystem::path root_;
};

int fail(const std::string& message) {
    std::cerr << message << '\n';
    return 1;
}

// Distinct sentences joined by single spaces with no trailing space, so a longer text built from
// the same seed extends the token sequence of a shorter one.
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

// A multi-chunk state, three packed questions and one long branch.
ninfer::DecisionInput mixed_decision(std::uint32_t sentences = 40, std::uint32_t seed = 1) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(sentences, seed)}}}},
                                .questions = triage_questions()};
    input.questions.push_back(catalogue_question());
    return input;
}

// A state of about 3,000 tokens: long enough that a decision cannot finish before a cancellation
// is observed, short enough to leave a lane room for its branch scratch.
ninfer::DecisionInput long_decision() {
    return {.state = {{.parts = {{.text = ticket_text(250, 4)}}}}, .questions = triage_questions()};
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

ninfer::DecisionInput with_images(ninfer::DecisionInput input, std::uint8_t color = 45) {
    input.state[0].parts.insert(input.state[0].parts.begin(),
                                {{.kind   = ninfer::ContentPartKind::Image,
                                  .image  = picture(color),
                                  .detail = ninfer::ImageDetail::High},
                                 {.kind   = ninfer::ContentPartKind::Image,
                                  .image  = picture(255 - color, 112),
                                  .detail = ninfer::ImageDetail::High}});
    return input;
}

ninfer::ContentPart image_part(ninfer::OwnedMedia media) {
    return {.kind   = ninfer::ContentPartKind::Image,
            .image  = std::move(media),
            .detail = ninfer::ImageDetail::High};
}

// Two questions showing the same 448x448 picture (196 Vision rows, packed at kPrefillChunk)
// around a text-only state and the triage questions.
ninfer::DecisionInput question_image_decision(std::uint8_t color = 70) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(15, 31)}}}},
                                .questions = triage_questions()};
    input.questions.insert(input.questions.begin(),
                           {{.instructions = {{.text = "Which colour dominates this picture? "},
                                              image_part(picture(color, 448)),
                                              {.text = " Answer with one option."}},
                             .options      = {"red", "green", "blue"}},
                            {.instructions = {image_part(picture(color, 448)),
                                              {.text = "Is this picture a checkerboard?"}},
                             .options      = {"false", "true"}}});
    return input;
}

ninfer::DecisionOptions decider(bool reuse) {
    return {.adapter = kDeciderName, .allow_prefix_reuse = reuse};
}

ninfer::DecisionResult decide(ninfer::Engine& engine, const ninfer::DecisionInput& input,
                              bool reuse) {
    return engine.decide(engine.prepare_decision(input), decider(reuse));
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

float max_difference(const ninfer::DecisionResult& left, const ninfer::DecisionResult& right) {
    float worst = 0.0F;
    for (std::size_t question = 0; question < left.probabilities.size(); ++question) {
        for (std::size_t option = 0; option < left.probabilities[question].size(); ++option) {
            worst = std::max(worst, std::fabs(left.probabilities[question][option] -
                                              right.probabilities[question][option]));
        }
    }
    return worst;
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
    input.options.enable_thinking = false;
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
    if (!load.decisions_supported) { return fail("the 27B target does not report decisions"); }
    for (const ninfer::LoraAdapterInfo& adapter : load.lora_adapters) {
        if (adapter.name != kDeciderName) { continue; }
        if (adapter.kind != ninfer::LoraAdapterKind::Decision || adapter.pointer_dim != 256 ||
            !std::isfinite(adapter.temperature) || adapter.temperature <= 0.0F) {
            return fail("the decision adapter is not registered as one");
        }
        return 0;
    }
    return fail("the decision adapter was not discovered");
}

// Cold decisions share nothing but the weights, so the same request is the same arithmetic.
int verify_cold_repeat_is_bit_identical(ninfer::Engine& engine, bool images = false) {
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
        return fail("decision work accounting lost shortened image chunks");
    }
    if (images && (first.summary.images != 2 || first.summary.vision_tokens == 0 ||
                   first.timings.vision_seconds <= 0 ||
                   first.timings.vision_seconds > first.timings.state_seconds)) {
        return fail("image decision telemetry omitted Vision or counted it outside state time");
    }
    return 0;
}

// A state computed cold is published to L2 when its decision completes, and once L1 no longer
// holds it the same decision imports it from L2. The image is a byte copy of the state the cold
// run's branches read, so the probabilities are bit-identical rather than within the bar. Runs
// before any other decision that publishes, so the publication it waits for is its own.
int verify_state_restores_from_l2(ninfer::Engine& engine, bool images = false) {
    const ninfer::DecisionInput input =
        images ? with_images(mixed_decision(40, 9)) : mixed_decision(40, 9);
    const std::uint64_t published     = engine.runtime_stats().continuation_publication_successes;
    const ninfer::DecisionResult cold = decide(engine, input, true);
    if (!well_formed(cold, input) || cold.state_source != ninfer::ContinuationSource::None ||
        cold.reused_state_tokens != 0 || cold.slot < 0) {
        return fail("the first decision on a state did not compute and retain it cold");
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (engine.runtime_stats().continuation_publication_successes == published) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return fail("the decision state was not published to L2");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (engine.erase_slot(static_cast<std::uint32_t>(cold.slot)) != cold.summary.state_tokens) {
        return fail("the retained decision state was not evicted from L1");
    }

    const std::uint64_t l2_before = engine.runtime_stats().continuation_l2_restore_successes;
    const ninfer::DecisionResult restored = decide(engine, input, true);
    if (restored.state_source != ninfer::ContinuationSource::L2 ||
        restored.reused_state_tokens != restored.summary.state_tokens ||
        restored.timings.restore_seconds <= 0.0) {
        return fail("a decision whose state left L1 did not restore it from L2");
    }
    if (engine.runtime_stats().continuation_l2_restore_successes != l2_before + 1) {
        return fail("the L2 decision restore was not counted");
    }
    if (restored.probabilities != cold.probabilities) {
        return fail("a decision on a state restored from L2 is not bit-identical to its cold run");
    }
    if (restored.timings.vision_seconds != 0 || restored.timings.state_seconds != 0) {
        return fail("an exact decision state restore recomputed its state or images");
    }
    return 0;
}

// A retained state continues whole (the same state) and as the prefix of a longer state. Restore
// reproduces the input semantics of computing the state cold, not its chunking, so the bar is
// behavioural.
int verify_restored_state_is_equivalent(ninfer::Engine& engine, bool images = false) {
    const ninfer::DecisionInput shorter =
        images ? with_images(mixed_decision(40, 1)) : mixed_decision(40, 1);
    ninfer::DecisionInput longer = shorter;
    longer.state.back().parts.back().text += ' ' + ticket_text(30, 2);

    const ninfer::DecisionResult cold_shorter = decide(engine, shorter, false);
    const ninfer::DecisionResult cold_longer  = decide(engine, longer, false);
    static_cast<void>(decide(engine, shorter, true)); // Computes and retains the shorter state.

    const ninfer::DecisionResult whole = decide(engine, shorter, true);
    if (whole.state_source != ninfer::ContinuationSource::L1 ||
        whole.reused_state_tokens != whole.summary.state_tokens) {
        return fail("a repeated state did not continue the retained one whole");
    }
    if (max_difference(whole, cold_shorter) > kBehaviouralBar) {
        return fail("a decision on a whole retained state moved beyond the bar");
    }

    const ninfer::DecisionResult prefix = decide(engine, longer, true);
    if (prefix.state_source != ninfer::ContinuationSource::L1 ||
        prefix.reused_state_tokens != cold_shorter.summary.state_tokens ||
        prefix.reused_state_tokens >= prefix.summary.state_tokens) {
        return fail("a longer state did not continue the retained shorter one");
    }
    if (!well_formed(prefix, longer) || max_difference(prefix, cold_longer) > kBehaviouralBar) {
        return fail("a decision continuing a retained prefix moved beyond the bar");
    }
    if (images && prefix.timings.vision_seconds != 0) {
        return fail("text appended after cached images re-encoded an image");
    }
    return 0;
}

// `marked` items of eight sentences, each ending in an explicit breakpoint, then an unmarked
// item. States built from the same seed share their tokens up to every breakpoint. ticket_text
// repeats when seeds differ by a multiple of 125, so segment and tail seeds keep apart mod 125.
ninfer::DecisionInput marked_decision(std::uint32_t seed, std::uint32_t marked,
                                      std::uint32_t tail_seed, std::string key,
                                      ninfer::PromptCacheMode mode) {
    ninfer::DecisionInput input{
        .questions = triage_questions(), .cache_key = std::move(key), .cache_mode = mode};
    for (std::uint32_t item = 0; item < marked; ++item) {
        input.state.push_back(
            {.parts = {{.text = ticket_text(8, seed * 10U + item), .cache_breakpoint = true}}});
    }
    input.state.push_back({.parts = {{.text = ticket_text(8, tail_seed)}}});
    return input;
}

std::uint64_t publication_outcomes(const ninfer::RuntimeStats& stats) {
    return stats.continuation_publication_successes + stats.continuation_publication_failures +
           stats.continuation_publication_superseded + stats.continuation_publication_coalesced;
}

// Waits for `expected` publication outcomes beyond `before`, lets a stray one land, and returns
// how many of them succeeded.
std::uint64_t settled_publications(const ninfer::Engine& engine, const ninfer::RuntimeStats& before,
                                   std::uint64_t expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (publication_outcomes(engine.runtime_stats()) < publication_outcomes(before) + expected &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const ninfer::RuntimeStats after = engine.runtime_stats();
    if (publication_outcomes(after) != publication_outcomes(before) + expected) {
        return ~std::uint64_t{0};
    }
    return after.continuation_publication_successes - before.continuation_publication_successes;
}

void release_retained_lanes(ninfer::Engine& engine) {
    const std::vector<ninfer::SlotState> lanes = engine.slot_states();
    for (std::uint32_t lane = 0; lane < lanes.size(); ++lane) {
        if (lanes[lane].retained) { static_cast<void>(engine.erase_slot(lane)); }
    }
}

// OpenAI prompt caching over a decision state. An explicit breakpoint publishes the state's
// prefix at its depth, and a later state sharing that prefix imports it and prefills the rest;
// cache_write_tokens is the deepest published depth past the reused one. The import reproduces
// the cold state's input semantics, not its chunking, so the bar is behavioural.
int verify_prompt_cache_breakpoints(ninfer::Engine& engine) {
    using Mode = ninfer::PromptCacheMode;
    // Explicit mode writes only the breakpoint, whose depth is therefore the write.
    ninfer::RuntimeStats before = engine.runtime_stats();
    const ninfer::DecisionResult first =
        decide(engine, marked_decision(10, 1, 1, "", Mode::Explicit), true);
    const std::uint32_t depth = first.cache_write_tokens;
    if (first.reused_state_tokens != 0 || depth <= 1 || depth >= first.summary.state_tokens) {
        return fail("an explicit breakpoint did not write its interior depth");
    }
    if (settled_publications(engine, before, 1) != 1) {
        return fail("an explicit-mode decision did not publish exactly its breakpoint");
    }
    const ninfer::DecisionInput sibling  = marked_decision(10, 1, 2, "", Mode::Explicit);
    const ninfer::DecisionResult cold    = decide(engine, sibling, false);
    const ninfer::DecisionResult partial = decide(engine, sibling, true);
    if (partial.state_source != ninfer::ContinuationSource::L2 ||
        partial.reused_state_tokens != depth || partial.cache_write_tokens != 0 ||
        partial.timings.restore_seconds <= 0 || partial.timings.state_seconds <= 0) {
        return fail("a state sharing a breakpoint did not import it from L2 and prefill the rest");
    }
    if (!well_formed(partial, sibling) || max_difference(partial, cold) > kBehaviouralBar) {
        return fail("a decision on an imported breakpoint moved beyond the bar");
    }
    std::cout << "breakpoint import: reused " << partial.reused_state_tokens << " of "
              << partial.summary.state_tokens << ", max |dp| vs cold "
              << max_difference(partial, cold) << '\n';

    // A prompt_cache_key is its own partition, for L2 as for L1.
    before = engine.runtime_stats();
    const ninfer::DecisionResult foreign =
        decide(engine, marked_decision(10, 1, 3, "tenant-b", Mode::Explicit), true);
    if (foreign.reused_state_tokens != 0 || foreign.cache_write_tokens != depth ||
        settled_publications(engine, before, 1) != 1) {
        return fail("another prompt_cache_key reused the shared partition's breakpoint");
    }
    const ninfer::DecisionResult partitioned =
        decide(engine, marked_decision(10, 1, 4, "tenant-b", Mode::Explicit), true);
    if (partitioned.state_source != ninfer::ContinuationSource::L2 ||
        partitioned.reused_state_tokens != depth) {
        return fail("a prompt_cache_key partition did not serve its own breakpoint");
    }
    // Empty lanes keep the next two decisions off each other's retained state.
    release_retained_lanes(engine);
    const ninfer::DecisionInput retained = marked_decision(11, 1, 5, "tenant-c", Mode::Implicit);
    before                               = engine.runtime_stats();
    const ninfer::DecisionResult owner   = decide(engine, retained, true);
    if (owner.reused_state_tokens != 0 || owner.cache_write_tokens != owner.summary.state_tokens ||
        settled_publications(engine, before, 2) != 2) {
        return fail("an implicit decision did not write its breakpoint and its whole state");
    }
    ninfer::DecisionInput elsewhere = retained;
    elsewhere.cache_key             = "tenant-d";
    before                          = engine.runtime_stats();
    if (decide(engine, elsewhere, true).reused_state_tokens != 0 ||
        settled_publications(engine, before, 2) != 2) {
        return fail("a retained state served another prompt_cache_key");
    }
    const ninfer::DecisionResult home = decide(engine, retained, true);
    if (home.state_source != ninfer::ContinuationSource::L1 ||
        home.reused_state_tokens != home.summary.state_tokens || home.cache_write_tokens != 0) {
        return fail("a retained state did not serve its own prompt_cache_key from L1");
    }

    // Explicit mode without breakpoints neither reuses (not even the retained or published
    // whole state) nor writes.
    ninfer::DecisionInput bare{.state     = {{.parts = {{.text = ticket_text(30, 12)}}}},
                               .questions = triage_questions()};
    before = engine.runtime_stats();
    static_cast<void>(decide(engine, bare, true));
    if (settled_publications(engine, before, 1) != 1) {
        return fail("an implicit decision did not publish its whole state");
    }
    bare.cache_mode = Mode::Explicit;
    before          = engine.runtime_stats();
    for (int repeat = 0; repeat < 2; ++repeat) {
        const ninfer::DecisionResult unmarked = decide(engine, bare, true);
        if (unmarked.reused_state_tokens != 0 ||
            unmarked.state_source != ninfer::ContinuationSource::None ||
            unmarked.cache_write_tokens != 0) {
            return fail("an explicit-mode decision without breakpoints reused or wrote a state");
        }
    }
    if (settled_publications(engine, before, 0) != 0) {
        return fail("an explicit-mode decision without breakpoints published");
    }

    // Implicit mode writes the latest three of five breakpoints and the whole state, so the
    // second breakpoint misses and the third imports.
    before = engine.runtime_stats();
    const ninfer::DecisionResult many =
        decide(engine, marked_decision(13, 5, 60, "", Mode::Implicit), true);
    if (many.cache_write_tokens != many.summary.state_tokens ||
        settled_publications(engine, before, 4) != 4) {
        return fail("an implicit decision with five breakpoints did not write four boundaries");
    }
    const ninfer::DecisionInput early_input = marked_decision(13, 2, 61, "", Mode::Explicit);
    before                                  = engine.runtime_stats();
    const ninfer::DecisionResult early      = decide(engine, early_input, true);
    if (early.reused_state_tokens != 0 || early.cache_write_tokens == 0 ||
        settled_publications(engine, before, 2) != 2) {
        return fail("an unwritten breakpoint of an implicit decision was reused");
    }
    // Explicit mode continues a retained state from L1 when its frontier is a breakpoint.
    ninfer::DecisionInput extended                      = early_input;
    extended.state.back().parts.back().cache_breakpoint = true;
    extended.state.push_back({.parts = {{.text = ticket_text(8, 62)}}});
    const ninfer::DecisionResult continued = decide(engine, extended, true);
    if (continued.state_source != ninfer::ContinuationSource::L1 ||
        continued.reused_state_tokens != early.summary.state_tokens) {
        return fail("an explicit breakpoint at a retained frontier did not continue it from L1");
    }
    const ninfer::DecisionResult late =
        decide(engine, marked_decision(13, 3, 63, "", Mode::Explicit), true);
    if (late.state_source != ninfer::ContinuationSource::L2 ||
        late.reused_state_tokens <= early.cache_write_tokens || late.cache_write_tokens != 0) {
        return fail("the oldest written breakpoint of an implicit decision was not reused");
    }
    // A published whole state after images, whose MRoPE delta is not zero, is the same prefix as
    // a breakpoint of a longer state.
    const ninfer::DecisionInput pictured =
        with_images(marked_decision(15, 0, 71, "", Mode::Implicit), 90);
    before                             = engine.runtime_stats();
    const ninfer::DecisionResult whole = decide(engine, pictured, true);
    if (whole.reused_state_tokens != 0 || settled_publications(engine, before, 1) != 1) {
        return fail("an image state did not publish its whole state");
    }
    release_retained_lanes(engine);
    ninfer::DecisionInput longer                      = pictured;
    longer.state.back().parts.back().cache_breakpoint = true;
    longer.state.push_back({.parts = {{.text = ticket_text(8, 72)}}});
    before                             = engine.runtime_stats();
    const ninfer::DecisionResult grown = decide(engine, longer, true);
    if (grown.state_source != ninfer::ContinuationSource::L2 ||
        grown.reused_state_tokens != whole.summary.state_tokens ||
        settled_publications(engine, before, 1) != 1) {
        return fail("a longer state did not import a published image state at its breakpoint");
    }
    return 0;
}

// Telemetry tells the two systems apart. A lane that ran a decision retains a decision state under
// its adapter and a chat lane retains a generation under the base weights; the bank reports the
// decision adapter resident and unpinned once nothing runs; decision prefill is counted apart from
// chat prefill, which the same counter's total includes.
int verify_lanes_report_their_work(ninfer::Engine& engine) {
    const ninfer::RuntimeStats before        = engine.runtime_stats();
    const ninfer::DecisionResult decided     = decide(engine, mixed_decision(40, 11), true);
    const ninfer::RuntimeStats decided_stats = engine.runtime_stats();
    const std::uint64_t decision_tokens =
        decided_stats.decision_prefill_tokens - before.decision_prefill_tokens;
    if (decision_tokens == 0 ||
        decision_tokens != decided_stats.computed_prefill_tokens - before.computed_prefill_tokens) {
        return fail("a decision's prefill was not counted as decision prefill");
    }

    ninfer::RequestOptions chat_options       = greedy(4, std::nullopt);
    chat_options.execution.allow_prefix_reuse = true;
    static_cast<void>(engine.generate(engine.prepare(chat_prompt()), std::move(chat_options)));
    const ninfer::RuntimeStats chatted = engine.runtime_stats();
    if (chatted.decision_prefill_tokens != decided_stats.decision_prefill_tokens ||
        chatted.computed_prefill_tokens <= decided_stats.computed_prefill_tokens ||
        chatted.decision_prefill_tokens > chatted.computed_prefill_tokens) {
        return fail("chat prefill was counted as decision prefill");
    }

    const std::vector<ninfer::SlotState> lanes = engine.slot_states();
    bool chat_retained                         = false;
    for (const ninfer::SlotState& lane : lanes) {
        if ((lane.processing || lane.retained) != (lane.work != ninfer::SlotWork::None)) {
            return fail("a lane's work does not match its occupancy");
        }
        chat_retained =
            chat_retained ||
            (lane.retained && lane.work == ninfer::SlotWork::Generation && lane.adapter.empty());
    }
    const ninfer::SlotState& decision_lane = lanes.at(static_cast<std::size_t>(decided.slot));
    if (!decision_lane.retained || decision_lane.work != ninfer::SlotWork::Decision ||
        decision_lane.adapter != kDeciderName) {
        return fail("the lane that ran a decision does not report its decision state and adapter");
    }
    if (!chat_retained) { return fail("no lane reports the retained chat on the base weights"); }

    const std::vector<ninfer::AdapterSlotState> bank = engine.adapter_slot_states();
    if (bank.size() != 1 || bank[0].adapter != kDeciderName || bank[0].pinned) {
        return fail("the LoRA bank does not report the idle decision adapter resident");
    }
    if (chatted.lora_stages < 1 || chatted.lora_stage_seconds <= 0.0) {
        return fail("staging the decision adapter was not counted");
    }
    return 0;
}

// Decisions are prefill-only lanes: their chunks interleave with a chat prompt's chunks and decode
// rounds, but never join a call of another lane, so neither side's arithmetic may change. The
// long decision is submitted first so that its later chunks run after the chat lane has started.
int verify_chat_and_decisions_are_independent(ninfer::Engine& engine) {
    const std::vector<ninfer::DecisionInput> inputs{with_images(long_decision()),
                                                    mixed_decision(40, 3),
                                                    with_images(mixed_decision(24, 6), 190)};
    const std::vector<ninfer::TokenId> chat_alone =
        engine.generate(engine.prepare(chat_prompt()), greedy(kChatTokens, std::nullopt))
            .generated_token_ids;
    if (chat_alone.size() != kChatTokens) { return fail("the chat reference stopped early"); }
    std::vector<ninfer::DecisionResult> alone;
    for (const ninfer::DecisionInput& input : inputs) { alone.push_back(decide(engine, input, false)); }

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

int verify_cancellation_releases_the_lane(ninfer::Engine& engine) {
    auto reservation            = std::make_shared<int>(1);
    std::weak_ptr<int> released = reservation;
    const auto processed        = engine.runtime_stats().decision_prefill_tokens;
    ninfer::DecisionHandle cancelled =
        engine.submit_decision(engine.prepare_decision(with_images(long_decision())),
                               decider(false), {}, ninfer::HostInputLease(std::move(reservation)));
    try {
        static_cast<void>(cancelled.wait(ninfer::CancellationView(
            [&] { return engine.runtime_stats().decision_prefill_tokens > processed; })));
        return fail("a cancelled decision completed");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::Cancelled) {
            return fail(std::string("a cancelled decision failed with: ") + error.what());
        }
    }
    if (!released.expired()) { return fail("cancelled decision kept its host input lease"); }
    {
        // Destroying an unconsumed handle cancels its decision.
        const ninfer::DecisionHandle abandoned = engine.submit_decision(
            engine.prepare_decision(with_images(long_decision())), decider(false));
    }

    // Every lane is free again: a full set of decisions is admitted before the deadline, and each
    // matches the same decision run alone.
    const ninfer::DecisionInput input     = with_images(mixed_decision(40, 7));
    const ninfer::DecisionResult expected = decide(engine, input, false);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    std::vector<ninfer::DecisionHandle> handles;
    for (std::uint32_t lane = 0; lane < kConcurrency; ++lane) {
        handles.push_back(
            engine.submit_decision(engine.prepare_decision(input), decider(false), deadline));
    }
    for (ninfer::DecisionHandle& handle : handles) {
        if (handle.wait().probabilities != expected.probabilities) {
            return fail("a decision after cancellations does not match the same decision alone");
        }
    }
    return 0;
}

int verify_adapter_kinds_do_not_cross(ninfer::Engine& engine) {
    try {
        static_cast<void>(engine.submit(engine.prepare(chat_prompt()), greedy(4, kDeciderName)));
        return fail("chat accepted a decision adapter");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::UnknownAdapter) {
            return fail(std::string("chat rejected a decision adapter with: ") + error.what());
        }
    }
    try {
        static_cast<void>(engine.submit_decision(engine.prepare_decision(mixed_decision()),
                                                 {.adapter = "missing", .allow_prefix_reuse = true}));
        return fail("a decision accepted an adapter outside the pool");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::UnknownAdapter) {
            return fail(std::string("an unknown decision adapter failed with: ") + error.what());
        }
    }
    return 0;
}

int verify_capacity_is_enforced(const ninfer::Engine& engine) {
    try {
        static_cast<void>(
            engine.prepare_decision({.state     = {{.parts = {{.text = ticket_text(400, 8)}}}},
                                     .questions = triage_questions()}));
        return fail("a state longer than a lane was prepared");
    } catch (const ninfer::DecisionInputError&) {
        return 0;
    }
}

int verify_image_identity_and_leases(ninfer::Engine& engine) {
    const auto input            = with_images(mixed_decision(15, 22));
    auto reservation            = std::make_shared<int>(1);
    std::weak_ptr<int> released = reservation;
    auto handle      = engine.submit_decision(engine.prepare_decision(input), decider(true), {},
                                              ninfer::HostInputLease(std::move(reservation)));
    const auto first = handle.wait();
    if (!released.expired()) { return fail("completed decision kept its host input lease"); }
    auto changed                = input;
    changed.state.front().parts.front().image = picture(230);
    const auto old_prompt       = engine.prepare_decision(input);
    const auto new_prompt       = engine.prepare_decision(changed);
    if (!std::ranges::equal(old_prompt.state_token_ids(), new_prompt.state_token_ids())) {
        return fail("image identity fixture did not preserve the placeholder grid");
    }
    const auto other = decide(engine, changed, true);
    if (other.reused_state_tokens != 0 || other.timings.vision_seconds <= 0 ||
        other.summary.vision_tokens != first.summary.vision_tokens) {
        return fail("different image bytes at the same grid reused cached state");
    }
    changed                      = input;
    changed.state.front().parts.front().detail = ninfer::ImageDetail::Original;
    const auto original          = decide(engine, changed, true);
    if (original.reused_state_tokens != 0 || original.timings.vision_seconds <= 0) {
        return fail("a changed preprocessing profile reused cached image state");
    }
    return 0;
}

// Question images are encoded once per distinct image, never reach the state and leave the
// arithmetic of every question independent of the others.
int verify_question_images(ninfer::Engine& engine) {
    const ninfer::DecisionInput input   = question_image_decision();
    const ninfer::DecisionResult first  = decide(engine, input, false);
    const ninfer::DecisionResult second = decide(engine, input, false);
    if (!well_formed(first, input) || first.probabilities != second.probabilities) {
        return fail("a cold question-image decision is malformed or not bit-identical");
    }
    if (first.summary.images != 2 || first.summary.encoded_images != 1 ||
        first.summary.vision_tokens != 392 || first.summary.encoded_vision_tokens != 196 ||
        first.timings.vision_seconds <= 0 ||
        first.timings.vision_seconds > first.timings.state_seconds + first.timings.branch_seconds) {
        return fail("question-image telemetry does not count one encoded image");
    }
    ninfer::DecisionInput text_only = input;
    text_only.questions             = triage_questions();
    const auto with_questions       = engine.prepare_decision(input);
    if (!std::ranges::equal(with_questions.state_token_ids(),
                            engine.prepare_decision(text_only).state_token_ids())) {
        return fail("a question image changed the state");
    }
    for (std::size_t question = 0; question < 2; ++question) {
        ninfer::DecisionInput alone         = input;
        alone.questions                     = {input.questions[question]};
        const ninfer::DecisionResult single = decide(engine, alone, false);
        float worst                         = 0.0F;
        for (std::size_t option = 0; option < single.probabilities.at(0).size(); ++option) {
            worst = std::max(worst, std::fabs(single.probabilities[0][option] -
                                              first.probabilities[question][option]));
        }
        std::cout << "question image " << question << " alone max |dp| " << worst << '\n';
        if (!well_formed(single, alone) || worst > 0.1F) {
            return fail("a question image asked alone moved beyond 0.1 from the shared image");
        }
    }
    (void)decide(engine, input, true);
    const ninfer::DecisionResult resident = decide(engine, input, true);
    if (resident.reused_state_tokens != first.summary.state_tokens ||
        resident.probabilities != first.probabilities) {
        return fail("question images over a resident state differ from the cold decision");
    }

    // The same 640x640 picture (400 rows) in the state and a question is charged once against
    // the 512-token budget, and its question runs as a long branch across chunk boundaries.
    const auto shared = picture(150, 640);
    ninfer::DecisionInput repeated{
        .state     = {{.parts = {image_part(shared), {.text = ticket_text(4, 7)}}}},
        .questions = {{.instructions = {image_part(shared), {.text = "Is this the same picture?"}},
                       .options      = {"false", "true"}}}};
    const ninfer::DecisionResult long_branch = decide(engine, repeated, false);
    if (!well_formed(long_branch, repeated) || long_branch.long_branch_chunks < 2) {
        return fail("a question repeating the state image did not run as a long branch");
    }
    return 0;
}

int verify_state_restores_from_l3(ninfer::EngineOptions options) {
    PoolDirectory cache("l3");
    options.continuation_cache.tiers                    = ninfer::ContinuationCacheTiers::L1L2L3;
    options.continuation_cache.directory                = cache.path();
    options.continuation_cache.persist_min_tokens       = 0;
    options.continuation_cache.persist_interval_seconds = 0;
    const auto input                                    = with_images(mixed_decision(20, 61));
    ninfer::DecisionResult cold;
    {
        ninfer::Engine engine(options);
        cold                = decide(engine, input, true);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (engine.runtime_stats().continuation_persistence_successes == 0) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return fail("image decision state was not persisted to L3");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    {
        ninfer::Engine engine(options);
        const auto restored = decide(engine, input, true);
        if (restored.state_source != ninfer::ContinuationSource::L3 ||
            restored.reused_state_tokens != cold.summary.state_tokens ||
            restored.timings.vision_seconds != 0 || restored.timings.state_seconds != 0 ||
            restored.probabilities != cold.probabilities) {
            return fail("image decision state did not restore exactly from L3 after reload");
        }
    }
    return 0;
}

int exercise_engine(ninfer::Engine& engine) {
    if (!engine.load_summary().decision_images_supported) {
        return fail("Vision-enabled 27B did not report image decisions");
    }
    if (const int result = verify_registration(engine); result != 0) { return result; }
    if (const int result = verify_cold_repeat_is_bit_identical(engine); result != 0) {
        return result;
    }
    if (const int result = verify_state_restores_from_l2(engine); result != 0) { return result; }
    if (const int result = verify_state_restores_from_l2(engine, true); result != 0) {
        return result;
    }
    if (const int result = verify_prompt_cache_breakpoints(engine); result != 0) { return result; }
    if (const int result = verify_restored_state_is_equivalent(engine); result != 0) {
        return result;
    }
    if (const int result = verify_cold_repeat_is_bit_identical(engine, true); result != 0) {
        return result;
    }
    if (const int result = verify_restored_state_is_equivalent(engine, true); result != 0) {
        return result;
    }
    if (const int result = verify_image_identity_and_leases(engine); result != 0) { return result; }
    if (const int result = verify_question_images(engine); result != 0) { return result; }
    if (const int result = verify_lanes_report_their_work(engine); result != 0) { return result; }
    if (const int result = verify_chat_and_decisions_are_independent(engine); result != 0) {
        return result;
    }
    if (const int result = verify_cancellation_releases_the_lane(engine); result != 0) {
        return result;
    }
    if (const int result = verify_adapter_kinds_do_not_cross(engine); result != 0) {
        return result;
    }
    return verify_capacity_is_enforced(engine);
}

int exercise(const char* artifact, const char* decision_path) {
    PoolDirectory pool("exercise");
    pool.add(kDeciderName, decision_path);

    ninfer::EngineOptions options;
    options.artifact_path            = artifact;
    options.max_context              = kMaxContext;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.kv_cache                 = ninfer::KvCacheStorage::BFloat16;
    options.prefill_chunk            = kPrefillChunk;
    options.max_concurrency          = kConcurrency;
    // Concurrent identical decisions below compare bitwise with each alone; merging would
    // pack them together (the Qwen embedding test covers it).
    options.merging.max_tokens       = 0;
    options.lora.directory           = pool.path();
    options.lora.slots               = 1;
    options.vision_mode              = ninfer::VisionMode::On;
    options.vision_max_tokens        = 512;
    options.continuation_cache.tiers = ninfer::ContinuationCacheTiers::L1L2;

    const auto probe          = with_images(mixed_decision());
    const auto question_probe = question_image_decision();
    // A state that fits one chunk at both widths.
    ninfer::DecisionInput packed_probe = question_probe;
    packed_probe.state                 = {{.parts = {{.text = ticket_text(6, 31)}}}};
    packed_probe.questions             = {question_probe.questions.front()};
    ninfer::DecisionResult resident;
    ninfer::DecisionResult resident_questions;
    ninfer::DecisionResult packed;
    {
        ninfer::Engine engine(options);
        if (const int result = exercise_engine(engine); result != 0) { return result; }
        resident           = decide(engine, probe, false);
        resident_questions = decide(engine, question_probe, false);
        packed             = decide(engine, packed_probe, false);
    }
    if (const int result = verify_state_restores_from_l3(options); result != 0) { return result; }
    {
        // At 128 columns the image question no longer fits one pass: it runs as a long branch
        // whose image rows straddle a chunk boundary.
        auto narrow          = options;
        narrow.prefill_chunk = 128;
        ninfer::Engine engine(narrow);
        const ninfer::DecisionResult chunked = decide(engine, packed_probe, false);
        const float worst                    = max_difference(chunked, packed);
        std::cout << "question image long vs packed max |dp| " << worst << '\n';
        if (packed.branch_passes != 1 || chunked.long_branch_chunks < 2 || worst > 0.1F) {
            return fail("a long image branch moved beyond 0.1 from its packed pass");
        }
    }
    options.vision_mode = ninfer::VisionMode::Dynamic;
    ninfer::Engine dynamic(options);
    if (decide(dynamic, probe, false).probabilities != resident.probabilities) {
        return fail("dynamic Vision changed cold image decision probabilities");
    }
    if (decide(dynamic, question_probe, false).probabilities != resident_questions.probabilities) {
        return fail("dynamic Vision changed cold question-image probabilities");
    }
    return verify_chat_and_decisions_are_independent(dynamic);
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

} // namespace

int main() {
    const char* artifact = env_or_null("NINFER_QWEN3_8_27B_WEIGHTS");
    const char* decision = env_or_null("NINFER_QWEN3_8_27B_LORA_DECISION");
    if (artifact == nullptr || decision == nullptr) {
        std::cout << "skip: NINFER_QWEN3_8_27B_WEIGHTS and NINFER_QWEN3_8_27B_LORA_DECISION (a "
                     "trained decision .lora.ninfer) are required\n";
        return 77;
    }
    if (const int result = exercise(artifact, decision); result != 0) { return result; }
    std::cout << "ok\n";
    return 0;
}
