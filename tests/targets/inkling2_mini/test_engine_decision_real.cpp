// System One decisions on the real Inkling 2 Mini artifact through the public Engine.
//
// The pass width is 512 tokens, so every state spans several chunks and wraps the 1,024-row
// sliding rings, and a question of 48 options takes the long-branch path. The gates:
//   - a repeated cold decision is bit-identical, its probabilities are distributions, and its
//     work is counted as decision prefill;
//   - questions are independent: the questions asked in reverse order reproduce the packed request
//     bit for bit, and each question asked alone agrees with it within a behavioural bar (a
//     narrower pass takes other width-dependent routes), at a 1,300- and a 4,300-token state;
//   - a retained state answers again from L1 bit-identically (the long branch restored the rings
//     and conv slot it overwrote), and once evicted from L1 restores from L2 bit-identically;
//   - a longer state continues a retained shorter one;
//   - image states compute Vision once and restore from L2 exactly;
//   - chat greedy output on lanes that held decisions, and beside running decisions, equals the
//     same chat on a fresh Engine;
//   - adapter kinds do not cross, and an over-long state is truncated (TypeSafe) or rejected
//     (OpenAI) by prepare_decision.
//
// Needs NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_LORA_DECISION (a decision
// .lora.ninfer) and about 23 GB of free device memory; skips otherwise.
#include "ninfer/engine.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int kSkip = 77;

constexpr const char* kDeciderName    = "decider";
constexpr std::uint32_t kPrefillChunk = 512;
constexpr std::uint32_t kMaxContext   = 8192;
constexpr std::uint32_t kConcurrency  = 2;
constexpr std::uint32_t kChatTokens   = 16;
// A question asked alone runs in a narrower pass whose GEMM and expert routes differ, and 48
// visits amplify that rounding (0.046 max |dp| measured with the synthetic all-sites adapter), so
// it is held to a behavioural bar rather than kev's 0.03.
constexpr float kPackingBar = 0.1F;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

class PoolDirectory {
public:
    explicit PoolDirectory(const char* label) {
        root_ =
            std::filesystem::temp_directory_path() /
            ("ninfer_inkling_decision_" + std::string(label) + "_" + std::to_string(::getpid()));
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

// A question whose branch is longer than a pass.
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

ninfer::DecisionInput mixed_decision(std::uint32_t sentences, std::uint32_t seed) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(sentences, seed)}}}},
                                .questions = triage_questions()};
    input.questions.push_back(catalogue_question());
    return input;
}

ninfer::OwnedMedia picture(std::uint8_t color, int width, int height) {
    ninfer::OwnedMedia media;
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    media.bytes.assign(header.begin(), header.end());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            media.bytes.push_back(color);
            media.bytes.push_back(((x / 21 + y / 21) % 2) != 0 ? 230 : 20);
            media.bytes.push_back(static_cast<std::uint8_t>(255 - color));
        }
    }
    return media;
}

ninfer::DecisionInput with_images(ninfer::DecisionInput input, std::uint8_t color = 45) {
    input.state[0].parts.insert(
        input.state[0].parts.begin(),
        {{.kind = ninfer::ContentPartKind::Image, .image = picture(color, 320, 240)},
         {.kind  = ninfer::ContentPartKind::Image,
          .image = picture(static_cast<std::uint8_t>(255 - color), 240, 320)}});
    return input;
}

bool has_question_images(const ninfer::DecisionInput& input) {
    return std::ranges::any_of(input.questions, [](const ninfer::DecisionQuestion& question) {
        return std::ranges::any_of(question.instructions, [](const ninfer::ContentPart& part) {
            return part.kind == ninfer::ContentPartKind::Image;
        });
    });
}

ninfer::ContentPart image_part(ninfer::OwnedMedia media) {
    return {.kind = ninfer::ContentPartKind::Image, .image = std::move(media)};
}

// A text-only state, two questions showing the same 80x80 picture (4 Vision cells), the triage
// questions, and a long catalogue question whose 640x480 picture (192 cells) straddles the
// first chunk boundary of its branch.
ninfer::DecisionInput question_image_decision(std::uint32_t sentences, std::uint32_t seed) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(sentences, seed)}}}},
                                .questions = triage_questions()};
    input.questions.insert(input.questions.begin(),
                           {{.instructions = {{.text = "Which colour dominates this picture? "},
                                              image_part(picture(70, 80, 80)),
                                              {.text = " Answer with one option."}},
                             .options      = {"red", "green", "blue"}},
                            {.instructions = {image_part(picture(70, 80, 80)),
                                              {.text = "Is this picture a checkerboard?"}},
                             .options      = {"false", "true"}}});
    ninfer::DecisionQuestion catalogue = catalogue_question();
    catalogue.instructions             = {{.text = ticket_text(36, seed + 1)},
                                          image_part(picture(200, 640, 480)),
                                          {.text = catalogue.instructions.front().text}};
    input.questions.push_back(std::move(catalogue));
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

ninfer::PromptInput chat_prompt(std::uint32_t seed = 5) {
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(ninfer::MessagePart{
        .kind  = ninfer::MessagePartKind::Text,
        .text  = ticket_text(60, seed) + "\n\nIn one sentence, what went wrong for the customer?",
        .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

ninfer::RequestOptions greedy(std::optional<std::string> adapter = std::nullopt) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = kChatTokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.adapter                 = std::move(adapter);
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    return options;
}

void verify_registration(const ninfer::Engine& engine) {
    const ninfer::LoadSummary load = engine.load_summary();
    expect(load.decisions_supported, "Inkling 2 Mini does not report decisions");
    expect(load.decision_images_supported, "Vision-enabled Inkling 2 Mini does not report images");
    bool found = false;
    for (const ninfer::LoraAdapterInfo& adapter : load.lora_adapters) {
        if (adapter.name != kDeciderName) { continue; }
        found = true;
        expect(adapter.kind == ninfer::LoraAdapterKind::Decision && adapter.pointer_dim == 256 &&
                   std::isfinite(adapter.temperature) && adapter.temperature > 0.0F,
               "the decision adapter is not registered as one");
    }
    expect(found, "the decision adapter was not discovered");
}

void verify_cold_repeat(ninfer::Engine& engine, const ninfer::DecisionInput& input,
                        const std::string& label) {
    const auto before                   = engine.runtime_stats().decision_prefill_tokens;
    const ninfer::DecisionResult first  = decide(engine, input, false);
    const ninfer::DecisionResult second = decide(engine, input, false);
    expect(well_formed(first, input) && well_formed(second, input),
           label + ": malformed probabilities");
    expect(first.summary.state_tokens > kPrefillChunk && first.long_branch_chunks >= 2 &&
               first.branch_passes >= 1,
           label + ": no multi-chunk state, short-branch pass and long branch");
    expect(first.reused_state_tokens == 0 && second.reused_state_tokens == 0 &&
               first.state_source == ninfer::ContinuationSource::None,
           label + ": a cold decision reused a state");
    expect(first.probabilities == second.probabilities,
           label + ": a repeated cold decision is not bit-identical");
    expect(engine.runtime_stats().decision_prefill_tokens - before ==
               2ULL * first.summary.input_tokens(),
           label + ": decision prefill accounting");
    if (first.summary.images != 0) {
        // State images encode inside state time, question images inside branch time.
        const double budget = first.timings.state_seconds +
                              (has_question_images(input) ? first.timings.branch_seconds : 0.0);
        expect(first.summary.vision_tokens != 0 && first.timings.vision_seconds > 0 &&
                   first.timings.vision_seconds <= budget,
               label + ": image telemetry omitted Vision or counted it outside its unit time");
    }
    std::cout << label << ": state " << first.summary.state_tokens << " branches "
              << first.summary.branch_tokens << " passes " << first.branch_passes << " long chunks "
              << first.long_branch_chunks << " state " << first.timings.state_seconds * 1e3
              << " ms branches " << first.timings.branch_seconds * 1e3 << " ms\n";
}

// Every question reads the state alone, so asking it alone or in another order is the same
// arithmetic on the same columns of its own segment.
void verify_questions_are_independent(ninfer::Engine& engine, const ninfer::DecisionInput& input,
                                      const std::string& label) {
    const ninfer::DecisionResult packed = decide(engine, input, false);
    for (std::size_t question = 0; question < input.questions.size(); ++question) {
        ninfer::DecisionInput alone         = input;
        alone.questions                     = {input.questions[question]};
        const ninfer::DecisionResult single = decide(engine, alone, false);
        float worst                         = 0.0F;
        for (std::size_t option = 0; option < single.probabilities.at(0).size(); ++option) {
            worst = std::max(worst, std::fabs(single.probabilities[0][option] -
                                              packed.probabilities[question][option]));
        }
        std::cout << label << ": question " << question << " alone max |dp| " << worst
                  << (single.probabilities[0] == packed.probabilities[question] ? " (bitwise)" : "")
                  << '\n';
        expect(well_formed(single, alone) && worst <= kPackingBar,
               label + ": question " + std::to_string(question) +
                   " alone moved beyond the bar from the packed request");
    }
    ninfer::DecisionInput reversed = input;
    std::ranges::reverse(reversed.questions);
    const ninfer::DecisionResult backwards = decide(engine, reversed, false);
    for (std::size_t question = 0; question < input.questions.size(); ++question) {
        expect(backwards.probabilities[input.questions.size() - 1 - question] ==
                   packed.probabilities[question],
               label + ": question " + std::to_string(question) + " moved when reordered");
    }
}

void await_publication(ninfer::Engine& engine, std::uint64_t published, const std::string& label) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (engine.runtime_stats().continuation_publication_successes == published) {
        if (std::chrono::steady_clock::now() >= deadline) {
            expect(false, label + ": the decision state was not published to L2");
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// A cold decision retains its state; the same decision answers again from L1 and, once L1 lost
// it, from L2, each over the bytes the cold run's branches read.
void verify_retained_state(ninfer::Engine& engine, const ninfer::DecisionInput& input,
                           const std::string& label) {
    const std::uint64_t published     = engine.runtime_stats().continuation_publication_successes;
    const ninfer::DecisionResult cold = decide(engine, input, true);
    expect(well_formed(cold, input) && cold.state_source == ninfer::ContinuationSource::None &&
               cold.slot >= 0,
           label + ": the first decision did not compute its state cold");
    const ninfer::DecisionResult again = decide(engine, input, true);
    expect(again.state_source == ninfer::ContinuationSource::L1 &&
               again.reused_state_tokens == again.summary.state_tokens &&
               again.timings.state_seconds == 0,
           label + ": a repeated decision did not continue its retained state");
    expect(again.probabilities == cold.probabilities,
           label + ": a decision on its retained state is not bit-identical");
    await_publication(engine, published, label);
    expect(engine.erase_slot(static_cast<std::uint32_t>(again.slot)) == cold.summary.state_tokens,
           label + ": the retained decision state was not evicted from L1");
    const std::uint64_t restores = engine.runtime_stats().continuation_l2_restore_successes;
    const ninfer::DecisionResult restored = decide(engine, input, true);
    // Question images are encoded for every decision; only state images come from the cache.
    const bool question_images = has_question_images(input);
    expect(restored.state_source == ninfer::ContinuationSource::L2 &&
               restored.reused_state_tokens == restored.summary.state_tokens &&
               restored.reused_state_tokens > 0 && restored.timings.restore_seconds > 0 &&
               restored.timings.state_seconds == 0 &&
               (question_images || restored.timings.vision_seconds == 0),
           label + ": a decision whose state left L1 did not restore it from L2");
    expect(engine.runtime_stats().continuation_l2_restore_successes == restores + 1,
           label + ": the L2 decision restore was not counted");
    expect(restored.probabilities == cold.probabilities,
           label + ": a decision on a state restored from L2 is not bit-identical");
}

// Restore reproduces the input semantics of the longer state, not its chunking, so the result is
// held to the observable contract and its distance from the cold run is only reported.
void verify_prefix_continuation(ninfer::Engine& engine) {
    const ninfer::DecisionInput shorter = mixed_decision(100, 31);
    ninfer::DecisionInput longer        = shorter;
    longer.state.back().parts.back().text += ' ' + ticket_text(40, 32);
    const ninfer::DecisionResult retained = decide(engine, shorter, true);
    const ninfer::DecisionResult cold     = decide(engine, longer, false);
    const ninfer::DecisionResult prefix   = decide(engine, longer, true);
    expect(prefix.state_source == ninfer::ContinuationSource::L1 &&
               prefix.reused_state_tokens == retained.summary.state_tokens &&
               prefix.reused_state_tokens < prefix.summary.state_tokens &&
               prefix.timings.state_seconds > 0,
           "a longer state did not continue the retained shorter one");
    expect(well_formed(prefix, longer), "a decision continuing a retained prefix is malformed");
    std::cout << "prefix continuation: reused " << prefix.reused_state_tokens << " of "
              << prefix.summary.state_tokens << ", max |dp| vs cold "
              << max_difference(prefix, cold) << '\n';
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
// prefix (rings, conv slots and global KV) at its depth, and a later state sharing that prefix
// imports it and prefills the rest; cache_write_tokens is the deepest published depth past the
// reused one. As for a retained prefix, the import is held to the observable contract and its
// distance from the cold run is only reported.
void verify_prompt_cache_breakpoints(ninfer::Engine& engine) {
    using Mode = ninfer::PromptCacheMode;
    // Explicit mode writes only the breakpoint, whose depth is therefore the write.
    ninfer::RuntimeStats before = engine.runtime_stats();
    const ninfer::DecisionResult first =
        decide(engine, marked_decision(10, 1, 1, "", Mode::Explicit), true);
    const std::uint32_t depth = first.cache_write_tokens;
    expect(first.reused_state_tokens == 0 && depth > 1 && depth < first.summary.state_tokens,
           "an explicit breakpoint did not write its interior depth");
    expect(settled_publications(engine, before, 1) == 1,
           "an explicit-mode decision did not publish exactly its breakpoint");
    const ninfer::DecisionInput sibling  = marked_decision(10, 1, 2, "", Mode::Explicit);
    const ninfer::DecisionResult cold    = decide(engine, sibling, false);
    const ninfer::DecisionResult partial = decide(engine, sibling, true);
    expect(partial.state_source == ninfer::ContinuationSource::L2 &&
               partial.reused_state_tokens == depth && partial.cache_write_tokens == 0 &&
               partial.timings.restore_seconds > 0 && partial.timings.state_seconds > 0,
           "a state sharing a breakpoint did not import it from L2 and prefill the rest");
    expect(well_formed(partial, sibling), "a decision on an imported breakpoint is malformed");
    std::cout << "breakpoint import: reused " << partial.reused_state_tokens << " of "
              << partial.summary.state_tokens << ", max |dp| vs cold "
              << max_difference(partial, cold) << '\n';

    // A prompt_cache_key is its own partition, for L2 as for L1.
    before = engine.runtime_stats();
    const ninfer::DecisionResult foreign =
        decide(engine, marked_decision(10, 1, 3, "tenant-b", Mode::Explicit), true);
    expect(foreign.reused_state_tokens == 0 && foreign.cache_write_tokens == depth &&
               settled_publications(engine, before, 1) == 1,
           "another prompt_cache_key reused the shared partition's breakpoint");
    const ninfer::DecisionResult partitioned =
        decide(engine, marked_decision(10, 1, 4, "tenant-b", Mode::Explicit), true);
    expect(partitioned.state_source == ninfer::ContinuationSource::L2 &&
               partitioned.reused_state_tokens == depth,
           "a prompt_cache_key partition did not serve its own breakpoint");
    // Empty lanes keep the next two decisions off each other's retained state.
    release_retained_lanes(engine);
    const ninfer::DecisionInput retained = marked_decision(11, 1, 5, "tenant-c", Mode::Implicit);
    before                               = engine.runtime_stats();
    const ninfer::DecisionResult owner   = decide(engine, retained, true);
    expect(owner.reused_state_tokens == 0 &&
               owner.cache_write_tokens == owner.summary.state_tokens &&
               settled_publications(engine, before, 2) == 2,
           "an implicit decision did not write its breakpoint and its whole state");
    ninfer::DecisionInput elsewhere = retained;
    elsewhere.cache_key             = "tenant-d";
    before                          = engine.runtime_stats();
    expect(decide(engine, elsewhere, true).reused_state_tokens == 0 &&
               settled_publications(engine, before, 2) == 2,
           "a retained state served another prompt_cache_key");
    const ninfer::DecisionResult home = decide(engine, retained, true);
    expect(home.state_source == ninfer::ContinuationSource::L1 &&
               home.reused_state_tokens == home.summary.state_tokens &&
               home.cache_write_tokens == 0,
           "a retained state did not serve its own prompt_cache_key from L1");
    // A published whole state is the same prefix as a breakpoint of a longer state.
    release_retained_lanes(engine);
    ninfer::DecisionInput longer                      = retained;
    longer.state.back().parts.back().cache_breakpoint = true;
    longer.state.push_back({.parts = {{.text = ticket_text(8, 64)}}});
    before                             = engine.runtime_stats();
    const ninfer::DecisionResult grown = decide(engine, longer, true);
    expect(grown.state_source == ninfer::ContinuationSource::L2 &&
               grown.reused_state_tokens == owner.summary.state_tokens &&
               settled_publications(engine, before, 1) == 1,
           "a longer state did not import a published whole state at its breakpoint");

    // Explicit mode without breakpoints neither reuses (not even the retained or published
    // whole state) nor writes.
    ninfer::DecisionInput bare{.state     = {{.parts = {{.text = ticket_text(30, 12)}}}},
                               .questions = triage_questions()};
    before = engine.runtime_stats();
    static_cast<void>(decide(engine, bare, true));
    expect(settled_publications(engine, before, 1) == 1,
           "an implicit decision did not publish its whole state");
    bare.cache_mode = Mode::Explicit;
    before          = engine.runtime_stats();
    for (int repeat = 0; repeat < 2; ++repeat) {
        const ninfer::DecisionResult unmarked = decide(engine, bare, true);
        expect(unmarked.reused_state_tokens == 0 &&
                   unmarked.state_source == ninfer::ContinuationSource::None &&
                   unmarked.cache_write_tokens == 0,
               "an explicit-mode decision without breakpoints reused or wrote a state");
    }
    expect(settled_publications(engine, before, 0) == 0,
           "an explicit-mode decision without breakpoints published");

    // Implicit mode writes the latest three of five breakpoints and the whole state, so the
    // second breakpoint misses and the third imports.
    before = engine.runtime_stats();
    const ninfer::DecisionResult many =
        decide(engine, marked_decision(13, 5, 60, "", Mode::Implicit), true);
    expect(many.cache_write_tokens == many.summary.state_tokens &&
               settled_publications(engine, before, 4) == 4,
           "an implicit decision with five breakpoints did not write four boundaries");
    const ninfer::DecisionInput early_input = marked_decision(13, 2, 61, "", Mode::Explicit);
    before                                  = engine.runtime_stats();
    const ninfer::DecisionResult early      = decide(engine, early_input, true);
    expect(early.reused_state_tokens == 0 && early.cache_write_tokens != 0 &&
               settled_publications(engine, before, 2) == 2,
           "an unwritten breakpoint of an implicit decision was reused");
    // Explicit mode continues a retained state from L1 when its frontier is a breakpoint.
    ninfer::DecisionInput extended                      = early_input;
    extended.state.back().parts.back().cache_breakpoint = true;
    extended.state.push_back({.parts = {{.text = ticket_text(8, 62)}}});
    const ninfer::DecisionResult continued = decide(engine, extended, true);
    expect(continued.state_source == ninfer::ContinuationSource::L1 &&
               continued.reused_state_tokens == early.summary.state_tokens,
           "an explicit breakpoint at a retained frontier did not continue it from L1");
    const ninfer::DecisionResult late =
        decide(engine, marked_decision(13, 3, 63, "", Mode::Explicit), true);
    expect(late.state_source == ninfer::ContinuationSource::L2 &&
               late.reused_state_tokens > early.cache_write_tokens && late.cache_write_tokens == 0,
           "the oldest written breakpoint of an implicit decision was not reused");
}

// Chat on lanes that held decision states, and chat beside running decisions, is the chat a
// fresh Engine produces.
void verify_chat_is_unaffected(ninfer::Engine& engine,
                               const std::vector<ninfer::TokenId>& reference) {
    std::vector<ninfer::DecisionHandle> held;
    held.push_back(
        engine.submit_decision(engine.prepare_decision(mixed_decision(90, 41)), decider(true)));
    held.push_back(
        engine.submit_decision(engine.prepare_decision(mixed_decision(90, 42)), decider(true)));
    std::set<std::int32_t> decision_lanes;
    for (ninfer::DecisionHandle& handle : held) { decision_lanes.insert(handle.wait().slot); }
    expect(decision_lanes.size() == kConcurrency, "the two decisions did not retain two lanes");
    for (const ninfer::SlotState& lane : engine.slot_states()) {
        expect(lane.retained && lane.work == ninfer::SlotWork::Decision &&
                   lane.adapter == kDeciderName,
               "a lane that ran a decision does not report its decision state");
    }
    const ninfer::GenerationResult after = engine.generate(engine.prepare(chat_prompt()), greedy());
    expect(decision_lanes.contains(after.slot), "chat did not run on a lane that held a decision");
    expect(after.reused_prompt_tokens == 0, "chat reused a decision state");
    expect(after.generated_token_ids == reference, "chat after decisions differs");

    const ninfer::DecisionInput beside       = with_images(mixed_decision(90, 43), 190);
    const ninfer::DecisionResult beside_cold = decide(engine, beside, false);
    ninfer::DecisionHandle decision =
        engine.submit_decision(engine.prepare_decision(beside), decider(false));
    ninfer::GenerationHandle chat = engine.submit(engine.prepare(chat_prompt()), greedy());
    expect(chat.wait().generated_token_ids == reference, "chat beside a decision differs");
    expect(decision.wait().probabilities == beside_cold.probabilities,
           "a decision beside chat differs from the same decision alone");
}

void verify_adapter_kinds_do_not_cross(ninfer::Engine& engine) {
    try {
        static_cast<void>(engine.submit(engine.prepare(chat_prompt()), greedy(kDeciderName)));
        expect(false, "chat accepted a decision adapter");
    } catch (const ninfer::RequestError& error) {
        expect(error.kind() == ninfer::RequestErrorKind::UnknownAdapter,
               std::string("chat rejected a decision adapter with: ") + error.what());
    }
    try {
        static_cast<void>(
            engine.submit_decision(engine.prepare_decision(mixed_decision(20, 1)),
                                   {.adapter = "missing", .allow_prefix_reuse = true}));
        expect(false, "a decision accepted an adapter outside the pool");
    } catch (const ninfer::RequestError& error) {
        expect(error.kind() == ninfer::RequestErrorKind::UnknownAdapter,
               std::string("an unknown decision adapter failed with: ") + error.what());
    }
}

// TypeSafe cuts an over-long state text to the state limit, which the 8,192-token lanes then
// reject for context; OpenAI rejects the state itself.
void verify_overflow(const ninfer::Engine& engine) {
    ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(6000, 8)}}}},
                                .questions = triage_questions()};
    for (const ninfer::DecisionStateOverflow overflow :
         {ninfer::DecisionStateOverflow::TruncateText, ninfer::DecisionStateOverflow::Reject}) {
        input.overflow = overflow;
        try {
            static_cast<void>(engine.prepare_decision(input));
            expect(false, "an over-long state was prepared");
        } catch (const ninfer::DecisionInputError& error) {
            const std::string what = error.what();
            const bool truncated   = what.find("a 65536-token state") != std::string::npos;
            const bool rejected    = what.starts_with("state too long");
            expect(overflow == ninfer::DecisionStateOverflow::TruncateText ? truncated : rejected,
                   "an over-long state failed with: " + what);
        }
    }
    ninfer::DecisionInput fits{.state     = {{.parts = {{.text = ticket_text(100, 2)}}}},
                               .questions = triage_questions()};
    fits.overflow = ninfer::DecisionStateOverflow::Reject;
    expect(!engine.prepare_decision(fits).summary().state_truncated(),
           "a state within the limit was truncated");
}

// A question repeating the state's 800x800 picture (400 cells) is charged once against the
// 512-cell budget and reads the state's rows; over a resident state those rows are encoded for
// the question alone.
void verify_question_repeats_state_image(ninfer::Engine& engine) {
    const auto shared = picture(150, 800, 800);
    const ninfer::DecisionInput input{
        .state     = {{.parts = {image_part(shared), {.text = ticket_text(6, 7)}}}},
        .questions = {{.instructions = {image_part(shared), {.text = "Is this the same picture?"}},
                       .options      = {"false", "true"}},
                      triage_questions().front()}};
    const ninfer::DecisionResult cold = decide(engine, input, true);
    expect(well_formed(cold, input) && cold.summary.images == 2 &&
               cold.state_source == ninfer::ContinuationSource::None,
           "a question repeating the state image did not run cold");
    const ninfer::DecisionResult again = decide(engine, input, true);
    expect(again.state_source == ninfer::ContinuationSource::L1 &&
               again.timings.vision_seconds > 0 && again.probabilities == cold.probabilities,
           "a question repeating a resident state image differs from the cold decision");
}

// The same image question as one packed pass and, at 128 columns, as a long branch whose image
// cells straddle chunk boundaries. The state fits one chunk in both.
ninfer::DecisionInput packed_image_question() {
    return {.state     = {{.parts = {{.text = ticket_text(6, 21)}}}},
            .questions = {{.instructions = {{.text = "Which colour dominates this picture? "},
                                            image_part(picture(90, 640, 480)),
                                            {.text = " Answer with one option."}},
                           .options      = {"red", "green", "blue"}}}};
}

ninfer::EngineOptions engine_options(const char* weights, const PoolDirectory* pool) {
    ninfer::EngineOptions options;
    options.artifact_path            = weights;
    options.max_context              = kMaxContext;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(2 * kMaxContext);
    options.kv_cache                 = ninfer::KvCacheStorage::BFloat16;
    options.prefill_chunk            = kPrefillChunk;
    options.max_concurrency          = kConcurrency;
    // Concurrent identical decisions below compare bitwise with each alone; merging would
    // pack them together (the Qwen embedding test covers it).
    options.merging.max_tokens                 = 0;
    options.vision_mode              = ninfer::VisionMode::On;
    options.vision_max_tokens        = 512;
    options.use_cuda_graph           = true;
    options.continuation_cache.tiers = ninfer::ContinuationCacheTiers::L1L2;
    options.continuation_cache.l2_capacity_mib = 2048;
    if (pool != nullptr) {
        options.lora.directory = pool->path();
        options.lora.slots     = 1;
    }
    return options;
}

// A one-lane pool recycles the preceding chat's pages. The L3 manifest name hashes the
// entire serialized decision image, including every KV payload.
std::string decision_image_after_chat(const char* weights, const PoolDirectory& pool,
                                      std::uint32_t chat_seed) {
    PoolDirectory cache("draft-image");
    auto options                = engine_options(weights, &pool);
    options.max_concurrency     = 1;
    options.max_context         = 1024;
    options.kv_capacity         = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context);
    options.vision_mode         = ninfer::VisionMode::Off;
    options.use_cuda_graph      = false;
    options.speculative.backend = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens              = 3;
    options.continuation_cache.tiers              = ninfer::ContinuationCacheTiers::L1L2L3;
    options.continuation_cache.persist_min_tokens = 1;
    options.continuation_cache.directory          = cache.path();
    ninfer::Engine engine(options);
    const auto chat = engine.generate(engine.prepare(chat_prompt(chat_seed)), greedy());
    expect(chat.speculative.rounds > 0, "preceding chat never drafted");
    const ninfer::DecisionInput input{.state     = {{.parts = {{.text = ticket_text(20, 1)}}}},
                                      .questions = triage_questions()};
    const auto cold = decide(engine, input, true);
    expect(cold.state_source == ninfer::ContinuationSource::None, "decision did not export cold");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (engine.runtime_stats().continuation_persistence_successes == 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("decision image did not reach L3");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::vector<std::string> ids;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(cache.path())) {
        if (entry.path().extension() == ".manifest") { ids.push_back(entry.path().stem()); }
    }
    if (ids.size() != 1) { throw std::runtime_error("expected one persisted decision image"); }
    engine.erase_slot(cold.slot);
    const auto restored = decide(engine, input, true);
    expect(restored.state_source == ninfer::ContinuationSource::L2 &&
               restored.probabilities == cold.probabilities,
           "DSpark decision restore differs");
    return ids.front();
}

// The packed image question as one pass and as a long branch, and under dynamic Vision, whose
// question images encode into the leased KV tail, bit for bit the resident encoder's answers.
void verify_long_image_branch(const char* weights, const PoolDirectory& pool) {
    const ninfer::DecisionInput image_question = packed_image_question();
    const auto shared                          = picture(150, 800, 800);
    const ninfer::DecisionInput repeat{
        .state     = {{.parts = {image_part(shared), {.text = ticket_text(6, 7)}}}},
        .questions = {{.instructions = {image_part(shared), {.text = "Is this the same picture?"}},
                       .options      = {"false", "true"}},
                      {.instructions = {image_part(picture(40, 200, 120)), {.text = "Is it dark?"}},
                       .options      = {"false", "true"}}}};
    ninfer::DecisionResult packed;
    ninfer::DecisionResult resident;
    {
        ninfer::Engine engine(engine_options(weights, &pool));
        packed   = decide(engine, image_question, false);
        resident = decide(engine, repeat, false);
    }
    {
        auto dynamic        = engine_options(weights, &pool);
        dynamic.vision_mode = ninfer::VisionMode::Dynamic;
        // The lease and an image prompt must fit the pool, as in tools/smoke/serve_inkling.py.
        dynamic.max_context = 4 * kMaxContext;
        dynamic.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(8 * kMaxContext);
        ninfer::Engine engine(dynamic);
        expect(engine.load_summary().vision_mode == ninfer::VisionMode::Dynamic,
               "the dynamic Vision Engine resolved another mode");
        expect(decide(engine, image_question, false).probabilities == packed.probabilities &&
                   decide(engine, repeat, false).probabilities == resident.probabilities,
               "question images under dynamic Vision differ from resident Vision");
    }
    auto narrow          = engine_options(weights, &pool);
    narrow.prefill_chunk = 128;
    ninfer::Engine engine(narrow);
    const ninfer::DecisionResult chunked = decide(engine, image_question, false);
    const float worst                    = max_difference(chunked, packed);
    std::cout << "question image long vs packed max |dp| " << worst << '\n';
    expect(packed.branch_passes == 1 && chunked.long_branch_chunks >= 2 && worst <= kPackingBar,
           "a long image branch moved beyond the bar from its packed pass");
}

int run(const char* weights, const char* decision) {
    std::vector<ninfer::TokenId> reference;
    {
        ninfer::Engine engine(engine_options(weights, nullptr));
        expect(!engine.load_summary().decisions_supported ||
                   engine.load_summary().lora_adapters.empty(),
               "a pool-free Engine lists adapters");
        try {
            static_cast<void>(
                engine.decide(engine.prepare_decision(mixed_decision(20, 1)), decider(false)));
            expect(false, "a decision ran without an adapter pool");
        } catch (const ninfer::RequestError& error) {
            expect(error.kind() == ninfer::RequestErrorKind::UnknownAdapter,
                   std::string("a pool-free decision failed with: ") + error.what());
        }
        reference = engine.generate(engine.prepare(chat_prompt()), greedy()).generated_token_ids;
        expect(reference.size() == kChatTokens, "the chat reference stopped early");
    }

    PoolDirectory pool("exercise");
    pool.add(kDeciderName, decision);
    const auto first_image = decision_image_after_chat(weights, pool, 5);
    expect(decision_image_after_chat(weights, pool, 11) == first_image,
           "preceding DSpark chat changed the decision image payload");
    {
        ninfer::Engine engine(engine_options(weights, &pool));
        verify_registration(engine);
        const ninfer::DecisionInput ringed = mixed_decision(100, 1);
        const ninfer::DecisionInput deep   = mixed_decision(330, 2);
        verify_cold_repeat(engine, ringed, "1k state");
        verify_cold_repeat(engine, deep, "4k state");
        verify_cold_repeat(engine, with_images(mixed_decision(60, 3)), "image state");
        verify_questions_are_independent(engine, ringed, "1k state");
        verify_questions_are_independent(engine, deep, "4k state");
        auto two_long = deep;
        two_long.questions.push_back(catalogue_question());
        verify_retained_state(engine, two_long, "4k state with two long branches");
        verify_retained_state(engine, with_images(mixed_decision(60, 9)), "image state");
        verify_prompt_cache_breakpoints(engine);
        const ninfer::DecisionInput questioned = question_image_decision(100, 13);
        verify_cold_repeat(engine, questioned, "question images");
        verify_questions_are_independent(engine, questioned, "question images");
        verify_retained_state(engine, question_image_decision(60, 9), "question images");
        verify_question_repeats_state_image(engine);
        verify_prefix_continuation(engine);
        verify_chat_is_unaffected(engine, reference);
        verify_adapter_kinds_do_not_cross(engine);
        verify_overflow(engine);
    }
    verify_long_image_branch(weights, pool);
    return failures == 0 ? 0 : 1;
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

} // namespace

int main() {
    const char* weights  = env_or_null("NINFER_INKLING2_MINI_WEIGHTS");
    const char* decision = env_or_null("NINFER_INKLING2_MINI_LORA_DECISION");
    if (weights == nullptr || decision == nullptr) {
        std::cout << "skip: NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_LORA_DECISION "
                     "are required\n";
        return kSkip;
    }
    try {
        if (run(weights, decision) != 0) { return 1; }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
