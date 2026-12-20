// Embeddings against the real Muse Glimmer 1.5 30B artifact and synthetic adapters.
//
// Engine-level contract of the embedding readout on the decision route: a repeated cold embedding
// is bit-identical; vectors are unit-norm at the requested Matryoshka width and a narrower width
// is the renormalized prefix of the full one; an item embedded alone, packed beside others, or as
// a long item over several chunks agrees within the packing bar; image items run through Vision;
// lanes retain nothing; queued requests with one adapter and instruction merge, each equal to its
// slice of the same items concatenated into one request, as do decisions; chat greedy output
// (plain and under DFlash-2) and decisions are unchanged beside embeddings; adapter kinds do not
// cross; cancellation releases the lane; over-limit items and widths are rejected.
//
// The pass width is 256 tokens, so the long item spans several chunks while short items pack.
//
// Needs NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_EMBEDDING_POOL, a directory
// holding embedding (a dense random rank-16 LoRA of sigma 0.003 with a seeded D = 4096 head),
// decision (a decision adapter) and strong (a generative adapter), all from
// tools.convert.muse_glimmer_1_5_30b.make_synthetic_lora and convert_lora; skips otherwise.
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
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr const char* kEmbedderName   = "embedder";
constexpr const char* kDeciderName    = "decider";
constexpr const char* kChatName       = "strong";
constexpr std::uint32_t kPrefillChunk = 256;
constexpr std::uint32_t kMaxContext   = 4096;
constexpr std::uint32_t kConcurrency  = 4;
constexpr std::uint32_t kChatTokens   = 16;
// Cosine bar between the same item computed in different branch packings or chunkings. A branch
// whose attention tiles fall differently rounds its BF16 residual differently, and Muse's
// per-token INT8 activations amplify that into flipped codes layer after layer, so two
// decompositions of one item sit apart by the floor of plain prefill: a cold prefill's unit
// vector sits at cosine 0.815-0.854 (min-median) from the FP32 oracle, and an item alone and
// packed reached 0.825 (tools/parity/muse_glimmer_1_5_30b/embedding.py gates the route on that
// floor). Through the synthetic head distinct tickets already sit at cosine 0.88, so the bar only
// catches gross failures; the bitwise checks hold for every head.
constexpr double kPackingBar = 0.7;
constexpr const char* kInstruction =
    "Given a customer support ticket, retrieve tickets about the same problem";

class PoolDirectory {
public:
    PoolDirectory() {
        root_ = std::filesystem::temp_directory_path() /
                ("ninfer_muse_embedding_pool_" + std::to_string(::getpid()));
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

    void add(const char* name, const std::filesystem::path& path) {
        std::filesystem::create_symlink(std::filesystem::absolute(path),
                                        root_ / (std::string(name) + ".lora.ninfer"));
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return root_; }

private:
    std::filesystem::path root_;
};

int fail(const std::string& message) {
    std::cerr << message << '\n';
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

ninfer::OwnedMedia picture(std::uint8_t color, std::uint32_t side) {
    ninfer::OwnedMedia media;
    media.media_type  = "image/bmp";
    media.source_name = "embedding-fixture.bmp";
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

ninfer::ContentPart text_part(std::string text) { return {.text = std::move(text)}; }

ninfer::ContentPart image_part(std::uint8_t color, std::uint32_t side) {
    return {.kind   = ninfer::ContentPartKind::Image,
            .image  = picture(color, side),
            .detail = ninfer::ImageDetail::High};
}

ninfer::EmbeddingItem text_item(std::string text) {
    return {.parts = {text_part(std::move(text))}};
}

// Five short tickets, then one about 600 tokens long.
std::vector<ninfer::EmbeddingItem> ticket_items() {
    std::vector<ninfer::EmbeddingItem> items;
    for (std::uint32_t seed = 0; seed < 5; ++seed) {
        items.push_back(text_item(ticket_text(3, seed)));
    }
    items.push_back(text_item(ticket_text(50, 9)));
    return items;
}

ninfer::EmbeddingInput tickets(std::string instruction = kInstruction) {
    return {.instruction = std::move(instruction), .items = ticket_items()};
}

ninfer::EmbeddingOptions embedder(std::uint32_t dimensions = 0) {
    return {.adapter = kEmbedderName, .dimensions = dimensions};
}

ninfer::EmbeddingResult embed(ninfer::Engine& engine, const ninfer::EmbeddingInput& input,
                              std::uint32_t dimensions = 0) {
    return engine.embed(engine.prepare_embedding(input), embedder(dimensions));
}

double cosine(const std::vector<float>& left, const std::vector<float>& right) {
    double dot = 0.0;
    double ll  = 0.0;
    double rr  = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        dot += static_cast<double>(left[i]) * right[i];
        ll += static_cast<double>(left[i]) * left[i];
        rr += static_cast<double>(right[i]) * right[i];
    }
    return dot / std::sqrt(ll * rr);
}

bool well_formed(const ninfer::EmbeddingResult& result, std::size_t items,
                 std::uint32_t dimensions) {
    if (result.embeddings.size() != items || result.dimensions != dimensions ||
        result.summary.items != items) {
        return false;
    }
    for (const std::vector<float>& vector : result.embeddings) {
        if (vector.size() != dimensions) { return false; }
        double norm = 0.0;
        for (const float value : vector) {
            if (!std::isfinite(value)) { return false; }
            norm += static_cast<double>(value) * value;
        }
        if (std::fabs(std::sqrt(norm) - 1.0) > 1e-5) { return false; }
    }
    return true;
}

double worst_cosine(const ninfer::EmbeddingResult& left, const ninfer::EmbeddingResult& right) {
    double worst = 1.0;
    for (std::size_t item = 0; item < left.embeddings.size(); ++item) {
        worst = std::min(worst, cosine(left.embeddings[item], right.embeddings[item]));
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

ninfer::DecisionInput ticket_decision() {
    return {.state     = {{.parts = {{.text = ticket_text(40, 1)}}}},
            .questions = {
                {.instructions = {{.text = "Which team should handle this?"}},
                 .options      = {"returns", "shipping", "billing"}},
                {.instructions = {{.text = "Is this urgent?"}}, .options = {"false", "true"}}}};
}

int verify_registration(const ninfer::Engine& engine, std::uint32_t& dim) {
    const ninfer::LoadSummary load = engine.load_summary();
    if (!load.embeddings_supported || !load.embedding_images_supported) {
        return fail("the Vision-enabled Muse target does not report text and image embeddings");
    }
    for (const ninfer::LoraAdapterInfo& adapter : load.lora_adapters) {
        if (adapter.name != kEmbedderName) { continue; }
        if (adapter.kind != ninfer::LoraAdapterKind::Embedding || adapter.embedding_dim == 0 ||
            adapter.matryoshka_dims.empty() ||
            adapter.matryoshka_dims.back() != adapter.embedding_dim) {
            return fail("the embedding adapter is not registered as one");
        }
        dim = adapter.embedding_dim;
        return 0;
    }
    return fail("the embedding adapter was not discovered");
}

// Cold embeddings share nothing but the weights, so the same request is the same arithmetic.
int verify_cold_repeat(ninfer::Engine& engine, std::uint32_t dim) {
    const ninfer::EmbeddingInput input  = tickets();
    const ninfer::RuntimeStats before   = engine.runtime_stats();
    const ninfer::EmbeddingResult first = embed(engine, input);
    const ninfer::EmbeddingResult again = embed(engine, input);
    const ninfer::RuntimeStats after    = engine.runtime_stats();
    if (!well_formed(first, input.items.size(), dim)) {
        return fail("a cold embedding returned malformed vectors");
    }
    if (first.item_passes < 1 || first.long_item_chunks < 2) {
        return fail("the tickets do not span packed passes and a long item");
    }
    if (first.embeddings != again.embeddings) {
        return fail("a repeated cold embedding is not bit-identical");
    }
    const std::uint64_t tokens = after.embedding_prefill_tokens - before.embedding_prefill_tokens;
    if (tokens != 2ULL * first.summary.input_tokens() ||
        after.computed_prefill_tokens - before.computed_prefill_tokens != tokens ||
        after.decision_prefill_tokens != before.decision_prefill_tokens) {
        return fail("embedding prefill was not counted as embedding prefill");
    }
    std::cout << "embedding: " << first.summary.input_tokens() << " tokens, " << first.item_passes
              << " passes, " << first.long_item_chunks << " long chunks, "
              << first.timings.execution_seconds << " s\n";
    return 0;
}

// A narrower width is the renormalized prefix of the full vector.
int verify_matryoshka(ninfer::Engine& engine, std::uint32_t dim) {
    const ninfer::EmbeddingInput input = tickets();
    const ninfer::EmbeddingResult full = embed(engine, input);
    for (const std::uint32_t width : {64U, 256U}) {
        if (width >= dim) { continue; }
        const ninfer::EmbeddingResult narrow = embed(engine, input, width);
        if (!well_formed(narrow, input.items.size(), width)) {
            return fail("a Matryoshka embedding returned malformed vectors");
        }
        for (std::size_t item = 0; item < input.items.size(); ++item) {
            double norm = 0.0;
            for (std::uint32_t i = 0; i < width; ++i) {
                norm += static_cast<double>(full.embeddings[item][i]) * full.embeddings[item][i];
            }
            norm = std::sqrt(norm);
            for (std::uint32_t i = 0; i < width; ++i) {
                if (std::fabs(full.embeddings[item][i] / norm - narrow.embeddings[item][i]) >
                    1e-5) {
                    return fail("width " + std::to_string(width) +
                                " is not the renormalized prefix of the full vector");
                }
            }
        }
    }
    for (const std::uint32_t width : {32U, dim + 1U}) {
        try {
            static_cast<void>(embed(engine, input, width));
            return fail("width " + std::to_string(width) + " was accepted");
        } catch (const std::invalid_argument&) {}
    }
    return 0;
}

// Each item alone against the batch.
int verify_alone_vs_packed(ninfer::Engine& engine, ninfer::EmbeddingResult& batch) {
    const ninfer::EmbeddingInput input = tickets();
    batch                              = embed(engine, input);
    double worst                       = 1.0;
    for (std::size_t item = 0; item < input.items.size(); ++item) {
        const ninfer::EmbeddingResult alone =
            embed(engine, {.instruction = kInstruction, .items = {input.items[item]}});
        worst = std::min(worst, cosine(alone.embeddings[0], batch.embeddings[item]));
    }
    std::cout << "alone vs packed worst cosine " << worst << '\n';
    if (worst < kPackingBar) { return fail("an item alone moved beyond the bar from its batch"); }
    return 0;
}

// At 1024 columns the long item packs into one pass beside the short ones.
int verify_long_vs_packed(ninfer::Engine& wider, const ninfer::EmbeddingResult& batch) {
    const ninfer::EmbeddingResult packed = embed(wider, tickets());
    const double worst                   = worst_cosine(packed, batch);
    std::cout << "long vs packed worst cosine " << worst << '\n';
    if (packed.long_item_chunks != 0 || worst < kPackingBar) {
        return fail("the long item packed into one pass moved beyond the bar");
    }
    return 0;
}

struct MergeCase {
    ninfer::EmbeddingInput input;
    std::uint32_t dimensions = 0;
};

// Four requests under one instruction, of different sizes and widths.
std::vector<MergeCase> merge_cases() {
    const std::vector<ninfer::EmbeddingItem> items = ticket_items();
    const auto pick = [&](std::initializer_list<std::size_t> indices) {
        ninfer::EmbeddingInput input{.instruction = kInstruction};
        for (const std::size_t index : indices) { input.items.push_back(items[index]); }
        return input;
    };
    return {{pick({0, 1}), 0}, {pick({2, 3}), 256}, {pick({4, 5}), 0}, {pick({0}), 64}};
}

// The merged lane appends each member's items after the head's, in queue order, and runs them at
// the widest member width; the same items concatenated into one request under that width pack
// into the same passes.
ninfer::EmbeddingInput concatenated(const std::vector<ninfer::EmbeddingInput>& inputs) {
    ninfer::EmbeddingInput all{.instruction = inputs.front().instruction};
    for (const ninfer::EmbeddingInput& input : inputs) {
        all.items.insert(all.items.end(), input.items.begin(), input.items.end());
    }
    return all;
}

// A member's vectors against its slice of the concatenated full-width request: bit-identical at
// full width, and at a narrower width the renormalized prefix up to the host normalization's FP32
// rounding.
bool matches_slice(const ninfer::EmbeddingResult& member, const ninfer::EmbeddingResult& all,
                   std::size_t first) {
    for (std::size_t item = 0; item < member.embeddings.size(); ++item) {
        const std::vector<float>& full  = all.embeddings[first + item];
        const std::vector<float>& value = member.embeddings[item];
        if (value.size() == full.size()) {
            if (value != full) { return false; }
            continue;
        }
        double norm = 0.0;
        for (std::size_t i = 0; i < value.size(); ++i) {
            norm += static_cast<double>(full[i]) * full[i];
        }
        norm = std::sqrt(norm);
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (std::fabs(full[i] / norm - value[i]) > 1e-6) { return false; }
        }
    }
    return true;
}

// Concurrent requests with one adapter and instruction merge into one lane. Each gets its own
// items at its own width with its own usage, equal to its slice of the same items concatenated
// into one request; a request under another instruction stays separate; a cancelled member,
// whose rows are still computed and discarded, leaves the others intact.
int verify_merging(ninfer::Engine& engine) {
    const std::vector<MergeCase> cases = merge_cases();
    std::vector<ninfer::EmbeddingInput> inputs;
    std::vector<ninfer::EmbeddingResult> alone;
    for (const MergeCase& entry : cases) {
        inputs.push_back(entry.input);
        alone.push_back(embed(engine, entry.input, entry.dimensions));
    }
    const ninfer::EmbeddingResult all         = embed(engine, concatenated(inputs));
    const ninfer::EmbeddingResult other_alone = embed(engine, tickets(""));

    const auto submit = [&](const ninfer::EmbeddingInput& input, std::uint32_t dimensions) {
        return engine.submit_embedding(engine.prepare_embedding(input), embedder(dimensions));
    };
    const ninfer::RuntimeStats before = engine.runtime_stats();
    std::vector<ninfer::EmbeddingHandle> handles;
    for (const MergeCase& entry : cases) {
        handles.push_back(submit(entry.input, entry.dimensions));
    }
    ninfer::EmbeddingHandle other = submit(tickets(""), 0);
    std::size_t first             = 0;
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const ninfer::EmbeddingResult merged = handles[index].wait();
        const std::uint32_t width =
            cases[index].dimensions != 0 ? cases[index].dimensions : alone[index].dimensions;
        if (!well_formed(merged, cases[index].input.items.size(), width) ||
            merged.summary.input_tokens() != alone[index].summary.input_tokens() ||
            merged.summary.items != alone[index].summary.items) {
            return fail("merged request " + std::to_string(index) +
                        " lost its own items, width or usage");
        }
        if (!matches_slice(merged, all, first)) {
            return fail("merged request " + std::to_string(index) +
                        " differs from its slice of the concatenated request");
        }
        first += cases[index].input.items.size();
    }
    const ninfer::EmbeddingResult other_merged = other.wait();
    const ninfer::RuntimeStats after           = engine.runtime_stats();
    if (after.merged_requests - before.merged_requests != cases.size() - 1 ||
        after.merge_batches - before.merge_batches != 1) {
        return fail("the concurrent requests did not merge into one");
    }
    if (other_merged.embeddings != other_alone.embeddings) {
        return fail("a request under another instruction was merged");
    }

    // Cancel a member, then the lane's own request, once the merged lane is computing. Each
    // request spans a few passes, so the merged one has boundaries to cancel at.
    std::vector<ninfer::EmbeddingInput> long_inputs(cases.size());
    for (std::size_t index = 0; index < long_inputs.size(); ++index) {
        long_inputs[index].instruction = kInstruction;
        for (std::uint32_t item = 0; item < 12; ++item) {
            long_inputs[index].items.push_back(
                text_item(ticket_text(12, static_cast<std::uint32_t>(100 * index + item))));
        }
    }
    const ninfer::EmbeddingResult long_all = embed(engine, concatenated(long_inputs));
    for (const std::size_t victim : {std::size_t{2}, std::size_t{0}}) {
        const auto processed = engine.runtime_stats().embedding_prefill_tokens;
        const auto merged    = engine.runtime_stats().merged_requests;
        handles.clear();
        for (const ninfer::EmbeddingInput& input : long_inputs) {
            handles.push_back(submit(input, 0));
        }
        try {
            static_cast<void>(handles[victim].wait(ninfer::CancellationView(
                [&] { return engine.runtime_stats().embedding_prefill_tokens > processed; })));
            return fail("a cancelled merged request completed");
        } catch (const ninfer::RequestError& error) {
            if (error.kind() != ninfer::RequestErrorKind::Cancelled) {
                return fail(std::string("a cancelled merged request failed with: ") + error.what());
            }
        }
        for (std::size_t index = 0; index < long_inputs.size(); ++index) {
            if (index == victim) { continue; }
            if (!matches_slice(handles[index].wait(), long_all, 12 * index)) {
                return fail("a merged request moved after another member was cancelled");
            }
        }
        if (engine.runtime_stats().merged_requests - merged != long_inputs.size() - 1) {
            return fail("the cancellation case did not merge");
        }
    }
    return 0;
}

// Decisions on one state merge; each keeps its own questions and usage, and its probabilities are
// bit-identical to its questions in one decision holding both requests' questions in queue order.
int verify_decision_merging(ninfer::Engine& engine) {
    ninfer::DecisionInput first  = ticket_decision();
    ninfer::DecisionInput second = ticket_decision();
    second.questions = {{.instructions = {{.text = "Did the customer ask for a refund?"}},
                         .options      = {"no", "yes"}}};
    ninfer::DecisionInput both   = first;
    both.questions.insert(both.questions.end(), second.questions.begin(), second.questions.end());
    const ninfer::DecisionOptions options{.adapter = kDeciderName, .allow_prefix_reuse = false};
    const ninfer::DecisionResult first_alone =
        engine.decide(engine.prepare_decision(first), options);
    const ninfer::DecisionResult second_alone =
        engine.decide(engine.prepare_decision(second), options);
    const ninfer::DecisionResult all  = engine.decide(engine.prepare_decision(both), options);
    const ninfer::RuntimeStats before = engine.runtime_stats();
    ninfer::DecisionHandle a = engine.submit_decision(engine.prepare_decision(first), options);
    ninfer::DecisionHandle b = engine.submit_decision(engine.prepare_decision(second), options);
    const ninfer::DecisionResult first_merged  = a.wait();
    const ninfer::DecisionResult second_merged = b.wait();
    if (engine.runtime_stats().merged_requests - before.merged_requests != 1) {
        return fail("two decisions on one state did not merge");
    }
    std::size_t question = 0;
    for (const auto& [merged, single] :
         {std::pair{&first_merged, &first_alone}, std::pair{&second_merged, &second_alone}}) {
        if (merged->probabilities.size() != single->probabilities.size() ||
            merged->summary.input_tokens() != single->summary.input_tokens()) {
            return fail("a merged decision lost its own questions or usage");
        }
        for (const std::vector<float>& probabilities : merged->probabilities) {
            if (probabilities != all.probabilities[question++]) {
                return fail("a merged decision differs from its questions decided together");
            }
        }
    }
    return 0;
}

// A second engine: 1024-column passes and admission merging with a window wide enough that
// concurrent submissions always meet.
int verify_wider_engine(ninfer::EngineOptions options, const ninfer::EmbeddingResult& batch) {
    options.vision_mode        = ninfer::VisionMode::Off;
    options.prefill_chunk      = 1024;
    options.merging.max_tokens = 16384;
    options.merging.window_us  = 200000;
    ninfer::Engine wider(options);
    if (const int result = verify_long_vs_packed(wider, batch); result != 0) { return result; }
    if (const int result = verify_merging(wider); result != 0) { return result; }
    return verify_decision_merging(wider);
}

// The instruction is the state: an empty one omits the system turn and moves every vector.
int verify_instruction(ninfer::Engine& engine) {
    const ninfer::EmbeddingResult with  = embed(engine, tickets());
    const ninfer::EmbeddingResult plain = embed(engine, tickets(""));
    if (plain.summary.state_tokens >= with.summary.state_tokens ||
        plain.summary.item_tokens != with.summary.item_tokens) {
        return fail("an empty instruction did not drop the system turn alone");
    }
    if (worst_cosine(with, plain) > 0.9999) {
        return fail("the instruction did not reach the item vectors");
    }
    return 0;
}

int verify_images(ninfer::Engine& engine, std::uint32_t dim) {
    const ninfer::EmbeddingInput input{
        .instruction = kInstruction,
        .items       = {{.parts = {image_part(70, 448)}},
                        {.parts = {text_part("A photo of a checkerboard. "), image_part(190, 224)}},
                        text_item(ticket_text(3, 2)),
                        {.parts = {image_part(70, 448)}}}};
    const ninfer::EmbeddingResult first = embed(engine, input);
    const ninfer::EmbeddingResult again = embed(engine, input);
    if (!well_formed(first, input.items.size(), dim) || first.summary.images != 3 ||
        first.summary.encoded_images != 2 || first.timings.vision_seconds <= 0.0) {
        return fail("an image embedding is malformed or misreports its images");
    }
    if (first.embeddings != again.embeddings) {
        return fail("a repeated cold image embedding is not bit-identical");
    }
    if (cosine(first.embeddings[0], first.embeddings[3]) < kPackingBar) {
        return fail("the same image item embedded twice in one request disagrees");
    }
    const ninfer::EmbeddingResult alone =
        embed(engine, {.instruction = kInstruction, .items = {input.items[1]}});
    if (cosine(alone.embeddings[0], first.embeddings[1]) < kPackingBar) {
        return fail("an image item alone moved beyond the bar from its batch");
    }
    return 0;
}

int verify_lanes_retain_nothing(ninfer::Engine& engine) {
    const ninfer::EmbeddingResult result = embed(engine, tickets());
    if (result.slot < 0 || result.adapter != kEmbedderName) {
        return fail("an embedding does not report its lane and adapter");
    }
    for (const ninfer::SlotState& lane : engine.slot_states()) {
        if (lane.work == ninfer::SlotWork::Embedding ||
            (lane.retained && !lane.processing && lane.adapter == kEmbedderName)) {
            return fail("a lane retained an embedding");
        }
    }
    return 0;
}

// Embeddings are eager prefill-only lanes beside graphed chat (and its DFlash drafts on the third
// Engine); neither side's arithmetic may change.
int verify_chat_is_independent(ninfer::Engine& engine) {
    const std::vector<ninfer::TokenId> chat_alone =
        engine.generate(engine.prepare(chat_prompt()), greedy(kChatTokens, std::nullopt))
            .generated_token_ids;
    const ninfer::EmbeddingResult alone = embed(engine, tickets());
    ninfer::EmbeddingHandle first =
        engine.submit_embedding(engine.prepare_embedding(tickets()), embedder());
    ninfer::GenerationHandle chat =
        engine.submit(engine.prepare(chat_prompt()), greedy(kChatTokens, std::nullopt));
    ninfer::EmbeddingHandle second =
        engine.submit_embedding(engine.prepare_embedding(tickets()), embedder());
    if (chat.wait().generated_token_ids != chat_alone) {
        return fail("chat greedy output changed while embeddings ran beside it");
    }
    if (first.wait().embeddings != alone.embeddings ||
        second.wait().embeddings != alone.embeddings) {
        return fail("an embedding changed while it ran beside chat");
    }
    return 0;
}

// A third engine decodes chat under DFlash-2 with three draft tokens beside embeddings, which
// never draft.
int verify_dflash_engine(ninfer::EngineOptions options) {
    options.vision_mode              = ninfer::VisionMode::Off;
    options.speculative.backend      = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens = 3;
    ninfer::Engine engine(options);
    return verify_chat_is_independent(engine);
}

int verify_cancellation(ninfer::Engine& engine) {
    ninfer::EmbeddingInput big{.instruction = kInstruction};
    for (std::uint32_t seed = 0; seed < 64; ++seed) {
        big.items.push_back(text_item(ticket_text(20, seed)));
    }
    const auto processed = engine.runtime_stats().embedding_prefill_tokens;
    ninfer::EmbeddingHandle cancelled =
        engine.submit_embedding(engine.prepare_embedding(big), embedder());
    try {
        static_cast<void>(cancelled.wait(ninfer::CancellationView(
            [&] { return engine.runtime_stats().embedding_prefill_tokens > processed; })));
        return fail("a cancelled embedding completed");
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::Cancelled) {
            return fail(std::string("a cancelled embedding failed with: ") + error.what());
        }
    }
    const ninfer::EmbeddingResult expected = embed(engine, tickets());
    std::vector<ninfer::EmbeddingHandle> handles;
    for (std::uint32_t lane = 0; lane < kConcurrency; ++lane) {
        handles.push_back(engine.submit_embedding(engine.prepare_embedding(tickets()), embedder()));
    }
    for (ninfer::EmbeddingHandle& handle : handles) {
        if (handle.wait().embeddings != expected.embeddings) {
            return fail("an embedding after a cancellation does not match the same one alone");
        }
    }
    return 0;
}

template <class Call>
ninfer::RequestErrorKind rejection(Call&& call) {
    try {
        call();
    } catch (const ninfer::RequestError& error) { return error.kind(); }
    return ninfer::RequestErrorKind::Unavailable;
}

int verify_kinds_and_limits(ninfer::Engine& engine) {
    if (rejection([&] {
            static_cast<void>(
                engine.submit(engine.prepare(chat_prompt()), greedy(4, kEmbedderName)));
        }) != ninfer::RequestErrorKind::UnknownAdapter) {
        return fail("chat accepted an embedding adapter");
    }
    if (rejection([&] {
            static_cast<void>(engine.submit_decision(engine.prepare_decision(ticket_decision()),
                                                     {.adapter = kEmbedderName}));
        }) != ninfer::RequestErrorKind::UnknownAdapter) {
        return fail("a decision accepted an embedding adapter");
    }
    for (const char* name : {kDeciderName, kChatName, "missing"}) {
        if (rejection([&] {
                static_cast<void>(engine.submit_embedding(engine.prepare_embedding(tickets()),
                                                          {.adapter = name}));
            }) != ninfer::RequestErrorKind::UnknownAdapter) {
            return fail(std::string("an embedding accepted adapter ") + name);
        }
    }
    try {
        static_cast<void>(engine.submit_embedding(
            engine.prepare_embedding(
                {.instruction = kInstruction, .items = {text_item(ticket_text(900, 3))}}),
            embedder()));
        return fail("an item longer than the adapter's max_item_tokens was submitted");
    } catch (const ninfer::DecisionInputError&) {}
    return 0;
}

// A decision computed cold is the same before and after embeddings shared its pool and slots.
int verify_decisions_unchanged(ninfer::Engine& engine) {
    const auto decide = [&] {
        return engine
            .decide(engine.prepare_decision(ticket_decision()),
                    {.adapter = kDeciderName, .allow_prefix_reuse = false})
            .probabilities;
    };
    const std::vector<std::vector<float>> before = decide();
    static_cast<void>(embed(engine, tickets()));
    if (decide() != before) { return fail("a decision changed after an embedding ran"); }
    return 0;
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

int exercise(const char* artifact, const std::filesystem::path& adapters) {
    PoolDirectory pool;
    pool.add(kEmbedderName, adapters / "embedding.lora.ninfer");
    pool.add(kDeciderName, adapters / "decision.lora.ninfer");
    pool.add(kChatName, adapters / "strong.lora.ninfer");

    ninfer::EngineOptions options;
    options.artifact_path     = artifact;
    options.max_context       = kMaxContext;
    options.kv_capacity       = ninfer::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.kv_cache          = ninfer::KvCacheStorage::BFloat16;
    options.prefill_chunk     = kPrefillChunk;
    options.max_concurrency   = kConcurrency;
    options.lora.directory    = pool.path();
    options.lora.slots        = 2;
    options.vision_mode       = ninfer::VisionMode::On;
    options.vision_max_tokens = 1024;
    // Packing comparisons below are bitwise; merging is exercised by verify_wider_engine.
    options.merging.max_tokens = 0;

    ninfer::EmbeddingResult batch;
    {
        ninfer::Engine engine(options);
        std::uint32_t dim = 0;
        if (const int result = verify_registration(engine, dim); result != 0) { return result; }
        if (const int result = verify_cold_repeat(engine, dim); result != 0) { return result; }
        if (const int result = verify_matryoshka(engine, dim); result != 0) { return result; }
        if (const int result = verify_instruction(engine); result != 0) { return result; }
        if (const int result = verify_alone_vs_packed(engine, batch); result != 0) {
            return result;
        }
        if (const int result = verify_images(engine, dim); result != 0) { return result; }
        if (const int result = verify_lanes_retain_nothing(engine); result != 0) { return result; }
        if (const int result = verify_chat_is_independent(engine); result != 0) { return result; }
        if (const int result = verify_cancellation(engine); result != 0) { return result; }
        if (const int result = verify_kinds_and_limits(engine); result != 0) { return result; }
        if (const int result = verify_decisions_unchanged(engine); result != 0) { return result; }
    }
    if (const int result = verify_wider_engine(options, batch); result != 0) { return result; }
    return verify_dflash_engine(options);
}

} // namespace

int main() {
    const char* artifact = env_or_null("NINFER_MUSE_GLIMMER_WEIGHTS");
    const char* adapters = env_or_null("NINFER_MUSE_GLIMMER_LORA_EMBEDDING_POOL");
    if (artifact == nullptr || adapters == nullptr) {
        std::cout
            << "skip: NINFER_MUSE_GLIMMER_WEIGHTS and NINFER_MUSE_GLIMMER_LORA_EMBEDDING_POOL "
               "are required\n";
        return 77;
    }
    try {
        if (const int result = exercise(artifact, adapters); result != 0) { return result; }
    } catch (const std::exception& error) { return fail(error.what()); }
    std::cout << "ok\n";
    return 0;
}
