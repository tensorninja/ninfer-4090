// Runtime LoRA on the real Inkling 2 Mini artifact through the public Engine.
//
// Four Engines share one set of greedy references:
//   - no pool: the base tokens every adapter-free request must reproduce bitwise;
//   - a zero (B = 0), an attention-only, an expert-only and an attention+experts adapter at two
//     slots: the zero adapter is the base, each other adapter moves the output on its own sites,
//     a mixed batch of base and two adapters reproduces every row's solo run, and retained lanes,
//     L2 images and slot snapshots never continue a state produced under other weights;
//   - DSpark with the same adapters: the drafter proposes from the base weights and the adapted
//     target verifies, so the greedy tokens equal the non-speculative ones;
//   - one slot for three adapters: every request restages the slot and reproduces its tokens.
//
// Needs NINFER_INKLING2_MINI_WEIGHTS, the generative rank-16 adapters
// NINFER_INKLING2_MINI_LORA_{ZERO,ATTN,MOE,ALL} and about 22 GB of free device memory; skips
// otherwise.
#include "ninfer/engine.h"

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int kSkip = 77;

constexpr const char* kAll       = "all";
constexpr const char* kAttention = "attention";
constexpr const char* kMoe       = "moe";
constexpr const char* kZero      = "zero";

constexpr std::uint32_t kTokens       = 32;
constexpr std::uint32_t kDSparkDrafts = 3;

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
        root_ = std::filesystem::temp_directory_path() /
                ("ninfer_inkling_lora_" + std::string(label) + "_" + std::to_string(::getpid()));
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

struct Fixtures {
    const char* weights;
    const char* zero;
    const char* attention;
    const char* moe;
    const char* all;
};

ninfer::EngineOptions engine_options(const Fixtures& fixtures, const PoolDirectory* pool,
                                     std::uint32_t slots, bool dspark) {
    ninfer::EngineOptions options;
    options.artifact_path            = fixtures.weights;
    options.max_context              = 4096;
    options.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(8192);
    options.max_concurrency          = 3;
    options.prefill_chunk            = 1024;
    options.kv_cache                 = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;
    options.continuation_cache.tiers = ninfer::ContinuationCacheTiers::L1L2;
    options.continuation_cache.l2_capacity_mib = 1024;
    options.use_cuda_graph                     = true;
    if (pool != nullptr) {
        options.lora.directory = pool->path();
        options.lora.slots     = slots;
    }
    if (dspark) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
        options.speculative.draft_tokens = kDSparkDrafts;
    }
    return options;
}

ninfer::PromptInput chat(const std::string& text) {
    ninfer::ChatMessage message;
    message.role = "user";
    message.parts.push_back(ninfer::MessagePart{.text = text});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

const std::string kQuestion = "Explain in two sentences why the sky is blue.";

// "What is the capital of France?" under the chat template (the oracle fixtures' prompt).
const std::vector<ninfer::TokenId> kPrompt{200002, 200004, 34182,  279,    154554, 150628, 25,
                                           220,    15,     200010, 200000, 200004, 1775,   149884,
                                           149876, 151451, 149879, 151194, 30,     200010};

// A raw-token prompt no other check prefills: the oracle prompt with a filler run of its own.
std::vector<ninfer::TokenId> unique_prompt(int seed) {
    std::vector<ninfer::TokenId> ids(kPrompt.begin(), kPrompt.begin() + 9);
    for (int i = 0; i < 24; ++i) { ids.push_back(1000 + seed * 997 + i * 13); }
    ids.insert(ids.end(), kPrompt.begin() + 9, kPrompt.end());
    return ids;
}

ninfer::RequestOptions greedy(std::uint32_t outputs, std::optional<std::string> adapter,
                              bool reuse = false) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.adapter                 = std::move(adapter);
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

std::vector<ninfer::TokenId> run(ninfer::Engine& engine, std::uint32_t outputs,
                                 std::optional<std::string> adapter) {
    return engine.generate(engine.prepare(chat(kQuestion)), greedy(outputs, std::move(adapter)))
        .generated_token_ids;
}

std::size_t differing(const std::vector<ninfer::TokenId>& a,
                      const std::vector<ninfer::TokenId>& b) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        count += a[i] != b[i] ? 1 : 0;
    }
    return count;
}

// Greedy references of the adapter-bearing Engine without speculation.
struct References {
    std::vector<ninfer::TokenId> base;
    std::vector<ninfer::TokenId> attention;
    std::vector<ninfer::TokenId> moe;
    std::vector<ninfer::TokenId> all;
};

void erase_all(ninfer::Engine& engine) {
    for (std::uint32_t lane = 0; lane < 3; ++lane) { (void)engine.erase_slot(lane); }
}

// Base, attention and attention+experts rows in one compact batch. The staggered lengths retire
// the base row first, so the surviving rows sit at lanes that are not their row indices.
void mixed_batch(ninfer::Engine& engine, const References& solo, const std::string& label) {
    struct Arm {
        std::optional<std::string> adapter;
        std::uint32_t outputs;
        const std::vector<ninfer::TokenId>* reference;
    };

    const std::vector<Arm> arms{{std::nullopt, 6, &solo.base},
                                {kAttention, kTokens, &solo.attention},
                                {kAll, 14, &solo.all}};
    std::vector<ninfer::GenerationHandle> handles;
    for (const Arm& arm : arms) {
        handles.push_back(
            engine.submit(engine.prepare(chat(kQuestion)), greedy(arm.outputs, arm.adapter),
                          std::chrono::steady_clock::now() + std::chrono::minutes(5)));
    }
    std::vector<ninfer::GenerationResult> results(arms.size());
    std::vector<std::thread> waiters;
    for (std::size_t row = 0; row < arms.size(); ++row) {
        waiters.emplace_back([&, row] { results[row] = handles[row].wait(); });
    }
    for (std::thread& waiter : waiters) { waiter.join(); }
    for (std::size_t row = 0; row < arms.size(); ++row) {
        const std::vector<ninfer::TokenId>& reference = *arms[row].reference;
        const std::vector<ninfer::TokenId> expected(reference.begin(),
                                                    reference.begin() + arms[row].outputs);
        expect(results[row].generated_token_ids == expected,
               label + ": mixed-batch row " + std::to_string(row) + " differs from its solo run");
    }
}

// A first turn retained under `adapter`, and the next prompt, which repeats its whole ledger so a
// same-adapter continuation appends at the lane's frontier.
struct Turn {
    std::vector<ninfer::TokenId> prompt;
    std::vector<ninfer::TokenId> next;
    std::uint32_t frontier = 0;
    std::int32_t slot      = -1;
};

constexpr std::uint32_t kTurnTokens = 8;

Turn first_turn(ninfer::Engine& engine, int seed, const std::optional<std::string>& adapter) {
    Turn turn;
    turn.prompt                           = unique_prompt(seed);
    const ninfer::GenerationResult result = engine.generate(
        engine.prepare_tokens(turn.prompt, true), greedy(kTurnTokens, adapter, true));
    turn.slot = result.slot;
    turn.next = turn.prompt;
    turn.next.insert(turn.next.end(), result.generated_token_ids.begin(),
                     result.generated_token_ids.end());
    turn.next.insert(turn.next.end(), kPrompt.begin() + 10, kPrompt.end());
    turn.frontier = static_cast<std::uint32_t>(turn.prompt.size() + kTurnTokens - 1);
    return turn;
}

ninfer::GenerationResult next_turn(ninfer::Engine& engine, const Turn& turn,
                                   const std::optional<std::string>& adapter) {
    return engine.generate(engine.prepare_tokens(turn.next, true), greedy(4, adapter, true));
}

// A retained lane encodes the weights that produced it: another adapter prefills from scratch,
// and the producing adapter still continues the lane at its frontier afterwards.
void retained_lane_scope(ninfer::Engine& engine, int seed,
                         const std::optional<std::string>& producer,
                         const std::optional<std::string>& consumer, const std::string& label) {
    const Turn turn                        = first_turn(engine, seed, producer);
    const ninfer::GenerationResult crossed = next_turn(engine, turn, consumer);
    expect(crossed.reused_prompt_tokens == 0,
           label + ": reused " + std::to_string(crossed.reused_prompt_tokens) +
               " tokens of a state produced under other weights");
    const ninfer::GenerationResult same = next_turn(engine, turn, producer);
    expect(same.prefix_reuse_path == ninfer::PrefixReusePath::AppendAtFrontier &&
               same.reused_prompt_tokens == turn.frontier,
           label + ": the producing adapter did not continue its lane at the frontier");
    std::cout << "  " << label << ": crossing reused " << crossed.reused_prompt_tokens
              << ", same adapter " << same.reused_prompt_tokens << " of " << turn.frontier << '\n';
    erase_all(engine);
}

// An L2 image carries its adapter: after every lane is dropped, only the producing adapter
// restores the turn checkpoint a chat turn publishes. The next turn re-renders the first answer
// without its reasoning, so it continues from that checkpoint at the first prompt's end. Every
// chat prompt shares the template's leading block, which each adapter publishes for itself, so a
// crossing request may reuse that block but never the checkpoint.
void l2_scope(ninfer::Engine& engine) {
    const std::string question = "Name three prime numbers greater than one hundred.";
    const ninfer::GenerationResult first =
        engine.generate(engine.prepare(chat(question)), greedy(4, kAttention, true));
    const std::uint32_t checkpoint = first.prompt.prompt_tokens;
    const auto next_turn_input     = [&] {
        ninfer::PromptInput input = chat(question);
        ninfer::ChatMessage answer;
        answer.role = "assistant";
        answer.parts.push_back(ninfer::MessagePart{.text = "101, 103 and 107."});
        input.messages.push_back(std::move(answer));
        ninfer::ChatMessage follow_up;
        follow_up.role = "user";
        follow_up.parts.push_back(ninfer::MessagePart{.text = "And three more?"});
        input.messages.push_back(std::move(follow_up));
        return input;
    };
    erase_all(engine);
    const ninfer::GenerationResult crossed =
        engine.generate(engine.prepare(next_turn_input()), greedy(4, std::nullopt, true));
    expect(crossed.reused_prompt_tokens < checkpoint,
           "L2: a base request restored a checkpoint produced under an adapter");
    erase_all(engine);
    const ninfer::GenerationResult same =
        engine.generate(engine.prepare(next_turn_input()), greedy(4, kAttention, true));
    expect(same.continuation.source == ninfer::ContinuationSource::L2 &&
               same.reused_prompt_tokens == checkpoint,
           "L2: the producing adapter did not restore its own checkpoint");
    std::cout << "  L2: crossing reused " << crossed.reused_prompt_tokens << ", same adapter "
              << same.reused_prompt_tokens << " from "
              << ninfer::continuation_source_name(same.continuation.source) << '\n';
    erase_all(engine);
}

// A slot snapshot carries its adapter into a lane whose last request was base.
void snapshot_scope(ninfer::Engine& engine) {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("ninfer_inkling_lora_slot_" + std::to_string(::getpid()) + ".bin");
    const Turn turn = first_turn(engine, 5, kAll);
    expect(turn.slot >= 0, "snapshot: the adapter request retained no lane");
    if (turn.slot < 0) { return; }
    (void)engine.save_slot(static_cast<std::uint32_t>(turn.slot), path.string());
    erase_all(engine);
    const ninfer::GenerationResult other = engine.generate(
        engine.prepare_tokens(unique_prompt(6), true), greedy(4, std::nullopt, true));
    const auto lane = static_cast<std::uint32_t>(other.slot);
    (void)engine.restore_slot(lane, path.string());
    std::filesystem::remove(path);
    const ninfer::GenerationResult crossed = next_turn(engine, turn, std::nullopt);
    expect(crossed.reused_prompt_tokens == 0,
           "snapshot: a base request continued a lane restored under an adapter");
    const ninfer::GenerationResult same = next_turn(engine, turn, kAll);
    expect(same.continuation.source == ninfer::ContinuationSource::L1 &&
               same.reused_prompt_tokens == turn.frontier,
           "snapshot: the restored lane lost its adapter identity");
    std::cout << "  snapshot: restored lane " << lane << " reused " << same.reused_prompt_tokens
              << " of " << turn.frontier << " under its adapter, base reused "
              << crossed.reused_prompt_tokens << '\n';
    erase_all(engine);
}

std::vector<ninfer::TokenId> base_reference(const Fixtures& fixtures) {
    ninfer::Engine engine(engine_options(fixtures, nullptr, 0, false));
    expect(engine.load_summary().lora_adapters.empty(), "a pool-free Engine reports adapters");
    return run(engine, kTokens, std::nullopt);
}

void add_adapters(PoolDirectory& pool, const Fixtures& fixtures) {
    pool.add(kAll, fixtures.all).add(kAttention, fixtures.attention).add(kMoe, fixtures.moe);
}

References routed(const Fixtures& fixtures, const std::vector<ninfer::TokenId>& base) {
    PoolDirectory pool("routed");
    add_adapters(pool, fixtures);
    pool.add(kZero, fixtures.zero);
    ninfer::Engine engine(engine_options(fixtures, &pool, 2, false));
    const ninfer::LoadSummary& load = engine.load_summary();
    expect(load.lora_adapters.size() == 4 && load.lora_adapters[0].name == kAll &&
               load.lora_adapters[1].name == kAttention && load.lora_adapters[2].name == kMoe &&
               load.lora_adapters[3].name == kZero,
           "the pool is not the four fixtures in file-name order");
    expect(load.lora_slots == 2 && load.lora_rank == 16, "the bank is not two rank-16 slots");
    std::cout << "  bank: " << load.lora_slots << " slots, " << load.lora_device_bytes
              << " device bytes\n";

    References refs{.base      = run(engine, kTokens, std::nullopt),
                    .attention = run(engine, kTokens, kAttention),
                    .moe       = run(engine, kTokens, kMoe),
                    .all       = run(engine, kTokens, kAll)};
    std::cout << "  differing tokens of " << kTokens << ": attention "
              << differing(refs.attention, base) << ", experts " << differing(refs.moe, base)
              << ", both " << differing(refs.all, base) << " vs base; both vs attention "
              << differing(refs.all, refs.attention) << '\n';
    expect(refs.base == base, "a base request in a pooled Engine differs from the pool-free one");
    expect(run(engine, kTokens, kZero) == base, "the zero adapter is not the base");
    expect(run(engine, kTokens, std::nullopt) == base, "an adapter leaked into a base request");
    expect(refs.attention != base, "the attention adapter did not change the output");
    expect(refs.moe != base, "the expert-only adapter did not change the output");
    expect(refs.all != base && refs.all != refs.attention && refs.all != refs.moe,
           "the attention+experts adapter is not distinct from its parts");

    mixed_batch(engine, refs, "routed");
    retained_lane_scope(engine, 1, kAttention, std::nullopt, "adapter lane -> base");
    retained_lane_scope(engine, 2, std::nullopt, kAll, "base lane -> adapter");
    retained_lane_scope(engine, 3, kAttention, kAll, "adapter lane -> other adapter");
    l2_scope(engine);
    snapshot_scope(engine);
    try {
        (void)run(engine, 1, "not-registered");
        expect(false, "an adapter outside the pool was accepted");
    } catch (const ninfer::RequestError& error) {
        expect(error.kind() == ninfer::RequestErrorKind::UnknownAdapter,
               "an unknown adapter raised the wrong error kind");
    }
    return refs;
}

void speculative(const Fixtures& fixtures, const References& refs) {
    PoolDirectory pool("dspark");
    add_adapters(pool, fixtures);
    ninfer::Engine engine(engine_options(fixtures, &pool, 2, true));
    expect(run(engine, kTokens, std::nullopt) == refs.base, "DSpark changed the base tokens");
    expect(run(engine, kTokens, kAttention) == refs.attention,
           "DSpark with the attention adapter differs from decoding without a drafter");
    expect(run(engine, kTokens, kMoe) == refs.moe,
           "DSpark with the expert-only adapter differs from decoding without a drafter");
    const ninfer::GenerationResult adapted =
        engine.generate(engine.prepare(chat(kQuestion)), greedy(kTokens, kAll));
    expect(adapted.generated_token_ids == refs.all,
           "DSpark with the attention+experts adapter differs from decoding without a drafter");
    std::cout << "  dspark attention+experts: " << adapted.speculative.accepted_tokens << " of "
              << adapted.speculative.drafted_tokens << " drafts accepted\n";
    mixed_batch(engine, refs, "dspark");
}

void swapping(const Fixtures& fixtures, const References& refs) {
    PoolDirectory pool("swap");
    add_adapters(pool, fixtures);
    ninfer::Engine engine(engine_options(fixtures, &pool, 1, false));
    expect(engine.load_summary().lora_slots == 1, "the swap Engine is not one slot");
    for (int round = 0; round < 2; ++round) {
        expect(run(engine, kTokens, kAll) == refs.all,
               "the attention+experts adapter differs after restaging");
        expect(run(engine, kTokens, kMoe) == refs.moe,
               "the expert-only adapter differs after restaging");
        expect(run(engine, kTokens, kAttention) == refs.attention,
               "the attention adapter differs after restaging");
    }
    expect(run(engine, kTokens, std::nullopt) == refs.base,
           "a base request picked up the resident adapter");
}

const char* env_or_null(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? value : nullptr;
}

} // namespace

int main() {
    const Fixtures fixtures{.weights   = env_or_null("NINFER_INKLING2_MINI_WEIGHTS"),
                            .zero      = env_or_null("NINFER_INKLING2_MINI_LORA_ZERO"),
                            .attention = env_or_null("NINFER_INKLING2_MINI_LORA_ATTN"),
                            .moe       = env_or_null("NINFER_INKLING2_MINI_LORA_MOE"),
                            .all       = env_or_null("NINFER_INKLING2_MINI_LORA_ALL")};
    if (fixtures.weights == nullptr || fixtures.zero == nullptr || fixtures.attention == nullptr ||
        fixtures.moe == nullptr || fixtures.all == nullptr) {
        std::cout << "SKIP: NINFER_INKLING2_MINI_WEIGHTS and NINFER_INKLING2_MINI_LORA_{ZERO,ATTN,"
                     "MOE,ALL} are required\n";
        return kSkip;
    }
    try {
        std::cout << "pool-free base\n";
        const std::vector<ninfer::TokenId> base = base_reference(fixtures);
        std::cout << "routing, scope and identity\n";
        const References refs = routed(fixtures, base);
        std::cout << "DSpark\n";
        speculative(fixtures, refs);
        std::cout << "one-slot swapping\n";
        swapping(fixtures, refs);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
