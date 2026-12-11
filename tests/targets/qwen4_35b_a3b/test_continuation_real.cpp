// Qwen4-35B-A3B prefix reuse and continuation images on the real artifact, on BF16 and rk4v4 KV.
//
// Program level (one loaded model, three lanes, CUDA Graph decode, a natural-text prompt):
//   round trip   A retained lane's image imports into another lane, and that lane exports the
//                same bytes; again for an image that carries a turn checkpoint.
//   identity     The importing lane and the source lane continue the same prompt bit for bit at
//                batch width 1: every suffix prefill logit, the greedy tokens and every decode
//                step's logits. Both at the frontier (append) and at the turn checkpoint (rewind).
//   semantics    The restored continuation against a cold prefill of the whole prompt: KL(cold ||
//                restored) mean and max over every suffix position and argmax agreement, bounded
//                by the decomposition floor (the same cold prompt prefilled in one span). The
//                prefix ends inside a 4-position QSA index record, so the zeroed partial record and
//                the lane's index tail are exercised. Token equality with the cold prefill is not
//                expected: a restore decomposes the prompt into different prefill calls.
//   gating       An image of the other KV codec and corrupted images are refused (preflight zero,
//                import failure or decode error) and the lane then runs a cold prefill.
//
// Engine level (L1L2L3, one ~32k-token document behind an explicit cache breakpoint):
//   L1           The follow-up turn continues the retained lane; a slot snapshot restored into the
//                lane decodes the same tokens.
//   L2           After the lanes are erased, the routed session restores from L2 at the same depth,
//                and a new question about the document restores its stable prefix.
//   L3           A fresh Engine restores the session from disk at the same depth.
//   gating       A fresh rk4v4 Engine over the BF16 directory, and one over corrupted files, serve
//                the follow-up cold without an error.
// Answers must quote the record code the question asks for. Restore latency, cold prefill time
// and image bytes per token and per lane state are printed.
//
// NINFER_QWEN4_MTP=K runs every Program and Engine with K MTP drafts (decode digests then cover
// the accept counts and next drafts), and adds one gating case: an MTP Engine over images written
// without MTP serves cold.
//
// NINFER_QWEN4_SCRATCH names the directory for the L3 caches and slot files (default: the
// temporary directory); everything created there is removed. Needs NINFER_QWEN4_35B_A3B_WEIGHTS
// and about 22 GB of free device memory; skips otherwise.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "targets/qwen4/impl/runtime/api_impl.h"
#include <ninfer/engine.h>
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::TokenId;
using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;
namespace family = ninfer::targets::qwen4;
namespace image  = family::detail::image;
using Program    = family::detail::ProgramImpl<Variant>;
using Clock      = std::chrono::steady_clock;

constexpr int kSkip   = 77;
constexpr int kDomain = TextConfig::token_domain;
constexpr int kRows   = TextConfig::vocab_rows;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double mib(std::size_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

// ------------------------------------------------------------------------------ the document

std::uint32_t record_code(std::uint32_t record) { return (record * 7919U + 104729U) % 900000U + 100000U; }

// `records` lines, each naming a record's colour, animal, city and six-digit access code.
std::string document(std::uint32_t records) {
    static constexpr std::array<const char*, 7> colours{"red",    "orange", "yellow", "green",
                                                       "blue",   "indigo", "violet"};
    static constexpr std::array<const char*, 11> animals{
        "fox", "heron", "otter", "lynx", "badger", "falcon", "beaver", "marten", "ibis", "hare",
        "newt"};
    static constexpr std::array<const char*, 13> cities{
        "Paris", "Lisbon", "Oslo", "Prague", "Vienna", "Dublin", "Madrid", "Krakow", "Turin",
        "Bergen", "Ghent", "Porto", "Zurich"};
    std::string out = "The registry below lists numbered records.\n";
    for (std::uint32_t i = 0; i < records; ++i) {
        out += "Record " + std::to_string(i) + ": the " + colours[i % colours.size()] + " " +
               animals[i % animals.size()] + " lives in " + cities[i % cities.size()] +
               " and its access code is " + std::to_string(record_code(i)) + ".\n";
    }
    return out;
}

std::string question(std::uint32_t record) {
    return "What is the access code of record " + std::to_string(record) +
           "? Reply with the code only.";
}

ninfer::MessagePart text(std::string value, bool breakpoint = false) {
    return ninfer::MessagePart{.text = std::move(value), .cache_breakpoint = breakpoint};
}

ninfer::PromptInput ask(const std::string& doc, std::uint32_t record) {
    ninfer::PromptInput input;
    input.messages.push_back(
        ninfer::ChatMessage{.role = "user", .parts = {text(doc, true), text(question(record))}});
    input.options.enable_thinking = false;
    return input;
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The Program-level prompt: natural English from the repository (the license and the contribution
// guide, about 3,500 tokens), so that the cold-vs-cold decomposition floor is small enough for the
// restore bound to catch a defect. The record document is precision-chaotic (floor ~0.6 nats).
ninfer::PromptInput natural_prompt() {
    const std::filesystem::path root(NINFER_SOURCE_DIR);
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role  = "user",
        .parts = {text("Below are this project's license and its contribution guide.\n\n" +
                       read_text(root / "LICENSE") + "\n\n" + read_text(root / "CONTRIBUTING.md")),
                  text("Which section of the license grants patent rights, and when do those "
                       "rights terminate?")}});
    input.options.enable_thinking = false;
    return input;
}

ninfer::PromptInput follow_up(const std::string& doc, std::uint32_t first, const std::string& answer,
                              std::uint32_t next) {
    ninfer::PromptInput input = ask(doc, first);
    input.messages.push_back(ninfer::ChatMessage{.role = "assistant", .parts = {text(answer)}});
    input.messages.push_back(ninfer::ChatMessage{.role = "user", .parts = {text(question(next))}});
    return input;
}

// --------------------------------------------------------------------------- Program level

double bf16(std::uint16_t word) {
    const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
    float value              = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// KL(p || q) of the softmax of two BF16 logit columns, in FP64.
double kl(const std::uint16_t* p, const std::uint16_t* q) {
    const auto log_partition = [](const std::uint16_t* column) {
        double peak = -1e30;
        for (int v = 0; v < kDomain; ++v) { peak = std::max(peak, bf16(column[v])); }
        double sum = 0.0;
        for (int v = 0; v < kDomain; ++v) { sum += std::exp(bf16(column[v]) - peak); }
        return peak + std::log(sum);
    };
    const double zp = log_partition(p);
    const double zq = log_partition(q);
    double out      = 0.0;
    for (int v = 0; v < kDomain; ++v) {
        const double lp = bf16(p[v]) - zp;
        out += std::exp(lp) * (lp - (bf16(q[v]) - zq));
    }
    return out;
}

int argmax(const std::uint16_t* column) {
    int best = 0;
    for (int v = 1; v < kDomain; ++v) {
        if (bf16(column[v]) > bf16(column[best])) { best = v; }
    }
    return best;
}

// Token-domain logits of every prefill position in [from, to).
class Capture final : public family::detail::SpanObserver {
public:
    Capture(std::uint32_t from, std::uint32_t to)
        : from_(from), to_(std::max(from, to)),
          logits(static_cast<std::size_t>(to_ - from_) * kDomain) {}

    void readout(std::uint32_t first, const ninfer::Tensor&, const ninfer::Tensor& block) override {
        const auto count       = static_cast<std::uint32_t>(block.ne[1]);
        const std::uint32_t lo = std::max(first, from_);
        const std::uint32_t hi = std::min(first + count, to_);
        if (lo >= hi) { return; }
        check(cudaDeviceSynchronize(), "readout sync");
        check(cudaMemcpy2D(logits.data() + static_cast<std::size_t>(lo - from_) * kDomain,
                           kDomain * sizeof(std::uint16_t),
                           static_cast<const std::uint16_t*>(block.data) +
                               static_cast<std::size_t>(lo - first) * kRows,
                           kRows * sizeof(std::uint16_t), kDomain * sizeof(std::uint16_t), hi - lo,
                           cudaMemcpyDeviceToHost),
              "readout copy");
    }

    [[nodiscard]] bool every_position() const override { return true; }

private:
    std::uint32_t from_, to_;

public:
    std::vector<std::uint16_t> logits;
};

struct Turn {
    ninfer::runtime::BeginSummary summary;
    std::vector<std::uint16_t> logits;  // [positions, kDomain] from the observed start
    std::vector<TokenId> tokens;        // the prefill token, then one per decode round
    std::vector<std::uint64_t> digests; // FNV-1a of each decode round's domain logits
    double prefill_seconds = 0.0;
};

// One request on `lane`: prefill `ids` (observing positions from `observe_from`), then `steps`
// greedy width-1 decode rounds. With `reuse` the lane continues its retained state when the
// prompt allows and retains the finished turn.
Turn run(Program& program, std::uint32_t lane, const std::vector<TokenId>& ids,
         std::uint32_t observe_from, std::uint32_t steps, bool reuse) {
    Turn out;
    Capture capture(observe_from, static_cast<std::uint32_t>(ids.size()));
    program.observer = observe_from < ids.size() ? &capture : nullptr;
    family::PreparedPrompt prepared = family::text_prompt(ids, true);
    ninfer::runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = steps + 1;
    execution.allow_prefix_reuse      = reuse;
    execution.sampling.temperature    = 0.0F;
    auto base          = program.plan_request_base(prepared, execution);
    auto plan          = program.plan_request_for_lane(lane, prepared, base, {});
    const auto started = Clock::now();
    auto step          = program.start_prefill_lane(lane, std::move(prepared), std::move(plan));
    while (!step.complete) { step = program.advance_prefill_lane(lane); }
    out.prefill_seconds = seconds_since(started);
    program.observer    = nullptr;
    out.summary         = step.summary;
    out.tokens.push_back(step.round.tokens[0]);
    program.resolve_prefill_lane(lane, steps == 0);

    // A round's digest: its decode logits, or with MTP its accept count and next drafts.
    const std::array<std::uint32_t, 1> lanes{lane};
    const std::array<std::uint8_t, 1> cancelled{0};
    std::vector<std::uint16_t> column(kDomain);
    while (out.tokens.size() < steps + 1U) {
        const auto remaining = static_cast<std::uint32_t>(steps + 1U - out.tokens.size());
        const std::array<ninfer::runtime::RoundBudget, 1> budgets{{{remaining}}};
        const auto result         = program.decode_batch(lanes, budgets);
        const std::uint32_t count = result.row_counts.empty() ? 1U : result.row_counts[0];
        out.tokens.insert(out.tokens.end(), result.tokens.begin(), result.tokens.begin() + count);
        std::uint64_t digest = 1469598103934665603ULL;
        if (program.drafts == 0) {
            check(cudaMemcpy(column.data(), program.round_readouts[0].logits.data,
                             kDomain * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                  "decode logits copy");
            for (const std::uint16_t word : column) { digest = (digest ^ word) * 1099511628211ULL; }
        } else {
            digest = (digest ^ count) * 1099511628211ULL;
            for (std::uint32_t j = 0; j < program.drafts; ++j) {
                digest = (digest ^ static_cast<std::uint32_t>(program.lanes[lane].drafts[j])) *
                         1099511628211ULL;
            }
        }
        out.digests.push_back(digest);
        const std::array<std::uint32_t, 1> accepted{count};
        const std::array<std::uint8_t, 1> terminal{
            static_cast<std::uint8_t>(out.tokens.size() == steps + 1U)};
        program.resolve_pending_batch(lanes, accepted, terminal, cancelled);
    }
    out.logits = std::move(capture.logits);
    return out;
}

ninfer::cache::Bytes wire(const ninfer::cache::ContinuationImage& continuation) {
    return image::encode_snapshot("qwen4-test", continuation);
}

std::size_t kv_bytes(const ninfer::cache::ContinuationImage& continuation) {
    std::size_t total = 0;
    for (const auto& [name, bytes] : continuation.segments) {
        if (name.rfind(image::kTextKvSegment, 0) == 0) { total += bytes.size(); }
    }
    return total;
}

// Imports `continuation` into the free `lane` for `ids`, reporting the time it takes.
ninfer::ContinuationRestoreFailure import(Program& program, std::uint32_t lane,
                                          const ninfer::cache::ContinuationImage& continuation,
                                          const std::vector<TokenId>& ids, double* seconds) {
    const family::PreparedPrompt prompt = family::text_prompt(ids, true);
    const auto started                  = Clock::now();
    const auto decoded                  = program.decode_continuation(continuation);
    const auto failure =
        program.import_continuation_lane(lane, continuation, *decoded, prompt, -1, {});
    if (seconds != nullptr) { *seconds = seconds_since(started); }
    return failure;
}

void same_turn(const Turn& a, const Turn& b, const std::string& label) {
    expect(a.summary.prefix_reuse_path == b.summary.prefix_reuse_path &&
               a.summary.reused_prompt_tokens == b.summary.reused_prompt_tokens,
           label + ": the lanes continued from different depths");
    expect(a.logits == b.logits, label + ": suffix prefill logits differ");
    expect(a.tokens == b.tokens && a.digests == b.digests,
           label + ": decode tokens or logits differ");
}

// KL(p || q) mean and max over every observed position, argmax agreement, and the length of the
// common greedy decode.
struct Divergence {
    double mean = 0.0, peak = 0.0;
    std::size_t agree = 0, positions = 0, decode_agree = 0;
};

Divergence divergence(const Turn& p, const Turn& q) {
    Divergence out;
    out.positions = p.logits.size() / kDomain;
    if (out.positions == 0 || q.logits.size() != p.logits.size()) {
        throw std::logic_error("observed positions differ");
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < out.positions; ++i) {
        const std::uint16_t* a = p.logits.data() + i * kDomain;
        const std::uint16_t* b = q.logits.data() + i * kDomain;
        const double d         = kl(a, b);
        sum += d;
        out.peak = std::max(out.peak, d);
        out.agree += argmax(a) == argmax(b) ? 1U : 0U;
    }
    out.mean = sum / static_cast<double>(out.positions);
    while (out.decode_agree < std::min(p.tokens.size(), q.tokens.size()) &&
           p.tokens[out.decode_agree] == q.tokens[out.decode_agree]) {
        ++out.decode_agree;
    }
    return out;
}

void print(const std::string& label, const char* what, const Divergence& d, std::size_t steps) {
    std::cout << "  " << label << ": " << what << " mean " << d.mean << " max " << d.peak
              << " nats over " << d.positions << " positions, argmax agreement " << d.agree << "/"
              << d.positions << ", greedy decode agrees for " << d.decode_agree << "/" << steps
              << " tokens\n";
}

// The restored continuation against the cold prefill, bounded by the decomposition floor: the
// same cold prompt prefilled in one span against chunked. A restore is one more decomposition of
// the prompt, so it must stay within twice the floor's mean KL (plus 0.02 nats) and within five
// points of its argmax agreement.
void compare_to_cold(const Turn& cold, const Turn& restored, const Divergence& floor,
                     const std::string& label) {
    const Divergence d = divergence(cold, restored);
    print(label, "decomposition floor KL(cold||one span)", floor, cold.tokens.size());
    print(label, "KL(cold||restored)", d, cold.tokens.size());
    const double bound = 2.0 * floor.mean + 0.02;
    std::cout << "  " << label << ": bound mean <= " << bound << ", agreement >= "
              << static_cast<double>(floor.agree) / static_cast<double>(floor.positions) - 0.05
              << '\n';
    expect(d.mean <= bound, label + ": KL(cold||restored) above twice the decomposition floor");
    expect(static_cast<double>(d.agree) >=
               static_cast<double>(floor.agree) - 0.05 * static_cast<double>(d.positions),
           label + ": argmax agreement more than five points below the decomposition floor");
}

// NINFER_QWEN4_MTP=K runs every Program and Engine with K MTP drafts.
std::uint32_t g_drafts = 0;

void mtp(ninfer::EngineOptions& options) {
    if (g_drafts == 0) { return; }
    options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = g_drafts;
}

struct Model {
    ninfer::DeviceContext device{0};
    ninfer::artifact::Reader reader;
    std::unique_ptr<Package::LoadedModel> loaded;

    explicit Model(const std::filesystem::path& path) : reader(path) {
        ninfer::EngineOptions options;
        options.max_context     = 4096;
        options.max_concurrency = 1;
        options.prefill_chunk   = 2048;
        options.vision_mode     = ninfer::VisionMode::Off;
        mtp(options);
        ninfer::artifact::Binder binder(reader);
        auto plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
        auto materialized =
            ninfer::artifact::materialize(reader, plan.materialization(), device, nullptr);
        loaded = Package::construct_loaded_model(std::move(plan), std::move(materialized));
    }

    std::unique_ptr<Program> program(ninfer::KvCacheStorage kv, std::uint32_t chunk = 2048) {
        ninfer::EngineOptions options;
        options.max_context     = 16384;
        options.max_concurrency = 3;
        options.prefill_chunk   = chunk;
        options.kv_cache        = kv;
        options.vision_mode     = ninfer::VisionMode::Off;
        options.use_cuda_graph  = true;
        mtp(options);
        auto planner = family::make_sequence_planner<Variant>(device, options, {});
        const std::uint32_t groups = planner.capacity_curve().maximum_main_page_groups;
        auto plan                  = std::move(planner).finalize(groups);
        return std::make_unique<Program>(loaded->impl().data.runtime, *plan.impl_, device,
                                         Package::model_id, "groupwise-int",
                                         std::span<const std::uint8_t>{});
    }
};

// Runs every Program-level check on one codec. Returns the codec's first image for the other
// codec's gating check.
ninfer::cache::ContinuationImage
program_checks(Model& model, const std::vector<TokenId>& full, ninfer::KvCacheStorage kv,
               const char* name, const std::optional<ninfer::cache::ContinuationImage>& foreign) {
    using Failure                 = ninfer::ContinuationRestoreFailure;
    constexpr std::uint32_t kStep = 24;
    std::cout << "program (" << name << ")\n";

    // The prefix ends one position into a QSA index record and inside a prefill chunk.
    const auto total  = static_cast<std::uint32_t>(full.size());
    const std::uint32_t prefix_tokens = ((total - 300U) & ~3U) + 1U;
    const std::vector<TokenId> prefix(full.begin(), full.begin() + prefix_tokens);
    std::vector<TokenId> rewind = full;
    rewind.insert(rewind.end(), full.begin() + 64, full.begin() + 364);

    // The decomposition floor: both cold prompts prefilled in one span.
    Turn wide, wide_rewind;
    {
        auto single = model.program(kv, 8192);
        wide        = run(*single, 0, full, prefix_tokens, kStep, false);
        wide_rewind = run(*single, 0, rewind, total, kStep, false);
    }
    auto program = model.program(kv);

    const Turn cold        = run(*program, 2, full, prefix_tokens, kStep, false);
    const Turn cold_rewind = run(*program, 2, rewind, total, kStep, false);
    const Divergence floor        = divergence(cold, wide);
    const Divergence floor_rewind = divergence(cold_rewind, wide_rewind);

    // The source lane retains the prefix; its image round-trips through a second lane.
    (void)run(*program, 0, prefix, prefix_tokens, 0, true);
    auto started                                = Clock::now();
    const ninfer::cache::ContinuationImage first = program->export_continuation_lane(0);
    const double export_seconds                  = seconds_since(started);
    const ninfer::cache::Bytes first_wire        = wire(first);
    std::uint32_t divergence                     = 0;
    const family::PreparedPrompt full_prompt     = family::text_prompt(full, true);
    expect(program->preflight_continuation(first, full_prompt, &divergence) == prefix_tokens,
           std::string(name) + ": preflight does not continue at the prefix frontier");
    double import_seconds = 0.0;
    expect(import(*program, 1, first, full, &import_seconds) == Failure::None,
           std::string(name) + ": the image does not import");
    expect(wire(program->export_continuation_lane(1)) == first_wire,
           std::string(name) + ": export -> import -> export changed the image");
    const std::size_t lane_bytes = first.segments.at(std::string(image::kLaneSegment)).size();
    std::cout << "  image at " << prefix_tokens << " tokens: " << first_wire.size()
              << " wire bytes, KV " << kv_bytes(first) << " (" << kv_bytes(first) / prefix_tokens
              << " B/token), lane state " << lane_bytes << " B, export " << export_seconds * 1e3
              << " ms, decode+import " << import_seconds * 1e3 << " ms\n";

    // Append at the frontier: the importing lane and the source lane agree bit for bit.
    const Turn restored = run(*program, 1, full, prefix_tokens, kStep, true);
    const Turn source   = run(*program, 0, full, prefix_tokens, kStep, true);
    expect(restored.summary.prefix_reuse_path == ninfer::PrefixReusePath::AppendAtFrontier &&
               restored.summary.reused_prompt_tokens == prefix_tokens,
           std::string(name) + ": the imported lane did not append at its frontier");
    same_turn(restored, source, std::string(name) + " append");
    compare_to_cold(cold, restored, floor, std::string(name) + " append");

    // A checkpointed image round-trips; both lanes rewind to the checkpoint identically.
    const ninfer::cache::ContinuationImage checkpointed = program->export_continuation_lane(0);
    expect(checkpointed.boundary_tokens == total,
           std::string(name) + ": the finished turn holds no checkpoint at its prompt end");
    program->evict_retained_lane(1);
    expect(import(*program, 1, checkpointed, rewind, nullptr) == Failure::None,
           std::string(name) + ": the checkpointed image does not import");
    expect(wire(program->export_continuation_lane(1)) == wire(checkpointed),
           std::string(name) + ": a checkpointed image changed in its round trip");
    const Turn rewound        = run(*program, 1, rewind, total, kStep, true);
    const Turn source_rewound = run(*program, 0, rewind, total, kStep, true);
    expect(rewound.summary.prefix_reuse_path == ninfer::PrefixReusePath::RestoreTurnCheckpoint &&
               rewound.summary.reused_prompt_tokens == total,
           std::string(name) + ": the lane did not rewind to its turn checkpoint");
    same_turn(rewound, source_rewound, std::string(name) + " rewind");
    compare_to_cold(cold_rewind, rewound, floor_rewind, std::string(name) + " rewind");

    // Gating: each refused image leaves lane 2 free for a cold prefill.
    // Preflight checks identity, metadata, digests and inventory; payload damage it cannot see
    // must still fail the decode or the import.
    const auto refused = [&](const ninfer::cache::ContinuationImage& candidate,
                             const std::string& label, bool identity) {
        const bool preflight = program->preflight_continuation(candidate, full_prompt, nullptr) != 0;
        bool imported        = false;
        try {
            imported = import(*program, 2, candidate, full, nullptr) == Failure::None;
        } catch (const std::exception&) {}
        std::cout << "  gating " << label << ": preflight " << (preflight ? "accepted" : "refused")
                  << ", import " << (imported ? "accepted" : "refused") << '\n';
        expect(!imported && (!identity || !preflight),
               std::string(name) + ": " + label + " was not refused");
        if (imported) { program->evict_retained_lane(2); }
        const Turn after = run(*program, 2, full, total, 0, false);
        expect(after.summary.prefix_reuse_path == ninfer::PrefixReusePath::FullReset &&
                   after.tokens == std::vector<TokenId>{cold.tokens.front()},
               std::string(name) + ": the cold prefill after " + label + " changed");
    };
    if (foreign) { refused(*foreign, "an image of the other KV codec", true); }
    {
        auto corrupt = first;
        corrupt.prefix_identity[corrupt.prefix_identity.size() / 2] ^= 0x5A;
        refused(corrupt, "a corrupted prefix identity", true);
    }
    {
        auto corrupt = first;
        corrupt.segments.at(std::string(image::kLaneSegment)).pop_back();
        refused(corrupt, "a truncated lane state", false);
    }
    {
        auto corrupt = first;
        for (auto& [segment, bytes] : corrupt.segments) {
            if (segment.rfind(image::kTextKvSegment, 0) == 0) {
                bytes.resize(bytes.size() / 2);
                break;
            }
        }
        refused(corrupt, "a truncated KV segment", false);
    }
    {
        auto corrupt                 = first;
        corrupt.frontier_metadata[0] ^= 0x01;
        refused(corrupt, "corrupted frontier metadata", true);
    }
    return first;
}

// ---------------------------------------------------------------------------- Engine level

ninfer::RequestOptions greedy(std::uint32_t outputs, std::optional<std::string> session,
                              bool reuse = true) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.routing_hint            = std::move(session);
    options.stop.include_model_defaults       = true;
    return options;
}

ninfer::EngineOptions engine_options(const char* weights, ninfer::KvCacheStorage kv,
                                     const std::filesystem::path& directory) {
    ninfer::EngineOptions options;
    options.artifact_path                               = weights;
    options.max_context                                 = 40960;
    options.kv_capacity                                 = ninfer::KvCapacityPolicy::automatic();
    options.max_concurrency                             = 2;
    options.prefill_chunk                               = 2048;
    options.kv_cache                                    = kv;
    options.continuation_cache.tiers                    = ninfer::ContinuationCacheTiers::L1L2L3;
    options.continuation_cache.l1_capacity_mib          = 16384;
    options.continuation_cache.directory                = directory;
    options.continuation_cache.persist_min_tokens       = 0;
    options.continuation_cache.persist_interval_seconds = 0;
    mtp(options);
    return options;
}

std::string describe(const ninfer::GenerationResult& result) {
    const ninfer::ContinuationDiagnostics& c = result.continuation;
    return "path " + std::to_string(static_cast<int>(result.prefix_reuse_path)) + ", reused " +
           std::to_string(result.reused_prompt_tokens) + " of " +
           std::to_string(result.prompt.prompt_tokens) + ", source " +
           std::string(ninfer::continuation_source_name(c.source)) + ", alias " +
           std::string(ninfer::continuation_alias_kind_name(c.alias_kind)) + ", miss " +
           std::string(ninfer::continuation_miss_reason_name(c.final_miss_reason)) + "/" +
           std::string(ninfer::continuation_restore_failure_name(c.restore_failure)) +
           ", restored " + std::to_string(c.restored_tokens) + " tokens " +
           std::to_string(c.restored_bytes) + " B in " +
           std::to_string(static_cast<double>(c.restore_microseconds) / 1e3) + " ms, prefill " +
           std::to_string(result.timings.prefill_seconds * 1e3) + " ms: '" + result.content + "'";
}

void answers(const ninfer::GenerationResult& result, std::uint32_t record, const std::string& label) {
    expect(result.content.find(std::to_string(record_code(record))) != std::string::npos,
           label + ": the answer does not quote record " + std::to_string(record) + "'s code " +
               std::to_string(record_code(record)));
}

std::size_t agreement(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    std::size_t n = 0;
    while (n < std::min(a.size(), b.size()) && a[n] == b[n]) { ++n; }
    return n;
}

void erase_all(ninfer::Engine& engine) {
    for (std::uint32_t lane = 0; lane < 2; ++lane) { (void)engine.erase_slot(lane); }
}

// The Engine's orderly shutdown flushes pending persistence; the fresh Engine's L3 restore is the
// proof that it happened. Here only failures are an error.
void report_persistence(ninfer::Engine& engine) {
    const ninfer::RuntimeStats stats = engine.runtime_stats();
    std::cout << "  L3 persistence before shutdown: queued " << stats.continuation_persistence_queued
              << ", coalesced " << stats.continuation_persistence_coalesced << ", persisted "
              << stats.continuation_persistence_successes << ", failed "
              << stats.continuation_persistence_failures << '\n';
    expect(stats.continuation_persistence_failures == 0, "an L3 persistence failed");
}

void corrupt_files(const std::filesystem::path& directory) {
    std::size_t count = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
        if (!entry.is_regular_file() || entry.file_size() < 64) { continue; }
        std::fstream file(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
        const auto at = static_cast<std::streamoff>(entry.file_size() / 2);
        char byte     = 0;
        file.seekg(at);
        file.read(&byte, 1);
        byte = static_cast<char>(byte ^ 0x5A);
        file.seekp(at);
        file.write(&byte, 1);
        ++count;
    }
    std::cout << "  corrupted " << count << " cache files\n";
}

constexpr std::uint32_t kFirst = 417, kNext = 1103, kThird = 77;

// L1, slot snapshot, L2 session and stable prefix, then L3 in a fresh Engine.
void engine_checks(const char* weights, ninfer::KvCacheStorage kv, const char* name,
                   const std::filesystem::path& directory, const std::string& doc,
                   const std::filesystem::path& scratch) {
    std::cout << "engine (" << name << ")\n";
    const std::string session = std::string("qwen4-session-") + name;
    const ninfer::EngineOptions options = engine_options(weights, kv, directory);
    ninfer::GenerationResult first, resident, cold;
    {
        ninfer::Engine engine(options);
        first = engine.generate(engine.prepare(ask(doc, kFirst)), greedy(24, session));
        std::cout << "  cold first turn: " << describe(first) << '\n';
        answers(first, kFirst, std::string(name) + " first turn");
        expect(first.slot >= 0, std::string(name) + ": the first turn did not retain its lane");
        const auto lane     = static_cast<std::uint32_t>(first.slot);
        const auto snapshot = (scratch / (std::string("qwen4-") + name + ".slot")).string();
        const ninfer::SlotSaveResult saved = engine.save_slot(lane, snapshot);
        std::cout << "  slot snapshot: " << saved.tokens << " tokens, "
                  << mib(std::filesystem::file_size(snapshot)) << " MiB\n";

        const ninfer::PromptInput next = follow_up(doc, kFirst, first.content, kNext);
        resident = engine.generate(engine.prepare(next), greedy(24, session));
        std::cout << "  L1 follow-up: " << describe(resident) << '\n';
        const std::uint32_t frontier =
            first.prompt.prompt_tokens + static_cast<std::uint32_t>(first.generated_token_ids.size()) - 1U;
        expect(resident.prefix_reuse_path != ninfer::PrefixReusePath::FullReset &&
                   (resident.reused_prompt_tokens == frontier ||
                    resident.reused_prompt_tokens == first.prompt.prompt_tokens),
               std::string(name) + ": the follow-up did not continue the retained lane");
        answers(resident, kNext, std::string(name) + " L1 follow-up");

        (void)engine.restore_slot(lane, snapshot);
        const ninfer::GenerationResult slot =
            engine.generate(engine.prepare(next), greedy(24, session));
        expect(slot.reused_prompt_tokens == resident.reused_prompt_tokens &&
                   slot.generated_token_ids == resident.generated_token_ids,
               std::string(name) + ": the slot-restored lane decodes differently");
        std::filesystem::remove(snapshot);

        erase_all(engine);
        const ninfer::GenerationResult l2 = engine.generate(engine.prepare(next), greedy(24, session));
        std::cout << "  L2 follow-up: " << describe(l2) << '\n';
        expect(l2.continuation.source == ninfer::ContinuationSource::L2 &&
                   l2.reused_prompt_tokens == resident.reused_prompt_tokens &&
                   l2.continuation.restored_tokens == l2.reused_prompt_tokens,
               std::string(name) + ": the session did not restore from L2 at its depth");
        answers(l2, kNext, std::string(name) + " L2 follow-up");

        erase_all(engine);
        const ninfer::GenerationResult stable =
            engine.generate(engine.prepare(ask(doc, kThird)), greedy(24, std::nullopt));
        std::cout << "  L2 stable prefix: " << describe(stable) << '\n';
        expect(stable.continuation.source == ninfer::ContinuationSource::L2 &&
                   stable.continuation.alias_kind == ninfer::ContinuationAliasKind::StablePrefix &&
                   stable.reused_prompt_tokens + 64U > stable.prompt.prompt_tokens,
               std::string(name) + ": the document's breakpoint did not restore from L2");
        answers(stable, kThird, std::string(name) + " stable prefix");

        erase_all(engine);
        cold = engine.generate(engine.prepare(next), greedy(24, std::nullopt, false));
        std::cout << "  cold follow-up: " << describe(cold) << '\n';
        std::cout << "  greedy agreement with cold: L1 " << agreement(resident.generated_token_ids,
                                                                      cold.generated_token_ids)
                  << ", L2 " << agreement(l2.generated_token_ids, cold.generated_token_ids) << " of "
                  << cold.generated_token_ids.size() << '\n';
        const double cold_ms = cold.timings.prefill_seconds * 1e3;
        std::cout << "  latency: cold prefill of " << cold.prompt.prompt_tokens << " tokens "
                  << cold_ms << " ms; L2 restore of " << l2.continuation.restored_tokens
                  << " tokens " << static_cast<double>(l2.continuation.restore_microseconds) / 1e3
                  << " ms (" << mib(l2.continuation.restored_bytes) << " MiB, "
                  << l2.continuation.restored_bytes / std::max<std::uint64_t>(l2.continuation.restored_tokens, 1)
                  << " B/token) + suffix prefill " << l2.timings.prefill_seconds * 1e3 << " ms\n";
        report_persistence(engine);
    }
    {
        ninfer::Engine engine(options);
        const ninfer::GenerationResult l3 = engine.generate(
            engine.prepare(follow_up(doc, kFirst, first.content, kNext)), greedy(24, session));
        std::cout << "  L3 follow-up (fresh Engine): " << describe(l3) << '\n';
        expect(l3.continuation.source == ninfer::ContinuationSource::L3 &&
                   l3.reused_prompt_tokens == resident.reused_prompt_tokens &&
                   l3.continuation.restored_tokens == l3.reused_prompt_tokens,
               std::string(name) + ": the session did not restore from L3 at its depth");
        answers(l3, kNext, std::string(name) + " L3 follow-up");
        std::cout << "  latency: L3 restore " << static_cast<double>(l3.continuation.restore_microseconds) / 1e3
                  << " ms vs cold prefill " << cold.timings.prefill_seconds * 1e3
                  << " ms; greedy agreement with cold "
                  << agreement(l3.generated_token_ids, cold.generated_token_ids) << " of "
                  << cold.generated_token_ids.size() << '\n';
    }
}

// A fresh Engine over `directory` must serve the follow-up cold and without an error.
void engine_refuses(const char* weights, ninfer::KvCacheStorage kv,
                    const std::filesystem::path& directory, const std::string& doc,
                    const std::string& session, const std::string& label) {
    ninfer::Engine engine(engine_options(weights, kv, directory));
    // The answer text only shapes the prompt; a restore would need the first turn's exact ids.
    const ninfer::GenerationResult first =
        engine.generate(engine.prepare(ask(doc, kFirst)), greedy(24, std::nullopt, false));
    const ninfer::GenerationResult result = engine.generate(
        engine.prepare(follow_up(doc, kFirst, first.content, kNext)), greedy(24, session));
    std::cout << "  " << label << ": " << describe(result) << '\n';
    expect(result.reused_prompt_tokens == 0 &&
               result.continuation.source == ninfer::ContinuationSource::None,
           label + ": the request did not fall back to a cold prefill");
    answers(result, kNext, label);
}

} // namespace

int main() {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    if (const char* drafts = std::getenv("NINFER_QWEN4_MTP"); drafts != nullptr && *drafts != '\0') {
        g_drafts = static_cast<std::uint32_t>(std::stoul(drafts));
    }
    const char* scratch_env = std::getenv("NINFER_QWEN4_SCRATCH");
    const std::filesystem::path scratch =
        std::filesystem::path(scratch_env != nullptr && *scratch_env != '\0'
                                  ? scratch_env
                                  : std::filesystem::temp_directory_path().string()) /
        "ninfer-qwen4-continuation";
    std::filesystem::remove_all(scratch);
    std::filesystem::create_directories(scratch);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{scratch};

    const std::vector<std::pair<ninfer::KvCacheStorage, const char*>> codecs{
        {ninfer::KvCacheStorage::BFloat16, "bf16"},
        {ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, "rk4v4"}};
    try {
        {
            Model model(weights);
            const Package::Frontend frontend = Package::make_frontend(*model.loaded);
            const family::PreparedPrompt chat = frontend.prepare(natural_prompt());
            const std::vector<TokenId> full(chat.token_ids.begin(), chat.token_ids.end());
            std::cout << "program prompt: " << full.size() << " tokens\n";
            std::optional<ninfer::cache::ContinuationImage> foreign;
            for (const auto& [kv, name] : codecs) {
                foreign = program_checks(model, full, kv, name, foreign);
            }
        }
        const std::string doc = document(1200);
        for (const auto& [kv, name] : codecs) {
            engine_checks(weights, kv, name, scratch / name, doc, scratch);
        }
        std::cout << "engine gating (rk4v4)\n";
        engine_refuses(weights, ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
                       scratch / "bf16", doc, "qwen4-session-bf16", "BF16 images in an rk4v4 Engine");
        if (g_drafts != 0) {
            // Images of an Engine without MTP hold no draft-layer state.
            const std::uint32_t drafts = g_drafts;
            g_drafts                   = 0;
            {
                ninfer::Engine plain(engine_options(
                    weights, ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64, scratch / "plain"));
                (void)plain.generate(plain.prepare(ask(doc, kFirst)),
                                     greedy(24, std::string("qwen4-session-plain")));
            }
            g_drafts = drafts;
            engine_refuses(weights, ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
                           scratch / "plain", doc, "qwen4-session-plain",
                           "images without MTP state in an MTP Engine");
        }
        corrupt_files(scratch / "rk4v4");
        engine_refuses(weights, ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
                       scratch / "rk4v4", doc, "qwen4-session-rk4v4", "corrupted L3 files");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
