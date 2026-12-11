// Qwen4-35B-A3B MTP decode rounds on the real artifact, driven through the family Program:
//
//   greedy rule     Every committed token of K = 1, 2, 3 is the argmax of the verify column that
//                   produced it, and the rounds agree with K = 0 token for token until a near tie.
//                   Verify runs T = K + 1 columns, whose linear and MoE routes round differently
//                   from the T = 1 decode route, so bitwise equality with K = 0 is not the
//                   contract; the first difference and both routes' top-1 margins are reported.
//                   A route-independent check bounds the verify logits: their mean KL to the
//                   prefill of the same sequence stays within the K = 0 decode's.
//   image           The greedy rule on an image prompt (Vision on): the MTP prefill pairs read the
//                   next position's visual embedding, and every committed token is its verify
//                   column's argmax. Acceptance and the first difference from K = 0 are reported.
//   rollback        Replacing every rejected draft with other tokens changes nothing that a
//                   round commits: tokens, accept counts, the next drafts and every committed
//                   verify column, bitwise.
//   lane isolation  A lane's MTP rounds do not depend on its lane index, its neighbours, or a
//                   neighbour joining mid-decode, bitwise within one batch width.
//   graph == eager  MTP rounds replayed from CUDA Graphs reproduce the eager rounds (tokens,
//                   counts and drafts) at B = 1 and B = 3 across the 2,048-position boundary.
//   context end     With K = 0..3, eager and graphs, a lane decodes to the last position of a
//                   4,097-position context.
//
//   ninfer_qwen4_35b_a3b_mtp_real_test
//       [image MAX_NEW | agree IDS MAX_NEW | accept IDS MAX_NEW | drafts IDS OUT_DIR |
//        bench IDS STEPS K LANES...]
//
// IDS is a file of prompts, one JSON array of token ids per line. `agree` runs the greedy-rule
// check on each; `accept` reports acceptance and decode tok/s per K (graphs, stopping at EOS);
// `drafts` writes the draft head's prefill logits (BF16 [pairs, domain], pair p predicts token
// p + 2) to OUT_DIR/draft-<i>.bin for the FP32 oracle; `bench` times STEPS rounds per lane count
// with lane i on prompt i mod lines. The modes assert only the greedy rule.
//
// Reads NINFER_QWEN4_35B_A3B_WEIGHTS; skips (77) without it.

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/load/bindings.h"
#include "targets/qwen4_35b_a3b/impl/variant.h"

#include "targets/qwen4/impl/runtime/api_impl.h"
#include <ninfer/targets/qwen4_35b_a3b/package.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::TokenId;
using ninfer::targets::qwen4_35b_a3b::Package;
using namespace ninfer::targets::qwen4_35b_a3b::detail;
namespace family = ninfer::targets::qwen4;
using Program    = family::detail::ProgramImpl<Variant>;
using Logits     = std::vector<std::uint16_t>;

constexpr int kSkip   = 77;
constexpr int kDomain = TextConfig::token_domain;
constexpr auto kRk4v4 = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueGroup64;

// rk4v4 (the shipping default) unless NINFER_QWEN4_KV=bf16.
ninfer::KvCacheStorage default_kv() {
    const char* kv = std::getenv("NINFER_QWEN4_KV");
    return kv != nullptr && std::string(kv) == "bf16" ? ninfer::KvCacheStorage::BFloat16 : kRk4v4;
}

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

bool is_eos(TokenId id) { return id == 248044 || id == 248046; }

// Deterministic prompt ids in the ordinary-text vocabulary range.
std::vector<TokenId> prompt(std::uint32_t seed, std::size_t length) {
    std::vector<TokenId> out(length);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL * (seed + 1U);
    for (TokenId& id : out) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        id    = static_cast<TokenId>((state >> 33) % 150000U) + 1000;
    }
    return out;
}

std::vector<std::vector<TokenId>> read_prompts(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    std::vector<std::vector<TokenId>> out;
    std::string line;
    while (std::getline(in, line)) {
        for (char& c : line) {
            if (c == '[' || c == ']' || c == ',') { c = ' '; }
        }
        std::istringstream fields(line);
        std::vector<TokenId> ids;
        long long id = 0;
        while (fields >> id) { ids.push_back(static_cast<TokenId>(id)); }
        if (!ids.empty()) { out.push_back(std::move(ids)); }
    }
    return out;
}

double bf16(std::uint16_t word) {
    const std::uint32_t bits = static_cast<std::uint32_t>(word) << 16;
    float value              = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::uint64_t digest(const Logits& column) {
    std::uint64_t out = 1469598103934665603ULL;
    for (const std::uint16_t word : column) { out = (out ^ word) * 1099511628211ULL; }
    return out;
}

// KL(p || q) of the softmax distributions, in FP64.
double kl(const Logits& p_logits, const Logits& q_logits) {
    const auto log_partition = [](const Logits& column) {
        double peak = -1e30;
        for (const std::uint16_t word : column) { peak = std::max(peak, bf16(word)); }
        double sum = 0.0;
        for (const std::uint16_t word : column) { sum += std::exp(bf16(word) - peak); }
        return peak + std::log(sum);
    };
    const double zp = log_partition(p_logits);
    const double zq = log_partition(q_logits);
    double out      = 0.0;
    for (std::size_t v = 0; v < p_logits.size(); ++v) {
        const double lp = bf16(p_logits[v]) - zp;
        out += std::exp(lp) * (lp - (bf16(q_logits[v]) - zq));
    }
    return out;
}

double margin(const Logits& column) {
    double first = -1e30, second = -1e30;
    for (const std::uint16_t word : column) {
        const double x = bf16(word);
        if (x > first) {
            second = first;
            first  = x;
        } else if (x > second) {
            second = x;
        }
    }
    return first - second;
}

// The first maximum of the token domain, as the device argmax breaks ties.
TokenId argmax(const Logits& column) {
    std::size_t best = 0;
    for (std::size_t v = 1; v < column.size(); ++v) {
        if (bf16(column[v]) > bf16(column[best])) { best = v; }
    }
    return static_cast<TokenId>(best);
}

struct Model {
    ninfer::DeviceContext device{0};
    ninfer::artifact::Reader reader;
    std::unique_ptr<Package::LoadedModel> loaded;

    ninfer::VisionMode vision;

    // Every Program of this model runs the Vision mode its weights were placed for.
    Model(const std::filesystem::path& path, ninfer::VisionMode vision_mode)
        : reader(path), vision(vision_mode) {
        ninfer::EngineOptions options;
        options.max_context                = 4096;
        options.max_concurrency            = 1;
        options.prefill_chunk              = 2048;
        options.vision_mode                = vision;
        options.speculative.backend        = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens   = 3;
        ninfer::artifact::Binder binder(reader);
        auto plan = Package::plan_load(binder, options, WeightsProfile::GroupwiseInt);
        auto materialized =
            ninfer::artifact::materialize(reader, plan.materialization(), device, nullptr);
        loaded = Package::construct_loaded_model(std::move(plan), std::move(materialized));
    }

    // A Program of K drafts (0 without MTP) with every KV page group the planner allows.
    std::unique_ptr<Program> program(std::uint32_t drafts, std::uint32_t lanes,
                                     std::uint32_t context, bool graphs,
                                     ninfer::KvCacheStorage kv = default_kv()) {
        ninfer::EngineOptions options;
        options.max_context     = context;
        options.max_concurrency = lanes;
        options.prefill_chunk   = 2048;
        options.kv_cache        = kv;
        options.vision_mode     = vision;
        options.use_cuda_graph  = graphs;
        if (drafts != 0) {
            options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens = drafts;
        }
        auto planner = family::make_sequence_planner<Variant>(device, options, {});
        const std::uint32_t groups = planner.capacity_curve().maximum_main_page_groups;
        auto plan                  = std::move(planner).finalize(groups);
        return std::make_unique<Program>(loaded->impl().data.runtime, *plan.impl_, device,
                                         Package::model_id, "groupwise-int",
                                         std::span<const std::uint8_t>{});
    }
};

// Copies the verify (or decode) logits of a round while armed; eager Programs only.
class RoundLogits final : public family::detail::SpanObserver {
public:
    void readout(std::uint32_t, const ninfer::Tensor&, const ninfer::Tensor& logits) override {
        if (!armed) { return; }
        check(cudaDeviceSynchronize(), "readout synchronize");
        columns.assign(static_cast<std::size_t>(logits.ne[1]), Logits(kDomain));
        for (std::size_t c = 0; c < columns.size(); ++c) {
            check(cudaMemcpy(columns[c].data(),
                             static_cast<const std::uint16_t*>(logits.data) + c * logits.ne[0],
                             kDomain * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                  "readout copy");
        }
    }
    bool armed = false;
    std::vector<Logits> columns;
};

// The last prefill column's token-domain logits.
class LastLogits final : public family::detail::SpanObserver {
public:
    void readout(std::uint32_t, const ninfer::Tensor&, const ninfer::Tensor& logits) override {
        column.resize(kDomain);
        check(cudaDeviceSynchronize(), "readout synchronize");
        check(cudaMemcpy(column.data(), logits.data, kDomain * sizeof(std::uint16_t),
                         cudaMemcpyDeviceToHost),
              "readout copy");
    }
    Logits column;
};

// One lane's record. tokens[0] comes from prefill; logits[i] (digests[i]) produced tokens[i + 1].
struct Trace {
    std::vector<TokenId> tokens;
    std::vector<std::uint64_t> digests;
    std::vector<Logits> logits; // kept only when requested
    std::vector<std::int32_t> counts;
    std::vector<std::vector<TokenId>> drafts; // the drafts after each round
    std::uint32_t argmax_violations = 0;
};

// A rejected-draft rewrite: before round r, drafts [a, K) become other tokens.
struct Rewrite {
    const Trace* reference = nullptr; // the trace whose round r accepted a = counts[r] - 1
};

// Drives Program lanes directly: prefill to the first token, then whole-batch greedy rounds.
// With an armed RoundLogits observer (eager), records every committed token's logits column.
class Driver {
public:
    Driver(Program& program, RoundLogits* capture) : program_(program), capture_(capture) {
        program_.observer = capture;
    }
    ~Driver() { program_.observer = nullptr; }

    void admit(std::uint32_t lane, const std::vector<TokenId>& ids, std::uint32_t outputs) {
        admit(lane, family::text_prompt(ids, false), outputs);
    }

    void admit(std::uint32_t lane, family::PreparedPrompt prepared, std::uint32_t outputs) {
        ninfer::runtime::ResolvedExecutionOptions execution;
        execution.requested_output_tokens = outputs;
        execution.allow_prefix_reuse      = false;
        execution.sampling.temperature    = 0.0F;
        auto base = program_.plan_request_base(prepared, execution);
        auto plan = program_.plan_request_for_lane(lane, prepared, base, {});
        // A resident tower writes an image's merged rows into the request's transient region,
        // which the executor otherwise allocates per request.
        ninfer::runtime::TransientRegion region;
        if (const std::size_t bytes = plan.summary().transient_bytes; bytes != 0) {
            transient_[lane] = std::make_unique<ninfer::DeviceBuffer>(bytes);
            region = ninfer::runtime::TransientRegion{static_cast<std::byte*>(transient_[lane]->p),
                                                      bytes, plan.summary().transient_alignment};
        }
        auto step = program_.start_prefill_lane(lane, std::move(prepared), std::move(plan), region);
        while (!step.complete) { step = program_.advance_prefill_lane(lane); }
        traces_[lane]        = Trace{};
        traces_[lane].tokens.push_back(step.round.tokens[0]);
        outputs_[lane] = outputs;
        program_.resolve_prefill_lane(lane, false);
        active_.push_back(lane);
    }

    // One round over every admitted lane, keeping `keep` lanes' logits. With `rewrite`, the
    // drafts each lane's reference trace rejected in this round are replaced first.
    void round(const std::vector<std::uint32_t>& keep = {}, const Rewrite* rewrite = nullptr) {
        const std::uint32_t k = program_.drafts;
        if (rewrite != nullptr) {
            for (const std::uint32_t lane : active_) {
                const Trace& ref = rewrite->reference[lane];
                const std::size_t r = traces_[lane].counts.size();
                if (r >= ref.counts.size()) { continue; }
                const auto a          = static_cast<std::uint32_t>(ref.counts[r] - 1);
                auto& drafts          = program_.lanes[lane].drafts;
                const TokenId correct = ref.tokens[traces_[lane].tokens.size() + a];
                for (std::uint32_t j = a; j < k; ++j) {
                    TokenId other = (drafts[j] + 1) % kDomain;
                    if (j == a && other == correct) { other = (other + 1) % kDomain; }
                    drafts[j] = other;
                }
            }
        }
        // A lane that produced its admitted outputs leaves the batch, as the executor retires it;
        // the others offer their remaining budget, which bounds a round's extent.
        for (std::size_t row = 0; row < active_.size();) {
            const std::uint32_t lane = active_[row];
            if (traces_[lane].tokens.size() < outputs_[lane]) { ++row; continue; }
            program_.retire_lane(lane);
            active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(row));
        }
        if (active_.empty()) { throw std::runtime_error("no lane has output budget left"); }
        std::vector<ninfer::runtime::RoundBudget> budgets;
        for (const std::uint32_t lane : active_) {
            budgets.push_back({static_cast<std::uint32_t>(outputs_[lane] -
                                                          traces_[lane].tokens.size())});
        }
        if (capture_ != nullptr) { capture_->armed = true; }
        const auto result = program_.decode_batch(active_, budgets);
        if (capture_ != nullptr) {
            capture_->armed = false;
            if (k == 0) { // the decode route reads out through its qualification hook
                capture_->armed = true;
                capture_->readout(0, {}, program_.round_readouts[active_.size() - 1].logits);
                capture_->armed = false;
            }
        }
        std::vector<std::uint32_t> sorted = active_;
        std::sort(sorted.begin(), sorted.end());
        const std::uint32_t width = k + 1U;
        std::vector<std::uint32_t> accepted(active_.size());
        for (std::size_t row = 0; row < active_.size(); ++row) {
            const std::uint32_t lane = active_[row];
            Trace& trace             = traces_[lane];
            const std::int32_t count = result.row_counts.empty() ? 1 : result.row_counts[row];
            const std::size_t stride = result.row_counts.empty() ? 1 : result.row_stride;
            const auto col = static_cast<std::size_t>(
                std::find(sorted.begin(), sorted.end(), lane) - sorted.begin());
            for (std::int32_t j = 0; j < count; ++j) {
                const TokenId token = result.tokens[row * stride + static_cast<std::size_t>(j)];
                trace.tokens.push_back(token);
                if (capture_ == nullptr) { continue; }
                const Logits& column = capture_->columns.at(col * width + static_cast<std::size_t>(j));
                if (argmax(column) != token) { ++trace.argmax_violations; }
                trace.digests.push_back(digest(column));
                if (std::find(keep.begin(), keep.end(), lane) != keep.end()) {
                    trace.logits.push_back(column);
                }
            }
            trace.counts.push_back(count);
            accepted[row] = static_cast<std::uint32_t>(count);
        }
        const std::vector<std::uint8_t> zero(active_.size(), 0U);
        program_.resolve_pending_batch(active_, accepted, zero, zero);
        for (const std::uint32_t lane : active_) {
            const auto& drafts = program_.lanes[lane].drafts;
            traces_[lane].drafts.emplace_back(drafts.begin(), drafts.begin() + k);
        }
    }

    // Rounds until every lane in `lanes` holds at least `tokens` tokens.
    void until(const std::vector<std::uint32_t>& lanes, std::size_t tokens,
               const std::vector<std::uint32_t>& keep = {}, const Rewrite* rewrite = nullptr) {
        const auto short_of = [&] {
            return std::any_of(lanes.begin(), lanes.end(), [&](std::uint32_t lane) {
                return traces_[lane].tokens.size() < tokens;
            });
        };
        while (short_of()) { round(keep, rewrite); }
    }

    const Trace& trace(std::uint32_t lane) const { return traces_[lane]; }

    void retire_all() {
        for (const std::uint32_t lane : active_) { program_.retire_lane(lane); }
        active_.clear();
    }

private:
    Program& program_;
    RoundLogits* capture_;
    std::vector<std::uint32_t> active_;
    Trace traces_[8];
    std::size_t outputs_[8] = {};
    std::unique_ptr<ninfer::DeviceBuffer> transient_[8];
};

// First committed token at which two traces differ in tokens (or, with `bits`, in the logits
// that produced it), or -1 over their shared length.
long first_difference(const Trace& a, const Trace& b, bool bits, std::size_t limit = SIZE_MAX) {
    const std::size_t n = std::min({a.tokens.size(), b.tokens.size(), limit});
    for (std::size_t i = 0; i < n; ++i) {
        if (a.tokens[i] != b.tokens[i]) { return static_cast<long>(i); }
        if (bits && i > 0 && a.digests[i - 1] != b.digests[i - 1]) { return static_cast<long>(i); }
    }
    return -1;
}

Trace solo(Program& program, const std::vector<TokenId>& ids, std::size_t tokens, bool keep,
           bool capture = true, std::uint32_t lane = 0, const Rewrite* rewrite = nullptr) {
    RoundLogits logits;
    Driver driver(program, capture ? &logits : nullptr);
    driver.admit(lane, ids, static_cast<std::uint32_t>(tokens) + 16U);
    driver.until({lane}, tokens, keep ? std::vector<std::uint32_t>{lane} : std::vector<std::uint32_t>{},
                 rewrite);
    Trace out = driver.trace(lane);
    driver.retire_all();
    return out;
}

// The greedy rule for K = 1..3 on one prompt, against K = 0 at the same lane count.
// With NINFER_QWEN4_TRACE_DIR, appends a trace's sequence to seq-K.jsonl and its logits (BF16
// rows, logits[i] predicting tokens[i + 1]) to logits-K.bin, for scoring against the oracle.
void save_trace(const std::vector<TokenId>& ids, const Trace& trace, std::uint32_t k) {
    const char* dir = std::getenv("NINFER_QWEN4_TRACE_DIR");
    if (dir == nullptr) { return; }
    const std::string base = std::string(dir) + "/";
    std::ofstream seq(base + "seq-" + std::to_string(k) + ".jsonl", std::ios::app);
    seq << '[';
    for (const TokenId id : ids) { seq << id << ','; }
    for (std::size_t i = 0; i < trace.tokens.size(); ++i) {
        seq << trace.tokens[i] << (i + 1 < trace.tokens.size() ? "," : "");
    }
    seq << "]\n";
    std::ofstream counts(base + "counts-" + std::to_string(k) + ".jsonl", std::ios::app);
    counts << '[';
    for (std::size_t i = 0; i < trace.counts.size(); ++i) {
        counts << trace.counts[i] << (i + 1 < trace.counts.size() ? "," : "");
    }
    counts << "]\n";
    std::ofstream bin(base + "logits-" + std::to_string(k) + ".bin",
                      std::ios::app | std::ios::binary);
    for (std::size_t i = 0; i + 1 < trace.tokens.size() && i < trace.logits.size(); ++i) {
        bin.write(reinterpret_cast<const char*>(trace.logits[i].data()),
                  static_cast<std::streamsize>(trace.logits[i].size() * sizeof(std::uint16_t)));
    }
}

void greedy_rule(Model& model, const std::vector<TokenId>& ids, std::size_t tokens,
                 const char* name) {
    const std::uint32_t context = static_cast<std::uint32_t>(ids.size() + tokens) + 64U;
    Trace off;
    {
        auto program = model.program(0, 1, context, false);
        off          = solo(*program, ids, tokens, true);
    }
    save_trace(ids, off, 0);
    for (std::uint32_t k = 1; k <= 3; ++k) {
        Trace mtp;
        {
            auto program = model.program(k, 1, context, false);
            mtp          = solo(*program, ids, tokens, true);
        }
        save_trace(ids, mtp, k);
        const long diff = first_difference(off, mtp, false, tokens);
        std::size_t equal = 0;
        for (std::size_t i = 0; i < std::min({off.tokens.size(), mtp.tokens.size(), tokens}); ++i) {
            equal += off.tokens[i] == mtp.tokens[i] ? 1U : 0U;
        }
        std::size_t produced = 0;
        for (const std::int32_t c : mtp.counts) { produced += static_cast<std::size_t>(c); }
        // The prefill readout of a sequence's last position: a third, wide-call route.
        auto program          = model.program(0, 1, context, false);
        const auto prefill_at = [&](const Trace& trace, std::size_t step) {
            std::vector<TokenId> sequence = ids;
            sequence.insert(sequence.end(), trace.tokens.begin(),
                            trace.tokens.begin() + static_cast<std::ptrdiff_t>(step) + 1);
            LastLogits capture;
            Driver driver(*program, nullptr);
            program->observer = &capture;
            driver.admit(0, sequence, 2);
            driver.retire_all();
            program->observer = nullptr;
            return capture.column;
        };
        std::cout << name << " K=" << k << ": " << mtp.tokens.size() - 1 << " tokens in "
                  << mtp.counts.size() << " rounds ("
                  << static_cast<double>(produced) / static_cast<double>(mtp.counts.size())
                  << " tok/round), argmax violations " << mtp.argmax_violations
                  << ", first difference vs K=0 at token " << diff << " ("
                  << (diff < 0 ? std::string("none") : std::to_string(diff)) << "/" << tokens
                  << "), positionally equal " << equal;
        if (diff > 0) {
            const auto step = static_cast<std::size_t>(diff) - 1;
            std::cout << ", top-1 margin K=0 " << margin(off.logits[step]) << ", K=" << k << ' '
                      << margin(mtp.logits[step]) << ", KL(K=0||K=" << k << ") there "
                      << kl(off.logits[step], mtp.logits[step]);
            const Logits wide = prefill_at(off, step);
            const auto top    = static_cast<TokenId>(
                std::max_element(wide.begin(), wide.end(),
                                 [](std::uint16_t a, std::uint16_t b) { return bf16(a) < bf16(b); }) -
                wide.begin());
            const auto logit = [](const Logits& column, TokenId id) { return bf16(column[id]); };
            const TokenId a = off.tokens[static_cast<std::size_t>(diff)];
            const TokenId b = mtp.tokens[static_cast<std::size_t>(diff)];
            std::cout << "\n    divergence: K=0 picks " << a << ", K=" << k << " picks " << b
                      << "; logit(" << a << ")-logit(" << b << ") K=0 "
                      << logit(off.logits[step], a) - logit(off.logits[step], b) << ", K=" << k
                      << ' ' << logit(mtp.logits[step], a) - logit(mtp.logits[step], b)
                      << ", prefill " << logit(wide, a) - logit(wide, b) << " (prefill top-1 "
                      << top << ")";
            if (const char* out = std::getenv("NINFER_QWEN4_DIVERGENCE_OUT"); out != nullptr) {
                // The shared prefix, for the FP32 oracle's verdict at the divergence.
                std::ofstream file(out, std::ios::app);
                file << '[';
                for (std::size_t i = 0; i < ids.size(); ++i) { file << ids[i] << ','; }
                for (std::size_t i = 0; i < static_cast<std::size_t>(diff); ++i) {
                    file << off.tokens[i] << (i + 1 < static_cast<std::size_t>(diff) ? "," : "");
                }
                file << "]\n";
            }
        }
        std::cout << '\n';
        expect(mtp.argmax_violations == 0,
               std::string(name) + ": a committed MTP token is not its verify column's argmax");

        // Paired bound: at up to 24 steps of the shared prefix (identical inputs for both routes),
        // each route's logits against the prefill of that sequence.
        double off_sum = 0.0, mtp_sum = 0.0;
        std::size_t samples    = 0;
        const std::size_t span = diff >= 0 ? static_cast<std::size_t>(diff)
                                           : std::min({off.logits.size(), mtp.logits.size(),
                                                       tokens - 1});
        for (std::size_t step = 0; step < span; step += std::max<std::size_t>(span / 24, 1)) {
            const Logits wide = prefill_at(off, step);
            off_sum += kl(wide, off.logits[step]);
            mtp_sum += kl(wide, mtp.logits[step]);
            ++samples;
        }
        program->observer = nullptr;
        if (samples != 0) {
            const double off_mean = off_sum / static_cast<double>(samples);
            const double mtp_mean = mtp_sum / static_cast<double>(samples);
            std::cout << "    mean KL(prefill||K=0 decode) " << off_mean
                      << ", KL(prefill||K=" << k << " verify) " << mtp_mean << " over " << samples
                      << " shared-prefix steps\n";
            expect(mtp_mean <= 2.0 * off_mean + 0.01,
                   std::string(name) + ": MTP verify is farther from prefill than decode");
        }
    }
}

// A 640 x 480 PPM with a centred red square on white and a question about it.
ninfer::PromptInput square_prompt() {
    constexpr int w = 640, h = 480;
    const std::string header = "P6\n640 480\n255\n";
    ninfer::MessagePart image{.kind = ninfer::MessagePartKind::Media};
    auto& bytes = image.media.bytes;
    bytes.assign(header.begin(), header.end());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool square = std::abs(x - w / 2) < 160 && std::abs(y - h / 2) < 160;
            bytes.push_back(255);
            bytes.push_back(square ? 0 : 255);
            bytes.push_back(square ? 0 : 255);
        }
    }
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back(
        {.role  = "user",
         .parts = {std::move(image), {.text = "Describe this image in two sentences."}}});
    return input;
}

// The greedy rule on an image prompt: the MTP layer's prefill reads the visual embedding of the
// pair's next position, and every committed token of K = 1..3 is its verify column's argmax.
void image_greedy_rule(Model& model, std::size_t tokens) {
    const auto frontend = Package::make_frontend(*model.loaded);
    const auto prepared = [&] { return frontend.prepare(square_prompt()); };
    const family::PreparedPrompt probe = prepared();
    expect(probe.has_media(), "image prompt carries no Vision item");
    const auto context = static_cast<std::uint32_t>(probe.token_ids.size() + tokens) + 64U;
    const auto run     = [&](std::uint32_t k) {
        auto program = model.program(k, 1, context, false);
        RoundLogits logits;
        Driver driver(*program, &logits);
        driver.admit(0, prepared(), static_cast<std::uint32_t>(tokens) + 16U);
        driver.until({0}, tokens);
        Trace out = driver.trace(0);
        driver.retire_all();
        return out;
    };
    const Trace off = run(0);
    std::cout << "image prompt: " << probe.token_ids.size() << " tokens, "
              << probe.vision_items.size() << " image\n";
    for (std::uint32_t k = 1; k <= 3; ++k) {
        const Trace mtp = run(k);
        std::size_t produced = 0;
        for (const std::int32_t c : mtp.counts) { produced += static_cast<std::size_t>(c); }
        const long diff = first_difference(off, mtp, false, tokens);
        std::cout << "image K=" << k << ": " << produced << " tokens in " << mtp.counts.size()
                  << " rounds (" << static_cast<double>(produced) / mtp.counts.size()
                  << " tok/round, acceptance "
                  << static_cast<double>(produced - mtp.counts.size()) /
                         static_cast<double>(k * mtp.counts.size())
                  << "), argmax violations " << mtp.argmax_violations
                  << ", first difference vs K=0 at token "
                  << (diff < 0 ? std::string("none") : std::to_string(diff)) << '\n';
        expect(mtp.argmax_violations == 0,
               "image: a committed MTP token is not its verify column's argmax");
        expect(produced > mtp.counts.size(), "image: MTP accepted no draft on an image prompt");
    }
}

void rollback(Model& model) {
    constexpr std::size_t kTokens = 200;
    const std::vector<TokenId> ids = prompt(3, 600);
    auto program                   = model.program(3, 1, 4096, false);
    const Trace natural            = solo(*program, ids, kTokens, false);
    Trace reference[8];
    reference[0]          = natural;
    const Rewrite rewrite = {reference};
    const Trace rewritten = solo(*program, ids, kTokens, false, true, 0, &rewrite);
    std::size_t rejected  = 0;
    for (const std::int32_t c : natural.counts) { rejected += 4U - static_cast<std::size_t>(c); }
    const long diff = first_difference(natural, rewritten, true, kTokens);
    const bool same_rounds =
        natural.counts.size() <= rewritten.counts.size() &&
        std::equal(natural.counts.begin(), natural.counts.end(), rewritten.counts.begin()) &&
        std::equal(natural.drafts.begin(), natural.drafts.end(), rewritten.drafts.begin());
    std::cout << "rollback (K=3): " << natural.counts.size() << " rounds, " << rejected
              << " rejected drafts rewritten; first difference " << diff
              << ", counts and next drafts " << (same_rounds ? "equal" : "DIFFER") << '\n';
    expect(diff < 0 && same_rounds, "a rejected draft changed committed state");
}

void lane_isolation(Model& model) {
    constexpr std::size_t kTokens = 160;
    const std::vector<TokenId> ids = prompt(7, 700);
    std::vector<std::vector<TokenId>> others;
    for (std::uint32_t i = 0; i < 8; ++i) { others.push_back(prompt(100 + i, 300 + 211 * i)); }
    auto program = model.program(3, 4, 4096, false);

    const Trace alone0 = solo(*program, ids, kTokens, false, true, 0);
    const Trace alone2 = solo(*program, ids, kTokens, false, true, 2);
    const auto crowd   = [&](std::uint32_t probe, std::uint32_t shift) {
        RoundLogits logits;
        Driver driver(*program, &logits);
        for (std::uint32_t lane = 0; lane < 4; ++lane) {
            driver.admit(lane, lane == probe ? ids : others[(lane + shift) % 8],
                         static_cast<std::uint32_t>(4 * kTokens));
        }
        driver.until({probe}, kTokens);
        Trace out = driver.trace(probe);
        driver.retire_all();
        return out;
    };
    const Trace crowd0 = crowd(0, 0);
    const Trace crowd2 = crowd(2, 3);
    Trace joined;
    {
        RoundLogits logits;
        Driver driver(*program, &logits);
        for (std::uint32_t lane = 1; lane < 4; ++lane) {
            driver.admit(lane, others[lane + 4], static_cast<std::uint32_t>(4 * kTokens));
        }
        for (int step = 0; step < 8; ++step) { driver.round(); }
        driver.admit(0, ids, static_cast<std::uint32_t>(4 * kTokens));
        driver.until({0}, kTokens);
        joined = driver.trace(0);
        driver.retire_all();
    }
    const long lane_index = first_difference(alone0, alone2, true, kTokens);
    const long neighbours = first_difference(crowd0, crowd2, true, kTokens);
    const long join       = first_difference(crowd0, joined, true, kTokens);
    std::cout << "MTP lane isolation (K=3) over " << kTokens << " tokens (-1 = none):\n"
              << "  lane 0 vs lane 2, B=1:             " << lane_index << '\n'
              << "  B=4 neighbours permuted, lane 0/2: " << neighbours << '\n'
              << "  B=4 joined after 8 rounds:         " << join << '\n';
    expect(lane_index < 0, "an MTP lane depends on its lane index");
    expect(neighbours < 0, "an MTP lane depends on its neighbours in one batch width");
    expect(join < 0, "an MTP lane depends on a neighbour's earlier rounds");
}

void graph_equals_eager(Model& model, std::uint32_t lanes) {
    constexpr std::size_t kTokens = 300;
    const std::vector<TokenId> ids = prompt(1, 1900); // frontier 1900 -> 2200 crosses 2047
    std::vector<std::vector<TokenId>> others;
    for (std::uint32_t i = 1; i < lanes; ++i) { others.push_back(prompt(50 + i, 1700 + 50 * i)); }
    const auto run = [&](bool graphs) {
        auto program = model.program(3, lanes, 4096, graphs);
        Driver driver(*program, nullptr);
        driver.admit(0, ids, kTokens + 16);
        for (std::uint32_t lane = 1; lane < lanes; ++lane) {
            driver.admit(lane, others[lane - 1], kTokens + 16);
        }
        driver.until({0}, kTokens);
        if (graphs) {
            const auto memory = program->memory_summary();
            std::cout << "MTP graphs (K=3, B<=" << lanes << "): allowance "
                      << memory.cuda_graph_allowance_bytes / 1048576.0 << " MiB, observed "
                      << memory.cuda_graph_observed_bytes / 1048576.0 << " MiB\n";
        }
        Trace out = driver.trace(0);
        driver.retire_all();
        return out;
    };
    const Trace eager = run(false);
    const Trace graph = run(true);
    const long diff   = first_difference(eager, graph, false);
    const bool same   = eager.counts == graph.counts && eager.drafts == graph.drafts;
    std::cout << "MTP graph == eager (B=" << lanes << "): " << eager.counts.size()
              << " rounds, first difference " << diff << ", counts and drafts "
              << (same ? "equal" : "DIFFER") << '\n';
    expect(diff < 0 && same, "MTP graph replay differs from eager rounds");
}

// A lane decodes to the last context position with MTP as without it: the round extents shrink
// near the end instead of the lane stopping early. The context (4,097) is not a multiple of the
// four-position index group or the 64-position page.
void context_end(Model& model) {
    constexpr std::uint32_t kContext = 4097;
    const std::vector<TokenId> ids   = prompt(11, kContext - 40);
    for (const bool graphs : {false, true}) {
        for (std::uint32_t k = 0; k <= 3; ++k) {
            auto program = model.program(k, 1, kContext, graphs);
            Driver driver(*program, nullptr);
            driver.admit(0, ids, 1U << 20);
            while (program->lanes[0].execution_frontier < kContext) { driver.round(); }
            const std::size_t tokens = driver.trace(0).tokens.size();
            driver.retire_all();
            std::cout << "context end (" << (graphs ? "graphs" : "eager") << ", K=" << k
                      << "): " << tokens << " tokens after a " << ids.size()
                      << "-token prompt in a " << kContext << "-position context\n";
            expect(tokens == kContext - ids.size() + 1U,
                   "a lane did not decode to the last context position");
        }
    }
}

// Acceptance and decode speed per K on each prompt, one lane, graphs, stopping at EOS.
void acceptance(Model& model, const std::vector<std::vector<TokenId>>& prompts,
                std::size_t max_new) {
    std::size_t longest = 0;
    for (const auto& ids : prompts) { longest = std::max(longest, ids.size()); }
    const auto context = static_cast<std::uint32_t>(longest + max_new) + 64U;
    std::vector<std::vector<TokenId>> baseline(prompts.size());
    for (std::uint32_t k = 0; k <= 3; ++k) {
        auto program = model.program(k, 1, context, true);
        for (std::size_t p = 0; p < prompts.size(); ++p) {
            Driver driver(*program, nullptr);
            driver.admit(0, prompts[p], static_cast<std::uint32_t>(max_new) + 16U);
            std::uint64_t drafted = 0, accepted = 0;
            std::size_t rounds = 0;
            std::uint64_t by_position[3] = {0, 0, 0};
            const auto start = std::chrono::steady_clock::now();
            while (driver.trace(0).tokens.size() < max_new &&
                   !is_eos(driver.trace(0).tokens.back())) {
                driver.round();
                const std::int32_t count = driver.trace(0).counts.back();
                drafted += k;
                accepted += static_cast<std::uint64_t>(count - 1);
                for (std::int32_t j = 0; j + 1 < count; ++j) { ++by_position[j]; }
                ++rounds;
            }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            const Trace trace = driver.trace(0);
            driver.retire_all();
            const std::size_t decoded = trace.tokens.size() - 1;
            if (k == 0) { baseline[p] = trace.tokens; }
            std::size_t diff = 0;
            while (diff < std::min(trace.tokens.size(), baseline[p].size()) &&
                   trace.tokens[diff] == baseline[p][diff]) {
                ++diff;
            }
            std::cout << "accept prompt " << p << " K=" << k << ": " << decoded << " tokens, "
                      << rounds << " rounds, " << static_cast<double>(decoded) / seconds
                      << " tok/s";
            if (k != 0) {
                std::cout << ", acceptance "
                          << (drafted == 0 ? 0.0 : static_cast<double>(accepted) / drafted)
                          << ", per position";
                for (std::uint32_t j = 0; j < k; ++j) {
                    std::cout << ' ' << static_cast<double>(by_position[j]) / rounds;
                }
                std::cout << ", tok/round " << static_cast<double>(decoded) / rounds
                          << ", equal to K=0 for " << diff << '/'
                          << std::min(trace.tokens.size(), baseline[p].size()) << " tokens";
            }
            std::cout << '\n' << std::flush;
        }
    }
}

// The draft head's logits over each prompt's prefill pairs, for the FP32 oracle.
class DraftDump final : public family::detail::SpanObserver {
public:
    explicit DraftDump(std::ofstream& out) : out_(out) {}
    void draft_readout(std::uint32_t first, const ninfer::Tensor& logits) override {
        if (first != next) { throw std::runtime_error("draft readout out of order"); }
        check(cudaDeviceSynchronize(), "draft readout sync");
        Logits column(kDomain);
        for (std::int64_t c = 0; c < logits.ne[1]; ++c) {
            check(cudaMemcpy(column.data(),
                             static_cast<const std::uint16_t*>(logits.data) + c * logits.ne[0],
                             kDomain * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
                  "draft readout copy");
            out_.write(reinterpret_cast<const char*>(column.data()),
                       static_cast<std::streamsize>(kDomain * sizeof(std::uint16_t)));
        }
        next += static_cast<std::uint32_t>(logits.ne[1]);
    }
    [[nodiscard]] bool every_position() const override { return true; }
    std::uint32_t next = 0;

private:
    std::ofstream& out_;
};

void dump_drafts(Model& model, const std::vector<std::vector<TokenId>>& prompts,
                 const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::size_t longest = 0;
    for (const auto& ids : prompts) { longest = std::max(longest, ids.size()); }
    auto program = model.program(3, 1, static_cast<std::uint32_t>(longest) + 64U, false);
    for (std::size_t p = 0; p < prompts.size(); ++p) {
        std::ofstream out(dir / ("draft-" + std::to_string(p) + ".bin"), std::ios::binary);
        DraftDump dump(out);
        Driver driver(*program, nullptr);
        program->observer = &dump;
        driver.admit(0, prompts[p], 2);
        program->observer = nullptr;
        driver.retire_all();
        std::cout << "prompt " << p << ": " << dump.next << " draft pairs\n";
        expect(dump.next + 1 == prompts[p].size(), "draft readout missed a pair");
    }
}

void bench(Model& model, const std::vector<std::vector<TokenId>>& prompts, std::size_t steps,
           std::uint32_t k, const std::vector<std::uint32_t>& lane_counts) {
    std::size_t longest = 0;
    for (const auto& ids : prompts) { longest = std::max(longest, ids.size()); }
    const std::uint32_t lanes_max = *std::max_element(lane_counts.begin(), lane_counts.end());
    const auto context = static_cast<std::uint32_t>(longest + (steps + 16) * (k + 1)) + 64U;
    auto program       = model.program(k, lanes_max, context, true);
    for (const std::uint32_t lanes : lane_counts) {
        Driver driver(*program, nullptr);
        std::vector<std::uint32_t> all;
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            driver.admit(lane, prompts[lane % prompts.size()],
                         static_cast<std::uint32_t>((steps + 16) * (k + 1)));
            all.push_back(lane);
        }
        for (int warm = 0; warm < 4; ++warm) { driver.round(); }
        std::size_t before = 0;
        for (const std::uint32_t lane : all) { before += driver.trace(lane).tokens.size(); }
        const auto epoch_ms = [] {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                .count();
        };
        const auto wall_start = epoch_ms();
        const auto start      = std::chrono::steady_clock::now();
        for (std::size_t step = 0; step < steps; ++step) { driver.round(); }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "window " << wall_start << ' ' << epoch_ms() << '\n';
        std::size_t after = 0;
        for (const std::uint32_t lane : all) { after += driver.trace(lane).tokens.size(); }
        driver.retire_all();
        const auto tokens = static_cast<double>(after - before);
        std::cout << "bench K=" << k << " B=" << lanes << " prompt<=" << longest << ": "
                  << 1000.0 * seconds / static_cast<double>(steps) << " ms/round, "
                  << tokens / static_cast<double>(steps * lanes) << " tok/round/lane, "
                  << tokens / seconds << " tok/s aggregate, " << tokens / seconds / lanes
                  << " tok/s per lane\n"
                  << std::flush;
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
    if (weights == nullptr || *weights == '\0' || !std::filesystem::exists(weights)) {
        std::cout << "SKIP: NINFER_QWEN4_35B_A3B_WEIGHTS does not name an artifact\n";
        return kSkip;
    }
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "plan") { // the minimum 8 x 262,144 rk4v4 reservation, by part, for K = 0..3
            for (std::uint32_t k = 0; k <= 3; ++k) {
                ninfer::EngineOptions options;
                options.max_context     = 262144;
                options.max_concurrency = 8;
                options.prefill_chunk   = argc > 2 ? std::stoul(argv[2]) : 2048;
                options.kv_cache        = kRk4v4;
                options.vision_mode     = ninfer::VisionMode::Off;
                if (k != 0) {
                    options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
                    options.speculative.draft_tokens = k;
                }
                const auto planner = family::detail::make_sequence_planner_impl<Variant>(options, {});
                const auto& curve  = planner->curve;
                const auto plan    = family::detail::build_sequence_plan<Variant>(
                    planner->inputs, curve.minimum_main_page_groups);
                const auto& p = *plan;
                std::cout << "K=" << k << ": minimum " << curve.minimum_main_page_groups
                          << " groups, reservation " << p.device_reservation_bytes
                          << " = persistent " << p.persistent_bytes << " + workspace "
                          << p.workspace_bytes << " + graphs " << p.graph_allowance_bytes
                          << "; per extra group "
                          << curve.reservation_bytes(curve.minimum_main_page_groups + 1) -
                                 curve.reservation_bytes(curve.minimum_main_page_groups)
                          << '\n';
            }
            return 0;
        }
        Model model{std::filesystem::path(weights), ninfer::VisionMode::On};
        if (mode == "image" && argc == 3) {
            image_greedy_rule(model, std::stoul(argv[2]));
        } else if (mode == "agree" && argc == 4) {
            const auto prompts = read_prompts(argv[2]);
            for (std::size_t p = 0; p < prompts.size(); ++p) {
                greedy_rule(model, prompts[p], std::stoul(argv[3]),
                            ("prompt " + std::to_string(p)).c_str());
            }
        } else if (mode == "accept" && argc == 4) {
            acceptance(model, read_prompts(argv[2]), std::stoul(argv[3]));
        } else if (mode == "drafts" && argc == 4) {
            dump_drafts(model, read_prompts(argv[2]), argv[3]);
        } else if (mode == "bench" && argc >= 6) {
            std::vector<std::uint32_t> lanes;
            for (int i = 5; i < argc; ++i) { lanes.push_back(std::stoul(argv[i])); }
            const auto prompts = read_prompts(argv[2]);
            std::stringstream drafts(argv[4]); // one K or a comma list
            for (std::string k; std::getline(drafts, k, ',');) {
                bench(model, prompts, std::stoul(argv[3]),
                      static_cast<std::uint32_t>(std::stoul(k)), lanes);
            }
        } else if (argc == 1) {
            greedy_rule(model, prompt(1, 900), 256, "synthetic");
            image_greedy_rule(model, 128);
            rollback(model);
            lane_isolation(model);
            graph_equals_eager(model, 1);
            graph_equals_eager(model, 3);
            context_end(model);
        } else {
            std::cerr << "usage: " << argv[0]
                      << " [image MAX_NEW | agree IDS MAX_NEW | accept IDS MAX_NEW |"
                         " drafts IDS OUT_DIR |"
                         " bench IDS STEPS K LANES...]\n";
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS\n";
    return 0;
}
