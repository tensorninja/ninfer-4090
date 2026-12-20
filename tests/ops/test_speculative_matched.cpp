// speculative_accept_matched_drafts against its contract: every column draw equals sample(Top64)
// of that column alone, with token_counts plus the draft prefix and the key (seed, L+j+1, Decode);
// the licensed prefix, counts and token-count updates follow from those draws.
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "core/arena.h"
#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;

template <class T>
struct Managed {
    T* p = nullptr;

    explicit Managed(std::size_t n) {
        CUDA_CHECK(cudaMallocManaged(&p, std::max<std::size_t>(n, 1) * sizeof(T)));
    }

    ~Managed() { cudaFree(p); }

    Managed(const Managed&)            = delete;
    Managed& operator=(const Managed&) = delete;

    T& operator[](std::size_t i) { return p[i]; }
};

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct Case {
    int domain, width, batch;
    unsigned seed;
};

// sample(Top64) of one logits column under `config`, with `counts` as its token counts.
int reference_draw(const __nv_bfloat16* column, int rows, int domain, ops::SamplingConfig config,
                   const std::vector<int>& counts, int position, WorkspaceArena& workspace) {
    Managed<int> device_counts(domain), out(1), logical(1);
    Managed<ops::SamplingConfig> cfg(1);
    std::copy(counts.begin(), counts.end(), device_counts.p);
    // A row without token_counts still penalizes its draft prefix, carried in `counts`.
    config.token_counts = device_counts.p;
    cfg[0]              = config;
    logical[0]          = position;
    Tensor logits{const_cast<__nv_bfloat16*>(column), DType::BF16, {rows, 1}};
    Tensor sampled{out.p, DType::I32, {1}}, positions{logical.p, DType::I32, {1}};
    ops::sample(logits, sampled, domain, ops::SamplerCandidates::Top64, cfg.p, positions,
                ops::kSamplePurposeDecode, workspace, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    return out[0];
}

void exercise(const Case& c) {
    std::mt19937 rng(c.seed);
    const int rows = c.domain + 64, w = c.width, b = c.batch;
    Managed<__nv_bfloat16> logits(std::size_t(rows) * w * b);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (std::size_t i = 0; i < std::size_t(rows) * w * b; ++i) {
        // A few hot tokens per column so draws are neither deterministic nor flat.
        const int v = int(i % rows);
        logits[i] = __float2bfloat16(normal(rng) * 1.5f + (v % 997 == 3 ? 9.f + normal(rng) : 0.f));
    }
    Managed<int> ids(w * b), valid(b), lengths(b), licensed(w * b), counts_out(b), accepted(b);
    Managed<ops::SamplingConfig> configs(b);
    std::vector<Managed<int>*> token_counts;
    std::vector<std::vector<int>> host_counts(b);
    const std::size_t sample_bytes =
        ops::sampling_workspace_capacity_bytes(c.domain, 1, 1, ops::SamplerCandidates::Top64);
    WorkspaceArena reference_workspace(std::max<std::size_t>(sample_bytes, 256));
    std::vector<std::vector<int>> expected(b);
    for (int r = 0; r < b; ++r) {
        ops::SamplingConfig cfg{};
        switch ((r + c.seed) % 5) {
        case 0:
            break; // greedy
        case 1:
            cfg.temperature = 1.0f;
            break;
        case 2:
            cfg.temperature = 0.7f, cfg.top_k = 20, cfg.top_p = 0.9f;
            break;
        case 3:
            cfg.temperature = 1.2f, cfg.min_p = 0.02f, cfg.presence_penalty = 1.5f;
            break;
        default:
            cfg.temperature = 0.9f, cfg.frequency_penalty = 2.0f, cfg.presence_penalty = 0.5f;
        }
        cfg.seed = 1000ull * c.seed + r;
        host_counts[r].assign(c.domain, 0);
        for (int v = 3; v < c.domain; v += 997) host_counts[r][v] = int(rng() % 3);
        auto* counts = new Managed<int>(c.domain);
        std::copy(host_counts[r].begin(), host_counts[r].end(), counts->p);
        token_counts.push_back(counts);
        cfg.token_counts = r % 3 != 1 ? counts->p : nullptr;
        configs[r]       = cfg;
        valid[r]         = 1 + int(rng() % w);
        lengths[r]       = 100 + int(rng() % 5000);
        // Drafts follow the reference draws for a random depth, then diverge.
        const int depth = int(rng() % (w + 1));
        ids[r * w]      = int(rng() % c.domain);
        std::vector<int> prefix_counts =
            cfg.token_counts ? host_counts[r] : std::vector<int>(c.domain, 0);
        for (int j = 0; j < w; ++j) {
            const __nv_bfloat16* column = logits.p + std::size_t(r * w + j) * rows;
            const int t                 = reference_draw(column, rows, c.domain, cfg, prefix_counts,
                                                         lengths[r] + j + 1, reference_workspace);
            expected[r].push_back(t);
            if (j + 1 < w) {
                const int d        = j < depth ? t : (t + 1 + int(rng() % 50)) % c.domain;
                ids[r * w + j + 1] = d;
                ++prefix_counts[d];
            }
        }
    }
    WorkspaceArena workspace(
        ops::speculative_accept_matched_drafts_workspace_capacity_bytes(c.domain, 16, 8));
    Tensor tl{logits.p, DType::BF16, {rows, w, b}}, tid{ids.p, DType::I32, {w, b}},
        tv{valid.p, DType::I32, {b}}, tlen{lengths.p, DType::I32, {b}},
        tlic{licensed.p, DType::I32, {w, b}}, tcnt{counts_out.p, DType::I32, {b}},
        tacc{accepted.p, DType::I32, {b}};
    ops::speculative_accept_matched_drafts(tl, tid, tv, tlen, tlic, tcnt, tacc, c.domain, configs.p,
                                           workspace, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int total_accepted = 0;
    for (int r = 0; r < b; ++r) {
        int a = 0;
        while (a + 1 < valid[r] && ids[r * w + a + 1] == expected[r][a]) ++a;
        const std::string where = "row " + std::to_string(r) + " W=" + std::to_string(w);
        check(accepted[r] == a,
              where + ": accepted " + std::to_string(accepted[r]) + " != " + std::to_string(a));
        check(counts_out[r] == a + 1, where + ": licensed count");
        for (int j = 0; j < w; ++j)
            check(licensed[r * w + j] == (j <= a ? expected[r][j] : 0),
                  where + ": licensed token " + std::to_string(j));
        std::vector<int> want = host_counts[r];
        if (configs[r].temperature > 0 && configs[r].token_counts)
            for (int j = 0; j <= a; ++j) ++want[expected[r][j]];
        check(std::equal(want.begin(), want.end(), token_counts[r]->p), where + ": token counts");
        total_accepted += a;
    }
    for (auto* p : token_counts) delete p;
    std::cout << "domain " << c.domain << " W=" << w << " B=" << b << " accepted " << total_accepted
              << '\n';
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    for (unsigned s = 1; s <= 3; ++s) {
        exercise({202048, 16, 8, s});
        exercise({202048, 4, 3, s + 10});
        exercise({5000, 2, 1, s + 20});
        exercise({5000, 9, 5, s + 30});
    }
    std::cout << "speculative_accept_matched_drafts: ok\n";
}
