// Head-128 group-16 attention performance: paged causal GQA (BF16 and fq4g32 caches) for decode,
// speculative verify and prefill chunks, causal_swa over the ring, the head-256 Qwen3.8-27B
// paged GQA at the same contexts for comparison, and the 1M-token prefill attention estimate.
//
// Each configuration is a CUDA Graph of `inner` back-to-back launches. Rounds interleave every
// configuration of a group; the reported time is the minimum over rounds of the per-launch mean.
// Run under `flock /tmp/gpu-big.lock`.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/gqa_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::int32_t kPage    = kPagedKVPageSize;
constexpr int kRounds           = 7;
constexpr double kTargetRoundUs = 4000.0;
std::string g_filter; // optional label substrings, comma-separated, all required (argv[1])

enum class Kind { D128Bf16, D128Fq4, D256Bf16, D256Int8 };

const char* kind_name(Kind kind) {
    switch (kind) {
    case Kind::D128Bf16:
        return "d128-bf16";
    case Kind::D128Fq4:
        return "d128-fq4g32";
    case Kind::D256Bf16:
        return "d256-bf16";
    case Kind::D256Int8:
        return "d256-int8";
    }
    return "?";
}

struct Geometry {
    std::int32_t head_dim, q_heads, kv_heads;
};

Geometry geometry(Kind kind) {
    return kind == Kind::D128Bf16 || kind == Kind::D128Fq4 ? Geometry{128, 32, 2}
                                                           : Geometry{256, 24, 4};
}

// Bytes of K plus V for one position of one layer.
double position_bytes(Kind kind) {
    switch (kind) {
    case Kind::D128Bf16:
        return 2.0 * 2 * 128 * 2;
    case Kind::D128Fq4:
        return 2.0 * 2 * (64 + 16);
    case Kind::D256Bf16:
        return 2.0 * 4 * 256 * 2;
    case Kind::D256Int8:
        return 2.0 * 4 * (256 + 8);
    }
    return 0.0;
}

std::size_t free_device_bytes() {
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return free;
}

// Paged pool with `rows` disjoint block-table rows of `logical_pages` pages each.
class Pool {
public:
    Pool(Kind kind, std::int32_t rows, std::int32_t logical_pages)
        : kind_(kind), geometry_(geometry(kind)), rows_(rows), logical_pages_(logical_pages),
          physical_(rows * logical_pages) {
        const bool fq4               = kind == Kind::D128Fq4;
        const bool int8              = kind == Kind::D256Int8;
        const std::size_t code_bytes = fq4 ? 64 : int8 ? 256 : geometry_.head_dim * 2;
        const std::size_t meta_bytes = fq4 ? 16 : int8 ? 8 : 0;
        const std::size_t records =
            static_cast<std::size_t>(physical_) * kPage * geometry_.kv_heads;
        k_ = DeviceBuffer(records * code_bytes);
        v_ = DeviceBuffer(records * code_bytes);
        k_.fill(0x2c);
        v_.fill(0x2c);
        if (meta_bytes != 0) {
            km_ = DeviceBuffer(records * meta_bytes);
            vm_ = DeviceBuffer(records * meta_bytes);
            km_.fill(0x2c);
            vm_.fill(0x2c);
        }
        std::vector<std::int32_t> tables(static_cast<std::size_t>(physical_));
        std::iota(tables.begin(), tables.end(), 0);
        tables_ = DeviceBuffer(tables.size() * sizeof(std::int32_t));
        tables_.copy_from_host(tables.data(), tables_.bytes);
    }

    static std::size_t bytes(Kind kind, std::int32_t rows, std::int32_t logical_pages) {
        return static_cast<std::size_t>(position_bytes(kind)) * kPage * rows * logical_pages;
    }

    PagedKVBatchLayerView batch_view() {
        PagedKVBatchLayerView view;
        bind(view);
        view.block_tables = Tensor(tables_.p, DType::I32, {logical_pages_, rows_});
        return view;
    }

    PagedKVLayerView row_view() {
        PagedKVLayerView view;
        bind(view);
        view.block_table = Tensor(tables_.p, DType::I32, {logical_pages_});
        return view;
    }

private:
    template <class View>
    void bind(View& view) {
        const Geometry& g = geometry_;
        switch (kind_) {
        case Kind::D128Fq4:
            view.k_pages       = Tensor(k_.p, DType::U8, {64, kPage, 2, physical_});
            view.v_pages       = Tensor(v_.p, DType::U8, {64, kPage, 2, physical_});
            view.k_scale_pages = Tensor(km_.p, DType::FP16, {8, kPage, 2, physical_});
            view.v_scale_pages = Tensor(vm_.p, DType::FP16, {8, kPage, 2, physical_});
            view.quant_group   = 32;
            view.dtype         = DType::I8;
            view.fractional_q4 = true;
            break;
        case Kind::D256Int8:
            view.k_pages       = Tensor(k_.p, DType::I8, {256, kPage, 4, physical_});
            view.v_pages       = Tensor(v_.p, DType::I8, {256, kPage, 4, physical_});
            view.k_scale_pages = Tensor(km_.p, DType::FP16, {4, kPage, 4, physical_});
            view.v_scale_pages = Tensor(vm_.p, DType::FP16, {4, kPage, 4, physical_});
            view.quant_group   = 64;
            view.dtype         = DType::I8;
            break;
        default:
            view.k_pages = Tensor(k_.p, DType::BF16, {g.head_dim, kPage, g.kv_heads, physical_});
            view.v_pages = Tensor(v_.p, DType::BF16, {g.head_dim, kPage, g.kv_heads, physical_});
            view.dtype   = DType::BF16;
            break;
        }
        view.head_dim     = g.head_dim;
        view.num_kv_heads = g.kv_heads;
    }

    Kind kind_;
    Geometry geometry_;
    std::int32_t rows_, logical_pages_, physical_;
    DeviceBuffer k_, v_, km_, vm_, tables_;
};

// One captured configuration.
struct Config {
    std::string label;
    double flops = 0.0; // attention FLOPs of one launch
    double bytes = 0.0; // KV bytes read by one launch
    std::function<void(cudaStream_t)> launch;
    cudaGraphExec_t exec = nullptr;
    int inner            = 1;
    double best_us       = std::numeric_limits<double>::infinity();
};

class Group {
public:
    explicit Group(cudaStream_t stream) : stream_(stream) {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~Group() {
        for (Config& c : configs_) {
            if (c.exec != nullptr) { cudaGraphExecDestroy(c.exec); }
        }
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    void add(std::string label, double flops, double bytes,
             std::function<void(cudaStream_t)> launch) {
        // Every comma-separated part of the filter must occur in the label.
        for (std::size_t at = 0; at < g_filter.size();) {
            std::size_t end = g_filter.find(',', at);
            if (end == std::string::npos) { end = g_filter.size(); }
            if (label.find(g_filter.substr(at, end - at)) == std::string::npos) { return; }
            at = end + 1;
        }
        configs_.push_back({std::move(label), flops, bytes, std::move(launch)});
    }

    // Returns per-launch microseconds by label.
    std::map<std::string, double> run() {
        std::erase_if(configs_, [&](Config& c) {
            try {
                c.launch(stream_); // validates and warms
            } catch (const std::exception& error) {
                std::printf("%-58s skipped: %s\n", c.label.c_str(), error.what());
                return true;
            }
            return false;
        });
        for (Config& c : configs_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            const double single = time_eager(c.launch);
            c.inner = std::clamp(static_cast<int>(kTargetRoundUs / std::max(single, 1.0)), 1, 200);
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < c.inner; ++i) { c.launch(stream_); }
            CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&c.exec, graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaGraphLaunch(c.exec, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int round = 0; round < kRounds; ++round) {
            for (Config& c : configs_) {
                CUDA_CHECK(cudaEventRecord(start_, stream_));
                CUDA_CHECK(cudaGraphLaunch(c.exec, stream_));
                CUDA_CHECK(cudaEventRecord(stop_, stream_));
                CUDA_CHECK(cudaEventSynchronize(stop_));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
                c.best_us = std::min(c.best_us, 1000.0 * ms / c.inner);
            }
        }
        std::map<std::string, double> result;
        for (const Config& c : configs_) {
            std::printf("%-58s %11.2f us  %8.2f TFLOP/s  %8.1f GB/s\n", c.label.c_str(), c.best_us,
                        c.flops / c.best_us * 1e-6, c.bytes / c.best_us * 1e-3);
            result[c.label] = c.best_us;
        }
        std::fflush(stdout);
        return result;
    }

private:
    double time_eager(const std::function<void(cudaStream_t)>& launch) {
        CUDA_CHECK(cudaEventRecord(start_, stream_));
        launch(stream_);
        CUDA_CHECK(cudaEventRecord(stop_, stream_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return 1000.0 * ms;
    }

    cudaStream_t stream_;
    cudaEvent_t start_ = nullptr, stop_ = nullptr;
    std::vector<Config> configs_;
};

// Device inputs of one A1/causal_swa call.
struct Call {
    DeviceBuffer q, k, v, out, positions, rows, workspace;
    std::int32_t batch = 0, width = 0;
};

std::unique_ptr<Call> make_call(const Geometry& g, std::int32_t batch, std::int32_t width,
                                std::int32_t base, std::size_t workspace_bytes) {
    auto call                 = std::make_unique<Call>();
    call->batch               = batch;
    call->width               = width;
    const std::size_t columns = static_cast<std::size_t>(batch) * width;
    call->q                   = DeviceBuffer(columns * g.head_dim * g.q_heads * 2);
    call->out                 = DeviceBuffer(call->q.bytes);
    call->k                   = DeviceBuffer(columns * g.head_dim * g.kv_heads * 2);
    call->v                   = DeviceBuffer(call->k.bytes);
    call->q.fill(0x3c);
    call->k.fill(0x3c);
    call->v.fill(0x3c);
    std::vector<std::int32_t> positions(columns), rows(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        rows[b] = b;
        for (std::int32_t j = 0; j < width; ++j) { positions[b * width + j] = base + j; }
    }
    call->positions = DeviceBuffer(positions.size() * 4);
    call->positions.copy_from_host(positions.data(), call->positions.bytes);
    call->rows = DeviceBuffer(rows.size() * 4);
    call->rows.copy_from_host(rows.data(), call->rows.bytes);
    call->workspace = DeviceBuffer(std::max<std::size_t>(workspace_bytes, 256));
    return call;
}

double causal_flops(const Geometry& g, std::int32_t batch, std::int32_t width, std::int64_t base) {
    const double visible =
        static_cast<double>(width) * static_cast<double>(base) + 0.5 * width * (width + 1.0);
    return 4.0 * g.head_dim * g.q_heads * visible * batch;
}

// A1 (gqa_attention) of B rows at history `base` on a pool.
void add_paged(Group& group, std::vector<std::unique_ptr<Call>>& calls, Pool& pool, Kind kind,
               const std::string& label, std::int32_t batch, std::int32_t width,
               std::int32_t base) {
    const Geometry g = geometry(kind);
    const ops::GqaExecutionEnvelope envelope{static_cast<std::uint32_t>(base + width),
                                             static_cast<std::uint32_t>(base + width)};
    const DType dtype = kind == Kind::D128Bf16 || kind == Kind::D256Bf16 ? DType::BF16 : DType::I8;
    std::size_t workspace = 0;
    try {
        workspace = ops::gqa_attention_workspace_capacity_bytes(g.q_heads, dtype, envelope, batch,
                                                                width, width);
    } catch (const std::exception& error) {
        std::printf("%-58s skipped: %s\n", label.c_str(), error.what());
        return;
    }
    calls.push_back(make_call(g, batch, width, base, workspace));
    Call* call                       = calls.back().get();
    const PagedKVBatchLayerView view = pool.batch_view();
    const double bytes               = position_bytes(kind) * batch * (base + width);
    group.add(label + " ws=" + std::to_string(workspace), causal_flops(g, batch, width, base),
              bytes, [=](cudaStream_t stream) {
                  WorkspaceArena arena(DeviceSpan{call->workspace.p, call->workspace.bytes});
                  Tensor out(call->out.p, DType::BF16, {g.head_dim, g.q_heads, width, batch});
                  ops::gqa_attention(
                      Tensor(call->q.p, DType::BF16, {g.head_dim, g.q_heads, width, batch}),
                      Tensor(call->k.p, DType::BF16, {g.head_dim, g.kv_heads, width, batch}),
                      Tensor(call->v.p, DType::BF16, {g.head_dim, g.kv_heads, width, batch}),
                      Tensor(call->positions.p, DType::I32, {width, batch}), Tensor{},
                      Tensor(call->rows.p, DType::I32, {batch}),
                      g.head_dim == 128 ? 0.08838834764831845f : 0.0625f, view, envelope, arena,
                      out, stream);
              });
}

std::string context_name(std::int64_t keys) {
    if (keys >= 1048576 && keys % 1048576 == 0) { return std::to_string(keys / 1048576) + "M"; }
    if (keys % 1024 == 0) { return std::to_string(keys / 1024) + "K"; }
    return std::to_string(keys);
}

// Decision branch passes: one segmented call against the same segments as separate B=1 calls
// (A1/causal_swa per segment, which also append to the cache, as a branch-at-a-time route would).
struct SegmentLayout {
    std::string name;
    std::vector<std::int32_t> lengths;
};

std::vector<SegmentLayout> segment_layouts() {
    return {
        {"S=1 N=32", {32}},
        {"S=16 N=1024 mixed", {7, 120, 33, 64, 1, 90, 45, 200, 16, 75, 3, 128, 50, 100, 12, 80}},
        {"S=64 N=1024 T=16", std::vector<std::int32_t>(64, 16)},
    };
}

DeviceBuffer segment_table(const std::vector<std::int32_t>& lengths) {
    std::vector<std::int32_t> pairs;
    std::int32_t start = 0;
    for (std::int32_t t : lengths) {
        pairs.push_back(start);
        pairs.push_back(t);
        start += t;
    }
    DeviceBuffer buffer(pairs.size() * sizeof(std::int32_t));
    buffer.copy_from_host(pairs.data(), buffer.bytes);
    return buffer;
}

void run_segmented(cudaStream_t stream) {
    constexpr float kScale = 0.08838834764831845f;
    const Geometry g{128, 32, 2};
    const auto layouts = segment_layouts();
    std::vector<DeviceBuffer> tables;
    for (const SegmentLayout& layout : layouts) { tables.push_back(segment_table(layout.lengths)); }
    const auto columns = [](const SegmentLayout& layout) {
        return std::accumulate(layout.lengths.begin(), layout.lengths.end(), 0);
    };
    const auto flops = [&](const SegmentLayout& layout, std::int32_t prefix) {
        double total = 0.0;
        for (std::int32_t t : layout.lengths) { total += causal_flops(g, 1, t, prefix); }
        return total;
    };

    for (Kind kind : {Kind::D128Fq4, Kind::D128Bf16}) {
        for (std::int32_t prefix : {2048, 8192, 32768}) {
            Pool pool(kind, 1, (prefix + 1024) / kPage + 2);
            const PagedKVBatchLayerView view = pool.batch_view();
            const DType dtype                = kind == Kind::D128Bf16 ? DType::BF16 : DType::I8;
            Group group(stream);
            std::vector<std::unique_ptr<Call>> calls;
            for (std::size_t li = 0; li < layouts.size(); ++li) {
                const SegmentLayout& layout = layouts[li];
                const std::int32_t n        = columns(layout);
                const std::int32_t s        = static_cast<std::int32_t>(layout.lengths.size());
                const std::string label     = std::string(kind_name(kind)) +
                                          " segmented prefix=" + context_name(prefix) + " " +
                                          layout.name;
                const std::size_t workspace =
                    ops::gqa_attention_segmented_workspace_capacity_bytes(32, dtype, n);
                calls.push_back(make_call(g, 1, n, prefix, workspace));
                Call* call         = calls.back().get();
                void* segments     = tables[li].p;
                const double bytes = position_bytes(kind) * prefix;
                const double work  = flops(layout, prefix);
                group.add(
                    label + " ws=" + std::to_string(workspace), work, bytes, [=](cudaStream_t st) {
                        WorkspaceArena arena(DeviceSpan{call->workspace.p, call->workspace.bytes});
                        Tensor out(call->out.p, DType::BF16, {128, 32, n});
                        ops::gqa_attention_segmented(Tensor(call->q.p, DType::BF16, {128, 32, n}),
                                                     Tensor(call->k.p, DType::BF16, {128, 2, n}),
                                                     Tensor(call->v.p, DType::BF16, {128, 2, n}),
                                                     Tensor(segments, DType::I32, {2, s}),
                                                     Tensor(call->rows.p, DType::I32, {1}), prefix,
                                                     kScale, view, arena, out, st);
                    });

                // Per-segment A1 calls of width T_s at the same history.
                const std::int32_t widest =
                    *std::max_element(layout.lengths.begin(), layout.lengths.end());
                const ops::GqaExecutionEnvelope envelope{
                    static_cast<std::uint32_t>(prefix + widest),
                    static_cast<std::uint32_t>(prefix + widest)};
                const std::size_t alone_ws = ops::gqa_attention_workspace_capacity_bytes(
                    32, dtype, envelope, 1, widest, widest);
                calls.push_back(make_call(g, 1, n, prefix, alone_ws));
                Call* alone                       = calls.back().get();
                const std::vector<std::int32_t> t = layout.lengths;
                group.add(std::string(kind_name(kind)) +
                              " per-segment A1 prefix=" + context_name(prefix) + " " + layout.name,
                          work, bytes * s, [=](cudaStream_t st) {
                              std::int32_t c = 0;
                              for (std::int32_t width : t) {
                                  WorkspaceArena arena(
                                      DeviceSpan{alone->workspace.p, alone->workspace.bytes});
                                  const auto at = [&](const DeviceBuffer& b, std::int32_t heads) {
                                      return static_cast<char*>(b.p) +
                                             static_cast<std::size_t>(c) * 128 * heads * 2;
                                  };
                                  Tensor out(at(alone->out, 32), DType::BF16, {128, 32, width, 1});
                                  ops::gqa_attention(
                                      Tensor(at(alone->q, 32), DType::BF16, {128, 32, width, 1}),
                                      Tensor(at(alone->k, 2), DType::BF16, {128, 2, width, 1}),
                                      Tensor(at(alone->v, 2), DType::BF16, {128, 2, width, 1}),
                                      Tensor(alone->positions.p, DType::I32, {width, 1}), Tensor{},
                                      Tensor(alone->rows.p, DType::I32, {1}), kScale, view,
                                      envelope, arena, out, st);
                                  c += width;
                              }
                          });
            }
            group.run();
        }
    }

    // causal_swa_segmented over a full ring window.
    DeviceBuffer ring_k(static_cast<std::size_t>(128) * 2048 * 2 * 2);
    DeviceBuffer ring_v(ring_k.bytes);
    ring_k.fill(0x3c);
    ring_v.fill(0x3c);
    CyclicKVCacheLayerView ring;
    ring.k                         = Tensor(ring_k.p, DType::BF16, {128, 2048, 2, 1});
    ring.v                         = Tensor(ring_v.p, DType::BF16, {128, 2048, 2, 1});
    ring.capacity                  = 2048;
    ring.padded_capacity           = 2048;
    ring.num_kv_heads              = 2;
    ring.head_dim                  = 128;
    ring.lane_capacity             = 1;
    constexpr std::int32_t kPrefix = 100000;
    Group group(stream);
    std::vector<std::unique_ptr<Call>> calls;
    for (std::size_t li = 0; li < layouts.size(); ++li) {
        const SegmentLayout& layout = layouts[li];
        const std::int32_t n        = columns(layout);
        const std::int32_t s        = static_cast<std::int32_t>(layout.lengths.size());
        const double work           = 4.0 * 128 * 32 * 2048.0 * n; // full window per column
        const double bytes          = 2.0 * 2 * 128 * 2 * 2047.0;
        const std::size_t workspace = ops::causal_swa_segmented_workspace_capacity_bytes(n);
        calls.push_back(make_call(g, 1, n, kPrefix, workspace));
        Call* call     = calls.back().get();
        void* segments = tables[li].p;
        group.add("swa segmented " + layout.name + " ws=" + std::to_string(workspace), work, bytes,
                  [=](cudaStream_t st) {
                      WorkspaceArena arena(DeviceSpan{call->workspace.p, call->workspace.bytes});
                      Tensor out(call->out.p, DType::BF16, {128, 32, n});
                      ops::causal_swa_segmented(Tensor(call->q.p, DType::BF16, {128, 32, n}),
                                                Tensor(call->k.p, DType::BF16, {128, 2, n}),
                                                Tensor(call->v.p, DType::BF16, {128, 2, n}),
                                                Tensor(segments, DType::I32, {2, s}),
                                                Tensor(call->rows.p, DType::I32, {1}), kPrefix,
                                                kScale, ring, arena, out, st);
                  });

        // Per-segment causal_swa calls (each writes its columns into the ring).
        const std::int32_t widest = *std::max_element(layout.lengths.begin(), layout.lengths.end());
        const std::size_t alone_ws = ops::causal_swa_workspace_capacity_bytes(1, widest, widest);
        calls.push_back(make_call(g, 1, n, kPrefix, alone_ws));
        Call* alone                       = calls.back().get();
        const std::vector<std::int32_t> t = layout.lengths;
        group.add("swa per-segment " + layout.name, work, bytes * s, [=](cudaStream_t st) {
            std::int32_t c = 0;
            for (std::int32_t width : t) {
                WorkspaceArena arena(DeviceSpan{alone->workspace.p, alone->workspace.bytes});
                const auto at = [&](const DeviceBuffer& b, std::int32_t heads) {
                    return static_cast<char*>(b.p) + static_cast<std::size_t>(c) * 128 * heads * 2;
                };
                Tensor out(at(alone->out, 32), DType::BF16, {128, 32, width, 1});
                ops::causal_swa(Tensor(at(alone->q, 32), DType::BF16, {128, 32, width, 1}),
                                Tensor(at(alone->k, 2), DType::BF16, {128, 2, width, 1}),
                                Tensor(at(alone->v, 2), DType::BF16, {128, 2, width, 1}),
                                Tensor(alone->positions.p, DType::I32, {width, 1}), Tensor{},
                                Tensor(alone->rows.p, DType::I32, {1}), kScale, ring, arena, out,
                                st);
                c += width;
            }
        });
    }
    group.run();
}

int main_impl() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, %d SMs\n", prop.name, prop.multiProcessorCount);

    // Decode (W=1) and verify (W=16) at each context; prefill chunks at each history.
    const std::vector<std::int32_t> contexts = {4096, 32768, 131072, 262144, 1048576 - 16};
    std::map<std::string, double> results;
    for (Kind kind : {Kind::D128Fq4, Kind::D128Bf16, Kind::D256Int8, Kind::D256Bf16}) {
        for (std::int32_t context : contexts) {
            const bool d256 = kind == Kind::D256Bf16 || kind == Kind::D256Int8;
            if (d256 && context > 262144) { continue; }
            std::int32_t rows        = 8;
            const std::int32_t pages = (context + 16) / kPage + 2;
            while (rows > 1 &&
                   Pool::bytes(kind, rows, pages) + (512u << 20) > free_device_bytes()) {
                rows /= 2;
            }
            if (Pool::bytes(kind, rows, pages) + (512u << 20) > free_device_bytes()) { continue; }
            Pool pool(kind, rows, pages);
            Group group(stream);
            std::vector<std::unique_ptr<Call>> calls;
            for (std::int32_t batch : {1, 4, 8}) {
                if (batch > rows) {
                    std::printf("%s ctx=%s B=%d skipped: device memory\n", kind_name(kind),
                                context_name(context).c_str(), batch);
                    continue;
                }
                const std::string base = std::string(kind_name(kind)) +
                                         " ctx=" + context_name(context) +
                                         " B=" + std::to_string(batch);
                add_paged(group, calls, pool, kind, base + " decode W=1", batch, 1, context - 1);
                for (std::int32_t width : {8, 12, 16}) {
                    if (d256 && width != 16) { continue; }
                    add_paged(group, calls, pool, kind, base + " verify W=" + std::to_string(width),
                              batch, width, context - width);
                }
            }
            const auto r = group.run();
            results.insert(r.begin(), r.end());
        }
    }

    // Prefill chunks (B=1) at histories up to the 1M visible-key envelope.
    const std::vector<std::int32_t> histories = {0, 32768, 131072, 524288, 1048576};
    std::map<std::pair<std::int32_t, std::int32_t>, double> prefill_us; // (chunk, history)
    for (Kind kind : {Kind::D128Fq4, Kind::D128Bf16, Kind::D256Int8, Kind::D256Bf16}) {
        const bool d256 = kind == Kind::D256Bf16 || kind == Kind::D256Int8;
        for (std::int32_t history : histories) {
            if (d256 && history > 131072) { continue; }
            const std::int32_t pages = (std::min(history, 1048576 - 8192) + 8192) / kPage + 2;
            if (Pool::bytes(kind, 1, pages) + (1u << 30) > free_device_bytes()) { continue; }
            Pool pool(kind, 1, pages);
            Group group(stream);
            std::vector<std::unique_ptr<Call>> calls;
            for (std::int32_t chunk : {2048, 4096, 8192}) {
                const std::int32_t base = history == 1048576 ? history - chunk : history;
                const std::string label = std::string(kind_name(kind)) +
                                          " prefill W=" + std::to_string(chunk) +
                                          " history=" + context_name(base);
                add_paged(group, calls, pool, kind, label, 1, chunk, base);
            }
            for (const auto& [label, us] : group.run()) {
                results[label] = us;
                if (kind == Kind::D128Fq4 || kind == Kind::D128Bf16) {
                    for (std::int32_t chunk : {2048, 4096, 8192}) {
                        const std::int32_t base  = history == 1048576 ? history - chunk : history;
                        const std::string prefix = std::string(kind_name(kind)) +
                                                   " prefill W=" + std::to_string(chunk) +
                                                   " history=" + context_name(base) + " ";
                        if (label.rfind(prefix, 0) == 0) {
                            prefill_us[{chunk * (kind == Kind::D128Fq4 ? 1 : -1), base}] = us;
                        }
                    }
                }
            }
        }
    }

    // causal_swa: decode and verify at a full window, prefill chunks.
    double swa_chunk_us[3] = {};
    {
        constexpr std::int32_t kLanes = 8;
        DeviceBuffer ring_k(static_cast<std::size_t>(128) * 2048 * 2 * kLanes * 2);
        DeviceBuffer ring_v(ring_k.bytes);
        ring_k.fill(0x3c);
        ring_v.fill(0x3c);
        CyclicKVCacheLayerView ring;
        ring.k               = Tensor(ring_k.p, DType::BF16, {128, 2048, 2, kLanes});
        ring.v               = Tensor(ring_v.p, DType::BF16, {128, 2048, 2, kLanes});
        ring.capacity        = 2048;
        ring.padded_capacity = 2048;
        ring.num_kv_heads    = 2;
        ring.head_dim        = 128;
        ring.lane_capacity   = kLanes;
        const Geometry g{128, 32, 2};
        Group group(stream);
        std::vector<std::unique_ptr<Call>> calls;
        const auto add = [&](const std::string& label, std::int32_t batch, std::int32_t width) {
            const std::size_t workspace =
                ops::causal_swa_workspace_capacity_bytes(batch, width, width);
            calls.push_back(make_call(g, batch, width, 100000, workspace));
            Call* call        = calls.back().get();
            const double keys = static_cast<double>(width) * 2048.0;
            group.add(label + " ws=" + std::to_string(workspace), 4.0 * 128 * 32 * keys * batch,
                      2.0 * 2 * 128 * 2 * (2047.0 + width) * batch, [=](cudaStream_t s) {
                          WorkspaceArena arena(
                              DeviceSpan{call->workspace.p, call->workspace.bytes});
                          Tensor out(call->out.p, DType::BF16, {128, 32, width, batch});
                          ops::causal_swa(Tensor(call->q.p, DType::BF16, {128, 32, width, batch}),
                                          Tensor(call->k.p, DType::BF16, {128, 2, width, batch}),
                                          Tensor(call->v.p, DType::BF16, {128, 2, width, batch}),
                                          Tensor(call->positions.p, DType::I32, {width, batch}),
                                          Tensor{}, Tensor(call->rows.p, DType::I32, {batch}),
                                          0.08838834764831845f, ring, arena, out, s);
                      });
        };
        for (std::int32_t batch : {1, 4, 8}) {
            add("swa decode W=1 B=" + std::to_string(batch), batch, 1);
            for (std::int32_t width : {8, 12, 16}) {
                add("swa verify W=" + std::to_string(width) + " B=" + std::to_string(batch), batch,
                    width);
            }
        }
        for (std::int32_t chunk : {2048, 4096, 8192}) {
            add("swa prefill W=" + std::to_string(chunk), 1, chunk);
        }
        const auto r = group.run();
        int index    = 0;
        for (std::int32_t chunk : {2048, 4096, 8192}) {
            for (const auto& [label, us] : r) {
                if (label.rfind("swa prefill W=" + std::to_string(chunk) + " ", 0) == 0) {
                    swa_chunk_us[index] = us;
                }
            }
            ++index;
        }
    }

    run_segmented(stream);

    // 1M-token prefill attention estimate: 8192-token chunks, piecewise-linear chunk time in
    // history between the measured histories, 13 global and 39 sliding layers.
    for (int fq4 = 1; fq4 >= 0; --fq4) {
        const std::int32_t chunk = 8192;
        std::vector<std::pair<double, double>> points;
        for (std::int32_t history : histories) {
            const std::int32_t base = history == 1048576 ? history - chunk : history;
            const auto it           = prefill_us.find({fq4 ? chunk : -chunk, base});
            if (it != prefill_us.end()) { points.emplace_back(base, it->second); }
        }
        if (points.size() < 2) { continue; }
        double global_us = 0.0;
        for (std::int64_t base = 0; base + chunk <= 1048576; base += chunk) {
            std::size_t i = 1;
            while (i + 1 < points.size() && points[i].first < base) { ++i; }
            const auto [x0, y0] = points[i - 1];
            const auto [x1, y1] = points[i];
            global_us += y0 + (y1 - y0) * (static_cast<double>(base) - x0) / (x1 - x0);
        }
        const double swa_us = swa_chunk_us[2] * (1048576 / chunk);
        std::printf(
            "1M prefill attention estimate (%s global KV, chunk 8192): global %.1f s/layer, "
            "13 global layers %.1f s, 39 sliding layers %.1f s, total %.1f s\n",
            fq4 ? "fq4g32" : "bf16", global_us * 1e-6, 13 * global_us * 1e-6, 39 * swa_us * 1e-6,
            (13 * global_us + 39 * swa_us) * 1e-6);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1) { g_filter = argv[1]; }
    try {
        return main_impl();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
