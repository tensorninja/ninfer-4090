// Performance bench for the gated residual (four-stream hyper-connection) Op at the Qwen4-35B-A3B
// geometry: S=4, H=2048, R=256, W8G32 down/up, BF16 inject.
//
// Each measurement is one CUDA Graph that issues `--calls` combine+read boundaries back to back,
// cycling through `--weight-sets` distinct weight sets so the weights stream from DRAM as they do
// in a 40-layer model (16 sets = 71 MiB of weights, about the RTX 4090's L2). The reported time is
// the minimum over repetitions of graph time divided by the call count.
//
//   ./ninfer_gated_residual_bench [--tokens 1,4,8,32,512,4096,8192] [--calls 32] [--reps 20]
#include "ninfer/ops/gated_residual.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {

constexpr int kS  = kGatedResidualStreams;
constexpr int kH  = kGatedResidualHidden;
constexpr int kHS = kS * kH;
constexpr int kR  = kGatedResidualRank;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

std::size_t w8_payload_bytes(int n, int k, std::size_t& scale_offset) {
    const std::size_t codes = static_cast<std::size_t>(n) * k;
    scale_offset            = (codes + 255) & ~static_cast<std::size_t>(255);
    return scale_offset + static_cast<std::size_t>(n) * (k / 32) * 2;
}

// Valid W8 payload: codes in [-127,127], positive binary16 scales near 1/256.
std::vector<std::uint8_t> make_w8(int n, int k, std::uint32_t seed, std::size_t& scale_offset) {
    std::vector<std::uint8_t> bytes(w8_payload_bytes(n, k, scale_offset));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> code(-127, 127);
    for (std::size_t i = 0; i < scale_offset; ++i) {
        bytes[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code(rng)));
    }
    for (std::size_t i = scale_offset; i + 1 < bytes.size(); i += 2) {
        bytes[i]     = 0x00;
        bytes[i + 1] = 0x1c; // 2^-8
    }
    return bytes;
}

Weight w8_view(void* payload, std::size_t bytes, std::size_t scale_offset, int n, int k) {
    Weight w;
    w.payload         = payload;
    w.payload_bytes   = bytes;
    w.qtype           = QType::W8G32_F16S;
    w.layout          = QuantLayout::RowSplit;
    w.scale_dtype     = DType::FP16;
    w.group_size      = 32;
    w.group           = 32;
    w.ndim            = 2;
    w.shape[0]        = n;
    w.shape[1]        = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.n               = n;
    w.k               = k;
    w.qdata           = payload;
    w.scales          = static_cast<std::uint8_t*>(payload) + scale_offset;
    return w;
}

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float scale) {
    std::vector<std::uint16_t> words(count);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, scale);
    for (auto& w : words) {
        const float f = normal(rng);
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        w = static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    return words;
}

std::vector<int> parse_list(const char* text) {
    std::vector<int> values;
    std::string s(text);
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t comma = s.find(',', pos);
        values.push_back(std::stoi(s.substr(pos, comma - pos)));
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
    }
    return values;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> tokens = {1, 4, 8, 32, 512, 4096, 8192};
    int calls               = 64;
    int reps                = 20;
    int sets                = 32; // 32 x 4.4 MB of weights exceeds the 72 MB L2
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--tokens")) { tokens = parse_list(argv[i + 1]); }
        else if (!std::strcmp(argv[i], "--calls")) { calls = std::atoi(argv[i + 1]); }
        else if (!std::strcmp(argv[i], "--reps")) { reps = std::atoi(argv[i + 1]); }
        else if (!std::strcmp(argv[i], "--weight-sets")) { sets = std::atoi(argv[i + 1]); }
    }

    std::size_t down_scale = 0, up_scale = 0;
    const auto down_host  = make_w8(kR, kHS, 1, down_scale);
    const auto up_host    = make_w8(kHS, kR, 2, up_scale);
    const auto norm_host  = random_bf16(kHS, 3, 0.5F);
    const auto inj_host   = random_bf16(static_cast<std::size_t>(kS) * kHS, 4, 0.05F);
    std::vector<void*> allocations;
    auto upload = [&](const void* data, std::size_t bytes) {
        void* p = nullptr;
        check(cudaMalloc(&p, bytes), "cudaMalloc");
        check(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice), "upload");
        allocations.push_back(p);
        return p;
    };
    std::vector<GatedResidualWeights> weights(sets);
    for (auto& w : weights) {
        w.down   = w8_view(upload(down_host.data(), down_host.size()), down_host.size(), down_scale,
                           kR, kHS);
        w.up     = w8_view(upload(up_host.data(), up_host.size()), up_host.size(), up_scale, kHS, kR);
        w.norm   = Tensor(upload(norm_host.data(), norm_host.size() * 2), DType::BF16, {kHS});
        w.inject = Tensor(upload(inj_host.data(), inj_host.size() * 2), DType::BF16, {kHS, kS});
    }

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    void* sync_words = nullptr;
    check(cudaMalloc(&sync_words, kGatedResidualSyncInts * sizeof(int)), "sync");
    check(cudaMemset(sync_words, 0, kGatedResidualSyncInts * sizeof(int)), "sync zero");
    allocations.push_back(sync_words);
    Tensor sync(sync_words, DType::I32, {kGatedResidualSyncInts});
    std::printf("%8s %12s %12s\n", "T", "us/call", "ns/token");
    for (const int T : tokens) {
        const auto h_host = random_bf16(static_cast<std::size_t>(kHS) * T, 5, 3.0F);
        const auto y_host = random_bf16(static_cast<std::size_t>(kH) * T, 6, 1.0F);
        std::vector<float> wp_host(static_cast<std::size_t>(kS) * T, 0.7F);
        void* h  = upload(h_host.data(), h_host.size() * 2);
        void* y  = upload(y_host.data(), y_host.size() * 2);
        void* wp = upload(wp_host.data(), wp_host.size() * 4);
        void* x  = nullptr;
        void* wo = nullptr;
        void* ws = nullptr;
        const std::size_t ws_bytes = ops::gated_residual_workspace_capacity_bytes(T, T);
        check(cudaMalloc(&x, static_cast<std::size_t>(kH) * T * 2), "x");
        check(cudaMalloc(&wo, static_cast<std::size_t>(kS) * T * 4), "w");
        check(cudaMalloc(&ws, ws_bytes), "workspace");
        Tensor th(h, DType::BF16, {kHS, T}), ty(y, DType::BF16, {kH, T}),
            twp(wp, DType::FP32, {kS, T}), tx(x, DType::BF16, {kH, T}), tw(wo, DType::FP32, {kS, T});
        WorkspaceArena arena(DeviceSpan{ws, ws_bytes});

        // In place, the residual drifts by w*y per call; values stay finite over the run.
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        for (int c = 0; c < calls; ++c) {
            ops::gated_residual_combine_read(th, ty, twp, weights[c % sets], 1.0e-6F, th, tx, tw,
                                             arena, sync, stream);
        }
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        check(cudaGraphLaunch(exec, stream), "warmup");
        float best = 1.0e30F;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(start, stream);
            cudaGraphLaunch(exec, stream);
            cudaEventRecord(stop, stream);
            check(cudaEventSynchronize(stop), "sync");
            float ms = 0.0F;
            cudaEventElapsedTime(&ms, start, stop);
            best = std::min(best, ms);
        }
        const double us = 1000.0 * best / calls;
        std::printf("%8d %12.2f %12.1f\n", T, us, 1000.0 * us / T);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(x);
        cudaFree(wo);
        cudaFree(ws);
    }
    for (void* p : allocations) { cudaFree(p); }
    cudaStreamDestroy(stream);
    return 0;
}
