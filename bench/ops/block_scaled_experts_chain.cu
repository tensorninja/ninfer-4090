#include "core/device.h"
#include "ninfer/ops/block_scaled_experts.h"
#include <cuda.h>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace ninfer;

namespace {
void check(CUresult r) {
    if (r != CUDA_SUCCESS) {
        const char* msg;
        cuGetErrorString(r, &msg);
        throw std::runtime_error(msg);
    }
}

// Map only the contiguous interval of experts the fixed captured routes can
// read. Addressing/strides remain those of full checkpoint banks. Distinct
// layers have distinct physical backing. No managed-memory page migration.
struct Plane {
    CUdeviceptr base = 0;
    size_t virt, off, size;
    CUmemGenericAllocationHandle handle;

    Plane(size_t stride, int first, int count) {
        CUmemAllocationProp prop{};
        prop.type     = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, 0};
        size_t g;
        check(cuMemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        auto up = [&](size_t n) { return (n + g - 1) / g * g; };
        virt    = up(128 * stride);
        off     = (first * stride / g) * g;
        size    = up((first + count) * stride) - off;
        check(cuMemAddressReserve(&base, virt, g, 0, 0));
        check(cuMemCreate(&handle, size, &prop, 0));
        check(cuMemMap(base + off, size, 0, handle, 0));
        CUmemAccessDesc d{};
        d.location = prop.location;
        d.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(cuMemSetAccess(base + off, size, &d, 1));
    }

    ~Plane() {
        cuMemUnmap(base + off, size);
        cuMemRelease(handle);
        cuMemAddressFree(base, virt);
    }
};

__global__ void init(uint8_t* p, int n, unsigned seed, bool nv, bool scale) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned v = (i ^ seed) * 0x7feb352du;
        v          = (v ^ (v >> 15)) * 0x846ca68bu;
        v ^= v >> 16;
        p[i] = scale ? (nv ? 50 + v % 8 : 122 + v % 3) : nv ? v : ((v & 128) | 40 + (v % 20));
    }
}

struct Layer {
    ops::ExpertBank bank[2];
    std::vector<std::unique_ptr<Plane>> planes;
    std::vector<DeviceBuffer> scalars;
};

int first(int l) { return (l * 7) % 104; }
} // namespace

int main() {
    DeviceContext ctx;
    std::array<Layer, 24> layers;
    size_t backed = 0;
    for (int l = 0; l < 24; l++) {
        bool nv     = l < 20;
        auto& layer = layers[l];
        int live    = l >= 6 && l < 18 ? 16 : 8;
        for (int b = 0; b < 2; b++) {
            int k      = b ? 1152 : 2304;
            auto& bank = layer.bank[b];
            for (int s = 0; s < 2; s++) {
                int cols      = k / (s ? (nv ? 16 : 32) : (nv ? 2 : 1));
                size_t stride = 2304 * cols;
                auto p        = std::make_unique<Plane>(stride, first(l), live);
                backed += p->size;
                auto ptr = reinterpret_cast<uint8_t*>(p->base);
                init<<<1024, 256, 0, ctx.stream>>>(ptr + first(l) * stride, live * stride,
                                                   7919 * l + 113 * b + s, nv, s);
                CUDA_CHECK(cudaGetLastError());
                (s ? bank.scales : bank.codes) =
                    Tensor(ptr, (s == nv) ? DType::FP8_E4M3FN : DType::U8, {cols, 2304, 128});
                layer.planes.push_back(std::move(p));
            }
            if (nv) {
                std::array<float, 128> a;
                a.fill(1);
                float denom = 64;
                auto& da    = layer.scalars.emplace_back(512);
                da.copy_from_host(a.data(), 512);
                bank.amax = Tensor(da.p, DType::FP32, {128});
                auto& dd  = layer.scalars.emplace_back(4);
                dd.copy_from_host(&denom, 4);
                bank.denominator = Tensor(dd.p, DType::FP32, {1});
            }
        }
    }
    std::vector<int> schedule;
    for (int l = 0; l < 6; l++) schedule.push_back(l);
    for (int p = 0; p < 3; p++)
        for (int l = 6; l < 18; l++) schedule.push_back(l);
    for (int l = 18; l < 24; l++) schedule.push_back(l);
    std::vector<int> ids;
    std::array<int, 24> visit{};
    for (int l : schedule) {
        int j = visit[l]++;
        for (int r = 0; r < 8; r++) ids.push_back(first(l) + 4 * j + (r * 5) % 8);
    }
    DeviceBuffer di(ids.size() * 4), dg(32), states(49 * 2304 * 2);
    di.copy_from_host(ids.data(), di.bytes);
    std::array<float, 8> gamma = {.7, .8, .9, 1, 1, 1.1, 1.2, 1.3};
    dg.copy_from_host(gamma.data(), 32);
    std::vector<uint16_t> x(2304, 0x3f80);
    states.copy_from_host(x.data(), x.size() * 2);
    Tensor gt(dg.p, DType::FP32, {8, 1});
    WorkspaceArena arena(
        ops::block_scaled_experts_workspace_capacity_bytes(ops::ExpertBlockFormat::Mxfp8, 1, 1));
    WorkspaceArena planes(4096);
    ctx.synchronize();
    for (int mode : {0, 1, 2}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA_CHECK(cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal));
        int n          = 0;
        double traffic = 0;
        for (int i = 0; i < 48; i++) {
            int l   = schedule[i];
            bool nv = l < 20;
            if ((mode == 1 && !nv) || (mode == 2 && nv)) continue;
            auto& b = layers[l].bank;
            auto* x = static_cast<uint16_t*>(states.p) + 2304 * n;
            Tensor xt(x, DType::BF16, {2304, 1}), ot(x + 2304, DType::BF16, {2304, 1}),
                it(static_cast<int*>(di.p) + 8 * i, DType::I32, {8, 1});
            auto f     = nv ? ops::ExpertBlockFormat::Nvfp4 : ops::ExpertBlockFormat::Mxfp8;
            auto scope = planes.scope();
            auto a     = ops::alloc_expert_activation(planes, f, 1);
            if (nv)
                ops::nvfp4_activation_quant(xt, a.codes, a.scales, a.amax, ctx.stream);
            else
                ops::mxfp8_activation_quant(xt, a.codes, a.scales, ctx.stream);
            ops::block_scaled_experts(a, it, gt, f, b[0], b[1], ot, arena, ctx.stream);
            traffic += 8. * 2304 * (2304 + 1152) * (nv ? .5625 : 1.03125);
            n++;
        }
        CUDA_CHECK(cudaStreamEndCapture(ctx.stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 5; i++) CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream));
        ctx.synchronize();
        CudaEventTimer timer(ctx);
        timer.start();
        for (int i = 0; i < 50; i++) CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream));
        double ms = timer.stop_ms() / 50;
        std::cout << "mode=" << mode << " visits=" << n << " backing_MiB=" << (backed >> 20)
                  << " ms=" << ms << " GB/s=" << traffic / ms / 1e6 << '\n';
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
}
