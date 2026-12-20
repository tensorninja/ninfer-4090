#include "ops/linear/bf16/bf16_projection.cuh"
#include "core/device.h"
#include <algorithm>

namespace ninfer::ops::detail {
namespace {
using namespace bf16_projection;

template <int K, int BN, bool F32, bool Narrow>
void launch(Bf16ProjectionGroup group, int count, int tokens, cudaStream_t stream) {
    constexpr int BM = Narrow ? 16 : 64;
    int m            = 0;
    for (int i = 0; i < count; ++i) m += (group.jobs[i].rows + BM - 1) / BM;
    for (long long first = 0; first < tokens; first += 65535 * BN) {
        dim3 grid(m, std::min(65535LL, (tokens - first + BN - 1) / BN));
        if constexpr (Narrow) {
            constexpr int bytes           = std::max(sizeof(float) * 16 * BN * (K / BK),
                                                     sizeof(Bf) * (16 + BN) * K / kPanelsPerWarp<K>);
            static const cudaError_t attr = cudaFuncSetAttribute(
                narrow<K, BN, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            CUDA_CHECK(attr);
            narrow<K, BN, F32>
                <<<grid, 32 * (K / BK) / kPanelsPerWarp<K>, bytes, stream>>>(group, tokens, first);
        } else
            wide<K, F32><<<grid, 256, 0, stream>>>(group, tokens, first);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int K, bool F32>
void launch_shape(Bf16ProjectionGroup group, int count, int tokens, cudaStream_t stream) {
    if (tokens <= 8)
        launch<K, 8, F32, true>(group, count, tokens, stream);
    else if (tokens <= (K == 3072 ? 64 : 32))
        launch<K, 32, F32, true>(group, count, tokens, stream);
    else
        launch<K, 64, F32, false>(group, count, tokens, stream);
}
} // namespace

void launch_bf16_projections(Bf16ProjectionGroup group, int count, int tokens, int k, bool fp32,
                             cudaStream_t stream) {
    if (fp32)
        launch_shape<2304, true>(group, count, tokens, stream);
    else if (k == 1176)
        launch<1176, 64, false, false>(group, count, tokens, stream);
    else if (k == 6144)
        launch<6144, 64, false, false>(group, count, tokens, stream);
    else if (k == 1200)
        launch<1200, 64, false, false>(group, count, tokens, stream);
    else if (k == 1024)
        launch<1024, 64, false, false>(group, count, tokens, stream);
    else if (k == 4096)
        launch<4096, 64, false, false>(group, count, tokens, stream);
    else if (k == 6656)
        launch<6656, 64, false, false>(group, count, tokens, stream);
    else if (k == 3072)
        launch_shape<3072, false>(group, count, tokens, stream);
    else if (k == 9216) {
        // The 32-column narrow kernel's partials exceed Ada's shared-memory budget.
        if (tokens <= 8)
            launch<9216, 8, false, true>(group, count, tokens, stream);
        else
            launch<9216, 64, false, false>(group, count, tokens, stream);
    } else
        launch_shape<2304, false>(group, count, tokens, stream);
}
} // namespace ninfer::ops::detail
