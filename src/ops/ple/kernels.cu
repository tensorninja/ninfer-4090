#include "ops/ple/launch.h"
#include "ops/common/packed_segments.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {
using bf        = __nv_bfloat16;
constexpr int H = 2048, C = 4 * H;

void checked(const char* label) {
    auto e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(e));
}

__device__ int segment_of(int t, const int* segments, int lanes) {
    // At most eight ordered starts, including duplicate starts for empty segments.
    int b = 0;
    while (b + 1 < lanes && t >= segments[2 * (b + 1)]) ++b;
    return b;
}

template <bool Shared = false>
__global__ void hash_rows(const int* ids, const int* seg, const int* tail, NgramHashParameters p,
                          int* rows, int n, int lanes) {
    int t = blockIdx.x * 8 + threadIdx.x / 16, h = threadIdx.x % 16;
    if (t >= n) return;
    int b   = Shared ? packed_segment(seg, lanes, t) : segment_of(t, seg, lanes),
        pos = t - seg[2 * b];
    if constexpr (Shared) b = 0;
    int prev  = pos ? ids[t - 1] : tail[2 * b + 1];
    int older = pos >= 2 ? ids[t - 2] : tail[2 * b + pos];
    auto mix  = ids[t] * p.multipliers[0] ^ prev * p.multipliers[1];
    if (h >= 8) mix ^= (prev == p.eos ? p.eos : older) * p.multipliers[2];
    rows[std::size_t(t) * 16 + h] = p.offsets[h] + mix % p.sizes[h];
}

__global__ void hash_tail(const int* ids, const int* seg, int* tail, int lanes) {
    int b = threadIdx.x;
    if (b >= lanes) return;
    int len = seg[2 * b + 1], end = seg[2 * b] + len;
    if (len) {
        tail[2 * b]     = len == 1 ? tail[2 * b + 1] : ids[end - 2];
        tail[2 * b + 1] = ids[end - 1];
    }
}

// Fetch the whole record cooperatively; do not issue separate PCIe reads for each scalar,
// nor a separate scale-plane read. Q4 is 17 words, W8 is 34. No access beyond the last row.
template <bool Q4>
__global__ void lookup(const unsigned* records, const int* rows, bf* embedding) {
    constexpr int words = Q4 ? 17 : 34, threads = Q4 ? 32 : 64;
    __shared__ unsigned record[words];
    auto row = std::size_t(blockIdx.x) * 16 + blockIdx.y;
    int i    = threadIdx.x;
    if (i < words) record[i] = records[std::size_t(rows[row]) * words + i];
    __syncthreads();
#pragma unroll
    for (int j = i; j < 128; j += threads) {
        constexpr int per_word = Q4 ? 8 : 4, bits = Q4 ? 4 : 8;
        int u      = (record[j / per_word] >> ((j % per_word) * bits)) & ((1 << bits) - 1);
        int q      = (u ^ (1 << (bits - 1))) - (1 << (bits - 1));
        int group  = j / (Q4 ? 64 : 32);
        auto scale = __ushort_as_half(record[128 / per_word + group / 2] >> (16 * (group % 2)));
        embedding[row * 128 + j] = __float2bfloat16_rn(float(q) * __half2float(scale));
    }
}

__device__ float sum256(float x) {
    __shared__ float partial[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int n = 16; n; n >>= 1) x += __shfl_down_sync(~0u, x, n);
    if (!lane) partial[warp] = x;
    __syncthreads();
    x = lane < 8 ? partial[lane] : 0.f;
    for (int n = 4; n; n >>= 1) x += __shfl_xor_sync(~0u, x, n);
    x = __shfl_sync(~0u, x, 0);
    __syncthreads();
    return x;
}

// Private A16 profile: ideal grouped dot, norms, signed square root and sigmoid in FP32.
// Publish only normalized conv records and the final residual in BF16. Keep the four gate
// scalars rather than materializing an 8192-wide gated-value tensor before the stencil.
__global__ void gate_norm(const bf* h, const bf* k, const bf* v, const bf* wk, const bf* wq,
                          const bf* wc, float eps, bf* normalized, float* gates) {
    std::size_t t = blockIdx.x, s = blockIdx.y, base = (t * 4 + s) * H;
    float kk = 0, qq = 0, dot = 0, vv = 0;
    for (int j = threadIdx.x; j < H; j += 256) {
        float x = k[base + j], y = h[base + j], val = v[t * H + j];
        kk += x * x;
        qq += y * y;
        vv += val * val;
        dot += (x * (1.f + float(wk[s * H + j]))) * (y * (1.f + float(wq[s * H + j])));
    }
    kk      = sum256(kk);
    qq      = sum256(qq);
    dot     = sum256(dot);
    vv      = sum256(vv);
    float g = dot * rsqrtf(kk / H + eps) * rsqrtf(qq / H + eps) * rsqrtf(float(H));
    float a = 1.f / (1.f + expf(-(float(g > 0) - float(g < 0)) * sqrtf(fmaxf(fabsf(g), 1e-6f))));
    if (!threadIdx.x) gates[t * 4 + s] = a;
    float inv = rsqrtf((vv / H) * a * a + eps);
    for (int j = threadIdx.x; j < H; j += 256)
        normalized[base + j] =
            __float2bfloat16_rn(a * float(v[t * H + j]) * inv * (1.f + float(wc[s * H + j])));
}

template <bool Shared = false>
__global__ void mix_conv(bf* h, const bf* v, const bf* weight, const float* gates, const bf* z,
                         const bf* history, const int* seg, int lanes) {
    int t = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x,
        b      = Shared ? packed_segment(seg, lanes, t) : segment_of(t, seg, lanes);
    int local  = t - seg[2 * b];
    if constexpr (Shared) b = 0;
    float conv = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int back = 9 - 3 * j;
        auto u   = local >= back ? z[std::size_t(t - back) * C + c]
                                 : history[(b * 9 + local + 9 - back) * C + c];
        conv += float(u) * float(weight[j * C + c]);
    }
    float gv = gates[std::size_t(t) * 4 + c / H] * float(v[std::size_t(t) * H + c % H]);
    auto i   = std::size_t(t) * C + c;
    h[i]     = __float2bfloat16_rn(float(h[i]) + (gv + conv / (1.f + expf(-conv))));
}

__global__ void advance_history(const bf* z, const int* seg, bf* hist) {
    int b = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x, len = seg[2 * b + 1];
    auto* lane = hist + b * 9 * C + c;
    // One writer per (lane,channel), so shifting an overlapping incoming window is safe.
    for (int j = 0; j < 9; ++j) {
        auto src    = std::int64_t(len) - 9 + j;
        lane[j * C] = src < 0 ? lane[(src + 9) * C] : z[(seg[2 * b] + src) * C + c];
    }
}
} // namespace

void launch_hash(const Tensor& ids, const Tensor& seg, Tensor& hist, const NgramHashParameters& p,
                 Tensor& rows, cudaStream_t stream) {
    int n = ids.ne[0], b = seg.ne[1];
    hash_rows<false><<<(n - 1) / 8 + 1, 128, 0, stream>>>(
        (int*)ids.data, (int*)seg.data, (int*)hist.data, p, (int*)rows.data, n, b);
    checked("ngram_hash");
    hash_tail<<<1, 32, 0, stream>>>((int*)ids.data, (int*)seg.data, (int*)hist.data, b);
    checked("ngram_hash tail");
}

void launch_hash_segmented(const Tensor& ids, const Tensor& seg, const Tensor& hist,
                           const NgramHashParameters& p, Tensor& rows, cudaStream_t stream) {
    int n = ids.ne[0];
    hash_rows<true><<<(n - 1) / 8 + 1, 128, 0, stream>>>((const int*)ids.data, (const int*)seg.data,
                                                         (const int*)hist.data, p, (int*)rows.data,
                                                         n, seg.ne[1]);
    checked("ngram_hash_segmented");
}

void launch_lookup(const PleRowTable& table, const Tensor& ids, Tensor& out, cudaStream_t stream) {
    dim3 grid(ids.ne[1], 16);
    if (table.format == QType::Q4G64_F16S)
        lookup<true><<<grid, 32, 0, stream>>>((const unsigned*)table.records, (int*)ids.data,
                                              (bf*)out.data);
    else
        lookup<false><<<grid, 64, 0, stream>>>((const unsigned*)table.records, (int*)ids.data,
                                               (bf*)out.data);
    checked("ple_lookup");
}

void launch_mix(Tensor& h, const Tensor& k, const Tensor& v, const PleMixWeights& w,
                const Tensor& seg, const Tensor& hist, void* z, float* gates, bool update,
                cudaStream_t stream) {
    int n = h.ne[1], b = seg.ne[1];
    gate_norm<<<dim3(n, 4), 256, 0, stream>>>((bf*)h.data, (bf*)k.data, (bf*)v.data,
                                              (bf*)w.norm_key.data, (bf*)w.norm_query.data,
                                              (bf*)w.norm_conv.data, w.epsilon, (bf*)z, gates);
    checked("ple_mix gate");
    auto stencil = [&]<bool Shared>() {
        mix_conv<Shared><<<dim3(n, C / 256), 256, 0, stream>>>((bf*)h.data, (bf*)v.data,
                                                               (bf*)w.conv.data, gates, (bf*)z,
                                                               (bf*)hist.data, (int*)seg.data, b);
    };
    if (!update && b > 1 && hist.ne[2] == 1)
        stencil.template operator()<true>();
    else
        stencil.template operator()<false>();
    checked("ple_mix conv");
    if (update) {
        advance_history<<<dim3(C / 256, b), 256, 0, stream>>>((bf*)z, (int*)seg.data,
                                                              (bf*)hist.data);
        checked("ple_mix history");
    }
}

void launch_commit(const Tensor& normalized, const Tensor& commits, Tensor& history,
                   cudaStream_t stream) {
    advance_history<<<dim3(C / 256, commits.ne[1]), 256, 0, stream>>>(
        (bf*)normalized.data, (int*)commits.data, (bf*)history.data);
    checked("ple_mix_commit");
}
} // namespace ninfer::ops::detail
