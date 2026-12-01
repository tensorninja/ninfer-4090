#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_kernels.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/rowsplit_grouped_mma.cuh"
#include "ops/common/token_slices.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

RowSplitGroupedMmaJob make_job(const Weight& weight, std::int32_t row_begin, std::int32_t row_count,
                               Tensor& out, std::int32_t lora_site) {
    if (row_begin < 0 || row_count <= 0 || row_begin + row_count > weight.n ||
        out.ne[0] != row_count) {
        throw std::invalid_argument("Q4/Q5 attention input grouped MMA row view is invalid");
    }
    const std::int64_t groups = weight.padded_shape[1] / 64;
    const auto* codes         = static_cast<const std::uint8_t*>(weight.qdata) +
                        static_cast<std::int64_t>(row_begin) * groups * 32;
    const auto* high   = weight.qtype == QType::Q5G64_F16S
                             ? static_cast<const std::uint8_t*>(weight.qhigh) +
                                 static_cast<std::int64_t>(row_begin) * groups * 8
                             : nullptr;
    const auto* scales = static_cast<const std::uint8_t*>(weight.scales) +
                         static_cast<std::int64_t>(row_begin) * groups * 2;
    return RowSplitGroupedMmaJob{
        codes,     high,      scales, static_cast<__nv_bfloat16*>(out.data),
        row_count, out.ne[0], 0,      weight.qtype == QType::Q5G64_F16S,
        lora_site, 0,
    };
}

bool corrects(const LoraExpand* lora, const RowSplitGroupedMmaJob& job) {
    return lora != nullptr && lora->sites[job.lora_site].b != nullptr;
}

template <class Schedule, RowSplitGroupedMmaCodec Codec, bool Lora>
void launch_pair_kernel(bool full, const Tensor& x, RowSplitGroupedMmaJob first,
                        RowSplitGroupedMmaJob second, const LoraExpand& lora, cudaStream_t stream) {
    const int tiles = div_up(first.n, Schedule::BM) + div_up(second.n, Schedule::BM);
    const int cols  = x.ne[1];
    const dim3 grid(static_cast<unsigned>(tiles),
                    static_cast<unsigned>(div_up(cols, Schedule::BN)));
    RowSplitGroupedMmaJob empty{};
    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    if (full) {
        rowsplit_grouped_mma_kernel<Schedule, true, Codec, 2, Lora>
            <<<grid, Schedule::THREADS, 0, stream>>>(xp, first, second, empty, empty, x.ne[0], cols,
                                                     x.ne[0], lora);
    } else {
        rowsplit_grouped_mma_kernel<Schedule, false, Codec, 2, Lora>
            <<<grid, Schedule::THREADS, 0, stream>>>(xp, first, second, empty, empty, x.ne[0], cols,
                                                     x.ne[0], lora);
    }
    CUDA_CHECK(cudaGetLastError());
}

// A pair with an active site takes the LoRA kernel; its jobs without one keep their exact
// uncorrected values.
template <class Schedule, RowSplitGroupedMmaCodec Codec>
void launch_pair(bool full, const Tensor& x, RowSplitGroupedMmaJob first,
                 RowSplitGroupedMmaJob second, const LoraExpand* lora, cudaStream_t stream) {
    const bool first_corrected  = corrects(lora, first);
    const bool second_corrected = corrects(lora, second);
    if (!first_corrected && !second_corrected) {
        launch_pair_kernel<Schedule, Codec, false>(full, x, first, second, LoraExpand{}, stream);
        return;
    }
    if (!first_corrected) { first.lora_site = -1; }
    if (!second_corrected) { second.lora_site = -1; }
    launch_pair_kernel<Schedule, Codec, true>(full, x, first, second, *lora, stream);
}

template <class Schedule>
void launch_slice(const Tensor& x, const Weight& query_key_weight, const Weight& gate_value_weight,
                  Tensor& q, Tensor& gate, Tensor& k, Tensor& v, const LoraExpand* lora,
                  cudaStream_t stream) {
    const bool full = (x.ne[1] % Schedule::BN) == 0;
    launch_pair<Schedule, RowSplitGroupedMmaCodec::Q4>(
        full, x, make_job(query_key_weight, 0, 6144, q, kAttnInputLoraQuery),
        make_job(query_key_weight, 6144, 1024, k, kAttnInputLoraKey), lora, stream);
    launch_pair<Schedule, RowSplitGroupedMmaCodec::Q5>(
        full, x, make_job(gate_value_weight, 0, 6144, gate, kAttnInputLoraGate),
        make_job(gate_value_weight, 6144, 1024, v, kAttnInputLoraValue), lora, stream);
}

template <class Schedule>
void launch(const Tensor& x, const Weight& query_key_weight, const Weight& gate_value_weight,
            Tensor& q, Tensor& gate, Tensor& k, Tensor& v, const LoraExpand* lora,
            cudaStream_t stream) {
    constexpr std::int32_t kSliceCols = 128;
    for_each_token_slice(x.ne[1], kSliceCols, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor q_slice       = q.slice(1, offset, count);
        Tensor gate_slice    = gate.slice(1, offset, count);
        Tensor k_slice       = k.slice(1, offset, count);
        Tensor v_slice       = v.slice(1, offset, count);
        LoraExpand slice_lora;
        if (lora != nullptr) {
            slice_lora              = *lora;
            slice_lora.token_offset = lora->token_offset + offset;
        }
        launch_slice<Schedule>(x_slice, query_key_weight, gate_value_weight, q_slice, gate_slice,
                               k_slice, v_slice, lora != nullptr ? &slice_lora : nullptr, stream);
    });
}

using MmaR32C64S4 = GemmCfg<32, 64, 64, 16, 16, 4, 1, false, true, true>;

} // namespace

void q4_q5_attn_input_grouped_mma_r32_c64_s4_launch(const Tensor& x, const Weight& query_key_weight,
                                                    const Weight& gate_value_weight, Tensor& q,
                                                    Tensor& gate, Tensor& k, Tensor& v,
                                                    const LoraExpand* lora, cudaStream_t stream) {
    launch<MmaR32C64S4>(x, query_key_weight, gate_value_weight, q, gate, k, v, lora, stream);
}

} // namespace ninfer::ops::detail
