#pragma once

// Shared FP64-oracle harness for the LoRA forms of the fused Q4/Q5 projection Ops (linear_add,
// attn_input_proj, gdn_input_proj). An Op is described by its output tensors, by planes that map a
// contiguous row range of one packed parent to a row range of one output and of one LoRA site, and
// by callables that run its uncorrected and corrected forms. The harness exact-decodes the parents,
// evaluates every plane and every correction naively in FP64 from the represented BF16 inputs, and
// checks:
//
// - every corrected plane against the Op's criterion, and that the uncorrected formula fails it;
// - columns whose selector is negative, planes whose site is inactive, and calls with no active
//   site against the uncorrected Op, bit for bit;
// - the workspace high-water mark against the exact capacity query;
// - for a cancellation case, corrected columns whose residual cancels the corrected projection;
// - for an Op that supplies `graph_run`, one CUDA Graph captured at the bank rank with every column
//   on adapter 0 and replayed after rewriting its device selectors (mixed, then all negative)
//   against the same oracle and the uncorrected Op.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/lora.h"
#include "ops/op_check.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::test::projection_lora {

struct SiteSpec {
    std::int32_t rows;        // N of the site's B plane
    std::int32_t shrink_slot; // sites of one slot read one A plane
};

struct PlaneSpec {
    std::int32_t parent;     // index into the Op's parents
    std::int32_t parent_row; // first parent row of the plane
    std::int32_t rows;
    std::int32_t output;     // index into the Op's outputs
    std::int32_t output_row; // first output row of the plane
    std::int32_t site;       // LoRA site correcting the plane
    std::int32_t site_row;   // site row of the plane's first row
    // When non-empty, plane row r reads site row site_row_map[r] instead of site_row + r.
    std::vector<std::int32_t> site_row_map;

    [[nodiscard]] std::int32_t site_row_of(std::int32_t row) const {
        return site_row_map.empty() ? site_row + row : site_row_map[static_cast<std::size_t>(row)];
    }
};

struct OpSpec {
    std::string name;
    std::int32_t input_rows;
    bool residual; // planes accumulate into their BF16 input (linear_add)
    std::vector<SiteSpec> sites;
    std::vector<std::int32_t> outputs; // rows of each BF16 [rows, T] output
    std::vector<PlaneSpec> planes;     // together they cover every output row once
    // Runs the Op over x into `outputs`; `lora` is null for the uncorrected form.
    std::function<void(const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup* lora,
                       const Tensor& adapter_index, std::span<Tensor> outputs,
                       ops::LinearPolicy policy, WorkspaceArena& workspace)>
        run;
    // Exact transient capacity; rank 0 queries the uncorrected form.
    std::function<std::size_t(ops::LinearPolicy policy, std::int32_t rank, std::int32_t min_tokens,
                              std::int32_t max_tokens)>
        capacity;
    // Optional: the corrected form on `stream`, for the graph-replay scenario.
    std::function<void(const Tensor& x, std::span<const Weight> parents, const ops::LoraGroup& lora,
                       const Tensor& adapter_index, std::span<Tensor> outputs,
                       WorkspaceArena& workspace, cudaStream_t stream)>
        graph_run;
};

struct ParentSpec {
    QType qtype;
    std::int32_t rows;
    std::uint32_t seed;
};

struct ProfileCase {
    std::string label;
    ops::LinearPolicy policy;
    ReductionCriterion criterion;
    std::vector<std::int32_t> tokens; // increasing
    // Residual Ops only: replaces the scenarios with one whose residual is minus the BF16-rounded
    // corrected output, so the exact result is the small rounding residue and an implementation
    // that rounds the corrected projection before the residual add cancels it to zero.
    bool cancellation = false;
};

// Runs every scenario of every case. Returns the failure count.
int run(const OpSpec& op, std::span<const ParentSpec> parents, std::span<const ProfileCase> cases,
        std::uint32_t seed);

struct Window {
    std::int32_t offset;
    std::int32_t width;
};

// Call invariance: runs dense random BF16 activations [0, width) as one call, then each window's
// tokens as a call of their own, and compares every output column bit for bit. A residual Op
// starts every call's columns from the same random BF16 residual.
// Prefix reuse and continuation restore re-run tokens through calls of other widths, with the first
// uncached token at column 0, so a token's output must not depend on either. With `corrected`, a
// rank-16 correction over two adapters covers every site, with per-column selectors cycling 1, 0
// and -1. Returns the failure count.
int run_call_invariance(const OpSpec& op, std::span<const ParentSpec> parents,
                        ops::LinearPolicy policy, std::int32_t width,
                        std::span<const Window> windows, bool corrected, std::uint32_t seed);

// Windows of a 4100-token call for the Q4/Q5 INT8 projections: both sides of each tile change
// (32/33, 192/193, 384/385 columns), single tokens at the first, middle and last column, and a
// 4097-token window that crosses the 4096-token staging slice at another offset.
inline constexpr std::int32_t kInvarianceWidth = 4100;
inline constexpr std::array<Window, 13> kInvarianceWindows{{
    {0, 1},
    {2047, 1},
    {4099, 1},
    {3, 2},
    {10, 17},
    {100, 32},
    {101, 33},
    {1000, 192},
    {1500, 193},
    {2000, 384},
    {2001, 385},
    {511, 512},
    {3, 4097},
}};

// Windows of an 8-token A16 call, the widths of a batched decode round: every single token and
// the 2-, 3- and 4-token batches a round leaves as its lanes retire, at every column they reach.
// For Ops whose A16 route covers T = 1 (the attention and GDN input projections).
inline constexpr std::int32_t kDecodeInvarianceWidth = 8;
inline constexpr std::array<Window, 12> kDecodeInvarianceWindows{{
    {0, 1},
    {1, 1},
    {2, 1},
    {3, 1},
    {7, 1},
    {0, 2},
    {1, 2},
    {6, 2},
    {0, 3},
    {2, 3},
    {0, 4},
    {4, 4},
}};

// The same windows from two tokens up, for Ops whose A16 catalog keeps a GEMV route at T = 1 and
// so is call invariant only over T >= 2 (the Q5 residual projections).
inline constexpr std::array<Window, 7> kBatchedDecodeInvarianceWindows{{
    {0, 2},
    {1, 2},
    {6, 2},
    {0, 3},
    {2, 3},
    {0, 4},
    {4, 4},
}};

} // namespace ninfer::test::projection_lora
