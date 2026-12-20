#pragma once

#include "artifact/binder.h"
#include "core/tensor.h"

#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace ninfer::artifact {

class MaterializedArtifact;

[[nodiscard]] ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                                       std::initializer_list<std::uint64_t> shape,
                                       TensorPlacement placement);

// For a format stored in more than one layout (Q4G256_F16SO projections and lookup tables).
[[nodiscard]] ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                                       StorageLayout layout,
                                       std::initializer_list<std::uint64_t> shape,
                                       TensorPlacement placement);

[[nodiscard]] ObjectHandle bind_device_tensor(Binder& binder, std::string_view name,
                                              NumericFormat format,
                                              std::initializer_list<std::uint64_t> shape);

// A row-record-k128-v1 lookup table [rows,128]; its payload is consumed in place.
[[nodiscard]] ObjectHandle bind_row_record_table(Binder& binder, std::string_view name,
                                                 NumericFormat format, std::uint64_t rows,
                                                 TensorPlacement placement);

[[nodiscard]] ObjectHandle bind_raw_resource(Binder& binder, std::string_view name);

[[nodiscard]] Tensor materialized_tensor(const MaterializedArtifact& materialized,
                                         ObjectHandle handle, NumericFormat format,
                                         std::initializer_list<std::int32_t> internal_shape);

[[nodiscard]] Weight materialized_weight(const MaterializedArtifact& materialized,
                                         ObjectHandle handle, NumericFormat format,
                                         std::int32_t rows, std::int32_t columns);

[[nodiscard]] Weight materialized_weight(const MaterializedArtifact& materialized,
                                         ObjectHandle handle, NumericFormat format,
                                         StorageLayout layout, std::int32_t rows,
                                         std::int32_t columns);

// Rows [row_begin, row_begin + row_count) of a row-split-k128-v1 weight as a zero-copy view: each
// plane advances by its own row bytes and keeps the parent's padded K (storage-layouts.md §3.7).
[[nodiscard]] Weight weight_row_view(const Weight& parent, std::int32_t row_begin,
                                     std::int32_t row_count);

} // namespace ninfer::artifact
