#pragma once
#include "core/tensor.h"
#include <cuda_runtime.h>

namespace ninfer::ops {
// One native raster per call, width W, height H, P=W*H, token 0 is CLS.
// 16-byte aligned contiguous BF16 throughout; arguments must not overlap. No workspace or state.
// x [1024,1+P]: overwrite CLS by cls + cls_pos; other rows add the resized
// table [1024,1024] (32x32, clamp-to-edge bilinear, half-pixel centers).
// Resized position values are semantically rounded to BF16 before addition.
void raster_position_add(const Tensor& table, const Tensor& cls, const Tensor& cls_pos, int width,
                         int height, Tensor& x, cudaStream_t stream);
// Rotate adjacent pairs of q,k [64,16,1+P] in place. Pair j uses angle
// (j<16 ? x+1 : y+1)*10000^(-(j%16)/16); CLS angle is zero.
void raster_rope(Tensor& q, Tensor& k, int width, int height, cudaStream_t stream);
// Drop CLS and concatenate each 2x2 group of x [1024,1+P] in dy,dx order.
// W,H both even. Fully overwrite out [4096,P/4] in row-major cell order.
void raster_merge_2x2(const Tensor& x, int width, int height, Tensor& out, cudaStream_t stream);
// hidden[d,t] += BF16(update[d,t]*scale[d]), hidden/update [1024,T], scale [1024].
void layer_scale_residual(const Tensor& update, const Tensor& scale, Tensor& hidden,
                          cudaStream_t stream);
} // namespace ninfer::ops
