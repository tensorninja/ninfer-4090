#pragma once

#include "core/tensor.h"

namespace ninfer::targets::inkling2 {

// Call shapes of the three leaf families an exact package implements for the family schedule. The
// family owns every buffer; a leaf only reads its package payload and writes the named outputs.
// Every activation is a contiguous column matrix [rows, T] (T = W * B columns).

// Attention projection: q [query_size,T], k/v [kv_size,T], r [relative_size,T],
// gate [query_size,T], sink [query_heads,T], and on a global layer key/value taps
// [kv_heads * conv_kernel, T]. The three inputs are BF16 [hidden,T] and may be one tensor.
struct AttentionProjections {
    Tensor q, k, v, r, gate, sink;
    Tensor key_taps, value_taps;
};

// One loop-controller stream: `stream` indexes the layer's controllers (attn, k, v, mlp). dest and
// message are FP32 [hidden,T]; the message is consumed. out is BF16 [hidden,T].
struct ControllerStreamCall {
    int stream = 0;
    Tensor dest;
    Tensor message;
    Tensor norm_weight;
    Tensor out;
};

} // namespace ninfer::targets::inkling2
