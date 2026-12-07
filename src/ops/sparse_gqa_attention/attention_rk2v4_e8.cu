// ninfer::ops - sparse_gqa_attention kernels for one cache codec (one object per codec keeps
// each ptxas module small).
#include "ops/sparse_gqa_attention/kernels.cuh"

namespace ninfer::ops::detail {

template void sparse_gqa_attention_launch<SparseGqaCodec::Rk2v4E8>(const SparseGqaPlan&,
                                                                const SparseGqaArguments&,
                                                                cudaStream_t);

} // namespace ninfer::ops::detail
