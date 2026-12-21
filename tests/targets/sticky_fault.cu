#include <cuda_runtime.h>

namespace ninfer::test::suspend {
namespace {

__global__ void write_through(int* address) { *address = 1; }

} // namespace

// Writes through an unmapped device address on `stream` and waits: an illegal address, a sticky
// fault that fails every later CUDA call in the process.
cudaError_t inject_sticky_fault(cudaStream_t stream) {
    write_through<<<1, 1, 0, stream>>>(reinterpret_cast<int*>(0x100));
    return cudaStreamSynchronize(stream);
}

} // namespace ninfer::test::suspend
