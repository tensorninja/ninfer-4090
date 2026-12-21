#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace ninfer {

// Aborts on a failed call, or throws CudaError while a CudaErrorScope is active on this thread.
void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)

class CudaError final : public std::runtime_error {
public:
    CudaError(cudaError_t code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    [[nodiscard]] cudaError_t code() const noexcept { return code_; }

private:
    cudaError_t code_;
};

// While one is alive on a thread, CUDA_CHECK on that thread clears the thread's last error and
// throws CudaError instead of aborting, for work that can give up a failed step and continue.
// Scopes nest.
class CudaErrorScope {
public:
    CudaErrorScope() noexcept;
    ~CudaErrorScope();
    CudaErrorScope(const CudaErrorScope&)            = delete;
    CudaErrorScope& operator=(const CudaErrorScope&) = delete;
};

// After a CUDA failure was caught: clears this thread's last error, waits for `stream` and reports
// whether the context still works. A sticky fault, such as an illegal address or a failed launch,
// fails every later call, so a false answer means the context cannot be used again.
[[nodiscard]] bool cuda_context_usable(cudaStream_t stream) noexcept;

struct DeviceContext {
    int device               = 0;
    cudaStream_t stream      = nullptr;
    cudaStream_t load_stream = nullptr;
    cudaDeviceProp props{};

    explicit DeviceContext(int device_id = 0);
    ~DeviceContext();

    DeviceContext(const DeviceContext&)            = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    DeviceContext(DeviceContext&& other) noexcept;
    DeviceContext& operator=(DeviceContext&& other) noexcept;

    int sm() const noexcept;
    std::size_t total_vram() const noexcept;
    void synchronize() const;
    // Waits for `stream` on a failure or teardown path, which a CUDA fault may have reached: logs
    // a failure to stderr and clears this thread's last error instead of throwing or aborting.
    void synchronize_for_cleanup() const noexcept;
};

class CudaEventTimer {
public:
    explicit CudaEventTimer(const DeviceContext& ctx);
    ~CudaEventTimer();

    CudaEventTimer(const CudaEventTimer&)            = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;
    CudaEventTimer(CudaEventTimer&& other) noexcept;
    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept;

    void start();
    void record_stop();
    [[nodiscard]] float elapsed_ms() const;
    float stop_ms();

private:
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_   = nullptr;
    cudaEvent_t stop_    = nullptr;
};

} // namespace ninfer
