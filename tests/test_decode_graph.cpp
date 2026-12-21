#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <exception>
#include <iostream>

namespace {

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

int expect_value(void* device, std::uint32_t expected, const char* label) {
    std::uint32_t actual  = 0;
    const cudaError_t err = cudaMemcpy(&actual, device, sizeof(actual), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << label << " copy failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }
    if (actual == expected) { return 0; }
    std::cerr << label << " expected 0x" << std::hex << expected << ", got 0x" << actual << std::dec
              << '\n';
    return 1;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    try {
        ninfer::DeviceContext device(0);
        ninfer::DeviceArena storage(sizeof(std::uint32_t));
        CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x33, sizeof(std::uint32_t), device.stream));
        device.synchronize();

        ninfer::DecodeGraphDefinition first;
        first.capture(device.stream, [&] {
            CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x11, sizeof(std::uint32_t), device.stream));
        });
        ninfer::DecodeGraphDefinition second;
        second.capture(device.stream, [&] {
            CUDA_CHECK(cudaMemsetAsync(storage.base(), 0x22, sizeof(std::uint32_t), device.stream));
        });

        int failures = 0;
        ninfer::DecodeGraphExecutable executable;
        executable.instantiate(first);
        executable.upload(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x33333333U, "initial graph upload");

        executable.launch(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x11111111U, "first graph launch");

        executable.update(second);
        executable.upload(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x11111111U, "updated graph upload");

        executable.launch(device.stream);
        device.synchronize();
        failures += expect_value(storage.base(), 0x22222222U, "updated graph launch");

        // A switched family: two profiles of one topology class, each writing its own value to
        // `plain` and, through the switch, its off or on value to `switched`. The switch must
        // select exactly one side and hold its position across a profile update.
        ninfer::DeviceArena words(2 * 256);
        void* plain    = words.base();
        void* switched = static_cast<std::byte*>(words.base()) + 256;
        ninfer::DecodeGraphFamily family;
        family.profiles.resize(2);
        const std::uint8_t values[2][3] = {{0x41, 0x4a, 0x4b}, {0x51, 0x5a, 0x5b}};
        for (std::size_t p = 0; p < 2; ++p) {
            ninfer::DecodeGraphProfile& profile = family.profiles[p];
            profile.min_execution_frontier      = static_cast<std::uint32_t>(p * 16);
            profile.max_execution_frontier      = static_cast<std::uint32_t>(p * 16 + 15);
            profile.definition.capture(device.stream, [&] {
                CUDA_CHECK(cudaMemsetAsync(plain, values[p][0], 4, device.stream));
                profile.definition.capture_switched(false, [&] {
                    CUDA_CHECK(cudaMemsetAsync(switched, values[p][1], 4, device.stream));
                });
                profile.definition.capture_switched(true, [&] {
                    CUDA_CHECK(cudaMemsetAsync(switched, values[p][2], 4, device.stream));
                });
            });
        }
        ninfer::instantiate_graph_family(family, "switch test", device,
                                         [](std::uint32_t, std::uint32_t) {});
        const auto replicate = [](std::uint8_t byte) {
            return 0x01010101U * static_cast<std::uint32_t>(byte);
        };
        const struct Step {
            std::size_t profile;
            bool on;
            const char* label;
        } steps[] = {{0, false, "profile 0 off"}, {0, true, "profile 0 on"},
                     {1, true, "update to profile 1 keeps on"}, {1, false, "profile 1 off"},
                     {0, false, "update to profile 0 keeps off"}, {0, true, "profile 0 on again"}};
        for (const Step& step : steps) {
            CUDA_CHECK(cudaMemsetAsync(words.base(), 0, 2 * 256, device.stream));
            ninfer::install_graph_profile(family, family.profiles[step.profile], "switch test",
                                          step.on)
                .launch(device.stream);
            device.synchronize();
            failures += expect_value(plain, replicate(values[step.profile][0]), step.label);
            failures += expect_value(switched, replicate(values[step.profile][step.on ? 2 : 1]),
                                     step.label);
        }

        // Under a CudaErrorScope a failed call throws, and the context stays usable after a
        // failure that is not sticky.
        try {
            const ninfer::CudaErrorScope throwing;
            CUDA_CHECK(cudaErrorMemoryAllocation);
            std::cerr << "CUDA_CHECK did not throw under a CudaErrorScope\n";
            ++failures;
        } catch (const ninfer::CudaError& error) {
            if (error.code() != cudaErrorMemoryAllocation ||
                !ninfer::cuda_context_usable(device.stream)) {
                std::cerr << "CudaError lost its code or the context\n";
                ++failures;
            }
        }
        // The exception takes the error over: a failed allocation sets this thread's last error,
        // and the next launch check must not see it again.
        try {
            const ninfer::CudaErrorScope throwing;
            void* memory = nullptr;
            CUDA_CHECK(cudaMalloc(&memory, std::size_t{1} << 50U));
            ++failures;
        } catch (const ninfer::CudaError&) {
            if (cudaPeekAtLastError() != cudaSuccess) {
                std::cerr << "a thrown CudaError left the last error set\n";
                ++failures;
            }
        }

        // Shares are rounded up over the running total, not one by one: with 2 MiB granules,
        // 1, 1, 1 and 10 MiB plus an eighth each cover 2, 4, 4 and 16 MiB in total.
        {
            constexpr std::size_t kMiB = std::size_t{1} << 20U;
            const std::size_t bytes[]  = {kMiB, kMiB, kMiB, 10 * kMiB};
            ninfer::GraphMemoryReservation reservation(device.device, bytes);
            if (reservation.held_bytes() != 16 * kMiB || reservation.release(2) != 0 ||
                reservation.release(0) != 2 * kMiB || reservation.release(0) != 0 ||
                reservation.release(3) != 12 * kMiB || reservation.held_bytes() != 2 * kMiB) {
                std::cerr << "graph memory reservation shares are wrong\n";
                ++failures;
            }
        }
        // More than the device has: the reservation holds what it got and does not throw.
        {
            const std::size_t bytes[] = {std::size_t{64} << 20U, 2 * device.total_vram(),
                                         std::size_t{64} << 20U};
            ninfer::GraphMemoryReservation reservation(device.device, bytes);
            if (reservation.held_bytes() != (std::size_t{72} << 20U) ||
                reservation.release(1) != 0 || reservation.release(2) != 0) {
                std::cerr << "a reservation the device cannot hold is not kept partially\n";
                ++failures;
            }
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "decode graph test failed: " << error.what() << '\n';
        return 1;
    }
}
