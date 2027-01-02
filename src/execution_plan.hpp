#pragma once
#include "gpu_memory_plan.hpp"

namespace deconlynx {

// Metadata only. A candidate never owns cuFFT handles or device storage.
// Keep the disk slot tied to the grid and storage mode that were measured.
struct FftCandidate {
    VolumeShape grid{};
    bool shared=false;
    std::size_t bytes=SIZE_MAX;
    double ms=0;
    std::size_t index=0;

    constexpr bool fits(std::size_t limit) const noexcept {
        return grid.fits_int() && bytes && GpuMemoryPlan::Budget{limit}.fits(bytes);
    }
    constexpr bool timed() const noexcept {
        return ms>0 && ms<1e6 && fits(SIZE_MAX);
    }
    constexpr bool faster_than(const FftCandidate &other) const noexcept {
        return timed() && (!other.timed() || ms<other.ms);
    }
    constexpr std::size_t slot() const noexcept { return 2*index+shared; }
};
} // namespace deconlynx
