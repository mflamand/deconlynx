#pragma once
#include "fft_layout.hpp"

namespace deconlynx {

// One tile's device storage. Only the cached PSF can be compressed:
// the working spectrum remains dense, even when it aliases real work.
// Weights are supplied separately by the caller; scratch is counted once.
struct GpuMemoryPlan {
    FftLayout fft;
    bool shared;
    std::size_t scratch=0;

    static constexpr std::size_t add(std::size_t a,std::size_t b) noexcept {
        return b>SIZE_MAX-a?SIZE_MAX:a+b;
    }
    constexpr std::size_t dense_psf() const noexcept {
        return fft.spectrum_bytes();
    }
    constexpr std::size_t without_psf() const noexcept {
        const auto bytes=fft.buffer_bytes(false,shared);
        if(bytes==SIZE_MAX || bytes<dense_psf()) return SIZE_MAX;
        return add(bytes-dense_psf(),scratch);
    }
    constexpr std::size_t dense(std::size_t weights=0) const noexcept {
        return add(add(without_psf(),dense_psf()),weights);
    }
    // The measured size already includes the index, payload and guard word.
    // Zero means no encoded spectrum. Equal-sized streams cannot save VRAM.
    constexpr std::size_t compressed(std::size_t measured,std::size_t weights=0) const noexcept {
        if(!measured || measured>=dense_psf()) return SIZE_MAX;
        return add(add(without_psf(),measured),weights);
    }
    // Return an inclusive cap for the encoder, or zero if even the smallest
    // stream cannot fit. Reserve mandatory weight metadata before packing.
    constexpr std::size_t pack_limit(std::size_t budget,std::size_t minimum_psf,
                                     std::size_t minimum_weights) const noexcept {
        const auto base=add(without_psf(),minimum_weights);
        if(base>=budget || !dense_psf()) return 0;
        const auto room=budget-base;
        const auto limit=room<dense_psf()?room:dense_psf()-1;
        return limit>=minimum_psf?limit:0;
    }
};
} // namespace deconlynx
