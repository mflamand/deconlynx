#pragma once
#include "volume.hpp"

namespace deconlynx {
// X is the innermost cuFFT axis. R2C keeps DC and all positive bins.
struct FftLayout {
    VolumeShape input,real;
    constexpr VolumeShape spectrum() const {
        return real.fits_int()?VolumeShape{real.x/2+1,real.y,real.z}:VolumeShape{};
    }
    constexpr bool valid() const {
        return real.fits_int() && real.contains(input) && spectrum().fits_int();
    }
    // Extra floats per row when real work aliases complex storage.
    constexpr int row_extra(bool shared) const {
        return shared && valid()?2-(real.x&1):0;
    }
    constexpr std::size_t real_bytes() const { return real.bytes<float>(); }
    constexpr std::size_t spectrum_bytes() const { return spectrum().bytes<float[2]>(); }
    // Two estimates, optional separate work and dense weights, two
    // spectra and the error scalar. Scratch and packed caches are separate.
    constexpr std::size_t buffer_bytes(bool weighted,bool shared) const {
        if(!valid()) return SIZE_MAX;
        const auto bytes=sizeof(float)*std::uint64_t(input.volume())
            +(3u+weighted-shared)*std::uint64_t(real.volume())*sizeof(float)
            +4ull*sizeof(float)*spectrum().volume()+sizeof(double);
        return bytes>SIZE_MAX?SIZE_MAX:std::size_t(bytes);
    }
};
} // namespace deconlynx
