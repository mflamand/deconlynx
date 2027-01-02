#pragma once
#include "fft_layout.hpp"

namespace deconlynx {

// One tile's device storage. Only the cached PSF can be compressed:
// the working spectrum remains dense, even when it aliases real work.
// Boundary weights use the padded real grid. Scratch is counted once.
struct GpuMemoryPlan {
    FftLayout fft;
    bool shared;
    std::size_t scratch=0;

    // Forward and inverse execute serially on the same work area.
    // A failed query (SIZE_MAX) invalidates the pair, even if its
    // other direction needs no scratch at all.
    struct Scratch {
        std::size_t forward=0,inverse=0;
        constexpr std::size_t peak() const noexcept {
            return forward>inverse?forward:inverse;
        }
    };

    // All tiles span Z. The output and one XY normalization plane live
    // together across tiles. Only XY indexing is restricted to signed int;
    // the assembled stack can be larger than any one transform.
    struct Assembly {
        std::int64_t x,y,z;
        constexpr std::size_t plane() const noexcept {
            return x>0 && y>0 && x<=INT_MAX/y?std::size_t(x*y):0;
        }
        constexpr std::size_t bytes() const noexcept {
            const auto xy=plane();
            if(!xy || z<=0 || std::uint64_t(z)>=SIZE_MAX/sizeof(float)/xy)
                return SIZE_MAX;
            return xy*(std::size_t(z)+1)*sizeof(float);
        }
        constexpr bool fits(std::size_t room) const noexcept {
            return bytes()!=SIZE_MAX && bytes()<=room;
        }
    };

    static constexpr std::size_t add(std::size_t a,std::size_t b) noexcept {
        return b>SIZE_MAX-a?SIZE_MAX:a+b;
    }

    // Apply the reserve to a free-memory sample, never to an already
    // capped budget. Split the product to preserve floor(7*free/100)
    // even for a synthetic sample near SIZE_MAX.
    struct Budget {
        std::size_t limit;
        static constexpr Budget from_free(std::size_t available) noexcept {
            const auto reserve=(available/100)*7+(available%100)*7/100;
            return {available-reserve};
        }
        constexpr Budget capped(std::size_t cap) const noexcept {
            return {cap<limit?cap:limit};
        }
        constexpr bool fits(std::size_t tile,std::size_t resident=0) const noexcept {
            const auto total=add(tile,resident);
            return total!=SIZE_MAX && total<=limit;
        }
        constexpr std::size_t remaining(std::size_t used) const noexcept {
            return fits(used)?limit-used:0;
        }
    };

    // Weight encoding is independent of PSF storage. The codec handles
    // whole groups, including the final partially occupied group.
    struct Weights {
        std::size_t voxels;
        static constexpr int group_size=128;
        static constexpr std::size_t word=sizeof(std::uint32_t);
        enum class Mode { packed, streamed, rejected };
        struct Decision { Mode mode; std::size_t bytes; };

        constexpr std::size_t groups() const noexcept {
            return voxels && voxels<=INT_MAX?1+(voxels-1)/group_size:0;
        }
        constexpr std::size_t dense() const noexcept {
            return groups() && voxels<=SIZE_MAX/sizeof(float)?voxels*sizeof(float):SIZE_MAX;
        }
        // One minimum and one offset per group, a terminal offset and
        // a final guard for the decoder's two-word read.
        constexpr std::size_t minimum() const noexcept {
            return groups()?(2*groups()+2)*word:SIZE_MAX;
        }
        constexpr std::size_t packed(std::size_t payload_words) const noexcept {
            if(payload_words>SIZE_MAX/word) return SIZE_MAX;
            return add(minimum(),payload_words*word);
        }
        // Nine bits/voxel INCLUDING per-group metadata. Only the terminal
        // offset and guard are added separately. Also bounds device staging.
        constexpr std::size_t reserve() const noexcept {
            return groups()?groups()*(group_size*9/8)+2*word:SIZE_MAX;
        }
        constexpr std::size_t preflight(bool weighted,bool use_packed) const noexcept {
            return !weighted?0:(use_packed?reserve():dense());
        }
        // A finite trial budget is authoritative, even when larger than
        // reserve(). Only ordinary execution permits host streaming.
        constexpr Decision choose(std::size_t words,std::size_t limit) const noexcept {
            const auto bytes=packed(words);
            if(bytes==SIZE_MAX || bytes>limit) return {Mode::rejected,bytes};
            if(limit==SIZE_MAX && bytes>reserve()) return {Mode::streamed,reserve()};
            return {Mode::packed,bytes};
        }
    };
    constexpr Weights weights() const noexcept { return {fft.real.volume()}; }

    // Both modes reuse the same cuFFT plans. A separate work image adds
    // exactly one padded FP32 volume to the shared-mode estimate.
    enum Work { AUTO_WORK, SEPARATE_WORK, SHARED_WORK };
    struct Workspace {
        std::size_t compact,extra;
        constexpr std::size_t bytes(bool shared) const noexcept {
            return shared?compact:add(compact,extra);
        }
        static constexpr bool allowed(Work mode,bool shared) noexcept {
            return mode==AUTO_WORK || shared==(mode==SHARED_WORK);
        }
        // Fixed grids prefer separate storage; timed grids compare both.
        constexpr std::size_t select(Work mode,std::size_t limit,bool &shared) const noexcept {
            shared=mode==SHARED_WORK || bytes(false)==SIZE_MAX || bytes(false)>limit;
            return allowed(mode,shared) && bytes(shared)<=limit?bytes(shared):SIZE_MAX;
        }
    };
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
