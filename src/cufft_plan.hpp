#pragma once

#include <cufft.h>
#include <cstddef>
#include <utility>

namespace deconlynx {

// One host-side owner. Keep the creating CUDA device current until reset.
// External scratch belongs to the caller and must outlive this plan.
class CufftPlan final {
    cufftHandle handle_{};
    bool live_=false; // Do not assume a particular invalid handle value.

public:
    CufftPlan() noexcept = default;
    ~CufftPlan() noexcept { reset(); }
    CufftPlan(const CufftPlan &)=delete;
    CufftPlan &operator=(const CufftPlan &)=delete;
    CufftPlan(CufftPlan &&other) noexcept
        : handle_(std::exchange(other.handle_,0)),
          live_(std::exchange(other.live_,false)) {}
    CufftPlan &operator=(CufftPlan &&other) noexcept
    {
        if(this!=&other){
            reset();
            handle_=std::exchange(other.handle_,0);
            live_=std::exchange(other.live_,false);
        }
        return *this;
    }

    // A failed setup leaves the owner empty, even after cufftCreate succeeds.
    // Only the small runtime probe uses cuFFT's own automatic workspace.
    [[nodiscard]] cufftResult make3d(int z,int y,int x,cufftType type,
                                     std::size_t *external_bytes) noexcept
    {
        if(live_) return CUFFT_INVALID_PLAN;
        // A zero extent can reach an invalid kernel launch inside cuFFT.
        if(z<=0 || y<=0 || x<=0) return CUFFT_INVALID_SIZE;
        CufftPlan next;
        auto status=cufftCreate(&next.handle_);
        if(status!=CUFFT_SUCCESS) return status;
        next.live_=true;
        if(external_bytes){
            status=cufftSetAutoAllocation(next.handle_,0);
            if(status!=CUFFT_SUCCESS) return status;
        }
        std::size_t bytes=0;
        status=cufftMakePlan3d(next.handle_,z,y,x,type,&bytes);
        if(status!=CUFFT_SUCCESS) return status;
        if(external_bytes) *external_bytes=bytes;
        *this=std::move(next);
        return CUFFT_SUCCESS;
    }

    [[nodiscard]] cufftResult set_work_area(void *area) noexcept
    {
        return live_?cufftSetWorkArea(handle_,area):CUFFT_INVALID_PLAN;
    }
    cufftResult reset() noexcept
    {
        if(!std::exchange(live_,false)) return CUFFT_SUCCESS;
        return cufftDestroy(std::exchange(handle_,0));
    }
    cufftHandle get() const noexcept { return handle_; } // borrowed
    explicit operator bool() const noexcept { return live_; }
};

} // namespace deconlynx
