#pragma once

#include "gpu_buffer.hpp"
#include "gpu_memory_plan.hpp"
#include <climits>
#include <cstdint>

namespace deconlynx {

// Only this borrowed, trivially copyable view crosses the kernel boundary.
struct AssemblyView {
    float *volume,*sum;
    std::size_t width,plane;
};
static_assert(std::is_trivially_copyable_v<AssemblyView>);

// One accumulator outlives every tile workspace in an image. All tiles
// span Z, so a single XY normalization plane serves the entire stack.
class GpuAssembly final {
    GpuBuffer<float> storage_;
    std::size_t width_=0,plane_=0;

public:
    GpuAssembly()=default;
    GpuAssembly(const GpuAssembly &)=delete;
    GpuAssembly &operator=(const GpuAssembly &)=delete;

    // Use the same checked shape for preflight and the actual allocation.
    static bool fits(std::int64_t m,std::int64_t n,std::int64_t p,std::size_t budget)
    {
        return GpuMemoryPlan::Assembly{m,n,p}.fits(budget);
    }
    [[nodiscard]] cudaError_t allocate(std::int64_t m,std::int64_t n,
                                       std::int64_t p,std::size_t budget)
    {
        const GpuMemoryPlan::Assembly layout{m,n,p};
        if(storage_ || !layout.fits(budget)) return cudaErrorInvalidValue;
        GpuBuffer<float> pending;
        auto status=pending.allocate(layout.bytes()/sizeof(float));
        if(status!=cudaSuccess) return status;
        status=cudaMemset(pending.data(),0,pending.bytes());
        if(status!=cudaSuccess) return status;
        // Publish only fully initialized storage; failed setup unwinds locally.
        storage_=std::move(pending);
        width_=std::size_t(m);
        plane_=layout.plane();
        return cudaSuccess;
    }
    std::size_t bytes() const { return storage_.bytes(); }
    std::size_t count() const { return storage_.size()-plane_; }
    const float *data() const { return storage_.data(); }
    AssemblyView view()
    {
        auto base=storage_.data();
        return {base,base?base+count():nullptr,width_,plane_};
    }
};

} // namespace deconlynx
