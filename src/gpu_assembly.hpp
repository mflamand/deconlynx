#pragma once

#include "gpu_buffer.hpp"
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

    // Reject before multiplying by depth: the available byte budget bounds
    // both element-count arithmetic and the extra normalization plane.
    static bool fits(std::int64_t m,std::int64_t n,std::int64_t p,std::size_t budget)
    {
        return m>0 && n>0 && p>0 && m<=INT_MAX/n &&
               std::uint64_t(p)<budget/sizeof(float)/std::size_t(m*n);
    }
    [[nodiscard]] cudaError_t allocate(std::int64_t m,std::int64_t n,
                                       std::int64_t p,std::size_t budget)
    {
        if(storage_ || !fits(m,n,p,budget)) return cudaErrorInvalidValue;
        const auto plane=std::size_t(m*n);
        GpuBuffer<float> pending;
        auto status=pending.allocate(plane*(std::size_t(p)+1));
        if(status!=cudaSuccess) return status;
        status=cudaMemset(pending.data(),0,pending.bytes());
        if(status!=cudaSuccess) return status;
        // Publish only fully initialized storage; failed setup unwinds locally.
        storage_=std::move(pending);
        width_=std::size_t(m);
        plane_=plane;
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
