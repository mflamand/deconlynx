#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace deconlynx {

// Host-only owner of one cudaMalloc allocation. No implicit conversion,
// adoption of borrowed pointers, or hidden growth when memory is tight.
// Like the plan that owns it, a buffer is used and destroyed with its
// allocating device current. Keep this header usable by nvcc in C++17.
template<class T> class GpuBuffer final {
    static_assert(std::is_trivially_copyable_v<T>, "device storage holds raw values");
    T *ptr_=nullptr;
    std::size_t count_=0;

public:
    GpuBuffer() noexcept = default;
    ~GpuBuffer() noexcept { reset(); }
    GpuBuffer(const GpuBuffer &)=delete;
    GpuBuffer &operator=(const GpuBuffer &)=delete;

    GpuBuffer(GpuBuffer &&other) noexcept
        : ptr_(std::exchange(other.ptr_,nullptr)),
          count_(std::exchange(other.count_,0)) {}

    GpuBuffer &operator=(GpuBuffer &&other) noexcept
    {
        if(this!=&other){
            reset();
            ptr_=std::exchange(other.ptr_,nullptr);
            count_=std::exchange(other.count_,0);
        }
        return *this;
    }

    // Preserve the distinction between a recoverable planner rejection
    // and a required allocation. The caller decides how to handle status.
    [[nodiscard]] cudaError_t allocate(std::size_t count) noexcept
    {
        if(ptr_ || count>(std::numeric_limits<std::size_t>::max)()/sizeof(T))
            return cudaErrorInvalidValue;
        if(!count) return cudaSuccess;
        void *memory=nullptr;
        auto status=cudaMalloc(&memory,count*sizeof(T));
        if(status==cudaSuccess){
            ptr_=static_cast<T *>(memory);
            count_=count;
        }
        return status;
    }

    cudaError_t reset() noexcept
    {
        count_=0;
        auto memory=std::exchange(ptr_,nullptr);
        return memory?cudaFree(memory):cudaSuccess;
    }

    T *data() noexcept { return ptr_; }
    const T *data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_*sizeof(T); }
    explicit operator bool() const noexcept { return ptr_!=nullptr; }
};

} // namespace deconlynx
