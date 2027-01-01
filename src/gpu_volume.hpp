#pragma once

#include "gpu_buffer.hpp"
#include "volume.hpp"

namespace deconlynx {

// Host-side owner of a packed, X-fastest device volume. Only the borrowed
// view crosses a kernel boundary. As with GpuBuffer, keep the allocating
// device current until destruction; moves do not migrate data between GPUs.
template<class T> class GpuVolume final {
    static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
    GpuBuffer<T> storage_;
    VolumeShape shape_{};

    // A host crop can retain row padding and gaps between slices. Never
    // transfer the gaps, or silently flatten two differently shaped arrays.
    static cudaError_t transfer(VolumeView<T> dst,VolumeView<const T> src,
                                cudaMemcpyKind kind) noexcept
    {
        if(!dst || !src || !(dst.shape()==src.shape())) return cudaErrorInvalidValue;
        const auto s=src.shape();
        if(src.is_contiguous() && dst.is_contiguous())
            return cudaMemcpy(dst.data(),src.data(),s.template bytes<T>(),kind);
        // A single row has no next row. Its unused stride can exceed
        // even the byte-addressable range, so use the logical width.
        const auto width=std::size_t(s.x)*sizeof(T);
        const auto dp=s.y==1?width:dst.row_stride()*sizeof(T);
        const auto sp=s.y==1?width:src.row_stride()*sizeof(T);
        for(int z=0;z<s.z;++z){
            const auto status=cudaMemcpy2D(dst.data()+dst.offset(0,0,z),dp,
                                           src.data()+src.offset(0,0,z),sp,width,s.y,kind);
            if(status!=cudaSuccess) return status;
        }
        return cudaSuccess;
    }

public:
    GpuVolume() noexcept=default;
    GpuVolume(const GpuVolume &)=delete;
    GpuVolume &operator=(const GpuVolume &)=delete;
    GpuVolume(GpuVolume &&other) noexcept
        :storage_(std::move(other.storage_)),shape_(std::exchange(other.shape_,{})) {}
    GpuVolume &operator=(GpuVolume &&other) noexcept
    {
        if(this!=&other){
            storage_=std::move(other.storage_);
            shape_=std::exchange(other.shape_,{});
        }
        return *this;
    }

    // A rejected planner trial must not publish a shape without storage.
    [[nodiscard]] cudaError_t allocate(VolumeShape shape) noexcept
    {
        if(storage_ || !shape.bytes<T>()) return cudaErrorInvalidValue;
        const auto status=storage_.allocate(shape.volume());
        if(status==cudaSuccess) shape_=shape;
        return status;
    }
    cudaError_t reset() noexcept
    {
        shape_={};
        return storage_.reset();
    }
    explicit operator bool() const noexcept { return bool(storage_); }
    VolumeShape shape() const noexcept { return shape_; }
    std::size_t size() const noexcept { return storage_.size(); }
    std::size_t bytes() const noexcept { return storage_.bytes(); }
    T *data() noexcept { return storage_.data(); }
    const T *data() const noexcept { return storage_.data(); }
    VolumeView<T> view() noexcept { return VolumeView<T>::contiguous(data(),shape_,size()); }
    VolumeView<const T> view() const noexcept
    {
        return VolumeView<const T>::contiguous(data(),shape_,size());
    }
    [[nodiscard]] cudaError_t upload(VolumeView<const T> host) noexcept
    {
        return transfer(view(),host,cudaMemcpyHostToDevice);
    }
    [[nodiscard]] cudaError_t download(VolumeView<T> host) const noexcept
    {
        return transfer(host,view(),cudaMemcpyDeviceToHost);
    }
};

} // namespace deconlynx
