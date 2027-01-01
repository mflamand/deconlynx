#pragma once

#include "fim_memory.h"
#include "volume.hpp"
#include <utility>

namespace deconlynx {

// Own a packed CPU image from the FIM allocator. This is not a deleter for
// arbitrary malloc, new[], fftwf_malloc, pinned or borrowed memory.
template<class T> class HostVolume final {
    static_assert(std::is_trivial_v<T> && !std::is_const_v<T> &&
                  !std::is_volatile_v<T> && alignof(T)<=FIM_ALIGNMENT);
    T *data_=nullptr;
    VolumeShape shape_{};

public:
    HostVolume() noexcept=default;
    ~HostVolume() noexcept { reset(); }
    HostVolume(const HostVolume &)=delete;
    HostVolume &operator=(const HostVolume &)=delete;
    HostVolume(HostVolume &&other) noexcept
        :data_(std::exchange(other.data_,nullptr)),shape_(std::exchange(other.shape_,{})) {}
    HostVolume &operator=(HostVolume &&other) noexcept
    {
        if(this!=&other){
            reset();
            data_=std::exchange(other.data_,nullptr);
            shape_=std::exchange(other.shape_,{});
        }
        return *this;
    }

    // Invalid dimensions and double allocation are recoverable. Actual OOM
    // follows fim_malloc's existing process-fatal policy.
    [[nodiscard]] bool allocate(VolumeShape shape) noexcept
    {
        auto n=shape.bytes<T>();
        if(data_ || !n) return false;
        data_=static_cast<T *>(fim_malloc(n));
        if(!data_) return false;
        shape_=shape;
        return true;
    }
    // Take a whole, uniquely owned FIM allocation of at least shape.volume()
    // elements. On failure the caller retains its pointer, unchanged.
    [[nodiscard]] bool take_fim(T *&source,VolumeShape shape) noexcept
    {
        if(data_ || !source || !shape.bytes<T>()) return false;
        data_=std::exchange(source,nullptr);
        shape_=shape;
        return true;
    }
    [[nodiscard]] T *release() noexcept
    {
        shape_={};
        return std::exchange(data_,nullptr);
    }
    void reset() noexcept { if(data_) fim_free(release()); }
    explicit operator bool() const noexcept { return data_!=nullptr; }
    VolumeShape shape() const noexcept { return shape_; }
    std::size_t size() const noexcept { return shape_.volume(); }
    std::size_t bytes() const noexcept { return shape_.bytes<T>(); }
    T *data() noexcept { return data_; }
    const T *data() const noexcept { return data_; }
    VolumeView<T> view() noexcept { return VolumeView<T>::contiguous(data_,shape_,size()); }
    VolumeView<const T> view() const noexcept
    {
        return VolumeView<const T>::contiguous(data_,shape_,size());
    }
};

} // namespace deconlynx
