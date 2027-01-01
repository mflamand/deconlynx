#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define DL_VOLUME_HD __host__ __device__
#else
#define DL_VOLUME_HD
#endif

namespace deconlynx {

// X is contiguous. Zero is the invalid/empty sentinel, never a real image.
// Individual axes fit int, but a full stack may exceed a kernel's INT_MAX.
struct VolumeShape {
    int x=0,y=0,z=0;

    static constexpr VolumeShape from(std::int64_t x,std::int64_t y,std::int64_t z)
    {
        if(x<1 || y<1 || z<1 || x>INT_MAX || y>INT_MAX || z>INT_MAX) return {};
        VolumeShape s{int(x),int(y),int(z)};
        return s.volume()?s:VolumeShape{};
    }
    constexpr std::size_t volume() const
    {
        if(x<1 || y<1 || z<1 || std::size_t(x)>SIZE_MAX/y/z) return 0;
        return std::size_t(x)*y*z;
    }
    template<class T> constexpr std::size_t bytes() const
    {
        const auto n=volume();
        return n>SIZE_MAX/sizeof(T)?0:n*sizeof(T);
    }
    constexpr bool fits_int() const
    {
        const auto n=volume();
        return n && n<=INT_MAX;
    }
    constexpr bool contains(VolumeShape s) const
    {
        return volume() && s.x>0 && s.y>0 && s.z>0 && s.x<=x && s.y<=y && s.z<=z;
    }
    constexpr bool operator==(VolumeShape s) const { return x==s.x && y==s.y && z==s.z; }
};

// Non-owning host or device memory. Strides and capacity are in elements,
// not bytes. Only the caller knows whether the pointer is host-accessible.
template<class T> class VolumeView {
    T *data_=nullptr;
    VolumeShape shape_{};
    std::size_t row_=0,slice_=0;
    template<class> friend class VolumeView;
    constexpr VolumeView(T *p,VolumeShape s,std::size_t row,std::size_t slice)
        :data_(p),shape_(s),row_(row),slice_(slice) {}

public:
    constexpr VolumeView()=default;
    static constexpr VolumeView pitched(T *p,VolumeShape s,std::size_t capacity,
                                        std::size_t row,std::size_t slice)
    {
        // Bound the final accessible element, not a full padded last plane.
        if(!p || !s.volume() || capacity>SIZE_MAX/sizeof(T) || capacity<std::size_t(s.x) ||
           row<std::size_t(s.x) || row>slice/s.y) return {};
        const auto rest=capacity-s.x;
        if(std::size_t(s.y-1)>rest/row ||
           std::size_t(s.z-1)>(rest-row*(s.y-1))/slice) return {};
        return {p,s,row,slice};
    }
    static constexpr VolumeView contiguous(T *p,VolumeShape s,std::size_t capacity)
    {
        if(!s.volume()) return {};
        return pitched(p,s,capacity,s.x,std::size_t(s.x)*s.y);
    }
    constexpr VolumeView subview(int x,int y,int z,VolumeShape extent) const
    {
        if(!shape_.contains(extent) || x<0 || y<0 || z<0 ||
           x>shape_.x-extent.x || y>shape_.y-extent.y || z>shape_.z-extent.z) return {};
        return {data_+offset(x,y,z),extent,row_,slice_};
    }
    constexpr VolumeView<const T> as_const() const { return {data_,shape_,row_,slice_}; }
    constexpr explicit operator bool() const { return data_!=nullptr; }
    constexpr bool is_contiguous() const
    {
        return data_ && (shape_.y==1 || row_==std::size_t(shape_.x)) &&
               (shape_.z==1 || slice_==std::size_t(shape_.x)*shape_.y);
    }
    DL_VOLUME_HD constexpr T *data() const { return data_; }
    DL_VOLUME_HD constexpr VolumeShape shape() const { return shape_; }
    DL_VOLUME_HD constexpr std::size_t row_stride() const { return row_; }
    DL_VOLUME_HD constexpr std::size_t slice_stride() const { return slice_; }

    // Validate the extent once at construction; hot kernel accesses require
    // 0 <= (x,y,z) < shape and do not perform per-voxel bounds checks.
    DL_VOLUME_HD constexpr std::size_t offset(int x,int y,int z) const
    {
        return std::size_t(x)+row_*y+slice_*z;
    }
    DL_VOLUME_HD constexpr T &operator()(int x,int y,int z) const
    {
        return data_[offset(x,y,z)];
    }
};
static_assert(std::is_trivially_copyable_v<VolumeShape>);
static_assert(std::is_trivially_copyable_v<VolumeView<const float>>);

} // namespace deconlynx
#undef DL_VOLUME_HD
