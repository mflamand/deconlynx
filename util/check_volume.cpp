// Build as ordinary C++20 or use nvcc -x cu to exercise device access too.
#include "../src/volume.hpp"
#include <cstdio>
#include <type_traits>
#ifdef __CUDACC__
#include "../src/gpu_buffer.hpp"
#endif

using deconlynx::VolumeShape;
using deconlynx::VolumeView;
using View=VolumeView<int>;
constexpr VolumeShape full{7,6,4},crop{3,2,2};
static_assert(full.volume()==168 && full.bytes<float>()==672);
static_assert(full.contains(crop) && !crop.contains(full));
static_assert(VolumeShape::from(0,1,1).volume()==0);
static_assert(VolumeShape::from(-1,1,1).volume()==0);
static_assert(VolumeShape::from(INT64_MAX,1,1).volume()==0);
static_assert(VolumeShape::from(INT_MAX,INT_MAX,INT_MAX).volume()==0);
static_assert(!VolumeShape{65536,65536,1}.fits_int());
static_assert(VolumeShape{INT_MAX,INT_MAX,2}.bytes<float>()==0);
static_assert(std::is_same_v<decltype(View{}.as_const()(0,0,0)),const int &>);

#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)

#ifdef __CUDACC__
__global__ void increment(View out,VolumeView<const int> in)
{
    const int x=threadIdx.x,y=threadIdx.y,z=threadIdx.z;
    out(x,y,z)=in(x,y,z)+1;
}
#endif

int main()
{
    int a[168]{};
    auto v=View::contiguous(a,full,168);
    CHECK(v && v.is_contiguous() && v.offset(6,5,3)==167);
    CHECK(!View::contiguous(nullptr,full,168) && !View::contiguous(a,full,167));
    CHECK(!View::pitched(a,crop,168,2,42));
    CHECK(!View::pitched(a,crop,168,7,13));
    CHECK(!View::pitched(a,crop,168,SIZE_MAX,SIZE_MAX));
    CHECK(!View::pitched(a,crop,168,7,SIZE_MAX));
    // Last accessible offset is 42 + 7 + 2, not two full physical slices.
    CHECK(View::pitched(a,crop,52,7,42) && !View::pitched(a,crop,51,7,42));
    CHECK(v.subview(0,0,1,{7,6,2}).is_contiguous());
    CHECK(!v.subview(0,0,0,{7,5,2}).is_contiguous());
    CHECK(!v.subview(-1,0,0,crop) && !v.subview(INT_MAX,0,0,crop));
    CHECK(!v.subview(0,5,0,crop) && !v.subview(0,0,3,crop));
    auto sub=v.subview(2,3,1,crop);
    CHECK(sub && !sub.is_contiguous() && sub.shape()==crop);
    CHECK(sub.row_stride()==7 && sub.slice_stride()==42);
    CHECK(sub.data()==a+65 && &sub(2,1,1)==a+116);
    auto last=sub.subview(2,1,1,{1,1,1});
    CHECK(last && last.is_contiguous() && !sub.subview(2,1,1,{2,1,1}));
    last(0,0,0)=17;
    CHECK(v.as_const()(4,4,2)==17);
#ifdef __CUDACC__
    deconlynx::GpuBuffer<int> storage;
    CHECK(storage.allocate(168)==cudaSuccess);
    CHECK(cudaMemcpy(storage.data(),a,sizeof(a),cudaMemcpyHostToDevice)==cudaSuccess);
    auto device=View::contiguous(storage.data(),full,168).subview(2,3,1,crop);
    increment<<<1,dim3(3,2,2)>>>(device,device.as_const());
    CHECK(cudaGetLastError()==cudaSuccess);
    int result[168];
    CHECK(cudaMemcpy(result,storage.data(),sizeof(a),cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=0;i<168;++i){
        int x=i%7,y=i/7%6,z=i/42;
        bool inside=x>=2 && x<5 && y>=3 && y<5 && z>=1 && z<3;
        CHECK(result[i]==a[i]+int(inside));
    }
    std::puts("CUDA subview: all 168 voxels checked");
#endif
    std::puts("VolumeShape and VolumeView: bounds, strides and nested crops passed");
}
