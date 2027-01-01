// nvcc -std=c++17 -arch=native util/check_gpu_volume.cu -o check_gpu_volume
#include "../src/gpu_volume.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <type_traits>

using deconlynx::GpuVolume;
using deconlynx::VolumeShape;
using deconlynx::VolumeView;
using Image=GpuVolume<float>;
static_assert(!std::is_copy_constructible_v<Image> && !std::is_copy_assignable_v<Image>);
static_assert(std::is_nothrow_move_constructible_v<Image>);
static_assert(std::is_nothrow_move_assignable_v<Image>);
static_assert(std::is_nothrow_destructible_v<Image>);
static_assert(std::is_same_v<decltype(std::declval<const Image &>().view()),VolumeView<const float>>);

#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)

__global__ void increment(VolumeView<float> region)
{
    region(threadIdx.x,threadIdx.y,threadIdx.z)+=1.f;
}

int main()
{
    constexpr VolumeShape shape{5,3,2};
    float input[96],output[96],packed[30];
    for(int i=0;i<96;++i){ input[i]=float(i+10); output[i]=-1.f; }
    // Slice pitches deliberately are not multiples of row pitches.
    auto src=VolumeView<const float>::pitched(input+1,shape,95,8,37);
    auto dst=VolumeView<float>::pitched(output+2,shape,94,9,41);
    auto flat=VolumeView<float>::contiguous(packed,shape,30);
    auto wrong=VolumeView<float>::contiguous(packed,{3,5,2},30);
    CHECK(src && dst && flat && wrong);
    Image a,b;
    CHECK(!a && !a.view() && !a.size() && !a.bytes());
    CHECK(a.upload(src)==cudaErrorInvalidValue);
    CHECK(a.allocate({})==cudaErrorInvalidValue);
    CHECK(a.allocate({INT_MAX,INT_MAX,2})==cudaErrorInvalidValue);
    CHECK(a.allocate(shape)==cudaSuccess && a.size()==30 && a.bytes()==sizeof(packed));
    auto original=a.data();
    CHECK(a.allocate({1,1,1})==cudaErrorInvalidValue && a.data()==original);
    CHECK(a.upload(src)==cudaSuccess);
    CHECK(a.upload(wrong.as_const())==cudaErrorInvalidValue);
    CHECK(a.download(wrong)==cudaErrorInvalidValue);
    CHECK(a.download(flat)==cudaSuccess);
    for(int i=0;i<30;++i) CHECK(packed[i]==input[1+i%5+8*(i/5%3)+37*(i/15)]);
    Image c(std::move(a));
    CHECK(!a && !a.view() && !a.shape().volume() && c.data()==original);
    CHECK(b.allocate({7,4,2})==cudaSuccess);
    b=std::move(c);
    auto &same=b;
    b=std::move(same);
    CHECK(!c && !c.bytes() && !c.shape().volume() && b.data()==original && b.shape()==shape);
    CHECK(b.upload(flat.as_const())==cudaSuccess);
    auto roi=b.view().subview(1,1,0,{3,2,2});
    CHECK(roi && roi.row_stride()==5 && roi.slice_stride()==15);
    increment<<<1,dim3(3,2,2)>>>(roi);
    CHECK(cudaGetLastError()==cudaSuccess);
    CHECK(b.download(dst)==cudaSuccess);
    // Verify every gap, including the beginning and end of the host allocation.
    float expected[96];
    for(auto &v:expected) v=-1.f;
    for(int i=0;i<30;++i){
        int x=i%5,y=i/5%3,z=i/15;
        expected[2+x+9*y+41*z]=packed[i]+float(x>=1 && x<4 && y>=1);
    }
    for(int i=0;i<96;++i) CHECK(output[i]==expected[i]);
    CHECK(b.reset()==cudaSuccess && b.reset()==cudaSuccess && !b.view() && !b.size());
    CHECK(a.allocate(shape)==cudaSuccess);
    auto row=VolumeView<float>::pitched(output,{5,1,1},5,SIZE_MAX,SIZE_MAX);
    CHECK(b.allocate({5,1,1})==cudaSuccess);
    CHECK(b.upload(row.as_const())==cudaSuccess);
    CHECK(b.download(row)==cudaSuccess);
    GpuVolume<float2> spectrum;
    CHECK(spectrum.allocate({3,3,2})==cudaSuccess && spectrum.bytes()==18*sizeof(float2));
    std::puts("GpuVolume: ownership, shapes, strided transfers and kernel crop passed");
}
