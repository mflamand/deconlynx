// Link with the CMake CUDA library to test the C lifecycle and the C++ owner.
#include "../src/gpu_assembly.hpp"
#include "../src/shb_cuda.h"
#include <cstdio>

using deconlynx::GpuAssembly;
static_assert(!std::is_copy_constructible_v<GpuAssembly>);
static_assert(!std::is_copy_assignable_v<GpuAssembly>);
static_assert(std::is_nothrow_destructible_v<GpuAssembly>);

#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)

int main()
{
    constexpr int m=13,n=7,p=5,plane=m*n,count=plane*p;
    constexpr size_t bytes=(count+plane)*sizeof(float);
    CHECK(!GpuAssembly::fits(0,n,p,bytes));
    CHECK(!GpuAssembly::fits(m,-1,p,bytes));
    CHECK(!GpuAssembly::fits(INT_MAX,2,1,SIZE_MAX));
    CHECK(!GpuAssembly::fits(m,n,INT64_MAX,SIZE_MAX));
    CHECK(!GpuAssembly::fits(m,n,p,bytes-1));
    CHECK(GpuAssembly::fits(m,n,p,bytes));
    CHECK(!gpu_assembly_new(m,n,p,bytes-1,nullptr));
    // The job cap can be tighter than a later free-memory sample. A
    // rejected accumulator must not charge anything to the disk path.
    constexpr size_t tile=4096;
    size_t cap=tile+bytes-1;
    CHECK(!gpu_plan_assembly(m,n,p,tile+bytes,tile,&cap,nullptr));
    CHECK(cap==tile+bytes-1);
    cap=0;
    CHECK(!gpu_plan_assembly(m,n,p,tile+bytes-1,tile,&cap,nullptr) && !cap);
    auto exact=gpu_plan_assembly(m,n,p,tile+bytes,tile,&cap,nullptr);
    CHECK(exact && cap==tile);
    gpu_assembly_discard(&exact);
    CHECK(dw_cuda_budget(100)==93 && dw_cuda_budget(99)==93);
    CHECK(cudaGetLastError()==cudaSuccess);
    for(int i=0;i<16;++i){
        GpuAssembly a;
        CHECK(!a.data() && !a.view().sum && !a.count());
        CHECK(a.allocate(m,n,p,bytes-1)==cudaErrorInvalidValue);
        CHECK(a.allocate(m,n,p,bytes)==cudaSuccess);
        auto v=a.view();
        CHECK(a.bytes()==bytes && a.count()==count);
        CHECK(v.width==m && v.plane==plane && v.sum==v.volume+count);
        CHECK(a.allocate(m,n,p,bytes)==cudaErrorInvalidValue && a.data()==v.volume);
        float host[count+plane];
        CHECK(cudaMemcpy(host,a.data(),bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
        for(float value:host) CHECK(value==0);
        CHECK(cudaMemset(v.volume,0xff,bytes)==cudaSuccess);

        // Abort after enqueueing a real weighting kernel, without a file.
        auto slot=gpu_assembly_new(m,n,p,bytes,nullptr);
        CHECK(slot);
        const int64_t pos[]={0,m-1,0,n-1,0,p-1};
        gpu_assembly_weights(slot,pos,pos);
        gpu_assembly_discard(&slot);
        CHECK(!slot);
        gpu_assembly_discard(&slot);
    }
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    std::puts("GpuAssembly: bounds, single allocation, zeroing and discard passed");
}
