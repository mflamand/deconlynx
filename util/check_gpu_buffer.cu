// nvcc -std=c++17 -arch=native util/check_gpu_buffer.cu -o check_gpu_buffer
// compute-sanitizer --tool memcheck --leak-check full ./check_gpu_buffer
#include "../src/gpu_buffer.hpp"
#include <cstdio>

using Buffer=deconlynx::GpuBuffer<unsigned>;
static_assert(!std::is_copy_constructible_v<Buffer>);
static_assert(!std::is_copy_assignable_v<Buffer>);
static_assert(std::is_nothrow_move_constructible_v<Buffer>);
static_assert(std::is_nothrow_move_assignable_v<Buffer>);
static_assert(std::is_nothrow_destructible_v<Buffer>);
static_assert(std::is_same_v<decltype(std::declval<const Buffer &>().data()),const unsigned *>);

#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)

// Model the planner's early return when a later allocation cannot fit.
// Reject the overflow deterministically without exhausting the user's GPU.
static cudaError_t rejected_trial()
{
    Buffer first,second;
    auto status=first.allocate(4096);
    if(status!=cudaSuccess) return status;
    return second.allocate((std::numeric_limits<std::size_t>::max)()/sizeof(unsigned)+1);
}

int main()
{
    for(int trial=0;trial<32;++trial){
        CHECK(rejected_trial()==cudaErrorInvalidValue);
        Buffer a,b;
        CHECK(!a && a.data()==nullptr && a.size()==0 && a.bytes()==0);
        CHECK(a.allocate(0)==cudaSuccess && !a);
        CHECK(a.allocate(17)==cudaSuccess && a.size()==17 && a.bytes()==17*sizeof(unsigned));
        auto original=a.data();
        CHECK(a.allocate(1)==cudaErrorInvalidValue && a.data()==original);
        unsigned value=42,readback=0;
        CHECK(cudaMemcpy(original,&value,sizeof(value),cudaMemcpyHostToDevice)==cudaSuccess);
        Buffer c(std::move(a));
        CHECK(!a && a.bytes()==0 && c.data()==original);
        CHECK(b.allocate(31)==cudaSuccess);
        b=std::move(c); // must free b's prior allocation
        CHECK(!c && c.size()==0 && b.data()==original && b.size()==17);
        auto &same=b;
        b=std::move(same);
        CHECK(b.data()==original);
        CHECK(cudaMemcpy(&readback,b.data(),sizeof(value),cudaMemcpyDeviceToHost)==cudaSuccess);
        CHECK(readback==value);
        CHECK(b.reset()==cudaSuccess && b.reset()==cudaSuccess && !b);
        CHECK(a.allocate(8)==cudaSuccess); // moved-from owner is reusable
    }
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    CHECK(cudaDeviceReset()==cudaSuccess);
    std::puts("GpuBuffer: ownership, data, reset and failed-trial checks passed");
}
