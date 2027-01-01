// nvcc -std=c++17 -arch=native util/check_psf_spectrum.cu -o check_psf && ./check_psf
#include "../src/psf_spectrum.cuh"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using deconlynx::CompressedPsf;
static_assert(!std::is_copy_constructible_v<CompressedPsf>);
static_assert(!std::is_copy_assignable_v<CompressedPsf>);
static_assert(std::is_nothrow_move_constructible_v<CompressedPsf>);
static_assert(std::is_nothrow_move_assignable_v<CompressedPsf>);
static_assert(std::is_nothrow_destructible_v<CompressedPsf>);
static_assert(std::is_same_v<decltype(psf_cache::view::words),const unsigned *>);
static_assert(std::is_same_v<decltype(psf_cache::view::index),const uint2 *>);
#define CHECK(x) do { if(!(x)){ std::fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); return 1; } } while(0)
__global__ void unpack(psf_cache::view v,float2 *out,unsigned n)
{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) out[i]=psf_cache::load(v,i);
}
int main()
{
    std::mt19937 rng(7);
    for(unsigned n:{1u,31u,127u,128u,129u,1025u,65539u}){
        std::vector<unsigned> bits(2*n),result(2*n);
        for(auto &x:bits) x=rng();
        // Positive-only groups, negative zero, subnormals, repeated
        // components, 32-bit mixed-sign groups and partial end groups.
        for(unsigned i=0;i<n && i<128;++i){
            bits[2*i]=0x3f800000u+i*16;
            bits[2*i+1]=i==0?0x80000000u:1;
        }
        for(unsigned i=128;i<n && i<256;++i) bits[2*i]=bits[2*i+1]=0;
        deconlynx::GpuBuffer<float2> source;
        CHECK(source.allocate(n)==cudaSuccess);
        auto p=source.data();
        CHECK(cudaMemcpy(p,bits.data(),n*sizeof(float2),cudaMemcpyHostToDevice)==cudaSuccess);
        CompressedPsf a,b;
        CHECK(a.pack(nullptr,n,SIZE_MAX)==cudaErrorInvalidValue);
        CHECK(a.pack(p,0,SIZE_MAX)==cudaErrorInvalidValue);
        CHECK(a.pack(p,0x80000000u,SIZE_MAX)==cudaErrorInvalidValue);
        CHECK(a.pack(p,n,psf_cache::table_bytes(n)-1)==cudaErrorMemoryAllocation);
        CHECK(!a && !a.bytes() && !a.view().index && !a.view().words);
        CHECK(a.pack(p,n,SIZE_MAX)==cudaSuccess);
        const size_t exact=a.bytes();
        auto v=a.view();
        CHECK(a.pack(p,n,exact)==cudaErrorInvalidValue && a.bytes()==exact);
        CompressedPsf moved(std::move(a));
        CHECK(!a && !a.bytes() && !a.view().index && !a.view().words);
        // Reject after the index scan, then retry on the same empty owner.
        CHECK(a.pack(p,n,exact-1)==cudaErrorMemoryAllocation);
        CHECK(!a && !a.bytes() && !a.view().index && !a.view().words);
        CHECK(cudaMemcpy(result.data(),p,n*sizeof(float2),cudaMemcpyDeviceToHost)==cudaSuccess);
        CHECK(bits==result);
        CHECK(a.pack(p,n,exact)==cudaSuccess && a.bytes()==exact);
        a=std::move(moved); // release both buffers of the previous cache
        CHECK(!moved && !moved.bytes());
        auto &same=a;
        a=std::move(same);
        CHECK(a.bytes()==exact && a.view().index==v.index && a.view().words==v.words);
        CHECK(b.pack(p,n,exact)==cudaSuccess);
        CHECK(b.reset()==cudaSuccess && b.reset()==cudaSuccess && !b && !b.bytes());
        unpack<<<(n+255)/256,256>>>(a.view(),p,n);
        CHECK(cudaGetLastError()==cudaSuccess);
        CHECK(cudaMemcpy(result.data(),p,n*sizeof(float2),cudaMemcpyDeviceToHost)==cudaSuccess);
        CHECK(bits==result);
        // Leave a live cache to exercise scope cleanup under Compute Sanitizer.
    }
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    std::puts("CompressedPsf: bit-exact round trips, budget rejection and ownership passed");
}
