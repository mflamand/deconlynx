// nvcc -std=c++17 -arch=native util/check_psf_spectrum.cu -o check_psf && ./check_psf
#include "../src/psf_spectrum.cuh"
#include <cstdio>
#include <cstring>
#include <random>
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
        float2 *p=nullptr;
        CHECK(cudaMalloc(&p,n*sizeof(float2))==cudaSuccess);
        CHECK(cudaMemcpy(p,bits.data(),n*sizeof(float2),cudaMemcpyHostToDevice)==cudaSuccess);
        psf_cache::view v;
        size_t size=0;
        CHECK(psf_cache::pack(p,n,SIZE_MAX,v,size)==cudaSuccess);
        psf_cache::release(v);
        size_t exact=size;
        CHECK(psf_cache::pack(p,n,exact-1,v,size)==cudaErrorMemoryAllocation);
        CHECK(!v.words && !v.index && !size);
        CHECK(psf_cache::pack(p,n,exact,v,size)==cudaSuccess && size==exact);
        unpack<<<(n+255)/256,256>>>(v,p,n);
        CHECK(cudaMemcpy(result.data(),p,n*sizeof(float2),cudaMemcpyDeviceToHost)==cudaSuccess);
        CHECK(bits==result);
        psf_cache::release(v);
        CHECK(cudaFree(p)==cudaSuccess);
    }
    std::puts("PSF spectrum: bit-exact round trips and allocation limits passed");
}
