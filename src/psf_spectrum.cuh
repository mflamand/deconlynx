#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "gpu_buffer.hpp"
#include <memory>
#include <new>

// Immutable borrowed R2C half-spectrum. Only the tile's host-side owner
// can release storage; kernel arguments carry neither RAII nor byte counts.
namespace psf_cache {
constexpr unsigned group=128, mask=0x0fffffffu;
struct view {
    const uint2 *index=nullptr;
    const unsigned *words=nullptr;
};
static_assert(std::is_trivially_copyable_v<view>);

// A warp handles one component of 128 consecutive complex values.
// Strip common low zeros from magnitudes, and omit sign bits only if
// every sign is positive. This preserves negative zero and subnormals.
static __global__ void scan(const float2 *src,unsigned n,uint2 *index)
{
    unsigned b=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    unsigned first=b/2*group;
    if(first>=n) return;
    unsigned lo=~0u,hi=0,any=0;
    for(unsigned i=first+lane;i<first+group && i<n;i+=32){
        unsigned bits=__float_as_uint((b&1)?src[i].y:src[i].x);
        unsigned mag=bits&0x7fffffffu;
        lo=min(lo,mag); hi=max(hi,mag); any|=bits;
    }
    // Shuffle reductions also work on pre-Ampere GPUs. Empty lanes in
    // the last group supply neutral values rather than leaving the warp.
    for(int d=16;d;d/=2){
        lo=min(lo,__shfl_down_sync(~0u,lo,d));
        hi=max(hi,__shfl_down_sync(~0u,hi,d));
        any|=__shfl_down_sync(~0u,any,d);
    }
    if(!lane){
        unsigned shift=any?min(15,__ffs(any)-1):0;
        unsigned width=32-__clz((hi-lo)>>shift)+(any>>31);
        index[b]=make_uint2(lo|(any&0x80000000u),(shift<<28)|max(1u,width));
    }
}

// Each width bit costs four 32-bit words per group. Offsets are stored
// in these units, leaving four high bits for the common shift. Adjacent
// offsets give the width, so a complete entry needs just eight bytes.
static __global__ void encode(const float2 *src,unsigned n,const uint2 *index,unsigned *words)
{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float2 z=src[i];
    for(unsigned k=0;k<2;++k){
        unsigned j=2*(i/group)+k;
        uint2 h=index[j];
        unsigned w=(index[j+1].y-h.y)&mask, bit=i%group*w, s=bit%32;
        unsigned v=__float_as_uint(k?z.y:z.x);
        unsigned delta=((v-h.x)&0x7fffffffu)>>(h.y>>28);
        unsigned u=(delta<<(h.x>>31))|(v>>31);
        unsigned *p=words+4*(h.y&mask)+bit/32;
        atomicOr(p,u<<s);
        if(s+w>32) atomicOr(p+1,u>>(32-s));
    }
}

static __device__ __forceinline__ float component(const unsigned *words,const uint2 *t,unsigned i)
{
    uint2 h=t[0];
    unsigned w=(t[1].y-h.y)&mask, bit=i%group*w;
    auto p=words+4*(h.y&mask)+bit/32;
    unsigned u=__funnelshift_r(p[0],p[1],bit%32)&(~0u>>(32-w));
    unsigned sign=h.x>>31;
    unsigned mag=(h.x&0x7fffffffu)+((u>>sign)<<(h.y>>28));
    return __uint_as_float(((u&sign)<<31)|mag);
}
static __device__ __forceinline__ float2 load(view v,unsigned i)
{
    auto h=v.index+2*(i/group);
    return make_float2(component(v.words,h,i),component(v.words,h+1,i));
}

inline size_t table_bytes(unsigned n)
{
    return (2*((size_t(n)+group-1)/group)+1)*sizeof(uint2);
}
} // namespace psf_cache

namespace deconlynx {

// Move both buffers together. No cached raw pointers or size fields can
// become stale in a moved-from owner. Keep the allocating GPU current.
class CompressedPsf final {
    GpuBuffer<uint2> index_;
    GpuBuffer<unsigned> words_;

public:
    CompressedPsf()=default;
    CompressedPsf(const CompressedPsf &)=delete;
    CompressedPsf &operator=(const CompressedPsf &)=delete;
    CompressedPsf(CompressedPsf &&) noexcept=default;
    CompressedPsf &operator=(CompressedPsf &&) noexcept=default;

    explicit operator bool() const noexcept { return bool(words_); }
    size_t bytes() const noexcept { return index_.bytes()+words_.bytes(); }
    psf_cache::view view() const noexcept { return {index_.data(),words_.data()}; }
    cudaError_t reset() noexcept
    {
        auto payload=words_.reset();
        auto table=index_.reset();
        return payload==cudaSuccess?table:payload;
    }

    // A rejected candidate must leave the dense FFT usable for fallback.
    // Only publish after successful enqueue, on the same stream as load().
    [[nodiscard]] cudaError_t pack(const float2 *src,unsigned n,size_t limit)
    {
        if(!n || n>0x7fffffffu || !src || words_ || index_) return cudaErrorInvalidValue;
        const size_t table=psf_cache::table_bytes(n);
        if(table>limit) return cudaErrorMemoryAllocation;
        const unsigned count=unsigned(table/sizeof(uint2))-1;
        std::unique_ptr<uint2[]> meta(new(std::nothrow) uint2[count+1]);
        if(!meta) return cudaErrorMemoryAllocation;
        CompressedPsf pending;
        auto e=pending.index_.allocate(count+1);
        if(e!=cudaSuccess) return e;
        auto index=pending.index_.data();
        psf_cache::scan<<<(count+7)/8,256>>>(src,n,index);
        if((e=cudaGetLastError())!=cudaSuccess) return e;
        e=cudaMemcpy(meta.get(),index,count*sizeof(uint2),cudaMemcpyDeviceToHost);
        if(e!=cudaSuccess) return e;
        unsigned units=0;
        for(unsigned j=0;j<count;++j){
            unsigned width=meta[j].y&psf_cache::mask;
            if(width>psf_cache::mask-units) return cudaErrorMemoryAllocation;
            meta[j].y=(meta[j].y&~psf_cache::mask)|units;
            units+=width;
        }
        meta[count]=make_uint2(0,units);
        // Include the terminal offset above and one guard word for the
        // final funnel read. Check capacity before allocating the payload.
        size_t words=size_t(units)*4+1;
        if(words>(limit-table)/sizeof(unsigned)) return cudaErrorMemoryAllocation;
        e=cudaMemcpy(index,meta.get(),table,cudaMemcpyHostToDevice);
        if(e!=cudaSuccess) return e;
        if((e=pending.words_.allocate(words))!=cudaSuccess) return e;
        auto data=pending.words_.data();
        if((e=cudaMemset(data,0,pending.words_.bytes()))!=cudaSuccess) return e;
        psf_cache::encode<<<(n+255)/256,256>>>(src,n,index,data);
        if((e=cudaGetLastError())!=cudaSuccess) return e;
        *this=std::move(pending);
        return cudaSuccess;
    }
};
} // namespace deconlynx
