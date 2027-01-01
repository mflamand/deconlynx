#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

// Immutable, lossless cache for the R2C half-spectrum. Ownership stays
// with the plan, while a small view can be passed by value to multiply().
namespace psf_cache {
constexpr unsigned group=128, mask=0x0fffffffu;
struct view {
    uint2 *index=nullptr;
    unsigned *words=nullptr;
};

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
static __global__ void encode(const float2 *src,unsigned n,view out)
{
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float2 z=src[i];
    for(unsigned k=0;k<2;++k){
        unsigned j=2*(i/group)+k;
        uint2 h=out.index[j];
        unsigned w=(out.index[j+1].y-h.y)&mask, bit=i%group*w, s=bit%32;
        unsigned v=__float_as_uint(k?z.y:z.x);
        unsigned delta=((v-h.x)&0x7fffffffu)>>(h.y>>28);
        unsigned u=(delta<<(h.x>>31))|(v>>31);
        unsigned *p=out.words+4*(h.y&mask)+bit/32;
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

inline void release(view &v)
{
    if(v.words) cudaFree(v.words);
    if(v.index) cudaFree(v.index);
    v={};
}
inline size_t table_bytes(unsigned n)
{
    return (2*((size_t(n)+group-1)/group)+1)*sizeof(uint2);
}

// dst must be empty. Never allocate beyond limit, including the table,
// terminal offset and one guard word for the final funnel read. On any
// failure leave the dense input untouched and dst empty for fallback.
inline cudaError_t pack(const float2 *src,unsigned n,size_t limit,view &dst,size_t &bytes)
{
    bytes=0;
    if(!n || n>0x7fffffffu || !src || dst.words || dst.index) return cudaErrorInvalidValue;
    const size_t table=table_bytes(n);
    if(table>limit) return cudaErrorMemoryAllocation;
    const unsigned count=unsigned(table/sizeof(uint2))-1;
    std::vector<uint2> meta(count+1);
    auto fail=[&](cudaError_t e){ release(dst); return e; };
    cudaError_t e=cudaMalloc(&dst.index,table);
    if(e!=cudaSuccess) return fail(e);
    scan<<<(count+7)/8,256>>>(src,n,dst.index);
    if((e=cudaGetLastError())!=cudaSuccess) return fail(e);
    e=cudaMemcpy(meta.data(),dst.index,count*sizeof(uint2),cudaMemcpyDeviceToHost);
    if(e!=cudaSuccess) return fail(e);
    unsigned units=0;
    for(unsigned j=0;j<count;++j){
        unsigned width=meta[j].y&mask;
        if(width>mask-units) return fail(cudaErrorMemoryAllocation);
        meta[j].y=(meta[j].y&~mask)|units;
        units+=width;
    }
    meta[count]=make_uint2(0,units);
    size_t payload=(size_t(units)*4+1)*sizeof(unsigned);
    if(payload>limit-table) return fail(cudaErrorMemoryAllocation);
    e=cudaMemcpy(dst.index,meta.data(),table,cudaMemcpyHostToDevice);
    if(e!=cudaSuccess) return fail(e);
    if((e=cudaMalloc(&dst.words,payload))!=cudaSuccess) return fail(e);
    if((e=cudaMemset(dst.words,0,payload))!=cudaSuccess) return fail(e);
    encode<<<(n+255)/256,256>>>(src,n,dst);
    if((e=cudaGetLastError())!=cudaSuccess) return fail(e);
    bytes=table+payload;
    return cudaSuccess;
}
} // namespace psf_cache
