#include "shb_cuda.h"
#include <cuda_runtime.h>
#include "gpu_buffer.hpp"
#include "gpu_volume.hpp"
#include "fft_layout.hpp"
#include "gpu_memory_plan.hpp"
#include "volume.hpp"
#include "gpu_assembly.hpp"
#include <cerrno>
#include <new>
#include "cufft_plan.hpp"
#include "psf_spectrum.cuh"
#include <cufft.h>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <utility>
#include <cstring>
#include <chrono>
#include <string>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <locale>
#include <vector>
#include <memory>
#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef _WIN32
#include <windows.h>
#define DW_STR_IMPL(x) #x
#define DW_STR(x) DW_STR_IMPL(x)
#endif
#if defined(__linux__) && __has_include(<nvml.h>)
#include <dlfcn.h>
#include <nvml.h>
#define DW_NVML 1
#endif

// Fatal errors follow the CLI's existing processing-error convention.
#define CUDA(call) do { cudaError_t e_=(call); if(e_!=cudaSuccess){ \
    fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e_)); exit(EXIT_FAILURE); } } while(0)
#define FFT(call) do { cufftResult r_=(call); if(r_!=CUFFT_SUCCESS){ \
    fprintf(stderr,"%s: cuFFT error %d\n",#call,int(r_)); exit(EXIT_FAILURE); } } while(0)

// Kernel arguments and the C ABI see a borrowed view, never the owners.
struct dw_gpu {
    int m,n,p,a,b,c,total,freq;
    int row_extra; // Zero for separate storage; 1 (odd) or 2 (even) in place.
    size_t required;
    float *image,*x,*prev,*work,*weight;
    // A packed tile uses a block table and bitstream, or a bounded
    // staging area plus host FP32 values when the stream would not fit.
    unsigned *minimum,*offset;
    float *host_weights;
    size_t weight_bytes;
    bool packed;
    cufftComplex *psf,*spectrum;
    psf_cache::view compressed;
    cufftHandle forward,inverse;
    double *error;
};
static_assert(std::is_trivially_copyable_v<dw_gpu>);
using deconlynx::GpuBuffer;
using deconlynx::GpuVolume;
using deconlynx::CufftPlan;
using deconlynx::VolumeShape;
using deconlynx::VolumeView;
using grid=VolumeShape; // The planner's grid is a logical real-space shape.

using deconlynx::FftLayout;
using deconlynx::GpuMemoryPlan;
using WeightPlan=GpuMemoryPlan::Weights;
using Budget=GpuMemoryPlan::Budget;
static_assert(sizeof(unsigned)==WeightPlan::word && sizeof(float)==WeightPlan::word);
static_assert(sizeof(cufftComplex)==2*sizeof(float));

// Roles swap each iteration, but the two allocations never change owners.
// In shared mode real_work stays empty: work merely aliases spectrum.
struct GpuTile {
    dw_gpu view{};
    GpuVolume<float> image,estimate_a,estimate_b,real_work;
    // Weights can hold packed words or a bounded staging buffer, not
    // necessarily one float per voxel. Keep their raw capacity explicit.
    GpuBuffer<float> weights;
    GpuBuffer<unsigned> minimum,offset;
    GpuVolume<cufftComplex> spectrum;
    GpuBuffer<double> error;
    std::unique_ptr<float[]> host_weights;

    // Independent of boundary weights; replacing the tile releases both.
    deconlynx::CompressedPsf compressed;
};

// Publish a borrowed pointer only after the allocation has succeeded.
template<class T>
static cudaError_t bind_volume(GpuVolume<T> &owner,T *&view,VolumeShape shape)
{
    auto status=owner.allocate(shape);
    if(status==cudaSuccess) view=owner.data();
    return status;
}
template<class T>
static cudaError_t bind_buffer(GpuBuffer<T> &owner,T *&view,size_t count)
{
    auto status=owner.allocate(count);
    if(status==cudaSuccess) view=owner.data();
    return status;
}
constexpr int threads=256;
static int blocks(int n) { return 1+(n-1)/threads; }

// One set per tile, outside the device kernel arguments. Events bracket
// the nine operations on stream zero; the existing blocking error read
// completes them all, so no extra synchronization is needed per kernel.
struct dw_profile {
    FILE *log;
    std::chrono::steady_clock::time_point start;
    cudaEvent_t edge[10];
    double ms[9]{};
    int steps=0;
};

dw_profile *gpu_profile_begin(FILE *log)
{
    auto p=new dw_profile{};
    p->log=log;
    for(auto &e:p->edge) CUDA(cudaEventCreate(&e));
    p->start=std::chrono::steady_clock::now();
    return p;
}

void gpu_profile_mark(dw_profile *p,const char *phase)
{
    if(!p) return;
    auto now=std::chrono::steady_clock::now();
    fprintf(p->log,"PROFILE host %s %.6f\n",phase,
            std::chrono::duration<double>(now-p->start).count());
    p->start=now;
}

static void edge(dw_profile *p,int i)
{
    if(p) CUDA(cudaEventRecord(p->edge[i],0));
}

void gpu_profile_end(dw_profile *p,int readback)
{
    if(!p) return;
    if(readback) gpu_profile_mark(p,"readback");
    fprintf(p->log,"PROFILE steps %d\n",p->steps);
    // GPU times are a breakdown of host iterations, not additional time.
    fprintf(p->log,"PROFILE gpu forward %.6f\nPROFILE gpu inverse %.6f\n"
            "PROFILE gpu multiply %.6f\nPROFILE gpu extrapolate %.6f\n"
            "PROFILE gpu ratio_error %.6f\nPROFILE gpu update %.6f\n",
            (p->ms[1]+p->ms[5])/1000,(p->ms[3]+p->ms[7])/1000,
            (p->ms[2]+p->ms[6])/1000,p->ms[0]/1000,p->ms[4]/1000,p->ms[8]/1000);
    for(auto e:p->edge) CUDA(cudaEventDestroy(e));
    delete p;
}

size_t dw_cuda_budget(size_t available)
{
    return Budget::from_free(available).limit;
}

size_t gpu_free_bytes(void)
{
    size_t available,total;
    CUDA(cudaMemGetInfo(&available,&total));
#ifdef DW_NVML
    // WSL may report more CUDA memory than is physically free on Windows.
    void *lib=dlopen("libnvidia-ml.so.1",RTLD_LAZY|RTLD_LOCAL);
    if(lib){
        auto init=(decltype(&nvmlInit_v2))dlsym(lib,"nvmlInit_v2");
        auto stop=(decltype(&nvmlShutdown))dlsym(lib,"nvmlShutdown");
        auto find=(decltype(&nvmlDeviceGetHandleByUUID))dlsym(lib,"nvmlDeviceGetHandleByUUID");
        auto memory=(decltype(&nvmlDeviceGetMemoryInfo))dlsym(lib,"nvmlDeviceGetMemoryInfo");
        if(init && stop && find && memory && init()==NVML_SUCCESS){
            int id;
            cudaDeviceProp prop;
            CUDA(cudaGetDevice(&id));
            CUDA(cudaGetDeviceProperties(&prop,id));
            char uuid[48]="GPU-";
            int pos=4;
            for(int i=0;i<16;i++){
                if(i==4 || i==6 || i==8 || i==10) uuid[pos++]='-';
                pos+=snprintf(uuid+pos,sizeof(uuid)-pos,"%02x",(unsigned char)prop.uuid.bytes[i]);
            }
            nvmlDevice_t dev;
            nvmlMemory_t info;
            if(find(uuid,&dev)==NVML_SUCCESS && memory(dev,&info)==NVML_SUCCESS){
                fprintf(stderr,"VRAM: CUDA %zu MiB, NVML %llu MiB free\n",
                        available>>20,(unsigned long long)(info.free>>20));
                if(info.free<available) available=info.free;
            }
            stop();
        }
        dlclose(lib);
    }
#endif
    return available;
}

// FftLayout accounts for dense storage; compression policies below
// replace only the corresponding dense terms with their measured sizes.
using work_policy=GpuMemoryPlan::Work;
using WorkOptions=GpuMemoryPlan::Workspace;
constexpr auto AUTO_WORK=GpuMemoryPlan::AUTO_WORK;
constexpr auto SEPARATE_WORK=GpuMemoryPlan::SEPARATE_WORK;
constexpr auto SHARED_WORK=GpuMemoryPlan::SHARED_WORK;
// The C caller passes this opaque layout token back to gpu_start.
constexpr int shared_bit=1, packed_bit=2, group_size=WeightPlan::group_size;
enum weight_policy { AUTO_WEIGHTS, DENSE_WEIGHTS, PACKED_WEIGHTS };
static weight_policy weight_mode()
{
    const char *v=std::getenv("DW_CUDA_WEIGHTS");
    if(!v || !*v || !std::strcmp(v,"auto")) return AUTO_WEIGHTS;
    if(!std::strcmp(v,"dense")) return DENSE_WEIGHTS;
    if(!std::strcmp(v,"packed")) return PACKED_WEIGHTS;
    fprintf(stderr,"DW_CUDA_WEIGHTS must be auto, dense or packed\n");
    exit(EXIT_FAILURE);
}
static work_policy policy()
{
    const char *v=std::getenv("DW_CUDA_WORK_BUFFER");
    if(!v || !*v || !std::strcmp(v,"auto")) return AUTO_WORK;
    if(!std::strcmp(v,"separate")) return SEPARATE_WORK;
    if(!std::strcmp(v,"shared")) return SHARED_WORK;
    fprintf(stderr,"DW_CUDA_WORK_BUFFER must be auto, separate or shared\n");
    exit(EXIT_FAILURE);
}
static const char *work_name(bool shared){ return shared?"shared":"separate"; }

// Plan without allocating scratch. Both directions borrow the same buffer,
// so only the larger requirement contributes to the live memory footprint.
static size_t estimate_scratch(VolumeShape d)
{
    GpuMemoryPlan::Scratch scratch;
    // Release each probe before creating the next handle. Only byte
    // counts survive; the execution pair is built transactionally below.
    auto query=[&](cufftType type,size_t &bytes){
        CufftPlan plan;
        if(plan.make3d(d.z,d.y,d.x,type,&bytes)!=CUFFT_SUCCESS) return false;
        FFT(plan.reset());
        return true;
    };
    if(!query(CUFFT_R2C,scratch.forward) || !query(CUFFT_C2R,scratch.inverse))
        return SIZE_MAX;
    return scratch.peak();
}

static size_t compact_required(int64_t m,int64_t n,int64_t p,int64_t a,int64_t b,int64_t c,
                               int weighted,size_t budget,bool packed=false)
{
    const FftLayout fft{VolumeShape::from(m,n,p),VolumeShape::from(a,b,c)};
    if(!fft.valid()) return SIZE_MAX;
    GpuMemoryPlan plan{fft,true};
    const size_t weights=plan.weights().preflight(weighted,packed);
    const auto bytes=plan.dense(weights);
    if(bytes==SIZE_MAX || bytes>budget) return bytes;
    plan.scratch=estimate_scratch(fft.real);
    return plan.dense(weights);
}

// One workspace per serial execution stream. Never retain an old grid
// while allocating its replacement: preflight budgets only one live pair.
class GpuWorkspace final {
    int device_;
    grid shape_;
    // Reverse destruction order: tile views, both plans, then scratch.
    GpuBuffer<unsigned char> scratch_;
    CufftPlan forward_,inverse_;
    std::unique_ptr<GpuTile> tile_;

public:
    GpuWorkspace(int device,grid shape):device_(device),shape_(shape) {}
    GpuWorkspace(const GpuWorkspace &)=delete;
    GpuWorkspace &operator=(const GpuWorkspace &)=delete;

    int device() const { return device_; }
    size_t scratch_bytes() const { return scratch_.bytes(); }
    cufftHandle forward() const { return forward_.get(); }
    cufftHandle inverse() const { return inverse_.get(); }
    GpuTile *tile() { return tile_.get(); }
    const dw_gpu *view() const { return tile_?&tile_->view:nullptr; }
    bool matches(int device,int64_t a,int64_t b,int64_t c) const
    {
        return device_==device && shape_.x==a && shape_.y==b && shape_.z==c;
    }
    bool same_input(int64_t m,int64_t n,int64_t p) const
    {
        auto g=view();
        return g && g->m==m && g->n==n && g->p==p;
    }
    // A padded FFT match alone does not establish support-mask compatibility.
    bool reusable(grid input,bool shared,bool packed,bool weighted) const
    {
        return same_input(input.x,input.y,input.z) && bool(view()->row_extra)==shared &&
               view()->packed==packed && bool(view()->weight)==weighted;
    }

    // Build transactionally. A failed trial cannot expose a half-bound pair.
    bool prepare(FILE *log)
    {
        if(forward_) return true;
        GpuBuffer<unsigned char> area;
        CufftPlan f,r;
        GpuMemoryPlan::Scratch scratch;
        auto d=shape_;
        if(f.make3d(d.z,d.y,d.x,CUFFT_R2C,&scratch.forward)!=CUFFT_SUCCESS ||
           r.make3d(d.z,d.y,d.x,CUFFT_C2R,&scratch.inverse)!=CUFFT_SUCCESS) return false;
        const size_t need=scratch.peak();
        if(need==SIZE_MAX) return false;
        if(need && (area.allocate(need)!=cudaSuccess ||
                    f.set_work_area(area.data())!=CUFFT_SUCCESS ||
                    r.set_work_area(area.data())!=CUFFT_SUCCESS)) return false;
        scratch_=std::move(area);
        forward_=std::move(f);
        inverse_=std::move(r);
        if(log) fprintf(log,"Shared cuFFT workspace: %zu bytes (forward %zu, inverse %zu)\n",
                        need,scratch.forward,scratch.inverse);
        return true;
    }
    void release()
    {
        tile_.reset();
        FFT(forward_.reset());
        FFT(inverse_.reset());
        CUDA(scratch_.reset());
    }

    // Compressed trials stage the same tile in two steps: do not reserve
    // the image or first estimate until the measured caches actually fit.
    GpuTile &begin_tile(grid input,bool shared,bool packed)
    {
        tile_=std::make_unique<GpuTile>();
        auto &g=tile_->view;
        g.m=input.x; g.n=input.y; g.p=input.z;
        g.a=shape_.x; g.b=shape_.y; g.c=shape_.z;
        const FftLayout fft{input,shape_};
        g.total=int(fft.real.volume()); g.freq=int(fft.spectrum().volume());
        g.forward=forward(); g.inverse=inverse();
        g.packed=packed; g.row_extra=fft.row_extra(shared);
        g.required=GpuMemoryPlan{fft,shared,scratch_bytes()}.dense();
        return *tile_;
    }
    static float *work_pointer(bool shared,cufftComplex *spectrum,float *separate)
    {
        return shared?reinterpret_cast<float *>(spectrum):separate;
    }
    cudaError_t allocate_transform()
    {
        auto &t=*tile_;
        auto &g=t.view;
        const FftLayout fft{{g.m,g.n,g.p},shape_};
        auto status=bind_volume(t.spectrum,g.spectrum,fft.spectrum());
        if(status!=cudaSuccess) return status;
        if(!g.row_extra){
            status=t.real_work.allocate(shape_);
            if(status!=cudaSuccess) return status;
        }
        // The estimates never alias spectrum, only disposable real work can.
        g.work=work_pointer(g.row_extra!=0,g.spectrum,t.real_work.data());
        return bind_buffer(t.error,g.error,1);
    }
    void allocate_tile(grid input,bool shared,bool packed,bool weighted)
    {
        auto &t=begin_tile(input,shared,packed);
        auto &g=t.view;
        CUDA(bind_volume(t.image,g.image,input));
        CUDA(bind_volume(t.estimate_a,g.x,shape_));
        CUDA(bind_volume(t.estimate_b,g.prev,shape_));
        if(weighted && !packed){
            g.weight_bytes=WeightPlan{shape_.volume()}.dense();
            CUDA(bind_buffer(t.weights,g.weight,g.weight_bytes/sizeof(float)));
        }
        CUDA(allocate_transform());
    }
};

struct dw_gpu_plans {
    dw_gpu_plans(int device,grid shape):workspace(device,shape) {}
    GpuWorkspace workspace;
    GpuVolume<cufftComplex> psf;
    dw_psf_key key{};
};

// Keep the C handle opaque and independent of the replaceable FFT workspace.
struct dw_assembly {
    int device;
    deconlynx::GpuAssembly accumulator;
};

dw_assembly *gpu_assembly_new(int64_t m,int64_t n,int64_t p,size_t headroom,FILE *log)
{
    if(!deconlynx::GpuAssembly::fits(m,n,p,headroom)) return nullptr;
    std::unique_ptr<dw_assembly> a(new(std::nothrow) dw_assembly{});
    if(!a) return nullptr;
    CUDA(cudaGetDevice(&a->device));
    // Make one optional allocation before processing any tiles. A failed
    // reservation must not discard partial output or poison later checks.
    cudaError_t status=a->accumulator.allocate(m,n,p,headroom);
    if(status!=cudaSuccess){
        if(status!=cudaErrorMemoryAllocation) CUDA(status);
        (void)cudaGetLastError();
        return nullptr;
    }
    if(log) fprintf(log,"CUDA assembly allocation: %zu bytes including XY weights\n",
                    a->accumulator.bytes());
    return a.release();
}

// A tile is transient, but the assembly allocation stays resident for
// the whole image. Charge it once, not once per tile. Preserve the job
// cap on failure so the disk path has the original workspace budget.
dw_assembly *gpu_plan_assembly(int64_t m,int64_t n,int64_t p,size_t limit,
                               size_t peak,size_t *job_cap,FILE *log)
{
    const auto budget=Budget{limit}.capped(*job_cap?*job_cap:SIZE_MAX);
    const auto assembly=GpuMemoryPlan::Assembly{m,n,p}.bytes();
    auto acc=budget.fits(peak,assembly)?
        gpu_assembly_new(m,n,p,budget.remaining(peak),log):nullptr;
    const auto resident=acc?acc->accumulator.bytes():0;
    if(acc) *job_cap=budget.remaining(resident);
    if(log) fprintf(log,"CUDA global plan: tile %zu assembly %zu total %zu budget %zu\n",
                    peak,resident,GpuMemoryPlan::add(peak,resident),budget.limit);
    return acc;
}

struct roi {
    int4 x,y;
    int w,h;
};
static roi region(const int64_t *pos,const int64_t *ext)
{
    return {make_int4(ext[0],pos[0],pos[1],ext[1]),
            make_int4(ext[2],pos[2],pos[3],ext[3]),
            int(ext[1]-ext[0]+1),int(ext[3]-ext[2]+1)};
}

// Match tiling.c:getWeight1d, including its asymmetric floating-point
// evaluation of the two ramps. Only points in the extended tile are visited.
__device__ static float ramp(int4 r,int x)
{
    if(x<r.y) return (float(x)-r.x+1.f)/(float(r.y)-r.x+1.f);
    if(x>r.z) return 1.f-(float(x)-r.z)/(float(r.w)-r.z+1.f);
    return 1.f;
}

// Rebuild the view after SHB swaps pointers. Both assembly and readback
// take the low corner and retain the full FFT row and slice strides.
static VolumeView<float> estimate_view(const dw_gpu &g,bool previous,bool crop)
{
    auto full=VolumeView<float>::contiguous(previous?g.prev:g.x,{g.a,g.b,g.c},g.total);
    auto result=crop?full.subview(0,0,0,{g.m,g.n,g.p}):full;
    if(!result) CUDA(cudaErrorInvalidValue);
    return result;
}

template<bool weights> __global__ void blend(deconlynx::AssemblyView a,roi r,
                                             VolumeView<const float> src,float offset,int count)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int u=i%r.w,v=(i/r.w)%r.h,x=r.x.x+u,y=r.y.x+v;
    size_t xy=x+a.width*y;
    float w=fminf(ramp(r.x,x),ramp(r.y,y));
    // Kernels are issued serially in the original tile order. Each thread
    // owns one output voxel, so overlapping tiles require no atomics.
    if(weights){ a.sum[xy]+=w; return; }
    int z=i/(r.w*r.h);
    float value=src(u,v,z);
    if(offset>0){
        value-=offset;
        if(value<0) value=0;
    }
    size_t j=xy+z*a.plane;
    // Do not contract the host's separate multiply/add into an FMA.
    a.volume[j]=__fadd_rn(a.volume[j],__fmul_rn(w/a.sum[xy],value));
}

void gpu_assembly_weights(dw_assembly *a,const int64_t *pos,const int64_t *ext)
{
    roi r=region(pos,ext);
    blend<true><<<blocks(r.w*r.h),threads>>>(a->accumulator.view(),r,VolumeView<const float>{},0,r.w*r.h);
    CUDA(cudaGetLastError());
}

void gpu_assembly_add(dw_assembly *a,const dw_gpu_plans *plans,const int64_t *pos,
                      const int64_t *ext,float offset,int previous,int profile)
{
    auto g=plans->workspace.view();
    roi r=region(pos,ext);
    auto src=estimate_view(*g,previous,true).as_const();
    if(r.w!=src.shape().x || r.h!=src.shape().y) CUDA(cudaErrorInvalidValue);
    int count=int(src.shape().volume());
    blend<false><<<blocks(count),threads>>>(a->accumulator.view(),r,src,offset,count);
    CUDA(cudaGetLastError());
    if(profile) CUDA(cudaStreamSynchronize(0));
}

static cudaError_t write_assembly(const deconlynx::GpuAssembly &a,const char *path,int &io)
{
    // Stream the finished volume once into the existing TIFF/NPY pipeline.
    // Bounded staging avoids a second full-volume allocation in system RAM.
    const size_t limit=4*1024*1024;
    const size_t chunk=a.count()<limit?a.count():limit;
    std::unique_ptr<float[]> buf(new(std::nothrow) float[chunk]);
    if(!buf){ io=ENOMEM; return cudaSuccess; }
    std::unique_ptr<FILE,decltype(&fclose)> f(fopen(path,"wb"),&fclose);
    if(!f){ io=errno?errno:EIO; return cudaSuccess; }
    for(size_t i=0;i<a.count();i+=chunk){
        size_t n=a.count()-i;
        if(n>chunk) n=chunk;
        auto status=cudaMemcpy(buf.get(),a.data()+i,n*sizeof(float),cudaMemcpyDeviceToHost);
        if(status!=cudaSuccess) return status;
        if(fwrite(buf.get(),sizeof(float),n,f.get())!=n){
            io=errno?errno:EIO;
            return cudaSuccess;
        }
    }
    if(fclose(f.release())) io=errno?errno:EIO;
    return cudaSuccess;
}

// Destroy the owner on its original GPU even if the caller changed devices.
// Unwind staging, file and device storage before the CLI's fatal error path.
static void close_assembly(dw_assembly *raw,const char *path)
{
    if(!raw) return;
    std::unique_ptr<dw_assembly> owner(raw);
    int device,io=0;
    CUDA(cudaGetDevice(&device));
    bool restore=device!=owner->device;
    if(restore) CUDA(cudaSetDevice(owner->device));
    auto status=path?write_assembly(owner->accumulator,path,io):cudaSuccess;
    owner.reset();
    if(restore) CUDA(cudaSetDevice(device));
    CUDA(status);
    if(io){ errno=io; perror(path); exit(EXIT_FAILURE); }
}

void gpu_assembly_finish(dw_assembly *a,const char *path)
{
    close_assembly(a,path);
}

void gpu_assembly_discard(dw_assembly **slot)
{
    if(slot) close_assembly(std::exchange(*slot,nullptr),nullptr);
}

int gpu_has_spectrum(const dw_gpu_plans *plans)
{
    return plans && plans->workspace.view() && plans->workspace.view()->compressed.words;
}
int gpu_psf_hit(const dw_gpu_plans *plans,int64_t a,int64_t b,int64_t c,dw_psf_key k)
{
    if(!plans || (!plans->psf && !gpu_has_spectrum(plans)))
        return 0;
    int device;
    CUDA(cudaGetDevice(&device));
    auto old=plans->key;
    return plans->workspace.matches(device,a,b,c) && old.m==k.m && old.n==k.n && old.p==k.p &&
           std::memcmp(old.data,k.data,sizeof(float)*k.m*k.n*k.p)==0;
}

void gpu_release_plans(dw_gpu_plans **slot)
{
    auto p=*slot;
    if(!p) return;
    int device;
    CUDA(cudaGetDevice(&device));
    bool restore=device!=p->workspace.device();
    if(restore) CUDA(cudaSetDevice(p->workspace.device()));
    p->workspace.release();
    delete[] p->key.data;
    // Destroy device owners before restoring the caller's current GPU.
    delete p;
    if(restore) CUDA(cudaSetDevice(device));
    *slot=nullptr;
}

// Fixed transforms (including circular convolution) never change shape.
// Prefer separate storage, but exhaust the compact option before tiling.
size_t gpu_fixed_grid(dw_gpu_plans **slot,int64_t m,int64_t n,int64_t p,
                      int64_t a,int64_t b,int64_t c,int weighted,size_t limit,int *shared)
{
    auto mode=policy();
    if(slot){
        auto old=*slot;
        if(old && old->workspace.same_input(m,n,p)){
            int device;
            CUDA(cudaGetDevice(&device));
            auto g=old->workspace.view();
            if(old->workspace.matches(device,a,b,c) &&
               bool(g->weight)==bool(weighted) &&
               WorkOptions::allowed(mode,bool(g->row_extra))){
                // An ordinary cached tile can be repacked for a different
                // PSF. Only a resident PSF trial guarantees measured bytes.
                const auto bytes=g->packed && !g->compressed.words?
                    WeightPlan{size_t(g->total)}.reserve():g->weight_bytes;
                if(Budget{limit}.fits(g->required,bytes)){
                    if(shared) *shared=(g->row_extra!=0) | (g->packed?packed_bit:0);
                    return GpuMemoryPlan::add(g->required,bytes);
                }
            }
        }
        gpu_release_plans(slot);
        limit=Budget::from_free(gpu_free_bytes()).capped(limit).limit;
    }
    for(int packed=0;packed<=int(weighted!=0);++packed){
        if(weighted && (packed ? weight_mode()==DENSE_WEIGHTS : weight_mode()==PACKED_WEIGHTS)) continue;
        size_t bytes=compact_required(m,n,p,a,b,c,weighted,limit,packed);
        if(bytes==SIZE_MAX || bytes>limit) continue;
        bool compact=false;
        const WorkOptions options{bytes,grid::from(a,b,c).bytes<float>()};
        bytes=options.select(mode,limit,compact);
        if(bytes==SIZE_MAX) continue;
        if(shared) *shared=int(compact) | (packed?packed_bit:0);
        return bytes;
    }
    return SIZE_MAX;
}

// Keep timing decisions across images in one invocation, but never hold a
// second tile workspace. The input shape matters for the VRAM estimate.
struct dw_fft_choices {
    // Keep both competing layouts resident as metadata, never as GPU buffers.
    struct entry { int device,bq; grid input,base,pick; size_t bytes; double ms;
                   work_policy mode; bool shared,packed; };
    entry entries[128];
    unsigned next;
    int64_t width,height,depth;
    int pad;
};
void gpu_fft_image(dw_fft_choices **cache,int64_t m,int64_t n,int64_t p,int pad)
{
    if(!*cache) *cache=new dw_fft_choices{};
    auto &s=**cache;
    if(s.width!=m || s.height!=n || s.depth!=p || s.pad!=pad){
        // Do not let a previous image bypass the on-disk key via the RAM cache.
        s=dw_fft_choices{};
        s.width=m; s.height=n; s.depth=p; s.pad=pad;
    }
}

// One small record per shape. A changed candidate list or timing policy
// must bump the schema version. No filenames, pixels or plan handles persist.
struct fft_disk {
    std::string key,path;
    fft_disk(const dw_fft_choices &s,int device,int bq,grid input,grid base,work_policy mode,bool packed)
    {
        namespace fs=std::filesystem;
        const char *override_dir=std::getenv("DW_CUDA_FFT_CACHE");
        if(override_dir && (!*override_dir || !std::strcmp(override_dir,"off"))) return;
        int version=0,driver=0;
        cudaDeviceProp prop{};
        if(cudaGetDeviceProperties(&prop,device)!=cudaSuccess ||
           cufftGetVersion(&version)!=CUFFT_SUCCESS ||
           cudaDriverGetVersion(&driver)!=cudaSuccess) return;
        char uuid[33]={};
        for(int i=0;i<16;i++)
            std::snprintf(uuid+2*i,3,"%02x",unsigned((unsigned char)prop.uuid.bytes[i]));
        if(!std::strcmp(uuid,"00000000000000000000000000000000")) return;
        std::ostringstream name;
        name.imbue(std::locale::classic());
        // Version 2 stores 2*grid_index + shared_bit and measures both SHB
        // convolutions. Never reuse the old out-of-place timing records.
        name<<(packed?"v3-packed-w":"v2-w")<<int(mode)<<"-"<<uuid<<"-fft"<<version<<"-drv"<<driver
            <<"-"<<s.width<<"x"<<s.height<<"x"<<s.depth<<"-p"<<s.pad<<"-b"<<bq
            <<"-"<<input.x<<"x"<<input.y<<"x"<<input.z
            <<"-"<<base.x<<"x"<<base.y<<"x"<<base.z;
        key=name.str();
        // A read-only or unavailable cache must not prevent reconstruction.
        try {
            fs::path dir;
            if(override_dir) dir=override_dir;
            else {
#ifdef _WIN32
                const char *root=std::getenv("LOCALAPPDATA");
                if(!root || !*root) return;
                dir=fs::path(root)/"Deconwolf"/"cuda-fft";
#else
                const char *root=std::getenv("XDG_CACHE_HOME");
                const char *home=std::getenv("HOME");
                if(root && *root=='/') dir=root;
                else if(home && *home) dir=fs::path(home)/".cache";
                else return;
                dir/="deconwolf/cuda-fft";
#endif
            }
            std::error_code ec;
            fs::create_directories(dir,ec);
            if(!ec) path=(dir/(key+".txt")).string();
        } catch(const fs::filesystem_error &) { path.clear(); }
    }
    bool read(size_t &index,double &ms,size_t limit) const
    {
        if(path.empty()) return false;
        FILE *f=std::fopen(path.c_str(),"rb");
        if(!f) return false;
        char buf[512];
        size_t n=std::fread(buf,1,sizeof buf,f);
        bool valid=n && n<sizeof buf && buf[n-1]=='\n' && !std::ferror(f);
        std::fclose(f);
        if(!valid) return false;
        std::istringstream row(std::string(buf,n));
        row.imbue(std::locale::classic());
        std::string saved,extra;
        size_t next=0;
        // Re-run the search if additional VRAM made a rejected grid viable.
        return (row>>saved>>index>>ms>>next) && saved==key &&
               ms>0 && ms<1e6 && limit<next && !(row>>extra);
    }
    void write(size_t index,double ms,size_t next,FILE *log) const
    {
        if(path.empty()) return;
        std::ostringstream row;
        row.imbue(std::locale::classic());
        row<<key<<" "<<index<<" "<<std::setprecision(17)<<ms<<" "<<next<<"\n";
        const std::string data=row.str();
#ifdef _WIN32
        auto pid=GetCurrentProcessId();
#else
        auto pid=getpid();
#endif
        // Publish complete records atomically; parallel processes may race
        // to tune the same image shape without reading a partial write.
        std::string tmp=path+"."+std::to_string(pid)+"."+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".tmp";
        FILE *f=std::fopen(tmp.c_str(),"wbx");
        if(!f){ fprintf(log,"CUDA FFT disk cache: write unavailable\n"); return; }
        bool ok=std::fwrite(data.data(),1,data.size(),f)==data.size();
        ok=std::fclose(f)==0 && ok;
#ifdef _WIN32
        ok=ok && MoveFileExA(tmp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING);
#else
        ok=ok && std::rename(tmp.c_str(),path.c_str())==0;
#endif
        if(!ok) std::remove(tmp.c_str());
        fprintf(log,"CUDA FFT disk cache: %s\n",ok?"saved":"write failed");
    }
};
void gpu_free_choices(dw_fft_choices **cache)
{
    delete *cache;
    *cache=nullptr;
}

// Stop at 12.5% extra length; the joint volume limit below is stricter.
static int smooth_length(int base,int largest,int alignment)
{
    for(int64_t n=base;n<=base+int64_t(base)/8 && n<=INT_MAX;n++){
        if(n%alignment) continue;
        int64_t rest=n;
        const int primes[]={2,3,5,7,11,13};
        for(int p:primes)
            if(p<=largest) while(rest%p==0) rest/=p;
        if(rest==1) return int(n);
    }
    return base;
}

// Trial plans and buffers are temporary. A failed trial is not a reason
// to abort a job for which the original layout already passed preflight.
static double time_pair(grid d,bool shared)
{
    GpuVolume<float> real_storage;
    GpuVolume<cufftComplex> frequency_storage;
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess) return 0;
    GpuWorkspace trial(device,d);
    float *real=nullptr;
    cufftComplex *freq=nullptr;
    double ms=0;
    if(trial.prepare(nullptr) &&
       bind_volume(real_storage,real,d)==cudaSuccess &&
       bind_volume(frequency_storage,freq,FftLayout{d,d}.spectrum())==cudaSuccess &&
       cudaMemset(real,0,real_storage.bytes())==cudaSuccess){
        // Mirror the SHB update: the estimate stays packed and read-only.
        // Only the inverse results and the adjoint input can alias spectrum.
        float *work=GpuWorkspace::work_pointer(shared,freq,real);
        const auto f=trial.forward(),r=trial.inverse();
        auto step=[&](){
            return cufftExecR2C(f,real,freq)==CUFFT_SUCCESS &&
                   cufftExecC2R(r,freq,work)==CUFFT_SUCCESS &&
                   cufftExecR2C(f,work,freq)==CUFFT_SUCCESS &&
                   cufftExecC2R(r,freq,work)==CUFFT_SUCCESS;
        };
        // Warm up JIT kernels and exclude plan construction from steady state.
        if(step() && cudaDeviceSynchronize()==cudaSuccess){
            using clock=std::chrono::steady_clock;
            auto start=clock::now();
            if(step() && step() && step() && cudaDeviceSynchronize()==cudaSuccess)
                ms=std::chrono::duration<double,std::milli>(clock::now()-start).count()/6;
        }
    }
    return ms;
}

static double pair_ms(grid d,bool shared)
{
    // Clear recoverable errors only after the trial owners have unwound.
    double ms=time_pair(d,shared);
    if(!ms) (void)cudaGetLastError();
    return ms;
}

static size_t choose_storage(dw_fft_choices **cache,dw_gpu_plans **slot,
                     int64_t m,int64_t n,int64_t p,int64_t *a,int64_t *b,int64_t *c,
                     int bq,size_t cap,double *timing,FILE *log,int *shared,bool packed)
{
    if(timing) *timing=0;
    auto input=grid::from(m,n,p),base=grid::from(*a,*b,*c);
    if(!FftLayout{input,base}.valid()) return SIZE_MAX;
    int device;
    CUDA(cudaGetDevice(&device));
    if(!*cache) *cache=new dw_fft_choices{};
    auto mode=policy();
    auto use=[&](grid d,const char *reason,size_t bytes,bool compact){
        if(shared) *shared=int(compact) | (packed?packed_bit:0);
        *a=d.x; *b=d.y; *c=d.z;
        fprintf(log,"CUDA FFT %s: %dx%dx%d -> %dx%dx%d (%zu MiB estimated peak) work=%s\n",
                reason,base.x,base.y,base.z,d.x,d.y,d.z,(bytes+1048575)>>20,work_name(compact));
    };
    auto budget=[cap](){return Budget::from_free(gpu_free_bytes()).capped(cap);};
    for(auto &e:(*cache)->entries){
        if(e.packed!=packed || e.device!=device || e.bq!=bq || e.mode!=mode || !(e.input==input) || !(e.base==base)) continue;
        if(timing && Budget{cap}.fits(e.bytes)){
            *timing=e.ms;
            use(e.pick,"preflight hit",e.bytes,e.shared);
            return e.bytes;
        }
        auto old=*slot;
        if(!timing && old && Budget{cap}.fits(e.bytes) &&
           old->workspace.matches(device,e.pick.x,e.pick.y,e.pick.z) &&
           old->workspace.reusable(input,e.shared,packed,true)){
            use(e.pick,"cache hit",e.bytes,e.shared);
            return e.bytes;
        }
        gpu_release_plans(slot);
        if(!timing && budget().fits(e.bytes)){ use(e.pick,"cache hit",e.bytes,e.shared); return e.bytes; }
        e={}; // Re-tune when the cached choice no longer fits.
    }
    gpu_release_plans(slot);
    const size_t limit=budget().limit;
    auto smooth=[&](int factor,int align){
        return grid{smooth_length(base.x,factor,align),smooth_length(base.y,factor,align),
                    bq==1 ? base.z : smooth_length(base.z,7,1)};
    };
    // Preserve BQ1 depth: extending partial axial support changes boundaries.
    // Include 11/13-friendly sizes and XY-only padding for tight budgets.
    grid xy=smooth(11,4);
    xy.z=base.z;
    grid nearby=xy;
    if(bq==2) nearby.z=smooth_length(base.z,13,1);
    grid candidates[]={base,xy,nearby,smooth(11,4),smooth(7,1),smooth(7,4),smooth(5,4),smooth(3,4)};
    grid pick=base;
    size_t peak=0;
    double best=0;
    size_t original=SIZE_MAX;
    fft_disk disk(**cache,device,bq,input,base,mode,packed);
    bool original_shared=false;
    auto allowed=[&](bool compact){
        return WorkOptions::allowed(mode,compact);
    };
    size_t winner=0,next_limit=SIZE_MAX;
    double saved_ms=0;
    if(disk.read(winner,saved_ms,limit) && winner/2<sizeof(candidates)/sizeof(*candidates)
       && allowed(winner%2)){
        // Use a locally generated grid, never dimensions or byte counts from
        // disk. Query the current library for workspace before trusting a hit.
        grid d=candidates[winner/2];
        bool compact=winner%2;
        if(d.volume()<=base.volume()*120/100){
            size_t need=compact_required(m,n,p,d.x,d.y,d.z,1,limit,packed);
            need=WorkOptions{need,d.bytes<float>()}.bytes(compact);
            if(need!=SIZE_MAX && need<=limit){
                if(timing) *timing=saved_ms;
                (*cache)->entries[(*cache)->next++%128]={device,bq,input,base,d,need,saved_ms,mode,compact,packed};
                use(d,"disk hit",need,compact);
                return need;
            }
            fprintf(log,"CUDA FFT disk cache: over budget, retuning\n");
        }
    }
    for(size_t i=0;i<sizeof(candidates)/sizeof(*candidates);i++){
        grid d=candidates[i];
        bool duplicate=false;
        for(size_t j=0;j<i;j++) if(d==candidates[j]) duplicate=true;
        if(duplicate || d.volume()>base.volume()*120/100) continue;
        // Both modes use identical plans and scratch. Count only the extra
        // packed real volume for separate storage, including on cache hits.
        size_t minimum=compact_required(m,n,p,d.x,d.y,d.z,1,limit,packed);
        for(int k=0;k<2;k++){
            bool compact=k!=0;
            if(!allowed(compact)) continue;
            size_t bytes=WorkOptions{minimum,d.bytes<float>()}.bytes(compact);
            if(bytes==SIZE_MAX || bytes>limit){
                if(bytes<next_limit) next_limit=bytes;
                fprintf(log,"CUDA FFT rejected: %dx%dx%d (budget or plan) work=%s\n",
                        d.x,d.y,d.z,work_name(compact));
                continue;
            }
            if(i==0 && original==SIZE_MAX){ original=bytes; original_shared=compact; }
            double ms=pair_ms(d,compact);
            fprintf(log,"CUDA FFT trial: %dx%dx%d %.4f ms/pair work=%s\n",
                    d.x,d.y,d.z,ms,work_name(compact));
            if(ms>0 && (!best || ms<best)){
                best=ms; pick=d; peak=bytes; winner=2*i+k;
            }
        }
    }
    if(!best){
        // Never use a failed timing or a stale disk record as a winner.
        if(shared) *shared=int(original_shared) | (packed?packed_bit:0);
        fprintf(log,"CUDA FFT: %s\n",original==SIZE_MAX?"no grid in budget":"retaining original grid");
        return original;
    }
    disk.write(winner,best,next_limit,log);
    if(timing) *timing=best;
    bool compact=winner%2;
    (*cache)->entries[(*cache)->next++%128]={device,bq,input,base,pick,peak,best,mode,compact,packed};
    use(pick,"selected",peak,compact);
    return peak;
}

size_t gpu_choose_grid(dw_fft_choices **cache,dw_gpu_plans **slot,
                     int64_t m,int64_t n,int64_t p,int64_t *a,int64_t *b,int64_t *c,
                     int bq,size_t cap,double *timing,FILE *log,int *shared)
{
    // This is a live, single-image plan, not a shape-only FFT cache hit.
    if(!timing && slot && gpu_has_spectrum(*slot)){
        auto &ws=(*slot)->workspace;
        auto g=ws.view();
        int device;
        CUDA(cudaGetDevice(&device));
        const auto resident=GpuMemoryPlan::add(g->required,g->weight_bytes);
        if(ws.device()==device && ws.same_input(m,n,p) && resident!=SIZE_MAX && resident<=cap){
            *a=g->a; *b=g->b; *c=g->c;
            if(shared) *shared=packed_bit|shared_bit;
            fprintf(log,"CUDA FFT resident spectrum: %dx%dx%d\n",g->a,g->b,g->c);
            return resident;
        }
        gpu_release_plans(slot);
    }
    auto mode=weight_mode();
    // A preflight winner must survive execution and repeated tiles. Do not
    // release a resident packed tile to retry an already rejected dense grid.
    bool first=mode==PACKED_WEIGHTS;
    if(mode==AUTO_WEIGHTS && !timing && *cache){
        for(auto &e:(*cache)->entries)
            if(e.packed && e.bq==bq && e.bytes<=cap && e.mode==policy() &&
               e.input==grid{int(m),int(n),int(p)} && e.base==grid{int(*a),int(*b),int(*c)})
                first=true;
    }
    size_t bytes=choose_storage(cache,slot,m,n,p,a,b,c,bq,cap,timing,log,shared,first);
    if(bytes==SIZE_MAX && mode==AUTO_WEIGHTS){
        first=!first;
        bytes=choose_storage(cache,slot,m,n,p,a,b,c,bq,cap,timing,log,shared,first);
    }
    if(first && bytes!=SIZE_MAX) fprintf(log,"CUDA FFT: lossless weight budget %zu bytes\n",
        WeightPlan{grid::from(*a,*b,*c).volume()}.reserve());
    return bytes;
}

static bool prepare_weights(GpuTile &tile,size_t limit=SIZE_MAX);

// A normalized PSF has a positive peak. For positive floats the unsigned
// bit pattern preserves ordering. Complementing the index selects the first
// equal maximum, just like fim_argmax on the zero-padded, X-fastest volume.
using peak_t = unsigned long long;
__global__ void psf_peak(const float *src,int count,peak_t *peak)
{
    __shared__ peak_t best[threads];
    int i=blockIdx.x*blockDim.x+threadIdx.x, t=threadIdx.x;
    float v=i<count ? src[i] : 0.f;
    best[t]=v>0.f ? (peak_t(__float_as_uint(v))<<32) | ~unsigned(i) : 0;
    __syncthreads();
    for(int step=threads/2;step;step/=2){
        if(t<step && best[t+step]>best[t]) best[t]=best[t+step];
        __syncthreads();
    }
    if(!t) atomicMax(peak,best[0]);
}

// Scatter each compact sample exactly once into a cleared work volume.
// Wrapping against the FFT grid (not the PSF size) fuses insertion and
// the negative circular shift, even for off-centre or asymmetric PSFs.
__global__ void center_psf(const float *src,int nx,int ny,int count,
                           const peak_t *peak,float *dst,int a,int b,int c)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int mid=*peak ? int(~unsigned(*peak)) : 0;
    int x=i%nx-mid%nx, y=(i/nx)%ny-(mid/nx)%ny, z=i/(nx*ny)-mid/(nx*ny);
    if(x<0) x+=a;
    if(y<0) y+=b;
    if(z<0) z+=c;
    dst[x+a*(y+b*z)]=src[i];
}

static void transform_psf(dw_gpu &g,dw_psf_key key,cufftComplex *out)
{
    // The PSF output is large enough for the compact source. Center it in
    // packed work before the FFT overwrites out. Staging in spectrum would
    // lose the source when work and spectrum share an allocation.
    static_assert(sizeof(peak_t)==sizeof(double),"peak scratch size");
    auto src=reinterpret_cast<float *>(out);
    auto peak=reinterpret_cast<peak_t *>(g.error);
    int count=int(key.m*key.n*key.p);
    CUDA(cudaMemcpy(src,key.data,sizeof(float)*count,cudaMemcpyHostToDevice));
    CUDA(cudaMemset(peak,0,sizeof(peak_t)));
    psf_peak<<<blocks(count),threads>>>(src,count,peak);
    CUDA(cudaGetLastError());
    CUDA(cudaMemset(g.work,0,sizeof(float)*g.total));
    center_psf<<<blocks(count),threads>>>(src,int(key.m),int(key.n),count,
                                          peak,g.work,g.a,g.b,g.c);
    CUDA(cudaGetLastError());
    FFT(cufftExecR2C(g.forward,g.work,out));
    // Include completed FFT work in the per-miss setup measurement.
    CUDA(cudaStreamSynchronize(0));
}

// Set both estimates in one pass, including the padded region. The first
// extrapolation must see zero momentum even when a tile reuses old buffers.
__global__ void initialize_flat(float *x,float *prev,int count,float value)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) x[i]=prev[i]=value;
}

dw_gpu *gpu_start(int64_t m,int64_t n,int64_t p,int64_t a,int64_t b,int64_t c,
                  const float *image,const float *x,float flat_value,int weighted,const void *psf,
                  dw_psf_key key,int psf_hit,dw_gpu_plans **slot,FILE *log,dw_profile *profile,int layout)
{
    bool shared=layout&shared_bit, packed=weighted && (layout&packed_bit);
    if(key.m<1 || key.n<1 || key.p<1 || key.m>a || key.n>b || key.p>c){
        fprintf(stderr,"CUDA: PSF does not fit the FFT grid\n");
        exit(EXIT_FAILURE);
    }
    const auto padded=VolumeShape::from(a,b,c),input=VolumeShape::from(m,n,p);
    const FftLayout fft{input,padded};
    if(!fft.valid()){
        fprintf(stderr,"CUDA: unsupported padded volume; use smaller tiles\n");
        exit(EXIT_FAILURE);
    }
    int device;
    cudaDeviceProp prop;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaGetDeviceProperties(&prop,device));
    fprintf(stderr,"SHB CUDA/cuFFT: %s\n",prop.name);
    // Deconwolf stores X contiguously. cuFFT reduces the last dimension.
    // Retain one pair: the VRAM planner budgets one shared work area.
    auto plans=*slot;
    bool reuse=plans && plans->workspace.matches(device,a,b,c);
    if(!reuse){
        gpu_release_plans(slot);
        plans=new dw_gpu_plans(device,padded);
        if(!plans->workspace.prepare(log)){
            fprintf(stderr,"CUDA: cannot create shared cuFFT plans for %dx%dx%d\n",
                    int(a),int(b),int(c));
            delete plans;
            exit(EXIT_FAILURE);
        }
        *slot=plans;
    }
    gpu_profile_mark(profile,"plans_release_create");
    // A single workspace is borrowed by serial tiles. A padded shape match
    // alone is insufficient: the support mask uses the unpadded dimensions.
    auto &ws=plans->workspace;
    bool buffers=ws.reusable(input,shared,packed,weighted) && !std::getenv("DW_DISABLE_TILE_CACHE");
    // Both a hit and a cuFFT miss have no host spectrum. Only an actual
    // hit permits reuse of the boundary weights for this tile.
    bool weights=weighted && buffers && psf_hit && !std::getenv("DW_DISABLE_WEIGHT_CACHE");
    if(gpu_has_spectrum(plans) && !weights){
        fprintf(stderr,"CUDA: prepared spectrum does not match the execution PSF or layout\n");
        exit(EXIT_FAILURE);
    }
    if(!buffers) ws.allocate_tile(input,shared,packed,weighted);
    auto g=&ws.tile()->view;
    if(log) fprintf(log,"cuFFT plans: %s %dx%dx%d; boundary weights: %s\n",
                    reuse ? "reused" : "created",g->a,g->b,g->c,weighted ? "CUDA" : "off");
    if(log) fprintf(log,"CUDA work buffer: %s; saved %zu bytes\n",
                    work_name(shared),shared?sizeof(float)*size_t(g->total):size_t(0));
    if(log) fprintf(log,"Tile buffers: %s; weight cache: %s\n",
                    buffers ? "reused" : "allocated",!weighted ? "off" : weights ? "hit" : "miss");
    gpu_profile_mark(profile,"buffers");
    // gpu_step swaps the pointers. Reset both regardless of iteration parity.
    auto &tile=*ws.tile();
    CUDA(tile.image.upload(VolumeView<const float>::contiguous(image,input,input.volume())));
    if(profile) CUDA(cudaStreamSynchronize(0));
    gpu_profile_mark(profile,"upload");
    if(x){
        // Identity, low-pass and the explicit host control supply an array.
        // Odd iteration counts can leave estimate_b in the current role.
        auto &current=g->x==tile.estimate_a.data()?tile.estimate_a:tile.estimate_b;
        CUDA(current.upload(VolumeView<const float>::contiguous(x,padded,g->total)));
        CUDA(cudaMemcpy(g->prev,g->x,current.bytes(),cudaMemcpyDeviceToDevice));
    } else {
        initialize_flat<<<blocks(g->total),threads>>>(g->x,g->prev,g->total,flat_value);
        CUDA(cudaGetLastError());
    }
    if(log) fprintf(log,"SHB initialization: %s\n",x ? "host upload" : "CUDA flat");
    if(profile) CUDA(cudaStreamSynchronize(0));
    gpu_profile_mark(profile,"initialize");
    // The spectrum is read-only in multiply(). It shares the plans' lifetime.
    if(!psf_hit){
        size_t count=size_t(key.m)*key.n*key.p;
        delete[] plans->key.data;
        float *copy=new float[count];
        std::memcpy(copy,key.data,count*sizeof(float));
        plans->key={copy,key.m,key.n,key.p};
        auto start=std::chrono::steady_clock::now();
        if(!plans->psf) CUDA(plans->psf.allocate(fft.spectrum()));
        if(psf)
            CUDA(plans->psf.upload(VolumeView<const cufftComplex>::contiguous(
                static_cast<const cufftComplex *>(psf),fft.spectrum(),g->freq)));
        else
            transform_psf(*g,key,plans->psf.data());
        if(log) fprintf(log,"PSF transform: %s\n",psf ? "FFTW" : "cuFFT");
        if(log) fprintf(log,"PSF device setup: %.6f s\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    } else if(!plans->psf && !gpu_has_spectrum(plans)){
        fprintf(stderr,"CUDA: PSF cache invalidated before use\n");
        exit(EXIT_FAILURE);
    }
    g->psf=plans->psf.data();
    if(log && g->compressed.words)
        fprintf(log,"CUDA PSF spectrum: packed %zu bytes (dense %zu bytes)\n",
                ws.tile()->compressed.bytes(),fft.spectrum_bytes());
    if(profile) CUDA(cudaStreamSynchronize(0));
    gpu_profile_mark(profile,"psf");
    if(weighted && !weights) prepare_weights(*ws.tile());
    if(log && weighted) fprintf(log,"CUDA weights: %s %zu bytes\n",
        g->host_weights?"streamed":packed?"packed":"dense",g->weight_bytes);
    if(log && weighted){
        const auto plan=WeightPlan{fft.real.volume()};
        const auto &t=*ws.tile();
        // Compare against actual owners, excluding the host FP32 copy.
        fprintf(log,"CUDA weight accounting: dense %zu reserve %zu metadata %zu device %zu\n",
                plan.dense(),plan.reserve(),t.minimum.bytes()+t.offset.bytes(),
                t.minimum.bytes()+t.offset.bytes()+t.weights.bytes());
    }
    if(profile){
        CUDA(cudaStreamSynchronize(0));
        gpu_profile_mark(profile,"weights");
        // Snapshot after setup, not a peak or an exclusive process reading.
        size_t avail,total;
        CUDA(cudaMemGetInfo(&avail,&total));
        size_t bytes=g->required+g->weight_bytes-ws.scratch_bytes();
        fprintf(log,"PROFILE memory buffers_bytes %zu free_bytes %zu total_bytes %zu\n",
                bytes,avail,total);
        profile->start=std::chrono::steady_clock::now();
    }
    return g;
}

__global__ void extrapolate(dw_gpu g,double alpha,float bg)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<g.total)
        g.prev[i]=fmaxf(bg,float(g.x[i]+alpha*(g.x[i]-g.prev[i])));
}

// Probe without CUDA()/FFT(): unavailable drivers, unsupported kernel images
// and missing cuFFT must not terminate automatic selection.
int gpu_probe(void)
{
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess || count<1) return 0;
#ifdef _WIN32
    // The native build delay-loads cuFFT. Keep the module resident for the
    // process lifetime, just like the import library would on first use.
    static HMODULE lib=LoadLibraryExA("cufft64_" DW_STR(CUFFT_VER_MAJOR) ".dll",
                                      nullptr,LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if(!lib) return 0;
#endif
    int original=0;
    cudaGetDevice(&original);
    for(int i=0;i<count;i++){
        cudaGetLastError();
        cudaFuncAttributes attrs;
        if(cudaSetDevice(i)!=cudaSuccess ||
           cudaFuncGetAttributes(&attrs,extrapolate)!=cudaSuccess) continue;
        CufftPlan plan;
        if(plan.make3d(8,8,8,CUFFT_R2C,nullptr)!=CUFFT_SUCCESS) continue;
        if(plan.reset()==CUFFT_SUCCESS) return 1;
    }
    cudaSetDevice(original);
    cudaGetLastError();
    return 0;
}

__global__ void multiply(dw_gpu g,bool adjoint)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.freq) return;
    cufftComplex h=g.compressed.words?psf_cache::load(g.compressed,i):g.psf[i],z=g.spectrum[i];
    // The adjoint correlates with the PSF: conjugate a local copy so later
    // forward convolutions and neighboring tiles see the original spectrum.
    if(adjoint) h.y=-h.y;
    g.spectrum[i]=make_float2(z.x*h.x-z.y*h.y,z.x*h.y+z.y*h.x);
}

static void convolve(dw_gpu &g,float *input,bool adjoint,dw_profile *profile=nullptr)
{
    FFT(cufftExecR2C(g.forward,input,g.spectrum));
    edge(profile,adjoint?6:2);
    multiply<<<blocks(g.freq),threads>>>(g,adjoint);
    CUDA(cudaGetLastError());
    edge(profile,adjoint?7:3);
    FFT(cufftExecC2R(g.inverse,g.spectrum,g.work));
}

// cuFFT physical stride for in-place real rows is 2*(floor(X/2)+1).
// Mask, ratio, weights and update still use the logical volume for scaling.
__device__ __forceinline__ size_t work_index(const dw_gpu &g,int i)
{
    return g.row_extra ? size_t(i)+size_t(i/g.a)*g.row_extra : size_t(i);
}

__global__ void make_mask(dw_gpu g)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.total) return;
    g.work[work_index(g,i)]=(i%g.a<g.m && (i/g.a)%g.b<g.n && i/(g.a*g.b)<g.p) ? 1.f : 0.f;
}

__global__ void invert_weights(dw_gpu g)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.total) return;
    // cuFFT's inverse is unnormalized. Apply the CPU Bertero cutoff after scaling.
    float v=g.work[work_index(g,i)]/g.total;
    float w=v>0.01f ? 1.f/v : 0.f;
    if(g.packed) g.work[work_index(g,i)]=w;
    else g.weight[i]=w;
}

// Warp-local blocks. Float bit patterns are nonnegative. Store the
// minimum bit pattern, then pack unsigned integer differences losslessly.
__global__ void measure_weights(dw_gpu g)
{
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if(id>(g.total-1)/group_size) return;
    unsigned lo=~0u,hi=0;
    for(int j=lane;j<group_size;j+=32){
        int i=id*group_size+j;
        if(i<g.total){
            unsigned v=__float_as_uint(g.work[work_index(g,i)]);
            lo=min(lo,v); hi=max(hi,v);
        }
    }
#if __CUDA_ARCH__ >= 800
    lo=__reduce_min_sync(0xffffffff,lo);
    hi=__reduce_max_sync(0xffffffff,hi);
#else
    // Turing lacks native warp reductions. All lanes participate, even
    // for the final partial group, using neutral min/max values.
    for(int d=16;d;d/=2){
        lo=min(lo,__shfl_down_sync(0xffffffff,lo,d));
        hi=max(hi,__shfl_down_sync(0xffffffff,hi,d));
    }
#endif
    if(!lane){g.minimum[id]=lo; g.offset[id]=(32-__clz(hi-lo))*4;}
}
__global__ void pack_weights(dw_gpu g)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.total) return;
    unsigned b=i/group_size,start=g.offset[b],w=(g.offset[b+1]-start)/4;
    if(!w) return;
    unsigned v=__float_as_uint(g.work[work_index(g,i)])-g.minimum[b];
    if(!v) return;
    unsigned bit=(i%group_size)*w,shift=bit%32;
    auto p=reinterpret_cast<unsigned*>(g.weight)+start+bit/32;
    atomicOr(p,v<<shift);
    if(shift+w>32) atomicOr(p+1,v>>(32-shift));
}
__device__ __forceinline__ float read_weight(const dw_gpu &g,int i)
{
    unsigned b=i/group_size,start=g.offset[b],w=(g.offset[b+1]-start)/4;
    unsigned v=g.minimum[b];
    if(w){
        unsigned bit=(i%group_size)*w;
        auto p=reinterpret_cast<unsigned*>(g.weight)+start+bit/32;
        v+=__funnelshift_r(p[0],p[1],bit%32)&(0xffffffffu>>(32-w));
    }
    return __uint_as_float(v);
}

// A PSF change can invalidate just the weights while keeping the tile.
static void release_weights(GpuTile &tile)
{
    auto &g=tile.view;
    CUDA(tile.minimum.reset()); g.minimum=nullptr;
    CUDA(tile.offset.reset()); g.offset=nullptr;
    CUDA(tile.weights.reset()); g.weight=nullptr;
    tile.host_weights.reset(); g.host_weights=nullptr;
    g.weight_bytes=0;
}

static bool prepare_weights(GpuTile &tile,size_t limit)
{
    auto &g=tile.view;
    int grid=blocks(g.total);
    make_mask<<<grid,threads>>>(g);
    CUDA(cudaGetLastError());
    convolve(g,g.work,true);
    invert_weights<<<grid,threads>>>(g);
    CUDA(cudaGetLastError());
    if(!g.packed) return true;
    // A changed PSF invalidates the old stream, even on an identical grid.
    release_weights(tile);
    const WeightPlan weights{size_t(g.total)};
    const int n=int(weights.groups());
    // A trial must reject the grid rather than silently streaming weights:
    // this is the actual remaining capacity after packing the spectrum.
    if(limit!=SIZE_MAX){
        if(weights.minimum()>limit ||
           bind_buffer(tile.minimum,g.minimum,n)!=cudaSuccess ||
           bind_buffer(tile.offset,g.offset,n+1)!=cudaSuccess) return false;
    } else {
        CUDA(bind_buffer(tile.minimum,g.minimum,n));
        CUDA(bind_buffer(tile.offset,g.offset,n+1));
    }
    measure_weights<<<blocks(n*32),threads>>>(g);
    CUDA(cudaGetLastError());
    std::vector<unsigned> offsets(n+1);
    CUDA(cudaMemcpy(offsets.data(),g.offset,4ull*n,cudaMemcpyDeviceToHost));
    unsigned words=0;
    for(int j=0;j<n;++j){
        unsigned length=offsets[j];
        offsets[j]=words;
        words+=length;
    }
    offsets[n]=words;
    const auto choice=weights.choose(words,limit);
    g.weight_bytes=choice.bytes;
    if(choice.mode==WeightPlan::Mode::rejected) return false;
    if(choice.mode==WeightPlan::Mode::streamed){
        // Irregular PSFs can defeat compression. Keep the exact floats in
        // host RAM and upload bounded chunks, never consume the 7% reserve.
        release_weights(tile);
        tile.host_weights.reset(new float[g.total]);
        g.host_weights=tile.host_weights.get();
        size_t pitch=sizeof(float)*size_t(g.a);
        CUDA(cudaMemcpy2D(g.host_weights,pitch,g.work,pitch+sizeof(float)*g.row_extra,
                          pitch,size_t(g.b)*g.c,cudaMemcpyDeviceToHost));
        g.weight_bytes=choice.bytes;
        CUDA(bind_buffer(tile.weights,g.weight,g.weight_bytes/sizeof(float)));
        return true;
    }
    CUDA(cudaMemcpy(g.offset,offsets.data(),4ull*(n+1),cudaMemcpyHostToDevice));
    auto status=bind_buffer(tile.weights,g.weight,size_t(words)+1);
    if(limit==SIZE_MAX) CUDA(status);
    else if(status!=cudaSuccess) return false;
    CUDA(cudaMemset(g.weight,0,4ull*(size_t(words)+1)));
    pack_weights<<<grid,threads>>>(g);
    CUDA(cudaGetLastError());
    return true;
}

// Probe the same out-of-place PSF transform and in-place mask transform
// used for reconstruction. The disposable prev estimate holds the padded
// spatial PSF; spectrum holds its dense FFT until packing is complete.
// A failed candidate owns everything through slot, never a second tile.
static size_t spectrum_trial(dw_gpu_plans **slot,grid input,grid d,dw_psf_key key,
                             size_t cap,bool keep,FILE *log)
{
    gpu_release_plans(slot);
    const FftLayout fft{input,d};
    if(!fft.valid() || d.x<key.m || d.y<key.n || d.z<key.p)
        return SIZE_MAX;
    size_t freq=fft.spectrum().volume();
    GpuMemoryPlan memory{fft,true};
    // Both streams need metadata and a guard even for a constant volume.
    const size_t min_psf=psf_cache::table_bytes(unsigned(freq))+sizeof(unsigned);
    const size_t min_weights=memory.weights().minimum();
    cap=Budget::from_free(gpu_free_bytes()).capped(cap).limit;
    if(!memory.pack_limit(cap,min_psf,min_weights)) return SIZE_MAX;
    int device;
    CUDA(cudaGetDevice(&device));
    auto plans=*slot=new dw_gpu_plans(device,d);
    auto &ws=plans->workspace;
    auto reject=[&](){
        (void)cudaGetLastError();
        gpu_release_plans(slot);
        return SIZE_MAX;
    };
    // Reject over-budget grids before the workspace allocates scratch.
    memory.scratch=estimate_scratch(d);
    if(!memory.pack_limit(cap,min_psf,min_weights)) return reject();
    if(!ws.prepare(keep?log:nullptr)) return reject();
    memory.scratch=ws.scratch_bytes();
    const size_t limit=memory.pack_limit(cap,min_psf,min_weights);
    if(!limit) return reject();
    auto &tile=ws.begin_tile(input,true,true);
    auto g=&tile.view;
    if(bind_volume(tile.estimate_b,g->prev,d)!=cudaSuccess ||
       ws.allocate_transform()!=cudaSuccess) return reject();
    // PSF padding needs separate real storage only until the transform ends.
    auto work=std::exchange(g->work,g->prev);
    transform_psf(*g,key,g->spectrum);
    g->work=work;
    // Limit the actual encoded bytes, not a presumed compression ratio.
    // Never keep an expanded spectrum in preference to the dense path.
    cudaError_t status=tile.compressed.pack(g->spectrum,unsigned(freq),limit);
    if(status!=cudaSuccess){
        fprintf(log,"CUDA spectrum rejected: %dx%dx%d (%s)\n",
                d.x,d.y,d.z,cudaGetErrorString(status));
        return reject();
    }
    g->compressed=tile.compressed.view();
    const size_t spectrum_bytes=tile.compressed.bytes();
    g->required=memory.compressed(spectrum_bytes);
    if(g->required==SIZE_MAX || g->required>cap) return reject();
    bool fit=prepare_weights(tile,cap-g->required);
    const size_t amount=memory.compressed(spectrum_bytes,g->weight_bytes);
    fit=fit && Budget{cap}.fits(amount);
    fprintf(log,"CUDA spectrum %s: %dx%dx%d PSF %zu weights %zu total %zu budget %zu %s\n",
            keep?"selection":"trial",d.x,d.y,d.z,spectrum_bytes,g->weight_bytes,
            amount,cap,fit?"fit":"rejected");
    if(!fit) return reject();
    if(keep) fprintf(log,"CUDA PSF accounting: dense %zu packed %zu saved %zu base %zu scratch %zu\n",
                     memory.dense_psf(),spectrum_bytes,memory.dense_psf()-spectrum_bytes,
                     memory.without_psf(),memory.scratch);
    if(!keep){
        gpu_release_plans(slot);
        return amount;
    }
    // Reserve the rest now so a failed allocation still permits tiling.
    if(bind_volume(tile.estimate_a,g->x,d)!=cudaSuccess ||
       bind_volume(tile.image,g->image,input)!=cudaSuccess) return reject();
    size_t n=size_t(key.m)*key.n*key.p;
    auto copy=new float[n];
    std::memcpy(copy,key.data,n*sizeof(float));
    plans->key={copy,key.m,key.n,key.p};
    return amount;
}

size_t gpu_try_spectrum(dw_gpu_plans **slot,int64_t m,int64_t n,int64_t p,
                        int64_t a,int64_t b,int64_t c,int bq,int tune,dw_psf_key key,
                        size_t cap,double *timing,FILE *log)
{
    auto input=grid::from(m,n,p),base=grid::from(a,b,c);
    if(policy()==SEPARATE_WORK || weight_mode()==DENSE_WEIGHTS ||
       !key.data || key.m<1 || key.n<1 || key.p<1 ||
       !FftLayout{input,base}.valid()) return SIZE_MAX;
    *timing=0;
    if(!tune) return spectrum_trial(slot,input,base,key,cap,true,log);
    // Measure each PSF rather than trusting shape-only disk records. FFT
    // depth changes low bits substantially. BQ1 must keep its axial period.
    std::vector<grid> candidates;
    auto add=[&](grid d){
        if(!d.fits_int() || d.volume()>base.volume()*120/100) return;
        for(auto other:candidates) if(d==other) return;
        candidates.push_back(d);
    };
    add(base);
    for(int prime:{11,7,5,3}){
        int x=smooth_length(base.x,prime,4),y=smooth_length(base.y,prime,4);
        add({x,y,base.z});
        if(bq==2){
            int z=smooth_length(base.z,7,1);
            add({x,y,smooth_length(base.z,13,1)});
            add({x,y,z});
            add({base.x,base.y,z});
        }
    }
    grid best{};
    size_t smallest=SIZE_MAX;
    double fastest=0;
    struct result {grid d;size_t bytes;double ms;};
    std::vector<result> fits;
    for(grid d:candidates){
        size_t bytes=spectrum_trial(slot,input,d,key,cap,false,log);
        if(bytes==SIZE_MAX) continue;
        double ms=pair_ms(d,true);
        if(ms<=0) continue;
        if(!fastest || ms<fastest) fastest=ms;
        fits.push_back({d,bytes,ms});
        fprintf(log,"CUDA spectrum timing: %dx%dx%d %.4f ms/pair\n",d.x,d.y,d.z,ms);
    }
    // Within timing noise prefer more headroom. Do not retain the old
    // candidate while measuring the next: both cannot fit simultaneously.
    for(auto r:fits) if(r.ms<=fastest*1.02 && r.bytes<smallest){
        smallest=r.bytes; best=r.d; *timing=r.ms;
    }
    if(smallest==SIZE_MAX) return SIZE_MAX;
    return spectrum_trial(slot,input,best,key,cap,true,log);
}

// The padded exterior has no observations. Write zero there on every pass
// so reused scratch memory cannot inject a signal from a previous tile.
__global__ void ratio(dw_gpu g,bool idiv)
{
    __shared__ double sum[threads];
    int t=threadIdx.x,i=blockIdx.x*blockDim.x+t;
    double e=0;
    if(i<g.total){
        int x=i%g.a,y=(i/g.a)%g.b,z=i/(g.a*g.b);
        float r=0;
        if(x<g.m && y<g.n && z<g.p){
            float obs=g.image[x+g.m*(y+g.n*z)], est=g.work[work_index(g,i)]/g.total;
            double d=double(obs)-est;
            if(!idiv) e=d*d;
            else if(obs>0 && est>0) e=double(obs)*logf(float(double(obs)/est))-d;
            r=obs/(fabsf(est)<1e-6f ? copysignf(1e-6f,est) : est);
        }
        g.work[work_index(g,i)]=r;
    }
    sum[t]=e;
    __syncthreads();
    for(int k=threads/2;k;k/=2){
        if(t<k) sum[t]+=sum[t+k];
        __syncthreads();
    }
    if(!t) atomicAdd(g.error,sum[0]);
}

template<bool packed> __global__ void update(dw_gpu g,float bg,bool positive,int start,int count)
{
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count) return;
    int i=start+j;
    float w=packed ? read_weight(g,i) : (g.weight ? g.weight[j] : 1.f);
    float v=(g.work[work_index(g,i)]/g.total)*(g.prev[i]*w);
    g.prev[i]=positive && v<bg ? bg : v;
}

double gpu_step(dw_gpu *g,double alpha,float bg,int positive,int idiv,dw_profile *profile)
{
    int grid=blocks(g->total);
    edge(profile,0);
    extrapolate<<<grid,threads>>>(*g,alpha,bg);
    CUDA(cudaGetLastError());
    edge(profile,1);
    convolve(*g,g->prev,false,profile);
    edge(profile,4);
    CUDA(cudaMemset(g->error,0,sizeof(double)));
    ratio<<<grid,threads>>>(*g,idiv);
    CUDA(cudaGetLastError());
    edge(profile,5);
    convolve(*g,g->work,true,profile);
    edge(profile,8);
    if(g->host_weights){
        int capacity=int(g->weight_bytes/sizeof(float));
        for(int start=0;start<g->total;){
            int count=g->total-start;
            if(count>capacity) count=capacity;
            CUDA(cudaMemcpy(g->weight,g->host_weights+start,sizeof(float)*count,cudaMemcpyHostToDevice));
            update<false><<<blocks(count),threads>>>(*g,bg,positive,start,count);
            CUDA(cudaGetLastError());
            start+=count;
        }
    } else if(g->packed) update<true><<<grid,threads>>>(*g,bg,positive,0,g->total);
    else update<false><<<grid,threads>>>(*g,bg,positive,0,g->total);
    CUDA(cudaGetLastError());
    edge(profile,9);
    // The update was written to prev. Swap pointers instead of copying an
    // entire 3-D image, leaving both output conventions available to gpu_read.
    std::swap(g->x,g->prev);
    double error;
    CUDA(cudaMemcpy(&error,g->error,sizeof(error),cudaMemcpyDeviceToHost));
    if(profile){
        for(int i=0;i<9;i++){
            float ms;
            CUDA(cudaEventElapsedTime(&ms,profile->edge[i],profile->edge[i+1]));
            profile->ms[i]+=ms;
        }
        ++profile->steps;
    }
    return float(error/(g->m*g->n*g->p));
}

void gpu_read(dw_gpu *g,float *dst,int previous)
{
    const auto src=estimate_view(*g,previous,false);
    CUDA(cudaMemcpy(dst,src.data(),src.shape().bytes<float>(),cudaMemcpyDeviceToHost));
}

void gpu_read_cropped(dw_gpu *g,float *dst,int previous)
{
    // fim_subregion takes the low corner, not a centered crop. If only Z
    // is padded the requested planes already form a single contiguous span.
    const auto src=estimate_view(*g,previous,true);
    const auto shape=src.shape();
    if(src.is_contiguous()){
        CUDA(cudaMemcpy(dst,src.data(),shape.bytes<float>(),cudaMemcpyDeviceToHost));
        return;
    }
    // Linear memory on both sides: widths and pitches are bytes. The source
    // slice stride uses the padded height even though we copy only n rows.
    const size_t width=size_t(shape.x)*sizeof(float);
    const size_t pitch=src.row_stride()*sizeof(float);
    cudaMemcpy3DParms copy{};
    copy.srcPtr=make_cudaPitchedPtr(src.data(),pitch,pitch,src.slice_stride()/src.row_stride());
    copy.dstPtr=make_cudaPitchedPtr(dst,width,width,shape.y);
    copy.extent=make_cudaExtent(width,shape.y,shape.z);
    copy.kind=cudaMemcpyDeviceToHost;
    CUDA(cudaMemcpy3D(&copy));
}
