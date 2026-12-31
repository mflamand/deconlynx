#include "shb_cuda.h"
#include <cuda_runtime.h>
#include <cufft.h>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <utility>
#include <cstring>
#include <chrono>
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

// One serial workspace, not one allocation set per tile. The PSF and FFT
// handles are borrowed from dw_gpu_plans and must not be freed by free_tile.
struct dw_gpu {
    int m,n,p,a,b,c,total,freq;
    float *image,*x,*prev,*work,*weight;
    cufftComplex *psf,*spectrum;
    cufftHandle forward,inverse;
    double *error;
};
constexpr int threads=256;
static int blocks(int n) { return 1+(n-1)/threads; }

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

// Plan without allocating scratch. Both directions borrow the same buffer,
// so only the larger requirement contributes to the live memory footprint.
size_t gpu_required(int64_t m,int64_t n,int64_t p,int64_t a,int64_t b,int64_t c,
                    int weighted,size_t budget)
{
    if(a<1 || b<1 || c<1 || a>INT_MAX/b/c) return SIZE_MAX;
    size_t bytes=sizeof(float)*(m*n*p+(3+weighted)*a*b*c)
                 +2*sizeof(cufftComplex)*(a/2+1)*b*c+sizeof(double);
    if(bytes>budget) return bytes;
    size_t peak=0;
    const cufftType types[]={CUFFT_R2C,CUFFT_C2R};
    for(auto type:types){
        cufftHandle plan;
        if(cufftCreate(&plan)!=CUFFT_SUCCESS) return SIZE_MAX;
        size_t scratch=0;
        cufftResult status=cufftSetAutoAllocation(plan,0);
        if(status==CUFFT_SUCCESS)
            status=cufftMakePlan3d(plan,c,b,a,type,&scratch);
        FFT(cufftDestroy(plan));
        if(status!=CUFFT_SUCCESS || scratch>SIZE_MAX-bytes) return SIZE_MAX;
        if(scratch>peak) peak=scratch;
    }
    return bytes+peak;
}

// Execution is serialized on one default stream. Concurrent transforms
// would need separate work areas. The caller owns even partially built
// handles so an unsuccessful optimizer trial can clean up and continue.
static bool plan_pair(cufftHandle &f,cufftHandle &r,void *&area,
                      int z,int y,int x,FILE *log)
{
    size_t fw=0,inv=0;
    if(cufftCreate(&f)!=CUFFT_SUCCESS || cufftCreate(&r)!=CUFFT_SUCCESS ||
       cufftSetAutoAllocation(f,0)!=CUFFT_SUCCESS ||
       cufftSetAutoAllocation(r,0)!=CUFFT_SUCCESS ||
       cufftMakePlan3d(f,z,y,x,CUFFT_R2C,&fw)!=CUFFT_SUCCESS ||
       cufftMakePlan3d(r,z,y,x,CUFFT_C2R,&inv)!=CUFFT_SUCCESS) return false;
    const size_t need=fw>inv?fw:inv;
    if(need && (cudaMalloc(&area,need)!=cudaSuccess ||
                cufftSetWorkArea(f,area)!=CUFFT_SUCCESS ||
                cufftSetWorkArea(r,area)!=CUFFT_SUCCESS)) return false;
    if(log) fprintf(log,"Shared cuFFT workspace: %zu bytes (forward %zu, inverse %zu)\n",
                    need,fw,inv);
    return true;
}

template<class T> static void alloc(T *&dst,size_t n,const void *src=nullptr)
{
    CUDA(cudaMalloc(&dst,n*sizeof(T)));
    if(src) CUDA(cudaMemcpy(dst,src,n*sizeof(T),cudaMemcpyHostToDevice));
}

struct dw_gpu_plans {
    int device,a,b,c;
    cufftHandle forward,inverse;
    cufftComplex *psf;
    dw_psf_key key;
    dw_gpu *tile;
    void *scratch=nullptr; // Owned by the pair, not by individual tiles.
};

static void free_tile(dw_gpu *g);

int gpu_psf_hit(const dw_gpu_plans *plans,int64_t a,int64_t b,int64_t c,dw_psf_key k)
{
    if(!plans || !plans->psf || plans->a!=a || plans->b!=b || plans->c!=c)
        return 0;
    int device;
    CUDA(cudaGetDevice(&device));
    auto old=plans->key;
    return device==plans->device && old.m==k.m && old.n==k.n && old.p==k.p &&
           std::memcmp(old.data,k.data,sizeof(float)*k.m*k.n*k.p)==0;
}

void gpu_release_plans(dw_gpu_plans **slot)
{
    auto p=*slot;
    if(!p) return;
    int device;
    CUDA(cudaGetDevice(&device));
    if(device!=p->device) CUDA(cudaSetDevice(p->device));
    free_tile(p->tile);
    FFT(cufftDestroy(p->forward));
    FFT(cufftDestroy(p->inverse));
    if(p->scratch) CUDA(cudaFree(p->scratch));
    CUDA(cudaFree(p->psf));
    delete[] p->key.data;
    if(device!=p->device) CUDA(cudaSetDevice(device));
    delete p;
    *slot=nullptr;
}

// Keep timing decisions across images in one invocation, but never hold a
// second tile workspace. The input shape matters for the VRAM estimate.
struct grid {
    int x,y,z;
    bool operator==(grid r) const { return x==r.x && y==r.y && z==r.z; }
    size_t volume() const { return size_t(x)*y*z; }
};
struct dw_fft_choices {
    // Keep both competing layouts resident as metadata, never as GPU buffers.
    struct entry { int device,bq; grid input,base,pick; size_t bytes; double ms; };
    entry entries[128];
    unsigned next;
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
static double pair_ms(grid d)
{
    cufftHandle f=0,r=0;
    float *real=nullptr;
    cufftComplex *freq=nullptr;
    double ms=0;
    size_t bytes=d.volume()*sizeof(float);
    void *area=nullptr;
    if(plan_pair(f,r,area,d.z,d.y,d.x,nullptr) &&
       cudaMalloc(&real,bytes)==cudaSuccess &&
       cudaMalloc(&freq,sizeof(*freq)*size_t(d.x/2+1)*d.y*d.z)==cudaSuccess &&
       cudaMemset(real,0,bytes)==cudaSuccess){
        auto pair=[&](){
            return cufftExecR2C(f,real,freq)==CUFFT_SUCCESS &&
                   cufftExecC2R(r,freq,real)==CUFFT_SUCCESS;
        };
        // Warm up JIT kernels and exclude plan construction from steady state.
        if(pair() && cudaDeviceSynchronize()==cudaSuccess){
            using clock=std::chrono::steady_clock;
            auto start=clock::now();
            if(pair() && pair() && pair() && cudaDeviceSynchronize()==cudaSuccess)
                ms=std::chrono::duration<double,std::milli>(clock::now()-start).count()/3;
        }
    }
    if(freq) cudaFree(freq);
    if(real) cudaFree(real);
    if(r) cufftDestroy(r);
    if(f) cufftDestroy(f);
    if(area) cudaFree(area);
    if(!ms) (void)cudaGetLastError();
    return ms;
}

size_t gpu_choose_grid(dw_fft_choices **cache,dw_gpu_plans **slot,
                     int64_t m,int64_t n,int64_t p,int64_t *a,int64_t *b,int64_t *c,
                     int bq,size_t cap,double *timing,FILE *log)
{
    if(timing) *timing=0;
    if(*a<1 || *b<1 || *c<1 || *a>INT_MAX / *b / *c) return SIZE_MAX;
    int device;
    CUDA(cudaGetDevice(&device));
    grid input{int(m),int(n),int(p)},base{int(*a),int(*b),int(*c)};
    if(!*cache) *cache=new dw_fft_choices{};
    auto use=[&](grid d,const char *reason,size_t bytes){
        *a=d.x; *b=d.y; *c=d.z;
        fprintf(log,"CUDA FFT %s: %dx%dx%d -> %dx%dx%d (%zu MiB estimated peak)\n",
                reason,base.x,base.y,base.z,d.x,d.y,d.z,(bytes+1048575)>>20);
    };
    auto budget=[](){size_t free=gpu_free_bytes(); return free-free*15/100;};
    for(auto &e:(*cache)->entries){
        if(e.device!=device || e.bq!=bq || !(e.input==input) || !(e.base==base)) continue;
        if(timing && e.bytes<=cap){
            *timing=e.ms;
            use(e.pick,"preflight hit",e.bytes);
            return e.bytes;
        }
        auto old=*slot;
        if(!timing && old && old->device==device && old->tile &&
           grid{old->a,old->b,old->c}==e.pick &&
           grid{old->tile->m,old->tile->n,old->tile->p}==input){
            use(e.pick,"cache hit",e.bytes);
            return e.bytes;
        }
        gpu_release_plans(slot);
        if(!timing && e.bytes<=budget()){ use(e.pick,"cache hit",e.bytes); return e.bytes; }
        e={}; // Re-tune when the cached choice no longer fits.
    }
    gpu_release_plans(slot);
    const size_t live=budget();
    const size_t limit=cap<live?cap:live;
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
    for(size_t i=0;i<sizeof(candidates)/sizeof(*candidates);i++){
        grid d=candidates[i];
        bool duplicate=false;
        for(size_t j=0;j<i;j++) if(d==candidates[j]) duplicate=true;
        if(duplicate || d.volume()>base.volume()*120/100) continue;
        size_t bytes=gpu_required(m,n,p,d.x,d.y,d.z,1,limit);
        if(bytes>limit){
            fprintf(log,"CUDA FFT rejected: %dx%dx%d (budget or plan)\n",d.x,d.y,d.z);
            continue;
        }
        if(i==0) original=bytes;
        double ms=pair_ms(d);
        fprintf(log,"CUDA FFT trial: %dx%dx%d %.4f ms/pair\n",d.x,d.y,d.z,ms);
        if(ms>0 && (!best || ms<best)){
            best=ms; pick=d; peak=bytes;
        }
    }
    if(!best){
        // Explicit layouts retain their old behavior. Joint preflight must
        // never treat a rejected base as a zero-cost, feasible candidate.
        if(!timing && cap!=SIZE_MAX && original==SIZE_MAX){
            fprintf(stderr,"CUDA: selected layout no longer fits the VRAM budget\n");
            exit(EXIT_FAILURE);
        }
        fprintf(log,"CUDA FFT: %s\n",original==SIZE_MAX?"no grid in budget":"retaining original grid");
        return original;
    }
    if(timing) *timing=best;
    (*cache)->entries[(*cache)->next++%128]={device,bq,input,base,pick,peak,best};
    use(pick,"selected",peak);
    return peak;
}

static void prepare_weights(dw_gpu &g);

dw_gpu *gpu_start(int64_t m,int64_t n,int64_t p,int64_t a,int64_t b,int64_t c,
                  const float *image,const float *x,int weighted,const void *psf,
                  dw_psf_key key,dw_gpu_plans **slot,FILE *log)
{
    if(a<1 || b<1 || c<1 || a>INT_MAX/b/c || (a/2+1)>INT_MAX/b/c){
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
    bool reuse=plans && plans->device==device && plans->a==a && plans->b==b && plans->c==c;
    if(!reuse){
        gpu_release_plans(slot);
        plans=new dw_gpu_plans{device,int(a),int(b),int(c),0,0,nullptr,{},nullptr};
        if(!plan_pair(plans->forward,plans->inverse,plans->scratch,c,b,a,log)){
            fprintf(stderr,"CUDA: cannot create shared cuFFT plans for %dx%dx%d\n",
                    int(a),int(b),int(c));
            if(plans->forward) cufftDestroy(plans->forward);
            if(plans->inverse) cufftDestroy(plans->inverse);
            if(plans->scratch) cudaFree(plans->scratch);
            delete plans;
            exit(EXIT_FAILURE);
        }
        *slot=plans;
    }
    // A single workspace is borrowed by serial tiles. A padded shape match
    // alone is insufficient: the support mask uses the unpadded dimensions.
    auto g=plans->tile;
    bool buffers=g && g->m==m && g->n==n && g->p==p &&
                 bool(g->weight)==bool(weighted) && !std::getenv("DW_DISABLE_TILE_CACHE");
    // A non-null spectrum means the PSF has been regenerated, even if its
    // dimensions did not change. Never reuse weights in that case.
    bool weights=weighted && buffers && !psf && !std::getenv("DW_DISABLE_WEIGHT_CACHE");
    if(!buffers){
        free_tile(g);
        plans->tile=g=new dw_gpu{};
        g->m=m; g->n=n; g->p=p; g->a=a; g->b=b; g->c=c;
        g->total=a*b*c; g->freq=(a/2+1)*b*c;
        g->forward=plans->forward;
        g->inverse=plans->inverse;
        alloc(g->image,m*n*p);
        alloc(g->x,g->total);
        alloc(g->prev,g->total);
        alloc(g->work,g->total);
        if(weighted) alloc(g->weight,g->total);
        alloc(g->spectrum,g->freq);
        alloc(g->error,1);
    }
    if(log) fprintf(log,"cuFFT plans: %s %dx%dx%d; boundary weights: %s\n",
                    reuse ? "reused" : "created",g->a,g->b,g->c,weighted ? "CUDA" : "off");
    if(log) fprintf(log,"Tile buffers: %s; weight cache: %s\n",
                    buffers ? "reused" : "allocated",!weighted ? "off" : weights ? "hit" : "miss");
    // gpu_step swaps the pointers. Reset both regardless of iteration parity.
    CUDA(cudaMemcpy(g->image,image,sizeof(float)*m*n*p,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(g->x,x,sizeof(float)*g->total,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(g->prev,g->x,sizeof(float)*g->total,cudaMemcpyDeviceToDevice));
    // The spectrum is read-only in multiply(). It shares the plans' lifetime.
    if(psf){
        size_t count=size_t(key.m)*key.n*key.p;
        delete[] plans->key.data;
        float *copy=new float[count];
        std::memcpy(copy,key.data,count*sizeof(float));
        plans->key={copy,key.m,key.n,key.p};
        auto start=std::chrono::steady_clock::now();
        if(!plans->psf) alloc(plans->psf,g->freq);
        CUDA(cudaMemcpy(plans->psf,psf,sizeof(cufftComplex)*g->freq,cudaMemcpyHostToDevice));
        if(log) fprintf(log,"PSF device setup: %.6f s\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    } else if(!plans->psf){
        fprintf(stderr,"CUDA: PSF cache invalidated before use\n");
        exit(EXIT_FAILURE);
    }
    g->psf=plans->psf;
    if(weighted && !weights) prepare_weights(*g);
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
        cufftHandle plan;
        if(cufftPlan3d(&plan,8,8,8,CUFFT_R2C)!=CUFFT_SUCCESS) continue;
        if(cufftDestroy(plan)==CUFFT_SUCCESS) return 1;
    }
    cudaSetDevice(original);
    cudaGetLastError();
    return 0;
}

__global__ void multiply(dw_gpu g,bool adjoint)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.freq) return;
    cufftComplex h=g.psf[i],z=g.spectrum[i];
    // The adjoint correlates with the PSF: conjugate a local copy so later
    // forward convolutions and neighboring tiles see the original spectrum.
    if(adjoint) h.y=-h.y;
    g.spectrum[i]=make_float2(z.x*h.x-z.y*h.y,z.x*h.y+z.y*h.x);
}

static void convolve(dw_gpu &g,float *input,bool adjoint)
{
    FFT(cufftExecR2C(g.forward,input,g.spectrum));
    multiply<<<blocks(g.freq),threads>>>(g,adjoint);
    CUDA(cudaGetLastError());
    FFT(cufftExecC2R(g.inverse,g.spectrum,g.work));
}

__global__ void make_mask(dw_gpu g)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.total) return;
    g.work[i]=(i%g.a<g.m && (i/g.a)%g.b<g.n && i/(g.a*g.b)<g.p) ? 1.f : 0.f;
}

__global__ void invert_weights(dw_gpu g)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.total) return;
    // cuFFT's inverse is unnormalized. Apply the CPU Bertero cutoff after scaling.
    float v=g.work[i]/g.total;
    g.weight[i]=v>0.01f ? 1.f/v : 0.f;
}

static void prepare_weights(dw_gpu &g)
{
    int grid=blocks(g.total);
    make_mask<<<grid,threads>>>(g);
    CUDA(cudaGetLastError());
    convolve(g,g.work,true);
    invert_weights<<<grid,threads>>>(g);
    CUDA(cudaGetLastError());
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
            float obs=g.image[x+g.m*(y+g.n*z)], est=g.work[i]/g.total;
            double d=double(obs)-est;
            if(!idiv) e=d*d;
            else if(obs>0 && est>0) e=double(obs)*logf(float(double(obs)/est))-d;
            r=obs/(fabsf(est)<1e-6f ? copysignf(1e-6f,est) : est);
        }
        g.work[i]=r;
    }
    sum[t]=e;
    __syncthreads();
    for(int k=threads/2;k;k/=2){
        if(t<k) sum[t]+=sum[t+k];
        __syncthreads();
    }
    if(!t) atomicAdd(g.error,sum[0]);
}

__global__ void update(dw_gpu g,float bg,bool positive)
{
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=g.total) return;
    float v=(g.work[i]/g.total)*(g.prev[i]*(g.weight ? g.weight[i] : 1.f));
    g.prev[i]=positive && v<bg ? bg : v;
}

double gpu_step(dw_gpu *g,double alpha,float bg,int positive,int idiv)
{
    int grid=blocks(g->total);
    extrapolate<<<grid,threads>>>(*g,alpha,bg);
    CUDA(cudaGetLastError());
    convolve(*g,g->prev,false);
    CUDA(cudaMemset(g->error,0,sizeof(double)));
    ratio<<<grid,threads>>>(*g,idiv);
    CUDA(cudaGetLastError());
    convolve(*g,g->work,true);
    update<<<grid,threads>>>(*g,bg,positive);
    CUDA(cudaGetLastError());
    // The update was written to prev. Swap pointers instead of copying an
    // entire 3-D image, leaving both output conventions available to gpu_read.
    std::swap(g->x,g->prev);
    double error;
    CUDA(cudaMemcpy(&error,g->error,sizeof(error),cudaMemcpyDeviceToHost));
    return float(error/(g->m*g->n*g->p));
}

void gpu_read(dw_gpu *g,float *dst,int previous)
{
    CUDA(cudaMemcpy(dst,previous ? g->prev : g->x,g->total*sizeof(float),cudaMemcpyDeviceToHost));
}

static void free_tile(dw_gpu *g)
{
    if(!g) return;
    // Handles belong to the run, not to the tile.
    CUDA(cudaFree(g->image));
    CUDA(cudaFree(g->x));
    CUDA(cudaFree(g->prev));
    CUDA(cudaFree(g->work));
    CUDA(cudaFree(g->weight));
    CUDA(cudaFree(g->spectrum));
    CUDA(cudaFree(g->error));
    delete g;
}
